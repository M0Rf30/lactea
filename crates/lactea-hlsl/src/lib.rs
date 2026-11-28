//! MilkDrop HLSL (ps_2/ps_3 dialect + `include.fx`) to WGSL translator.
//!
//! The translator reproduces exactly how MilkDrop 2 turns preset shader text into a compilable
//! pixel shader ([`md2_wrapped_hlsl`]: `include.fx` prepend, per-pass `#define`s for
//! `uv`/`uv_orig`/`rad`/`ang`/`hue_shader`, `shader_body` -> `void PS(...)`, `float3 ret = 0;`
//!  and the final `_return_value = float4(ret.xyz, _vDiffuse.w)` (`float4(ret.xyz, 1.0)` with
//!  [`Options::projectm_flavor`], like projectM)), then lexes, preprocesses,
//! parses, type-checks and emits WGSL against the frozen `lactea-abi` interface.
//!
//! ## Semantics decisions
//! * `%` on floats is truncated (`fmod`), `frac(x) = x - floor(x)`, `pow(x, y)` is `pow(abs(x), y)` and
//!   `sqrt/log/log2/log10/rsqrt` take `abs(arg)` (projectM's hlslparser output; D3D9 semantics, no NaN);
//!   `rsqrt` is `inverseSqrt` and `log10(x)` is `log(x) / log(10)`.
//! * ints are floats (ps_2/ps_3 hardware): `int(x)` truncates, `int/int` is a float division.
//! * `tex2D` is `textureSample`; the module disables the WGSL `derivative_uniformity`
//!   diagnostic (D3D9 `ps_2_x` evaluates both sides of branches; MD2 textures that are mip-mapped
//!   — user/noise textures — therefore need real implicit derivatives).
//! * `fft` / `wave` samplers resolve to user textures of that name; the host supplies them or a
//!   placeholder. With [`Options::md3`] (MilkDrop 3) the MD3 prelude is added after `include.fx` ([`md3_wrapped_hlsl`]:
//!   `_c14`/`mouse*`, `_qi.._qp`/`q33..q64`, `sampler_fft`, `get_fft`, `get_fft_hz`) and `fft` becomes
//!   [`TexSource::Fft`], whose lookups are lowered to manual `textureLoad` clamp/bilinear fetches. With
//!   [`Options::beatdrop`] (BeatDrop) the prelude is BeatDrop's own `include.fx` additions ([`beatdrop_wrapped_hlsl`])
//!   and both `sampler_fft` and `sampler_wave` are read the same way.
//!
//! See `docs/hlsl.md` in the repository (<https://github.com/M0Rf30/lactea>) for the full list.
#![warn(missing_docs)]

mod ast;
mod d3dbc;
mod emit;
#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod harness;
mod iface;
mod lex;
mod parse;
mod pp;
mod wrap;

use lactea_abi::{PassKind, ShaderInterface, TexDim, TexSource};
use std::fmt;

pub use d3dbc::{DecompileError, decompile_d3d9_ps};
pub use iface::rand_slot;
pub use wrap::{
    beatdrop_wrapped_hlsl, default_comp_shader, default_warp_shader, md2_wrapped_hlsl,
    md3_wrapped_hlsl, wrapped_hlsl,
};

/// Why a shader could not be translated. The messages are for humans; [`TranslateError::category`] is stable
/// enough to bucket failures.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TranslateError {
    /// `shader_body` surgery failed (MD2 would reject the shader too).
    Wrap(String),
    /// Invalid token (bad literal, stray character).
    Lex(String),
    /// Malformed or unsupported preprocessor input (`#if` expression, macro call, directive order, ...).
    Preprocess(String),
    /// Syntax error.
    Parse(String),
    /// Valid HLSL that this translator does not support.
    Unsupported(String),
    /// Type/semantic error (undefined identifier, impossible conversion, ...).
    Type(String),
}

impl TranslateError {
    /// Short lowercase name of the failing stage (`"wrap"`, `"lex"`, `"preprocess"`, `"parse"`,
    /// `"unsupported"`, `"type"`).
    pub fn category(&self) -> &'static str {
        match self {
            TranslateError::Wrap(_) => "wrap",
            TranslateError::Lex(_) => "lex",
            TranslateError::Preprocess(_) => "preprocess",
            TranslateError::Parse(_) => "parse",
            TranslateError::Unsupported(_) => "unsupported",
            TranslateError::Type(_) => "type",
        }
    }
    /// The human-readable detail without the category prefix.
    pub fn message(&self) -> &str {
        match self {
            TranslateError::Wrap(m)
            | TranslateError::Lex(m)
            | TranslateError::Preprocess(m)
            | TranslateError::Parse(m)
            | TranslateError::Unsupported(m)
            | TranslateError::Type(m) => m,
        }
    }
}

impl fmt::Display for TranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} error: {}", self.category(), self.message())
    }
}

impl std::error::Error for TranslateError {}

/// Translation switches. Start from [`Options::default`] and set the fields you need.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Options {
    /// Emit `diagnostic(off, derivative_uniformity);` so `textureSample`/derivatives are legal in
    /// non-uniform control flow (default true; see crate docs).
    pub derivative_uniformity_off: bool,
    /// Float `%` and `fmod` use GLSL `mod` semantics, `x - y * floor(x / y)` (result takes the sign of the
    /// divisor). projectM's hlslparser lowers both to GLSL `mod`, so a negative dividend gives a positive result
    /// there; HLSL/D3D (MilkDrop 2) truncates (`x - y * trunc(x / y)`). Integer `%` is unaffected. Default `false`
    /// (HLSL semantics).
    pub floor_mod: bool,
    /// Reproduce projectM's hlslparser + GLSL generator where they differ from the D3DX compiler MilkDrop 2 uses:
    /// the parser's priority reset after `(float2(..)..)`, casts swallowing the rest of the expression and
    /// left-associative `?:`; `asin` / `acos` replaced by DX9-like polynomials outside `[-1, 1]` (instead of NaN);
    /// float literals printed with 6 significant digits (`ostream << float`). Default `false` (HLSL semantics).
    pub projectm_flavor: bool,
    /// The measured Windows D3DX9 (ps_2_0 / ps_3_0) arithmetic that MilkDrop 2 / 3 run: a float product with a zero
    /// factor is 0 even when the other factor is infinite or NaN (a finite one keeps IEEE's signed zero), for `*` / `*=`,
    /// `dot`, `lerp` and `mad`; `a / b` is `a * rcp(b)` with `rcp(+-0) = +-FLT_MAX` and a product saturating to
    /// `+-FLT_MAX` (`x / 0` is `x * FLT_MAX`, `0 / 0` is 0, a literal `a / 0` folds to `+0`); `float1` is a width-1
    /// vector that does not broadcast (`pow(rgb, float1(e))` is one component wide); `asin` / `acos` of a run-time value
    /// follow the D3DX curve over the whole range; `log2(0)` is `-FLT_MAX` (`log` / `log10` scale it); `pow(x, n)` with
    /// a literal integer `n` (`|n| <= 16`) is signed products. Matrix products and the other intrinsics stay IEEE.
    /// Default `false` (IEEE, what glslang produces).
    pub d3d9_float_rules: bool,
    /// MilkDrop 3 prelude active: [`translate`] wraps with [`md3_wrapped_hlsl`] (adds `_c14`, `mouse*`, `_qi.._qp`,
    /// `q33..q64`, `sampler_fft`, `get_fft`, `get_fft_hz` between `include.fx` and the per-pass defines), the root
    /// sampler name `fft` resolves to [`TexSource::Fft`] and the shader writes `mx.mouse` / `mx.q_hi` for the new
    /// names. [`translate_wrapped`] needs the same flag for text from [`md3_wrapped_hlsl`]. Default `false`: the
    /// output is then identical to a translator without MD3 support.
    pub md3: bool,
    /// BeatDrop / MilkDrop 2 shader inputs: [`translate`] adds the BeatDrop prelude (BeatDrop's `include.fx` additions:
    /// `_c14` mouse, `_c15` / `_c16` time and date and the `mouse*` / `sysTime*` / `sysDate*` names over them,
    /// `sampler_fft` / `sampler_wave`, `get_fft`, `get_fft_hz`, `get_fft_peak*`, `get_wave*`; see
    /// [`beatdrop_wrapped_hlsl`]), the root name `fft` resolves to [`TexSource::Fft`] (`MY_FFT_SHADER_SAMPLES` x 2),
    /// `wave` stays the user texture `"wave"` (`NUM_WAVEFORM_SAMPLES` x 2, which the engine's renderer answers itself;
    /// the frozen ABI has no source of its own), both are read with manual `textureLoad` bilinear fetches, and
    /// `_c14.._c16` map onto `mx.mouse`, `mx.q_hi[0]`, `mx.q_hi[1]` (the extension block's MD3-only members are free
    /// outside MilkDrop 3). Ignored when [`md3`](Self::md3) is set. Default `false`.
    pub beatdrop: bool,
    /// Emulate Mesa's backward inter-shader code motion (`nir_opt_varyings`), which projectM's GL path goes through:
    /// a sum, difference or quotient of an interpolated input (`uv`, `rad`, `hue_shader`, ...) and a convergent value
    /// (constants, uniforms, `time`) is computed per vertex and interpolated, while wgpu interpolates the input and
    /// adds in the fragment stage, which differs by about one ulp. With this flag [`Translated::folds`] lists the
    /// per-vertex values and the fragment shader reads them as extra varyings. Default `false`.
    pub gl_varying_fold: bool,
    /// Reject a user shader that declares a sampler `include.fx` (or the active MD3 / BeatDrop prelude) already declares
    /// (`sampler sampler_noise_lq;`, `sampler sampler_fc_main;`): [`translate`] fails with a [`TranslateError::Type`]
    /// naming the sampler, as D3DX does ("redefinition"). Default `false`: the redeclaration is ignored (projectM).
    pub reject_include_sampler_redeclaration: bool,
    /// Highest `randNN` sampler slot that is a random texture (projectM 15, MD2 99; default 99). Used to match
    /// `texsize_randNN` to the sampler bound to the same slot.
    pub rand_max_slot: u8,
    /// `randNN` names must be exactly `randNN` or `randNN_...` (MD2, default) instead of any name that starts with
    /// `randNN` (projectM).
    pub rand_strict_name: bool,
    /// Loop iterations one shader invocation (one pixel) may run, shared by all its loops (default
    /// [`DEFAULT_MAX_LOOP_ITERATIONS`]). A shader whose loops provably stay below it (constant
    /// counters and limits) is emitted as is; in any other, every `for` / `while` / `do` loop counts down a
    /// per-invocation budget and breaks when it is spent, so a shader cannot hang the GPU (a GPU hang ends in a lost
    /// device or a driver reset).
    /// `None` emits the loops unbounded, as projectM does.
    pub max_loop_iterations: Option<u32>,
}

/// Default [`Options::max_loop_iterations`]: the executed-instruction count Direct3D 9 guarantees a `ps_3_0` shader
/// (65,535), so no shader that ran in MilkDrop 2 needs more iterations; each iteration executes at least one
/// instruction.
pub const DEFAULT_MAX_LOOP_ITERATIONS: u32 = 65_536;

impl Default for Options {
    fn default() -> Self {
        Options {
            derivative_uniformity_off: true,
            floor_mod: false,
            projectm_flavor: false,
            d3d9_float_rules: false,
            md3: false,
            beatdrop: false,
            gl_varying_fold: false,
            reject_include_sampler_redeclaration: false,
            rand_max_slot: 99,
            rand_strict_name: true,
            max_loop_iterations: Some(DEFAULT_MAX_LOOP_ITERATIONS),
        }
    }
}

/// A translated shader: WGSL text plus the resources it binds.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Translated {
    /// Fragment-stage WGSL (the shared `lactea-abi` prelude, the translated shader and `fs_main`).
    pub wgsl: String,
    /// The textures the shader binds, in binding order.
    pub interface: ShaderInterface,
    /// `texsize_<name>` HLSL parameter names in `PassUniforms.texsize` slot order.
    pub texsize_params: Vec<String>,
    /// Non-fatal notes (e.g. implicit conversions that MD2 would warn about).
    pub warnings: Vec<String>,
    /// Per-vertex values the fragment shader reads as extra varyings (see [`Options::gl_varying_fold`]). Entry `k` is a
    /// WGSL function
    /// `fn fold_k(vs_uv: vec4<f32>, vs_rad_ang: vec2<f32>, vs_diffuse: vec4<f32>) -> f32` for the vertex stage (the
    /// module declares the `lactea-abi` uniform bindings; `vs_*` are the vertex's own `uv`, `rad_ang` and `diffuse`
    /// varyings); `fs_main` reads it as component `k % 4` of `in.fold{k / 4}`, the `vec4<f32>` member of `VsOut` at
    /// `@location(3 + k / 4)`. Empty unless [`Options::gl_varying_fold`] is set and the shader has such a value.
    pub folds: Vec<String>,
}

/// Which shader prelude sits between `include.fx` and the per-pass defines. Internal: the public switches are
/// [`Options::md3`] / [`Options::beatdrop`]; `bool` converts to `None` / `Md3` for the MD3-only helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Prelude {
    #[default]
    None,
    Md3,
    BeatDrop,
}

impl From<bool> for Prelude {
    fn from(md3: bool) -> Self {
        if md3 { Prelude::Md3 } else { Prelude::None }
    }
}

impl Prelude {
    pub(crate) fn md3(self) -> bool {
        self == Prelude::Md3
    }

    pub(crate) fn beatdrop(self) -> bool {
        self == Prelude::BeatDrop
    }
}

impl Options {
    pub(crate) fn prelude(&self) -> Prelude {
        if self.md3 {
            Prelude::Md3
        } else if self.beatdrop {
            Prelude::BeatDrop
        } else {
            Prelude::None
        }
    }
}

/// Translate one MD2 warp/composite shader (`src` = the preset's `warp_N=` / `comp_N=` lines
/// joined with `\n`, one leading backtick per line already removed).
pub fn translate(kind: PassKind, src: &str, opts: &Options) -> Result<Translated, TranslateError> {
    if opts.reject_include_sampler_redeclaration
        && let Some(name) = wrap::redeclared_include_sampler(src, opts.prelude())
    {
        return Err(TranslateError::Type(format!(
            "redefinition of sampler `{name}`: include.fx already declares it"
        )));
    }
    let decls = wrap::implicit_declarations(src, opts.prelude());
    let full = if decls.is_empty() {
        wrap::wrapped_with(kind, src, opts.prelude(), opts.projectm_flavor)?
    } else {
        wrap::wrapped_with(
            kind,
            &format!("{decls}{src}"),
            opts.prelude(),
            opts.projectm_flavor,
        )?
    };
    translate_wrapped(kind, &full, opts)
}

/// Translate already wrapped HLSL (the text from [`md2_wrapped_hlsl`], or [`md3_wrapped_hlsl`] together with
/// `Options { md3: true, .. }`). Unlike [`translate`] this does not add
/// declarations for undeclared `sampler_*` / `texsize_*` names.
pub fn translate_wrapped(
    kind: PassKind,
    full: &str,
    opts: &Options,
) -> Result<Translated, TranslateError> {
    let toks = pp::preprocess(full)?;
    let mut p = parse::Parser::new(toks);
    p.pm_flavor = opts.projectm_flavor;
    p.float1 = opts.d3d9_float_rules;
    p.parse_program()?;
    let prog = p.prog;
    let mut tr = emit::Tr::new(&prog, opts.prelude());
    tr.floor_mod = opts.floor_mod;
    tr.pm_flavor = opts.projectm_flavor;
    tr.d3d9_float_rules = opts.d3d9_float_rules;
    tr.limit_loops(opts.max_loop_iterations);
    if !tr.fns.contains_key("PS") {
        return Err(TranslateError::Wrap("no PS function".into()));
    }
    if opts.gl_varying_fold {
        tr.plan_folds(kind);
    }
    let ps = tr.translate_fn("PS", 0)?;
    let e = tr.finish(&ps, kind);
    let folds = std::mem::take(&mut tr.folds);

    // texture interface: samplers in declaration order (== D3D sampler register order)
    let mut samplers = e.samplers;
    samplers.sort_by_key(|s| s.1);
    if samplers.len() > lactea_abi::MAX_PASS_TEXTURES {
        return Err(TranslateError::Unsupported(format!(
            "{} samplers (max {})",
            samplers.len(),
            lactea_abi::MAX_PASS_TEXTURES
        )));
    }
    let mut iface = ShaderInterface::default();
    let mut bindings = String::new();
    for (i, (name, _, dim, used3d)) in samplers.iter().enumerate() {
        let tb = iface::resolve_sampler(name, *dim, *used3d, opts.prelude());
        let ty = if tb.dim == TexDim::D3 {
            "texture_3d<f32>"
        } else {
            "texture_2d<f32>"
        };
        bindings.push_str(&format!(
            "@group(1) @binding({}) var tex_{name}: {ty};\n@group(1) @binding({}) var smp_{name}: sampler;\n",
            lactea_abi::texture_binding(i as u32),
            lactea_abi::sampler_binding(i as u32)
        ));
        if let TexSource::Blur(l) = &tb.source {
            iface.max_blur_level = iface.max_blur_level.max(*l);
        }
        iface.textures.push(tb);
    }
    let mut slots = vec![TexSource::Main; e.texsizes.len()];
    for (name, slot) in &e.texsizes {
        slots[*slot] = iface::texsize_source(
            name,
            &iface.textures,
            opts.prelude(),
            (opts.rand_max_slot, opts.rand_strict_name),
        );
    }
    iface.texsize_slots = slots;

    let mut wgsl = String::new();
    if opts.derivative_uniformity_off {
        wgsl.push_str("diagnostic(off, derivative_uniformity);\n");
    }
    if folds.is_empty() {
        wgsl.push_str(lactea_abi::WGSL_COMMON);
    } else {
        // the fragment stage's `VsOut` carries the folds as `vec4` members after `rad_ang`
        const TAIL: &str = "    @location(2) rad_ang: vec2<f32>,\n};";
        let mut tail = String::from("    @location(2) rad_ang: vec2<f32>,\n");
        for j in 0..folds.len().div_ceil(4) {
            tail.push_str(&format!("    @location({}) fold{j}: vec4<f32>,\n", 3 + j));
        }
        tail.push_str("};");
        if !lactea_abi::WGSL_COMMON.contains(TAIL) {
            return Err(TranslateError::Wrap("unexpected WGSL_COMMON layout".into()));
        }
        wgsl.push_str(&lactea_abi::WGSL_COMMON.replacen(TAIL, &tail, 1));
    }
    wgsl.push_str(&bindings);
    // BeatDrop's `sampler_wave` is the user texture `wave` (the frozen ABI has no source for it); it is read with the
    // same helper as `sampler_fft`
    if iface.textures.iter().any(|t| {
        t.source == TexSource::Fft
            || (opts.prelude().beatdrop() && t.source == TexSource::User("wave".into()))
    }) {
        wgsl.push_str(&emit::fft::helper_wgsl(opts.prelude()));
    }
    wgsl.push_str(&e.body);
    let mut texsize_params = vec![String::new(); e.texsizes.len()];
    for (name, slot) in &e.texsizes {
        texsize_params[*slot] = name.clone();
    }
    Ok(Translated {
        wgsl,
        interface: iface,
        texsize_params,
        warnings: e.warnings,
        folds,
    })
}
