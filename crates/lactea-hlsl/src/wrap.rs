//! Reproduction of `CPlugin::LoadShaderFromMemory` text assembly (plugin.cpp), the default
//! warp/comp shader generators (`GenWarpPShaderText` / `GenCompPShaderText`) and
//! `StripComments`.

use crate::{Prelude, TranslateError};
use lactea_abi::PassKind;

/// `data/include.fx` of MilkDrop 2 (BSD-3, Nullsoft), copied verbatim.
pub(crate) const INCLUDE_FX: &str = include_str!("include.fx");

const WARP_DEFINES: &str =
    "#define rad _rad_ang.x\n#define ang _rad_ang.y\n#define uv _uv.xy\n#define uv_orig _uv.zw\n";
// [sic] MD2: in the composite shader `uv_orig` is the same as `uv` (`_uv` is only a float2 there).
const COMP_DEFINES: &str = "#define rad _rad_ang.x\n#define ang _rad_ang.y\n#define uv _uv.xy\n#define uv_orig _uv.xy\n#define hue_shader _vDiffuse.xyz\n";
const WARP_PARAMS: &str = "float4 _vDiffuse : COLOR, float4 _uv : TEXCOORD0, float2 _rad_ang : TEXCOORD1, out float4 _return_value : COLOR0";
const COMP_PARAMS: &str = "float4 _vDiffuse : COLOR, float2 _uv : TEXCOORD0, float2 _rad_ang : TEXCOORD1, out float4 _return_value : COLOR0";
const FIRST_LINE: &str = "    float3 ret = 0;";
/// MD2 writes the interpolated vertex alpha; projectM (`MilkdropShader.cpp:468`) a constant 1.
const LAST_LINE_MD2: &str = "    _return_value = float4(ret.xyz, _vDiffuse.w);";
const LAST_LINE_PROJECTM: &str = "    _return_value = float4(ret.xyz, 1.0);";

/// Port of `StripComments` (plugin.cpp), including its quirks (`/*/` is a complete comment;
/// `//` ends at CR or LF and the line break is kept; block comments swallow newlines).
pub(crate) fn strip_comments(s: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    if b.len() < 2 {
        return s.to_string();
    }
    let mut out = String::new();
    let mut ign_eol = false;
    let mut ign_close = false;
    let mut skip = 0;
    for i in 0..b.len() {
        let c0 = b[i];
        let c1 = if i + 1 < b.len() { b[i + 1] } else { '\0' };
        if !ign_close && c0 == '/' && c1 == '/' {
            ign_eol = true;
        }
        if ign_eol && (c0 == '\n' || c0 == '\r') {
            ign_eol = false;
            skip = 0;
        }
        if !ign_eol && c0 == '/' && c1 == '*' {
            ign_close = true;
        }
        if ign_close && c0 == '*' && c1 == '/' {
            ign_close = false;
            skip = 2;
        }
        if !ign_eol && !ign_close {
            if skip > 0 {
                skip -= 1;
            } else {
                out.push(c0);
            }
        }
    }
    out
}

/// Identifiers (`[A-Za-z_][A-Za-z0-9_]*`) of comment-free HLSL text, in order; numeric literals are skipped whole.
fn identifiers(s: &str) -> Vec<&str> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || b[i] == b'_') {
                i += 1;
            }
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(&s[start..i]);
        } else {
            i += 1;
        }
    }
    out
}

/// `sampler_*` / `texsize_*` names declared by `text` (a sampler / `float4` declaration or a `#define`). `SAMPLER1D` /
/// `SAMPLER2D` / `SAMPLER3D` are BeatDrop's aliases of the sampler types (`include.fx:142-144`); without its prelude
/// they are not types at all, so counting them changes nothing for shaders that translate without it.
fn declared_names(text: &str) -> std::collections::HashSet<&str> {
    let ids = identifiers(text);
    let mut set = std::collections::HashSet::new();
    for (k, id) in ids.iter().enumerate() {
        if (id.starts_with("sampler_") || id.starts_with("texsize_"))
            && k > 0
            && matches!(
                ids[k - 1],
                "sampler"
                    | "sampler2D"
                    | "sampler3D"
                    | "samplerCUBE"
                    | "SAMPLER1D"
                    | "SAMPLER2D"
                    | "SAMPLER3D"
                    | "float4"
                    | "define"
            )
        {
            set.insert(*id);
        }
    }
    set
}

/// The first `sampler_*` name the user shader declares that `include.fx` (or the active MD3 / BeatDrop prelude) already
/// declares or `#define`s: D3DX rejects that as a redefinition (MD2, BeatDrop, MD3), projectM tolerates it.
pub(crate) fn redeclared_include_sampler(
    user: &str,
    prelude: impl Into<Prelude>,
) -> Option<String> {
    let prelude = prelude.into();
    let user = user.replace('\u{1}', "\n").replace("\r\n", "\n");
    let stripped = strip_comments(&user);
    let include = strip_comments(INCLUDE_FX);
    let mut declared = declared_names(&include);
    if prelude.md3() {
        declared.extend(declared_names(&MD3_PRELUDE));
    }
    if prelude.beatdrop() {
        declared.extend(declared_names(&BEATDROP_FULL));
    }
    let ids = identifiers(&stripped);
    ids.iter().enumerate().find_map(|(k, id)| {
        (id.starts_with("sampler_")
            && k > 0
            && matches!(
                ids[k - 1],
                "sampler"
                    | "sampler2D"
                    | "sampler3D"
                    | "samplerCUBE"
                    | "SAMPLER1D"
                    | "SAMPLER2D"
                    | "SAMPLER3D"
            )
            && declared.contains(id))
        .then(|| (*id).to_owned())
    })
}

/// Declarations for the samplers and `texsize_*` constants a shader uses without declaring them.
///
/// projectM (`MilkdropShader::GetReferencedSamplers`, `TranspileHLSLShader`) takes every `sampler_<name>` /
/// `texsize_<name>` token of the comment-stripped shader as a texture reference and emits the declarations itself, so
/// `tex2D(sampler_pw_noise_lq, ..)` works without `sampler sampler_pw_noise_lq;`. MD2 rejects such a shader (undeclared
/// identifier); following projectM, the text returned here is prepended to the user shader. With `md3` the names the
/// MD3 prelude declares (`sampler_fft`) count as declared.
pub(crate) fn implicit_declarations(user: &str, prelude: impl Into<Prelude>) -> String {
    let prelude = prelude.into();
    let user = user.replace('\u{1}', "\n").replace("\r\n", "\n");
    let stripped = strip_comments(&user);
    let include = strip_comments(INCLUDE_FX);
    let mut declared = declared_names(&include);
    if prelude.md3() {
        declared.extend(declared_names(&MD3_PRELUDE));
    }
    if prelude.beatdrop() {
        declared.extend(declared_names(&BEATDROP_FULL));
    }
    declared.extend(declared_names(&stripped));
    let mut seen = std::collections::HashSet::new();
    let mut out = String::new();
    for id in identifiers(&stripped) {
        if id == "sampler_state" || declared.contains(id) || !seen.insert(id) {
            continue;
        }
        if id.starts_with("sampler_") {
            let three_d = crate::iface::sampler_root(id).0.starts_with("noisevol");
            out.push_str(&format!(
                "{} {id};\n",
                if three_d { "sampler3D" } else { "sampler2D" }
            ));
        } else if id.starts_with("texsize_") {
            out.push_str(&format!("float4 {id};\n"));
        }
    }
    out
}

/// The MilkDrop 3 prelude: what MD3 3.37 adds between `include.fx` and the per-pass `#define`s (docs/md3.md, shader
/// inputs). Written from the documented behaviour, not copied: `_c14` and the `mouse*` names, `_qi.._qp` with the
/// `q33..q64` macros, the FFT sampler and the `get_fft` / `get_fft_hz` macros.
///
/// * `get_fft` / `get_fft_hz` are macros (as in MD3) so argument expressions are substituted textually; there is no
///   `sqrt` (BeatDrop's has one) and `get_fft_hz` assumes a 48 kHz capture (`/ 24000`).
/// * Not declared on purpose: `get_fft_peak*`, `get_wave*`, `sampler_wave`, `HAS_FFT_PEAK` (BeatDrop only) and `_c15..`
///   (never uploaded by MD3).
static MD3_PRELUDE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    let mut s = String::from("float4 _c14;\n");
    for (name, sel) in [
        ("mouse", ""),
        ("mouse_x", ".x"),
        ("mouse_y", ".y"),
        ("mouse_z", ".z"),
        ("mouse_w", ".w"),
        ("mouse_pos", ".xy"),
    ] {
        s.push_str(&format!("#define {name} _c14{sel}\n"));
    }
    // `qN` is component (N-1)%4 of register (N-1)/4; registers a..h hold q1..q32 (include.fx), i..p q33..q64
    s.push_str("float4 _qi, _qj, _qk, _ql, _qm, _qn, _qo, _qp;\n");
    for n in 33..=64u8 {
        let reg = char::from(b'a' + (n - 1) / 4);
        let comp = ["x", "y", "z", "w"][usize::from((n - 1) % 4)];
        s.push_str(&format!("#define q{n} _q{reg}.{comp}\n"));
    }
    // `_mxd3qxa.._d` / `_mxd3qsa.._c`: the audio-envelope / beat-latch float4s of the engine block, and the
    // `MXD3QX1..16` / `MXD3QS1..12` component macros of MD3's prelude.
    s.push_str("float4 _mxd3qxa, _mxd3qxb, _mxd3qxc, _mxd3qxd, _mxd3qsa, _mxd3qsb, _mxd3qsc;\n");
    for n in 1..=16usize {
        let reg = ["xa", "xb", "xc", "xd"][(n - 1) / 4];
        let comp = ["x", "y", "z", "w"][(n - 1) % 4];
        s.push_str(&format!("#define MXD3QX{n} _mxd3q{reg}.{comp}\n"));
    }
    for n in 1..=12usize {
        let reg = ["sa", "sb", "sc"][(n - 1) / 4];
        let comp = ["x", "y", "z", "w"][(n - 1) % 4];
        s.push_str(&format!("#define MXD3QS{n} _mxd3q{reg}.{comp}\n"));
    }
    s.push_str("sampler2D sampler_fft;\n");
    s.push_str("#define get_fft(pos) tex2D(sampler_fft, float2(clamp(pos, 0, 1), 0.5)).r\n");
    s.push_str("#define get_fft_hz(freq) get_fft(clamp((freq) / 24000.0, 0, 1))\n");
    s
});

/// One piece of BeatDrop's additions to `include.fx`, in file order.
struct BdItem {
    /// The name the piece declares or defines (`""`: always present). A user shader that declares or defines the same
    /// name keeps its own: BeatDrop's text for it is left out.
    name: &'static str,
    /// The text of `include.fx`, comments dropped.
    text: &'static str,
    /// A name of an earlier piece this one calls: it is left out with that piece (it would call the user's function,
    /// which is declared further down).
    uses: Option<&'static str>,
}

macro_rules! bd_define {
    ($name:literal, $def:literal) => {
        BdItem {
            name: $name,
            text: concat!("#define ", $name, " ", $def, "\n"),
            uses: None,
        }
    };
}

/// What BeatDrop's `include.fx` has on top of MilkDrop 2's (BeatDrop-Music-Visualizer, `include.fx`): the constants
/// `_c14` / `_c15` / `_c16` (lines 18-20), `aspect_sd` (104), the `mouse*` / `sysTime*` / `sysDate*` names over them
/// (119-135), the `SAMPLER*D` / `texture*D` / `tex1d` / `texcube` / `texCube` aliases and the `trunc` macro (142-155)
/// and the FFT / waveform samplers with `HAS_FFT_PEAK` and the `get_fft*` / `get_wave*` functions (187-231), as the file
/// has them. The extension block carries the values (`_c14` in `mx.mouse`, `_c15` / `_c16` in `mx.q_hi[0..2]`);
/// `aspect_sd` is `_c1`, which MilkDrop 2 already declares and the renderer uploads.
///
/// `sampler_fft` is `MY_FFT_SHADER_SAMPLES` x 2 and `sampler_wave` `NUM_WAVEFORM_SAMPLES` x 2 (`R32F`; row 0 left /
/// smoothed, row 1 right / peak hold): `v = .25` and `.75` are the row centres, `get_fft_hz` divides by 22050.
const BEATDROP_PRELUDE: &[BdItem] = &[
    BdItem {
        name: "",
        text: "float4 _c14;\nfloat4 _c15;\nfloat4 _c16;\n",
        uses: None,
    },
    bd_define!("aspect_sd", "_c1"),
    bd_define!("mouse", "_c14"),
    bd_define!("mouse_x", "_c14.x"),
    bd_define!("mouse_y", "_c14.y"),
    bd_define!("mouse_pos", "_c14.xy"),
    bd_define!("mouse_clicked", "_c14.z"),
    bd_define!("mouse_released", "_c14.w"),
    bd_define!("sysTime", "_c15"),
    bd_define!("sysDate", "_c16"),
    bd_define!("sysTimeHour", "_c15.x"),
    bd_define!("sysTimeMinute", "_c15.y"),
    bd_define!("sysTimeSecond", "_c15.z"),
    bd_define!("sysTimeTotalSeconds", "_c15.w"),
    bd_define!("sysDateYear", "_c16.x"),
    bd_define!("sysDateMonth", "_c16.y"),
    bd_define!("sysDateDay", "_c16.z"),
    bd_define!("sysDateWeekday", "_c16.w"),
    bd_define!("SAMPLER1D", "sampler1D"),
    bd_define!("SAMPLER2D", "sampler2D"),
    bd_define!("SAMPLER3D", "sampler3D"),
    bd_define!("texture1D", "tex1D"),
    bd_define!("texture2D", "tex2D"),
    bd_define!("texture3D", "tex3D"),
    BdItem {
        name: "trunc",
        text: "#define trunc(x) ((x) < 0 ? ceil((x)) : floor((x)))\n",
        uses: None,
    },
    bd_define!("tex1d", "tex1D"),
    bd_define!("texcube", "texCUBE"),
    bd_define!("texCube", "texCUBE"),
    BdItem {
        name: "",
        text: "sampler2D sampler_fft;\n",
        uses: None,
    },
    bd_define!("HAS_FFT_PEAK", "1"),
    BdItem {
        name: "get_fft",
        text: "float get_fft(float pos) {\n    return sqrt(tex2D(sampler_fft, float2(saturate(pos), .25)).x);\n}\n",
        uses: None,
    },
    BdItem {
        name: "get_fft_hz",
        text: "float get_fft_hz(float freq) {\n    return get_fft(freq / 22050.0);\n}\n",
        uses: Some("get_fft"),
    },
    BdItem {
        name: "get_fft_peak",
        text: "float get_fft_peak(float pos) {\n    return sqrt(tex2D(sampler_fft, float2(saturate(pos), 0.75)).x);\n}\n",
        uses: None,
    },
    BdItem {
        name: "get_fft_peak_hz",
        text: "float get_fft_peak_hz(float freq) {\n    return get_fft_peak(freq / 22050.0);\n}\n",
        uses: Some("get_fft_peak"),
    },
    BdItem {
        name: "",
        text: "sampler2D sampler_wave;\n",
        uses: None,
    },
    BdItem {
        name: "get_wave",
        text: "float get_wave(float pos) {\n    float left = tex2D(sampler_wave, float2(saturate(pos), 0.25)).x;\n    float right = tex2D(sampler_wave, float2(saturate(pos), 0.75)).x;\n    return (left + right) * 0.5;\n}\n",
        uses: None,
    },
    BdItem {
        name: "get_wave_left",
        text: "float get_wave_left(float pos) {\n    return tex2D(sampler_wave, float2(saturate(pos), 0.25)).x;\n}\n",
        uses: None,
    },
    BdItem {
        name: "get_wave_right",
        text: "float get_wave_right(float pos) {\n    return tex2D(sampler_wave, float2(saturate(pos), 0.75)).x;\n}\n",
        uses: None,
    },
];

/// Whether comment-free `text` declares or defines `name`: a type keyword or `define` directly (whitespace only)
/// before it (`float name`, `void name`, `#define name`), unlike a constructor call `float3(name, ..)`.
fn user_declares(text: &str, name: &str) -> bool {
    let ids = identifiers(text);
    let at = |s: &str| s.as_ptr() as usize - text.as_ptr() as usize;
    ids.iter().enumerate().any(|(k, id)| {
        *id == name
            && k > 0
            && matches!(
                ids[k - 1],
                "define"
                    | "void"
                    | "float"
                    | "float2"
                    | "float3"
                    | "float4"
                    | "int"
                    | "half"
                    | "sampler"
                    | "sampler2D"
            )
            && text[at(ids[k - 1]) + ids[k - 1].len()..at(id)]
                .chars()
                .all(char::is_whitespace)
    })
}

/// The BeatDrop prelude for a shader whose comment-free text is `user`: [`BEATDROP_PRELUDE`] without the names (and
/// the helpers built on them) that `user` declares or defines itself, so a shader that has its own `get_fft` or a local
/// `mouse` keeps working. (BeatDrop's D3DX compile would reject such a shader.)
fn beatdrop_prelude(user: &str) -> String {
    let mut s = String::new();
    let mut left_out: Vec<&str> = Vec::new();
    for item in BEATDROP_PRELUDE {
        if !item.name.is_empty()
            && (user_declares(user, item.name) || item.uses.is_some_and(|u| left_out.contains(&u)))
        {
            left_out.push(item.name);
            continue;
        }
        s.push_str(item.text);
    }
    s
}

/// The whole BeatDrop prelude: the names it declares count as declared for [`implicit_declarations`].
static BEATDROP_FULL: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| beatdrop_prelude(""));

/// The complete HLSL text MD2 hands to `D3DXCompileShader` (entry point `PS`):
/// comment-stripped include.fx + per-kind `#define`s + the user shader with the `shader_body`
/// surgery applied.
///
/// Errors with [`TranslateError::Wrap`] when `shader_body`, its opening `{` or the closing `}` is missing.
pub fn md2_wrapped_hlsl(kind: PassKind, user: &str) -> Result<String, TranslateError> {
    wrapped_with(kind, user, Prelude::None, false)
}

/// [`md2_wrapped_hlsl`] for BeatDrop's shader inputs: BeatDrop's additions to `include.fx` (`_c14` mouse, `_c15`
/// `hour, minute, second, totalSeconds`, `_c16` `year, month, day, weekday`, `aspect_sd`, the `mouse*` / `sysTime*` /
/// `sysDate*` macros, the `SAMPLER*D` / `texture*D` / `tex1d` / `texcube` / `texCube` aliases, the `trunc` macro,
/// `sampler_fft` / `sampler_wave`, `HAS_FFT_PEAK` and `get_fft`, `get_fft_hz`, `get_fft_peak`,
/// `get_fft_peak_hz`, `get_wave`, `get_wave_left`, `get_wave_right`) sit between the comment-stripped include.fx and the
/// per-pass `#define`s. A name the user shader declares itself is left out. Translate the result with
/// [`translate_wrapped`](crate::translate_wrapped) and `Options { beatdrop: true, .. }`.
pub fn beatdrop_wrapped_hlsl(kind: PassKind, user: &str) -> Result<String, TranslateError> {
    wrapped_with(kind, user, Prelude::BeatDrop, false)
}

/// [`md2_wrapped_hlsl`] for MilkDrop 3: the MD3 prelude (`_c14`/`mouse*`, `_qi.._qp`/`q33..q64`, `sampler_fft`,
/// `get_fft`, `get_fft_hz`) sits between the comment-stripped include.fx and the per-pass `#define`s, as in MD3 3.37.
/// Translate the result with [`translate_wrapped`](crate::translate_wrapped) and `Options { md3: true, .. }`.
pub fn md3_wrapped_hlsl(kind: PassKind, user: &str) -> Result<String, TranslateError> {
    wrapped_with(kind, user, Prelude::Md3, false)
}

/// The wrapper of either flavour: `md3` adds the MD3 prelude, `projectm` makes the shader return alpha `1.0` like
/// projectM instead of MD2's `_vDiffuse.w`. This is what [`translate`](crate::translate) uses for its `Options`.
pub fn wrapped_hlsl(
    kind: PassKind,
    user: &str,
    md3: bool,
    projectm: bool,
) -> Result<String, TranslateError> {
    wrapped_with(kind, user, md3.into(), projectm)
}

/// [`wrapped_hlsl`] with the prelude as an enum.
pub(crate) fn wrapped_with(
    kind: PassKind,
    user: &str,
    prelude: Prelude,
    projectm: bool,
) -> Result<String, TranslateError> {
    // lines are joined with LINEFEED_CONTROL_CHAR (1) in MD2 and converted to CRLF
    let user = user.replace('\u{1}', "\n").replace("\r\n", "\n");
    let mut text = strip_comments(INCLUDE_FX);
    if !text.ends_with('\n') {
        text.push('\n');
    }
    let stripped = strip_comments(&user);
    match prelude {
        Prelude::Md3 => text.push_str(&MD3_PRELUDE),
        Prelude::BeatDrop => text.push_str(&beatdrop_prelude(&stripped)),
        Prelude::None => {}
    }
    text.push_str(match kind {
        PassKind::Warp => WARP_DEFINES,
        PassKind::Comp => COMP_DEFINES,
    });
    let params = match kind {
        PassKind::Warp => WARP_PARAMS,
        PassKind::Comp => COMP_PARAMS,
    };
    let s = stripped.as_str();
    let pos = s
        // plain substring search, like MD2's `strstr`: no word-boundary check
        .find("shader_body")
        .ok_or_else(|| TranslateError::Wrap("no `shader_body` found".into()))?;
    // replace "shader_body" with spaces, then insert "void PS( params )\n"
    let before = &s[..pos];
    let after = &s[pos + "shader_body".len()..];
    let mut body = String::new();
    body.push_str(before);
    body.push_str(&" ".repeat("shader_body".len()));
    body.push_str(&format!("void PS( {params} )\n"));
    let header_len = body.len();
    body.push_str(after);
    // first '{' after the inserted header
    let brace = body[header_len - 1..].find('{').map(|i| i + header_len - 1);
    let brace = brace.ok_or_else(|| TranslateError::Wrap("no `{` after shader_body".into()))?;
    let (head, rest) = body.split_at(brace + 1);
    let mut out = String::from(head);
    out.push_str(FIRST_LINE);
    out.push('\n');
    // last '}' in what follows; everything from it on is replaced by " <last line>\n}\n"
    let last = rest
        .rfind('}')
        .ok_or_else(|| TranslateError::Wrap("no closing `}` in shader".into()))?;
    out.push_str(&rest[..last]);
    let last_line = if projectm {
        LAST_LINE_PROJECTM
    } else {
        LAST_LINE_MD2
    };
    out.push_str(&format!(" {last_line}\n}}\n"));
    text.push_str(&out);
    Ok(text)
}

/// `CPlugin::GenWarpPShaderText`: text MD2 synthesizes for a warp shader when the preset has a
/// pixel-shader version but no `warp_N` lines.
pub fn default_warp_shader(decay: f32, wrap: bool) -> String {
    let mut s = String::from("shader_body\n{\n");
    s.push_str("    // sample previous frame\n");
    s.push_str(&format!(
        "    ret = tex2D( sampler{}_main, uv ).xyz;\n",
        if wrap { "" } else { "_fc" }
    ));
    s.push_str("    \n    // darken (decay) over time\n");
    s.push_str(&format!(
        "    ret *= {:.2}; //or try: ret -= 0.004;\n",
        decay
    ));
    s.push_str("}\n");
    s
}

/// `CPlugin::GenCompPShaderText`: text MD2 synthesizes for a composite shader when the preset has
/// a pixel-shader version but no `comp_N` lines. `ve_orient` is `nVideoEchoOrientation`.
///
/// With `md3_effects` the text follows MilkDrop 3 3.37 (docs/md3.md, shader inputs): `brighten` is
/// `ret = sqrt(ret)` (MD2: `1 - (1-ret)*(1-ret)`) and `solarize` is `ret*(1-ret)*4` (MD2: `*2`).
#[allow(clippy::too_many_arguments)]
pub fn default_comp_shader(
    brightness: f32,
    ve_alpha: f32,
    ve_zoom: f32,
    ve_orient: i32,
    hue_shader: f32,
    brighten: bool,
    darken: bool,
    solarize: bool,
    invert: bool,
    md3_effects: bool,
) -> String {
    let mut s = String::from("shader_body\n{\n");
    if ve_alpha > 0.001 {
        let ox = if ve_orient % 2 != 0 { -1 } else { 1 };
        let oy = if ve_orient >= 2 { -1 } else { 1 };
        s.push_str(&format!(
            "    float2 uv_echo = (uv - 0.5)*{:.3}*float2({},{}) + 0.5;\n",
            1.0 / ve_zoom,
            ox,
            oy
        ));
        s.push_str("    ret = lerp( tex2D(sampler_main, uv).xyz, \n");
        s.push_str("                tex2D(sampler_main, uv_echo).xyz, \n");
        s.push_str(&format!("                {:.2} \n", ve_alpha));
        s.push_str("              ); //video echo\n");
        s.push_str(&format!("    ret *= {:.2}; //gamma\n", brightness));
    } else {
        s.push_str("    ret = tex2D(sampler_main, uv).xyz;\n");
        s.push_str(&format!("    ret *= {:.2}; //gamma\n", brightness));
    }
    if hue_shader >= 1.0 {
        s.push_str("    ret *= hue_shader; //old hue shader effect\n");
    } else if hue_shader > 0.001 {
        s.push_str(&format!(
            "    ret *= {:.2} + {:.2}*hue_shader; //old hue shader effect\n",
            1.0 - hue_shader,
            hue_shader
        ));
    }
    if brighten {
        s.push_str(if md3_effects {
            "    ret = sqrt(ret); //brighten\n"
        } else {
            "    ret = 1 - (1-ret) * (1-ret); //brighten\n"
        });
    }
    if darken {
        s.push_str("    ret *= ret; //darken\n");
    }
    if solarize {
        s.push_str(if md3_effects {
            "    ret = ret*(1-ret)*4; //solarize\n"
        } else {
            "    ret = ret*(1-ret)*2; //solarize\n"
        });
    }
    if invert {
        s.push_str("    ret = 1 - ret; //invert\n");
    }
    s.push_str("}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::strip_comments;

    #[test]
    fn strip_comments_matches_md2() {
        assert_eq!(strip_comments("a // c\nb"), "a \nb");
        assert_eq!(strip_comments("a /* c\nc2 */ b"), "a  b");
        // quirk: `/*/` is a complete comment in MD2's state machine
        assert_eq!(strip_comments("a /*/ b"), "a  b");
        assert_eq!(strip_comments("x"), "x");
    }

    /// projectM's shaders always return alpha 1; MD2's return the vertex alpha.
    #[test]
    fn final_alpha_follows_the_flavour() {
        use super::{PassKind, wrapped_hlsl};
        let src = "shader_body\n{\n ret = 1;\n}\n";
        let pm = wrapped_hlsl(PassKind::Comp, src, false, true).unwrap();
        assert!(pm.contains("float4(ret.xyz, 1.0)") && !pm.contains("_vDiffuse.w"));
        let md2 = wrapped_hlsl(PassKind::Comp, src, false, false).unwrap();
        assert!(md2.contains("float4(ret.xyz, _vDiffuse.w)"));
    }
}
