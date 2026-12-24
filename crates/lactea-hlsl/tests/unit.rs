//! Unit tests: MD2 text wrapping, default shaders, sampler rules, error handling, robustness.
mod common;

use common::*;
use lactea_abi::*;
use lactea_hlsl::*;

fn tr(kind: PassKind, body: &str) -> Translated {
    trg(kind, "", body)
}

fn trg(kind: PassKind, globals: &str, body: &str) -> Translated {
    let src = format!("{globals}\nshader_body\n{{\n{body}\n}}\n");
    let t = translate(kind, &src, &Options::default()).unwrap_or_else(|e| panic!("{e}\n{body}"));
    naga_validate(&t.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", t.wgsl));
    t
}

#[test]
fn wrapper_follows_load_shader_from_memory() {
    let w = md2_wrapped_hlsl(
        PassKind::Warp,
        "sampler foo;\nshader_body\n{\n  ret = 1;\n}\ntrailing junk",
    )
    .unwrap();
    // include.fx is pasted first, then the warp defines, then the user text
    let i_inc = w.find("float4   rand_frame").unwrap();
    let i_def = w.find("#define uv_orig _uv.zw").unwrap();
    let i_usr = w.find("sampler foo;").unwrap();
    assert!(i_inc < i_def && i_def < i_usr);
    // `shader_body` becomes the PS header, `float3 ret = 0;` is injected after the first `{`
    assert!(w.contains("void PS( float4 _vDiffuse : COLOR, float4 _uv : TEXCOORD0, float2 _rad_ang : TEXCOORD1, out float4 _return_value : COLOR0 )"));
    assert!(w.contains("{    float3 ret = 0;\n"));
    // everything from the last `}` on is replaced by the return statement
    assert!(w.contains("_return_value = float4(ret.xyz, _vDiffuse.w);\n}\n"));
    assert!(!w.contains("trailing junk"));
    // composite: uv_orig is uv (MD2 [sic]), hue_shader = _vDiffuse.xyz, _uv is a float2
    let c = md2_wrapped_hlsl(PassKind::Comp, "shader_body { ret = hue_shader; }").unwrap();
    assert!(c.contains("#define uv_orig _uv.xy") && c.contains("#define hue_shader _vDiffuse.xyz"));
    assert!(c.contains("float2 _uv : TEXCOORD0"));
}

#[test]
fn wrapper_errors_like_md2() {
    assert!(matches!(
        md2_wrapped_hlsl(PassKind::Warp, "float4 x;"),
        Err(TranslateError::Wrap(_))
    ));
    assert!(matches!(
        md2_wrapped_hlsl(PassKind::Warp, "shader_body"),
        Err(TranslateError::Wrap(_))
    ));
    assert!(matches!(
        md2_wrapped_hlsl(PassKind::Warp, "shader_body {"),
        Err(TranslateError::Wrap(_))
    ));
}

#[test]
fn default_shader_texts() {
    let w = default_warp_shader(0.98, true);
    assert!(w.contains("ret = tex2D( sampler_main, uv ).xyz;") && w.contains("ret *= 0.98;"));
    assert!(default_warp_shader(0.9, false).contains("sampler_fc_main"));
    let c = default_comp_shader(1.0, 0.0, 1.0, 0, 0.0, false, false, false, false, false);
    assert!(c.contains("ret = tex2D(sampler_main, uv).xyz;") && c.contains("ret *= 1.00; //gamma"));
    let c = default_comp_shader(1.5, 0.5, 2.0, 3, 0.5, true, true, true, true, false);
    assert!(c.contains("float2 uv_echo = (uv - 0.5)*0.500*float2(-1,-1) + 0.5;"));
    assert!(c.contains("ret *= 0.50 + 0.50*hue_shader;") && c.contains("//invert"));
    // all variants translate
    for (a, d) in [(0.0, 0.0), (0.4, 1.0), (0.4, 0.3)] {
        let txt = default_comp_shader(1.2, a, 1.1, 1, d, true, false, true, false, false);
        translate(PassKind::Comp, &txt, &Options::default()).unwrap();
    }
    for wrap in [true, false] {
        let t = translate(
            PassKind::Warp,
            &default_warp_shader(0.97, wrap),
            &Options::default(),
        )
        .unwrap();
        assert_eq!(t.interface.textures.len(), 1);
        assert_eq!(
            t.interface.textures[0].address,
            if wrap { Address::Wrap } else { Address::Clamp }
        );
    }
}

#[test]
fn interface_samplers_texsize_and_blur_level() {
    let t = trg(
        PassKind::Warp,
        "sampler sampler_pw_noise_lq; sampler2D sampler_rand01_smalltiled; float4 texsize_rand01; float4 texsize_clouds; sampler sampler_fw_clouds;",
        "ret = tex2D(sampler_pw_noise_lq, uv*texsize_rand01.zw).xyz + tex2D(sampler_rand01_smalltiled, uv).xyz + GetBlur3(uv) + tex2D(sampler_fw_clouds, uv*texsize_clouds.zw).xyz;",
    );
    let names: Vec<&str> = t
        .interface
        .textures
        .iter()
        .map(|b| b.hlsl_name.as_str())
        .collect();
    // blur3 is an include.fx sampler (declared first), user samplers follow in declaration order
    assert_eq!(
        names,
        [
            "sampler_blur3",
            "sampler_pw_noise_lq",
            "sampler_rand01_smalltiled",
            "sampler_fw_clouds"
        ]
    );
    assert_eq!(t.interface.max_blur_level, 3);
    assert_eq!(t.texsize_params, ["texsize_rand01", "texsize_clouds"]);
    assert_eq!(
        t.interface.texsize_slots,
        [
            TexSource::User("rand01_smalltiled".into()),
            TexSource::User("clouds".into())
        ]
    );
    // WGSL bindings follow the ABI
    for i in 0..4u32 {
        assert!(t.wgsl.contains(&format!(
            "@group(1) @binding({}) var tex_",
            texture_binding(i)
        )));
        assert!(t.wgsl.contains(&format!(
            "@group(1) @binding({}) var smp_",
            sampler_binding(i)
        )));
    }
    assert!(t.wgsl.contains("pu.texsize[0]") && t.wgsl.contains("pu.texsize[1]"));
}

#[test]
fn unused_samplers_are_not_bound() {
    let t = trg(
        PassKind::Warp,
        "sampler sampler_pw_noise_lq; float4 texsize_foo;",
        "ret = tex2D(sampler_main, uv).xyz;",
    );
    assert_eq!(t.interface.textures.len(), 1);
    assert!(t.interface.texsize_slots.is_empty());
}

/// projectM declares every `sampler_<name>` / `texsize_<name>` a shader mentions (`GetReferencedSamplers`); MD2 would
/// reject the undeclared identifiers. Regression: M0Rf30 - Nebula Forge (`tex2D(sampler_pw_noise_lq, ..)`, no declaration).
#[test]
fn undeclared_samplers_are_declared_like_projectm() {
    let t = trg(
        PassKind::Comp,
        "",
        "float4 rn = tex2D(sampler_pw_noise_lq, (uv + 0.5) / 256.0); float v = tex3D(sampler_noisevol_hq, float3(uv, 0.5)).x;
         ret = rn.xyz * v + tex2D(sampler_fw_clouds, uv * texsize_clouds.zw).xyz; // sampler_fw_commented
        ",
    );
    let names: Vec<&str> = t
        .interface
        .textures
        .iter()
        .map(|b| b.hlsl_name.as_str())
        .collect();
    assert!(names.contains(&"sampler_pw_noise_lq") && names.contains(&"sampler_noisevol_hq"));
    assert!(names.contains(&"sampler_fw_clouds") && !names.contains(&"sampler_fw_commented"));
    let n = t
        .interface
        .textures
        .iter()
        .find(|b| b.hlsl_name == "sampler_pw_noise_lq")
        .unwrap();
    assert_eq!(
        (n.source.clone(), n.filter, n.address),
        (TexSource::Noise(NoiseTex::Lq), Filter::Point, Address::Wrap)
    );
    assert_eq!(t.texsize_params, ["texsize_clouds"]);
}

#[test]
fn include_fx_register_mapping() {
    let t = tr(
        PassKind::Warp,
        "float t = time + q5 + q32 + bass_att + mip_avg + blur2_min; float4 r = rand_frame + rand_preset + roam_cos + aspect + texsize + texsize_noise_lq + texsize_noisevol_hq;
         float3 p = mul(float4(uv,0,1), rot_s1) + mul(float4(uv,0,1), rot_uf4) + mul(float4(uv,0,1), rot_rand3);
         ret = t * r.xyz + p;",
    );
    let wgsl = t.wgsl.replace(['(', ')'], "");
    for needle in [
        "mu.c[4].x",
        "mu.q[1].x",
        "mu.q[7].w",
        "mu.c[4].x",
        "mu.c[12].z",
        "mu.c[13].x",
        "mu.rand_frame",
        "mu.rand_preset",
        "mu.c[8]",
        "mu.c[0]",
        "mu.c[7]",
        "mu.texsize_noise[0]",
        "mu.texsize_noise[5]",
        "mu.rot[0]",
        "mu.rot[19]",
        "mu.rot[22]",
    ] {
        assert!(wgsl.contains(needle), "missing {needle}:\n{}", t.wgsl);
    }
}

#[test]
fn comp_uses_uv_for_uv_orig_and_hue_shader() {
    let t = tr(
        PassKind::Comp,
        "ret = hue_shader * tex2D(sampler_main, uv_orig).xyz;",
    );
    assert!(t.wgsl.contains("in.uv.xy"));
    let w = tr(PassKind::Warp, "ret = tex2D(sampler_main, uv_orig).xyz;");
    assert!(w.wgsl.contains(".zw"));
    // hue_shader does not exist in warp shaders
    assert!(
        translate(
            PassKind::Warp,
            "shader_body { ret = hue_shader; }",
            &Options::default()
        )
        .is_err()
    );
}

#[test]
fn errors_are_reported_not_panicked() {
    let o = Options::default();
    assert!(matches!(
        translate(PassKind::Warp, "shader_body { ret = foo; }", &o),
        Err(TranslateError::Type(_))
    ));
    assert!(matches!(
        translate(PassKind::Warp, "shader_body { ret = ; }", &o),
        Err(TranslateError::Parse(_))
    ));
    assert!(matches!(
        translate(PassKind::Warp, "shader_body { ret = frobnicate(uv); }", &o),
        Err(TranslateError::Unsupported(_))
    ));
    assert!(matches!(
        translate(PassKind::Warp, "#if 1\nshader_body { ret = 1; }", &o),
        Err(TranslateError::Preprocess(_))
    ));
    assert!(matches!(
        translate(PassKind::Warp, "no body here", &o),
        Err(TranslateError::Wrap(_))
    ));
    // `float3 = float2` would need to invent a component
    assert!(
        translate(
            PassKind::Warp,
            "shader_body { float3 a = uv; ret = a; }",
            &o
        )
        .is_err()
    );
}

#[test]
fn preprocessor_subset() {
    let t = trg(
        PassKind::Warp,
        "#define K 3\n#define SQ(x) ((x)*(x))\n#define MyGet GetPixel\n#define sampler_pic sampler_cells\nsampler sampler_cells;\n#if 0\n ERROR_NOT_SEEN\n#else\n#ifdef K\n#undef K\n#define K 5\n#endif\n#endif",
        "#if K == 5 && defined(SQ)\nret = MyGet(uv) * SQ(K) + tex2D(sampler_pic, uv).xyz;\n#endif",
    );
    assert!(t.wgsl.contains("25.0f") || t.wgsl.contains("5.0f"));
    assert!(
        t.interface
            .textures
            .iter()
            .any(|b| b.hlsl_name == "sampler_cells" && b.source == TexSource::User("cells".into()))
    );
}

#[test]
fn translation_is_deterministic() {
    let src = "float2 f(float2 a){ return a*2; }\nshader_body { ret = tex2D(sampler_main, f(uv)).xyz * sin(time); }";
    let a = translate(PassKind::Warp, src, &Options::default()).unwrap();
    let b = translate(PassKind::Warp, src, &Options::default()).unwrap();
    assert_eq!(a.wgsl, b.wgsl);
    assert_eq!(a.interface, b.interface);
}

#[test]
fn derivative_uniformity_directive_is_optional() {
    let src = "shader_body { ret = tex2D(sampler_main, uv).xyz; }";
    let on = translate(PassKind::Warp, src, &Options::default()).unwrap();
    assert!(
        on.wgsl
            .starts_with("diagnostic(off, derivative_uniformity);")
    );
    let mut no_diag = Options::default();
    no_diag.derivative_uniformity_off = false;
    let off = translate(PassKind::Warp, src, &no_diag).unwrap();
    assert!(!off.wgsl.contains("diagnostic"));
}

/// Mutated corpus shaders (truncated / with deleted characters) must produce errors, never panics.
#[test]
fn malformed_input_never_panics() {
    // the corpus is not installed everywhere (CI): shaders that cover the grammar are always mutated
    const SEEDS: [&str; 3] = [
        "#define K 3\n#define SQ(x) ((x)*(x))\nsampler sampler_cells;\nuniform float4 texsize_cells;\n\
         static const float2 dz[2] = { float2(1, 0), float2(0, 1) };\n\
         float3 pick(float2 p, inout float w) { w += SQ(p.x); return tex2D(sampler_cells, p).xyz; }\n\
         shader_body {\n  float w = 0;\n  for (int i = 0; i < K; i++) ret += pick(uv + dz[i % 2] * texsize.zw, w);\n\
           ret = lerp(ret, GetBlur1(uv), saturate(w)) - 0.004;\n}",
        "#if 0\n junk\n#elif defined(GetMain)\n#undef GetMain\n#endif\nfloat2x2 rot2;\n\
         shader_body {\n  float2x2 m = float2x2(cos(time), -sin(time), sin(time), cos(time));\n\
           float2 p = mul(m, uv - 0.5) * aspect.xy;\n  int n = 0;\n  while (n < 4) { p = abs(p) / dot(p, p) - 0.7; n++; if (p.x > 9) break; }\n\
           ret = p.xyx * float3(1, 0.5, .25);\n  ret.yz *= (rad > 0.5) ? ang : -bass_att;\n}",
        "float3 g = 1.5e-1;\nmatrix<float, 3, 3> m3;\nstatic float3 sb = 0;\n\
         shader_body {\n  float sa = q1; sb = tex3D(sampler_noisevol_lq, float3(uv, time)).xyz;\n\
           do { sa -= 1; } while (sa > 0);\n  float v[3]; v[0] = v[1] = sa; v[2] = fmod(roam_cos.x, 2);\n\
           ret = pow(sb, g) * (float3)v[2] + (_qa.x == 0 && !(v[1] >= 1) || rand_preset.x < 1);\n}",
    ];
    let mut cases: Vec<(PassKind, String, usize)> = Vec::new();
    for seed in SEEDS {
        for kind in [PassKind::Warp, PassKind::Comp] {
            translate(kind, seed, &Options::default()).unwrap_or_else(|e| panic!("{e}\n{seed}"));
            cases.push((kind, seed.to_string(), 200));
        }
    }
    for c in corpus_cases().into_iter().step_by(7) {
        cases.push((c.kind, c.text, 3));
    }
    let mut rng = common::gpu::Rng(0xfeed);
    let mut inputs: Vec<(PassKind, String)> = Vec::new();
    for (kind, text, rounds) in cases {
        let chars: Vec<char> = text.chars().collect();
        if chars.len() < 4 {
            continue;
        }
        for _ in 0..rounds {
            let cut = (rng.next() as usize) % chars.len();
            inputs.push((kind, chars[..cut].iter().collect()));
            let mut m = chars.clone();
            for _ in 0..3 {
                let k = (rng.next() as usize) % m.len();
                m.remove(k);
            }
            inputs.push((kind, m.iter().collect()));
            let mut m = chars.clone();
            let k = (rng.next() as usize) % m.len();
            m[k] = ['(', ')', '{', '}', ';', '.', ',', '[', '*', '#'][(rng.next() % 10) as usize];
            inputs.push((kind, m.iter().collect()));
        }
    }
    let panics = par_map(&inputs, |(k, s)| {
        let r = std::panic::catch_unwind(|| {
            let _ = translate(*k, s, &Options::default());
        });
        r.is_err().then(|| s.chars().take(200).collect::<String>())
    });
    let bad: Vec<_> = panics.into_iter().flatten().collect();
    assert!(
        bad.is_empty(),
        "{} panics, first input:\n{}",
        bad.len(),
        bad[0]
    );
}

/// projectM's hlslparser lowers float `%` and `fmod` to GLSL `mod` (`x - y*floor(x/y)`); HLSL truncates.
/// `Options::floor_mod` selects the former; integer `%` keeps its truncated semantics either way.
#[test]
fn floor_mod_option_selects_glsl_mod_for_floats() {
    let src = "shader_body { float a = uv.x * 8 - 4; ret.x = (a % 2.0) * 0.25; ret.y = fmod(a, 3.0) * 0.25; int i = (int)a; ret.z = (i % 2) * 0.25; }";
    let hlsl = translate(PassKind::Warp, src, &Options::default()).unwrap();
    let mut gl = Options::default();
    gl.floor_mod = true;
    let glsl = translate(PassKind::Warp, src, &gl).unwrap();
    naga_validate(&hlsl.wgsl).unwrap();
    naga_validate(&glsl.wgsl).unwrap();
    assert!(
        !hlsl.wgsl.contains("floor("),
        "HLSL semantics must not use floor"
    );
    assert_eq!(
        glsl.wgsl.matches("floor(").count(),
        2,
        "the float `%` and `fmod` use floor, the int `%` does not:\n{}",
        glsl.wgsl
    );
}

fn flavored(body: &str) -> String {
    let src = format!("shader_body {{ {body} }}");
    let mut opts = Options::default();
    opts.projectm_flavor = true;
    let t = translate(PassKind::Comp, &src, &opts).unwrap_or_else(|e| panic!("{e}\n{body}"));
    naga_validate(&t.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", t.wgsl));
    t.wgsl
}

fn plain(body: &str) -> String {
    tr(PassKind::Comp, body).wgsl
}

/// Regression (`Flexi + bdrv - what to do [Phat edit]`, comp final 26 -> 99 dB): projectM's hlslparser resets the
/// operator priority after `(float2(..) ..)` and keeps swallowing every following operator, so
/// `a * (float2(..) + 1) - c` is `a * ((float2(..) + 1) - c)`.
#[test]
fn hlslparser_paren_constructor_priority_reset() {
    let body = "float2 a = uv - 0.5; float2 r = a / (float2(0.1, 0.2) + 0.5) - float2(0.0, 0.05); ret = float3(r, 0);";
    let pm = flavored(body);
    let std = plain(body);
    assert!(
        pm.contains("+ 0.5f) - vec2<f32>(0.0f, 0.05f)))"),
        "the subtraction must end up inside the multiplication's right operand:\n{pm}"
    );
    assert!(
        std.contains("+ 0.5f)) - vec2<f32>(0.0f, 0.05f))"),
        "textbook precedence subtracts after the product:\n{std}"
    );
}

/// Regression (`martin - organic light`, comp final 36 -> 99 dB): a variable that is read before it is written is
/// undefined, and Mesa's `nir_opt_undef` turns an undefined value used only by float arithmetic into NaN
/// (`max(x, NaN)` is `x`). `uv3 = .4 * cos(42 * uv3)`: the read is a `cos` operand -> NaN; a read that feeds a vector
/// constructor keeps the undefined value (default 0).
#[test]
fn undefined_variable_read_by_float_alu_is_nan_for_projectm() {
    let alu = "float2 u; u = .4 * cos(42 * u) + 0.1; ret = float3(u, 0);";
    let pm = flavored(alu);
    assert!(
        pm.contains("g_nan_bits"),
        "an ALU-only read of an undefined variable must start as NaN:\n{pm}"
    );
    let std = plain(alu);
    assert!(
        !std.contains("g_nan_bits"),
        "MilkDrop 2 semantics keep the zero default:\n{std}"
    );
    let ctor = "float2 u; float2 v = float2(u.x, 0.5); ret = float3(v, 0);";
    assert!(
        !flavored(ctor).contains("g_nan_bits"),
        "a vector-constructor use keeps the undef (not NaN)"
    );
    let defined = "float2 u = 0; u = .4 * cos(42 * u); ret = float3(u, 0);";
    assert!(!flavored(defined).contains("g_nan_bits"));
}

/// hlslparser: a cast parses `ParseExpression` after it, so `(int)x + 0.5` is `(int)(x + 0.5)`.
#[test]
fn hlslparser_cast_swallows_the_rest_of_the_expression() {
    let body = "float x = uv.x * 4; ret = (int)x + 0.5;";
    let pm = flavored(body);
    let std = plain(body);
    assert!(pm.contains("trunc((x_") && pm.contains(" + 0.5f)"), "{pm}");
    assert!(!std.contains("trunc((x_"), "{std}");
}

/// Regression (`The Waterfowl In The Rain`, `Starcraft (Distorted)`: NaN texture coordinates): asin / acos outside
/// [-1, 1] follow hlslparser's polynomial, not NaN.
#[test]
fn hlslparser_asin_acos_outside_unit_range() {
    let body = "ret = float3(asin(uv.x * 3), acos(uv.y * 3), 0);";
    let pm = flavored(body);
    assert!(pm.contains("0.39269908169872415f"), "{pm}");
    assert!(
        pm.contains("select(asin(") && pm.contains("select(acos("),
        "{pm}"
    );
    assert!(!plain(body).contains("select(asin("));
}

/// hlslparser prints float literals with 6 significant digits (`ostream << float`), the GLSL compiler parses that.
#[test]
fn hlslparser_float_literals_have_six_digits() {
    let body = "ret = uv.y - 0.4941668 + 0.00012345678 + 123456.789;";
    let pm = flavored(body);
    assert!(pm.contains("0.494167f"), "{pm}");
    assert!(pm.contains("0.000123457f"), "{pm}");
    assert!(pm.contains("123457.0f"), "{pm}");
    let std = plain(body);
    assert!(std.contains("0.4941668f"), "{std}");
}

/// Regression (`LuxXx - Done For the Night ii`, comp final 17 -> 98 dB): `v * x / float2(0, -1)` has a literal zero
/// divisor component; the GL oracle evaluates `0 / 0` to NaN there, so does the flavored translation.
#[test]
fn hlslparser_zero_literal_divisor_yields_nan() {
    let body = "float2 u = float2(0, -1) * texsize.zw / float2(0, -1); ret = float3(uv + u, 0);";
    let pm = flavored(body);
    assert!(pm.contains("bitcast<f32>"), "{pm}");
    assert!(!plain(body).contains("bitcast<f32>"));
}

#[test]
fn default_options_keep_textbook_hlsl_parsing() {
    // nothing of the flavor leaks into the default translation
    let t = plain("ret = (uv.x * (float2(1, 2) + 1) - 0.25).xxx;");
    assert!(t.contains("- 0.25f"), "{t}");
}

/// projectM compiles with `Flag_AlternateNanPropagation`: binary `*` is `mult()` (0 * inf = 0, no fused multiply-add),
/// `*=` and `mul()` stay plain products.
#[test]
fn hlslparser_binary_mul_is_mult() {
    let body = "float a = uv.x * uv.y; a *= 2; ret = a + mul(uv.x, 3);";
    let pm = flavored(body);
    assert_eq!(pm.matches("select((").count(), 1, "{pm}");
    assert!(!plain(body).contains("select(("));
}

/// Translate with the projectM flavour and Mesa's varying fold.
fn folded(kind: PassKind, body: &str) -> Translated {
    let src = format!("shader_body {{ {body} }}");
    let mut opts = Options::default();
    opts.projectm_flavor = true;
    opts.gl_varying_fold = true;
    let t = translate(kind, &src, &opts).unwrap_or_else(|e| panic!("{e}\n{body}"));
    naga_validate(&t.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", t.wgsl));
    t
}

/// `interpolated input + uniform` is moved into the vertex stage by `nir_opt_varyings`; the fragment stage reads the
/// sum as a varying (`Flexi + Martin - dive`: `z = 3 / (uv.y - (1 - h))`, final 29 -> 99 dB).
#[test]
fn gl_varying_fold_moves_interpolated_sums_into_the_vertex_stage() {
    let t = folded(
        PassKind::Comp,
        "float2 c = uv - float2(0.5, 1 - q9); ret = 3 / c.y;",
    );
    assert_eq!(t.folds.len(), 1, "only c.y is used:\n{}", t.wgsl);
    let f = &t.folds[0];
    assert!(f.starts_with(
        "fn fold_0(vs_uv: vec4<f32>, vs_rad_ang: vec2<f32>, vs_diffuse: vec4<f32>) -> f32"
    ));
    assert!(f.contains("vs_uv.y") && f.contains("mu.q["), "{f}");
    assert!(
        t.wgsl.contains("@location(3) fold0: vec4<f32>,") && t.wgsl.contains("g_fold0.x"),
        "{}",
        t.wgsl
    );
    // the same expression twice is one instruction (CSE)
    let twice = folded(
        PassKind::Comp,
        "float a = uv.y + q9; float b = uv.y + q9; ret = a * b;",
    );
    assert_eq!(twice.folds.len(), 1);
    // off by default
    let off = tr(PassKind::Comp, "ret = (uv.y + q9).xxx;");
    assert!(off.folds.is_empty() && !off.wgsl.contains("fold0"));
}

/// Only the instructions Mesa can move: `a * b` is `mult(a, b)` (a `select`), `-x` and everything non-linear are not.
#[test]
fn gl_varying_fold_follows_what_mesa_moves() {
    let n = |body: &str| folded(PassKind::Comp, body).folds.len();
    assert_eq!(
        n("ret = frac(uv.y * q9 * 1000000).xxx;"),
        0,
        "mult is never moved"
    );
    assert_eq!(
        n("ret = frac((-uv.y + q9) * 1000000).xxx;"),
        0,
        "fneg of an input is not moved"
    );
    assert_eq!(n("ret = frac((0 - uv.y + q9) * 1000000).xxx;"), 1);
    assert_eq!(
        n("ret = frac((uv.y / q9) * 1000000).xxx;"),
        1,
        "fdiv by a uniform"
    );
    assert_eq!(n("ret = frac((uv.y / 3.0) * 1000000).xxx;"), 0);
    assert_eq!(n("ret = frac(lerp(uv.x, uv.y, q9) * 1000000).xxx;"), 1);
    assert_eq!(
        n("float t = uv.y; t *= q9; ret = frac((t + 0.2) * 1000000).xxx;"),
        1,
        "*= is a plain product"
    );
    // the sum is moved, the product around it is not
    assert_eq!(n("ret = frac((uv.y + q9) * q9 * 1000000).xxx;"), 1);
    // saturate / abs / max are not linear: the add below them moves, nothing else does
    assert_eq!(n("ret = frac(saturate(uv.y + q9) * 1000000).xxx;"), 1);
    assert_eq!(n("ret = frac(max(uv.y, 0) * 1000000).xxx;"), 0);
    // two separate sums of one input end in an unmovable instruction: no instruction post-dominates the load
    assert_eq!(
        n(
            "float a = uv.y + q9; float b = uv.y + q8; ret = (frac(a * 1000000) + frac(b * 1000000)).xxx;"
        ),
        0
    );
    // ... unless they meet in a movable one
    assert_eq!(
        n("float a = uv.y + q9; float b = uv.y + q8; ret = frac((a + b) * 1000000).xxx;"),
        1
    );
    // a convergent expression of any form moves along
    assert_eq!(
        n("ret = frac((uv.y + sin(q9 * 3) * 0.1) * 1000000).xxx;"),
        1
    );
}

/// projectM's warp shader copies `_uv.xy` to a second render target, so a load of `uv` has a use that no movable
/// instruction post-dominates; `uv_orig` starts a motion and brings `uv` along.
#[test]
fn gl_varying_fold_in_a_warp_shader_starts_at_uv_orig() {
    let n = |body: &str| folded(PassKind::Warp, body).folds.len();
    assert_eq!(n("ret = frac((uv.y + q9) * 1000000).xxx;"), 0);
    assert_eq!(n("ret = frac((uv - 0.5).y * 1000000).xxx;"), 0);
    assert_eq!(n("ret = frac((uv_orig.y + q9) * 1000000).xxx;"), 1);
    assert_eq!(n("ret = frac((uv.y - uv_orig.y) * 1000000).xxx;"), 1);
    assert_eq!(
        n("ret = frac((lerp(uv, uv_orig, -1) + 0.3).y * 1000000).xxx;"),
        1
    );
    assert_eq!(n("ret = frac((rad + uv.x) * 1000000).xxx;"), 1);
    let t = folded(
        PassKind::Warp,
        "ret = frac((uv.y - uv_orig.y) * 1000000).xxx;",
    );
    assert!(
        t.folds[0].contains("vs_uv.y") && t.folds[0].contains("vs_uv.w"),
        "{}",
        t.folds[0]
    );
}

// ---------- hostile input ----------

/// Stack for the hostile-input threads. The parser follows up to 128 nesting levels, which takes about 1.5 MiB of an
/// unoptimised build's frames (far less when optimised); a real stack overflow needs thousands of levels.
const STACK_KIB: usize = 2048;

/// Run `f` on a thread with a `kib` KiB stack: unbounded recursion aborts the whole test process.
fn on_small_stack<X: Send + 'static>(kib: usize, f: impl FnOnce() -> X + Send + 'static) -> X {
    std::thread::Builder::new()
        .stack_size(kib * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap()
}

fn body_src(globals: &str, body: &str) -> String {
    format!("{globals}\nshader_body\n{{\n{body}\n}}\n")
}

fn translate_err(src: String, opts: Options) -> String {
    on_small_stack(STACK_KIB, move || {
        match translate(PassKind::Comp, &src, &opts) {
            Ok(_) => String::new(),
            Err(e) => e.to_string(),
        }
    })
}

#[test]
fn deeply_nested_input_is_an_error_not_a_stack_overflow() {
    let n = 5000;
    let cases: Vec<(&str, String)> = vec![
        (
            "parens",
            format!("ret = {}1{};", "(".repeat(n), ")".repeat(n)),
        ),
        ("prefix", format!("ret = {}1;", "- ".repeat(50_000))),
        ("if", format!("{}ret = 1;", "if (ret.x > 0) ".repeat(2000))),
        (
            "blocks",
            format!("{}ret = 1;{}", "{".repeat(n), "}".repeat(n)),
        ),
        (
            "calls",
            format!("ret = {}1{};", "sin(".repeat(10_000), ")".repeat(10_000)),
        ),
        ("sum", format!("ret = 1{};", " + 1".repeat(10_000))),
        (
            "index",
            format!("float a[2]; ret = a{};", "[0]".repeat(10_000)),
        ),
        (
            "ternary",
            format!("ret = {}1;", "ret.x ? 1 : ".repeat(10_000)),
        ),
        (
            "init list",
            format!("float a = {}1{};", "{".repeat(n), "}".repeat(n)),
        ),
    ];
    for (name, body) in cases {
        for pm in [false, true] {
            let mut opts = Options::default();
            opts.projectm_flavor = pm;
            let e = translate_err(body_src("", &body), opts);
            assert!(!e.is_empty(), "{name} (pm={pm}) translated");
        }
    }
}

#[test]
fn deeply_nested_preprocessor_input_is_an_error() {
    let n = 20_000;
    let macros = format!(
        "#define F(x) x\nfloat v = {}1{};",
        "F(".repeat(n),
        ")".repeat(n)
    );
    let e = translate_err(body_src(&macros, "ret = 1;"), Options::default());
    assert!(e.contains("nesting too deep"), "{e}");
    let cond = format!("#if {}1{}\n#endif", "(".repeat(50_000), ")".repeat(50_000));
    let e = translate_err(body_src(&cond, "ret = 1;"), Options::default());
    assert!(e.contains("nesting too deep"), "{e}");
    let cond = format!("#if {}1\n#endif", "- ".repeat(50_000));
    let e = translate_err(body_src(&cond, "ret = 1;"), Options::default());
    assert!(e.contains("nesting too deep"), "{e}");
    let cond = format!("#if {}1\n#endif", "1 ? 1 : ".repeat(10_000));
    let e = translate_err(body_src(&cond, "ret = 1;"), Options::default());
    assert!(e.contains("nesting too deep"), "{e}");
}

/// A real shader nests about 10-30 levels; 20 must stay translatable on a small stack.
#[test]
fn realistic_nesting_still_translates() {
    let src = body_src(
        "",
        &format!("ret = {}uv.x{};", "sin(1.0 + (".repeat(20), "))".repeat(20)),
    );
    on_small_stack(1024, move || {
        let t = translate(PassKind::Comp, &src, &Options::default()).unwrap();
        naga_validate(&t.wgsl).unwrap();
    });
}

/// `(((a+b)+c)+...)` as one WGSL expression exceeds naga's nesting limit at about 190 terms.
#[test]
fn long_sums_are_split_into_temporaries_and_validate() {
    for pm in [false, true] {
        let terms = 400;
        let mut body = String::from("float s = uv.x;\n");
        body.push_str(&format!("s = s{};\n", " + uv.y".repeat(terms)));
        body.push_str(&format!("ret = s{};", " * (uv.x + 0.5)".repeat(terms)));
        let src = body_src("", &body);
        let mut opts = Options::default();
        opts.projectm_flavor = pm;
        opts.d3d9_float_rules = pm;
        on_small_stack(1024, move || {
            let t =
                translate(PassKind::Comp, &src, &opts).unwrap_or_else(|e| panic!("pm={pm}: {e}"));
            naga_validate(&t.wgsl).unwrap_or_else(|e| panic!("pm={pm}: {e}"));
        });
    }
}

#[test]
fn vector_and_matrix_dimensions_are_checked() {
    for decl in [
        "vector<float, 9> v;",
        "vector<float, 0> v;",
        "vector<float, 260> v;",
        "matrix<float, 5, 2> m;",
        "matrix<float, 2, 0> m;",
    ] {
        let e = translate_err(body_src(decl, "ret = 1;"), Options::default());
        assert!(e.contains("out of range"), "{decl}: {e}");
    }
    assert!(
        translate_err(
            body_src("vector<float, 4> v;\nmatrix<float, 3, 3> m;", "ret = 1;"),
            Options::default()
        )
        .is_empty()
    );
}

#[test]
fn one_row_and_one_column_matrices_are_vectors() {
    // `trg` validates the WGSL
    trg(
        PassKind::Warp,
        "",
        "matrix<float, 1, 4> r = 0; matrix<float, 3, 1> c = 1; matrix<float, 1, 1> s = 2;\n\
         r.x = uv.x; ret = c * s + r.xyz;",
    );
}

#[test]
fn array_sizes_are_checked() {
    for size in [
        "0",
        "-3",
        "100000",
        "9223372036854775807 * 2",
        "9223372036854775807 + 1",
        "-(-9223372036854775807 - 1)",
    ] {
        let e = translate_err(
            body_src(&format!("float a[{size}];"), "ret = 1;"),
            Options::default(),
        );
        assert!(!e.is_empty(), "array size {size} accepted");
    }
    assert!(translate_err(body_src("float a[4];", "ret = 1;"), Options::default()).is_empty());
}

fn tr_opts(body: &str, f: impl Fn(&mut Options)) -> String {
    let mut o = Options::default();
    f(&mut o);
    let t = translate(PassKind::Comp, &body_src("", body), &o)
        .unwrap_or_else(|e| panic!("{e}\n{body}"));
    naga_validate(&t.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", t.wgsl));
    t.wgsl
}

/// All-literal intrinsic arguments that leave the function's domain are evaluated at run time (HLSL gives the IEEE
/// value); naga const-evaluation would reject the shader.
#[test]
fn literal_arguments_outside_the_domain_translate() {
    for e in [
        "log(0)",
        "log2(0.0)",
        "exp(100)",
        "exp2(200)",
        "pow(10,50)",
        "pow(0,-1)",
        "rsqrt(0)",
        "1e30*1e30",
        "asin(2)",
        "acos(2)",
        "fmod(1,0)",
        "normalize(float3(0,0,0)).x",
        "length(float3(3e38,3e38,0))",
        "clamp(0.5,1,0)",
        "rcp(0)",
        "ldexp(1,200)",
        "faceforward(float3(1,0,0),float3(0,1,0),float3(0,0,1)).x",
    ] {
        for (pm, d3d9) in [(false, false), (true, false), (false, true)] {
            tr_opts(&format!("ret = {e};"), |o| {
                o.projectm_flavor = pm;
                o.d3d9_float_rules = d3d9;
            });
        }
    }
    // non-constant arguments stay inline
    let w = tr_opts("ret = log(uv.x) + pow(uv.y, 2.0);", |_| {});
    assert!(!w.contains("var rt"), "{w}");
}

#[test]
fn modifier_words_are_identifiers_unless_a_type_follows() {
    let w = tr_opts(
        "float3 sample = 0; sample.y = 1; sample = pow(sample, 2); linear float k = 1; ret = sample + k;",
        |_| {},
    );
    assert!(w.contains("sample"), "{w}");
}

#[test]
fn d3d9_rules_pin_edge_cases() {
    let on = |b: &str| {
        tr_opts(b, |o| {
            o.d3d9_float_rules = true;
        })
    };
    let off = |b: &str| tr_opts(b, |_| {});
    let n = "float3 v = uv.xyx; ret = normalize(v);";
    assert!(on(n).contains("== 0.0f"));
    assert!(!off(n).contains("== 0.0f"));
    let a = "ret = atan2(uv.y, uv.x);";
    assert!(on(a).contains("select(atan2("));
    assert!(!off(a).contains("select(atan2("));
    let s = "ret = smoothstep(uv.x, uv.y, 0.5 + uv.x);";
    assert!(on(s).contains("clamp("));
    assert!(off(s).contains("smoothstep("));
    // asin / acos use the D3DX runtime curve under D3D9 rules (tests/d3d9.rs checks the numbers)
    assert!(on("ret = asin(uv.x * 2);").contains("0.0187293"));
    assert!(!off("ret = asin(uv.x * 2);").contains("0.0187293"));
}

/// D3DX rejects a user shader that redeclares a sampler `include.fx` declares; projectM accepts it.
#[test]
fn include_sampler_redeclaration_is_rejected_only_with_the_rule() {
    let on = |b: bool| {
        let mut o = Options::default();
        o.reject_include_sampler_redeclaration = b;
        o
    };
    for decl in [
        "sampler sampler_noise_lq;",
        "sampler2D sampler_noise_lq;",
        "sampler2D sampler_fc_main;",
        "sampler sampler_FC_main;",
        "sampler3D sampler_noisevol_lq;",
    ] {
        let src = body_src(decl, "ret = tex2D(sampler_noise_lq, uv).xyz;");
        translate(PassKind::Comp, &src, &on(false)).unwrap_or_else(|e| panic!("{decl}: {e}"));
        let err = translate_err(src, on(true));
        let name = decl
            .split_whitespace()
            .nth(1)
            .unwrap()
            .trim_end_matches(';');
        assert!(
            err.contains("redefinition") && err.contains(name),
            "{decl}: {err}"
        );
    }
    // an own sampler, a mere use, and a commented declaration are fine with the rule on
    let src = body_src(
        "sampler sampler_mine;\n// sampler sampler_noise_lq;\n",
        "ret = tex2D(sampler_noise_lq, uv).xyz + tex2D(sampler_mine, uv).xyz;",
    );
    translate(PassKind::Comp, &src, &on(true)).unwrap();
}

/// The MD3 prelude's own samplers count as `include.fx` ones when it is active, and only then.
#[test]
fn md3_prelude_sampler_redeclaration_follows_the_prelude() {
    let src = body_src("sampler sampler_fft;", "ret = tex2D(sampler_fft, uv).xyz;");
    let mut o = Options::default();
    o.reject_include_sampler_redeclaration = true;
    translate(PassKind::Comp, &src, &o).unwrap();
    o.md3 = true;
    assert!(translate_err(src, o).contains("sampler_fft"));
}

fn globals_err(globals: &str, body: &str) -> TranslateError {
    let src = format!("{globals}\nshader_body\n{{\n{body}\n}}\n");
    translate(PassKind::Comp, &src, &Options::default()).expect_err(body)
}

#[test]
fn recursive_user_functions_are_rejected() {
    for (g, b) in [
        ("float f(float x) { return f(x); }", "ret = f(uv.x);"),
        (
            "float g(float x);\nfloat f(float x) { return g(x); }\nfloat g(float x) { return f(x); }",
            "ret = f(uv.x);",
        ),
    ] {
        let e = globals_err(g, b);
        assert!(
            matches!(e, TranslateError::Unsupported(_)) && e.message().contains("recurs"),
            "{e}"
        );
    }
    // a function called twice (not recursive) still works
    trg(
        PassKind::Comp,
        "float f(float x) { return x * 2; }",
        "ret = f(uv.x) + f(uv.y);",
    );
}

#[test]
fn constant_out_of_range_indices_are_type_errors() {
    for b in [
        "float a[2] = {1, 2}; ret = a[5];",
        "float a[2] = {1, 2}; ret = a[2];",
        "float a[2] = {1, 2}; ret = a[-1];",
        "float a[2] = {1, 2}; ret = a[1 + 1];",
        "float4 v = 1; ret = v[4];",
        "float4 v = 1; ret = v[99999999999];",
        "float4 v = 1; v[4] = 1; ret = v.x;",
        "float4x4 m = 1; ret = m[5][5];",
        "float4x4 m = 1; ret = m[0][4];",
        "float4x4 m = 1; ret = m[4][0];",
        "float4x4 m = 1; m[0][4] = 1; ret = m[0][0];",
        "float4x4 m = 1; ret = m[4].x;",
    ] {
        let e = globals_err("", b);
        assert!(matches!(e, TranslateError::Type(_)), "{b}: {e}");
    }
    trg(
        PassKind::Comp,
        "",
        "float a[2] = {1, 2}; float4 v = 1; float4x4 m = 1; ret = a[1] + v[3] + m[3][3] + m[3].x;",
    );
}

#[test]
fn out_argument_index_side_effect_runs_once() {
    let t = trg(
        PassKind::Warp,
        "void put(out float v) { v = 1; }",
        "float a[3] = {0,0,0}; int i = 0; put(a[i++]); ret = a[1] + i;",
    );
    assert_eq!(t.wgsl.matches("i_10 + 1.0f").count(), 1, "{}", t.wgsl);
}

#[test]
fn bad_template_types_hex_and_annotations() {
    let o = Options::default();
    let bad = |body: &str| translate(PassKind::Warp, &format!("shader_body {{ {body} }}"), &o);
    assert!(matches!(
        bad("vector<foo,3> v; ret = 1;"),
        Err(TranslateError::Parse(_))
    ));
    assert!(matches!(
        bad("matrix<foo,3,3> m; ret = 1;"),
        Err(TranslateError::Parse(_))
    ));
    assert!(bad("vector<float,3> v = 0; matrix<float,3,3> m = 0; ret = v;").is_ok());
    assert!(matches!(
        translate(
            PassKind::Warp,
            "float g < a b c\nshader_body { ret = 1; }",
            &o
        ),
        Err(TranslateError::Parse(_))
    ));
    assert!(bad("ret = 0xFFFFFFFFFFFFFFFF;").is_ok());
}

/// `sincos` out arguments are written on return: both results come from the incoming `x`, even if it aliases `s`.
#[test]
fn sincos_reads_x_once_when_it_aliases_an_output() {
    let w = plain("float a = uv.x; float c; sincos(a, a, c); ret = float3(a, c, 0);");
    let sin_l = w.lines().find(|l| l.contains("= sin(")).expect("sin");
    let cos_l = w.lines().find(|l| l.contains("= cos(")).expect("cos");
    let arg = |l: &str, f: &str| {
        l.split(f)
            .nth(1)
            .unwrap()
            .split(')')
            .next()
            .unwrap()
            .to_string()
    };
    let (sa, ca) = (arg(sin_l, "sin("), arg(cos_l, "cos("));
    assert_eq!(sa, ca, "both read the same frozen copy:\n{w}");
    assert!(
        w.lines()
            .any(|l| l.trim_start().starts_with(&format!("let {sa} = "))),
        "x must be copied into a `let` before the stores:\n{w}"
    );
}

/// D3D `clamp` is `min(max(x, lo), hi)`: WGSL `clamp` is undefined for lo > hi.
#[test]
fn clamp_is_min_max_not_wgsl_clamp() {
    for body in [
        "ret = clamp(uv.x * 2, uv.y, 0.5).xxx;",
        "ret = float3(clamp(float2(-1, 3) * uv.x, float2(5, 0), float2(0, 4)), 0);",
        "int k = (int)(uv.x * 9); ret = clamp(k, 1, -1).xxx;",
    ] {
        let w = plain(body);
        assert!(!w.contains("clamp("), "{body}\n{w}");
        assert!(w.contains("min(max("), "{body}\n{w}");
    }
}

/// D3DX keeps a `for (int i ..)` counter visible after the loop; successive loops and shadowing still work.
#[test]
fn for_loop_counter_outlives_the_loop() {
    let w = plain(
        "int i = 7; ret.y = i; for (int i = 0; i < 3; i++) {} ret.x = i;\n\
         for (int i = 0; i < 5; i++) {} ret.z = i;",
    );
    // the loop counters are declared outside any wrapping block, with distinct names
    let decls = w.lines().filter(|l| l.contains("var i_")).count();
    assert_eq!(decls, 3, "{w}");
    assert!(
        !w.contains("{\n        var i_"),
        "counter must not sit in its own block:\n{w}"
    );
}

/// `uv[0] = ..` on a written input takes the same private-copy path as `uv.x = ..`.
#[test]
fn indexed_assignment_to_inputs() {
    let w = plain("uv[0] = uv[0] + 0.1 * sin(uv[1]); uv[1] = uv[1] * 0.5; ret = float3(uv, 0);");
    assert!(w.contains(".x = ") && w.contains(".y = "), "{w}");
    let w = plain(
        "uv_orig[1] += 0.25; _qa[2] = 1.0; texsize[0] = 2.0; ret = float3(uv_orig, _qa.z + texsize.x);",
    );
    assert!(w.contains(".y = "), "{w}");
    let src = "shader_body { uv[2] = 1.0; ret = 0; }";
    assert!(translate(PassKind::Comp, src, &Options::default()).is_err());
}

/// Bodies nest in each other's translation, which the limits within one body do not see. The stack is that of a
/// Rust thread.
#[test]
fn chains_of_functions_and_globals_are_bounded() {
    let calls = |n: usize, open: &str, close: &str| {
        let f = |i| format!("float f{i}() {{ return {open}f{}(){close}; }}\n", i + 1);
        (0..n).map(f).collect::<String>() + &format!("float f{n}() {{ return 1; }}\n")
    };
    let globals = |n: usize| {
        let g = |i| format!("static float g{i} = g{};\n", i + 1);
        (0..n).map(g).collect::<String>() + &format!("static float g{n} = 1;\n")
    };
    let deep = ("(".repeat(100), ")".repeat(100));
    let sum = " + 1".repeat(500);
    for src in [
        body_src(&calls(5000, "", ""), "ret = f0();"),
        body_src(&calls(5000, "sin(1 + ", ")"), "ret = f0();"),
        body_src(&calls(200, &deep.0, &deep.1), "ret = f0();"),
        body_src(&calls(200, "", &sum), "ret = f0();"),
        body_src(&globals(5000), "ret = g0;"),
    ] {
        let e = on_small_stack(2048, move || {
            match translate(PassKind::Comp, &src, &Options::default()) {
                Ok(t) => format!("translated {} bytes", t.wgsl.len()),
                Err(e) => e.to_string(),
            }
        });
        assert!(e.contains("nested too deep"), "{e}");
    }
    for src in [
        body_src(&calls(20, "", ""), "ret = f0();"),
        body_src(&globals(20), "ret = g0;"),
    ] {
        let t = translate(PassKind::Comp, &src, &Options::default()).unwrap();
        naga_validate(&t.wgsl).unwrap();
    }
}

#[test]
fn array_dimensions_are_bounded() {
    for dims in ["[1]".repeat(100_000), "[4096][4096]".into()] {
        let e = translate_err(
            body_src(&format!("static float a{dims};"), "ret = 1;"),
            Options::default(),
        );
        assert!(e.contains("array with more than"), "{e}");
    }
    let src = body_src("static float a[4][8];", "ret = a[1][2];");
    translate(PassKind::Comp, &src, &Options::default()).unwrap();
}

#[test]
fn macro_copies_are_charged_before_they_are_made() {
    // 6000 arguments tokens copied 6000 times
    let args = format!("#define F(a) {}\n", "a ".repeat(6000));
    let src = body_src(&args, &format!("F({}) ret = 1;", "x ".repeat(6000)));
    let e = translate_err(src, Options::default());
    assert!(e.contains("macro expansion too large"), "{e}");
    // each level doubles the name
    let name = format!("{}x{}", "D(".repeat(32), ")".repeat(32));
    let src = body_src(
        "#define D(a) a##a",
        &format!("float {name} = 1; ret = {name};"),
    );
    let e = translate_err(src, Options::default());
    assert!(e.contains("too long") || e.contains("invalid token"), "{e}");
}

/// A value used twice is written twice: folds are dropped when their text would explode, the shader still translates.
#[test]
fn varying_folds_of_reused_values_are_bounded() {
    let small = folded(
        PassKind::Comp,
        &format!("float a = time; {} ret = uv.x + a;", "a += a; ".repeat(4)),
    );
    assert_eq!(small.folds.len(), 1);
    for body in [
        format!("float a = time; {} ret = uv.x + a;", "a += a; ".repeat(60)),
        format!(
            "float a = uv.x + time; {} ret = a;",
            "a = a + a; ".repeat(60)
        ),
        format!(
            "float a = time; {} ret = uv.x + a;",
            "a += 1; ".repeat(5000)
        ),
        format!("float a = uv.x; {} ret = a;", "a = a + time; ".repeat(5000)),
    ] {
        let t = on_small_stack(2048, move || folded(PassKind::Comp, &body));
        assert!(t.folds.is_empty());
        assert!(!t.wgsl.contains("g_fold"));
    }
}
