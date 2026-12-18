//! `Options::d3d9_float_rules` follows the measured D3DX9 (ps_2_0 / ps_3_0) arithmetic: `float1` as a distinct width-1
//! vector, the runtime `asin` / `acos` curve, `a / b = a * rcp(b)` with `rcp(+-0) = +-FLT_MAX`, `log2(0) = -FLT_MAX`
//! and signed integer powers. Text-shape tests run everywhere; the numeric checks render the shader on the GPU and read
//! booleans back from the colour channels (skipped with a note when there is no adapter).
mod common;

use common::gpu::Gpu;
use common::*;
use lactea_abi::*;
use lactea_hlsl::*;

const MAX: &str = "3.4028235e38";

fn opts(d3d9: bool) -> Options {
    let mut o = Options::default();
    o.d3d9_float_rules = d3d9;
    o
}

fn translate_with(globals: &str, body: &str, d3d9: bool) -> Translated {
    let src = format!("{globals}\nshader_body\n{{\n{body}\n}}\n");
    let t = translate(PassKind::Warp, &src, &opts(d3d9)).unwrap_or_else(|e| panic!("{e}\n{body}"));
    naga_validate(&t.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", t.wgsl));
    t
}

fn wgsl(body: &str, d3d9: bool) -> String {
    translate_with("", body, d3d9).wgsl
}

/// The `fs_main`-side text of one translation, without the shared prelude.
fn shader_text(body: &str) -> String {
    let w = wgsl(body, true);
    w[w.find("fn f_PS").expect("PS")..].to_string()
}

// ---------------------------------------------------------------- GPU harness

fn gpu_or_skip() -> Option<Gpu> {
    let g = Gpu::new();
    if g.is_none() {
        eprintln!("no GPU adapter, skipping");
    }
    g
}

/// Evaluates HLSL boolean expressions on the GPU: `pre` declares helpers / variables, every `conds[i]` is rendered as one
/// colour channel (three per draw). `z` is a run-time `+0` (a uniform the shader cannot fold) and `p` a run-time `1`.
fn eval(gpu: &Gpu, d3d9: bool, globals: &str, pre: &str, conds: &[&str]) -> Vec<bool> {
    let mut out = Vec::new();
    for chunk in conds.chunks(3) {
        let mut c: Vec<String> = chunk.iter().map(|c| format!("({c})")).collect();
        c.resize(3, "1".into());
        let body = format!(
            "float z = _c13.z; float p = _c0.x;\n#define NEAR(a, b) (abs((a) - (b)) < 0.0001)\n#define FMAX 3.4028235e38\n{pre}\nret = float3({}, {}, {});",
            c[0], c[1], c[2]
        );
        let t = translate_with(globals, &body, d3d9);
        let d = &gpu.device;
        let sv = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(t.wgsl.clone().into()),
        });
        let px = gpu.render(
            PassKind::Warp,
            &module,
            "fs_main",
            false,
            &t.interface,
            &t.interface.texsize_slots,
        );
        if let Some(e) = pollster::block_on(sv.pop()) {
            panic!("GPU validation error: {e}\n{}", t.wgsl);
        }
        let o = (32 * 64 + 32) * 4;
        out.extend(px[o..o + chunk.len()].iter().map(|&v| v >= 128));
    }
    out
}

fn expect(gpu: &Gpu, d3d9: bool, pre: &str, conds: &[&str]) {
    expect_g(gpu, d3d9, "", pre, conds);
}

/// [`expect`] with global declarations (user functions).
fn expect_g(gpu: &Gpu, d3d9: bool, globals: &str, pre: &str, conds: &[&str]) {
    for (c, ok) in conds.iter().zip(eval(gpu, d3d9, globals, pre, conds)) {
        assert!(ok, "d3d9={d3d9}: `{c}` is false\n{pre}");
    }
}

// ---------------------------------------------------------------- 1. float1

#[test]
fn float1_is_a_width_one_vector_only_under_the_rules() {
    let body = "float1 e = 2; float3 r = pow(float3(0.25, 0.5, 0.75), e); ret = r;";
    let on = wgsl(body, true);
    let off = wgsl(body, false);
    // `pow(rgb, float1)` is one component wide: the exponent keeps its width and the base is cut to `.x`
    assert!(on.contains("pow(abs(") && on.contains(".x"), "{on}");
    assert_ne!(on, off);
    // the default dialect treats `float1` as `float`
    assert_eq!(
        off,
        wgsl(
            "float e = 2; float3 r = pow(float3(0.25, 0.5, 0.75), e); ret = r;",
            false
        )
    );
}

#[test]
fn float1_declarations_params_returns_and_swizzles_translate() {
    for d3d9 in [false, true] {
        translate_with(
            "float1 twice(float1 a) { return a + a; }\nvoid split(float3 v, out float1 w, out float f) { w = v.x; f = v.y; }",
            "float1 s = 0.25; float1 t = twice(s); float1 u; float f; split(float3(1, 2, 3), u, f);\n\
             t.x += u; u = t.x; float3 r = float3(1, 2, 3) * twice(0.125) + t.xxx; vector<float, 1> k = 1;\n\
             float1 arr[2] = { 1, 2 }; ret = r + arr[1] + k + (float1)r + u + f;",
            d3d9,
        );
    }
}

#[test]
fn gpu_float1_makes_component_wise_results_one_wide() {
    let Some(gpu) = gpu_or_skip() else { return };
    // a scalar broadcasts, a float1 does not: the shorter operand sets the width and the result replicates
    expect(
        &gpu,
        true,
        "float3 rgb = float3(0.25, 0.5, 0.75); float1 e = 2; float3 r = pow(rgb, e); float3 s = pow(rgb, 2.0);\n\
         float3 mn = min(float3(0.9, 0.2, 0.3), float1(0.5)); float3 mx = max(float3(0.1, 0.5, 0.9), float1(0.3));\n\
         float3 st = step(float1(0.5), float3(0.2, 0.8, 0.9)); float3 at = atan2(float3(1, 1, 1), float1(1));",
        &[
            "NEAR(r.x, 0.0625) && NEAR(r.y, 0.0625) && NEAR(r.z, 0.0625)",
            "NEAR(s.x, 0.0625) && NEAR(s.y, 0.25) && NEAR(s.z, 0.5625)",
            "NEAR(mn.x, 0.5) && NEAR(mn.y, 0.5) && NEAR(mn.z, 0.5)",
            "NEAR(mx.x, 0.3) && NEAR(mx.y, 0.3) && NEAR(mx.z, 0.3)",
            "st.x == 0 && st.y == 0 && st.z == 0",
            "NEAR(at.x, 0.7853982) && NEAR(at.z, 0.7853982)",
        ],
    );
    // the default dialect has no float1: the same text broadcasts
    expect(
        &gpu,
        false,
        "float3 rgb = float3(0.25, 0.5, 0.75); float1 e = 2; float3 r = pow(rgb, e);",
        &["NEAR(r.x, 0.0625) && NEAR(r.y, 0.25) && NEAR(r.z, 0.5625)"],
    );
}

#[test]
fn gpu_float1_arithmetic_params_and_returns_keep_the_width() {
    let Some(gpu) = gpu_or_skip() else { return };
    expect_g(
        &gpu,
        true,
        "float1 twice(float1 a) { return a + a; }",
        "float1 sand = 0.125; float1 two = sand + sand; float3 a = float3(1, 2, 3) * two;\n\
         float3 b = float3(1, 2, 3) * twice(sand); float3 c = float3(1, 2, 3) * (sand * 4.0);\n\
         float3 d = float3(1, 2, 3) * 0.25; float3 e = float3(1, 2, 3) + sand.x;",
        &[
            // float1 * float3 -> float1, replicated by the assignment
            "NEAR(a.x, 0.25) && NEAR(a.y, 0.25) && NEAR(a.z, 0.25)",
            "NEAR(b.x, 0.25) && NEAR(b.y, 0.25) && NEAR(b.z, 0.25)",
            "NEAR(c.x, 0.5) && NEAR(c.y, 0.5) && NEAR(c.z, 0.5)",
            // a true scalar still broadcasts; `.x` of a float1 is a scalar
            "NEAR(d.x, 0.25) && NEAR(d.y, 0.5) && NEAR(d.z, 0.75)",
            "NEAR(e.x, 1.125) && NEAR(e.y, 2.125) && NEAR(e.z, 3.125)",
        ],
    );
}

#[test]
fn gpu_dot_and_modf_with_float1() {
    let Some(gpu) = gpu_or_skip() else { return };
    expect(
        &gpu,
        true,
        "float3 v = float3(0.25, 0.5, 0.75); float d1 = dot(v, float1(0.5)); float d2 = dot(v, 0.5);\n\
         float3 w = float3(1.25, 2.5, 3.75); float1 whole1; float3 f1 = modf(w, whole1);\n\
         float whole; float3 f3 = modf(w, whole);",
        &[
            // one product (.25 * .5) against a broadcast (.125 + .25 + .375)
            "NEAR(d1, 0.125)",
            "NEAR(d2, 0.75)",
            // float1 integral part: one fraction, replicated; scalar integral part: three fractions
            "NEAR(f1.x, 0.25) && NEAR(f1.y, 0.25) && NEAR(f1.z, 0.25) && NEAR(whole1, 1.0)",
            "NEAR(f3.x, 0.25) && NEAR(f3.y, 0.5) && NEAR(f3.z, 0.75) && NEAR(whole, 1.0)",
        ],
    );
}

// ---------------------------------------------------------------- 2. asin / acos

#[test]
fn asin_acos_use_the_runtime_curve_whole_range() {
    let on = shader_text("ret = asin(uv.x * 2) + acos(uv.y);");
    assert!(on.contains("0.0187293") && on.contains("1.5707288"), "{on}");
    assert!(
        !on.contains("0.39269908169872415f") && !on.contains("asin("),
        "{on}"
    );
    // default dialect: the plain functions
    let off = wgsl("ret = asin(uv.x * 2) + acos(uv.y);", false);
    assert!(off.contains("asin(") && !off.contains("0.0187293"), "{off}");
    // a literal argument keeps the exact function in range and the curve outside
    let lit = shader_text("ret = asin(0.5);");
    assert!(lit.contains("asin(") && lit.contains("0.0187293"), "{lit}");
}

fn curve_acos(x: f32) -> f32 {
    let t = x.abs();
    let p = ((-0.0187293 * t + 0.0742610) * t - 0.2121144) * t + 1.5707288;
    let a = p * (1.0 - t).abs().sqrt();
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

#[test]
fn gpu_asin_acos_follow_the_d3dx_curve() {
    let Some(gpu) = gpu_or_skip() else { return };
    let near = |what: &str, want: f32| format!("abs(({what}) - {want:?}) < 0.000003");
    let conds = [
        // run-time arguments: the curve over the whole range, `z` being +0
        near(
            "asin(1.01 + z)",
            std::f32::consts::FRAC_PI_2 - curve_acos(1.01),
        ),
        near("asin(4 + z)", std::f32::consts::FRAC_PI_2 - curve_acos(4.0)),
        near("asin(z)", std::f32::consts::FRAC_PI_2 - curve_acos(0.0)),
        near(
            "asin(0.5 + z)",
            std::f32::consts::FRAC_PI_2 - curve_acos(0.5),
        ),
        near("acos(-0.5 + z)", curve_acos(-0.5)),
        near("acos(0.25 + z)", curve_acos(0.25)),
        // the documented values
        "abs(asin(1.01 + z) - 1.429501) < 0.00001".into(),
        "abs(asin(4 + z) - 0.337971) < 0.00001".into(),
        "abs(asin(z) - 0.00006759) < 0.000002".into(),
        // literals: exact inside [-1, 1], the curve outside
        // exact folding, told from the curve by its 6.8e-5 error at 0 (the GPU's own asin is only good to ~1e-5)
        "abs(acos(0.0) - 1.5707964) < 0.00002".into(),
        "abs(asin(0.0)) < 0.00002".into(),
        "abs(acos(0.0 + z) - 1.5707288) < 0.000003".into(),
        near("asin(1.01)", std::f32::consts::FRAC_PI_2 - curve_acos(1.01)),
        near("acos(4)", curve_acos(4.0)),
    ];
    let refs: Vec<&str> = conds.iter().map(String::as_str).collect();
    expect(&gpu, true, "", &refs);
    // vectors take the curve per component
    expect(
        &gpu,
        true,
        "float2 a = asin(float2(0.5, 1.01) + z);",
        &[
            &near("a.x", std::f32::consts::FRAC_PI_2 - curve_acos(0.5)),
            &near("a.y", std::f32::consts::FRAC_PI_2 - curve_acos(1.01)),
        ],
    );
}

// ---------------------------------------------------------------- 3. division

#[test]
fn division_is_a_saturating_reciprocal_product() {
    let on = shader_text("ret = uv.x / uv.y;");
    assert!(on.contains("clamp((f32(1.0f) / "), "{on}");
    assert!(on.contains(MAX), "{on}");
    // IEEE in the default dialect
    let off = shader_text_off("ret = uv.x / uv.y;");
    assert!(!off.contains(MAX), "{off}");
    // a product keeps IEEE's signed zero; only an Inf / NaN product of a zero factor becomes 0
    let mul = shader_text("ret = (uv.x * uv.y).xxx;");
    assert!(mul.contains("!="), "{mul}");
}

fn shader_text_off(body: &str) -> String {
    let w = wgsl(body, false);
    w[w.find("fn f_PS").expect("PS")..].to_string()
}

#[test]
fn gpu_division_by_zero_is_signed_flt_max() {
    let Some(gpu) = gpu_or_skip() else { return };
    let pre = "float nz = -z; float zn = z / z; float nzn = nz / z;\n\
         float a = 0.25 / z; float b = 0.5 / nz; float c = 2.0 / z; float d = -2.0 / z; float e = 2.0 / nz;\n\
         float big = (1e30 * p) / 1e-30; float neg = (-1e30 * p) / 1e-30; float ok = (3 * p) / 4;\n\
         float pm = -p * z; float pz = p * z; float lit = 1.0 / 0.0; float nlit = -1.0 / 0.0; float lit2 = 0.0 / 0.0;\n\
         float3 v = float3(1, 2, 4) / float3(p, 2 * p, 0 * p);";
    expect(
        &gpu,
        true,
        pre,
        &[
            // x / +-0 is x * +-FLT_MAX, saturated
            "a == FMAX / 4",
            "b == -FMAX / 2",
            "c == FMAX",
            "d == -FMAX",
            "e == -FMAX",
            // a zero numerator keeps its signed zero, also against a zero divisor
            "zn == 0 && 1 / zn > 0",
            "nzn == 0 && 1 / nzn < 0",
            // overflow saturates, nonzero division is unchanged
            "big == FMAX",
            "neg == -FMAX",
            "ok == 0.75",
            // `-q * 0` is -0 and `q * 0` +0 (a run-time zero: the GPU compiler folds a literal one itself): only a division can tell
            "1 / pm < 0",
            "1 / pz > 0",
            // both operands literal: the folded result is +0
            "lit == 0 && 1 / lit > 0",
            "nlit == 0 && 1 / nlit > 0",
            "lit2 == 0",
            // per lane
            "v.x == 1 && v.y == 1 && v.z == FMAX",
        ],
    );
}

#[test]
fn gpu_rcp_of_zero_is_signed_flt_max() {
    let Some(gpu) = gpu_or_skip() else { return };
    expect(
        &gpu,
        true,
        "float nz = -z;",
        &[
            "rcp(z) == FMAX",
            "rcp(nz) == -FMAX",
            "NEAR(rcp(4 * p), 0.25)",
        ],
    );
}

#[test]
fn gpu_default_division_stays_ieee() {
    let Some(gpu) = gpu_or_skip() else { return };
    // projectM / IEEE: a finite quotient is the plain one, overflow is infinite
    expect(
        &gpu,
        false,
        "float big = (1e30 * p) / 1e-30; float ok = (3 * p) / 4;",
        &["ok == 0.75", "big > FMAX || big == FMAX"],
    );
}

// ---------------------------------------------------------------- 4. log

#[test]
fn log_of_zero_is_finite() {
    let on = shader_text("ret = (log2(uv.x) + log(uv.y) + log10(uv.x)).xxx;");
    assert!(on.contains("-3.4028235e38f"), "{on}");
    let off = shader_text_off("ret = (log2(uv.x) + log(uv.y) + log10(uv.x)).xxx;");
    assert!(!off.contains("-3.4028235e38f"), "{off}");
}

#[test]
fn gpu_log_of_zero_is_minus_flt_max_scaled() {
    let Some(gpu) = gpu_or_skip() else { return };
    expect(
        &gpu,
        true,
        "float l2 = log2(z); float ln = log(z); float l10 = log10(z); float3 l = log2(float3(z, 4 * p, -8 * p));",
        &[
            "l2 == -FMAX",
            // `log` and `log10` are log2 scaled
            "ln < -2.35e38 && ln > -2.37e38",
            "l10 < -1.02e38 && l10 > -1.03e38",
            // the argument is still |x|, other values are unchanged
            "l.x == -FMAX && NEAR(l.y, 2) && NEAR(l.z, 3)",
            "NEAR(log(-4 * p), 1.3862944) && NEAR(log10(100 * p), 2)",
        ],
    );
}

// ---------------------------------------------------------------- 5. pow with an integer exponent

#[test]
fn pow_with_a_literal_integer_exponent_expands_into_products() {
    let on = shader_text("ret = pow(uv.x, 3).xxx + pow(uv.y, -2) + pow(uv.x, 0.5);");
    // x^3 is products; the fractional exponent keeps `pow(abs(..))`
    assert_eq!(on.matches("pow(").count(), 1, "{on}");
    assert!(on.contains("pow(abs("), "{on}");
    let off = shader_text_off("ret = pow(uv.x, 3).xxx + pow(uv.y, -2);");
    assert_eq!(off.matches("pow(abs(").count(), 2, "{off}");
    // beyond the expansion limit and for run-time exponents the abs() form stays
    let big = shader_text("ret = pow(uv.x, 40).xxx + pow(uv.x, uv.y);");
    assert_eq!(big.matches("pow(abs(").count(), 2, "{big}");
}

#[test]
fn gpu_integer_pow_keeps_the_sign_of_the_base() {
    let Some(gpu) = gpu_or_skip() else { return };
    expect(
        &gpu,
        true,
        "float m2 = -2 * p; float nz = -z; float3 v = pow(float3(-2, 3, -0.5) * p, 3);",
        &[
            "pow(-2, -3) == -0.125",
            "pow(-2, 3) == -8",
            "pow(-2, 2) == 4",
            "pow(-2, 0) == 1",
            "pow(m2, -3) == -0.125 && pow(m2, 3) == -8 && pow(m2, 2) == 4 && pow(m2, 1) == m2",
            "pow(m2, 2.0) == 4 && pow(m2, -3.0) == -0.125",
            "v.x == -8 && v.y == 27 && v.z == -0.125",
            // zero base: the reciprocal follows the division rule
            "pow(z, -2) == FMAX && pow(nz, -3) == -FMAX",
            // fractional and run-time exponents take |x|
            "NEAR(pow(-4 * p, 0.5), 2) && NEAR(pow(m2, 2 * p), 4)",
        ],
    );
    // the default dialect keeps |x|
    expect(
        &gpu,
        false,
        "float m2 = -2 * p;",
        &["pow(m2, 3) == 8", "pow(m2, -3) == 0.125"],
    );
}
