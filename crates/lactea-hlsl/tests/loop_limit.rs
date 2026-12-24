//! `Options::max_loop_iterations`: loops that may run away are guarded, loops with a provable bound are left alone.

use lactea_abi::PassKind;
use lactea_hlsl::{Options, translate};

fn guarded_with(max: Option<u32>, globals: &str, body: &str) -> bool {
    let mut opts = Options::default();
    opts.max_loop_iterations = max;
    let src = format!("{globals}\nshader_body {{ float3 acc = 0; {body} ret = acc; }}");
    let t = translate(PassKind::Comp, &src, &opts).unwrap_or_else(|e| panic!("{src}: {e}"));
    t.wgsl.contains("g_loop_budget")
}

fn guarded(globals: &str, body: &str) -> bool {
    guarded_with(Options::default().max_loop_iterations, globals, body)
}

/// Globals that differ in leading underscores only, or are named like the emitter's own variables and locals.
#[test]
fn global_names_do_not_clash() {
    let mut opts = Options::default();
    opts.max_loop_iterations = Some(4);
    let src = "float _a = 1; float a = 2; float loop_budget = 3; float nan_bits = 4; float fold0 = 5; float v_1 = 6;
        shader_body { float v = 0; while (v < q1) v += v_1; ret = _a * a + loop_budget + nan_bits + fold0 + v; }";
    let wgsl = translate(PassKind::Comp, src, &opts).unwrap().wgsl;
    let mut names: Vec<&str> = wgsl
        .lines()
        .filter_map(|l| l.trim().strip_prefix("var<private> ")?.split(':').next())
        .collect();
    let declared = names.len();
    names.sort_unstable();
    names.dedup();
    assert!(declared >= 7 && names.len() == declared, "{wgsl}");
    assert!(!names.contains(&"g_v_1"), "{wgsl}");
    naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| panic!("{e}: {wgsl}"));
}

#[test]
fn counted_loops_are_left_alone() {
    for body in [
        "for (int i = 0; i < 5; i++) acc += 0.1;",
        "for (int n = 8; n >= 1; n--) { acc += n; }",
        "for (int n = 0; 7 > n; n += 2) { acc += n; if (acc.x > 3) continue; }",
        "int anz = 4; float n = 1; while (n <= anz) { acc += n; n++; }",
        "int n = 1; while (n < saturate(q1) * 20 + 1) { acc += n; n++; }",
        "float d = 0; for (int n = 0; n < 9 && d < 2; n++) { d += q1; acc += d; }",
        "for (int n = 0; n < 9; n++) for (int m = 0; m < 9; m++) acc += m;",
        "int n = 0; do { acc += 1; n++; } while (n < 3);",
    ] {
        assert!(!guarded("", body), "{body}");
    }
    let f = "float f(float x) { for (int i = 0; i < 20; i++) x += 0.1; return x; }";
    assert!(!guarded(f, "for (int k = 0; k < 20; k++) acc += f(k);"));
}

#[test]
fn loops_without_a_provable_bound_are_guarded() {
    for body in [
        "while (1) { acc += 0.1; }",
        "for (;;) { acc += 0.1; }",
        // the limit, the start or the step comes from the preset
        "for (int n = 0; n < q1; n++) acc += n;",
        "for (int n = q1; n < 5; n++) acc += n;",
        "for (float n = 0; n < 5; n += q1) acc += n;",
        "int m = 4; m *= 1000; for (int n = 0; n < m; n++) acc += n;",
        // the counter never arrives
        "for (int n = 0; n < 5; n--) acc += n;",
        "for (int n = 0; n < 5; n++) { acc += n; n = 0; }",
        "for (int n = 0; n < 5; n++) { acc += n; n -= 1; }",
        "for (int n = 0; n < 5; n++) { acc += n; n *= 0.5; }",
        "for (int n = 0; n < 5; n += 0.5) acc += n;",
        "for (float n = 0; n < 40000000; n++) acc += n;",
        "int n = 0; while (n < 5) { acc += 1; if (acc.x > 2) continue; n++; }",
        "int n = 0; while (n < 5) { acc += 1; if (acc.x > 2) n++; }",
        "int n = 0; while (n < 5) { acc += 1; { float n = 0; n++; } }",
        "for (int n = 0; n < 5 || acc.x < 1; n++) acc += 0.1;",
    ] {
        assert!(guarded("", body), "{body}");
    }
    // a limit only the host knows, and a counter another function resets
    assert!(guarded(
        "float lim;",
        "for (int n = 0; n < lim; n++) acc += n;"
    ));
    assert!(guarded(
        "static float n = 0; float f() { n = 0; return 1; }",
        "while (n < 5) { acc += f(); n++; }"
    ));
    assert!(guarded(
        "void f(inout float x) { x = 0; }",
        "float n = 0; while (n < 5) { f(n); acc += 0.1; n++; }"
    ));
}

#[test]
fn bounded_loops_over_the_limit_are_guarded() {
    let nested = "for (int n = 0; n < 900; n++) for (int m = 0; m < 900; m++) acc += m;";
    assert!(guarded("", nested));
    let f = "float f(float x) { for (int i = 0; i < 900; i++) x += 0.1; return x; }";
    assert!(guarded(f, "for (int k = 0; k < 900; k++) acc += f(k);"));
    assert!(guarded_with(
        Some(4),
        "",
        "for (int n = 0; n < 9; n++) acc += n;"
    ));
    assert!(!guarded_with(None, "", "while (1) { acc += 0.1; }"));
}

#[test]
fn loops_run_by_global_initializers_are_guarded() {
    let endless = "float f() { float a = 0; while (1) a += 1; return a; }\nstatic float g = f();";
    assert!(guarded(endless, "acc = g;"));
    // each side is below the limit, their sum is not
    let f = "float f() { float a = 0; for (int i = 0; i < 20000; i++) a += 1; return a; }";
    let inits = format!("{f}\nstatic float g = f();");
    assert!(!guarded(&inits, "acc = g;"));
    assert!(guarded(&inits, "acc = g + f();"));
}

/// The shader computes a limit in `f32`, with 6-digit literals in the projectM flavour.
#[test]
fn limits_are_bounded_as_the_shader_computes_them() {
    for (projectm, limit) in [
        (false, "1152921573326323200 - 1152921573326322688"),
        (true, "1000005000000001.0 - 1000004999999999.0"),
        (false, "16777216.0 * 16777216.0 - 281474976710000.0"),
    ] {
        let mut opts = Options::default();
        opts.projectm_flavor = projectm;
        let src = format!("shader_body {{ for (float n = 0; n < {limit}; n++) ret += 0.1; }}");
        let t = translate(PassKind::Comp, &src, &opts).unwrap();
        assert!(t.wgsl.contains("g_loop_budget"), "{limit}");
    }
}
