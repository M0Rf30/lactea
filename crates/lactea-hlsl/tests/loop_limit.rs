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
