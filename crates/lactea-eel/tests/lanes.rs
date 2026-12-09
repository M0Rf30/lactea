//! `Context::run_lanes` against the scalar loop it stands for: same outputs and the same
//! variables, registers and memory afterwards, bit for bit, lane-parallel or not.

use lactea_eel::{Context, Dialect, GlobalMemory, Lane, Var};
use std::sync::Arc;

const INPUTS: &[&str] = &["x", "y", "rad", "ang", "zoom", "rot"];
const OUTPUTS: &[&str] = &["zoom", "rot", "x", "out"];

/// Deterministic input values, with exact zeros, integers and tiny values among them.
fn value(lane: usize, input: usize, call: usize) -> f64 {
    let h = (lane as u64 * 0x9E37_79B9 + input as u64 * 0x85EB_CA6B + call as u64 * 0xC2B2_AE35)
        .wrapping_mul(0x2545_F491_4F6C_DD1D);
    match h >> 61 {
        0 => 0.0,
        1 => ((h >> 20) % 5) as f64 - 2.0,
        2 => ((h >> 20) % 1000) as f64 * 1e-8,
        _ => ((h >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0,
    }
}

struct Side {
    ctx: Context,
    inputs: Vec<Var>,
    outputs: Vec<Var>,
}

impl Side {
    fn new(dialect: Dialect, src: &str) -> (Side, lactea_eel::Program) {
        let mut ctx = Context::new(Arc::new(GlobalMemory::with_dialect(dialect)));
        let inputs = INPUTS.iter().map(|n| ctx.var(n)).collect();
        let outputs = OUTPUTS.iter().map(|n| ctx.var(n)).collect();
        // a variable the program may read but never writes
        let k = ctx.var("k");
        ctx.set(k, 0.75);
        let prog = ctx.compile(src).expect("test program compiles");
        (
            Side {
                ctx,
                inputs,
                outputs,
            },
            prog,
        )
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn state(c: &Context) -> (Vec<(String, u64)>, Vec<u64>, Vec<u64>) {
    let vars = c
        .vars()
        .map(|(n, v)| (n.to_string(), v.to_bits()))
        .collect();
    let regs = (0..100).map(|i| c.global().reg(i).to_bits()).collect();
    let mem = (0..64).map(|i| c.megabuf(i).to_bits()).collect();
    (vars, regs, mem)
}

/// Runs `src` over `lanes` lanes three times (state carries over) both ways; returns whether
/// the lane-parallel path was taken.
fn check_dialect(dialect: Dialect, src: &str, lanes: usize) -> bool {
    let (mut a, pa) = Side::new(dialect, src);
    let (mut b, pb) = Side::new(dialect, src);
    let parallel = b.ctx.is_lane_parallel(&pb, &b.inputs, &b.outputs);
    for call in 0..3 {
        // the last input is the same in every lane: handed over as `Lane::All`
        let all = value(0, INPUTS.len(), call);
        let cols: Vec<Vec<f64>> = (0..INPUTS.len())
            .map(|i| {
                (0..lanes)
                    .map(|l| {
                        if i + 1 == INPUTS.len() {
                            all
                        } else {
                            value(l, i, call)
                        }
                    })
                    .collect()
            })
            .collect();
        // the scalar loop `run_lanes` stands for
        let mut want = Vec::new();
        for lane in 0..lanes {
            for (var, col) in a.inputs.iter().zip(&cols) {
                a.ctx.set(*var, col[lane]);
            }
            a.ctx.run(&pa);
            want.push(bits(
                &a.outputs.iter().map(|v| a.ctx.get(*v)).collect::<Vec<_>>(),
            ));
        }
        let mut inputs: Vec<(Var, Lane<'_>)> = b
            .inputs
            .iter()
            .zip(&cols)
            .map(|(v, c)| (*v, Lane::Each(c)))
            .collect();
        inputs[INPUTS.len() - 1].1 = Lane::All(all);
        let mut got = Vec::new();
        b.ctx
            .run_lanes(&pb, lanes, &inputs, &b.outputs, |lane, vals| {
                assert_eq!(lane, got.len());
                got.push(bits(vals));
            });
        assert_eq!(got, want, "outputs differ for {src:?}, call {call}");
        assert_eq!(
            state(&b.ctx),
            state(&a.ctx),
            "state differs for {src:?}, call {call}"
        );
    }
    parallel
}

fn check(src: &str, lanes: usize) -> bool {
    let p = check_dialect(Dialect::ProjectMEval, src, lanes);
    assert_eq!(
        check_dialect(Dialect::NsEel2, src, lanes),
        p,
        "dialects disagree on {src:?}"
    );
    p
}

#[test]
fn per_vertex_programs_run_lane_parallel() {
    let lane_parallel = [
        "zoom = zoom + 0.05 * sin(rad * 3 + k) * (1 - rad); rot = rot + 0.02 * cos(ang * 2);",
        "d = sqrt(sqr(x - 0.5) + sqr(y - 0.5)); zoom = zoom + if(above(d, 0.3), 0.01 * sin(d * 20), -0.01 * cos(d * 20)); out = d;",
        "zoom = zoom + equal(int(x * 8) % 2, int(y * 8) % 2) * 0.01 + bnot(below(rad, 0.2)) * 0.002;",
        "a = x * 1.5 + y * 0.5 - rad * 0.25; b = a * a + ang * 0.1; out = (b - a) / (rad + 1.5) + a * b;",
        // assignments under a condition, to inputs and to a variable read only after them
        "if(above(x, 0), zoom = 2; t = x * 3; rot = t, rot = -1); out = 1;",
        "x > 0 ? (zoom += 1) : (zoom -= 1); y < 0 && (rot = ang); y > 0.5 || (rot *= 2); out = zoom;",
        "out = atan2(y, x) + pow(abs(x), y) + min(x, y) + max(x, y) + sigmoid(x, y) + floor(x) + ceil(y);",
        "out = x % y + (x | y) + (x & y) + band(x, y) + bor(x, y) + sign(x) + invsqrt(abs(y) + 1);",
        "out = tan(x) + asin(x) + acos(y) + atan(x) + exp(y) + log(x) + log10(y) + x ^ y + x / y;",
        "out = exec2(t = x, t * 2); zoom = (zoom = 3) + zoom; rot = rot + (rot = 2);",
        "t = x; t *= y; t /= rad; t %= 3; t ^= 0.5; t |= 1; t &= 7; out = t;",
        "out = k * 2 + reg05;",
        // chains long enough to be flattened; `&&` / `||` operands store only in the lanes that reach them
        "out = x + y - rad * 2 + ang - x / 3 + y * k + rad - 1 + x + y - ang * x + 4 - y;",
        "x > -1 && x < 1 && y > -1 && (zoom = 7) && y < 1.5 && rad > -1 && (rot = y) && ang < 1 && (rad = 5) && k && (x = 3);",
        "x > 1 || y > 1 || (zoom = 0) || rad > 1 || (rot = y) || ang > 1 || x < -1 || (rad = 0) || y < -1 || (x = 9) || k; out = x;",
        "out = (x > 0 && y > 0 || rad > 0 && ang > 0 || x < -1 && y < -1 || (zoom = x) && rad < 0 || ang < 0 && (rot = 1));",
        "x = 1; out = x;",
        "// only a comment",
    ];
    for src in lane_parallel {
        for lanes in [0, 1, 63, 64, 65, 200] {
            assert!(check(src, lanes), "expected lane-parallel: {src:?}");
        }
    }
}

#[test]
fn programs_that_carry_state_run_lane_by_lane() {
    let scalar = [
        // a variable read before this run wrote it, written later on: carries over
        "out = t; t = x;",
        "n = n + 1; zoom = zoom + n * 0.001;",
        // written on some paths only, and an output
        "if(above(x, 0), out = x, 0);",
        // effects outside the context's variables
        "out = rand(10);",
        "megabuf(3) = x; out = megabuf(2);",
        "out = gmegabuf(1); gmegabuf(1) = x;",
        "reg05 = x; out = reg05;",
        "reg05 += x;",
        "loop(3, out = out + x);",
        "i = 0; while(i += 1; i < 3); out = i;",
        "exec3(x, y, out = rad);",
        "if(above(x, 0), a, b) = 3; out = a + b;",
        "memset(0, x, 4); out = megabuf(1);",
    ];
    for src in scalar {
        for lanes in [0, 1, 64, 130] {
            assert!(!check(src, lanes), "expected lane by lane: {src:?}");
        }
    }
}

#[test]
fn inputs_outside_the_program_and_registers() {
    let mut ctx = Context::new(Arc::new(GlobalMemory::new()));
    let (x, out, reg) = (ctx.var("x"), ctx.var("out"), ctx.var("reg07"));
    let prog = ctx.compile("out = x * 2;").expect("compiles");
    assert!(ctx.is_lane_parallel(&prog, &[x], &[out]));
    // registers are shared with other contexts: always lane by lane
    assert!(!ctx.is_lane_parallel(&prog, &[x, reg], &[out]));
    assert!(!ctx.is_lane_parallel(&prog, &[x], &[out, reg]));
    let mut seen = Vec::new();
    ctx.run_lanes(&prog, 3, &[(x, Lane::All(1.5))], &[out, x], |l, v| {
        seen.push((l, v.to_vec()))
    });
    assert_eq!(
        seen,
        [
            (0, vec![3.0, 1.5]),
            (1, vec![3.0, 1.5]),
            (2, vec![3.0, 1.5])
        ]
    );
    // a program of another context is not run
    let mut other = Context::new(Arc::new(GlobalMemory::new()));
    let ox = other.var("x");
    assert!(!other.is_lane_parallel(&prog, &[ox], &[]));
    let mut n = 0;
    other.run_lanes(&prog, 5, &[(ox, Lane::All(1.0))], &[], |_, _| n += 1);
    assert_eq!(n, 5);
}

/// Lane-parallel evaluation recurses like the scalar interpreter: programs at the default nesting limit fit the
/// stack that limit is sized for, an unoptimised build included.
#[test]
fn lanes_at_the_nesting_limit_fit_a_small_stack() {
    for (dialect, stack) in [
        (Dialect::ProjectMEval, 256 << 10),
        (Dialect::NsEel2, 1 << 20),
    ] {
        let run = move || {
            for (pre, suf) in [
                ("sin(", ")"),
                ("-", ""),
                ("if(x,", ",2)"),
                ("2^", ""),
                ("1+(", ")"),
                ("(out=1;", ")"),
                ("out=", ""),
                ("(x&&", ")"),
                ("(1+x-y*1+2-3+x-y+x-", ")"),
                ("atan2(1,", ")"),
            ] {
                let mut ctx = Context::new(Arc::new(GlobalMemory::with_dialect(dialect)));
                let (x, out) = (ctx.var("x"), ctx.var("out"));
                let _ = ctx.var("y");
                let prog = (1..400)
                    .rev()
                    .find_map(|n| {
                        ctx.compile(&format!("out={}x{};", pre.repeat(n), suf.repeat(n)))
                            .ok()
                    })
                    .expect("some depth compiles");
                assert!(ctx.is_lane_parallel(&prog, &[x], &[out]), "{pre}");
                let mut n = 0;
                ctx.run_lanes(&prog, 70, &[(x, Lane::All(0.5))], &[out], |_, _| n += 1);
                assert_eq!(n, 70);
            }
        };
        std::thread::Builder::new()
            .stack_size(stack)
            .spawn(run)
            .expect("spawn")
            .join()
            .expect("lanes at the nesting limit");
    }
}
