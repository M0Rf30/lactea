//! `cargo bench -p lactea-eel-oracle` : ns per evaluation of representative MilkDrop programs,
//! lactea-eel (one run per point, and `Context::run_lanes` over all points of a frame) vs
//! projectm-eval (C interpreter).
//!
//! Per-vertex scenario: 49*37 mesh points x 600 frames = 1,087,800 evaluations; every
//! evaluation sets x/y/rad/ang and the ten motion variables (like the engine does per vertex), runs
//! the program and reads back the outputs.  Both sides use pre-resolved variable handles.
//! Unix only: CPU time comes from `clock_gettime(CLOCK_THREAD_CPUTIME_ID)`.

#[cfg(not(unix))]
compile_error!("eval_bench needs a Unix target (clock_gettime thread CPU time)");

use lactea_eel::{Context, GlobalMemory, Lane};
use lactea_eel_oracle::{OracleContext, OracleGlobals};
use std::hint::black_box;
use std::sync::Arc;

/// CPU time of the calling thread in seconds (immune to other processes hogging the machine).
fn cpu_now() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid pointer to a timespec; CLOCK_THREAD_CPUTIME_ID is always available on Linux.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

const GX: usize = 49;
const GY: usize = 37;
const FRAMES: usize = 600;

const PER_VERTEX: &str = "
zoom = zoom + 0.05 * sin(rad * 3 + time) * (1 - rad);
rot = rot + 0.02 * cos(ang * 2 + time * 0.5) * rad;
dx = dx + 0.01 * sin(y * 10 + time) + q1 * 0.1;
dy = dy + 0.01 * cos(x * 10 + time) - q2 * 0.1;
d = sqrt(sqr(x - 0.5) + sqr(y - 0.5));
zoom = zoom + if(above(d, 0.3), 0.01 * sin(d * 20 + bass), -0.01 * cos(d * 20 - treb));
q = max(0, 1 - rad * rad);
sx = sx + q * 0.001 * (mid + 1);
sy = sy + abs(sin(ang * 3 + time)) * 0.001;
warp = warp + equal(int(x * 8) % 2, int(y * 8) % 2) * 0.01;
cx = cx + bnot(below(rad, 0.2)) * 0.002 * sin(time * 2);
";

const ARITH: &str = "
a = x * 1.5 + y * 0.5 - rad * 0.25;
b = a * a + ang * 0.1;
c = (b - a) / (rad + 1.5) + a * b - 0.3;
zoom = zoom + c * 0.01 + a * b * 0.001;
rot = rot + (a + b + c) * 0.0003;
";

const MEMLOOP: &str = "
i = 0;
loop(8, megabuf(i) = megabuf(i) * 0.9 + x * 0.1 + i; i += 1);
zoom = zoom + megabuf(3) * 0.001 + megabuf(7) * 0.0001;
t = 0; k = 0;
while(k += 1; t += k * 0.01; k < 4);
rot = rot + t * 0.001 + sin(y * 6) * 0.0005;
";

struct Result {
    ns_rust: f64,
    ns_lanes: f64,
    lane_parallel: bool,
    ns_c: f64,
    checksum_equal: bool,
}

/// The motion variables the engine resets to the per-frame values before every vertex.
const MOTION: [(&str, f64); 10] = [
    ("zoom", 1.0),
    ("zoomexp", 1.0),
    ("rot", 0.0),
    ("warp", 0.0),
    ("cx", 0.5),
    ("cy", 0.5),
    ("dx", 0.0),
    ("dy", 0.0),
    ("sx", 1.0),
    ("sy", 1.0),
];
/// Outputs summed into the checksum.
const SUMMED: [&str; 4] = ["zoom", "rot", "dx", "dy"];
const POINT: [&str; 4] = ["x", "y", "rad", "ang"];

fn bench(code: &str) -> Result {
    // precomputed per-vertex inputs (same for all)
    let mut pts = Vec::with_capacity(GX * GY);
    for j in 0..GY {
        for i in 0..GX {
            let px = i as f64 / (GX - 1) as f64;
            let py = j as f64 / (GY - 1) as f64;
            let (dxp, dyp) = (px - 0.5, py - 0.5);
            let r = (dxp * dxp + dyp * dyp).sqrt() * 2f64.sqrt();
            pts.push([px, py, r, dyp.atan2(dxp)]);
        }
    }
    let cols: [Vec<f64>; 4] = std::array::from_fn(|k| pts.iter().map(|p| p[k]).collect());

    // --- Rust, one run per point
    let mut rctx = Context::new(Arc::new(GlobalMemory::new()));
    let rpoint = POINT.map(|n| rctx.var(n));
    let rmotion = MOTION.map(|(n, v)| (rctx.var(n), v));
    let rsum = SUMMED.map(|n| rctx.var(n));
    let rtime = rctx.var("time");
    let prog = rctx.compile(code).expect("rust compile");

    // --- Rust, all points of a frame at once
    let mut lctx = Context::new(Arc::new(GlobalMemory::new()));
    let mut inputs: Vec<(_, Lane<'_>)> = POINT
        .iter()
        .zip(&cols)
        .map(|(n, c)| (lctx.var(n), Lane::Each(c)))
        .collect();
    inputs.extend(MOTION.map(|(n, v)| (lctx.var(n), Lane::All(v))));
    let lsum = SUMMED.map(|n| lctx.var(n));
    let ltime = lctx.var("time");
    let lprog = lctx.compile(code).expect("rust compile");
    let input_vars: Vec<_> = inputs.iter().map(|(v, _)| *v).collect();
    let lane_parallel = lctx.is_lane_parallel(&lprog, &input_vars, &lsum);

    // --- C
    let mut cctx = OracleContext::new(OracleGlobals::new());
    let cprog = cctx.compile(code).expect("C compile");
    let cpoint = POINT.map(|n| cctx.handle(n));
    let cmotion = MOTION.map(|(n, v)| (cctx.handle(n), v));
    let csum = SUMMED.map(|n| cctx.handle(n));
    let ctime = cctx.handle("time");

    let (mut best_r, mut best_l, mut best_c) = (f64::MAX, f64::MAX, f64::MAX);
    let (mut sum_r, mut sum_l, mut sum_c) = (0.0, 0.0, 0.0);
    for _round in 0..9 {
        sum_r = 0.0;
        let t0 = cpu_now();
        for f in 0..FRAMES {
            rctx.set(rtime, f as f64 / 60.0);
            for p in &pts {
                for (var, v) in rpoint.iter().zip(p) {
                    rctx.set(*var, *v);
                }
                for (var, v) in &rmotion {
                    rctx.set(*var, *v);
                }
                rctx.run(black_box(&prog));
                sum_r += rsum.iter().map(|v| rctx.get(*v)).sum::<f64>();
            }
        }
        best_r = best_r.min(cpu_now() - t0);

        sum_l = 0.0;
        let t0 = cpu_now();
        for f in 0..FRAMES {
            lctx.set(ltime, f as f64 / 60.0);
            lctx.run_lanes(black_box(&lprog), pts.len(), &inputs, &lsum, |_, v| {
                sum_l += v.iter().sum::<f64>()
            });
        }
        best_l = best_l.min(cpu_now() - t0);

        sum_c = 0.0;
        let t0 = cpu_now();
        // SAFETY: every handle was obtained from `cctx` above and `cctx` outlives this loop.
        unsafe {
            for f in 0..FRAMES {
                cctx.set_h(ctime, f as f64 / 60.0);
                for p in &pts {
                    for (h, v) in cpoint.iter().zip(p) {
                        cctx.set_h(*h, *v);
                    }
                    for (h, v) in &cmotion {
                        cctx.set_h(*h, *v);
                    }
                    cctx.run(black_box(&cprog));
                    sum_c += csum.iter().map(|h| cctx.get_h(*h)).sum::<f64>();
                }
            }
        }
        best_c = best_c.min(cpu_now() - t0);
    }
    let n = (GX * GY * FRAMES) as f64;
    Result {
        ns_rust: best_r / n * 1e9,
        ns_lanes: best_l / n * 1e9,
        lane_parallel,
        ns_c: best_c / n * 1e9,
        checksum_equal: [sum_l, sum_c]
            .iter()
            .all(|s| s.to_bits() == sum_r.to_bits() || (s.is_nan() && sum_r.is_nan())),
    }
}

fn main() {
    println!(
        "evaluations per run: {} ({}x{} points x {} frames); best of 9 rounds, thread CPU time",
        GX * GY * FRAMES,
        GX,
        GY,
        FRAMES
    );
    println!(
        "{:<14} {:>14} {:>14} {:>14} {:>8}  results-bitwise-equal",
        "program", "lactea-eel", "run_lanes", "projectm-eval", "ratio"
    );
    for (name, code) in [
        ("harness-only", "zoom = zoom;"),
        ("per-vertex", PER_VERTEX),
        ("arith", ARITH),
        ("megabuf+loop", MEMLOOP),
    ] {
        let r = bench(code);
        let lanes = if r.lane_parallel { "" } else { "*" };
        println!(
            "{:<14} {:>11.1} ns {:>10.1}{lanes:1} ns {:>11.1} ns {:>7.2}x  {}",
            name,
            r.ns_rust,
            r.ns_lanes,
            r.ns_c,
            r.ns_c / r.ns_rust,
            r.checksum_equal
        );
    }
    println!(
        "* run_lanes went lane by lane (the program carries state from one point to the next)"
    );
}
