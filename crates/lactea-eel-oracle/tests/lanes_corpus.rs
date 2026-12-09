//! Corpus check of `Context::run_lanes`: every per-vertex and per-point block of every preset
//! under the corpus root runs over a few hundred lanes both lane-parallel (where it qualifies)
//! and as the scalar loop it stands for; outputs, variables, registers and memory must agree bit
//! for bit.  Prints how many blocks qualify.
//!
//! Same corpus settings as `corpus.rs`: `LACTEA_CORPUS=<dir>`, `LACTEA_CORPUS_LIMIT=<n>`.

use lactea_eel::{Context, GlobalMemory, Lane, PROJECTM_DEFAULT_SEED, Var};
use lactea_eel_oracle::diff::{Rng, hash_str, input_value};
use lactea_eel_oracle::preset_code::{BlockKind, extract_blocks, list_presets, read_preset};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const PIXEL_IN: &[&str] = &[
    "x", "y", "rad", "ang", "zoom", "zoomexp", "rot", "warp", "cx", "cy", "dx", "dy", "sx", "sy",
];
const PIXEL_OUT: &[&str] = &[
    "zoom", "zoomexp", "rot", "warp", "cx", "cy", "dx", "dy", "sx", "sy",
];
const POINT_IN: &[&str] = &["sample", "value1", "value2", "x", "y", "r", "g", "b", "a"];
const POINT_OUT: &[&str] = &["x", "y", "r", "g", "b", "a"];
const LANES: usize = 150;
const CALLS: usize = 3;

#[derive(Default)]
struct Report {
    blocks: usize,
    parallel: usize,
    failures: Vec<String>,
}

fn side(
    code: &str,
    inputs: &[&str],
    outputs: &[&str],
) -> Option<(Context, Vec<Var>, Vec<Var>, lactea_eel::Program)> {
    let gm = Arc::new(GlobalMemory::new());
    gm.set_rng_seed(u64::from(PROJECTM_DEFAULT_SEED));
    let mut ctx = Context::new(gm);
    let i = inputs.iter().map(|n| ctx.var(n)).collect();
    let o = outputs.iter().map(|n| ctx.var(n)).collect();
    let prog = ctx.compile(code).ok()?;
    Some((ctx, i, o, prog))
}

fn state(c: &Context) -> Vec<u64> {
    let mut s: Vec<u64> = c.vars().map(|(_, v)| v.to_bits()).collect();
    s.extend((0..100).map(|i| c.global().reg(i).to_bits()));
    s.extend((0..256).map(|i| c.megabuf(i).to_bits()));
    s
}

fn check_block(path: &str, kind: BlockKind, code: &str, rep: &mut Report) {
    let (inputs, outputs) = match kind {
        BlockKind::Pixel => (PIXEL_IN, PIXEL_OUT),
        BlockKind::WavePoint(_) => (POINT_IN, POINT_OUT),
        _ => return,
    };
    let (Some(a), Some(b)) = (side(code, inputs, outputs), side(code, inputs, outputs)) else {
        return;
    };
    let (mut ca, ia, oa, pa) = a;
    let (mut cb, ib, ob, pb) = b;
    rep.blocks += 1;
    if cb.is_lane_parallel(&pb, &ib, &ob) {
        rep.parallel += 1;
    }
    let mut rng = Rng::new(hash_str(path) ^ hash_str(&format!("{kind:?}")));
    // identical starting values for every variable the block knows
    let names: Vec<String> = ca.vars().map(|(n, _)| n.to_string()).collect();
    for n in &names {
        let v = input_value(n, &mut rng, 0);
        let (va, vb) = (ca.var(n), cb.var(n));
        ca.set(va, v);
        cb.set(vb, v);
    }
    for call in 0..CALLS {
        let cols: Vec<Vec<f64>> = inputs
            .iter()
            .map(|n| (0..LANES).map(|_| input_value(n, &mut rng, call)).collect())
            .collect();
        let mut want = Vec::with_capacity(LANES);
        for lane in 0..LANES {
            for (v, c) in ia.iter().zip(&cols) {
                ca.set(*v, c[lane]);
            }
            ca.run(&pa);
            want.push(oa.iter().map(|v| ca.get(*v).to_bits()).collect::<Vec<_>>());
        }
        let lanes: Vec<(Var, Lane<'_>)> = ib
            .iter()
            .zip(&cols)
            .map(|(v, c)| (*v, Lane::Each(c)))
            .collect();
        let mut got = Vec::with_capacity(LANES);
        cb.run_lanes(&pb, LANES, &lanes, &ob, |_, v| {
            got.push(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        });
        if got != want || state(&ca) != state(&cb) {
            rep.failures.push(format!("{path} {kind:?} call {call}"));
            return;
        }
    }
}

#[test]
fn corpus_lanes_match_scalar() {
    let root =
        std::env::var("LACTEA_CORPUS").unwrap_or_else(|_| "/usr/share/projectM/presets".into());
    let mut presets = list_presets(Path::new(&root));
    if presets.is_empty() {
        eprintln!("corpus {root} not found; skipping");
        return;
    }
    if let Ok(l) = std::env::var("LACTEA_CORPUS_LIMIT") {
        presets.truncate(
            l.parse()
                .unwrap_or_else(|e| panic!("LACTEA_CORPUS_LIMIT={l:?} is not a count: {e}")),
        );
    }
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let reps: Vec<Report> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut rep = Report::default();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = presets.get(i) else {
                            break;
                        };
                        let Some(text) = read_preset(path) else {
                            continue;
                        };
                        let name = path.display().to_string();
                        for b in extract_blocks(&text) {
                            check_block(&name, b.kind, &b.code, &mut rep);
                        }
                    }
                    rep
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker"))
            .collect()
    });
    let mut all = Report::default();
    for r in reps {
        all.blocks += r.blocks;
        all.parallel += r.parallel;
        all.failures.extend(r.failures);
    }
    eprintln!(
        "lanes corpus: {} presets, {} per-vertex/per-point blocks, {} lane-parallel",
        presets.len(),
        all.blocks,
        all.parallel
    );
    assert!(
        all.failures.is_empty(),
        "{} blocks differ, first: {:?}",
        all.failures.len(),
        &all.failures[..all.failures.len().min(10)]
    );
}
