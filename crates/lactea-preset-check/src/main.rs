//! `lactea-preset-check`: load and render every preset under a directory on a headless device and write one TSV row
//! per preset, for curating a preset bundle (`scripts/preset_bundle.py`).
//!
//! The engine runs with the expression budgets set to the largest finite value, so the counters report what each
//! preset uses without cutting anything; the bundle script then applies the limits a host ships with. Columns:
//! path (relative to the root, `/`-separated), status (`ok`, `load_error: ...` or `panic`), compatibility mode,
//! loop iterations of the per-frame init code, most loop iterations of one frame, most expression memory held,
//! load time, slowest / mean CPU time of one `Engine::render` call and mean time from submitting a frame to the
//! device finishing it (ms; on a software device a measure of the shaders' cost), shader fallbacks, textures loaded
//! and textures not found (`,`-separated).

use anyhow::{Context, Result, bail};
use clap::Parser;
use lactea::{Engine, EngineConfig, FrameClock, Transition};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Render every preset of a collection headless and report what it needs")]
struct Args {
    /// Directory searched for presets (recursively; no `.milk2`).
    presets: PathBuf,
    /// Texture directory handed to the engine.
    #[arg(long)]
    textures: PathBuf,
    /// Output TSV.
    #[arg(long)]
    out: PathBuf,
    /// Frames rendered per preset.
    #[arg(long, default_value_t = 60)]
    frames: u32,
    /// Render size.
    #[arg(long, default_value_t = 320)]
    width: u32,
    #[arg(long, default_value_t = 180)]
    height: u32,
    /// Check only every `shards`-th preset, starting at `shard` (parallel runs).
    #[arg(long, default_value_t = 0)]
    shard: usize,
    #[arg(long, default_value_t = 1)]
    shards: usize,
}

struct Row {
    status: String,
    compat: String,
    init_loops: u64,
    frame_loops: u64,
    memory: usize,
    load_ms: f64,
    frame_ms_max: f64,
    frame_ms_mean: f64,
    gpu_ms_mean: f64,
    fallbacks: usize,
    textures: Vec<String>,
    missing: Vec<String>,
}

impl Row {
    fn failed(status: String) -> Self {
        Row {
            status,
            compat: String::new(),
            init_loops: 0,
            frame_loops: 0,
            memory: 0,
            load_ms: 0.0,
            frame_ms_max: 0.0,
            frame_ms_mean: 0.0,
            gpu_ms_mean: 0.0,
            fallbacks: 0,
            textures: Vec::new(),
            missing: Vec::new(),
        }
    }
}

/// Deterministic test signal: a sine sweep plus a pseudo-random component, one frame (1/30 s at 44.1 kHz) per call.
fn pcm_frame(frame: u32) -> Vec<f32> {
    (0..1470 * 2)
        .map(|i| {
            let t = (frame as usize * 1470 * 2 + i) as f32;
            let noise = ((i * 7919 + frame as usize * 104_729) % 97) as f32 / 97.0 - 0.5;
            (t * 0.05).sin() * 0.5 + noise * 0.3
        })
        .collect()
}

fn check(
    engine: &mut Engine,
    gpu: &lactea_host::gpu::Gpu,
    view: &wgpu::TextureView,
    bytes: &[u8],
    name: &str,
    frames: u32,
) -> Row {
    let t0 = Instant::now();
    let report = match engine.load_preset(bytes, name, Transition::Cut) {
        Ok(r) => r,
        Err(e) => {
            return Row::failed(format!(
                "load_error: {}",
                e.to_string().replace(['\t', '\n'], " ")
            ));
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let init_loops = engine.expression_usage().map_or(0, |u| u.loop_iterations);
    let (mut frame_loops, mut memory, mut frame_ms_max, mut total_ms, mut gpu_ms) =
        (0u64, 0usize, 0f64, 0f64, 0f64);
    for frame in 0..frames {
        engine.push_pcm_f32(&pcm_frame(frame), 2);
        let t = Instant::now();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        engine.render(
            &mut enc,
            view,
            FrameClock {
                time: f64::from(frame) / 30.0,
                frame,
            },
        );
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        gpu.queue.submit(Some(enc.finish()));
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        gpu_ms += t.elapsed().as_secs_f64() * 1e3;
        frame_ms_max = frame_ms_max.max(ms);
        total_ms += ms;
        if let Some(u) = engine.expression_usage() {
            frame_loops = frame_loops.max(u.loop_iterations);
            memory = memory.max(u.memory_bytes);
        }
    }
    Row {
        status: "ok".into(),
        compat: format!("{:?}", report.compat),
        init_loops,
        frame_loops,
        memory,
        load_ms,
        frame_ms_max,
        frame_ms_mean: total_ms / f64::from(frames.max(1)),
        gpu_ms_mean: gpu_ms / f64::from(frames.max(1)),
        fallbacks: report.shader_fallbacks.len(),
        textures: report
            .resolved_textures
            .into_iter()
            .map(|(_, loaded)| loaded)
            .collect(),
        missing: report.unresolved_textures,
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    if a.shards == 0 || a.shard >= a.shards {
        bail!("--shard must be below --shards");
    }
    let gpu = lactea_host::gpu::init_gpu().map_err(anyhow::Error::msg)?;
    eprintln!("adapter: {}", gpu.adapter_name);
    let (_target, view) = lactea_host::gpu::create_target(&gpu.device, a.width, a.height);
    let new_engine = || -> Result<Engine> {
        let cfg = EngineConfig {
            width: a.width,
            height: a.height,
            fps: 30,
            auto_compat: true,
            // finite, so the counters run, but never reached
            loop_budget: Some(u64::MAX - 1),
            memory_budget: Some(usize::MAX - 1),
            ..Default::default()
        };
        let mut e =
            Engine::new(&gpu.device, &gpu.queue, cfg).map_err(|e| anyhow::anyhow!("{e}"))?;
        e.set_texture_provider(Box::new(lactea_host::DirTextures::scan(&a.textures)));
        Ok(e)
    };
    let mut engine = new_engine()?;
    let presets = lactea_host::scan_preset_files(&a.presets, true, false);
    if presets.is_empty() {
        bail!("no presets under {}", a.presets.display());
    }
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(&a.out).with_context(|| format!("creating {}", a.out.display()))?,
    );
    for (i, path) in presets
        .iter()
        .enumerate()
        .filter(|(i, _)| i % a.shards == a.shard)
    {
        let rel = path
            .strip_prefix(&a.presets)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let row = match catch_unwind(AssertUnwindSafe(|| {
            check(&mut engine, &gpu, &view, &bytes, &rel, a.frames)
        })) {
            Ok(r) => r,
            Err(_) => {
                // the engine may be half way through a frame: start over with a fresh one
                engine = new_engine()?;
                Row::failed("panic".into())
            }
        };
        writeln!(
            out,
            "{rel}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}",
            row.status,
            row.compat,
            row.init_loops,
            row.frame_loops,
            row.memory,
            row.load_ms,
            row.frame_ms_max,
            row.frame_ms_mean,
            row.gpu_ms_mean,
            row.fallbacks,
            row.textures.join(","),
            row.missing.join(","),
        )?;
        if i % 500 == a.shard {
            out.flush()?;
            eprintln!("{}/{}", i + 1, presets.len());
        }
    }
    out.flush()?;
    Ok(())
}
