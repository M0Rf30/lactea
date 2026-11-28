//! Expression and shader budgets: a preset whose loops never end, or that fills every megabuf, still renders its
//! frames in bounded time and memory. Skipped (with a note) without a GPU adapter.

use lactea::{Engine, EngineConfig, FrameClock, Transition};
use lactea_testutil::gpu_or_skip;
use std::time::{Duration, Instant};

const W: u32 = 32;
const H: u32 = 18;

fn engine(device: &wgpu::Device, queue: &wgpu::Queue, cfg: EngineConfig) -> Engine {
    Engine::new(
        device,
        queue,
        EngineConfig {
            width: W,
            height: H,
            mesh: [8, 6],
            ..cfg
        },
    )
    .expect("engine")
}

fn target(device: &wgpu::Device) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("budget target"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

fn render(
    engine: &mut Engine,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    frames: u32,
) {
    for frame in 0..frames {
        let mut enc = device.create_command_encoder(&Default::default());
        engine.render(
            &mut enc,
            view,
            FrameClock {
                time: f64::from(frame) / 60.0,
                frame,
            },
        );
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

fn preset(per_frame: &str, comp: Option<&str>) -> Vec<u8> {
    let mut s = String::from(
        "[preset00]\nMILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=2\nPSVERSION_COMP=2\n",
    );
    s.push_str(&format!("per_frame_1={per_frame}\n"));
    if let Some(c) = comp {
        s.push_str(&format!("comp_1=`shader_body {{ {c} }}\n"));
    }
    s.into_bytes()
}

#[test]
fn endless_expression_loops_are_cut_by_the_loop_budget() {
    let (device, queue) = gpu_or_skip!();
    let mut e = engine(
        &device,
        &queue,
        EngineConfig {
            loop_budget: Some(100_000),
            ..Default::default()
        },
    );
    let view = target(&device);
    // 2^40 iterations per frame without a budget
    e.load_preset(
        &preset("loop(1048576, loop(1048576, n = n + 1));", None),
        "loops",
        Transition::Cut,
    )
    .expect("load");
    let t = Instant::now();
    render(&mut e, &device, &queue, &view, 3);
    assert!(t.elapsed() < Duration::from_secs(30), "{:?}", t.elapsed());
    let u = e.expression_usage().expect("usage");
    assert!(u.loops_cut);
    assert_eq!(u.loop_iterations, 100_000);
}

#[test]
fn megabuf_floods_are_bounded_by_the_memory_budget() {
    let (device, queue) = gpu_or_skip!();
    let budget = 4 * lactea_eel::MEM_BLOCK_BYTES;
    let mut e = engine(
        &device,
        &queue,
        EngineConfig {
            memory_budget: Some(budget),
            ..Default::default()
        },
    );
    let view = target(&device);
    // 64 MiB of megabuf and of gmegabuf without a budget
    e.load_preset(
        &preset("memset(0, 1, 8388608); gmegabuf(4000000) = 1;", None),
        "memory",
        Transition::Cut,
    )
    .expect("load");
    render(&mut e, &device, &queue, &view, 2);
    let u = e.expression_usage().expect("usage");
    assert!(u.memory_refused);
    assert_eq!(u.memory_bytes, budget);
}

#[test]
fn budgets_stay_out_of_the_way_of_ordinary_presets() {
    let (device, queue) = gpu_or_skip!();
    let mut e = engine(
        &device,
        &queue,
        EngineConfig {
            loop_budget: Some(1_000_000),
            memory_budget: Some(64 << 20),
            ..Default::default()
        },
    );
    let view = target(&device);
    e.load_preset(
        &preset("loop(1000, megabuf(n) = n; n = n + 1);", None),
        "ordinary",
        Transition::Cut,
    )
    .expect("load");
    render(&mut e, &device, &queue, &view, 3);
    let u = e.expression_usage().expect("usage");
    assert!(!u.loops_cut && !u.memory_refused);
    assert_eq!(u.loop_iterations, 1000);
}

#[test]
fn endless_shader_loops_are_cut_by_the_shader_loop_budget() {
    let (device, queue) = gpu_or_skip!();
    let mut e = engine(
        &device,
        &queue,
        EngineConfig {
            shader_loop_budget: Some(4096),
            ..Default::default()
        },
    );
    let view = target(&device);
    let report = e
        .load_preset(
            &preset("", Some("float x = 0; while (1) { x += 0.001; } for (;;) { x += 0.001; } ret = frac(x);")),
            "shader",
            Transition::Cut,
        )
        .expect("load");
    assert!(
        report.shader_fallbacks.is_empty(),
        "{:?}",
        report.shader_fallbacks
    );
    let t = Instant::now();
    render(&mut e, &device, &queue, &view, 2);
    assert!(t.elapsed() < Duration::from_secs(60), "{:?}", t.elapsed());
}
