//! Engine wiring of the renderer's opt-in output options (flash limit, render scale) and of off-thread preset
//! preparation. Skipped (with a note) when there is no GPU adapter.

use lactea::{Engine, EngineConfig, FrameClock, Transition};
use lactea_testutil::{gpu_or_skip, read_rgba8};

const BRIGHT: &str =
    "[preset00]\nfDecay=1\nwave_a=0\nob_size=0.5\nob_r=1\nob_g=1\nob_b=1\nob_a=1\n";
const DARK: &str = "[preset00]\nfDecay=1\nwave_a=0\n";

fn target(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn frame(
    e: &mut Engine,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    n: u32,
) -> Vec<u8> {
    let view = tex.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    e.render(
        &mut enc,
        &view,
        FrameClock {
            time: f64::from(n) / 60.0,
            frame: n,
        },
    );
    queue.submit(Some(enc.finish()));
    read_rgba8(device, queue, tex, tex.width(), tex.height())
}

fn cfg() -> EngineConfig {
    EngineConfig {
        width: 64,
        height: 48,
        mesh: [16, 12],
        ..Default::default()
    }
}

fn brightness(px: &[u8]) -> u32 {
    px.chunks(4).map(|p| u32::from(p[0])).sum()
}

/// A hard cut from a dark to a white preset: the limited picture rises by at most `limit * dt` per frame, through
/// the preset change, while the unlimited one jumps at once.
#[test]
fn flash_limit_holds_across_a_preset_change_and_a_soft_cut() {
    let (device, queue) = gpu_or_skip!();
    let tex = target(&device, 64, 48);
    let run = |limit: Option<f32>| {
        let mut e = Engine::new(
            &device,
            &queue,
            EngineConfig {
                flash_limit: limit,
                ..cfg()
            },
        )
        .unwrap();
        e.load_preset(DARK.as_bytes(), "dark", Transition::Cut)
            .unwrap();
        for n in 0..3 {
            frame(&mut e, &device, &queue, &tex, n);
        }
        e.load_preset(
            BRIGHT.as_bytes(),
            "bright",
            Transition::Soft { seconds: 0.5 },
        )
        .unwrap();
        (3..8)
            .map(|n| brightness(&frame(&mut e, &device, &queue, &tex, n)))
            .collect::<Vec<_>>()
    };
    let free = run(None);
    let limited = run(Some(0.6));
    // 0.6 per second at 60 fps: at most 0.01 per frame, i.e. 2.55 levels
    let step_cap = 3 * 64 * 48; // generous: 3 levels per pixel
    for w in limited.windows(2) {
        assert!(w[1].saturating_sub(w[0]) <= step_cap, "{limited:?}");
    }
    assert!(limited.last() < free.last(), "{limited:?} vs {free:?}");
}

/// Render scale 0.5 still fills the full-size target, and the soft cut blends at that scale.
#[test]
fn render_scale_renders_to_the_full_size_target_through_a_soft_cut() {
    let (device, queue) = gpu_or_skip!();
    let tex = target(&device, 64, 48);
    let mut e = Engine::new(
        &device,
        &queue,
        EngineConfig {
            render_scale: 0.5,
            ..cfg()
        },
    )
    .unwrap();
    assert_eq!(e.output_size(), (64, 48));
    assert_eq!((e.config().width, e.config().height), (32, 24));
    e.load_preset(BRIGHT.as_bytes(), "a", Transition::Cut)
        .unwrap();
    for n in 0..3 {
        frame(&mut e, &device, &queue, &tex, n);
    }
    e.load_preset(DARK.as_bytes(), "b", Transition::Soft { seconds: 1.0 })
        .unwrap();
    let px = frame(&mut e, &device, &queue, &tex, 3);
    assert_eq!(px.len(), 64 * 48 * 4);
    assert!(brightness(&px) > 0);
    // the whole target is covered, not only the internal-size corner
    let last = &px[(64 * 48 - 1) * 4..][..4];
    let first = &px[..4];
    assert!(last[3] > 0 && first[3] > 0, "{first:?} {last:?}");
    // a resize keeps the scale
    e.resize(80, 60).unwrap();
    assert_eq!((e.config().width, e.config().height), (40, 30));
}

/// Preparing on another thread and committing gives the frames `load_preset` gives.
#[test]
fn a_preset_prepared_on_another_thread_renders_like_load_preset() {
    let (device, queue) = gpu_or_skip!();
    let tex = target(&device, 64, 48);
    let milk = "[preset00]\nMILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=2\nPSVERSION_COMP=2\n\
        per_frame_init_1=q1=rand(100)*0.01;\nper_frame_1=zoom=1.01+q1*0.01;\nwave_a=1\n\
        warp_1=`shader_body\nwarp_2=`{\nwarp_3=`  ret = tex2D(sampler_main, uv).xyz * 0.98;\nwarp_4=`}\n\
        comp_1=`shader_body\ncomp_2=`{\ncomp_3=`  ret = tex2D(sampler_main, uv).xyz + 0.1 * uv.x;\ncomp_4=`}\n";
    let direct = {
        let mut e = Engine::new(&device, &queue, cfg()).unwrap();
        e.load_preset(milk.as_bytes(), "p", Transition::Cut)
            .unwrap();
        (0..5)
            .map(|n| frame(&mut e, &device, &queue, &tex, n))
            .collect::<Vec<_>>()
    };
    let prepared = {
        let mut e = Engine::new(&device, &queue, cfg()).unwrap();
        let preparer = e.preparer();
        let prepared = std::thread::spawn(move || preparer.prepare(milk.as_bytes(), "p"))
            .join()
            .unwrap()
            .unwrap();
        assert_eq!(prepared.name(), "p");
        e.load_prepared(prepared, Transition::Cut).unwrap();
        (0..5)
            .map(|n| frame(&mut e, &device, &queue, &tex, n))
            .collect::<Vec<_>>()
    };
    assert_eq!(direct, prepared);
    // a malformed preset fails in the worker
    let e = Engine::new(&device, &queue, cfg()).unwrap();
    assert!(e.prepare_preset(b"", "empty").is_err());
}
