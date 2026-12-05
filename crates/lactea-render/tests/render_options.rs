// SPDX-FileCopyrightText: 2026 Gianluca Boiano
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Opt-in renderer options: flash limit, render scale, keeping the feedback image on resize, warped-stage capture.
//! They skip (with a message) when no adapter is available, or fail if `LACTEA_REQUIRE_GPU` is set.

// Pixel buffers are walked four bytes at a time; clarity over lint style.
#![allow(clippy::chunks_exact_to_as_chunks)]

use lactea_abi::dump::Stage;
use lactea_render::{FrameInput, RenderConfig, RenderError, Renderer};
use lactea_testutil::{gpu_or_skip, quiet_input, read_rgba8};

fn cfg(w: u32, h: u32) -> RenderConfig {
    RenderConfig {
        width: w,
        height: h,
        mesh: [16, 12],
        ..RenderConfig::default()
    }
}

fn target(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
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
    });
    let v = t.create_view(&wgpu::TextureViewDescriptor::default());
    (t, v)
}

fn render_at(
    r: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    time: f64,
    view: &wgpu::TextureView,
) {
    let mut f: FrameInput = quiet_input();
    f.time = time;
    let mut enc = device.create_command_encoder(&Default::default());
    r.render_frame(&mut enc, &f, view).unwrap();
    queue.submit(Some(enc.finish()));
}

fn solid(w: u32, h: u32, v: u8) -> Vec<u8> {
    (0..w * h).flat_map(|_| [v, v, v, 255]).collect()
}

/// Red ramps with x, green with y; opaque.
fn gradient(w: u32, h: u32) -> Vec<u8> {
    let mut d = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            d.extend_from_slice(&[(x * 255 / (w - 1)) as u8, (y * 255 / (h - 1)) as u8, 0, 255]);
        }
    }
    d
}

/// A black-to-white flip is limited to `limit * dt` per frame and the image then climbs at that rate, while a limit
/// above the change leaves the picture as it is and off draws the flip at once.
#[test]
fn flash_limit_slows_a_black_to_white_flip() {
    let (device, queue) = gpu_or_skip!();
    let (w, h) = (16, 12);
    let dt = 1.0 / 60.0;
    let run = |limit: Option<f32>, frames: usize| {
        let mut r = Renderer::new(&device, &queue, cfg(w, h)).unwrap();
        r.set_flash_limit(limit).unwrap();
        let (t, view) = target(&device, w, h);
        render_at(&mut r, &device, &queue, 0.0, &view);
        r.inject_main(&solid(w, h, 255)).unwrap();
        let mut shots = Vec::new();
        for i in 0..frames {
            render_at(&mut r, &device, &queue, dt * (i + 1) as f64, &view);
            shots.push(read_rgba8(&device, &queue, &t, w, h));
        }
        shots
    };

    let off = run(None, 1);
    // the composite hue-shifts the flat white, so the unlimited picture is the reference
    assert!(
        off[0]
            .chunks_exact(4)
            .all(|p| p[..3].iter().all(|&c| c > 150))
    );

    // 0.6 per second at 60 fps: 0.01 (2.55 levels) per frame, in every channel of every pixel
    let limited = run(Some(0.6), 12);
    for (n, shot) in limited.iter().enumerate() {
        let step = 0.01 * 255.0 * (n + 1) as f32;
        for (p, full) in shot.chunks_exact(4).zip(off[0].chunks_exact(4)) {
            for c in 0..3 {
                let want = step.min(f32::from(full[c]));
                assert!(
                    (f32::from(p[c]) - want).abs() <= 1.5,
                    "frame {n} channel {c}: {} vs {want}",
                    p[c]
                );
            }
        }
    }

    // a limit that allows the whole change in one frame changes nothing
    let loose = run(Some(120.0), 1);
    assert_eq!(loose[0], off[0]);
}

#[test]
fn flash_limit_rejects_bad_values_and_switches_off() {
    let (device, queue) = gpu_or_skip!();
    let mut r = Renderer::new(&device, &queue, cfg(16, 12)).unwrap();
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            r.set_flash_limit(Some(bad)),
            Err(RenderError::Invalid(_))
        ));
    }
    assert_eq!(r.flash_limit(), None);
    r.set_flash_limit(Some(0.6)).unwrap();
    assert_eq!(r.flash_limit(), Some(0.6));
    r.set_flash_limit(None).unwrap();
    assert_eq!(r.flash_limit(), None);
}

/// At scale 0.5 the chain is half size, the target is full size and gets a smooth (bilinear) upsample.
#[test]
fn render_scale_renders_small_and_upsamples_bilinearly() {
    let (device, queue) = gpu_or_skip!();
    let mut r = Renderer::new(&device, &queue, cfg(64, 48)).unwrap();
    assert_eq!(r.render_scale(), 1.0);
    r.set_render_scale(0.5).unwrap();
    assert_eq!((r.config().width, r.config().height), (32, 24));
    assert_eq!(r.output_size(), (64, 48));
    r.inject_main(&gradient(32, 24)).unwrap();
    let (t, view) = target(&device, 64, 48);
    render_at(&mut r, &device, &queue, 0.0, &view);
    let out = read_rgba8(&device, &queue, &t, 64, 48);
    let (w, h, fin) = r.read_stage(Stage::Final).unwrap();
    assert_eq!((w, h), (32, 24));
    assert_eq!(fin.len(), 32 * 24 * 4);

    let row = 24 * 64 * 4;
    let reds: Vec<u8> = (0..64).map(|x| out[row + x * 4]).collect();
    assert!(
        reds.windows(2).all(|p| p[0] <= p[1]),
        "monotonic ramp: {reds:?}"
    );
    let mut distinct = reds.clone();
    distinct.dedup();
    assert!(
        distinct.len() > 48,
        "nearest sampling would repeat every value ({} distinct)",
        distinct.len()
    );

    // out-of-range scales clamp, NaN is refused, resizing keeps the scale
    r.set_render_scale(10.0).unwrap();
    assert_eq!(r.render_scale(), 2.0);
    assert_eq!((r.config().width, r.config().height), (128, 96));
    assert!(r.set_render_scale(f32::NAN).is_err());
    r.set_render_scale(0.5).unwrap();
    r.resize(40, 30).unwrap();
    assert_eq!(r.output_size(), (40, 30));
    assert_eq!((r.config().width, r.config().height), (20, 15));
    r.set_render_scale(1.0).unwrap();
    assert_eq!((r.config().width, r.config().height), (40, 30));
}

/// With the option on, a resize resamples the feedback image instead of clearing it.
#[test]
fn keep_feedback_on_resize_resamples_the_main_image() {
    let (device, queue) = gpu_or_skip!();
    let run = |keep: bool| {
        let mut r = Renderer::new(&device, &queue, cfg(64, 48)).unwrap();
        r.set_keep_feedback_on_resize(keep);
        r.inject_main(&gradient(64, 48)).unwrap();
        r.resize(32, 24).unwrap();
        let (w, h, d) = r.read_stage(Stage::Main).unwrap();
        assert_eq!((w, h), (32, 24));
        d
    };
    let cleared = run(false);
    assert!(cleared.chunks_exact(4).all(|p| p[0] == 0 && p[1] == 0));

    let kept = run(true);
    let px = |x: usize, y: usize| &kept[(y * 32 + x) * 4..(y * 32 + x) * 4 + 4];
    // pixel x of the small image covers source columns 2x and 2x+1: ramp value (2x + 0.5) * 255 / 63
    for (x, y) in [(4usize, 3usize), (16, 12), (27, 20)] {
        let p = px(x, y);
        let red = (2 * x) as f32 + 0.5;
        let green = (2 * y) as f32 + 0.5;
        assert!(
            (f32::from(p[0]) - red * 255.0 / 63.0).abs() <= 3.0
                && (f32::from(p[1]) - green * 255.0 / 47.0).abs() <= 3.0
                && p[3] == 255,
            "({x},{y}) = {p:?}"
        );
    }
}

/// The post-warp snapshot is only taken on request; every other stage reads either way.
#[test]
fn warped_stage_needs_capture() {
    let (device, queue) = gpu_or_skip!();
    let mut r = Renderer::new(&device, &queue, cfg(16, 12)).unwrap();
    let (_t, view) = target(&device, 16, 12);
    r.set_capture_warped(false);
    r.inject_main(&solid(16, 12, 200)).unwrap();
    render_at(&mut r, &device, &queue, 0.0, &view);
    assert!(matches!(
        r.read_stage(Stage::Warped),
        Err(RenderError::Invalid(_))
    ));
    assert!(r.read_stage(Stage::Final).is_ok());
    assert!(r.read_stage(Stage::Main).is_ok());

    r.set_capture_warped(true);
    render_at(&mut r, &device, &queue, 0.1, &view);
    let (_, _, warped) = r.read_stage(Stage::Warped).unwrap();
    assert!(warped.chunks_exact(4).all(|p| p[0] == 200));
}
