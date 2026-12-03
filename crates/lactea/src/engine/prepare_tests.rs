// SPDX-FileCopyrightText: 2026 Gianluca Boiano
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`Preparer`]: a prepared load and the first soft cut find their pipelines built, and draw the same.

use super::*;

const W: u32 = 64;
const H: u32 = 48;

/// A projectM preset with a warp and a composite shader and per-frame code.
fn preset(red: f32) -> String {
    format!(
        "MILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=2\nPSVERSION_COMP=2\nfDecay=0.98\nzoom=1.02\n\
         per_frame_1=rot = 0.1 * sin(time);\n\
         warp_1=`shader_body\nwarp_2=`{{\nwarp_3=`  ret = tex2D(sampler_main, uv).xyz * 0.9 + float3({red}, 0.1, 0.2) * 0.1;\nwarp_4=`}}\n\
         comp_1=`shader_body\ncomp_2=`{{\ncomp_3=`  ret = tex2D(sampler_main, uv).xyz + 0.05 * GetBlur1(uv);\ncomp_4=`}}\n"
    )
}

/// MilkDrop 3 by its expression variable `q40`, which auto mode loads in that mode.
fn md3_preset() -> String {
    preset(0.7).replace("per_frame_1=", "per_frame_2=q40 = 1;\nper_frame_1=")
}

fn engine(device: &wgpu::Device, queue: &wgpu::Queue) -> Engine {
    let cfg = EngineConfig {
        width: W,
        height: H,
        mesh: [16, 12],
        seed: 3,
        auto_compat: true,
        ..EngineConfig::default()
    };
    Engine::new(device, queue, cfg).unwrap()
}

/// Load the presets one after another with a blend; the last frame of each.
fn play(
    engine: &mut Engine,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    presets: &[String],
    prepare: bool,
) -> Vec<Vec<u8>> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: W,
            height: H,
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
    let view = target.create_view(&Default::default());
    let soft = Transition::Soft { seconds: 0.2 };
    let mut frame = 0;
    let mut frames = Vec::new();
    for p in presets {
        if prepare {
            let preparer = engine.preparer();
            let bytes = p.clone().into_bytes();
            let prepared = std::thread::spawn(move || {
                preparer.prepare_transitions();
                preparer.prepare(&bytes, "p").unwrap()
            })
            .join()
            .unwrap();
            let built = engine.preparer().passes.kept();
            engine.load_prepared(prepared, soft).unwrap();
            let after = engine.preparer().passes.kept();
            assert_eq!(after, built, "the load found its shader passes built");
        } else {
            engine.load_preset(p.as_bytes(), "p", soft).unwrap();
        }
        for _ in 0..20 {
            let mut enc = device.create_command_encoder(&Default::default());
            let time = f64::from(frame) / 60.0;
            engine.render(&mut enc, &view, FrameClock { time, frame });
            queue.submit(Some(enc.finish()));
            frame += 1;
        }
        frames.push(lactea_testutil::read_rgba8(device, queue, &target, W, H));
    }
    frames
}

#[test]
fn prepared_loads_find_their_pipelines_and_render_the_same() {
    let (device, queue) = lactea_testutil::gpu_or_skip!();
    let presets = [preset(0.9), md3_preset(), preset(0.2), preset(0.9)];
    let mut prepared = engine(&device, &queue);
    let mut plain = engine(&device, &queue);
    assert_eq!(
        play(&mut prepared, &device, &queue, &presets, true),
        play(&mut plain, &device, &queue, &presets, false)
    );
}

#[test]
fn a_soft_cut_uses_the_transitions_prepared_ahead() {
    let (device, queue) = lactea_testutil::gpu_or_skip!();
    let mut engine = engine(&device, &queue);
    let preparer = engine.preparer();
    assert!(
        preparer.blenders[0].get().is_none(),
        "built only when asked"
    );
    let ahead = preparer.clone();
    std::thread::spawn(move || ahead.prepare_transitions())
        .join()
        .unwrap();
    let built = preparer.blenders[0].get().map(std::ptr::from_ref);
    assert!(built.is_some());
    let presets = [preset(0.9), preset(0.2)];
    play(&mut engine, &device, &queue, &presets, false);
    let used = engine.blenders[0].get().map(std::ptr::from_ref);
    assert_eq!(
        used, built,
        "drawn with the transitions prepared, not built anew"
    );
}
