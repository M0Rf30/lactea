//! MD3 shader cache (`docs/md3.md`, "Encrypted shaders"): a preset's `MD31` / `MD32` handle resolves to a compiled
//! shader of the user's cache; a user override beats it. Skipped (with a note) when there is no GPU adapter.

use lactea::{
    Compat, Engine, EngineConfig, FrameClock, Md3ShaderCache, ShaderOverride, Transition,
};
use lactea_preset::Md3ShaderKind;
use lactea_testutil::read_rgba8;
use std::sync::Arc;

const W: u32 = 64;
const H: u32 = 48;
const HANDLE: u64 = 0x1234_5678_9abc_def0;

/// ps_3_0 bytecode writing the constant colour `rgba`.
fn const_color_shader(rgba: [f32; 4]) -> Vec<u8> {
    let mut t: Vec<u32> = vec![0xFFFF_0300, 0x0500_0051, 0xA00F_0000];
    t.extend(rgba.map(f32::to_bits));
    t.extend([0x0200_0001, 0x800F_0800, 0xA0E4_0000, 0x0000_FFFF]);
    t.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn cache(rgba: [f32; 4]) -> Arc<Md3ShaderCache> {
    let code = const_color_shader(rgba);
    let (index, data) = Md3ShaderCache::build(&[(HANDLE, Md3ShaderKind::Pixel, &code[..])]);
    Arc::new(Md3ShaderCache::parse(&index, data).unwrap())
}

/// Encrypted comp (`MD32`): the stub paints solid red.
fn comp_preset() -> String {
    format!(
        "MD32={HANDLE}\nMILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=0\nPSVERSION_COMP=5\n[preset00]\n\
         fDecay=1\nfWaveAlpha=0\nfGammaAdj=1\n\
         comp_1=`shader_body\ncomp_2=`{{\ncomp_3=`  ret = float3(1, 0, 0);\ncomp_4=`}}\n"
    )
}

/// Encrypted warp (`MD31`): the stub paints solid red.
fn warp_preset() -> String {
    format!(
        "MD31={HANDLE}\nMILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=5\nPSVERSION_COMP=0\n[preset00]\n\
         fDecay=1\nfWaveAlpha=0\nfGammaAdj=1\n\
         warp_1=`shader_body\nwarp_2=`{{\nwarp_3=`  ret = float3(1, 0, 0);\nwarp_4=`}}\n"
    )
}

fn render_centre(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    engine: &mut Engine,
    view: &wgpu::TextureView,
    target: &wgpu::Texture,
) -> [u8; 4] {
    for frame in 0..3 {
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
    }
    let data = read_rgba8(device, queue, target, W, H);
    let o = (((H / 2) * W + (W / 2)) * 4) as usize;
    [data[o], data[o + 1], data[o + 2], data[o + 3]]
}

fn run(preset: &str, setup: impl FnOnce(&mut Engine)) -> Option<[u8; 4]> {
    run_with(Compat::MilkDrop3, preset, setup, |_| {})
}

/// Build an engine in `compat`, `setup` it, load `preset`, call `after_load`, render and read the centre pixel.
fn run_with(
    compat: Compat,
    preset: &str,
    setup: impl FnOnce(&mut Engine),
    after_load: impl FnOnce(&mut Engine),
) -> Option<[u8; 4]> {
    let Some((device, queue)) = lactea_testutil::gpu() else {
        eprintln!("SKIP: no wgpu adapter");
        return None;
    };
    let mut engine = Engine::new(
        &device,
        &queue,
        EngineConfig {
            width: W,
            height: H,
            mesh: [16, 12],
            compat,
            start_clean: true,
            ..Default::default()
        },
    )
    .unwrap();
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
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
    setup(&mut engine);
    engine
        .load_preset(preset.as_bytes(), "locked", Transition::Cut)
        .unwrap();
    after_load(&mut engine);
    Some(render_centre(&device, &queue, &mut engine, &view, &target))
}

#[test]
fn comp_stub_cache_and_override_precedence() {
    let Some(stub) = run(&comp_preset(), |_| {}) else {
        return;
    };
    assert!(stub[0] > 200 && stub[2] < 50, "stub paints red: {stub:?}");

    let cached = run(&comp_preset(), |e| {
        e.set_md3_shader_cache(Some(cache([0.0, 0.0, 1.0, 1.0])))
    })
    .unwrap();
    assert!(
        cached[2] > 200 && cached[0] < 50,
        "cache paints blue: {cached:?}"
    );

    let over = run(&comp_preset(), |e| {
        e.set_md3_shader_cache(Some(cache([0.0, 0.0, 1.0, 1.0])));
        e.set_shader_override(
            HANDLE,
            ShaderOverride {
                comp: Some("shader_body\n{\n  ret = float3(0, 1, 0);\n}".into()),
                ..Default::default()
            },
        );
    })
    .unwrap();
    assert!(
        over[1] > 200 && over[0] < 50 && over[2] < 50,
        "override beats cache: {over:?}"
    );

    let cleared = run(&comp_preset(), |e| {
        e.set_md3_shader_cache(Some(cache([0.0, 0.0, 1.0, 1.0])));
        e.set_md3_shader_cache(None);
    })
    .unwrap();
    assert_eq!(cleared, stub);
}

#[test]
fn warp_cache_replaces_stub() {
    let Some(stub) = run(&warp_preset(), |_| {}) else {
        return;
    };
    assert!(stub[0] > 200 && stub[2] < 50, "stub paints red: {stub:?}");
    let cached = run(&warp_preset(), |e| {
        e.set_md3_shader_cache(Some(cache([0.0, 0.0, 1.0, 1.0])))
    })
    .unwrap();
    assert!(
        cached[2] > 200 && cached[0] < 50,
        "cache paints blue: {cached:?}"
    );
}

#[test]
fn cache_is_ignored_outside_milkdrop3_rules() {
    // projectM has no MD3 shader prelude: a cache shader would translate under the wrong rules
    let Some(px) = run_with(
        Compat::ProjectM,
        &comp_preset(),
        |e| e.set_md3_shader_cache(Some(cache([0.0, 0.0, 1.0, 1.0]))),
        |_| {},
    ) else {
        return;
    };
    assert!(px[0] > 200 && px[2] < 50, "stub paints red: {px:?}");
}

#[test]
fn comp_effect_edits_the_shader_resolved_at_load() {
    // the cache is swapped after the load: the injected effect still edits the cache shader that is running
    let Some(px) = run_with(
        Compat::MilkDrop3,
        &comp_preset(),
        |e| e.set_md3_shader_cache(Some(cache([0.0, 0.0, 1.0, 1.0]))),
        |e| {
            e.set_md3_shader_cache(None);
            assert!(e.inject_comp_effect(lactea::auto_cut::Effect::Invert));
        },
    ) else {
        return;
    };
    // inverted blue is yellow; inverted stub red would be cyan
    assert!(
        px[0] > 200 && px[1] > 200 && px[2] < 50,
        "inverted cache shader: {px:?}"
    );
}
