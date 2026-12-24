//! In a test binary of its own: it destroys the device that all tests of one process share.

use lactea::{Compat, Engine, EngineConfig, FrameClock, Transition};
use lactea_testutil::gpu_or_skip;

const PRESET: &[u8] = b"MILKDROP_PRESET_VERSION=100\nfDecay=1\nob_size=1\nob_a=1\nob_r=1\n";

/// The flash limiter and the soft cut upload data of their own; on a lost device they must not panic either.
#[test]
fn a_flash_limited_soft_cut_survives_a_lost_device() {
    let (device, queue) = gpu_or_skip!();
    let cfg = EngineConfig {
        width: 64,
        height: 48,
        compat: Compat::ProjectM,
        auto_compat: false,
        flash_limit: Some(0.6),
        ..Default::default()
    };
    let format = cfg.output_format;
    let mut engine = Engine::new(&device, &queue, cfg).unwrap();
    let view = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 48,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    engine.load_preset(PRESET, "a", Transition::Cut).unwrap();
    let mut frame = 0;
    let mut render = |engine: &mut Engine| {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = device.create_command_encoder(&Default::default());
        let time = f64::from(frame) / 60.0;
        engine.render(&mut enc, &view, FrameClock { time, frame });
        frame += 1;
        queue.submit(Some(enc.finish()));
        pollster::block_on(scope.pop())
    };
    assert!(render(&mut engine).is_none());
    let soft = Transition::Soft { seconds: 10.0 };
    engine.load_preset(PRESET, "b", soft).unwrap();
    assert!(render(&mut engine).is_none());
    assert!(engine.transition_info().is_some());
    device.destroy();
    for _ in 0..3 {
        render(&mut engine);
    }
}
