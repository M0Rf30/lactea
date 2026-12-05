//! `Engine::advance_audio`: the audio analysis of a rendered frame without rendering one.
//! Skipped (with a note) when there is no GPU adapter.

use lactea::{Engine, EngineConfig, FrameClock};

const W: u32 = 64;
const H: u32 = 48;

#[test]
fn advance_audio_matches_a_rendered_frame() {
    let Some((device, queue)) = lactea_testutil::gpu() else {
        eprintln!("skipping: no wgpu adapter");
        return;
    };
    let config = EngineConfig {
        width: W,
        height: H,
        mesh: [16, 12],
        sample_rate: 44_100,
        ..EngineConfig::default()
    };
    let mut rendered = Engine::new(&device, &queue, config.clone()).unwrap();
    let mut advanced = Engine::new(&device, &queue, config).unwrap();
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("audio advance target"),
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
    });
    let view = target.create_view(&Default::default());

    for frame in 0..180u32 {
        let pcm: Vec<f32> = (0..735)
            .flat_map(|i| {
                let n = f64::from(frame * 735 + i);
                let t = n / 44_100.0;
                let phase = f64::from(frame) * 0.1;
                [
                    ((t * 220.0 * std::f64::consts::TAU + phase).sin() * 0.5) as f32,
                    ((t * 660.0 * std::f64::consts::TAU).cos() * 0.3) as f32,
                ]
            })
            .collect();
        rendered.push_pcm_f32(&pcm, 2);
        advanced.push_pcm_f32(&pcm, 2);

        let mut encoder = device.create_command_encoder(&Default::default());
        rendered.render(
            &mut encoder,
            &view,
            FrameClock {
                time: f64::from(frame + 1) / 60.0,
                frame,
            },
        );
        queue.submit(Some(encoder.finish()));
        advanced.advance_audio(if frame == 0 { 0.0 } else { 1.0 / 60.0 });

        assert_eq!(
            rendered.audio_frame(),
            advanced.audio_frame(),
            "frame {frame}"
        );
    }
    assert_eq!(advanced.last_frame_time(), 0.0, "no frame was rendered");
}
