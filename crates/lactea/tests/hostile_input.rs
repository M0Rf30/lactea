//! Caller input the engine must survive without panicking or corrupting its state. Skipped (with a note) when
//! there is no GPU adapter.

use lactea::{Engine, EngineConfig, FrameClock, Image, TextureProvider, Transition};

const W: u32 = 32;
const H: u32 = 24;

fn rig() -> Option<(wgpu::Device, wgpu::Queue, Engine, wgpu::Texture)> {
    let Some((device, queue)) = lactea_testutil::gpu() else {
        eprintln!("skipping: no wgpu adapter");
        return None;
    };
    let engine = Engine::new(
        &device,
        &queue,
        EngineConfig {
            width: W,
            height: H,
            mesh: [8, 6],
            seed: 3,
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
    Some((device, queue, engine, target))
}

fn render(
    (device, queue, engine, target): &mut (wgpu::Device, wgpu::Queue, Engine, wgpu::Texture),
    time: f64,
    frame: u32,
) -> Vec<u8> {
    let view = target.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    engine.render(&mut enc, &view, FrameClock { time, frame });
    queue.submit(Some(enc.finish()));
    lactea_testutil::read_rgba8(device, queue, target, W, H)
}

fn preset(warp_body: &str) -> String {
    format!(
        "MILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=2\nPSVERSION_COMP=0\nfDecay=1\nfWaveAlpha=0\nfGammaAdj=1\n\
         warp_1=`shader_body\nwarp_2=`{{\nwarp_3=`  {warp_body}\nwarp_4=`}}\n"
    )
}

/// An image whose `width * height * 4` does not fit `u32` (it wraps to 0).
struct Huge;
impl TextureProvider for Huge {
    fn load(&mut self, _name: &str) -> Option<Image> {
        Some(Image {
            width: 1 << 16,
            height: 1 << 16,
            rgba8: Vec::new(),
        })
    }
    fn random_pool(&self) -> Vec<String> {
        Vec::new()
    }
}

#[test]
fn a_texture_whose_byte_size_overflows_u32_is_unresolved() {
    let Some(mut r) = rig() else { return };
    r.2.set_texture_provider(Box::new(Huge));
    let text = preset("ret = tex2D(sampler_wrapped, uv).xyz;");
    let report =
        r.2.load_preset(text.as_bytes(), "t.milk", Transition::Cut)
            .unwrap();
    assert!(report.resolved_textures.is_empty(), "{report:?}");
    assert!(!report.unresolved_textures.is_empty(), "{report:?}");
}

#[test]
fn a_non_finite_frame_time_repeats_the_previous_time() {
    let text = preset("ret = float3(frac(time), 0, 0);");
    let frames = |second: f64| {
        let mut r = rig()?;
        r.2.load_preset(text.as_bytes(), "t.milk", Transition::Cut)
            .unwrap();
        render(&mut r, 0.5, 0);
        Some(render(&mut r, second, 1))
    };
    let (Some(repeat), Some(nan), Some(inf)) =
        (frames(0.5), frames(f64::NAN), frames(f64::INFINITY))
    else {
        return;
    };
    assert!(repeat == nan);
    assert!(repeat == inf);
}
