//! D3D9 float rules in the MilkDrop 2 / 3 shader translation (`CompatRules::d3d9_float_rules`): a product with a zero
//! factor is 0 and `0 / 0` is 0, so a composite shader that divides by an unset `q` value still renders (MD3 pack
//! presets `MilkDrop2077 - 02_MW_new01B`, `Rainbow Attack NEON`). projectM keeps IEEE division: NaN, black.
//! Skipped (with a note) when there is no GPU adapter.

use lactea::{Compat, Engine, EngineConfig, FrameClock, Transition};
use lactea_testutil::{gpu_or_skip, read_rgba8};

const W: u32 = 64;
const H: u32 = 48;

/// `z` is `q22`, never set: 0 at run time but not a constant the shader compiler could fold. Every channel is 0.5 under
/// D3D9 rules: `0 / 0`, `0 * (1 / 0)`, and `dot` / `lerp` against an infinite operand.
const PRESET: &str = "MILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=2\nPSVERSION_COMP=2\n[preset00]\n\
fDecay=1\nfWaveAlpha=0\nfGammaAdj=1\n\
comp_1=`shader_body\n\
comp_2=`{\n\
comp_3=`  float z = q22;\n\
comp_4=`  float inf = 1 / z;\n\
comp_5=`  ret = float3(0.5 + 3 * z / z, 0.5 + z * inf,\n\
comp_6=`              dot(float2(z, 1), float2(inf, 0.25)) + lerp(0.25, inf, z));\n\
comp_7=`}\n";

fn centre(device: &wgpu::Device, queue: &wgpu::Queue, compat: Compat) -> [u8; 4] {
    let mut engine = Engine::new(
        device,
        queue,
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
    engine
        .load_preset(PRESET.as_bytes(), "d3d9", Transition::Cut)
        .unwrap();
    for frame in 0..2 {
        let mut enc = device.create_command_encoder(&Default::default());
        engine.render(
            &mut enc,
            &view,
            FrameClock {
                time: f64::from(frame) / 60.0,
                frame,
            },
        );
        queue.submit(Some(enc.finish()));
    }
    let data = read_rgba8(device, queue, &target, W, H);
    let o = (((H / 2) * W + (W / 2)) * 4) as usize;
    [data[o], data[o + 1], data[o + 2], data[o + 3]]
}

#[test]
fn zero_products_and_zero_over_zero_render_under_milkdrop() {
    let (device, queue) = gpu_or_skip!();
    for compat in [Compat::MilkDrop2, Compat::MilkDrop3] {
        let px = centre(&device, &queue, compat);
        for (c, v) in px[..3].iter().enumerate() {
            assert!(
                v.abs_diff(128) <= 1,
                "{compat:?} channel {c}: {px:?}, want 0.5 everywhere"
            );
        }
    }
}

#[test]
fn projectm_keeps_ieee_division() {
    let (device, queue) = gpu_or_skip!();
    let px = centre(&device, &queue, Compat::ProjectM);
    assert_eq!(px[0], 0, "0 / 0 is NaN in projectM: {px:?}");
}
