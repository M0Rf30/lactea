//! A user shader that redeclares a sampler `include.fx` declares (`sampler sampler_noise_lq;`) is a D3DX "redefinition"
//! error in MilkDrop 2 / 3, so the pass falls back to the default shader; projectM accepts it
//! (`CompatRules::reject_include_sampler_redeclaration`). Skipped (with a note) when there is no GPU adapter.

use lactea::{Compat, Engine, EngineConfig, Transition};
use lactea_testutil::gpu_or_skip;

fn report(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    compat: Compat,
    decl: &str,
) -> lactea::PresetReport {
    let mut engine = Engine::new(
        device,
        queue,
        EngineConfig {
            width: 32,
            height: 24,
            mesh: [16, 12],
            compat,
            ..Default::default()
        },
    )
    .unwrap();
    let preset = format!(
        "MILKDROP_PRESET_VERSION=201\nPSVERSION=2\nPSVERSION_WARP=2\nPSVERSION_COMP=2\n[preset00]\n\
fDecay=1\ncomp_1=`{decl}\ncomp_2=`shader_body\ncomp_3=`{{\ncomp_4=`  ret = tex2D(sampler_noise_lq, uv).xyz;\ncomp_5=`}}\n"
    );
    engine
        .load_preset(preset.as_bytes(), "redecl", Transition::Cut)
        .unwrap()
}

#[test]
fn milkdrop_modes_fall_back_and_projectm_accepts() {
    let (device, queue) = gpu_or_skip!();
    for compat in [Compat::MilkDrop2, Compat::MilkDrop3] {
        let r = report(&device, &queue, compat, "sampler sampler_noise_lq;");
        assert_eq!(r.shader_fallbacks.len(), 1, "{compat:?}: {r:?}");
        assert!(
            r.shader_fallbacks[0].reason.contains("sampler_noise_lq"),
            "{compat:?}: {r:?}"
        );
        let ok = report(&device, &queue, compat, "");
        assert!(ok.shader_fallbacks.is_empty(), "{compat:?}: {ok:?}");
    }
    let r = report(
        &device,
        &queue,
        Compat::ProjectM,
        "sampler sampler_noise_lq;",
    );
    assert!(r.shader_fallbacks.is_empty(), "{r:?}");
}
