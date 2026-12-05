//! A code part that does not compile is dropped in every compat mode (MilkDrop 2 `RecompileExpressions`, projectM
//! master); a failed init part leaves `q` / `t` at 0. Skipped (with a note) when there is no GPU adapter.

use lactea::{Compat, Engine, EngineConfig, FrameClock, Transition};
use lactea_testutil::{gpu_or_skip, read_rgba8};

fn engine(device: &wgpu::Device, queue: &wgpu::Queue, compat: Compat) -> Engine {
    Engine::new(
        device,
        queue,
        EngineConfig {
            width: 64,
            height: 48,
            mesh: [16, 12],
            compat,
            ..Default::default()
        },
    )
    .unwrap()
}

fn render(e: &mut Engine, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 64,
            height: 48,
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
    let view = tex.create_view(&Default::default());
    for n in 0..3 {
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
    }
    read_rgba8(device, queue, &tex, 64, 48)
}

fn var(e: &Engine, name: &str) -> f64 {
    e.frame_vars()
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no {name}"))
        .1
}

#[test]
fn a_failed_per_frame_init_zeroes_q_and_the_preset_runs_in_every_mode() {
    let (device, queue) = gpu_or_skip!();
    let milk = "[preset00]\nper_frame_init_1=q1=5;q2=(;\nper_frame_1=q3=q1+q2+1;\n";
    for compat in [Compat::ProjectM, Compat::MilkDrop2, Compat::MilkDrop3] {
        let mut e = engine(&device, &queue, compat);
        let r = e
            .load_preset(milk.as_bytes(), "p", Transition::Cut)
            .unwrap_or_else(|err| panic!("{compat:?}: {err}"));
        assert!(
            r.warnings
                .iter()
                .any(|w| w.starts_with("per-frame init code dropped")),
            "{compat:?}: {:?}",
            r.warnings
        );
        render(&mut e, &device, &queue);
        // the whole init part is dropped: q1 never became 5
        assert_eq!(var(&e, "q3"), 1.0, "{compat:?}");
    }
}

#[test]
fn a_failed_per_frame_part_is_dropped_and_the_rest_runs() {
    let (device, queue) = gpu_or_skip!();
    let milk = "[preset00]\nper_frame_init_1=q1=7;\nper_frame_1=q2=(;\nper_pixel_1=zoom=1.0;\n";
    for compat in [Compat::ProjectM, Compat::MilkDrop2, Compat::MilkDrop3] {
        let mut e = engine(&device, &queue, compat);
        let r = e
            .load_preset(milk.as_bytes(), "p", Transition::Cut)
            .unwrap();
        assert!(
            r.warnings
                .iter()
                .any(|w| w.starts_with("per-frame code dropped")),
            "{compat:?}"
        );
        render(&mut e, &device, &queue);
        assert_eq!(var(&e, "q1"), 7.0, "{compat:?}: init still ran");
        assert_eq!(var(&e, "q2"), 0.0, "{compat:?}");
    }
}

#[test]
fn a_failed_shape_init_leaves_t_at_zero() {
    let (device, queue) = gpu_or_skip!();
    // the shape is red only while t1 is 0: its per-frame code draws `r = 1 - t1`
    let milk = "[preset00]\nfDecay=1\nwave_a=0\nshapecode_0_enabled=1\nshapecode_0_sides=4\n\
        shapecode_0_rad=0.9\nshapecode_0_a=1\nshapecode_0_g=0\nshapecode_0_b=0\n\
        shape_0_init1=t1=1;t2=(;\nshape_0_per_frame1=r=1-t1;\n";
    for compat in [Compat::ProjectM, Compat::MilkDrop2, Compat::MilkDrop3] {
        let mut e = engine(&device, &queue, compat);
        let r = e
            .load_preset(milk.as_bytes(), "p", Transition::Cut)
            .unwrap();
        assert!(
            r.warnings
                .iter()
                .any(|w| w.starts_with("custom shape 0 init code dropped")),
            "{compat:?}: {:?}",
            r.warnings
        );
        let px = render(&mut e, &device, &queue);
        let c = &px[(24 * 64 + 32) * 4..][..4];
        assert!(c[0] > 200 && c[1] < 40, "{compat:?}: {c:?}");
    }
}

#[test]
fn a_failed_wave_init_leaves_t_at_zero() {
    let (device, queue) = gpu_or_skip!();
    // t1 stays 0, so the per-frame code makes the wave white; with the init run it would be black
    let milk = "[preset00]\nfDecay=1\nwave_a=0\nwavecode_0_enabled=1\nwavecode_0_samples=64\n\
        wavecode_0_a=1\nwavecode_0_usedots=1\nwavecode_0_thick=1\n\
        wave_0_init1=t1=1;t2=(;\nwave_0_per_frame1=r=1-t1;g=1-t1;b=1-t1;\n\
        wave_0_per_point1=x=sample;y=0.5;\n";
    for compat in [Compat::ProjectM, Compat::MilkDrop2, Compat::MilkDrop3] {
        let mut e = engine(&device, &queue, compat);
        let r = e
            .load_preset(milk.as_bytes(), "p", Transition::Cut)
            .unwrap();
        assert!(
            r.warnings
                .iter()
                .any(|w| w.starts_with("custom wave 0 init code dropped")),
            "{compat:?}: {:?}",
            r.warnings
        );
        let px = render(&mut e, &device, &queue);
        assert!(
            px.chunks(4).any(|p| p[0] > 200 && p[1] > 200 && p[2] > 200),
            "{compat:?}: no white wave pixel"
        );
    }
}
