// SPDX-FileCopyrightText: 2026 Gianluca Boiano
// SPDX-License-Identifier: MIT OR Apache-2.0

//! In a test binary of its own: it destroys the device that all tests of one process share.

use lactea_render::{FrameInput, RenderConfig, Renderer};
use lactea_testutil::gpu_or_skip;

/// A frame recorded after the device was lost (a browser's GPU process crashed, a driver reset) records nothing
/// useful but must not panic: the host sees the lost device and builds a new renderer.
#[test]
fn frames_after_a_lost_device_do_not_panic() {
    let (device, queue) = gpu_or_skip!();
    let cfg = RenderConfig {
        width: 64,
        height: 48,
        ..RenderConfig::default()
    };
    let format = cfg.output_format;
    let mut r = Renderer::new(&device, &queue, cfg).unwrap();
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
    let mut frame = |scoped: bool| {
        // the calls on a lost device are invalid; a host sees that through its error handler, not through a panic
        let scope = scoped.then(|| device.push_error_scope(wgpu::ErrorFilter::Validation));
        let mut enc = device.create_command_encoder(&Default::default());
        let _ = r.render_frame(&mut enc, &FrameInput::default(), &view);
        queue.submit(Some(enc.finish()));
        if let Some(scope) = scope {
            let _ = pollster::block_on(scope.pop());
        }
    };
    frame(false);
    device.destroy();
    for _ in 0..3 {
        frame(true);
    }
}
