//! Metal interop on a real device: an engine on the host's `MTLDevice` renders into the host's
//! `MTLTexture` the same pixels an engine on lactea's own device reads back. Skipped without a
//! Metal device or without unified memory (the check reads the texture through shared storage).

#![cfg(target_vendor = "apple")]

use std::ffi::c_void;
use std::ptr::NonNull;

use lactea::{Engine, EngineConfig, FrameClock};
use lactea_host::FrameReader;
use lactea_host::metal::{MetalHost, open_device, wrap_texture};
use objc2::rc::Retained;
use objc2_metal::{
    MTLCreateSystemDefaultDevice, MTLDevice, MTLOrigin, MTLPixelFormat, MTLRegion, MTLSize,
    MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

const W: u32 = 50;
const H: u32 = 30;
const FRAMES: u32 = 12;

fn config() -> EngineConfig {
    EngineConfig {
        width: W,
        height: H,
        mesh: [16, 12],
        output_format: wgpu::TextureFormat::Rgba8Unorm,
        ..Default::default()
    }
}

/// Render `FRAMES` frames of the idle preset into `target`.
fn render(device: &wgpu::Device, queue: &wgpu::Queue, target: impl Fn() -> wgpu::Texture) {
    let mut engine = Engine::new(device, queue, config()).expect("engine");
    engine.load_idle_preset().expect("idle preset");
    for frame in 0..FRAMES {
        let texture = target();
        let view = texture.create_view(&Default::default());
        let mut enc = device.create_command_encoder(&Default::default());
        let time = f64::from(frame) / 60.0;
        engine.render(&mut enc, &view, FrameClock { time, frame });
        queue.submit(Some(enc.finish()));
    }
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
}

#[test]
fn engine_renders_into_a_host_texture() {
    let Some(mtl_device) = MTLCreateSystemDefaultDevice() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    if !mtl_device.hasUnifiedMemory() {
        eprintln!("skipping: no unified memory");
        return;
    }
    let mtl_queue = mtl_device.newCommandQueue().expect("command queue");
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGBA8Unorm,
            W as usize,
            H as usize,
            false,
        )
    };
    desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
    desc.setStorageMode(MTLStorageMode::Shared);
    let mtl_texture = mtl_device.newTextureWithDescriptor(&desc).expect("texture");
    let host = MetalHost {
        device: Retained::as_ptr(&mtl_device) as *mut c_void,
        command_queue: Retained::as_ptr(&mtl_queue) as *mut c_void,
    };
    let texture_ptr = Retained::as_ptr(&mtl_texture) as *mut c_void;

    let (device, queue) = unsafe { open_device(&host) }.expect("open_device");
    // A texture of another size is refused instead of rendered out of bounds.
    assert!(
        unsafe {
            wrap_texture(
                &device,
                texture_ptr,
                W / 2,
                H,
                wgpu::TextureFormat::Rgba8Unorm,
            )
        }
        .is_err()
    );
    render(&device, &queue, || {
        unsafe { wrap_texture(&device, texture_ptr, W, H, wgpu::TextureFormat::Rgba8Unorm) }
            .expect("wrap_texture")
    });
    let mut got = vec![0u8; (W * H * 4) as usize];
    unsafe {
        mtl_texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::new(got.as_mut_ptr().cast()).unwrap(),
            (W * 4) as usize,
            MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: W as usize,
                    height: H as usize,
                    depth: 1,
                },
            },
            0,
        );
    }

    // The same frames on lactea's own device, read back.
    let gpu = lactea_host::gpu::init_gpu().expect("own device");
    let (target, _) = lactea_host::gpu::create_target(&gpu.device, W, H);
    render(&gpu.device, &gpu.queue, || target.clone());
    let mut reader = FrameReader::new(&gpu.device, W, H, 1);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    assert!(reader.copy(&mut enc, &target));
    gpu.queue.submit(Some(enc.finish()));
    reader.submitted();
    let mut expected = vec![0u8; reader.frame_len()];
    assert!(
        reader
            .read_blocking(&gpu.device, &mut expected)
            .expect("read-back")
    );

    assert!(
        expected
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[..3] != [0, 0, 0]),
        "the idle preset rendered a black frame"
    );
    assert_eq!(got, expected);
}
