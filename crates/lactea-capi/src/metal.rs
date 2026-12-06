//! Metal interop: run the engine on the host's own `MTLDevice` and render into host `MTLTexture`s
//! (Apple targets; elsewhere the functions exist and return `LACTEA_STATUS_GPU`).
//!
//! 1. `lactea_create_metal` with the host's `id<MTLDevice>`, an `id<MTLCommandQueue>` of it and the
//!    pixel format of the textures it will render into (`MTLPixelFormatRGBA8Unorm` = 70 or
//!    `MTLPixelFormatBGRA8Unorm` = 80). lactea retains the objects it keeps; release yours whenever
//!    you like.
//! 2. Every frame `lactea_render_to_mtl_texture` with a 2D texture of the engine's size, that pixel
//!    format, one mip level and `MTLTextureUsageRenderTarget`.
//!
//! Synchronisation: lactea commits to the host's queue, so work encoded on the same queue afterwards
//! sees the finished frame; with `wait = true` the call blocks until the GPU is done, so any queue
//! can use the texture afterwards.

use std::ffi::c_void;

use crate::{HostApi, HostTarget, LacteaConfig, LacteaEngine, LacteaStatus, fail};

const MTL_PIXEL_FORMAT_RGBA8_UNORM: u64 = 70;
const MTL_PIXEL_FORMAT_BGRA8_UNORM: u64 = 80;

fn format_from_mtl(pixel_format: u64) -> Option<wgpu::TextureFormat> {
    match pixel_format {
        MTL_PIXEL_FORMAT_RGBA8_UNORM => Some(wgpu::TextureFormat::Rgba8Unorm),
        MTL_PIXEL_FORMAT_BGRA8_UNORM => Some(wgpu::TextureFormat::Bgra8Unorm),
        _ => None,
    }
}

/// The host's Metal objects.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LacteaMetalHost {
    /// `id<MTLDevice>`.
    pub device: *mut c_void,
    /// `id<MTLCommandQueue>` created from `device`; lactea commits its command buffers to it.
    pub command_queue: *mut c_void,
    /// `MTLPixelFormat` of the textures given to `lactea_render_to_mtl_texture`:
    /// `MTLPixelFormatRGBA8Unorm` (70) or `MTLPixelFormatBGRA8Unorm` (80).
    pub pixel_format: u64,
}

/// Create an engine on the host's `MTLDevice` (see the module documentation). `config` may be NULL
/// for defaults; its `width`/`height` are the size of the textures later given to
/// `lactea_render_to_mtl_texture`. The engine has no internal target: use only
/// `lactea_render_to_mtl_texture` to render. Returns NULL on failure (`lactea_last_error`).
///
/// # Safety
/// `config` NULL or valid; `host` valid, its `device` an `id<MTLDevice>` and `command_queue` an
/// `id<MTLCommandQueue>` of it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_create_metal(
    config: *const LacteaConfig,
    host: *const LacteaMetalHost,
) -> *mut LacteaEngine {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(host) = (unsafe { host.as_ref() }) else {
            crate::set_error("host is NULL");
            return std::ptr::null_mut();
        };
        let Some(format) = format_from_mtl(host.pixel_format) else {
            crate::set_error(format!(
                "pixel_format {} is not supported (use MTLPixelFormatRGBA8Unorm = 70 or MTLPixelFormatBGRA8Unorm = 80)",
                host.pixel_format
            ));
            return std::ptr::null_mut();
        };
        let Some(mut cfg) = (unsafe { crate::engine_config(config) }) else {
            return std::ptr::null_mut();
        };
        cfg.output_format = format;
        match unsafe { imp::open_device(host) } {
            Ok((device, queue)) => {
                if let Err(msg) = crate::check_dimensions(
                    cfg.width,
                    cfg.height,
                    device.limits().max_texture_dimension_2d,
                ) {
                    crate::set_error(msg);
                    return std::ptr::null_mut();
                }
                crate::build_engine(
                    cfg,
                    device,
                    queue,
                    None,
                    Some(HostTarget {
                        api: HostApi::Metal,
                        format,
                    }),
                )
            }
            Err(e) => {
                crate::set_error(e);
                std::ptr::null_mut()
            }
        }
    }));
    result.unwrap_or_else(|_| {
        crate::set_error("internal panic while creating the engine");
        std::ptr::null_mut()
    })
}

/// Render one frame into `texture`, an `id<MTLTexture>` of the engine's device: 2D, the engine's
/// size, the `pixel_format` given to `lactea_create_metal`, one mip level, usage including
/// `MTLTextureUsageRenderTarget`. Its contents are overwritten. `wait` blocks until the GPU finished
/// the frame; without it the work is only committed to the host's queue. `time` and `frame` as in
/// `lactea_render`.
///
/// # Safety
/// `engine` from `lactea_create_metal`; `texture` an `id<MTLTexture>` of the engine's device.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_render_to_mtl_texture(
    engine: *mut LacteaEngine,
    texture: *mut c_void,
    time: f64,
    frame: u32,
    wait: bool,
) -> LacteaStatus {
    crate::guard_delivering(engine, || {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            return fail(LacteaStatus::InvalidArgument, "engine is NULL");
        };
        let format = match HostTarget::format_for(e, HostApi::Metal) {
            Ok(f) => f,
            Err(status) => return status,
        };
        if texture.is_null() {
            return fail(LacteaStatus::InvalidArgument, "texture is nil");
        }
        if let Err(status) = crate::check_finite(&[("time", time)]) {
            return status;
        }
        match unsafe { imp::wrap_texture(&e.device, texture, e.width, e.height, format) } {
            Ok(t) => crate::render_to_host_texture(e, t, time, frame, wait),
            Err(err) => fail(LacteaStatus::Gpu, err),
        }
    })
}

#[cfg(target_vendor = "apple")]
mod imp {
    pub use lactea_host::metal::wrap_texture;

    use super::LacteaMetalHost;

    pub unsafe fn open_device(
        host: &LacteaMetalHost,
    ) -> Result<(wgpu::Device, wgpu::Queue), String> {
        unsafe {
            lactea_host::metal::open_device(&lactea_host::metal::MetalHost {
                device: host.device,
                command_queue: host.command_queue,
            })
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
mod imp {
    use std::ffi::c_void;

    use super::LacteaMetalHost;

    const NO_METAL: &str = "Metal interop is only available on Apple platforms";

    pub unsafe fn open_device(_: &LacteaMetalHost) -> Result<(wgpu::Device, wgpu::Queue), String> {
        Err(NO_METAL.into())
    }

    pub unsafe fn wrap_texture(
        _: &wgpu::Device,
        _: *mut c_void,
        _: u32,
        _: u32,
        _: wgpu::TextureFormat,
    ) -> Result<wgpu::Texture, String> {
        Err(NO_METAL.into())
    }
}
