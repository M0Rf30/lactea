//! C ABI for the lactea MilkDrop engine.
//!
//! Self-contained mode: `lactea_create` makes its own wgpu instance/device (Vulkan, Metal, DX12
//! or GL, whichever wgpu picks) and an internal `Rgba8Unorm` render target. The host feeds PCM and
//! presets, calls `lactea_render` (GPU only) or `lactea_render_to_buffer` (render + read-back
//! into caller memory, tightly packed RGBA8, row 0 = top). `lactea_render_async` +
//! `lactea_read_frame` read back without waiting for the GPU: the frames arrive a frame or two later.
//!
//! ABI: the structs the host hands over by pointer (`LacteaConfig`, `LacteaSwitchSettings`, `LacteaImage`, the
//! Vulkan and Metal host structs) have no size or version field, and a release may add fields to them. The
//! header (`include/lactea.h`) and the library must therefore come from the same release; mixing them reads or
//! writes past a struct. `lactea_version` / `lactea_version_components` report the library's release.
//!
//! Threading: an engine handle must be used from one thread at a time. Error strings
//! (`lactea_last_error`) are thread-local. Nothing here unwinds across the C boundary: panics
//! become [`LacteaStatus::Panic`].
//!
//! Preset changes: `lactea_load_preset` cuts at once, `lactea_load_preset_ex` blends over a
//! number of seconds (soft cut). The host learns that a preset should change through
//! `lactea_poll_switch_request` or a callback (`lactea_set_switch_requested_callback`); failed
//! loads reach `lactea_set_switch_failed_callback`.
//!
//! Callbacks never run while the engine is borrowed: a lactea call queues its events and the
//! callbacks run, on the calling thread, once the call has finished. A callback may therefore call
//! any lactea function on the same handle. `lactea_destroy` from a callback is deferred until the
//! lactea call that fired the callback returns.
//!
//! Vulkan interop: `lactea_create_vulkan` runs the engine on the host's `VkDevice` and
//! `lactea_render_to_vk_image` renders straight into a host `VkImage` (see `src/vulkan.rs`).
//! Metal interop, the same on Apple targets: `lactea_create_metal` and
//! `lactea_render_to_mtl_texture` (see `src/metal.rs`).

#![warn(missing_docs)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use lactea::{Compat, Engine, EngineConfig, FrameClock, PresetControl, SwitchRequest};

mod events;
mod extras;
mod metal;
mod playlist;
mod vulkan;

use events::{CCallbacks, Event, LacteaSwitchFailedFn, LacteaSwitchRequestedFn, Outbox};

/// Result of every fallible call. `0` is success; failures are negative and the message is in
/// `lactea_last_error`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LacteaStatus {
    /// Success.
    Ok = 0,
    /// NULL pointer, bad size, non-UTF-8 string, buffer too small.
    InvalidArgument = -1,
    /// No GPU adapter / device, or read-back failed.
    Gpu = -2,
    /// The preset did not parse or compile; the previous preset keeps running.
    Preset = -3,
    /// Internal panic caught at the boundary.
    Panic = -4,
}

/// Which implementation to follow where projectM, MilkDrop 2 and MilkDrop 3 differ (`docs/divergences.md`,
/// `docs/md3.md`): one of the `LACTEA_COMPAT_*` values. A plain `int32_t` so that any bit pattern read
/// from C is a valid Rust value; unknown values are rejected with `LACTEA_STATUS_INVALID_ARGUMENT`.
pub type LacteaCompat = i32;
/// Follow projectM.
pub const LACTEA_COMPAT_PROJECTM: LacteaCompat = 0;
/// Follow MilkDrop 2.
pub const LACTEA_COMPAT_MILKDROP2: LacteaCompat = 1;
/// Follow MilkDrop 3.
pub const LACTEA_COMPAT_MILKDROP3: LacteaCompat = 2;
/// Per-preset detection: every `lactea_load_preset*` resolves the mode from the preset's content
/// (MilkDrop 3 when it uses an MD3 feature: `.milk2`, sprite block, `q33`..`q64`, MD3-only shader
/// names, ...; otherwise projectM). MilkDrop 2 is only a fallback: a preset projectM rejects because its
/// code does not compile is retried once under MilkDrop 2 (`lactea_get_compat` then says so). A load that
/// changes the mode is a hard cut whatever the requested transition; `lactea_get_compat` reports the
/// mode in use. Before the first load the mode is projectM.
pub const LACTEA_COMPAT_AUTO: LacteaCompat = 3;

/// Construction parameters. Fill with `lactea_config_default` and override fields. The struct has no size field:
/// compile against the `lactea.h` of the library you load (see `lactea_version`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LacteaConfig {
    /// Render width in pixels, `1..=LACTEA_MAX_DIMENSION`.
    pub width: u32,
    /// Render height in pixels, `1..=LACTEA_MAX_DIMENSION`.
    pub height: u32,
    /// Warp mesh cells in x (even).
    pub mesh_x: u32,
    /// Warp mesh cells in y (even).
    pub mesh_y: u32,
    /// Seeds every random stream: same seed + same inputs = same frames.
    pub seed: u64,
    /// Which implementation to follow where projectM, MilkDrop 2 and MilkDrop 3 differ: one of the
    /// `LACTEA_COMPAT_*` values (`LACTEA_COMPAT_AUTO` picks per preset from its content).
    pub compat: LacteaCompat,
    /// Sample rate of the PCM given to `lactea_push_pcm_f32`.
    pub sample_rate: u32,
    /// Frame rate presets see as `fps`.
    pub fps: u32,
    /// Seconds a preset is meant to run (`progress = elapsed / duration`); finite and `> 0`.
    pub preset_duration: f64,
    /// MilkDrop 3 `AutoHardCutMode`: 0 = off, 1..=6 beat-driven instant preset changes (reported as
    /// hard-cut requests, see `lactea_poll_switch_request`), 7 = a random effect injected into the
    /// composite shader without a preset change; larger values count as 7. Acts only with
    /// `LACTEA_COMPAT_MILKDROP3` (stored and ignored otherwise); `lactea_set_auto_hard_cut_mode`
    /// changes it at runtime.
    pub auto_hard_cut_mode: u8,
}

/// Largest accepted render width or height, in pixels. Larger requests would exceed what GPUs
/// can allocate and are rejected with `LACTEA_STATUS_INVALID_ARGUMENT`. The device the engine
/// runs on can be stricter (wgpu's default `max_texture_dimension_2d` is 8192): `lactea_create`
/// and `lactea_resize` check the size against it and the error message names the limit.
pub const LACTEA_MAX_DIMENSION: u32 = 16384;
const MAX_DIMENSION: u32 = LACTEA_MAX_DIMENSION;

/// MilkDrop 3's default `TimeBetweenPresetsRand` in seconds (`LacteaSwitchSettings::preset_duration_rand`).
const MD3_TIME_BETWEEN_PRESETS_RAND: f64 = 10.0;

/// The engine's own render target (self-contained mode; absent for engines made by
/// `lactea_create_vulkan` / `lactea_create_metal`, which render into host images).
struct InternalTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Graphics API of an engine running on the host's device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostApi {
    Vulkan,
    Metal,
}

/// Engines rendering into host images instead of an internal target.
#[derive(Clone, Copy, Debug)]
struct HostTarget {
    api: HostApi,
    /// Format of the host images the engine renders into.
    format: wgpu::TextureFormat,
}

impl HostTarget {
    /// The format to render into, or an error status unless the engine runs on `api`.
    fn format_for(e: &LacteaEngine, api: HostApi) -> Result<wgpu::TextureFormat, LacteaStatus> {
        match e.host_target {
            Some(t) if t.api == api => Ok(t.format),
            _ => Err(fail(
                LacteaStatus::InvalidArgument,
                match api {
                    HostApi::Vulkan => "engine was not created with lactea_create_vulkan",
                    HostApi::Metal => "engine was not created with lactea_create_metal",
                },
            )),
        }
    }
}

/// Opaque engine handle.
pub struct LacteaEngine {
    engine: Engine,
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: Option<InternalTarget>,
    width: u32,
    height: u32,
    /// projectM's preset-switching settings and timer (`lactea::PresetControl`).
    control: PresetControl,
    /// A switch request raised by a rendered frame, until `lactea_poll_switch_request` takes it.
    pending_switch: Option<SwitchRequest>,
    /// Host notifications (`lactea_set_switch_requested_callback` and friends).
    events: CCallbacks,
    /// Notifications raised by the current call, delivered once it has finished.
    outbox: Outbox,
    /// `control`'s soft-cut duration while a `lactea_load_preset_ex` soft cut overrides it; put back
    /// when that soft cut ends.
    restore_soft_cut: Option<f64>,
    /// Set for engines created by `lactea_create_vulkan` / `lactea_create_metal`.
    host_target: Option<HostTarget>,
    /// Read-back ring of `lactea_render_to_buffer` / `lactea_render_async`, sized for the current
    /// target; made on first use.
    readback: Option<lactea_host::FrameReader>,
    /// MilkDrop 3 `TimeBetweenPresetsRand` as the host last set it (`lactea_set_switch_settings`);
    /// kept here because `control` only holds it under `LACTEA_COMPAT_MILKDROP3`.
    md3_time_rand: f64,
    /// The texture directory and texture load callback, merged into the engine's one provider.
    textures: extras::HostTextures,
    /// The playlist connected with `lactea_playlist_connect`, if any.
    playlist_link: playlist::Link,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl std::fmt::Display) {
    let s = msg.to_string().replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(s).unwrap_or_default());
}

fn fail(status: LacteaStatus, msg: impl std::fmt::Display) -> LacteaStatus {
    set_error(msg);
    status
}

/// Run `f`, turning panics into [`LacteaStatus::Panic`].
fn guard(f: impl FnOnce() -> LacteaStatus) -> LacteaStatus {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic".into());
        fail(LacteaStatus::Panic, format!("internal panic: {msg}"))
    })
}

/// Like [`guard`] for calls that return a plain value: a panic sets the error message and gives
/// `on_panic`.
fn guard_value<T>(on_panic: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        set_error("internal panic");
        on_panic
    })
}

/// Whether `len` values of `T` fit in one slice: `slice::from_raw_parts` requires the byte size to
/// be at most `isize::MAX`, and `len` comes from the host.
fn fits_isize<T>(len: usize) -> bool {
    len.checked_mul(size_of::<T>())
        .is_some_and(|bytes| bytes <= isize::MAX as usize)
}

/// `Err(InvalidArgument)` with a message unless `len` values of `T` fit in one slice.
fn check_slice_len<T>(len: usize, what: &str) -> Result<(), LacteaStatus> {
    if fits_isize::<T>(len) {
        Ok(())
    } else {
        Err(fail(
            LacteaStatus::InvalidArgument,
            format!("{what}: {len} elements span more than isize::MAX bytes"),
        ))
    }
}

/// Check a render size against `LACTEA_MAX_DIMENSION` and what the device can allocate
/// (`device_max` = `max_texture_dimension_2d`): wgpu would otherwise panic inside texture creation.
fn check_dimensions(width: u32, height: u32, device_max: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("width and height must be non-zero".into());
    }
    let limit = MAX_DIMENSION.min(device_max);
    if width > limit || height > limit {
        return Err(format!(
            "{width}x{height} exceeds the largest supported side of {limit} pixels \
             (device limit {device_max}, LACTEA_MAX_DIMENSION {MAX_DIMENSION})"
        ));
    }
    Ok(())
}

/// `Err(InvalidArgument)` naming the first `(name, value)` that is NaN or infinite.
pub(crate) fn check_finite(values: &[(&str, f64)]) -> Result<(), LacteaStatus> {
    match values.iter().find(|(_, v)| !v.is_finite()) {
        Some((name, _)) => Err(fail(
            LacteaStatus::InvalidArgument,
            format!("{name} must be finite"),
        )),
        None => Ok(()),
    }
}

/// [`guard`] for calls that may queue events: once `f` has returned, hand the queued events to the
/// host's callbacks (see [`deliver_events`]), whatever the status.
///
/// Private, and only called from `extern "C"` functions whose own contract says `engine` is NULL or
/// valid; `f` must keep no reference into the engine after it returns (it cannot: it returns a
/// status).
fn guard_delivering(engine: *mut LacteaEngine, f: impl FnOnce() -> LacteaStatus) -> LacteaStatus {
    let status = guard(f);
    unsafe { deliver_events(engine) };
    status
}

/// [`guard`] for a call on `engine`: NULL is `InvalidArgument`, otherwise `f` gets the engine.
///
/// Private, and only called from `extern "C"` functions whose own contract says `engine` is NULL or valid.
fn with_engine_mut(
    engine: *mut LacteaEngine,
    f: impl FnOnce(&mut LacteaEngine) -> LacteaStatus,
) -> LacteaStatus {
    guard(|| match unsafe { engine.as_mut() } {
        Some(e) => f(e),
        None => fail(LacteaStatus::InvalidArgument, "engine is NULL"),
    })
}

/// [`with_engine_mut`] that also delivers the events the call queued (see [`guard_delivering`]).
fn with_engine_delivering(
    engine: *mut LacteaEngine,
    f: impl FnOnce(&mut LacteaEngine) -> LacteaStatus,
) -> LacteaStatus {
    guard_delivering(engine, || match unsafe { engine.as_mut() } {
        Some(e) => f(e),
        None => fail(LacteaStatus::InvalidArgument, "engine is NULL"),
    })
}

/// The shared body of `lactea_push_pcm_{f32,i16,u8}`: validate the host's slice, then hand it to `push`.
fn push_pcm<T>(
    engine: *mut LacteaEngine,
    samples: *const T,
    frames: usize,
    channels: u32,
    push: fn(&mut Engine, &[T], usize),
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if channels == 0 || (samples.is_null() && frames != 0) {
            return fail(
                LacteaStatus::InvalidArgument,
                "samples is NULL or channels is 0",
            );
        }
        let Some(n) = frames.checked_mul(channels as usize) else {
            return fail(LacteaStatus::InvalidArgument, "frames * channels overflows");
        };
        if let Err(status) = check_slice_len::<T>(n, "samples") {
            return status;
        }
        if n != 0 {
            push(
                &mut e.engine,
                unsafe { std::slice::from_raw_parts(samples, n) },
                channels as usize,
            );
        }
        LacteaStatus::Ok
    })
}

/// Run the callbacks for the events queued on `engine`, oldest first.
///
/// No reference into the engine lives across a callback (each queue access is a short borrow of the
/// raw pointer), so callbacks may call back into the handle. Nested calls only queue: the loop here
/// delivers their events too, so delivery never recurses. Inside a `play_*` of the connected playlist the events wait
/// for that call, which has the playlist borrowed and delivers them when it is done. `lactea_destroy` from a callback only
/// sets `destroy_pending`; the engine is freed here once the loop is done. The thread-local last
/// error is put back afterwards so it still belongs to the call that raised the events.
///
/// # Safety
/// `engine` NULL or valid, and the caller holds no reference into it.
unsafe fn deliver_events(engine: *mut LacteaEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        match unsafe { engine.as_mut() } {
            Some(e)
                if !e.outbox.delivering
                    && !e.playlist_link.is_driving()
                    && (!e.outbox.queue.is_empty() || e.outbox.retry_playlist) =>
            {
                e.outbox.delivering = true;
            }
            _ => return,
        }
        let last_error = LAST_ERROR.with(|e| e.borrow().clone());
        // a playlist retry loop an earlier call parked continues first, once: what it parks again waits for the next
        // call. Its failed loads queue events, delivered below.
        if std::mem::take(&mut unsafe { &mut *engine }.outbox.retry_playlist) {
            playlist::resume_retry(engine);
        }
        loop {
            let next = {
                let e = unsafe { &mut *engine };
                if e.outbox.destroy_pending {
                    None
                } else {
                    e.outbox.queue.pop_front().map(|event| (event, e.events))
                }
            };
            let Some((event, mut callbacks)) = next else {
                break;
            };
            // a connected playlist answers switch requests itself, like projectM's connector
            if let Event::SwitchRequested { hard_cut } = event
                && playlist::handle_switch_request(engine, hard_cut)
            {
                continue;
            }
            event.deliver(&mut callbacks);
        }
        let e = unsafe { &mut *engine };
        e.outbox.delivering = false;
        if e.outbox.destroy_pending {
            drop(unsafe { Box::from_raw(engine) });
        }
        LAST_ERROR.with(|e| *e.borrow_mut() = last_error);
    }));
}

// ---------------------------------------------------------------------------------------------
// C API
// ---------------------------------------------------------------------------------------------

/// Message of the last failed call on this thread (empty if none). The pointer stays valid until
/// the next lactea call on the same thread; never NULL, never free it.
#[unsafe(no_mangle)]
pub extern "C" fn lactea_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Library version, e.g. `"0.1.0"`. Static string.
#[unsafe(no_mangle)]
pub extern "C" fn lactea_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Fill `out` with defaults (640x360, 48x36 mesh, seed 1, projectM, 44100 Hz, 60 fps).
///
/// # Safety
/// `out` must be NULL or point to writable memory for one `LacteaConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_config_default(out: *mut LacteaConfig) {
    if out.is_null() {
        return;
    }
    let d = EngineConfig::default();
    unsafe {
        out.write(LacteaConfig {
            width: d.width,
            height: d.height,
            mesh_x: d.mesh[0],
            mesh_y: d.mesh[1],
            seed: d.seed,
            compat: LACTEA_COMPAT_PROJECTM,
            sample_rate: d.sample_rate,
            fps: d.fps,
            preset_duration: d.preset_duration,
            auto_hard_cut_mode: 0,
        });
    }
}

/// Create an engine with its own GPU device. Returns NULL on failure (see `lactea_last_error`).
/// `config` may be NULL for defaults.
///
/// # Safety
/// `config` must be NULL or point to a valid `LacteaConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_create(config: *const LacteaConfig) -> *mut LacteaEngine {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let Some(mut cfg) = (unsafe { engine_config(config) }) else {
            return std::ptr::null_mut();
        };
        cfg.output_format = wgpu::TextureFormat::Rgba8Unorm;
        let (device, queue) = match lactea_host::gpu::init_gpu() {
            Ok(g) => (g.device, g.queue),
            Err(e) => {
                set_error(e);
                return std::ptr::null_mut();
            }
        };
        if let Err(msg) = check_dimensions(
            cfg.width,
            cfg.height,
            device.limits().max_texture_dimension_2d,
        ) {
            set_error(msg);
            return std::ptr::null_mut();
        }
        let (texture, view) = lactea_host::gpu::create_target(&device, cfg.width, cfg.height);
        build_engine(
            cfg,
            device,
            queue,
            Some(InternalTarget { texture, view }),
            None,
        )
    }));
    result.unwrap_or_else(|_| {
        set_error("internal panic while creating the engine");
        std::ptr::null_mut()
    })
}

/// `config` (NULL = defaults) as an [`EngineConfig`]; sets the error message when it is invalid.
///
/// # Safety
/// `config` NULL or valid.
unsafe fn engine_config(config: *const LacteaConfig) -> Option<EngineConfig> {
    let mut cfg = EngineConfig::default();
    if let Some(c) = unsafe { config.as_ref() } {
        if c.width == 0 || c.height == 0 || c.mesh_x == 0 || c.mesh_y == 0 || c.fps == 0 {
            set_error("width, height, mesh and fps must be non-zero");
            return None;
        }
        if c.width > MAX_DIMENSION || c.height > MAX_DIMENSION {
            set_error(format!("width and height must be at most {MAX_DIMENSION}"));
            return None;
        }
        cfg.width = c.width;
        cfg.height = c.height;
        cfg.mesh = [c.mesh_x, c.mesh_y];
        cfg.seed = c.seed;
        cfg.compat = match c.compat {
            LACTEA_COMPAT_MILKDROP2 => Compat::MilkDrop2,
            LACTEA_COMPAT_MILKDROP3 => Compat::MilkDrop3,
            LACTEA_COMPAT_PROJECTM => Compat::ProjectM,
            LACTEA_COMPAT_AUTO => {
                cfg.auto_compat = true;
                Compat::ProjectM
            }
            other => {
                set_error(format!("unknown compat mode {other}"));
                return None;
            }
        };
        cfg.sample_rate = c.sample_rate;
        cfg.fps = c.fps;
        if !(c.preset_duration.is_finite() && c.preset_duration > 0.0) {
            set_error("preset_duration must be finite and > 0");
            return None;
        }
        cfg.preset_duration = c.preset_duration;
        cfg.auto_hard_cut_mode = c.auto_hard_cut_mode;
    }
    Some(cfg)
}

/// The engine handle for `cfg` on `device`.
fn build_engine(
    cfg: EngineConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: Option<InternalTarget>,
    host_target: Option<HostTarget>,
) -> *mut LacteaEngine {
    let engine = match Engine::new(&device, &queue, cfg.clone()) {
        Ok(e) => e,
        Err(err) => {
            set_error(err);
            return std::ptr::null_mut();
        }
    };
    let mut control = PresetControl::new(cfg.seed);
    control.set_preset_duration(cfg.preset_duration);
    let mut e = LacteaEngine {
        engine,
        device,
        queue,
        target,
        width: cfg.width,
        height: cfg.height,
        control,
        pending_switch: None,
        events: CCallbacks::default(),
        outbox: Outbox::default(),
        restore_soft_cut: None,
        host_target,
        readback: None,
        md3_time_rand: MD3_TIME_BETWEEN_PRESETS_RAND,
        textures: Default::default(),
        playlist_link: playlist::Link::default(),
    };
    sync_md3_time_rand(&mut e);
    Box::into_raw(Box::new(e))
}

/// Destroy an engine. NULL is a no-op. Inside one of the engine's own callbacks the engine is
/// freed when the lactea call that fired the callback returns; the callback must not use the
/// handle after this call.
///
/// # Safety
/// `engine` must come from `lactea_create` and not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_destroy(engine: *mut LacteaEngine) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // A delivery loop is running on this handle (we are inside its callback): it still has the
        // pointer, so it frees the engine when it is done.
        let e = unsafe { &mut *engine };
        if e.outbox.delivering {
            e.outbox.destroy_pending = true;
        } else {
            drop(unsafe { Box::from_raw(engine) });
        }
    }));
}

/// Load a `.milk` preset from `len` bytes (hard cut). `name` is a NUL-terminated label (may be
/// NULL). On error the previous preset stays active and the failure callback
/// (`lactea_set_switch_failed_callback`) runs.
///
/// # Safety
/// `engine` valid; `bytes` points to `len` readable bytes; `name` NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_load_preset(
    engine: *mut LacteaEngine,
    bytes: *const u8,
    len: usize,
    name: *const c_char,
) -> LacteaStatus {
    unsafe { lactea_load_preset_ex(engine, bytes, len, name, 0.0) }
}

/// `lactea_load_preset` with a transition: `transition_seconds == 0` replaces the preset at once
/// (hard cut), `> 0` is a soft cut: the old and the new preset both keep running and blend over that
/// many seconds (projectM's default is 3; the current `soft_cut_duration` setting is in
/// `LacteaSwitchSettings`). Negative or non-finite values are `InvalidArgument`. The next preset's
/// display timer starts when the blend ends. Loading another preset during a soft cut finishes the
/// first blend immediately.
///
/// # Safety
/// `engine` valid; `bytes` points to `len` readable bytes; `name` NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_load_preset_ex(
    engine: *mut LacteaEngine,
    bytes: *const u8,
    len: usize,
    name: *const c_char,
    transition_seconds: f64,
) -> LacteaStatus {
    with_engine_delivering(engine, |e| {
        if bytes.is_null() && len != 0 {
            return fail(LacteaStatus::InvalidArgument, "bytes is NULL");
        }
        if !transition_seconds.is_finite() || transition_seconds < 0.0 {
            return fail(
                LacteaStatus::InvalidArgument,
                "transition_seconds must be finite and >= 0",
            );
        }
        if let Err(status) = check_slice_len::<u8>(len, "bytes") {
            return status;
        }
        let data = if len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(bytes, len) }
        };
        let name = if name.is_null() {
            "preset".to_string()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        let soft = (transition_seconds > 0.0).then_some(transition_seconds);
        let transition = soft.map_or(lactea::Transition::Cut, |seconds| {
            lactea::Transition::Soft { seconds }
        });
        match e.engine.load_preset(data, &name, transition) {
            Ok(_) => {
                host_preset_started(e, soft);
                LacteaStatus::Ok
            }
            Err(err) => load_failed(e, &name, err),
        }
    })
}

/// Opaque preset preparer: what a worker thread needs to do the CPU part of a preset load
/// (`lactea_preparer_new`). Unlike the engine handle it may be used from any thread, one call at a time or many.
pub struct LacteaPreparer(lactea::Preparer);

/// Opaque prepared preset (`lactea_prepare_preset`), committed by `lactea_load_prepared` or released by
/// `lactea_prepared_free`.
pub struct LacteaPrepared(lactea::PreparedPreset);

/// A preparer that follows the engine's compatibility mode and shader overrides as they are now. It does not
/// reference the engine, and may outlive it. Free with `lactea_preparer_free`. NULL on error.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_preparer_new(engine: *mut LacteaEngine) -> *mut LacteaPreparer {
    guard_value(std::ptr::null_mut(), || match unsafe { engine.as_ref() } {
        Some(e) => Box::into_raw(Box::new(LacteaPreparer(e.engine.preparer()))),
        None => {
            set_error("engine is NULL");
            std::ptr::null_mut()
        }
    })
}

/// Free a preparer; NULL is ignored.
///
/// # Safety
/// `preparer` from `lactea_preparer_new`, no call using it in flight, not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_preparer_free(preparer: *mut LacteaPreparer) {
    if !preparer.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(preparer) })
        }));
    }
}

/// Parse a preset, translate its shaders and build their pipelines (the costly part of `lactea_load_preset`) without touching the engine, so
/// a worker thread can do it while the render thread keeps drawing. On success `*out` is a prepared preset for
/// `lactea_load_prepared`; on error `*out` is NULL and `LacteaStatus::Preset` is returned (`lactea_last_error` of
/// the calling thread has the reason; the engine's failure callback does not run). Expression compilation, init
/// code and textures happen in `lactea_load_prepared`, so frames equal those of `lactea_load_preset`.
///
/// # Safety
/// `preparer` valid; `bytes` points to `len` readable bytes; `name` NULL or NUL-terminated; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_prepare_preset(
    preparer: *const LacteaPreparer,
    bytes: *const u8,
    len: usize,
    name: *const c_char,
    out: *mut *mut LacteaPrepared,
) -> LacteaStatus {
    guard(|| {
        if out.is_null() {
            return fail(LacteaStatus::InvalidArgument, "out is NULL");
        }
        unsafe { *out = std::ptr::null_mut() };
        let Some(p) = (unsafe { preparer.as_ref() }) else {
            return fail(LacteaStatus::InvalidArgument, "preparer is NULL");
        };
        if bytes.is_null() && len != 0 {
            return fail(LacteaStatus::InvalidArgument, "bytes is NULL");
        }
        if let Err(status) = check_slice_len::<u8>(len, "bytes") {
            return status;
        }
        let data = if len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(bytes, len) }
        };
        let name = if name.is_null() {
            "preset".to_string()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        match p.0.prepare(data, &name) {
            Ok(prepared) => {
                unsafe { *out = Box::into_raw(Box::new(LacteaPrepared(prepared))) };
                LacteaStatus::Ok
            }
            Err(err) => fail(LacteaStatus::Preset, err),
        }
    })
}

/// Free a prepared preset that was not loaded; NULL is ignored.
///
/// # Safety
/// `prepared` from `lactea_prepare_preset`, not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_prepared_free(prepared: *mut LacteaPrepared) {
    if !prepared.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(prepared) })
        }));
    }
}

/// `lactea_load_preset_ex` for a prepared preset (`transition_seconds` as there). Consumes `prepared` whatever the
/// result: do not free or reuse it. Errors behave like `lactea_load_preset_ex`, failure callback included.
///
/// # Safety
/// `engine` valid; `prepared` from `lactea_prepare_preset`, not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_load_prepared(
    engine: *mut LacteaEngine,
    prepared: *mut LacteaPrepared,
    transition_seconds: f64,
) -> LacteaStatus {
    // owned from here on: every return path releases it
    let prepared = (!prepared.is_null()).then(|| unsafe { Box::from_raw(prepared) });
    with_engine_delivering(engine, |e| {
        let Some(prepared) = prepared else {
            return fail(LacteaStatus::InvalidArgument, "prepared is NULL");
        };
        if !transition_seconds.is_finite() || transition_seconds < 0.0 {
            return fail(
                LacteaStatus::InvalidArgument,
                "transition_seconds must be finite and >= 0",
            );
        }
        let name = prepared.0.name().to_owned();
        let soft = (transition_seconds > 0.0).then_some(transition_seconds);
        let transition = soft.map_or(lactea::Transition::Cut, |seconds| {
            lactea::Transition::Soft { seconds }
        });
        match e.engine.load_prepared(prepared.0, transition) {
            Ok(_) => {
                host_preset_started(e, soft);
                LacteaStatus::Ok
            }
            Err(err) => load_failed(e, &name, err),
        }
    })
}

/// MD3 display time (BlendTimeAuto + TimeBetweenPresets + a random part up to TimeBetweenPresetsRand)
/// follows the mode the engine runs now: `LACTEA_COMPAT_AUTO` can change it at every load.
fn sync_md3_time_rand(e: &mut LacteaEngine) {
    let rand = e
        .engine
        .current_compat()
        .rules()
        .md3_preset_time_rand
        .then_some(e.md3_time_rand);
    e.control.set_md3_time_rand(rand);
}

/// A preset was loaded (`soft`: blending in over that many seconds): restart the switch timer.
fn preset_started(e: &mut LacteaEngine, soft: Option<f64>) {
    sync_md3_time_rand(e);
    let now = e.engine.last_frame_time();
    match soft {
        Some(seconds) => {
            // as long as the engine blends
            let seconds = seconds.min(lactea::Transition::MAX_SECONDS);
            // PresetControl ends the smoothing state after its own soft-cut setting; borrow it for
            // this blend and give the setting back when the blend is over.
            e.restore_soft_cut
                .get_or_insert_with(|| e.control.soft_cut_duration());
            e.control.set_soft_cut_duration(seconds);
            e.control.start_smoothing(now);
        }
        None => {
            if let Some(d) = e.restore_soft_cut.take() {
                e.control.set_soft_cut_duration(d);
            }
            e.control.start_preset(now);
        }
    }
    // `progress` runs over the display time the control just sampled for this preset (projectM's `TimeKeeper`)
    e.engine
        .set_loaded_preset_duration(e.control.preset_duration_sampled());
    e.pending_switch = None;
}

/// [`preset_started`] for a preset the host loaded itself: it replaces what a parked playlist retry was looking for.
fn host_preset_started(e: &mut LacteaEngine, soft: Option<f64>) {
    e.outbox.retry_playlist = false;
    preset_started(e, soft);
}

/// Loading `name` failed: record the message for `lactea_last_error` and tell the host.
fn load_failed(e: &mut LacteaEngine, name: &str, err: impl std::fmt::Display) -> LacteaStatus {
    let msg = err.to_string();
    let status = fail(LacteaStatus::Preset, &msg);
    if e.events.failed.is_some() {
        e.outbox.queue.push_back(Event::SwitchFailed {
            preset: name.to_owned(),
            message: msg,
        });
    }
    status
}

/// Register (or, with NULL, remove) the callback for preset-switch requests; `user_data` is passed
/// back unchanged. See `LacteaSwitchRequestedFn`.
///
/// # Safety
/// `engine` valid; `callback` must stay callable until replaced or the engine is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_switch_requested_callback(
    engine: *mut LacteaEngine,
    callback: LacteaSwitchRequestedFn,
    user_data: *mut c_void,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.events.requested = callback;
        e.events.requested_user = user_data;
        LacteaStatus::Ok
    })
}

/// Register (or, with NULL, remove) the callback for failed preset loads. See
/// `LacteaSwitchFailedFn`.
///
/// # Safety
/// `engine` valid; `callback` must stay callable until replaced or the engine is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_switch_failed_callback(
    engine: *mut LacteaEngine,
    callback: LacteaSwitchFailedFn,
    user_data: *mut c_void,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.events.failed = callback;
        e.events.failed_user = user_data;
        LacteaStatus::Ok
    })
}

/// Use the images under `path` (recursive; jpg/jpeg/dds/png/tga/bmp/dib) for preset `sampler_*`
/// textures. Takes effect for presets loaded afterwards. With `LACTEA_COMPAT_MILKDROP3` (or auto) the
/// directory also supplies MD3's sprites and shader textures (additionally `jfif` and `gif`); when `path`
/// is one of the folders `textures`, `sprites` or `gifs`, its siblings of those names are searched too.
///
/// # Safety
/// `engine` valid; `path` NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_texture_dir(
    engine: *mut LacteaEngine,
    path: *const c_char,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if path.is_null() {
            return fail(LacteaStatus::InvalidArgument, "path is NULL");
        }
        let Ok(p) = unsafe { CStr::from_ptr(path) }.to_str() else {
            return fail(LacteaStatus::InvalidArgument, "path is not UTF-8");
        };
        e.textures.set_dir(Path::new(p));
        e.textures.install(&mut e.engine);
        LacteaStatus::Ok
    })
}

/// Push `frames` sample frames of interleaved float PCM (`-1..1`) with `channels` channels (only
/// the first two are analysed).
///
/// # Safety
/// `engine` valid; `samples` points to `frames * channels` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_push_pcm_f32(
    engine: *mut LacteaEngine,
    samples: *const f32,
    frames: usize,
    channels: u32,
) -> LacteaStatus {
    push_pcm(engine, samples, frames, channels, Engine::push_pcm_f32)
}

/// Change the render size (clears the feedback image; the loaded preset keeps running). A size the
/// device cannot allocate (see `LACTEA_MAX_DIMENSION`) is `InvalidArgument`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_resize(
    engine: *mut LacteaEngine,
    width: u32,
    height: u32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if let Err(msg) =
            check_dimensions(width, height, e.device.limits().max_texture_dimension_2d)
        {
            return fail(LacteaStatus::InvalidArgument, msg);
        }
        if let Err(err) = e.engine.resize(width, height) {
            return fail(LacteaStatus::InvalidArgument, err);
        }
        if e.target.is_some() {
            let (texture, view) = lactea_host::gpu::create_target(&e.device, width, height);
            e.target = Some(InternalTarget { texture, view });
        }
        e.width = width;
        e.height = height;
        LacteaStatus::Ok
    })
}

/// Record the frame into `view` and advance the switch timer. Returns the encoder and the switch
/// request the frame raised (already stored for `lactea_poll_switch_request`); hand the request to
/// [`notify_switch`] once the work is submitted.
fn encode_frame(
    e: &mut LacteaEngine,
    view: &wgpu::TextureView,
    time: f64,
    frame: u32,
) -> (wgpu::CommandEncoder, Option<SwitchRequest>) {
    let mut enc = e.device.create_command_encoder(&Default::default());
    e.engine.render(&mut enc, view, FrameClock { time, frame });
    let request = e.control.update_with_auto_cuts(
        time,
        e.engine.audio_frame().vol,
        e.engine.take_auto_cuts(),
    );
    if !e.control.is_smoothing()
        && let Some(d) = e.restore_soft_cut.take()
    {
        e.control.set_soft_cut_duration(d);
    }
    if request.is_some() {
        e.pending_switch = request;
    }
    (enc, request)
}

/// Render one frame into a wrapped host image or texture and submit it; `wait` blocks until the
/// GPU has finished it.
fn render_to_host_texture(
    e: &mut LacteaEngine,
    texture: wgpu::Texture,
    time: f64,
    frame: u32,
    wait: bool,
) -> LacteaStatus {
    let view = texture.create_view(&Default::default());
    let (enc, request) = encode_frame(e, &view, time, frame);
    e.queue.submit(Some(enc.finish()));
    drop(view);
    drop(texture);
    notify_switch(e, request);
    if wait && let Err(err) = e.device.poll(wgpu::PollType::wait_indefinitely()) {
        return fail(LacteaStatus::Gpu, format!("poll: {err:?}"));
    }
    LacteaStatus::Ok
}

impl Drop for LacteaEngine {
    fn drop(&mut self) {
        // Host images and the host's device must outlive the GPU work lactea submitted. The wait is
        // bounded so a lost device cannot hang `lactea_destroy`.
        if self.host_target.is_some() {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
        }
    }
}

/// Queue the host notification for `request`; the callback runs after the call, see
/// [`deliver_events`].
fn notify_switch(e: &mut LacteaEngine, request: Option<SwitchRequest>) {
    if let Some(r) = request
        // a frame drawn by the load callback: the playlist is switching already
        && !e.playlist_link.is_driving()
        && (e.events.requested.is_some() || e.playlist_link.is_connected())
    {
        e.outbox.queue.push_back(Event::SwitchRequested {
            hard_cut: r.hard_cut,
        });
    }
}

/// What a rendered frame does with its pixels.
enum Readback<'a> {
    /// Nothing: the frame stays in the internal target.
    None,
    /// Copy it to the host's memory, waiting for the GPU.
    Blocking(&'a mut [u8]),
    /// Queue a copy that `lactea_read_frame` collects later.
    Queued,
}

/// Staging buffers per engine: enough to keep the GPU busy at a steady frame rate.
const READBACK_DEPTH: usize = 3;

fn render_inner(e: &mut LacteaEngine, time: f64, frame: u32, readback: Readback) -> LacteaStatus {
    if let Err(status) = check_finite(&[("time", time)]) {
        return status;
    }
    let Some(t) = e.target.as_ref() else {
        return fail(
            LacteaStatus::InvalidArgument,
            "this engine has no internal target (created with lactea_create_vulkan / lactea_create_metal): use lactea_render_to_vk_image / lactea_render_to_mtl_texture",
        );
    };
    let (view, target) = (t.view.clone(), t.texture.clone());
    let (mut enc, request) = encode_frame(e, &view, time, frame);
    if matches!(readback, Readback::None) {
        e.queue.submit(Some(enc.finish()));
        notify_switch(e, request);
        return LacteaStatus::Ok;
    }

    // Reused across frames; recreated only when the render size changes.
    let reader = match &mut e.readback {
        Some(r) if (r.width(), r.height()) == (e.width, e.height) => r,
        slot => slot.insert(lactea_host::FrameReader::new(
            &e.device,
            e.width,
            e.height,
            READBACK_DEPTH,
        )),
    };
    let mut copied = reader.copy(&mut enc, &target);
    if !copied {
        // Every buffer still waits for the GPU. Collect what finished meanwhile; the blocking path
        // lets the GPU finish, then they are free again.
        let poll = if matches!(readback, Readback::Blocking(_)) {
            wgpu::PollType::wait_indefinitely()
        } else {
            wgpu::PollType::Poll
        };
        if let Err(err) = e.device.poll(poll) {
            e.readback = None;
            return fail(LacteaStatus::Gpu, format!("poll: {err:?}"));
        }
        let reader = e.readback.as_mut().expect("made above");
        copied = reader.copy(&mut enc, &target);
    }
    e.queue.submit(Some(enc.finish()));
    let reader = e.readback.as_mut().expect("made above");
    reader.submitted();
    // Queued before the fallible read-back steps so an error return still reports the request
    // (`pending_switch` is already stored).
    notify_switch(e, request);
    let Readback::Blocking(out) = readback else {
        // A queued frame the GPU is too far behind for is skipped, like a dropped frame.
        return LacteaStatus::Ok;
    };
    if !copied {
        return fail(LacteaStatus::Gpu, "no read-back buffer became free");
    }
    let reader = e.readback.as_mut().expect("made above");
    match reader.read_blocking(&e.device, out) {
        Ok(true) => LacteaStatus::Ok,
        Ok(false) => fail(LacteaStatus::Gpu, "the frame was not read back"),
        Err(err) => {
            // A poll error may leave map requests in flight: start over with fresh buffers.
            e.readback = None;
            fail(LacteaStatus::Gpu, err)
        }
    }
}

/// Render one frame into the internal target (GPU work is submitted, no read-back).
/// `time` is seconds since the start, `frame` the frame counter; the audio analysis advances by
/// the time difference to the previous call.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_render(
    engine: *mut LacteaEngine,
    time: f64,
    frame: u32,
) -> LacteaStatus {
    with_engine_delivering(engine, |e| render_inner(e, time, frame, Readback::None))
}

/// Render one frame and copy it to `out` as tightly packed RGBA8 (`width * height * 4` bytes,
/// row 0 = top). `out_len` must be at least that (`lactea_width` / `lactea_height`). Waits for the
/// GPU; `lactea_render_async` + `lactea_read_frame` do not.
///
/// # Safety
/// `engine` valid; `out` points to `out_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_render_to_buffer(
    engine: *mut LacteaEngine,
    time: f64,
    frame: u32,
    out: *mut u8,
    out_len: usize,
) -> LacteaStatus {
    with_engine_delivering(engine, |e| {
        let need = e.width as usize * e.height as usize * 4;
        if out.is_null() || out_len < need {
            return fail(
                LacteaStatus::InvalidArgument,
                format!("output buffer must hold {need} bytes (got {out_len})"),
            );
        }
        let out = unsafe { std::slice::from_raw_parts_mut(out, need) };
        render_inner(e, time, frame, Readback::Blocking(out))
    })
}

/// Render one frame and queue its read-back without waiting for the GPU; `lactea_read_frame`
/// collects it once the GPU has finished, usually a frame or two later. When the GPU is that far
/// behind that every read-back buffer is still busy, the frame is rendered but not read back.
/// `time` and `frame` as in `lactea_render`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_render_async(
    engine: *mut LacteaEngine,
    time: f64,
    frame: u32,
) -> LacteaStatus {
    with_engine_delivering(engine, |e| render_inner(e, time, frame, Readback::Queued))
}

/// Copy the newest frame `lactea_render_async` queued and the GPU has finished to `out`, as in
/// `lactea_render_to_buffer`, without waiting. `*written` is set to whether a new frame was
/// written: older finished frames are dropped, and a frame is handed out once. A frame of a
/// previous size (before `lactea_resize`) is never returned.
///
/// # Safety
/// `engine` valid; `out` points to `out_len` writable bytes; `written` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_read_frame(
    engine: *mut LacteaEngine,
    out: *mut u8,
    out_len: usize,
    written: *mut bool,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        let need = e.width as usize * e.height as usize * 4;
        if out.is_null() || out_len < need || written.is_null() {
            return fail(
                LacteaStatus::InvalidArgument,
                format!(
                    "written must be set and the output buffer hold {need} bytes (got {out_len})"
                ),
            );
        }
        unsafe { written.write(false) };
        let Some(reader) = e
            .readback
            .as_mut()
            .filter(|r| (r.width(), r.height()) == (e.width, e.height))
        else {
            return LacteaStatus::Ok;
        };
        let out = unsafe { std::slice::from_raw_parts_mut(out, need) };
        match reader.read_latest(&e.device, out) {
            Ok(got) => {
                unsafe { written.write(got) };
                LacteaStatus::Ok
            }
            Err(err) => fail(LacteaStatus::Gpu, err),
        }
    })
}

/// Current render width in pixels (0 for a NULL engine).
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_width(engine: *const LacteaEngine) -> u32 {
    guard_value(0, || unsafe { engine.as_ref() }.map_or(0, |e| e.width))
}

/// Current render height in pixels (0 for a NULL engine).
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_height(engine: *const LacteaEngine) -> u32 {
    guard_value(0, || unsafe { engine.as_ref() }.map_or(0, |e| e.height))
}

// ---------------------------------------------------------------------------------------------
// projectM API equivalents
// ---------------------------------------------------------------------------------------------

/// Push `frames` sample frames of interleaved signed 16-bit PCM (`projectm_pcm_add_int16`).
///
/// # Safety
/// `engine` valid; `samples` points to `frames * channels` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_push_pcm_i16(
    engine: *mut LacteaEngine,
    samples: *const i16,
    frames: usize,
    channels: u32,
) -> LacteaStatus {
    push_pcm(engine, samples, frames, channels, Engine::push_pcm_i16)
}

/// Push `frames` sample frames of interleaved unsigned 8-bit PCM, silence = 128
/// (`projectm_pcm_add_uint8`).
///
/// # Safety
/// `engine` valid; `samples` points to `frames * channels` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_push_pcm_u8(
    engine: *mut LacteaEngine,
    samples: *const u8,
    frames: usize,
    channels: u32,
) -> LacteaStatus {
    push_pcm(engine, samples, frames, channels, Engine::push_pcm_u8)
}

/// Sample frames per channel the engine keeps (`projectm_pcm_get_max_samples`).
#[unsafe(no_mangle)]
pub extern "C" fn lactea_pcm_max_samples() -> usize {
    Engine::pcm_max_samples()
}

/// Library version as numbers (`projectm_get_version_components`); any pointer may be NULL.
///
/// # Safety
/// Each pointer is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_version_components(
    major: *mut i32,
    minor: *mut i32,
    patch: *mut i32,
) {
    let part = |s: &str| s.parse::<i32>().unwrap_or(0);
    unsafe {
        if let Some(m) = major.as_mut() {
            *m = part(env!("CARGO_PKG_VERSION_MAJOR"));
        }
        if let Some(m) = minor.as_mut() {
            *m = part(env!("CARGO_PKG_VERSION_MINOR"));
        }
        if let Some(p) = patch.as_mut() {
            *p = part(env!("CARGO_PKG_VERSION_PATCH"));
        }
    }
}

/// Time of the last rendered frame in seconds (`projectm_get_last_frame_time`; 0 for NULL).
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_last_frame_time(engine: *const LacteaEngine) -> f64 {
    guard_value(0.0, || {
        unsafe { engine.as_ref() }.map_or(0.0, |e| e.engine.last_frame_time())
    })
}

/// Load the built-in idle preset (a hard cut; see `lactea::IDLE_PRESET`).
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_load_idle_preset(engine: *mut LacteaEngine) -> LacteaStatus {
    with_engine_delivering(engine, |e| match e.engine.load_idle_preset() {
        Ok(_) => {
            host_preset_started(e, None);
            LacteaStatus::Ok
        }
        Err(err) => load_failed(e, lactea::IDLE_PRESET_NAME, err),
    })
}

/// Frame rate the presets see as `fps` (`projectm_set_fps`).
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_fps(engine: *mut LacteaEngine, fps: u32) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if fps == 0 {
            return fail(LacteaStatus::InvalidArgument, "fps must be non-zero");
        }
        e.engine.set_fps(fps);
        LacteaStatus::Ok
    })
}

/// `projectm_get_fps` (0 for NULL).
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_fps(engine: *const LacteaEngine) -> u32 {
    guard_value(0, || {
        unsafe { engine.as_ref() }.map_or(0, |e| e.engine.fps())
    })
}

/// MilkDrop 3 mouse (`LACTEA_COMPAT_MILKDROP3`; ignored by the other modes): the cursor as fractions of the
/// visualizer's size, `(x, y) = (px / width, py / height)` with the origin at the **top left**, and the left button.
/// `inside == false` says the cursor is outside the window (`x` and `y` are then ignored). Call it whenever the
/// state changes; the engine reads the latest values once per rendered frame and derives the one-frame "released"
/// edge of the shader's `mouse.w` itself, so a press and release between two rendered frames is not seen.
/// A non-finite `x` or `y` while `inside` is `InvalidArgument`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_mouse(
    engine: *mut LacteaEngine,
    x: f32,
    y: f32,
    inside: bool,
    left_down: bool,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if inside && let Err(status) = check_finite(&[("x", f64::from(x)), ("y", f64::from(y))]) {
            return status;
        }
        e.engine.set_mouse(lactea::MouseState {
            position: inside.then_some([x, y]),
            left_down,
        });
        LacteaStatus::Ok
    })
}

/// MilkDrop 2 (BeatDrop) Ctrl + arrow keys (`LACTEA_COMPAT_MILKDROP2`; ignored by the other modes): the expression
/// variables `ctrllt ctrlrt ctrldn ctrlup`. Call it whenever the state changes; the engine reads the latest values
/// once per rendered frame.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_ctrl_keys(
    engine: *mut LacteaEngine,
    left: bool,
    right: bool,
    down: bool,
    up: bool,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.set_ctrl_keys(lactea::CtrlKeys {
            left,
            right,
            down,
            up,
        });
        LacteaStatus::Ok
    })
}

/// MilkDrop 2 (BeatDrop) wall clock (`LACTEA_COMPAT_MILKDROP2`; ignored by the other modes): the expression
/// variables `year month day weekday hour minute second milliseconds totalseconds` and the shader constants `_c15` /
/// `_c16`. The engine never reads the system clock: call it whenever the host's time moves on (typically once per
/// frame). `weekday` is 1 = Monday .. 7 = Sunday. Until the first call the date reads 0 and the time of day
/// follows the frame clock (`totalseconds` = frame time modulo 86400). A field out of its range (`month` 1..=12,
/// `day` 1..=31, `weekday` 1..=7, `hour` < 24, `minute` < 60, `second` < 60, `millisecond` < 1000) is
/// `InvalidArgument` and nothing is changed.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_date_time(
    engine: *mut LacteaEngine,
    year: u16,
    month: u8,
    day: u8,
    weekday: u8,
    hour: u8,
    minute: u8,
    second: u8,
    millisecond: u16,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        let date_time = lactea::DateTime {
            year,
            month,
            day,
            weekday,
            hour,
            minute,
            second,
            millisecond,
        };
        if !date_time.is_valid() {
            return fail(
                LacteaStatus::InvalidArgument,
                "date/time field out of range (month 1..=12, day 1..=31, weekday 1..=7, hour < 24, minute < 60, second < 60, millisecond < 1000)",
            );
        }
        e.engine.set_date_time(date_time);
        LacteaStatus::Ok
    })
}

/// Go back to the frame-clock time of day of [`lactea_set_date_time`].
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_clear_date_time(engine: *mut LacteaEngine) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.clear_date_time();
        LacteaStatus::Ok
    })
}

/// The `monitor` variable of the active preset as its last rendered frame left it (BeatDrop's debug read-out; an
/// ordinary persistent variable in every mode): 0 when no preset is loaded or the preset's code never mentions
/// `monitor`.
///
/// # Safety
/// `engine` valid; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_monitor(
    engine: *const LacteaEngine,
    out: *mut f64,
) -> LacteaStatus {
    guard(|| {
        let (Some(e), false) = (unsafe { engine.as_ref() }, out.is_null()) else {
            return fail(LacteaStatus::InvalidArgument, "engine or out is NULL");
        };
        unsafe { out.write(e.engine.monitor()) };
        LacteaStatus::Ok
    })
}

/// MilkDrop 3 `VolumeSensitivity`: linear gain (default 1) on the 8-bit quantised audio input. Only
/// `LACTEA_COMPAT_MILKDROP3` uses it. A non-finite value is `InvalidArgument`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_volume_sensitivity(
    engine: *mut LacteaEngine,
    sensitivity: f32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if let Err(status) = check_finite(&[("sensitivity", f64::from(sensitivity))]) {
            return status;
        }
        e.engine.set_volume_sensitivity(sensitivity);
        LacteaStatus::Ok
    })
}

/// Warp-mesh resolution in cells (`projectm_set_mesh_size`): odd sizes round up to even, each axis
/// is limited to 8..=300. Read the value in use back with `lactea_get_mesh_size`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_mesh_size(
    engine: *mut LacteaEngine,
    width: u32,
    height: u32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| match e.engine.set_mesh_size(width, height) {
        Ok(_) => LacteaStatus::Ok,
        Err(err) => fail(LacteaStatus::InvalidArgument, err),
    })
}

/// `projectm_get_mesh_size`; either pointer may be NULL.
///
/// # Safety
/// `engine` NULL or valid; the pointers NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_mesh_size(
    engine: *const LacteaEngine,
    width: *mut u32,
    height: *mut u32,
) {
    guard_value((), || {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            return;
        };
        let m = e.engine.mesh_size();
        unsafe {
            if let Some(w) = width.as_mut() {
                *w = m[0];
            }
            if let Some(h) = height.as_mut() {
                *h = m[1];
            }
        }
    })
}

/// Sub-texel offset added to warp UVs (`projectm_set_texel_offset`). NaN or infinite values are
/// `InvalidArgument`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_texel_offset(
    engine: *mut LacteaEngine,
    x: f32,
    y: f32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if let Err(status) = check_finite(&[("x", f64::from(x)), ("y", f64::from(y))]) {
            return status;
        }
        e.engine.set_texel_offset([x, y]);
        LacteaStatus::Ok
    })
}

/// `projectm_get_texel_offset`; either pointer may be NULL.
///
/// # Safety
/// `engine` NULL or valid; the pointers NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_texel_offset(
    engine: *const LacteaEngine,
    x: *mut f32,
    y: *mut f32,
) {
    guard_value((), || {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            return;
        };
        let o = e.engine.texel_offset();
        unsafe {
            if let Some(px) = x.as_mut() {
                *px = o[0];
            }
            if let Some(py) = y.as_mut() {
                *py = o[1];
            }
        }
    })
}

/// MilkDrop 3 `AutoHardCutMode` (`LacteaConfig::auto_hard_cut_mode`): 0 = off, 1..=6 = beat-driven
/// instant preset changes (they raise a hard-cut request, see `lactea_poll_switch_request`), 7 = a
/// random effect is injected into the composite shader and the preset stays; larger values are
/// clamped to 7. Takes effect on the next frame. Only acts with `LACTEA_COMPAT_MILKDROP3`: with the
/// other compat modes the mode is stored and read back but never does anything.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_auto_hard_cut_mode(
    engine: *mut LacteaEngine,
    mode: u8,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.set_auto_hard_cut_mode(mode);
        LacteaStatus::Ok
    })
}

/// The auto hard cut mode in use (`lactea_set_auto_hard_cut_mode`, after the clamp to 7), whether or
/// not the compat mode lets it act.
///
/// # Safety
/// `engine` valid; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_auto_hard_cut_mode(
    engine: *const LacteaEngine,
    out: *mut u8,
) -> LacteaStatus {
    guard(|| {
        let (Some(e), false) = (unsafe { engine.as_ref() }, out.is_null()) else {
            return fail(LacteaStatus::InvalidArgument, "engine or out is NULL");
        };
        unsafe { out.write(e.engine.auto_hard_cut_mode()) };
        LacteaStatus::Ok
    })
}

/// `projectm_set_preset_start_clean`: `true` starts every preset loaded afterwards from a black frame,
/// `false` (the default) warps its first frame from the previous preset's last image.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_preset_start_clean(
    engine: *mut LacteaEngine,
    enabled: bool,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.set_start_clean(enabled);
        LacteaStatus::Ok
    })
}

/// `projectm_get_preset_start_clean`.
///
/// # Safety
/// `engine` valid; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_preset_start_clean(
    engine: *const LacteaEngine,
    out: *mut bool,
) -> LacteaStatus {
    guard(|| {
        let (Some(e), false) = (unsafe { engine.as_ref() }, out.is_null()) else {
            return fail(LacteaStatus::InvalidArgument, "engine or out is NULL");
        };
        unsafe { out.write(e.engine.start_clean()) };
        LacteaStatus::Ok
    })
}

/// The compat mode the engine is running now, never `LACTEA_COMPAT_AUTO`: with
/// `LACTEA_COMPAT_AUTO` it is the mode the last successfully loaded preset resolved to (the creation
/// mode, `LACTEA_COMPAT_PROJECTM`, before the first load); with a fixed mode it is that mode.
///
/// # Safety
/// `engine` valid; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_compat(
    engine: *const LacteaEngine,
    out: *mut LacteaCompat,
) -> LacteaStatus {
    guard(|| {
        let (Some(e), false) = (unsafe { engine.as_ref() }, out.is_null()) else {
            return fail(LacteaStatus::InvalidArgument, "engine or out is NULL");
        };
        unsafe {
            out.write(match e.engine.current_compat() {
                Compat::ProjectM => LACTEA_COMPAT_PROJECTM,
                Compat::MilkDrop2 => LACTEA_COMPAT_MILKDROP2,
                Compat::MilkDrop3 => LACTEA_COMPAT_MILKDROP3,
            })
        };
        LacteaStatus::Ok
    })
}

/// projectM's preset-switching settings in one struct (`projectm_set_*` / `projectm_get_*` of beat
/// sensitivity, aspect correction, easter egg, preset lock, preset / soft-cut / hard-cut timing).
/// Defaults (what a fresh engine reports): 1.0, true, 1.0, false, `config.preset_duration`, 3.0, false,
/// 20.0, 2.0, 10.0. `beat_sensitivity` is clamped to 0..2 and, like `aspect_correction`, stored only
/// (projectM does not use either anywhere else); reading `hard_cut_duration` back truncates it to
/// whole seconds like projectM. The struct has no size field: compile against the `lactea.h` of the library you
/// load (see `lactea_version`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LacteaSwitchSettings {
    /// Stored only; clamped to 0..=2.
    pub beat_sensitivity: f32,
    /// Stored only (projectM keeps it without using it).
    pub aspect_correction: bool,
    /// Sigma of the random preset display time; below 0.001 the duration is exact.
    pub easter_egg: f32,
    /// `true` suppresses `lactea_poll_switch_request`.
    pub preset_locked: bool,
    /// Display time in seconds; also the `progress` preset variable's denominator. Finite and `> 0`.
    pub preset_duration: f64,
    /// Seconds a soft cut blends the old and the new preset. Finite and `>= 0` (0 = every switch is a hard cut).
    pub soft_cut_duration: f64,
    /// Whether a loud beat (see `hard_cut_sensitivity`) may request a hard cut.
    pub hard_cut_enabled: bool,
    /// Minimum seconds a preset runs before a beat may cut it.
    pub hard_cut_duration: f64,
    /// Beat loudness (as a multiple of the running average) that triggers a hard cut.
    pub hard_cut_sensitivity: f32,
    /// MilkDrop 3 `TimeBetweenPresetsRand` in seconds. With `LACTEA_COMPAT_MILKDROP3` the display
    /// time of a preset is `soft_cut_duration` (MD3's `BlendTimeAuto`) + `preset_duration`
    /// (`TimeBetweenPresets`) + a seeded random 0..`preset_duration_rand` seconds in 1 ms steps, and
    /// `easter_egg` is ignored; applies to presets started afterwards. Negative counts as 0. With
    /// the other compat modes it is stored and read back but inert. Default 10.0.
    pub preset_duration_rand: f64,
}

/// Read the preset-switching settings (see `LacteaSwitchSettings`).
///
/// # Safety
/// `engine` valid; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_get_switch_settings(
    engine: *const LacteaEngine,
    out: *mut LacteaSwitchSettings,
) -> LacteaStatus {
    guard(|| {
        let (Some(e), false) = (unsafe { engine.as_ref() }, out.is_null()) else {
            return fail(LacteaStatus::InvalidArgument, "engine or out is NULL");
        };
        let c = &e.control;
        unsafe {
            out.write(LacteaSwitchSettings {
                beat_sensitivity: c.beat_sensitivity(),
                aspect_correction: c.aspect_correction(),
                easter_egg: c.easter_egg(),
                preset_locked: c.preset_locked(),
                preset_duration: c.preset_duration(),
                soft_cut_duration: e.restore_soft_cut.unwrap_or_else(|| c.soft_cut_duration()),
                hard_cut_enabled: c.hard_cut_enabled(),
                hard_cut_duration: c.hard_cut_duration(),
                hard_cut_sensitivity: c.hard_cut_sensitivity(),
                preset_duration_rand: e.md3_time_rand,
            });
        }
        LacteaStatus::Ok
    })
}

/// Apply preset-switching settings (see `LacteaSwitchSettings`). Typical use: read, change a field,
/// write back. A write that does not change `preset_locked` leaves the pending request state alone.
/// A NaN or infinite field, a `preset_duration` that is not `> 0` or a negative `soft_cut_duration` is
/// `InvalidArgument` and nothing is applied.
///
/// # Safety
/// `engine` valid; `settings` readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_switch_settings(
    engine: *mut LacteaEngine,
    settings: *const LacteaSwitchSettings,
) -> LacteaStatus {
    guard(|| {
        let (Some(e), Some(s)) = (unsafe { engine.as_mut() }, unsafe { settings.as_ref() }) else {
            return fail(LacteaStatus::InvalidArgument, "engine or settings is NULL");
        };
        if let Err(status) = check_finite(&[
            ("beat_sensitivity", f64::from(s.beat_sensitivity)),
            ("easter_egg", f64::from(s.easter_egg)),
            ("preset_duration", s.preset_duration),
            ("soft_cut_duration", s.soft_cut_duration),
            ("hard_cut_duration", s.hard_cut_duration),
            ("hard_cut_sensitivity", f64::from(s.hard_cut_sensitivity)),
            ("preset_duration_rand", s.preset_duration_rand),
        ]) {
            return status;
        }
        if s.preset_duration <= 0.0 {
            return fail(LacteaStatus::InvalidArgument, "preset_duration must be > 0");
        }
        if s.soft_cut_duration < 0.0 {
            return fail(
                LacteaStatus::InvalidArgument,
                "soft_cut_duration must be >= 0",
            );
        }
        e.restore_soft_cut = None; // an explicit setting wins over a running soft cut's override
        let c = &mut e.control;
        c.set_beat_sensitivity(s.beat_sensitivity);
        c.set_aspect_correction(s.aspect_correction);
        c.set_easter_egg(s.easter_egg);
        if c.preset_locked() != s.preset_locked {
            c.set_preset_locked(s.preset_locked);
        }
        c.set_preset_duration(s.preset_duration);
        c.set_soft_cut_duration(s.soft_cut_duration);
        c.set_hard_cut_enabled(s.hard_cut_enabled);
        c.set_hard_cut_duration(s.hard_cut_duration);
        c.set_hard_cut_sensitivity(s.hard_cut_sensitivity);
        e.md3_time_rand = s.preset_duration_rand.max(0.0);
        sync_md3_time_rand(e);
        e.engine.set_preset_duration(s.preset_duration);
        LacteaStatus::Ok
    })
}

/// Did the last rendered frames ask for a preset change (`projectm_preset_switch_requested_event`)?
/// Returns `true` once per request and stores `*is_hard_cut` (beat-driven cut vs display time up;
/// NULL is allowed). A NULL `engine` returns `false` and sets `lactea_last_error`. The host then
/// loads the next preset itself. Requests only happen while a preset
/// loaded through this API is running, the preset is not locked, and (projectM beat hard cuts) hard
/// cuts are enabled. With `LACTEA_COMPAT_MILKDROP3` and a non-zero auto hard cut mode
/// (`LacteaConfig::auto_hard_cut_mode`, `lactea_set_auto_hard_cut_mode`) a beat-driven auto hard
/// cut also raises a request with `*is_hard_cut = true`, independent of the projectM hard-cut
/// settings: load the next preset with a cut. `preset_locked` suppresses it like any other request.
///
/// # Safety
/// `engine` valid; `is_hard_cut` NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_poll_switch_request(
    engine: *mut LacteaEngine,
    is_hard_cut: *mut bool,
) -> bool {
    guard_value(false, || {
        let Some(e) = (unsafe { engine.as_mut() }) else {
            set_error("engine is NULL");
            return false;
        };
        match e.pending_switch.take() {
            Some(r) => {
                if let Some(h) = unsafe { is_hard_cut.as_mut() } {
                    *h = r.hard_cut;
                }
                true
            }
            None => false,
        }
    })
}

/// `projectm_touch`. A documented no-op, exactly like projectM 4.2 (whose touch functions are empty
/// stubs): hosts written against projectM link unchanged and get the same pixels. These symbols
/// (as well as `lactea_pcm_max_samples` and `lactea_version_components`) are part of the stable
/// ABI. `touch_type` is `projectm_touch_type` (0..=8); anything else is
/// `LACTEA_STATUS_INVALID_ARGUMENT`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_touch(
    engine: *mut LacteaEngine,
    x: f32,
    y: f32,
    pressure: i32,
    touch_type: i32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        let Some(kind) = lactea::TouchType::from_i32(touch_type) else {
            return fail(
                LacteaStatus::InvalidArgument,
                format!("touch type {touch_type} is not 0..=8"),
            );
        };
        e.engine.touch(x, y, pressure, kind);
        LacteaStatus::Ok
    })
}

/// `projectm_touch_drag` (no-op, see `lactea_touch`).
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_touch_drag(
    engine: *mut LacteaEngine,
    x: f32,
    y: f32,
    pressure: i32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.touch_drag(x, y, pressure);
        LacteaStatus::Ok
    })
}

/// `projectm_touch_destroy` (no-op, see `lactea_touch`).
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_touch_destroy(
    engine: *mut LacteaEngine,
    x: f32,
    y: f32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.touch_destroy(x, y);
        LacteaStatus::Ok
    })
}

/// `projectm_touch_destroy_all` (no-op, see `lactea_touch`).
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_touch_destroy_all(engine: *mut LacteaEngine) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.touch_destroy_all();
        LacteaStatus::Ok
    })
}

/// Photosensitivity limit: the largest change per second of any colour channel of any pixel of the picture
/// `lactea_render*` writes (full 0..1 range per second; 0.6 keeps flashes of 3 Hz or more within 10 %). It holds
/// across preset changes and soft cuts, sprites included, and the picture fades in from black when the limit is
/// switched on. `0` switches it off (the default). Negative, NaN or infinite values are `InvalidArgument`. Reduces the
/// risk of a reaction; no guarantee.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_flash_limit(
    engine: *mut LacteaEngine,
    limit: f32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if !limit.is_finite() || limit < 0.0 {
            return fail(
                LacteaStatus::InvalidArgument,
                "limit must be finite and >= 0 (0 = off)",
            );
        }
        match e.engine.set_flash_limit((limit > 0.0).then_some(limit)) {
            Ok(()) => LacteaStatus::Ok,
            Err(err) => fail(LacteaStatus::InvalidArgument, err),
        }
    })
}

/// The flash limit in effect (`lactea_set_flash_limit`); `0` when off or `engine` is NULL.
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_flash_limit(engine: *const LacteaEngine) -> f32 {
    guard_value(0.0, || {
        unsafe { engine.as_ref() }
            .and_then(|e| e.engine.config().flash_limit)
            .unwrap_or(0.0)
    })
}

/// Render the feedback chain at `scale` times the render size (clamped to 0.25..=2.0, 1 = default) and upsample to
/// the target. Reallocates like `lactea_resize` (the feedback image is cleared unless
/// `lactea_set_keep_feedback_on_resize` is on). NaN or a size the device cannot allocate is `InvalidArgument`.
/// Stage images (`lactea_read_stage`) have the internal size.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_render_scale(
    engine: *mut LacteaEngine,
    scale: f32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| match e.engine.set_render_scale(scale) {
        Ok(()) => LacteaStatus::Ok,
        Err(err) => fail(LacteaStatus::InvalidArgument, err),
    })
}

/// The render scale in effect (`lactea_set_render_scale`); `1` when `engine` is NULL.
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_render_scale(engine: *const LacteaEngine) -> f32 {
    guard_value(1.0, || {
        unsafe { engine.as_ref() }.map_or(1.0, |e| e.engine.config().render_scale)
    })
}

/// Resample the feedback image on `lactea_resize` / `lactea_set_render_scale` instead of clearing it (default off).
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_keep_feedback_on_resize(
    engine: *mut LacteaEngine,
    keep: bool,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.set_keep_feedback_on_resize(keep);
        LacteaStatus::Ok
    })
}

/// Whether the feedback image survives a resize; `false` when `engine` is NULL.
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_keep_feedback_on_resize(engine: *const LacteaEngine) -> bool {
    guard_value(false, || {
        unsafe { engine.as_ref() }.is_some_and(|e| e.engine.config().keep_feedback_on_resize)
    })
}

/// Keep what `lactea_read_stage` needs of the warped stage (id 2): a full-image copy per frame, off by default.
/// Takes effect on the next rendered frame; until then reading stage 2 fails with `LACTEA_STATUS_GPU`. The other
/// stages are always readable.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_set_capture_stages(
    engine: *mut LacteaEngine,
    capture: bool,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.set_capture_stages(capture);
        LacteaStatus::Ok
    })
}

/// Copy a pipeline stage of the last rendered frame (`projectm_write_debug_image_on_next_frame`,
/// but pull-style: the library writes no files). `stage`: 0 final, 1 main, 2 warped, 3..=5 blur1..3
/// (blur stages hold data only when the preset samples blur). Stores the image size in `*width` /
/// `*height` (each may be NULL) and, when `out` is not NULL, copies `width * height * 4` RGBA8 bytes
/// (row 0 = top) into it; `out_len` must be large enough, so call once with `out = NULL` to size it.
///
/// # Safety
/// `engine` valid; `out` NULL or `out_len` writable bytes; `width`/`height` NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_read_stage(
    engine: *mut LacteaEngine,
    stage: u32,
    out: *mut u8,
    out_len: usize,
    width: *mut u32,
    height: *mut u32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        // The documented ids 0..=5 are the positions in `Stage::ALL` (final, main, warped, blur1..3).
        let Some(&st) = lactea::Stage::ALL.get(stage as usize) else {
            return fail(
                LacteaStatus::InvalidArgument,
                format!("stage {stage} is not 0..=5"),
            );
        };
        let img = match e.engine.debug_image(st) {
            Ok(i) => i,
            Err(err) => return fail(LacteaStatus::Gpu, err),
        };
        if !out.is_null() {
            if out_len < img.rgba.len() {
                return fail(
                    LacteaStatus::InvalidArgument,
                    format!(
                        "output buffer must hold {} bytes (got {out_len})",
                        img.rgba.len()
                    ),
                );
            }
            unsafe { std::slice::from_raw_parts_mut(out, img.rgba.len()) }
                .copy_from_slice(&img.rgba);
        }
        if let Some(w) = unsafe { width.as_mut() } {
            *w = img.width;
        }
        if let Some(h) = unsafe { height.as_mut() } {
            *h = img.height;
        }
        LacteaStatus::Ok
    })
}

/// `projectm_sprite_create`: add a user sprite. `type_name` is the case-insensitive sprite type (`"milkdrop"`) and
/// `code` the text of a MilkDrop `imgNN` section (`img=`, `init_N`, `code_N`; see `lactea::Engine::sprite_create`).
/// The new sprite's id (never 0) is stored in `*out_id`. An unknown type, a sprite limit of 0, unreadable data or
/// code that does not compile is `LACTEA_STATUS_INVALID_ARGUMENT` (the message says which) with `*out_id` = 0. At
/// the limit the oldest sprite is destroyed to make room.
///
/// # Safety
/// `engine` valid; `type_name` and `code` NUL-terminated strings; `out_id` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_create(
    engine: *mut LacteaEngine,
    type_name: *const c_char,
    code: *const c_char,
    out_id: *mut u32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if type_name.is_null() || code.is_null() || out_id.is_null() {
            return fail(
                LacteaStatus::InvalidArgument,
                "type_name, code or out_id is NULL",
            );
        }
        unsafe { out_id.write(0) };
        let Ok(kind) = unsafe { CStr::from_ptr(type_name) }.to_str() else {
            return fail(LacteaStatus::InvalidArgument, "sprite type is not UTF-8");
        };
        let id = e
            .engine
            .sprite_create(kind, unsafe { CStr::from_ptr(code) }.to_bytes());
        if id == 0 {
            return fail(
                LacteaStatus::InvalidArgument,
                "no sprite created: unknown type, sprite limit 0, unreadable data or code that does not compile",
            );
        }
        unsafe { out_id.write(id) };
        LacteaStatus::Ok
    })
}

/// `projectm_sprite_destroy`: unknown ids are ignored.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_destroy(
    engine: *mut LacteaEngine,
    sprite_id: u32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.sprite_destroy(sprite_id);
        LacteaStatus::Ok
    })
}

/// `projectm_sprite_destroy_all`.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_destroy_all(engine: *mut LacteaEngine) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.sprite_destroy_all();
        LacteaStatus::Ok
    })
}

/// `projectm_sprite_get_sprite_count`: the number of live sprites (sprites remove themselves after the frame in which
/// `done` was set); 0 for NULL.
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_count(engine: *const LacteaEngine) -> u32 {
    guard_value(0, || {
        unsafe { engine.as_ref() }.map_or(0, |e| e.engine.sprite_count())
    })
}

/// `projectm_sprite_get_sprite_ids`: the ids of the live sprites, oldest first. Copies at most `capacity` ids into
/// `ids` (which may be NULL when `capacity` is 0) and stores the number of live sprites in `*count` (may be NULL), so
/// a call with `capacity` 0 sizes the list.
///
/// # Safety
/// `engine` valid; `ids` NULL or `capacity` writable `uint32_t`s; `count` NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_get_ids(
    engine: *const LacteaEngine,
    ids: *mut u32,
    capacity: usize,
    count: *mut usize,
) -> LacteaStatus {
    guard(|| {
        let Some(e) = (unsafe { engine.as_ref() }) else {
            return fail(LacteaStatus::InvalidArgument, "engine is NULL");
        };
        if ids.is_null() && capacity > 0 {
            return fail(LacteaStatus::InvalidArgument, "ids is NULL");
        }
        let live = e.engine.sprite_ids();
        let n = live.len().min(capacity);
        if n > 0 {
            unsafe { std::slice::from_raw_parts_mut(ids, n) }.copy_from_slice(&live[..n]);
        }
        if let Some(c) = unsafe { count.as_mut() } {
            *c = live.len();
        }
        LacteaStatus::Ok
    })
}

/// `projectm_sprite_set_max_sprites`: the limit of concurrent sprites (default 16). Lowering it destroys the oldest
/// sprites; 0 makes `lactea_sprite_create` fail.
///
/// # Safety
/// `engine` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_set_max(
    engine: *mut LacteaEngine,
    max_sprites: u32,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        e.engine.set_max_sprites(max_sprites);
        LacteaStatus::Ok
    })
}

/// `projectm_sprite_get_max_sprites` (0 for NULL).
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_get_max(engine: *const LacteaEngine) -> u32 {
    guard_value(0, || {
        unsafe { engine.as_ref() }.map_or(0, |e| e.engine.max_sprites())
    })
}

/// `projectm_sprite_get_var`: the value of an expression variable of a sprite in `*out`; 0 for an unknown sprite or
/// a variable the code never used.
///
/// # Safety
/// `engine` valid; `name` a NUL-terminated string; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_get_var(
    engine: *const LacteaEngine,
    sprite_id: u32,
    name: *const c_char,
    out: *mut f64,
) -> LacteaStatus {
    guard(|| {
        let (Some(e), false, false) = (unsafe { engine.as_ref() }, name.is_null(), out.is_null())
        else {
            return fail(LacteaStatus::InvalidArgument, "engine, name or out is NULL");
        };
        let Ok(name) = unsafe { CStr::from_ptr(name) }.to_str() else {
            return fail(LacteaStatus::InvalidArgument, "variable name is not UTF-8");
        };
        unsafe { out.write(e.engine.sprite_var(sprite_id, name)) };
        LacteaStatus::Ok
    })
}

/// `projectm_sprite_set_var`: set an expression variable of a sprite (registered when new); ignored for an unknown
/// sprite.
///
/// # Safety
/// `engine` valid; `name` a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_sprite_set_var(
    engine: *mut LacteaEngine,
    sprite_id: u32,
    name: *const c_char,
    value: f64,
) -> LacteaStatus {
    with_engine_mut(engine, |e| {
        if name.is_null() {
            return fail(LacteaStatus::InvalidArgument, "name is NULL");
        }
        let Ok(name) = unsafe { CStr::from_ptr(name) }.to_str() else {
            return fail(LacteaStatus::InvalidArgument, "variable name is not UTF-8");
        };
        e.engine.set_sprite_var(sprite_id, name, value);
        LacteaStatus::Ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    pub(super) fn engine() -> Option<*mut LacteaEngine> {
        engine_with(LACTEA_COMPAT_PROJECTM, 0)
    }

    fn engine_with(compat: LacteaCompat, auto_hard_cut_mode: u8) -> Option<*mut LacteaEngine> {
        let instance = wgpu::Instance::default();
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
        let mut cfg = std::mem::MaybeUninit::<LacteaConfig>::uninit();
        let e = unsafe {
            lactea_config_default(cfg.as_mut_ptr());
            let mut cfg = cfg.assume_init();
            (cfg.width, cfg.height, cfg.mesh_x, cfg.mesh_y) = (64, 36, 16, 12);
            (cfg.compat, cfg.auto_hard_cut_mode) = (compat, auto_hard_cut_mode);
            lactea_create(&cfg)
        };
        assert!(!e.is_null());
        Some(e)
    }

    fn default_config() -> LacteaConfig {
        let mut cfg = std::mem::MaybeUninit::<LacteaConfig>::uninit();
        unsafe {
            lactea_config_default(cfg.as_mut_ptr());
            cfg.assume_init()
        }
    }

    #[test]
    fn config_rejects_unknown_compat_values() {
        for bad in [4, -1, i32::MAX, i32::MIN] {
            let cfg = LacteaConfig {
                compat: bad,
                ..default_config()
            };
            assert!(unsafe { engine_config(&cfg) }.is_none(), "{bad}");
            let msg = unsafe { CStr::from_ptr(lactea_last_error()) }.to_string_lossy();
            assert!(msg.contains("compat"), "{msg}");
            assert!(unsafe { lactea_create(&cfg) }.is_null());
        }
        let ok = LacteaConfig {
            compat: LACTEA_COMPAT_AUTO,
            ..default_config()
        };
        assert!(unsafe { engine_config(&ok) }.is_some_and(|c| c.auto_compat));
    }

    #[test]
    fn version_and_pcm_limits() {
        let (mut a, mut b, mut c) = (-1, -1, -1);
        unsafe { lactea_version_components(&mut a, &mut b, &mut c) };
        let v = unsafe { CStr::from_ptr(lactea_version()) }
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(v, format!("{a}.{b}.{c}"));
        unsafe { lactea_version_components(null_mut(), null_mut(), null_mut()) };
        assert_eq!(lactea_pcm_max_samples(), 576);
    }

    #[test]
    fn projectm_parity_calls_round_trip() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            // PCM entry points validate their arguments
            let s16 = [1000i16; 64];
            assert_eq!(
                lactea_push_pcm_i16(e, s16.as_ptr(), 32, 2),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_push_pcm_i16(e, null(), 3, 2),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_push_pcm_i16(e, s16.as_ptr(), 3, 0),
                LacteaStatus::InvalidArgument
            );
            let s8 = [200u8; 32];
            assert_eq!(lactea_push_pcm_u8(e, s8.as_ptr(), 32, 1), LacteaStatus::Ok);
            assert_eq!(
                lactea_push_pcm_u8(null_mut(), s8.as_ptr(), 32, 1),
                LacteaStatus::InvalidArgument
            );

            // parameters
            assert_eq!(lactea_set_fps(e, 35), LacteaStatus::Ok);
            assert_eq!(lactea_get_fps(e), 35);
            assert_eq!(lactea_set_mesh_size(e, 33, 5), LacteaStatus::Ok);
            let (mut w, mut h) = (0, 0);
            lactea_get_mesh_size(e, &mut w, &mut h);
            assert_eq!((w, h), (34, 8));
            assert_eq!(lactea_set_texel_offset(e, 0.5, -0.25), LacteaStatus::Ok);
            let (mut x, mut y) = (0.0, 0.0);
            lactea_get_texel_offset(e, &mut x, &mut y);
            assert_eq!((x, y), (0.5, -0.25));
            assert_eq!(lactea_last_frame_time(e), 0.0);

            // switch settings: projectM's defaults, clamps and the truncated hard-cut getter
            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            assert_eq!(
                lactea_get_switch_settings(e, s.as_mut_ptr()),
                LacteaStatus::Ok
            );
            let mut s = s.assume_init();
            assert_eq!(
                (
                    s.beat_sensitivity,
                    s.aspect_correction,
                    s.easter_egg,
                    s.preset_locked
                ),
                (1.0, true, 1.0, false)
            );
            assert_eq!(
                (
                    s.soft_cut_duration,
                    s.hard_cut_enabled,
                    s.hard_cut_duration,
                    s.hard_cut_sensitivity
                ),
                (3.0, false, 20.0, 2.0)
            );
            s.beat_sensitivity = 9.0;
            s.hard_cut_duration = 12.75;
            s.aspect_correction = false;
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            let mut back = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            assert_eq!(
                lactea_get_switch_settings(e, back.as_mut_ptr()),
                LacteaStatus::Ok
            );
            let back = back.assume_init();
            assert_eq!(
                (
                    back.beat_sensitivity,
                    back.hard_cut_duration,
                    back.aspect_correction
                ),
                (2.0, 12.0, false)
            );
            assert_eq!(
                lactea_get_switch_settings(e, null_mut()),
                LacteaStatus::InvalidArgument
            );

            lactea_destroy(e);
        }
    }

    #[test]
    fn touch_stage_read_and_callbacks() {
        use std::ffi::c_void;
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe extern "C" fn on_fail(name: *const c_char, msg: *const c_char, user: *mut c_void) {
            let log = unsafe { &mut *(user as *mut Vec<(String, String)>) };
            let s = |p| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
            log.push((s(name), s(msg)));
        }
        unsafe extern "C" fn on_request(hard: bool, user: *mut c_void) {
            unsafe { &mut *(user as *mut Vec<bool>) }.push(hard);
        }
        unsafe {
            assert_eq!(lactea_touch(e, 0.5, 0.5, 1, 1), LacteaStatus::Ok);
            assert_eq!(
                lactea_touch(e, 0.5, 0.5, 1, 9),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(lactea_touch_drag(e, 0.4, 0.4, 1), LacteaStatus::Ok);
            assert_eq!(lactea_touch_destroy(e, 0.4, 0.4), LacteaStatus::Ok);
            assert_eq!(lactea_touch_destroy_all(e), LacteaStatus::Ok);
            assert_eq!(
                lactea_touch_destroy_all(null_mut()),
                LacteaStatus::InvalidArgument
            );

            let mut fails: Vec<(String, String)> = Vec::new();
            assert_eq!(
                lactea_set_switch_failed_callback(
                    e,
                    Some(on_fail),
                    &mut fails as *mut _ as *mut c_void
                ),
                LacteaStatus::Ok
            );
            let bad = b"";
            assert_ne!(
                lactea_load_preset(e, bad.as_ptr(), bad.len(), c"broken".as_ptr()),
                LacteaStatus::Ok
            );
            assert_eq!(fails.len(), 1);
            assert_eq!(fails[0].0, "broken");
            assert!(!fails[0].1.is_empty());

            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            let mut s = s.assume_init();
            (s.preset_duration, s.easter_egg) = (1.0, 0.0);
            lactea_set_switch_settings(e, &s);
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            let mut reqs: Vec<bool> = Vec::new();
            assert_eq!(
                lactea_set_switch_requested_callback(
                    e,
                    Some(on_request),
                    &mut reqs as *mut _ as *mut c_void
                ),
                LacteaStatus::Ok
            );
            for frame in 0..90u32 {
                assert_eq!(
                    lactea_render(e, f64::from(frame) / 60.0, frame),
                    LacteaStatus::Ok
                );
            }
            assert_eq!(reqs, vec![false]);
            assert!(lactea_poll_switch_request(e, null_mut()));

            let (mut w, mut h) = (0, 0);
            assert_eq!(
                lactea_read_stage(e, 0, null_mut(), 0, &mut w, &mut h),
                LacteaStatus::Ok
            );
            assert_eq!((w, h), (64, 36));
            let mut buf = vec![0u8; (w * h * 4) as usize];
            assert_eq!(
                lactea_read_stage(e, 1, buf.as_mut_ptr(), buf.len(), null_mut(), null_mut()),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_read_stage(e, 1, buf.as_mut_ptr(), 3, null_mut(), null_mut()),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_read_stage(e, 6, null_mut(), 0, null_mut(), null_mut()),
                LacteaStatus::InvalidArgument
            );
            lactea_destroy(e);
        }
    }

    #[test]
    fn display_time_up_is_polled_once_and_the_idle_preset_renders() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            let mut s = s.assume_init();
            (s.preset_duration, s.easter_egg) = (1.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            let mut hard = true;
            assert!(!lactea_poll_switch_request(e, &mut hard));
            for frame in 0..90u32 {
                assert_eq!(
                    lactea_render(e, f64::from(frame) / 60.0, frame),
                    LacteaStatus::Ok
                );
            }
            // 1 s of display time is up at frame 60: one soft-cut request, then silence
            assert!(lactea_poll_switch_request(e, &mut hard));
            assert!(!hard);
            assert!(!lactea_poll_switch_request(e, null_mut()));
            assert!((lactea_last_frame_time(e) - 89.0 / 60.0).abs() < 1e-12);

            // a locked engine never asks
            s.preset_locked = true;
            lactea_set_switch_settings(e, &s);
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            for frame in 90..300u32 {
                lactea_render(e, f64::from(frame) / 60.0, frame);
            }
            assert!(!lactea_poll_switch_request(e, null_mut()));
            lactea_destroy(e);
        }
    }

    #[derive(Default)]
    struct Seen {
        requested: Vec<bool>,
        failed: Vec<(String, String)>,
    }

    unsafe extern "C" fn on_requested(is_hard_cut: bool, user: *mut c_void) {
        unsafe { &mut *user.cast::<Seen>() }
            .requested
            .push(is_hard_cut);
    }

    unsafe extern "C" fn on_failed(name: *const c_char, message: *const c_char, user: *mut c_void) {
        let (n, m) = unsafe { (CStr::from_ptr(name), CStr::from_ptr(message)) };
        unsafe { &mut *user.cast::<Seen>() }.failed.push((
            n.to_string_lossy().into_owned(),
            m.to_string_lossy().into_owned(),
        ));
    }

    #[test]
    fn soft_cut_load_validates_blends_and_gives_the_setting_back() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let milk = lactea::IDLE_PRESET.as_bytes();
        let name = c"soft".as_ptr();
        unsafe {
            for bad in [-1.0, f64::NAN, f64::INFINITY] {
                assert_eq!(
                    lactea_load_preset_ex(e, milk.as_ptr(), milk.len(), name, bad),
                    LacteaStatus::InvalidArgument
                );
            }
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            for frame in 0..30u32 {
                lactea_render(e, f64::from(frame) / 60.0, frame);
            }
            // 1.5 s soft cut starting at t = 29/60 s, while the setting stays at projectM's 3 s
            assert_eq!(
                lactea_load_preset_ex(e, milk.as_ptr(), milk.len(), name, 1.5),
                LacteaStatus::Ok
            );
            assert!(
                (*e).engine
                    .transition_info()
                    .is_some_and(|t| t.duration == 1.5)
            );
            assert!((*e).control.is_smoothing());
            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            assert_eq!(s.assume_init().soft_cut_duration, 3.0);
            // half way through: still blending
            for frame in 30..90u32 {
                lactea_render(e, f64::from(frame) / 60.0, frame);
            }
            assert!((*e).control.is_smoothing());
            assert!((*e).engine.transition_info().is_some());
            // the blend is over after 1.5 s: the engine drops it, the control restores its setting
            for frame in 90..150u32 {
                lactea_render(e, f64::from(frame) / 60.0, frame);
            }
            assert!(!(*e).control.is_smoothing());
            assert!((*e).engine.transition_info().is_none());
            assert_eq!((*e).control.soft_cut_duration(), 3.0);
            assert!((*e).restore_soft_cut.is_none());
            // a zero duration is a hard cut
            assert_eq!(
                lactea_load_preset_ex(e, milk.as_ptr(), milk.len(), name, 0.0),
                LacteaStatus::Ok
            );
            assert!((*e).engine.transition_info().is_none());
            lactea_destroy(e);
        }
    }

    #[test]
    fn switch_callbacks_fire_for_requests_and_failed_loads() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut seen = Seen::default();
        let user = (&raw mut seen).cast::<c_void>();
        unsafe {
            assert_eq!(
                lactea_set_switch_requested_callback(e, Some(on_requested), user),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_set_switch_failed_callback(e, Some(on_failed), user),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_set_switch_failed_callback(null_mut(), None, null_mut()),
                LacteaStatus::InvalidArgument
            );

            // a load that does not parse: status, last error and callback agree; the old preset stays
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            let junk = b"";
            let status = lactea_load_preset(e, junk.as_ptr(), junk.len(), c"broken".as_ptr());
            assert_eq!(status, LacteaStatus::Preset);
            assert_eq!(seen.failed.len(), 1);
            assert_eq!(seen.failed[0].0, "broken");
            assert_eq!(
                seen.failed[0].1,
                CStr::from_ptr(lactea_last_error()).to_str().unwrap()
            );
            assert!(!seen.failed[0].1.is_empty());
            assert_eq!(
                lactea_load_preset_ex(e, junk.as_ptr(), junk.len(), c"soft broken".as_ptr(), 2.0),
                LacteaStatus::Preset
            );
            assert_eq!(seen.failed.len(), 2);
            assert!(
                !(*e).control.is_smoothing(),
                "a failed soft load must not start smoothing"
            );

            // display time up: the callback fires once, the poll still reports it
            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            let mut s = s.assume_init();
            (s.preset_duration, s.easter_egg) = (1.0, 0.0);
            lactea_set_switch_settings(e, &s);
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            for frame in 0..90u32 {
                lactea_render(e, f64::from(frame) / 60.0, frame);
            }
            assert_eq!(seen.requested, vec![false]);
            assert!(lactea_poll_switch_request(e, null_mut()));

            // removing the callbacks silences them
            lactea_set_switch_requested_callback(e, None, null_mut());
            lactea_set_switch_failed_callback(e, None, null_mut());
            lactea_load_preset(e, junk.as_ptr(), junk.len(), null());
            assert_eq!(seen.failed.len(), 2);
            lactea_destroy(e);
        }
    }

    /// `lactea_get_auto_hard_cut_mode`, which must succeed.
    unsafe fn auto_mode(e: *const LacteaEngine) -> u8 {
        let mut m = 255u8;
        assert_eq!(
            unsafe { lactea_get_auto_hard_cut_mode(e, &mut m) },
            LacteaStatus::Ok
        );
        m
    }

    /// The engine's switch settings.
    unsafe fn switch_settings(e: *const LacteaEngine) -> LacteaSwitchSettings {
        let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
        assert_eq!(
            unsafe { lactea_get_switch_settings(e, s.as_mut_ptr()) },
            LacteaStatus::Ok
        );
        unsafe { s.assume_init() }
    }

    /// Silence the display timer (a huge display time, no easter egg) so only auto cuts can ask.
    unsafe fn quiet_timer(e: *mut LacteaEngine) -> LacteaSwitchSettings {
        let mut s = unsafe { switch_settings(e) };
        (s.preset_duration, s.easter_egg) = (1.0e6, 0.0);
        assert_eq!(
            unsafe { lactea_set_switch_settings(e, &s) },
            LacteaStatus::Ok
        );
        s
    }

    /// A v100 preset whose per-frame code pins `bass` to 2 (a loud beat for the auto hard cut).
    const BASS2: &[u8] = b"MILKDROP_PRESET_VERSION=100\nper_frame_1=bass=2;\n";

    #[test]
    fn auto_hard_cut_mode_config_setter_and_getter() {
        // the config field needs no GPU: default 0, and it reaches the engine config
        let mut cfg = std::mem::MaybeUninit::<LacteaConfig>::uninit();
        let mut cfg = unsafe {
            lactea_config_default(cfg.as_mut_ptr());
            cfg.assume_init()
        };
        assert_eq!(cfg.auto_hard_cut_mode, 0);
        cfg.auto_hard_cut_mode = 5;
        let ec = unsafe { engine_config(&cfg) }.unwrap();
        assert_eq!(ec.auto_hard_cut_mode, 5);
        assert_eq!(
            unsafe { lactea_get_auto_hard_cut_mode(null(), &mut 0u8) },
            LacteaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { lactea_set_auto_hard_cut_mode(null_mut(), 1) },
            LacteaStatus::InvalidArgument
        );

        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            assert_eq!(auto_mode(e), 0);
            assert_eq!(lactea_set_auto_hard_cut_mode(e, 3), LacteaStatus::Ok);
            assert_eq!(auto_mode(e), 3);
            // more than 7 clamps to 7 (MD3 has 7 modes)
            assert_eq!(lactea_set_auto_hard_cut_mode(e, 200), LacteaStatus::Ok);
            assert_eq!(auto_mode(e), 7);
            assert_eq!(lactea_set_auto_hard_cut_mode(e, 0), LacteaStatus::Ok);
            assert_eq!(auto_mode(e), 0);
            assert_eq!(
                lactea_get_auto_hard_cut_mode(e, null_mut()),
                LacteaStatus::InvalidArgument
            );
            lactea_destroy(e);
        }

        // the setting is stored under every compat; the config value is clamped too
        for compat in [LACTEA_COMPAT_PROJECTM, LACTEA_COMPAT_MILKDROP3] {
            let Some(e) = engine_with(compat, 9) else {
                return;
            };
            unsafe {
                assert_eq!(auto_mode(e), 7, "{compat:?}");
                lactea_destroy(e);
            }
        }
    }

    #[test]
    fn md3_auto_hard_cut_raises_a_hard_cut_request_only_under_milkdrop_3() {
        let Some(e) = engine_with(LACTEA_COMPAT_MILKDROP3, 6) else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut seen = Seen::default();
        let user = (&raw mut seen).cast::<c_void>();
        unsafe {
            let mut s = quiet_timer(e);
            assert_eq!(
                lactea_set_switch_requested_callback(e, Some(on_requested), user),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_load_preset(e, BASS2.as_ptr(), BASS2.len(), c"loud".as_ptr()),
                LacteaStatus::Ok
            );
            let mut hard = false;
            // frame 0 reads no levels yet: the per-frame code of this frame sets them for the next
            assert_eq!(lactea_render(e, 0.0, 0), LacteaStatus::Ok);
            assert!(!lactea_poll_switch_request(e, &mut hard));
            assert!(seen.requested.is_empty());
            // frame 1 sees bass = 2: mode 6 asks for an instant change, a normal hard-cut request
            assert_eq!(lactea_render(e, 1.0 / 60.0, 1), LacteaStatus::Ok);
            assert!(lactea_poll_switch_request(e, &mut hard));
            assert!(hard);
            assert_eq!(seen.requested, vec![true]);
            // polled once: the request is gone until the next cut
            assert!(!lactea_poll_switch_request(e, null_mut()));

            // a locked preset ignores auto cuts
            s.preset_locked = true;
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            for frame in 2..12u32 {
                lactea_render(e, f64::from(frame) / 60.0, frame);
            }
            assert!(!lactea_poll_switch_request(e, null_mut()));
            assert_eq!(seen.requested.len(), 1);

            // unlocked again, the next loud frame asks (the lock was what held it back)
            s.preset_locked = false;
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            lactea_render(e, 12.0 / 60.0, 12);
            assert!(lactea_poll_switch_request(e, &mut hard));
            assert!(hard);
            assert_eq!(seen.requested, vec![true, true]);

            // mode 0 switches it off
            assert_eq!(lactea_set_auto_hard_cut_mode(e, 0), LacteaStatus::Ok);
            for frame in 13..20u32 {
                lactea_render(e, f64::from(frame) / 60.0, frame);
            }
            assert!(!lactea_poll_switch_request(e, null_mut()));
            assert_eq!(seen.requested.len(), 2);
            lactea_destroy(e);
        }
    }

    #[test]
    fn auto_hard_cut_mode_is_inert_under_projectm() {
        let Some(e) = engine_with(LACTEA_COMPAT_PROJECTM, 6) else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut seen = Seen::default();
        let user = (&raw mut seen).cast::<c_void>();
        unsafe {
            quiet_timer(e);
            assert_eq!(
                lactea_set_switch_requested_callback(e, Some(on_requested), user),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_load_preset(e, BASS2.as_ptr(), BASS2.len(), c"loud".as_ptr()),
                LacteaStatus::Ok
            );
            for frame in 0..12u32 {
                assert_eq!(
                    lactea_render(e, f64::from(frame) / 60.0, frame),
                    LacteaStatus::Ok
                );
            }
            // the mode is stored but never acts
            assert_eq!(auto_mode(e), 6);
            assert!(!lactea_poll_switch_request(e, null_mut()));
            assert!(seen.requested.is_empty());
            lactea_destroy(e);
        }
    }

    #[test]
    fn preset_duration_rand_is_stored_and_reaches_the_control_only_under_milkdrop_3() {
        for (compat, md3) in [
            (LACTEA_COMPAT_PROJECTM, false),
            (LACTEA_COMPAT_MILKDROP2, false),
            (LACTEA_COMPAT_MILKDROP3, true),
        ] {
            let Some(e) = engine_with(compat, 0) else {
                eprintln!("skipping: no wgpu adapter");
                return;
            };
            unsafe {
                // MD3's default TimeBetweenPresetsRand under every compat; only MD3 feeds the control
                let mut s = switch_settings(e);
                assert_eq!(s.preset_duration_rand, 10.0, "{compat:?}");
                assert_eq!(
                    (*e).control.md3_time_rand(),
                    md3.then_some(10.0),
                    "{compat:?}"
                );
                s.preset_duration_rand = 2.5;
                assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
                assert_eq!(switch_settings(e).preset_duration_rand, 2.5);
                assert_eq!((*e).control.md3_time_rand(), md3.then_some(2.5));
                // negative counts as 0
                s.preset_duration_rand = -4.0;
                assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
                assert_eq!(switch_settings(e).preset_duration_rand, 0.0);
                assert_eq!((*e).control.md3_time_rand(), md3.then_some(0.0));
                lactea_destroy(e);
            }
        }
    }

    #[test]
    fn auto_compat_follows_the_loaded_preset() {
        let Some(e) = engine_with(LACTEA_COMPAT_AUTO, 0) else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let plain = b"[preset00]\nfDecay=0.9\nper_frame_1=zoom=1.01;\n";
        let md3 = b"[preset00]\nMILKDROP_PRESET_VERSION=300\nfDecay=0.9\nper_frame_1=q40=1;\n\
                    [SPRITE1_BEGIN]\nSpriteName=x\n[SPRITE1_END]\n";
        let compat = |e: *mut LacteaEngine| {
            let mut out = LACTEA_COMPAT_AUTO;
            assert_eq!(unsafe { lactea_get_compat(e, &mut out) }, LacteaStatus::Ok);
            out
        };
        unsafe {
            assert_eq!(compat(e), LACTEA_COMPAT_PROJECTM);
            assert_eq!(
                lactea_load_preset(e, plain.as_ptr(), plain.len(), c"plain".as_ptr()),
                LacteaStatus::Ok
            );
            assert_eq!(compat(e), LACTEA_COMPAT_PROJECTM);
            assert_eq!((*e).control.md3_time_rand(), None);
            assert_eq!(
                lactea_load_preset(e, md3.as_ptr(), md3.len(), c"md3".as_ptr()),
                LacteaStatus::Ok
            );
            assert_eq!(compat(e), LACTEA_COMPAT_MILKDROP3);
            assert_eq!((*e).control.md3_time_rand(), Some(10.0));
            assert_eq!(
                lactea_load_preset(e, plain.as_ptr(), plain.len(), c"plain".as_ptr()),
                LacteaStatus::Ok
            );
            assert_eq!(compat(e), LACTEA_COMPAT_PROJECTM);
            assert_eq!((*e).control.md3_time_rand(), None);
            assert_eq!(
                lactea_get_compat(e, null_mut()),
                LacteaStatus::InvalidArgument
            );
            lactea_destroy(e);
        }
    }

    /// `lactea_render_to_buffer` reports a request exactly like `lactea_render` does.
    #[test]
    fn render_to_buffer_fires_the_switch_requested_callback() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut seen = Seen::default();
        let user = (&raw mut seen).cast::<c_void>();
        unsafe {
            let mut s = switch_settings(e);
            (s.preset_duration, s.easter_egg) = (1.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(
                lactea_set_switch_requested_callback(e, Some(on_requested), user),
                LacteaStatus::Ok
            );
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            let mut pixels = vec![0u8; 64 * 36 * 4];
            for frame in 0..90u32 {
                assert_eq!(
                    lactea_render_to_buffer(
                        e,
                        f64::from(frame) / 60.0,
                        frame,
                        pixels.as_mut_ptr(),
                        pixels.len()
                    ),
                    LacteaStatus::Ok
                );
            }
            // 1 s of display time is up at frame 60: one soft-cut request, also kept for polling
            assert_eq!(seen.requested, vec![false]);
            assert!(lactea_poll_switch_request(e, null_mut()));
            lactea_destroy(e);
        }
    }

    /// State shared with the re-entrant callbacks below.
    struct Reentrant {
        engine: *mut LacteaEngine,
        requests: u32,
        failures: u32,
        /// Callbacks running at this moment, and the most there ever were at once.
        inside: u32,
        max_inside: u32,
        nested_load: Option<LacteaStatus>,
        nested_width: u32,
        /// The message the first failure callback was given.
        outer_message: String,
        destroy: bool,
    }

    impl Reentrant {
        fn new(engine: *mut LacteaEngine) -> Self {
            Self {
                engine,
                requests: 0,
                failures: 0,
                inside: 0,
                max_inside: 0,
                nested_load: None,
                nested_width: 0,
                outer_message: String::new(),
                destroy: false,
            }
        }
    }

    // an empty file is not a preset (code that does not compile only drops that part)
    const BROKEN: &[u8] = b"";

    /// "Pick the next preset": loads from inside the callback, on the handle that fired it.
    unsafe extern "C" fn reenter_on_requested(_hard: bool, user: *mut c_void) {
        let r = unsafe { &mut *user.cast::<Reentrant>() };
        r.requests += 1;
        if r.destroy {
            unsafe { lactea_destroy(r.engine) };
            return;
        }
        let milk = lactea::IDLE_PRESET.as_bytes();
        r.nested_load = Some(unsafe {
            lactea_load_preset_ex(r.engine, milk.as_ptr(), milk.len(), c"next".as_ptr(), 0.0)
        });
        r.nested_width = unsafe { lactea_width(r.engine) };
    }

    /// Fails another load from inside the failure callback (once more than the outer call).
    unsafe extern "C" fn reenter_on_failed(
        _: *const c_char,
        message: *const c_char,
        user: *mut c_void,
    ) {
        let r = unsafe { &mut *user.cast::<Reentrant>() };
        r.failures += 1;
        if r.failures == 1 {
            r.outer_message = unsafe { CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned();
        }
        r.inside += 1;
        r.max_inside = r.max_inside.max(r.inside);
        if r.failures == 1 {
            r.nested_load = Some(unsafe {
                lactea_load_preset(r.engine, BROKEN.as_ptr(), BROKEN.len(), c"nested".as_ptr())
            });
        }
        r.inside -= 1;
    }

    #[test]
    fn callbacks_may_call_back_into_the_same_handle() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut r = Reentrant::new(e);
        let user = (&raw mut r).cast::<c_void>();
        unsafe {
            let mut s = switch_settings(e);
            (s.preset_duration, s.easter_egg) = (1.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(
                lactea_set_switch_requested_callback(e, Some(reenter_on_requested), user),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_set_switch_failed_callback(e, Some(reenter_on_failed), user),
                LacteaStatus::Ok
            );
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            for frame in 0..90u32 {
                assert_eq!(
                    lactea_render(e, f64::from(frame) / 60.0, frame),
                    LacteaStatus::Ok
                );
            }
            // The request at frame 60 loaded a preset from inside the callback; that load restarted
            // the display timer and consumed the pending request, so nothing asks again.
            assert_eq!((r.requests, r.nested_load), (1, Some(LacteaStatus::Ok)));
            assert_eq!(r.nested_width, 64);
            assert!(!lactea_poll_switch_request(e, null_mut()));

            // A failed load whose callback fails another one: both are reported, one at a time
            // (the nested failure waits for the outer callback to return), and the outer call keeps
            // its own status and message.
            let status = lactea_load_preset(e, BROKEN.as_ptr(), BROKEN.len(), c"outer".as_ptr());
            assert_eq!(status, LacteaStatus::Preset);
            assert_eq!(r.failures, 2);
            assert_eq!(r.max_inside, 1);
            assert_eq!(r.nested_load, Some(LacteaStatus::Preset));
            assert!(!r.outer_message.is_empty());
            assert_eq!(
                CStr::from_ptr(lactea_last_error()).to_string_lossy(),
                r.outer_message,
                "the nested load's error must not leak into the outer call's"
            );
            lactea_destroy(e);
        }
    }

    #[test]
    fn destroying_the_engine_from_a_callback_waits_for_the_call_to_return() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut r = Reentrant::new(e);
        r.destroy = true;
        let user = (&raw mut r).cast::<c_void>();
        unsafe {
            let mut s = switch_settings(e);
            (s.preset_duration, s.easter_egg) = (1.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(
                lactea_set_switch_requested_callback(e, Some(reenter_on_requested), user),
                LacteaStatus::Ok
            );
            assert_eq!(lactea_load_idle_preset(e), LacteaStatus::Ok);
            for frame in 0..61u32 {
                // frame 60 raises the request; the engine is freed when that call returns
                assert_eq!(
                    lactea_render(e, f64::from(frame) / 60.0, frame),
                    LacteaStatus::Ok
                );
            }
            assert_eq!(r.requests, 1);
        }
    }

    #[test]
    fn render_size_is_checked_against_the_device_limit() {
        assert!(check_dimensions(8192, 8192, 8192).is_ok());
        assert!(check_dimensions(1, 1, 8192).is_ok());
        let too_wide = check_dimensions(8193, 100, 8192).unwrap_err();
        assert!(
            too_wide.contains("8193x100") && too_wide.contains("8192"),
            "{too_wide}"
        );
        assert!(check_dimensions(100, 8193, 8192).is_err());
        // a device that allows more than LACTEA_MAX_DIMENSION is still capped by it
        assert!(check_dimensions(16384, 16384, 32768).is_ok());
        assert!(check_dimensions(16385, 1, 32768).is_err());
        assert!(check_dimensions(0, 10, 8192).is_err());
        assert!(check_dimensions(10, 0, 8192).is_err());

        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            // within LACTEA_MAX_DIMENSION but beyond the device's default texture limit
            assert_eq!(
                lactea_resize(e, 16384, 16384),
                LacteaStatus::InvalidArgument
            );
            let msg = CStr::from_ptr(lactea_last_error()).to_string_lossy();
            assert!(
                msg.contains("16384x16384") && msg.contains("device limit"),
                "{msg}"
            );
            assert_eq!((lactea_width(e), lactea_height(e)), (64, 36));
            assert_eq!(lactea_resize(e, 32, 18), LacteaStatus::Ok);
            lactea_destroy(e);

            let mut cfg = std::mem::MaybeUninit::<LacteaConfig>::uninit();
            lactea_config_default(cfg.as_mut_ptr());
            let mut cfg = cfg.assume_init();
            cfg.width = 16384;
            assert!(lactea_create(&cfg).is_null());
            let msg = CStr::from_ptr(lactea_last_error()).to_string_lossy();
            assert!(msg.contains("device limit"), "{msg}");
        }
    }

    #[test]
    fn a_non_finite_render_time_is_an_invalid_argument() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut out = vec![0u8; 64 * 36 * 4];
        unsafe {
            for time in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(lactea_render(e, time, 0), LacteaStatus::InvalidArgument);
                assert_eq!(
                    lactea_render_to_buffer(e, time, 0, out.as_mut_ptr(), out.len()),
                    LacteaStatus::InvalidArgument
                );
            }
            let msg = CStr::from_ptr(lactea_last_error()).to_string_lossy();
            assert!(msg.contains("time must be finite"), "{msg}");
            assert_eq!(lactea_render(e, 0.0, 0), LacteaStatus::Ok);
            lactea_destroy(e);
        }
    }

    /// The non-blocking path hands out the same pixels as the blocking one, never a frame of an old
    /// size, and leaves the blocking path working when its frames are not collected.
    #[test]
    fn async_read_back_matches_the_blocking_one() {
        let (Some(sync), Some(asynch)) = (engine(), engine()) else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        // 50 px rows are not a multiple of the 256-byte copy alignment: the rows get unpadded.
        let (w, h) = (50usize, 30usize);
        let mut expected = vec![0u8; w * h * 4];
        let mut got = vec![0u8; w * h * 4];
        let mut written = false;
        unsafe {
            assert_eq!(lactea_resize(sync, w as u32, h as u32), LacteaStatus::Ok);
            assert_eq!(lactea_resize(asynch, w as u32, h as u32), LacteaStatus::Ok);
            for frame in 0..8u32 {
                let time = f64::from(frame) / 60.0;
                assert_eq!(
                    lactea_render_to_buffer(
                        sync,
                        time,
                        frame,
                        expected.as_mut_ptr(),
                        expected.len()
                    ),
                    LacteaStatus::Ok
                );
                assert_eq!(lactea_render_async(asynch, time, frame), LacteaStatus::Ok);
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                assert_eq!(
                    lactea_read_frame(asynch, got.as_mut_ptr(), got.len(), &mut written),
                    LacteaStatus::Ok
                );
                // The newest finished frame: once the GPU is idle, the last one rendered.
                if written && got == expected {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "the last frame never arrived"
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            // Handed out once.
            assert_eq!(
                lactea_read_frame(asynch, got.as_mut_ptr(), got.len(), &mut written),
                LacteaStatus::Ok
            );
            assert!(!written);

            // Queued frames of the old size are not returned after a resize.
            assert_eq!(lactea_render_async(asynch, 1.0, 60), LacteaStatus::Ok);
            assert_eq!(lactea_resize(asynch, 40, 20), LacteaStatus::Ok);
            let mut small = vec![0u8; 40 * 20 * 4];
            assert_eq!(
                lactea_read_frame(asynch, small.as_mut_ptr(), small.len(), &mut written),
                LacteaStatus::Ok
            );
            assert!(!written);

            // Uncollected frames do not starve the blocking path.
            for frame in 0..6u32 {
                assert_eq!(lactea_render_async(asynch, 2.0, frame), LacteaStatus::Ok);
            }
            assert_eq!(
                lactea_render_to_buffer(asynch, 2.1, 7, small.as_mut_ptr(), small.len()),
                LacteaStatus::Ok
            );
            lactea_destroy(sync);
            lactea_destroy(asynch);
        }
    }

    #[test]
    fn slice_lengths_beyond_isize_max_are_rejected() {
        assert!(fits_isize::<u8>(isize::MAX as usize));
        assert!(!fits_isize::<u8>(isize::MAX as usize + 1));
        assert!(fits_isize::<i16>(isize::MAX as usize / 2));
        assert!(!fits_isize::<i16>(isize::MAX as usize / 2 + 1));
        assert!(!fits_isize::<f32>(usize::MAX));

        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        // Nothing is read: the checks fire before any slice is built, so a dangling pointer is fine.
        let dangling = std::ptr::NonNull::<u8>::dangling().as_ptr();
        let huge = isize::MAX as usize / 2 + 1;
        unsafe {
            assert_eq!(
                lactea_push_pcm_i16(e, dangling.cast(), huge, 1),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_push_pcm_u8(e, dangling, isize::MAX as usize + 1, 1),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_push_pcm_f32(e, dangling.cast(), huge, 1),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_load_preset_ex(e, dangling, isize::MAX as usize + 1, null(), 0.0),
                LacteaStatus::InvalidArgument
            );
            lactea_destroy(e);
        }
    }

    #[test]
    fn non_finite_floats_are_rejected_by_the_setters() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(
                    lactea_set_volume_sensitivity(e, bad),
                    LacteaStatus::InvalidArgument
                );
                assert_eq!(
                    lactea_set_mouse(e, bad, 0.5, true, false),
                    LacteaStatus::InvalidArgument
                );
                assert_eq!(
                    lactea_set_mouse(e, 0.5, bad, true, false),
                    LacteaStatus::InvalidArgument
                );
                // the position is ignored while the cursor is outside
                assert_eq!(
                    lactea_set_mouse(e, bad, bad, false, false),
                    LacteaStatus::Ok
                );

                let before = switch_settings(e);
                let mut s = before;
                s.beat_sensitivity = bad;
                assert_eq!(
                    lactea_set_switch_settings(e, &s),
                    LacteaStatus::InvalidArgument
                );
                s = before;
                s.hard_cut_sensitivity = bad;
                s.preset_duration = 7.0;
                assert_eq!(
                    lactea_set_switch_settings(e, &s),
                    LacteaStatus::InvalidArgument
                );
                // nothing of the rejected write was applied
                assert_eq!(switch_settings(e).preset_duration, before.preset_duration);
            }
            let mut s = switch_settings(e);
            s.soft_cut_duration = f64::NAN;
            assert_eq!(
                lactea_set_switch_settings(e, &s),
                LacteaStatus::InvalidArgument
            );
            let msg = CStr::from_ptr(lactea_last_error()).to_string_lossy();
            assert!(msg.contains("soft_cut_duration"), "{msg}");
            assert_eq!(lactea_set_volume_sensitivity(e, 1.5), LacteaStatus::Ok);
            lactea_destroy(e);
        }
    }

    #[test]
    fn beatdrop_inputs_validate_their_arguments() {
        unsafe {
            assert_eq!(
                lactea_set_ctrl_keys(null_mut(), true, false, false, false),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_set_date_time(null_mut(), 2026, 10, 13, 2, 12, 0, 0, 0),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_get_monitor(null(), &mut 0.0),
                LacteaStatus::InvalidArgument
            );
        }
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            assert_eq!(
                lactea_set_ctrl_keys(e, true, false, true, false),
                LacteaStatus::Ok
            );
            assert_eq!(
                lactea_set_date_time(e, 2026, 10, 13, 2, 23, 59, 58, 250),
                LacteaStatus::Ok
            );
            // every field is range-checked
            for (month, day, weekday, hour, minute, second, ms) in [
                (0, 13, 2, 0, 0, 0, 0),
                (13, 13, 2, 0, 0, 0, 0),
                (10, 0, 2, 0, 0, 0, 0),
                (10, 32, 2, 0, 0, 0, 0),
                (10, 13, 0, 0, 0, 0, 0),
                (10, 13, 8, 0, 0, 0, 0),
                (10, 13, 2, 24, 0, 0, 0),
                (10, 13, 2, 0, 60, 0, 0),
                (10, 13, 2, 0, 0, 60, 0),
                (10, 13, 2, 0, 0, 0, 1000),
            ] {
                assert_eq!(
                    lactea_set_date_time(e, 2026, month, day, weekday, hour, minute, second, ms),
                    LacteaStatus::InvalidArgument,
                    "{month}-{day} {weekday} {hour}:{minute}:{second}.{ms}"
                );
            }
            assert_eq!(lactea_clear_date_time(e), LacteaStatus::Ok);
            let mut monitor = 1.0;
            assert_eq!(lactea_get_monitor(e, &mut monitor), LacteaStatus::Ok);
            assert_eq!(monitor, 0.0, "no preset loaded");
            assert_eq!(
                lactea_get_monitor(e, null_mut()),
                LacteaStatus::InvalidArgument
            );
            lactea_destroy(e);
        }
    }

    #[test]
    fn polling_a_null_engine_sets_an_error() {
        unsafe {
            set_error("stale");
            assert!(!lactea_poll_switch_request(null_mut(), null_mut()));
            assert_eq!(
                CStr::from_ptr(lactea_last_error()).to_str().unwrap(),
                "engine is NULL"
            );
        }
    }

    #[test]
    fn sprites_round_trip_through_the_c_api() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            let kind = c"MilkDrop";
            let code = c"img=none\ncode_1=a=1;";
            let mut id = 99;
            assert_eq!(lactea_sprite_get_max(e), 16);
            assert_eq!(
                lactea_sprite_create(e, kind.as_ptr(), code.as_ptr(), &mut id),
                LacteaStatus::Ok
            );
            assert_eq!(id, 1);
            let mut second = 0;
            lactea_sprite_create(e, kind.as_ptr(), code.as_ptr(), &mut second);
            assert_eq!((second, lactea_sprite_count(e)), (2, 2));

            // a size query, then a short buffer: the count is the total either way
            let mut count = 0usize;
            assert_eq!(
                lactea_sprite_get_ids(e, null_mut(), 0, &mut count),
                LacteaStatus::Ok
            );
            assert_eq!(count, 2);
            let mut ids = [0u32; 1];
            lactea_sprite_get_ids(e, ids.as_mut_ptr(), 1, &mut count);
            assert_eq!((ids, count), ([1], 2));

            let mut v = -1.0;
            let name = c"zork";
            assert_eq!(
                lactea_sprite_get_var(e, id, name.as_ptr(), &mut v),
                LacteaStatus::Ok
            );
            assert_eq!(v, 0.0);
            lactea_sprite_set_var(e, id, name.as_ptr(), 2.5);
            lactea_sprite_get_var(e, id, name.as_ptr(), &mut v);
            assert_eq!(v, 2.5);

            // a failed create reports why and stores 0
            let mut bad = 7;
            let broken = c"img=none\ncode_1=a = (;";
            assert_eq!(
                lactea_sprite_create(e, kind.as_ptr(), broken.as_ptr(), &mut bad),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(bad, 0);
            assert!(
                CStr::from_ptr(lactea_last_error())
                    .to_string_lossy()
                    .contains("no sprite created")
            );
            assert_eq!(
                lactea_sprite_create(e, kind.as_ptr(), code.as_ptr(), null_mut()),
                LacteaStatus::InvalidArgument
            );

            // lowering the limit drops the oldest
            lactea_sprite_set_max(e, 1);
            assert_eq!(lactea_sprite_get_max(e), 1);
            lactea_sprite_get_ids(e, ids.as_mut_ptr(), 1, &mut count);
            assert_eq!((ids, count), ([2], 1));
            lactea_sprite_destroy(e, 42);
            assert_eq!(lactea_sprite_count(e), 1);
            lactea_sprite_destroy_all(e);
            assert_eq!(lactea_sprite_count(e), 0);
            lactea_destroy(e);
        }
    }
    #[test]
    fn config_rejects_a_preset_duration_that_is_not_positive_and_finite() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cfg = LacteaConfig {
                preset_duration: bad,
                ..default_config()
            };
            assert!(unsafe { engine_config(&cfg) }.is_none(), "{bad}");
            let msg = unsafe { CStr::from_ptr(lactea_last_error()) }.to_string_lossy();
            assert!(msg.contains("preset_duration"), "{msg}");
            assert!(unsafe { lactea_create(&cfg) }.is_null());
        }
        let ok = LacteaConfig {
            preset_duration: 0.001,
            ..default_config()
        };
        assert!(unsafe { engine_config(&ok) }.is_some_and(|c| c.preset_duration == 0.001));
    }

    #[test]
    fn switch_settings_and_texel_offset_are_range_checked() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            let before = switch_settings(e);
            for (preset, soft, field) in [
                (0.0, 3.0, "preset_duration"),
                (-1.0, 3.0, "preset_duration"),
                (10.0, -0.5, "soft_cut_duration"),
                (10.0, f64::NEG_INFINITY, "soft_cut_duration"),
            ] {
                let mut s = before;
                (s.preset_duration, s.soft_cut_duration) = (preset, soft);
                s.hard_cut_duration = 99.0;
                assert_eq!(
                    lactea_set_switch_settings(e, &s),
                    LacteaStatus::InvalidArgument,
                    "{preset} {soft}"
                );
                let msg = CStr::from_ptr(lactea_last_error()).to_string_lossy();
                assert!(msg.contains(field), "{msg}");
                // nothing of the rejected write was applied
                let now = switch_settings(e);
                assert_eq!(now.preset_duration, before.preset_duration);
                assert_eq!(now.soft_cut_duration, before.soft_cut_duration);
                assert_eq!(now.hard_cut_duration, before.hard_cut_duration);
            }
            // the boundaries that are valid: no soft cut at all, a tiny display time
            let mut s = before;
            (s.preset_duration, s.soft_cut_duration) = (0.001, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(switch_settings(e).soft_cut_duration, 0.0);

            assert_eq!(lactea_set_texel_offset(e, 0.25, -0.5), LacteaStatus::Ok);
            for (x, y) in [
                (f32::NAN, 0.0),
                (0.0, f32::INFINITY),
                (f32::NEG_INFINITY, 0.0),
            ] {
                assert_eq!(
                    lactea_set_texel_offset(e, x, y),
                    LacteaStatus::InvalidArgument
                );
            }
            let (mut x, mut y) = (0.0, 0.0);
            lactea_get_texel_offset(e, &mut x, &mut y);
            assert_eq!((x, y), (0.25, -0.5), "a rejected offset changes nothing");
            lactea_destroy(e);
        }
    }

    #[test]
    fn render_scale_and_flash_limit_validate_their_arguments() {
        unsafe {
            assert_eq!(
                lactea_set_render_scale(null_mut(), 1.0),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_set_flash_limit(null_mut(), 0.6),
                LacteaStatus::InvalidArgument
            );
            // the getters have defaults for a NULL engine
            assert_eq!(lactea_render_scale(null()), 1.0);
            assert_eq!(lactea_flash_limit(null()), 0.0);
        }
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            assert_eq!(
                lactea_set_render_scale(e, f32::NAN),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_render_scale(e),
                1.0,
                "a rejected scale changes nothing"
            );
            assert_eq!(lactea_set_render_scale(e, 0.5), LacteaStatus::Ok);
            assert_eq!(lactea_render_scale(e), 0.5);
            // out-of-range values clamp to 0.25..=2
            assert_eq!(lactea_set_render_scale(e, 100.0), LacteaStatus::Ok);
            assert_eq!(lactea_render_scale(e), 2.0);
            assert_eq!(lactea_set_render_scale(e, 0.0), LacteaStatus::Ok);
            assert_eq!(lactea_render_scale(e), 0.25);

            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1] {
                assert_eq!(
                    lactea_set_flash_limit(e, bad),
                    LacteaStatus::InvalidArgument,
                    "{bad}"
                );
                assert_eq!(lactea_flash_limit(e), 0.0);
            }
            assert_eq!(lactea_set_flash_limit(e, 0.6), LacteaStatus::Ok);
            assert_eq!(lactea_flash_limit(e), 0.6);
            assert_eq!(
                lactea_set_flash_limit(e, f32::NAN),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_flash_limit(e),
                0.6,
                "a rejected limit keeps the old one"
            );
            assert_eq!(lactea_set_flash_limit(e, 0.0), LacteaStatus::Ok);
            assert_eq!(lactea_flash_limit(e), 0.0);
            lactea_destroy(e);
        }
    }

    /// Net live heap bytes of the current thread, to show that a call released what it was handed.
    mod heap {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        thread_local! {
            static LIVE: Cell<isize> = const { Cell::new(0) };
        }

        pub(super) struct Counting;

        // SAFETY: forwards to `System`; the counter is a const-initialised thread-local `Cell` (no allocation, no
        // destructor), so touching it from inside the allocator is sound.
        unsafe impl GlobalAlloc for Counting {
            unsafe fn alloc(&self, l: Layout) -> *mut u8 {
                LIVE.with(|c| c.set(c.get() + l.size() as isize));
                unsafe { System.alloc(l) }
            }
            unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
                LIVE.with(|c| c.set(c.get() - l.size() as isize));
                unsafe { System.dealloc(p, l) }
            }
            unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
                LIVE.with(|c| c.set(c.get() + l.size() as isize));
                unsafe { System.alloc_zeroed(l) }
            }
            unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
                LIVE.with(|c| c.set(c.get() + new as isize - l.size() as isize));
                unsafe { System.realloc(p, l, new) }
            }
        }

        pub(super) fn live() -> isize {
            LIVE.with(Cell::get)
        }
    }

    #[global_allocator]
    static HEAP: heap::Counting = heap::Counting;

    const WAVE_PRESET: &[u8] = b"[preset00]\nfDecay=0.9\nfWaveAlpha=1\nwave_r=1\nwave_g=0.4\nwave_b=0.1\nwave_x=0.5\nwave_y=0.5\nper_frame_1=wave_x=0.5+0.3*sin(time*3);\n";

    unsafe fn frame(e: *mut LacteaEngine, n: u32) -> Vec<u8> {
        let mut out = vec![0u8; 64 * 36 * 4];
        assert_eq!(
            unsafe {
                lactea_render_to_buffer(e, f64::from(n) / 60.0, n, out.as_mut_ptr(), out.len())
            },
            LacteaStatus::Ok
        );
        out
    }

    #[test]
    fn prepared_preset_renders_the_frames_of_a_direct_load() {
        let (Some(direct), Some(staged)) = (engine(), engine()) else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            assert_eq!(
                lactea_load_preset(
                    direct,
                    WAVE_PRESET.as_ptr(),
                    WAVE_PRESET.len(),
                    c"w".as_ptr()
                ),
                LacteaStatus::Ok
            );
            let preparer = lactea_preparer_new(staged);
            assert!(!preparer.is_null());
            let mut prepared = null_mut();
            assert_eq!(
                lactea_prepare_preset(
                    preparer,
                    WAVE_PRESET.as_ptr(),
                    WAVE_PRESET.len(),
                    c"w".as_ptr(),
                    &mut prepared
                ),
                LacteaStatus::Ok
            );
            assert!(!prepared.is_null());
            // the preparer does not reference the engine: free it before the load
            lactea_preparer_free(preparer);
            assert_eq!(
                lactea_load_prepared(staged, prepared, 0.0),
                LacteaStatus::Ok
            );
            let mut any = false;
            for n in 0..3 {
                let (a, b) = (frame(direct, n), frame(staged, n));
                any |= a.iter().any(|&v| v != 0);
                assert_eq!(a, b, "frame {n}");
            }
            assert!(any, "the comparison needs a picture");

            // an unparsable preset (empty) is a Preset error with a NULL result, and the arguments are checked
            let mut out = std::ptr::dangling_mut::<LacteaPrepared>();
            let preparer = lactea_preparer_new(staged);
            assert_eq!(
                lactea_prepare_preset(preparer, null(), 0, null(), &mut out),
                LacteaStatus::Preset
            );
            assert!(out.is_null());
            assert_eq!(
                lactea_prepare_preset(preparer, null(), 1, null(), &mut out),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_prepare_preset(preparer, null(), 0, null(), null_mut()),
                LacteaStatus::InvalidArgument
            );
            assert_eq!(
                lactea_prepare_preset(null(), null(), 0, null(), &mut out),
                LacteaStatus::InvalidArgument
            );
            assert!(out.is_null());
            assert!(lactea_preparer_new(null_mut()).is_null());
            lactea_preparer_free(preparer);
            lactea_preparer_free(null_mut());
            lactea_prepared_free(null_mut());
            lactea_destroy(direct);
            lactea_destroy(staged);
        }
    }

    #[test]
    fn load_prepared_consumes_the_preset_on_every_path() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            let preparer = lactea_preparer_new(e);
            // large enough that a leaked copy stands out from the error strings
            let big = [
                lactea::IDLE_PRESET.as_bytes(),
                &b"\n"[..],
                &[b' '; 4096][..],
            ]
            .concat();
            let prepare = || {
                let mut p = null_mut();
                let s =
                    lactea_prepare_preset(preparer, big.as_ptr(), big.len(), c"w".as_ptr(), &mut p);
                assert_eq!(s, LacteaStatus::Ok);
                p
            };
            // Each round hands a prepared preset to a call that must refuse it; a leak would leave the preset's
            // heap behind (the first round also warms the thread's error string).
            let round = |engine: *mut LacteaEngine, seconds: f64, want: LacteaStatus| {
                let base = heap::live();
                let p = prepare();
                let held = heap::live() - base;
                assert_eq!(lactea_load_prepared(engine, p, seconds), want);
                (held, heap::live() - base)
            };
            for (engine, seconds) in [
                (null_mut(), 0.0),
                (e, -1.0),
                (e, f64::NAN),
                (e, f64::INFINITY),
            ] {
                round(engine, seconds, LacteaStatus::InvalidArgument);
                let (held, leaked) = round(engine, seconds, LacteaStatus::InvalidArgument);
                assert!(held > 1024, "a prepared preset holds memory ({held})");
                assert!(
                    leaked.abs() < 256,
                    "engine {engine:?}, {seconds}: {leaked} bytes outlive the call (preset: {held})"
                );
            }
            // a NULL prepared preset is an argument error
            assert_eq!(
                lactea_load_prepared(e, null_mut(), 0.0),
                LacteaStatus::InvalidArgument
            );
            // the same engine still takes a valid load afterwards
            assert_eq!(lactea_load_prepared(e, prepare(), 0.0), LacteaStatus::Ok);
            lactea_preparer_free(preparer);
            lactea_destroy(e);
        }
    }
}
