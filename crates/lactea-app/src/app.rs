//! The winit application: window, per-frame loop, keys, preset switching, title.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Fullscreen, Window, WindowId};

use crate::audio::monitor::{AudioMonitor, AudioStatus, MonitorConfig, StallFill};
use crate::cli::{Args, CompatArg, VisualizerKind};
use crate::feed::AudioFeed;
use crate::gfx::{Acquired, Gfx};
use crate::input::{Action, action_for_key, parse_script};
use crate::presets::{self, Nav, PresetBrowser, PresetEntry};
use crate::visualizer::{Change, Prepared, ScopeVisualizer, Visualizer};

const DOUBLE_CLICK: Duration = Duration::from_millis(400);
/// Redraw interval while nothing can be presented (occluded, minimised, timeouts).
/// A GPU device loss this long after the previous one starts the retry budget afresh.
const GPU_STABLE_AFTER: Duration = Duration::from_secs(300);
const IDLE_REDRAW: Duration = Duration::from_millis(16);

struct Running {
    window: Arc<Window>,
    gfx: Gfx,
    viz: Box<dyn Visualizer>,
}

/// The next preset being read and prepared on a worker thread ([`Visualizer::preparer`]).
struct Prefetch {
    idx: usize,
    job: std::thread::JoinHandle<Result<Prepared, String>>,
}

pub struct App {
    /// See [`Prefetch`].
    prefetch: Option<Prefetch>,
    args: Args,
    instance: wgpu::Instance,
    run: Option<Running>,
    audio: AudioFeed,
    monitor: AudioMonitor,
    stall_fill: StallFill,
    /// When the last frame's audio was polled: the length of a frame, for the silence fed to a stalled capture.
    last_audio_poll: Instant,
    static_status: Option<AudioStatus>,
    presets: PresetBrowser,
    /// `--preset` given: it is entry 0 and is shown first even with --shuffle.
    explicit_first: bool,
    texture_dirs: Vec<PathBuf>,
    start: Instant,
    frame: u64,
    pcm: Vec<f32>,
    /// Earliest instant the next frame may start (frame cap / idle throttle).
    not_before: Instant,
    period: Option<Duration>,
    last_title: String,
    last_title_at: Instant,
    fps_window: (Instant, u64),
    fps: f32,
    last_click: Option<(Instant, PhysicalPosition<f64>)>,
    cursor: PhysicalPosition<f64>,
    /// The cursor is inside the window (`CursorEntered` / `CursorLeft`); forwarded to MilkDrop 3 presets.
    cursor_inside: bool,
    /// The left mouse button is down (window events only: unlike MD3 it is not tracked outside the window).
    left_down: bool,
    fullscreen: bool,
    pending_size: Option<PhysicalSize<u32>>,
    error: Option<String>,
    /// Device losses since the last stretch of stable rendering ([`GPU_STABLE_AFTER`]).
    gpu_rebuilds: u32,
    /// When the device was last rebuilt.
    last_gpu_rebuild: Option<Instant>,
    /// The sample rate the visualizer's analysis was told about.
    viz_sample_rate: u32,
    wav_end_logged: bool,
    /// Scripted key actions (`--inject-keys`), sorted by frame.
    script: VecDeque<(u64, Action)>,
    last_audio_stats: Instant,
    /// Cached monitor refresh rate (mHz) for the frame-cap decision.
    refresh_mhz: Option<u32>,
    refresh_checked: Option<Instant>,
    /// An MD3 auto hard cut was asked for by the last rendered frame; the next frame loads the next
    /// preset with a hard cut (ignored while the browser is locked).
    pending_auto_cut: bool,
    /// `--screenshot` was written; a run that ends without it is an error.
    screenshot_saved: bool,
}

/// Preset list from the CLI: `--preset` first, then every `--dir` (or the first existing default
/// directory of [`lactea_host::system_preset_dirs`], when neither was given).
pub(crate) fn collect_presets(args: &Args) -> Vec<PresetEntry> {
    let mut out: Vec<PresetEntry> = Vec::new();
    if let Some(p) = &args.preset {
        out.push(presets::entry_for_file(p));
    }
    let mut dirs = args.dir.clone();
    if dirs.is_empty() && args.preset.is_none() {
        dirs.extend(
            lactea_host::system_preset_dirs()
                .into_iter()
                .find(|d| d.is_dir()),
        );
    }
    // `.milk2` double presets play only as MilkDrop 3: `--compat milkdrop3`, or `auto` (resolved per preset)
    let milk2 = args.compat.lists_milk2();
    for d in dirs {
        let found = presets::scan_dir(&d, milk2);
        if found.is_empty() {
            log::warn!("no .milk presets found under {}", d.display());
        }
        presets::append_unique(&mut out, found);
    }
    out
}

/// Where the `D` key writes pipeline-stage images: `$LACTEA_DEBUG_DIR`, else `lactea-debug` under
/// `$XDG_RUNTIME_DIR` (per-user, mode 0700), else a fresh uniquely named directory in the system
/// temporary directory, so no path another local user could pre-create is ever written to.
fn debug_dump_dir() -> PathBuf {
    debug_dump_dir_in(
        std::env::var_os("LACTEA_DEBUG_DIR"),
        std::env::var_os("XDG_RUNTIME_DIR"),
        &std::env::temp_dir(),
    )
}

fn debug_dump_dir_in(
    explicit: Option<std::ffi::OsString>,
    runtime: Option<std::ffi::OsString>,
    temp: &std::path::Path,
) -> PathBuf {
    if let Some(d) = explicit {
        return PathBuf::from(d);
    }
    if let Some(r) = runtime.filter(|r| !r.is_empty()) {
        return PathBuf::from(r).join("lactea-debug");
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    temp.join(format!("lactea-debug-{}-{nanos:08x}", std::process::id()))
}

/// Create `dir` (and parents) readable by this user only.
fn create_private_dir(dir: &std::path::Path) -> std::io::Result<()> {
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(dir)
}

/// Write `png` to `path` without following a symlink or overwriting a file this process did not
/// create: `create_new` fails on any existing entry, and a stale file from an earlier run is
/// unlinked (never followed) first.
fn write_new_file(path: &std::path::Path, png: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let open = || {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        o.open(path)
    };
    let mut f = match open() {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            std::fs::remove_file(path)?;
            open()?
        }
        r => r?,
    };
    f.write_all(png)
}

/// Write every stage as `lactea-debug-<frame>-<name>.png` into `dir`, creating it privately.
fn dump_stages_to(dir: &std::path::Path, frame: u64, stages: Vec<(String, u32, u32, Vec<u8>)>) {
    if let Err(e) = create_private_dir(dir) {
        log::warn!("debug dump: cannot create {}: {e}", dir.display());
        return;
    }
    for (name, w, h, rgba) in stages {
        let path = dir.join(format!("lactea-debug-{frame:05}-{name}.png"));
        let result = crate::capture::encode_png(w, h, rgba).and_then(|png| {
            write_new_file(&path, &png).map_err(|e| format!("{}: {e}", path.display()))
        });
        match result {
            Ok(()) => log::info!("wrote {}", path.display()),
            Err(e) => log::warn!("debug dump: {e}"),
        }
    }
}

/// MD3 auto hard cut modes are 0 (off) ..= this (`--auto-hard-cut`).
const AUTO_HARD_CUT_MODES: u8 = 7;

/// The mode F8 selects after `mode`: 0 -> 1 -> ... -> 7 -> 0.
fn next_auto_hard_cut(mode: u8) -> u8 {
    (mode.min(AUTO_HARD_CUT_MODES) + 1) % (AUTO_HARD_CUT_MODES + 1)
}

/// MD3's wording for a mode: `off`, `hardcut1` .. `hardcut7`.
fn auto_hard_cut_label(mode: u8) -> String {
    match mode {
        0 => "off".to_string(),
        n => format!("hardcut{n}"),
    }
}

/// Explicit `--preset` / `--dir` arguments that do not exist are usage errors, reported before a
/// window opens (a missing default directory is not: the idle preset is shown then).
fn check_inputs(args: &Args) -> Result<(), String> {
    if let Some(p) = &args.preset
        && !p.is_file()
    {
        return Err(format!("--preset {}: no such file", p.display()));
    }
    if let Some(d) = args.dir.iter().find(|d| !d.is_dir()) {
        return Err(format!("--dir {}: no such directory", d.display()));
    }
    Ok(())
}

pub fn run(args: Args) -> anyhow::Result<()> {
    args.validate().map_err(anyhow::Error::msg)?;
    check_inputs(&args).map_err(anyhow::Error::msg)?;
    let mut presets_list = collect_presets(&args);
    let pack_textures = crate::packs::add_pack_presets(&args, &mut presets_list);
    if presets_list.is_empty() && args.visualizer != VisualizerKind::Scope {
        if args.dir.is_empty() && args.preset.is_none() {
            log::warn!(
                "no presets found (no --preset/--dir given; looked in the default directories {:?}): \
                 showing the idle preset",
                lactea_host::system_preset_dirs()
            );
        } else {
            log::warn!("no presets found: showing the idle preset");
        }
    }
    log::info!("{} preset(s)", presets_list.len());

    let script: VecDeque<(u64, Action)> = match &args.inject_keys {
        Some(s) => parse_script(s)
            .map_err(|e| anyhow::anyhow!("--inject-keys: {e}"))?
            .into_iter()
            .filter_map(|(f, k)| action_for_key(&k).map(|a| (f, a)))
            .collect(),
        None => VecDeque::new(),
    };
    let audio = AudioFeed::open(&args).map_err(anyhow::Error::msg)?;
    log::info!("audio input: {}", audio.describe());

    let event_loop = EventLoop::new()?;
    let display = event_loop.owned_display_handle();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
        Box::new(display),
    ));
    let mut app = App::new(args, instance, presets_list, pack_textures, audio);
    app.script = script;
    event_loop.run_app(&mut app)?;
    if let Some(e) = app.error.take() {
        return Err(anyhow::anyhow!(e));
    }
    if let Some(path) = &app.args.screenshot
        && !app.screenshot_saved
    {
        anyhow::bail!(
            "--screenshot {}: the run ended before frame {} was rendered",
            path.display(),
            app.args.screenshot_frame
        );
    }
    Ok(())
}

/// `--md3-cache` (an error when unreadable), else the cache next to the MilkDrop 3 presets of `--preset` / `--dir`
/// (a warning when unreadable).
#[cfg(feature = "engine")]
fn load_md3_shader_cache(
    args: &Args,
) -> Result<Option<std::sync::Arc<lactea::Md3ShaderCache>>, String> {
    let (dir, explicit) = match &args.md3_cache {
        Some(d) => (d.clone(), true),
        None => match args
            .preset
            .iter()
            .chain(args.dir.iter())
            .find_map(|p| lactea_host::find_md3_cache_dir(p))
        {
            Some(d) => (d, false),
            None => return Ok(None),
        },
    };
    match lactea_host::load_md3_cache(&dir) {
        Ok(c) => {
            log::info!(
                "md3 shader cache: {} shaders from {}",
                c.len(),
                dir.display()
            );
            Ok(Some(std::sync::Arc::new(c)))
        }
        Err(e) if explicit => Err(format!("--md3-cache: {e}")),
        Err(e) => {
            log::warn!("md3 shader cache: {e}");
            Ok(None)
        }
    }
}

#[cfg(feature = "engine")]
fn parse_shader_overrides(
    args: &Args,
) -> Result<std::collections::HashMap<u64, lactea::ShaderOverride>, String> {
    let mut out = std::collections::HashMap::<u64, lactea::ShaderOverride>::new();
    for (spec, is_warp) in args
        .shader_override_warp
        .iter()
        .map(|s| (s, true))
        .chain(args.shader_override_comp.iter().map(|s| (s, false)))
    {
        let flag = if is_warp {
            "--shader-override-warp"
        } else {
            "--shader-override-comp"
        };
        let Some((handle, file)) = spec.split_once('=') else {
            return Err(format!("{flag}: expected HANDLE=FILE, got {spec:?}"));
        };
        let handle: u64 = handle
            .trim()
            .parse()
            .map_err(|e| format!("{flag}: bad handle {handle:?}: {e}"))?;
        let text =
            std::fs::read_to_string(file).map_err(|e| format!("{flag}: reading {file}: {e}"))?;
        let entry = out.entry(handle).or_default();
        if is_warp {
            entry.warp = Some(text);
        } else {
            entry.comp = Some(text);
        }
    }
    Ok(out)
}

impl App {
    fn new(
        args: Args,
        instance: wgpu::Instance,
        entries: Vec<PresetEntry>,
        pack_textures: Vec<PathBuf>,
        audio: AudioFeed,
    ) -> Self {
        let now = Instant::now();
        let mut texture_dirs = args.texture_dir.clone();
        for d in pack_textures {
            if !texture_dirs.contains(&d) {
                texture_dirs.push(d);
            }
        }
        for d in crate::textures::default_dirs() {
            if !texture_dirs.contains(&d) {
                texture_dirs.push(d);
            }
        }
        let deterministic = args.deterministic;
        let fps_cap = args.fps.or(if deterministic { Some(60) } else { None });
        let period = fps_cap.map(|f| Duration::from_secs_f64(1.0 / f.max(1) as f64));
        let browser_seed = presets::browser_seed(
            args.seed,
            deterministic,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        );
        if args.seed.is_none() && !deterministic {
            log::info!("preset order seed {browser_seed} (--seed {browser_seed} reproduces it)");
        }
        let mut presets = PresetBrowser::new(
            entries,
            args.shuffle,
            Duration::from_secs_f64(args.duration.max(0.0)),
            u64::from(browser_seed),
            now,
        );
        if args.compat.md3() {
            presets.set_md3_time(
                Duration::from_secs_f64(args.transition_duration.max(0.0)),
                args.duration_rand,
            );
        }
        let static_status = audio.static_status();
        let viz_sample_rate = audio.sample_rate();
        Self {
            prefetch: None,
            explicit_first: args.preset.is_some(),
            fullscreen: args.fullscreen,
            args,
            instance,
            run: None,
            audio,
            monitor: AudioMonitor::new(MonitorConfig::default(), now),
            stall_fill: StallFill::default(),
            last_audio_poll: now,
            static_status,
            presets,
            texture_dirs,
            start: now,
            frame: 0,
            pcm: Vec::new(),
            not_before: now,
            period,
            last_title: String::new(),
            last_title_at: now,
            fps_window: (now, 0),
            fps: 0.0,
            last_click: None,
            cursor: PhysicalPosition::new(0.0, 0.0),
            cursor_inside: false,
            left_down: false,
            pending_size: None,
            error: None,
            gpu_rebuilds: 0,
            last_gpu_rebuild: None,
            viz_sample_rate,
            wav_end_logged: false,
            script: VecDeque::new(),
            last_audio_stats: now,
            refresh_mhz: None,
            refresh_checked: None,
            pending_auto_cut: false,
            screenshot_saved: false,
        }
    }

    /// Timer-based frame cap, or `None` when vsync already paces at (about) the cap. Sleeping
    /// to a deadline that is within a few percent of the refresh interval beats against the
    /// display and halves the frame rate, so caps at or above the refresh rate are left to
    /// vsync.
    fn effective_period(&mut self, window: &Window, now: Instant) -> Option<Duration> {
        let p = self.period?;
        if self.args.no_vsync {
            return Some(p);
        }
        if self
            .refresh_checked
            .is_none_or(|t| now.duration_since(t) > Duration::from_secs(2))
        {
            self.refresh_mhz = window
                .current_monitor()
                .and_then(|m| m.refresh_rate_millihertz());
            self.refresh_checked = Some(now);
        }
        match self.refresh_mhz {
            Some(mhz) if 1.0 / p.as_secs_f64() >= mhz as f64 / 1000.0 * 0.97 => None,
            _ => Some(p),
        }
    }

    // ---- GPU / visualizer ---------------------------------------------------------------

    fn make_visualizer(&self, gfx: &Gfx) -> Result<Box<dyn Visualizer>, String> {
        let (w, h) = gfx.size();
        match self.args.visualizer {
            VisualizerKind::Scope => Ok(Box::new(ScopeVisualizer::new(
                &gfx.device,
                &gfx.queue,
                gfx.format(),
                w,
                h,
            ))),
            #[cfg(feature = "engine")]
            VisualizerKind::Engine => {
                let textures = lactea_host::DirTextures::new(&self.texture_dirs).with_cache();
                log::info!(
                    "textures: {} file(s) in {} dir(s): {:?}",
                    textures.len(),
                    textures.dirs().len(),
                    textures.dirs()
                );
                crate::engine_vis::EngineVisualizer::new(
                    &gfx.device,
                    &gfx.queue,
                    gfx.format(),
                    (w, h),
                    self.audio.sample_rate(),
                    textures,
                    &crate::engine_vis::EngineOptions {
                        seed: self.args.engine_seed(),
                        fps: self.args.fps.unwrap_or(60),
                        preset_duration: self.args.duration,
                        compat: self.args.compat,
                        mesh: self.args.mesh,
                        flash_limit: self.args.flash_limit,
                        render_scale: self.args.render_scale,
                        keep_feedback_on_resize: self.args.keep_feedback_on_resize,
                        auto_hard_cut_mode: self.args.auto_hard_cut,
                        shader_overrides: parse_shader_overrides(&self.args)?,
                        md3_shader_cache: load_md3_shader_cache(&self.args)?,
                    },
                )
                .map(|v| Box::new(v) as Box<dyn Visualizer>)
            }
        }
    }

    fn create_run(
        &self,
        el: &ActiveEventLoop,
        window: Option<Arc<Window>>,
    ) -> Result<Running, String> {
        let window = match window {
            Some(w) => w,
            None => {
                let (w, h) = (self.args.size.0, self.args.size.1);
                let mut attrs = Window::default_attributes().with_title("lactea");
                attrs = if self.args.pixels {
                    attrs.with_inner_size(PhysicalSize::new(w, h))
                } else {
                    attrs.with_inner_size(LogicalSize::new(w as f64, h as f64))
                };
                if self.fullscreen {
                    attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
                }
                #[cfg(target_os = "linux")]
                {
                    use winit::platform::wayland::WindowAttributesExtWayland;
                    attrs = attrs.with_name("lactea", "lactea");
                }
                Arc::new(
                    el.create_window(attrs)
                        .map_err(|e| format!("cannot create window: {e}"))?,
                )
            }
        };
        let gfx = Gfx::new(
            self.instance.clone(),
            window.clone(),
            !self.args.no_vsync,
            self.args.screenshot.is_some(),
        )?;
        let viz = self.make_visualizer(&gfx)?;
        Ok(Running { window, gfx, viz })
    }

    /// The GPU device was lost: rebuild device, surface and visualizer, then reload the preset.
    fn rebuild_gpu(&mut self, el: &ActiveEventLoop, old: Running) -> Option<Running> {
        let now = Instant::now();
        if self
            .last_gpu_rebuild
            .is_some_and(|t| now.duration_since(t) >= GPU_STABLE_AFTER)
        {
            self.gpu_rebuilds = 0;
        }
        self.last_gpu_rebuild = Some(now);
        self.gpu_rebuilds += 1;
        if self.gpu_rebuilds > 3 {
            self.fail(el, "GPU device lost repeatedly; giving up".into());
            return None;
        }
        log::warn!(
            "rebuilding GPU state after device loss (attempt {})",
            self.gpu_rebuilds
        );
        let auto_mode = old.viz.auto_hard_cut_mode();
        let window = old.window.clone();
        drop(old);
        match self.create_run(el, Some(window)) {
            Ok(mut run) => {
                if let Some(mode) = auto_mode {
                    run.viz.set_auto_hard_cut_mode(mode);
                }
                self.viz_sample_rate = self.audio.sample_rate();
                if let Some(idx) = self.presets.current() {
                    let entry = self.presets.entry(idx).clone();
                    match Self::load_entry(&mut run, &entry, Change::Cut) {
                        Ok(()) => run
                            .viz
                            .set_loaded_preset_duration(self.presets.loaded_duration()),
                        Err(e) => log::warn!("reloading '{}' failed: {e}", entry.name),
                    }
                }
                Some(run)
            }
            Err(e) => {
                self.fail(el, format!("cannot recover from GPU device loss: {e}"));
                None
            }
        }
    }

    fn fail(&mut self, el: &ActiveEventLoop, msg: String) {
        log::error!("{msg}");
        self.error = Some(msg);
        el.exit();
    }

    // ---- presets --------------------------------------------------------------------------

    /// Run `f` on the visualizer, containing GPU validation errors and panics.
    fn guarded(
        run: &mut Running,
        f: impl FnOnce(&mut dyn Visualizer) -> Result<(), String>,
    ) -> Result<(), String> {
        let scope = run
            .gfx
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let result = catch_unwind(AssertUnwindSafe(|| f(run.viz.as_mut())));
        let gpu_err = pollster::block_on(scope.pop());
        match result {
            Err(_) => Err("engine panicked while loading the preset".into()),
            Ok(Err(e)) => Err(e),
            Ok(Ok(())) => match gpu_err {
                Some(e) => Err(format!("GPU validation error: {e}")),
                None => Ok(()),
            },
        }
    }

    /// Read + load one preset, containing GPU validation errors and panics.
    fn load_entry(run: &mut Running, entry: &PresetEntry, change: Change) -> Result<(), String> {
        Self::load_entry_with(run, entry, change, None)
    }

    /// [`Self::load_entry`] with the preset already prepared by a worker thread (committed on this one).
    fn load_entry_with(
        run: &mut Running,
        entry: &PresetEntry,
        change: Change,
        prepared: Option<Prepared>,
    ) -> Result<(), String> {
        if let Some(p) = prepared {
            return Self::guarded(run, |viz| viz.load_prepared(p, change));
        }
        let bytes =
            std::fs::read(&entry.path).map_err(|e| format!("{}: {e}", entry.path.display()))?;
        Self::guarded(run, |viz| viz.load_preset(&bytes, &entry.name, change))
    }

    /// Start preparing the preset a sequential switch will pick next on a worker thread.
    fn start_prefetch(&mut self, run: &Running) {
        self.prefetch = None;
        let (Some(idx), Some(preparer)) = (self.presets.peek_sequential(), run.viz.preparer())
        else {
            return;
        };
        let entry = self.presets.entry(idx).clone();
        let job = std::thread::spawn(move || {
            let bytes =
                std::fs::read(&entry.path).map_err(|e| format!("{}: {e}", entry.path.display()))?;
            preparer.prepare(&bytes, &entry.name)
        });
        self.prefetch = Some(Prefetch { idx, job });
    }

    /// The prefetched preparation for entry `idx`, when there is one that succeeded; any failure (or a prefetch for
    /// another entry) means a synchronous load.
    fn take_prefetch(&mut self, idx: usize) -> Option<Prepared> {
        let p = self.prefetch.take().filter(|p| p.idx == idx)?;
        match p.job.join() {
            Ok(Ok(prepared)) => Some(prepared),
            Ok(Err(e)) => {
                log::debug!(
                    "preparing '{}' ahead failed, loading synchronously: {e}",
                    self.presets.entry(idx).name
                );
                None
            }
            Err(_) => None,
        }
    }

    /// Nothing could be loaded: show the visualizer's idle preset rather than black.
    fn show_idle(run: &mut Running) {
        if let Err(e) = Self::guarded(run, |viz| viz.load_idle()) {
            log::error!("{e}");
        }
    }

    /// The instant the preset timer is read at: the wall clock, except in `--deterministic` runs where it is
    /// frame `n` at `n / fps` from the run's start, so preset rotation is a function of the frame count alone.
    fn preset_clock(&self, now: Instant) -> Instant {
        match &self.audio {
            AudioFeed::Deterministic(w) => presets::frame_clock(self.start, self.frame, w.fps()),
            _ => now,
        }
    }

    /// Navigate to the preset `nav` selects, skipping presets that fail to load.
    fn switch(&mut self, run: &mut Running, nav: Nav, now: Instant) {
        self.switch_with(run, nav, now, false);
    }

    /// Make everything compat-dependent in the host follow the compat mode the last loaded preset runs
    /// under: under `--compat auto` the MD3 display time applies to MilkDrop 3 presets only (fixed modes
    /// are set once in `new`). `None` (no compat modes) changes nothing.
    fn follow_compat(&mut self, resolved: Option<CompatArg>) {
        if self.args.compat != CompatArg::Auto {
            return;
        }
        match resolved {
            Some(c) if c.md3() => self.presets.set_md3_time(
                Duration::from_secs_f64(self.args.transition_duration.max(0.0)),
                self.args.duration_rand,
            ),
            Some(_) => self.presets.clear_md3_time(),
            None => {}
        }
    }

    /// [`Self::switch`]; `force_cut` loads with a hard cut whatever `--transition-duration` says (MD3
    /// auto hard cuts).
    fn switch_with(&mut self, run: &mut Running, nav: Nav, now: Instant, force_cut: bool) {
        log::debug!("preset navigation: {nav:?}");
        let first = self.presets.current().is_none();
        let start = if first && self.explicit_first {
            Some(0)
        } else {
            self.presets.pick(nav)
        };
        let Some(mut idx) = start else {
            // an empty list (nothing found to play)
            self.presets.stall();
            Self::show_idle(run);
            self.update_title(run, true);
            return;
        };
        // the very first preset starts at once; every other change blends (`--transition-duration`)
        let change = if first || force_cut || self.args.transition_duration <= 0.0 {
            Change::Cut
        } else {
            Change::Soft {
                seconds: self.args.transition_duration,
            }
        };
        let mut tried = 1;
        loop {
            let entry = self.presets.entry(idx).clone();
            let t0 = Instant::now();
            let prepared = self.take_prefetch(idx);
            match Self::load_entry_with(run, &entry, change, prepared) {
                Ok(()) => {
                    self.follow_compat(run.viz.current_compat());
                    self.presets.commit(idx, nav, self.preset_clock(now));
                    run.viz
                        .set_loaded_preset_duration(self.presets.loaded_duration());
                    log::info!(
                        "preset [{}/{}]{}: {} ({:.0} ms)",
                        idx + 1,
                        self.presets.len(),
                        if self.presets.locked() {
                            " (locked)"
                        } else {
                            ""
                        },
                        entry.name,
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                    if let Some(c) = run.viz.current_compat() {
                        log::info!("preset {}: compat {}", entry.name, c.label());
                    }
                    break;
                }
                Err(e) => {
                    log::warn!("preset '{}' skipped: {e}", entry.name);
                    match self.presets.after_failure(idx, nav, tried) {
                        Some(next) => {
                            idx = next;
                            tried += 1;
                        }
                        None => {
                            log::error!(
                                "none of the {} preset(s) could be loaded",
                                self.presets.len()
                            );
                            // no retry until the user navigates; with nothing on screen show the
                            // idle preset instead of black
                            self.presets.stall();
                            if self.presets.current().is_none() {
                                Self::show_idle(run);
                            }
                            break;
                        }
                    }
                }
            }
        }
        self.start_prefetch(run);
        self.update_title(run, true);
    }

    // ---- input ----------------------------------------------------------------------------

    fn toggle_fullscreen(&mut self, window: &Window) {
        self.fullscreen = window.fullscreen().is_none();
        window.set_fullscreen(self.fullscreen.then_some(Fullscreen::Borderless(None)));
        window.set_cursor_visible(!self.fullscreen);
    }

    fn on_key(&mut self, el: &ActiveEventLoop, ev: KeyEvent) {
        if ev.state != ElementState::Pressed || ev.repeat {
            return;
        }
        if let Some(action) = action_for_key(&ev.logical_key) {
            self.perform(el, action);
        }
    }

    fn perform(&mut self, el: &ActiveEventLoop, action: Action) {
        let Some(mut run) = self.run.take() else {
            return;
        };
        let now = Instant::now();
        match action {
            Action::Quit => el.exit(),
            Action::Navigate(nav) => {
                self.presets.resume();
                self.switch(&mut run, nav, now);
            }
            Action::CycleAutoHardCut => match run.viz.auto_hard_cut_mode() {
                None => log::info!(
                    "auto hard cut needs a MilkDrop 3 preset (--compat milkdrop3, or auto on one)"
                ),
                Some(mode) => {
                    let next = next_auto_hard_cut(mode);
                    run.viz.set_auto_hard_cut_mode(next);
                    if next == 0 {
                        self.pending_auto_cut = false;
                    }
                    log::info!("auto hard cut: {}", auto_hard_cut_label(next));
                    self.update_title(&run, true);
                }
            },
            Action::ToggleFullscreen => self.toggle_fullscreen(&run.window),
            Action::ToggleLock => {
                let locked = self.presets.toggle_lock(self.preset_clock(Instant::now()));
                log::info!("preset {}", if locked { "locked" } else { "unlocked" });
                self.update_title(&run, true);
            }
            Action::DumpStages => {
                let stages = run.viz.dump_stages();
                if stages.is_empty() {
                    log::warn!("this visualizer has no pipeline stages to dump");
                }
                dump_stages_to(&debug_dump_dir(), self.frame, stages);
            }
        }
        self.run = Some(run);
    }

    fn on_click(&mut self, window: &Window) {
        let now = Instant::now();
        let p = self.cursor;
        let double = self.last_click.is_some_and(|(t, q)| {
            now.duration_since(t) <= DOUBLE_CLICK
                && (p.x - q.x).abs() < 8.0
                && (p.y - q.y).abs() < 8.0
        });
        if double {
            self.last_click = None;
            self.toggle_fullscreen(window);
        } else {
            self.last_click = Some((now, p));
        }
    }

    // ---- title ----------------------------------------------------------------------------

    fn audio_text(&self) -> String {
        if let Some(s) = &self.static_status {
            return s.title();
        }
        match &self.audio {
            AudioFeed::Deterministic(w) => {
                format!("deterministic frame {} @ {} fps", self.frame, w.fps())
            }
            AudioFeed::Silent => "audio: off".into(),
            _ => match self.audio.position_secs(Instant::now()) {
                Some(p) => format!(
                    "{} [{} {}:{:02}]",
                    self.monitor.status().title(),
                    self.audio.tag(),
                    p as u64 / 60,
                    p as u64 % 60
                ),
                None => format!("{} [{}]", self.monitor.status().title(), self.audio.tag()),
            },
        }
    }

    fn update_title(&mut self, run: &Running, force: bool) {
        let now = Instant::now();
        if !force && now.duration_since(self.last_title_at) < Duration::from_millis(250) {
            return;
        }
        self.last_title_at = now;
        let compat = match (self.args.compat, run.viz.current_compat()) {
            (CompatArg::Auto, Some(c)) if self.presets.current().is_some() => {
                format!(" [{}]", c.label())
            }
            _ => String::new(),
        };
        let preset = match (self.presets.current(), self.presets.current_entry()) {
            (Some(i), Some(e)) => format!("{}{compat} [{}/{}]", e.name, i + 1, self.presets.len()),
            _ if self.presets.stalled() => "idle preset".to_string(),
            _ => "no preset".to_string(),
        };
        let hardcut = match run.viz.auto_hard_cut_mode() {
            Some(mode) if mode > 0 => format!(" | {}", auto_hard_cut_label(mode)),
            _ => String::new(),
        };
        let title = format!(
            "lactea | {preset}{}{hardcut} | {} | {:.0} fps",
            if self.presets.locked() {
                " | LOCKED"
            } else {
                ""
            },
            self.audio_text(),
            self.fps
        );
        if title != self.last_title {
            log::debug!(target: "lactea::title", "{title}");
            run.window.set_title(&title);
            self.last_title = title;
        }
    }

    fn observe_audio(&mut self, now: Instant) {
        if !self.audio.is_live() {
            return;
        }
        if log::log_enabled!(target: "lactea::level", log::Level::Trace) {
            // `RUST_LOG=lactea::level=trace`: wall-clock epoch ms + peak of the PCM handed to
            // the visualizer this frame. Comparing two instances (one playing, one capturing the
            // monitor) measures audible-vs-fed sync.
            let epoch_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            let peak = self.pcm.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            log::trace!(target: "lactea::level", "{epoch_ms:.1} {peak:.4} {}", self.pcm.len() / 2);
        }
        let (frames, ended, failure) = match self.audio.shared() {
            Some(s) => (
                s.frames_in.load(std::sync::atomic::Ordering::Relaxed),
                s.ended.load(std::sync::atomic::Ordering::Acquire),
                s.failure(),
            ),
            None => return,
        };
        if now.duration_since(self.last_audio_stats) >= Duration::from_secs(2) {
            self.last_audio_stats = now;
            let (dropped, underruns) = self
                .audio
                .shared()
                .map(|s| {
                    (
                        s.dropped_frames.load(std::sync::atomic::Ordering::Relaxed),
                        s.underruns.load(std::sync::atomic::Ordering::Relaxed),
                    )
                })
                .unwrap_or((0, 0));
            log::debug!(
                "audio: {:?}, peak {:.1} dBFS, {frames} frames received, {dropped} dropped, {underruns} underruns",
                self.monitor.status(),
                self.monitor.peak_db()
            );
        }
        if let Some(status) = self.monitor.update(now, frames, ended, failure, &self.pcm) {
            let src = self.audio.describe();
            let detail = self.audio.shared().map(|s| s.detail()).unwrap_or_default();
            match status {
                AudioStatus::Active { .. } => log::info!("audio: signal detected on {src}"),
                AudioStatus::Silent { secs } => log::warn!(
                    "audio: SILENCE for {secs}s on {src} (frames are arriving, so the capture works; nothing is playing, or the wrong sink/device is being listened to)"
                ),
                AudioStatus::NoData { secs } => log::error!(
                    "audio: NO DATA for {secs}s from {src} ({detail}); the capture is stalled or not linked"
                ),
                AudioStatus::Failed(e) => log::error!("audio: FAILED on {src}: {e}"),
                AudioStatus::Ended => log::info!("audio: end of file"),
                AudioStatus::Starting => {}
            }
        }
    }

    // ---- frame ----------------------------------------------------------------------------

    fn redraw(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        if self
            .args
            .exit_after
            .is_some_and(|s| now.duration_since(self.start).as_secs_f64() >= s)
            || self.args.frames.is_some_and(|n| self.frame >= n)
        {
            el.exit();
            return;
        }
        // Scripted key presses (testing): run them before this frame's work.
        while self.script.front().is_some_and(|(f, _)| *f <= self.frame) {
            if let Some((_, action)) = self.script.pop_front() {
                log::debug!("scripted key at frame {}: {action:?}", self.frame);
                self.perform(el, action);
            }
        }
        let Some(mut run) = self.run.take() else {
            return;
        };

        if run.gfx.device_lost() {
            match self.rebuild_gpu(el, run) {
                Some(r) => run = r,
                None => return,
            }
        }

        // Size: coalesce resize events into one reconfigure per frame.
        let size = self
            .pending_size
            .take()
            .unwrap_or_else(|| run.window.inner_size());
        if size.width == 0 || size.height == 0 {
            // Minimised: nothing to draw into.
            self.not_before = now + IDLE_REDRAW;
            self.run = Some(run);
            return;
        }
        if run.gfx.resize(size.width, size.height) {
            run.viz.resize(size.width, size.height);
            log::debug!("resized to {}x{}", size.width, size.height);
        }

        // Audio for this frame.
        self.pcm.clear();
        self.audio.poll(now, self.frame, &mut self.pcm);
        self.observe_audio(now);
        if self.audio.is_capture() {
            let no_data = matches!(self.monitor.status(), AudioStatus::NoData { .. });
            let dt = now.saturating_duration_since(self.last_audio_poll);
            self.stall_fill
                .fill(no_data, dt, self.audio.sample_rate(), &mut self.pcm);
        }
        self.last_audio_poll = now;
        let rate = self.audio.sample_rate();
        if rate != self.viz_sample_rate {
            log::info!("audio: sample rate changed to {rate} Hz");
            self.viz_sample_rate = rate;
            run.viz.set_sample_rate(rate);
        }
        if !self.pcm.is_empty() {
            run.viz.push_pcm(&self.pcm, crate::audio::CHANNELS);
        }
        if let AudioFeed::Deterministic(w) = &self.audio
            && !self.wav_end_logged
            && self.frame >= w.video_frames()
        {
            self.wav_end_logged = true;
            log::info!(
                "deterministic audio ended at frame {} (continuing with silence)",
                self.frame
            );
        }

        // Preset: first load, then an MD3 auto hard cut (a hard cut, nothing to do for mode 7 and
        // while locked or with a single preset), then timer.
        let auto_cut = std::mem::take(&mut self.pending_auto_cut)
            && !self.presets.locked()
            && self.presets.len() > 1;
        if self.presets.first_load_due() {
            self.switch(&mut run, Nav::Next, now);
        } else if auto_cut {
            log::debug!("preset switch requested: auto hard cut");
            self.switch_with(&mut run, Nav::Auto, now, true);
        } else if self.presets.auto_due(self.preset_clock(now)) {
            log::debug!("preset switch requested: display time is up");
            self.switch(&mut run, Nav::Auto, now);
        }

        let time = match &self.audio {
            AudioFeed::Deterministic(w) => self.frame as f64 / w.fps() as f64,
            _ => now.duration_since(self.start).as_secs_f64(),
        };

        match run.gfx.acquire() {
            Acquired::Frame(tex) => {
                let view = tex
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let mut enc =
                    run.gfx
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("frame"),
                        });
                let size = run.window.inner_size();
                let inside = self.cursor_inside
                    && (0.0..f64::from(size.width)).contains(&self.cursor.x)
                    && (0.0..f64::from(size.height)).contains(&self.cursor.y);
                run.viz.set_mouse(
                    inside.then(|| {
                        [
                            (self.cursor.x / f64::from(size.width)) as f32,
                            (self.cursor.y / f64::from(size.height)) as f32,
                        ]
                    }),
                    self.left_down,
                );
                run.viz.render(&mut enc, &view, time, self.frame as u32);
                if run.viz.take_auto_cuts() > 0 && !self.presets.locked() {
                    self.pending_auto_cut = true;
                }
                let shot = match &self.args.screenshot {
                    Some(_) if self.frame == self.args.screenshot_frame => {
                        match crate::capture::encode_copy(&run.gfx.device, &mut enc, &tex.texture) {
                            Ok(rb) => Some(rb),
                            Err(e) => {
                                self.fail(el, format!("--screenshot: {e}"));
                                None
                            }
                        }
                    }
                    _ => None,
                };
                run.gfx.queue.submit(Some(enc.finish()));
                if let (Some(rb), Some(path)) = (shot, self.args.screenshot.clone()) {
                    let saved = rb.into_rgba(&run.gfx.device).and_then(|(w, h, rgba)| {
                        crate::capture::save_png(&path, w, h, rgba).map(|_| (w, h))
                    });
                    match saved {
                        Ok((w, h)) => {
                            self.screenshot_saved = true;
                            log::info!(
                                "screenshot of frame {} ({w}x{h}) saved to {}",
                                self.frame,
                                path.display()
                            );
                            el.exit();
                        }
                        Err(e) => self.fail(el, format!("--screenshot: {e}")),
                    }
                }
                run.window.pre_present_notify();
                run.gfx.queue.present(tex);
                self.frame += 1;
                let period = self.effective_period(&run.window, now);
                self.not_before = match period {
                    Some(p) => (self.not_before + p).max(now),
                    None => now,
                };
            }
            Acquired::Skip => {
                self.not_before = now + IDLE_REDRAW;
            }
        }

        // FPS over ~1 s windows.
        let since = now.duration_since(self.fps_window.0);
        if since >= Duration::from_secs(1) {
            self.fps = (self.frame - self.fps_window.1) as f32 / since.as_secs_f32();
            self.fps_window = (now, self.frame);
            log::debug!("{:.1} fps", self.fps);
        }
        self.update_title(&run, false);
        self.run = Some(run);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.run.is_some() {
            return;
        }
        match self.create_run(el, None) {
            Ok(run) => {
                if self.fullscreen {
                    run.window.set_cursor_visible(false);
                }
                run.window.request_redraw();
                self.run = Some(run);
            }
            Err(e) => self.fail(el, e),
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => self.pending_size = Some(size),
            WindowEvent::RedrawRequested => self.redraw(el),
            WindowEvent::KeyboardInput { event, .. } => self.on_key(el, event),
            WindowEvent::CursorMoved { position, .. } => self.cursor = position,
            WindowEvent::CursorEntered { .. } => self.cursor_inside = true,
            WindowEvent::CursorLeft { .. } => self.cursor_inside = false,
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.left_down = state == ElementState::Pressed;
                if self.left_down
                    && let Some(run) = self.run.take()
                {
                    self.on_click(&run.window);
                    self.run = Some(run);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let Some(run) = &self.run else { return };
        let now = Instant::now();
        if now >= self.not_before {
            el.set_control_flow(ControlFlow::Wait);
            run.window.request_redraw();
        } else {
            el.set_control_flow(ControlFlow::WaitUntil(self.not_before));
        }
    }

    fn exiting(&mut self, _el: &ActiveEventLoop) {
        // Stop audio threads/streams before the window goes away.
        self.audio = AudioFeed::Silent;
        self.run = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_dump_dir_is_never_a_predictable_shared_path() {
        let tmp = std::path::Path::new("/tmp");
        let os = |s: &str| Some(std::ffi::OsString::from(s));
        assert_eq!(
            debug_dump_dir_in(os("/x"), os("/run/user/1"), tmp),
            PathBuf::from("/x")
        );
        assert_eq!(
            debug_dump_dir_in(None, os("/run/user/1"), tmp),
            PathBuf::from("/run/user/1/lactea-debug")
        );
        let d = debug_dump_dir_in(None, None, tmp);
        assert_ne!(d, tmp.join("lactea-debug"));
        assert!(d.starts_with(tmp));
    }

    #[cfg(unix)]
    #[test]
    fn debug_dump_is_private_and_does_not_follow_planted_symlinks() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("lactea-dump-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        create_private_dir(&dir).unwrap();
        assert_eq!(
            std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let victim = dir.join("victim");
        std::fs::write(&victim, b"keep").unwrap();
        let planted = dir.join("lactea-debug-00007-final.png");
        std::os::unix::fs::symlink(&victim, &planted).unwrap();
        dump_stages_to(&dir, 7, vec![("final".into(), 1, 1, vec![1, 2, 3, 255])]);
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
        assert!(!planted.is_symlink());
        assert_eq!(std::fs::read(&planted).unwrap()[1..4], *b"PNG");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn f8_cycles_off_through_seven_and_back() {
        let mut seen = vec![0];
        let mut m = 0;
        for _ in 0..8 {
            m = next_auto_hard_cut(m);
            seen.push(m);
        }
        assert_eq!(seen, [0, 1, 2, 3, 4, 5, 6, 7, 0]);
        // out of range (the engine clamps, so it never reports it) restarts at off
        assert_eq!(next_auto_hard_cut(200), 0);
    }

    fn parse(args: &[&str]) -> Args {
        use clap::Parser;
        Args::try_parse_from(std::iter::once("lactea").chain(args.iter().copied())).unwrap()
    }

    /// A `--preset` that does not exist used to open a black window that retried every frame and
    /// exited 0; it is now rejected before a window exists.
    #[test]
    fn missing_preset_or_dir_is_a_usage_error() {
        let e = check_inputs(&parse(&["--preset", "/nonexistent/x.milk"])).unwrap_err();
        assert_eq!(e, "--preset /nonexistent/x.milk: no such file");
        let e = check_inputs(&parse(&["--dir", "/nonexistent"])).unwrap_err();
        assert_eq!(e, "--dir /nonexistent: no such directory");
        let here = std::env::temp_dir();
        let here = here.to_str().unwrap();
        assert!(check_inputs(&parse(&["--dir", here])).is_ok());
        assert!(check_inputs(&parse(&[])).is_ok());
    }

    /// `--deterministic` promises a run that is a pure function of its inputs; an unreadable WAV
    /// must not degrade to wall-clock time.
    #[test]
    fn unreadable_audio_wav_or_file_is_an_error() {
        let wav = parse(&["--deterministic", "--audio-wav", "/nonexistent/a.wav"]);
        let e = AudioFeed::open(&wav).err().expect("must fail");
        assert!(e.starts_with("--audio-wav: "), "{e}");
        let file = parse(&["--audio-file", "/nonexistent/a.mp3"]);
        let e = AudioFeed::open(&file).err().expect("must fail");
        assert!(e.starts_with("--audio-file: "), "{e}");
        assert!(matches!(
            AudioFeed::open(&parse(&["--no-audio"])),
            Ok(AudioFeed::Silent)
        ));
    }
}
