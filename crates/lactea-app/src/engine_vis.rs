//! Adapter from the MilkDrop engine (crate `lactea`) to the shell's [`Visualizer`] trait.

use lactea::{Compat, Engine, EngineConfig, FrameClock, PresetReport, ShaderOutcome, Transition};
use lactea_host::DirTextures;

use crate::cli::CompatArg;
use crate::visualizer::{Change, Prepared, PresetPreparer, Visualizer};

/// Run-level engine settings that come from the command line.
pub struct EngineOptions {
    pub seed: u32,
    pub fps: u32,
    /// Auto-advance period in seconds (`progress` = elapsed / this); 0 = never rotates.
    pub preset_duration: f64,
    pub compat: CompatArg,
    pub mesh: (u32, u32),
    pub flash_limit: Option<f32>,
    pub render_scale: f32,
    pub keep_feedback_on_resize: bool,
    /// Initial MD3 `AutoHardCutMode` (0..=7; acts only with `--compat milkdrop3`).
    pub auto_hard_cut_mode: u8,
    pub shader_overrides: std::collections::HashMap<u64, lactea::ShaderOverride>,
    pub md3_shader_cache: Option<std::sync::Arc<lactea::Md3ShaderCache>>,
}

pub struct EngineVisualizer {
    engine: Engine,
}

impl EngineVisualizer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        sample_rate: u32,
        textures: DirTextures,
        opts: &EngineOptions,
    ) -> Result<Self, String> {
        if !opts.mesh.0.is_multiple_of(2)
            || !opts.mesh.1.is_multiple_of(2)
            || opts.mesh.0 < 2
            || opts.mesh.1 < 2
        {
            return Err(format!(
                "--mesh {}x{}: both dimensions must be even and >= 2",
                opts.mesh.0, opts.mesh.1
            ));
        }
        let cfg = EngineConfig {
            width: size.0,
            height: size.1,
            mesh: [opts.mesh.0, opts.mesh.1],
            seed: opts.seed as u64,
            compat: match opts.compat {
                // the mode before the first load; every load then resolves it from the preset
                CompatArg::Auto | CompatArg::Projectm => Compat::ProjectM,
                CompatArg::Milkdrop2 => Compat::MilkDrop2,
                CompatArg::Milkdrop3 => Compat::MilkDrop3,
            },
            auto_compat: opts.compat == CompatArg::Auto,
            output_format: format,
            sample_rate,
            fps: opts.fps,
            // 0 = never rotates: the engine's default (1e9 s) behaves like a locked preset.
            preset_duration: if opts.preset_duration > 0.0 {
                opts.preset_duration
            } else {
                1e9
            },
            auto_hard_cut_mode: opts.auto_hard_cut_mode,
            shader_overrides: opts.shader_overrides.clone(),
            md3_shader_cache: opts.md3_shader_cache.clone(),
            flash_limit: opts.flash_limit,
            render_scale: opts.render_scale,
            keep_feedback_on_resize: opts.keep_feedback_on_resize,
            ..Default::default()
        };
        let mut engine = Engine::new(device, queue, cfg).map_err(|e| e.to_string())?;
        engine.set_texture_provider(Box::new(textures));
        engine.set_preset_switch_failed_callback(Some(|f: &lactea::SwitchFailure| {
            log::debug!(
                "engine: preset switch failed for '{}': {}",
                f.name,
                f.message
            );
        }));
        Ok(Self { engine })
    }
}

fn log_report(r: &PresetReport) {
    let outcome = |o: ShaderOutcome| format!("{o:?}");
    log::debug!(
        "preset '{}': psversion {}, warp {}, comp {}",
        r.name,
        r.preset_version,
        outcome(r.warp),
        outcome(r.comp)
    );
    for w in &r.warnings {
        log::debug!("preset '{}': {w}", r.name);
    }
    for f in &r.shader_fallbacks {
        log::warn!(
            "preset '{}': {:?} shader replaced by {} ({})",
            r.name,
            f.pass,
            f.fallback,
            f.reason
        );
    }
    if !r.unresolved_textures.is_empty() {
        log::warn!(
            "preset '{}': missing textures: {}",
            r.name,
            r.unresolved_textures.join(", ")
        );
    }
}

impl EngineVisualizer {
    /// Log a finished load and turn its error into the host's skip reason.
    fn finish_load(
        &self,
        result: Result<lactea::PresetReport, lactea::EngineError>,
    ) -> Result<(), String> {
        match result {
            Ok(report) => {
                log_report(&report);
                if let Some(d) = self.engine.double_preset_info() {
                    log::debug!(
                        "double preset '{}': {} (direction {}) held at {}, {} + {}",
                        d.name,
                        d.pattern,
                        d.direction,
                        d.progress,
                        d.name1.as_deref().unwrap_or("?"),
                        d.name2.as_deref().unwrap_or("?")
                    );
                }
                Ok(())
            }
            Err(e) => Err(e.to_string()),
        }
    }
}

fn transition_of(change: Change) -> Transition {
    match change {
        Change::Cut => Transition::Cut,
        Change::Soft { seconds } => Transition::Soft { seconds },
    }
}

struct EnginePreparer(lactea::Preparer);

impl PresetPreparer for EnginePreparer {
    fn prepare(&self, bytes: &[u8], name: &str) -> Result<Prepared, String> {
        // built once; the first soft cut would otherwise stall on them
        self.0.prepare_transitions();
        self.0
            .prepare(bytes, name)
            .map(|p| Box::new(p) as Prepared)
            .map_err(|e| e.to_string())
    }
}

impl Visualizer for EngineVisualizer {
    fn load_preset(&mut self, bytes: &[u8], name: &str, change: Change) -> Result<(), String> {
        let result = self.engine.load_preset(bytes, name, transition_of(change));
        self.finish_load(result)
    }

    fn preparer(&self) -> Option<Box<dyn PresetPreparer>> {
        Some(Box::new(EnginePreparer(self.engine.preparer())))
    }

    fn load_prepared(&mut self, prepared: Prepared, change: Change) -> Result<(), String> {
        let prepared = prepared
            .downcast::<lactea::PreparedPreset>()
            .map_err(|_| "prepared preset of another visualizer".to_string())?;
        let result = self.engine.load_prepared(*prepared, transition_of(change));
        self.finish_load(result)
    }

    fn load_idle(&mut self) -> Result<(), String> {
        match self.engine.load_idle_preset() {
            Ok(report) => {
                log::info!("no preset could be loaded: showing the built-in idle preset");
                log_report(&report);
                Ok(())
            }
            Err(e) => Err(format!("idle preset: {e}")),
        }
    }

    fn push_pcm(&mut self, interleaved: &[f32], channels: usize) {
        self.engine.push_pcm_f32(interleaved, channels);
    }

    fn set_sample_rate(&mut self, sample_rate: u32) {
        self.engine.set_sample_rate(sample_rate);
    }

    fn dump_stages(&mut self) -> Vec<(String, u32, u32, Vec<u8>)> {
        // the warped stage is a per-frame copy the engine only keeps once asked: from the next frame on
        self.engine.set_capture_stages(true);
        let mut out = Vec::new();
        for st in lactea::Stage::ALL {
            match self.engine.debug_image(st) {
                Ok(i) => out.push((i.stage.dir().to_string(), i.width, i.height, i.rgba)),
                Err(e) => log::warn!("debug stage {} not available yet: {e}", st.dir()),
            }
        }
        out
    }

    fn render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        time: f64,
        frame: u32,
    ) {
        self.engine
            .render(encoder, view, FrameClock { time, frame });
    }

    fn resize(&mut self, w: u32, h: u32) {
        if let Err(e) = self.engine.resize(w, h) {
            log::warn!("engine resize to {w}x{h} failed: {e}");
        }
    }

    fn take_auto_cuts(&mut self) -> u32 {
        self.engine.take_auto_cuts()
    }

    fn set_auto_hard_cut_mode(&mut self, mode: u8) {
        self.engine.set_auto_hard_cut_mode(mode);
    }

    fn auto_hard_cut_mode(&self) -> Option<u8> {
        // Unsupported compat modes store the mode but never act on it; under auto the mode is the
        // resolved one (`config().compat` is not).
        self.engine
            .current_compat()
            .rules()
            .md3_auto_hard_cut
            .then(|| self.engine.auto_hard_cut_mode())
    }

    fn current_compat(&self) -> Option<CompatArg> {
        Some(match self.engine.current_compat() {
            Compat::ProjectM => CompatArg::Projectm,
            Compat::MilkDrop2 => CompatArg::Milkdrop2,
            Compat::MilkDrop3 => CompatArg::Milkdrop3,
        })
    }

    fn set_loaded_preset_duration(&mut self, seconds: f64) {
        self.engine.set_loaded_preset_duration(seconds);
    }

    fn set_mouse(&mut self, position: Option<[f32; 2]>, left_down: bool) {
        self.engine.set_mouse(lactea::MouseState {
            position,
            left_down,
        });
    }
}
