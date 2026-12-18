//! `.wave` / `.shape` import and export on the loaded preset (MD3 3.37, docs/md3.md
//! "`.wave` / `.shape` files and the MD3 `.milk` writer").
//!
//! Import edits the source [`Preset`] of the preset on screen and rebuilds its whole runtime
//! (expression contexts, init code, q/t, waves, shapes, shaders), which is what MD3 does after an
//! import. It is not a preset change: no soft cut, the clock keeps running, and the preset's own
//! renderer keeps its feedback image, so the picture is not blanked.

use super::{Engine, LastFrame, Slot};
use crate::{EngineError, PresetReport};
use lactea_preset::{
    ParseError, Preset, export_shape_file, export_wave_file, import_shape_file, import_wave_file,
};

impl Engine {
    /// Import a `.wave` file into custom-wave slot `slot` of the loaded preset and recompile the
    /// preset (init code re-runs, q/t reset). MD3 sends a dropped `.wave` file to slot 8.
    ///
    /// Keys missing from the file keep the slot's values; its code is replaced
    /// (see [`lactea_preset::import_wave_file`]). The target is the incoming preset during a soft
    /// cut, else the active one. On error (no preset loaded, bad slot, unparsable input, code that
    /// does not compile) the preset is left as it was.
    ///
    /// The rebuild goes through the regular load path with the modified preset serialised by the
    /// lossless [`Preset::to_milk`]; compile or shader problems are reported in the returned
    /// [`PresetReport`] exactly like [`Engine::load_preset`].
    pub fn import_custom_wave(
        &mut self,
        slot: usize,
        bytes: &[u8],
    ) -> Result<PresetReport, EngineError> {
        self.import_custom(|p| import_wave_file(p, slot, bytes))
    }

    /// Import a `.shape` file into custom-shape slot `slot`; see [`Engine::import_custom_wave`].
    /// MD3 sends a dropped `.shape` file to slot 8.
    pub fn import_custom_shape(
        &mut self,
        slot: usize,
        bytes: &[u8],
    ) -> Result<PresetReport, EngineError> {
        self.import_custom(|p| import_shape_file(p, slot, bytes))
    }

    /// The `.wave` file text of custom-wave slot `slot` of the loaded preset (the incoming one
    /// during a soft cut); `None` when nothing is loaded or `slot >= 16`.
    pub fn export_custom_wave(&self, slot: usize) -> Option<String> {
        export_wave_file(&self.shown_slot()?.loaded.preset, slot)
    }

    /// The `.shape` file text of custom-shape slot `slot`; see [`Engine::export_custom_wave`].
    pub fn export_custom_shape(&self, slot: usize) -> Option<String> {
        export_shape_file(&self.shown_slot()?.loaded.preset, slot)
    }

    fn shown_slot(&self) -> Option<&Slot> {
        self.incoming.as_ref().or(self.active.as_ref())
    }

    fn import_custom(
        &mut self,
        apply: impl FnOnce(&mut Preset) -> Result<(), ParseError>,
    ) -> Result<PresetReport, EngineError> {
        let into_incoming = self.incoming.is_some();
        let target = if into_incoming {
            &mut self.incoming
        } else {
            &mut self.active
        };
        let mut slot = target.take().ok_or(EngineError::NoPreset)?;
        let result = self.rebuild(&mut slot, apply);
        // the build path never touches `active` / `incoming`, so putting the slot back restores the engine
        let target = if into_incoming {
            &mut self.incoming
        } else {
            &mut self.active
        };
        *target = Some(slot);
        result
    }

    fn rebuild(
        &mut self,
        slot: &mut Slot,
        apply: impl FnOnce(&mut Preset) -> Result<(), ParseError>,
    ) -> Result<PresetReport, EngineError> {
        let mut preset = slot.loaded.preset.clone();
        apply(&mut preset)?;
        let text = preset.to_milk();
        let name = slot.loaded.name.clone();
        // an import that does not compile is refused rather than silently running without its code
        self.strict_code = true;
        let built = self.build_loaded(text.as_bytes(), &name, &mut slot.renderer, true);
        self.strict_code = false;
        let (mut loaded, report) = built?;
        // the clock keeps running: the rebuilt preset continues the old one's time, frame count and base-value slide
        loaded.start_time = slot.loaded.start_time;
        loaded.frames = slot.loaded.frames;
        loaded.floats = std::mem::take(&mut slot.loaded.floats);
        slot.loaded = loaded;
        slot.last = LastFrame::default();
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Engine, EngineConfig, FrameClock, Transition};

    #[test]
    fn import_keeps_the_running_clock_of_the_preset() {
        let Some((device, queue)) = lactea_testutil::gpu() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let mut e = Engine::new(
            &device,
            &queue,
            EngineConfig {
                width: 32,
                height: 24,
                mesh: [8, 8],
                ..Default::default()
            },
        )
        .unwrap();
        e.load_preset(
            b"MILKDROP_PRESET_VERSION=100\nfDecay=1\n",
            "p",
            Transition::Cut,
        )
        .unwrap();
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 32,
                height: 24,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());
        for n in 0..5u32 {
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
        let (start, frames) = {
            let l = &e.active.as_ref().unwrap().loaded;
            (l.start_time, l.frames)
        };
        assert_eq!(frames, 5);
        let wave = b"wavecode_0_enabled=1\nwavecode_0_samples=32\n";
        e.import_custom_wave(0, wave).unwrap();
        let l = &e.active.as_ref().unwrap().loaded;
        assert_eq!((l.start_time, l.frames), (start, frames));
    }
}
