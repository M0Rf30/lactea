//! Preset packs (`lactea_host::packs`) as a default preset source of the app.

use crate::cli::{Args, VisualizerKind};
use crate::presets::{self, PresetEntry};
use lactea_host::packs::{Catalog, PackStore, UreqFetch};
use std::path::PathBuf;

/// Add the presets of the installed packs to `list`, first downloading the default packs when
/// there is nothing to play at all (`PackStore::ensure_defaults`). Only applies to the default
/// sources: an explicit `--preset` or `--dir` means the user chose what to play. Returns the
/// texture folders of the installed packs.
pub(crate) fn add_pack_presets(args: &Args, list: &mut Vec<PresetEntry>) -> Vec<PathBuf> {
    if !args.dir.is_empty() || args.preset.is_some() {
        return Vec::new();
    }
    let Some(root) = PackStore::default_root() else {
        return Vec::new();
    };
    let store = PackStore::new(root);
    let milk2 = args.compat.lists_milk2();
    for d in store.preset_dirs() {
        presets::append_unique(list, presets::scan_dir(&d, milk2));
    }
    // The oscilloscope plays no presets, so there is nothing to fetch for it.
    if !args.no_download && args.visualizer != VisualizerKind::Scope {
        let mut last_pct = u64::MAX;
        let mut progress = |done: u64, total: Option<u64>| {
            let Some(pct) = total.filter(|t| *t > 0).map(|t| done * 100 / t / 25 * 25) else {
                return;
            };
            if pct != last_pct {
                last_pct = pct;
                log::info!("no presets found, downloading the default preset pack: {pct}%");
            }
        };
        match store.ensure_defaults(
            &Catalog::builtin(),
            !list.is_empty(),
            &UreqFetch,
            &mut progress,
        ) {
            Ok(new) => {
                for p in &new {
                    log::info!("installed preset pack {} at {}", p.id, p.dir.display());
                    for d in &p.preset_dirs {
                        presets::append_unique(list, presets::scan_dir(d, milk2));
                    }
                }
            }
            Err(e) => log::warn!("could not install the default preset packs: {e}"),
        }
    }
    store.texture_dirs()
}
