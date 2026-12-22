//! Loading the user's own MilkDrop 3 shader cache (`<MilkDrop3>/cache/shaders3.{bin,dat}`) for
//! [`lactea::EngineConfig::md3_shader_cache`]. The files are only read; nothing is written.

use lactea::Md3ShaderCache;
use lactea_preset::{MD3_CACHE_DATA_FILE, MD3_CACHE_INDEX_FILE};
use std::io;
use std::path::{Path, PathBuf};

/// Read and parse the cache files of `dir`. Errors name the offending path.
pub fn load_md3_cache(dir: &Path) -> io::Result<Md3ShaderCache> {
    let read = |name: &str| {
        let path = dir.join(name);
        std::fs::read(&path)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
    };
    let index = read(MD3_CACHE_INDEX_FILE)?;
    let data = read(MD3_CACHE_DATA_FILE)?;
    Md3ShaderCache::parse(&index, data).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {e}", dir.display()),
        )
    })
}

/// The first `<ancestor>/cache` holding both cache files, walking up from `start` (a preset file or directory,
/// itself included): MilkDrop 3 keeps `presets/` next to `cache/`.
pub fn find_md3_cache_dir(start: &Path) -> Option<PathBuf> {
    find_from(&std::env::current_dir().ok()?, start)
}

/// [`find_md3_cache_dir`] with `start` taken relative to `cwd`: a relative path's own ancestors stop at "", so
/// `a.milk` given from inside `presets/` must still reach `../cache`.
fn find_from(cwd: &Path, start: &Path) -> Option<PathBuf> {
    cwd.join(start).ancestors().find_map(|a| {
        let dir = a.join("cache");
        (dir.join(MD3_CACHE_INDEX_FILE).is_file() && dir.join(MD3_CACHE_DATA_FILE).is_file())
            .then_some(dir)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lactea-md3-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn discovery_walks_up_to_cache_next_to_presets() {
        let root = scratch("find");
        let presets = root.join("Milkdrop3/presets/deep");
        let cache = root.join("Milkdrop3/cache");
        std::fs::create_dir_all(&presets).unwrap();
        std::fs::create_dir_all(&cache).unwrap();
        assert_eq!(find_md3_cache_dir(&presets), None);
        std::fs::write(cache.join(MD3_CACHE_INDEX_FILE), b"").unwrap();
        assert_eq!(find_md3_cache_dir(&presets), None, "needs both files");
        std::fs::write(cache.join(MD3_CACHE_DATA_FILE), b"").unwrap();
        assert_eq!(find_md3_cache_dir(&presets), Some(cache.clone()));
        assert_eq!(
            find_md3_cache_dir(&presets.join("a.milk")),
            Some(cache.clone())
        );
        // a bare file name given from inside `presets/deep`
        assert_eq!(find_from(&presets, Path::new("a.milk")), Some(cache));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_roundtrip_and_error_names_path() {
        let root = scratch("load");
        let (idx, dat) =
            Md3ShaderCache::build(&[(7, lactea_preset::Md3ShaderKind::Pixel, &[1, 2, 3, 4][..])]);
        std::fs::write(root.join(MD3_CACHE_INDEX_FILE), idx).unwrap();
        std::fs::write(root.join(MD3_CACHE_DATA_FILE), dat).unwrap();
        assert_eq!(load_md3_cache(&root).unwrap().len(), 1);
        let missing = root.join("nope");
        let err = load_md3_cache(&missing).unwrap_err().to_string();
        assert!(err.contains("nope"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
