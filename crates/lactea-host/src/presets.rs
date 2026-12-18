//! Finding preset files on disk and feeding them to a [`lactea::Playlist`]
//! (`projectm_playlist_add_path` / `projectm_playlist_insert_path`). The playlist itself is pure
//! data; the directory walk lives here.

use lactea::Playlist;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Does `path` name a preset file? `.milk` and `.prjm` always; the MilkDrop 3 double preset
/// `.milk2` only with `milk2` (only the MilkDrop 3 compat modes can play it). Extensions are matched
/// case-insensitively.
pub fn is_preset_file(path: &Path, milk2: bool) -> bool {
    path.extension().and_then(|x| x.to_str()).is_some_and(|x| {
        x.eq_ignore_ascii_case("milk")
            || x.eq_ignore_ascii_case("prjm")
            || (milk2 && x.eq_ignore_ascii_case("milk2"))
    })
}

/// Preset files (`.milk`, `.prjm`, `.milk2`) in `dir`, also below its subdirectories with
/// `recursive`, sorted by path so the playlist order does not depend on the filesystem. See
/// [`scan_preset_files`].
pub fn scan_presets(dir: &Path, recursive: bool) -> Vec<PathBuf> {
    scan_preset_files(dir, recursive, true)
}

/// [`scan_presets`] with `.milk2` optional. A directory is visited once (by canonical path), so
/// symlink loops and aliases cannot blow the scan up; unreadable directories are skipped. A `dir`
/// that is not a readable directory gives an empty list.
pub fn scan_preset_files(dir: &Path, recursive: bool, milk2: bool) -> Vec<PathBuf> {
    fn walk(
        dir: &Path,
        recursive: bool,
        milk2: bool,
        visited: &mut HashSet<PathBuf>,
        out: &mut Vec<PathBuf>,
    ) {
        let canon = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        if !visited.insert(canon) {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                if recursive {
                    walk(&p, recursive, milk2, visited, out);
                }
            } else if is_preset_file(&p, milk2) && p.is_file() {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(dir, recursive, milk2, &mut HashSet::new(), &mut files);
    files.sort();
    files
}

/// Folders where a projectM or lactea preset pack is conventionally installed, most specific
/// first. They are candidates: the caller keeps the ones that exist.
///
/// On Linux and the BSDs that is `lactea/presets` and `projectM/presets` below every entry of
/// `$XDG_DATA_DIRS` (default `/usr/local/share:/usr/share`; a Flatpak puts `/app/share` there, so a
/// bundled pack is found), then the fixed projectM locations. macOS adds the Homebrew prefix.
/// Windows has no convention, so the list is empty and the host must be given a folder.
pub fn system_preset_dirs() -> Vec<PathBuf> {
    system_preset_dirs_in(std::env::var_os("XDG_DATA_DIRS").as_deref())
}

fn system_preset_dirs_in(xdg_data_dirs: Option<&std::ffi::OsStr>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        return dirs;
    }
    let mut add = |d: PathBuf| {
        if !dirs.contains(&d) {
            dirs.push(d);
        }
    };
    if cfg!(not(target_vendor = "apple")) {
        let xdg = xdg_data_dirs.filter(|v| !v.is_empty());
        let xdg = xdg.unwrap_or(std::ffi::OsStr::new("/usr/local/share:/usr/share"));
        // Relative entries are invalid per the XDG spec and would depend on the working directory.
        for base in std::env::split_paths(xdg).filter(|p| p.is_absolute()) {
            add(base.join("lactea/presets"));
            add(base.join("projectM/presets"));
        }
    }
    for fixed in [
        "/usr/share/projectM/presets",
        "/usr/local/share/projectM/presets",
        "/opt/homebrew/share/projectM/presets",
    ] {
        add(PathBuf::from(fixed));
    }
    dirs
}

/// Directory scanning for [`Playlist`] (the library crate cannot touch the filesystem).
pub trait PlaylistFs {
    /// `projectm_playlist_add_path`: appends the presets [`scan_presets`] finds in `dir`, in sorted
    /// order. Returns how many the playlist accepted (its filter and `allow_duplicates` apply).
    /// Files whose path is not valid UTF-8 cannot be named in a playlist: they are skipped with a
    /// warning (`log`).
    fn add_path(&mut self, dir: &Path, recursive: bool, allow_duplicates: bool) -> u32;

    /// `projectm_playlist_insert_path`: like [`PlaylistFs::add_path`] but the first accepted
    /// preset goes to `index` ([`lactea::INSERT_AT_END`] appends) and the rest follow it.
    fn insert_path(
        &mut self,
        dir: &Path,
        index: u32,
        recursive: bool,
        allow_duplicates: bool,
    ) -> u32;
}

impl PlaylistFs for Playlist {
    fn add_path(&mut self, dir: &Path, recursive: bool, allow_duplicates: bool) -> u32 {
        self.insert_path(dir, lactea::INSERT_AT_END, recursive, allow_duplicates)
    }

    fn insert_path(
        &mut self,
        dir: &Path,
        index: u32,
        recursive: bool,
        allow_duplicates: bool,
    ) -> u32 {
        let names: Vec<String> = scan_presets(dir, recursive)
            .iter()
            .filter_map(|p| {
                // A playlist holds UTF-8 names; a lossy copy would name a file that does not exist.
                let name = p.to_str();
                if name.is_none() {
                    log::warn!("skipping preset with a non-UTF-8 path: {}", p.display());
                }
                name.map(str::to_owned)
            })
            .collect();
        self.insert_presets(&names, index, allow_duplicates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> PathBuf {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "lactea-host-presets-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("sub")).unwrap();
        for f in ["b.milk", "a.PRJM", "c.milk2", "notes.txt", "sub/d.milk"] {
            std::fs::write(d.join(f), b"").unwrap();
        }
        d
    }

    fn names(v: &[PathBuf], root: &Path) -> Vec<String> {
        v.iter()
            .map(|p| {
                p.strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect()
    }

    #[cfg(all(unix, not(target_vendor = "apple")))]
    #[test]
    fn system_dirs_follow_xdg_data_dirs() {
        use std::ffi::OsStr;
        let dirs = system_preset_dirs_in(Some(OsStr::new("/app/share:rel/share:/usr/share")));
        let p = |s: &str| PathBuf::from(s);
        assert_eq!(
            dirs,
            [
                p("/app/share/lactea/presets"),
                p("/app/share/projectM/presets"),
                p("/usr/share/lactea/presets"),
                // listed once although the fixed list names it too
                p("/usr/share/projectM/presets"),
                p("/usr/local/share/projectM/presets"),
                p("/opt/homebrew/share/projectM/presets"),
            ]
        );
        // unset and empty both mean the spec's default
        assert_eq!(
            system_preset_dirs_in(None),
            system_preset_dirs_in(Some(OsStr::new("")))
        );
        assert_eq!(
            system_preset_dirs_in(None)[0],
            p("/usr/local/share/lactea/presets")
        );
    }

    #[test]
    fn scan_honours_recursion_and_extensions() {
        let d = tree();
        assert_eq!(
            names(&scan_presets(&d, false), &d),
            ["a.PRJM", "b.milk", "c.milk2"]
        );
        assert_eq!(
            names(&scan_presets(&d, true), &d),
            ["a.PRJM", "b.milk", "c.milk2", "sub/d.milk"]
        );
        assert_eq!(
            names(&scan_preset_files(&d, true, false), &d),
            ["a.PRJM", "b.milk", "sub/d.milk"]
        );
        assert!(scan_presets(&d.join("missing"), true).is_empty());
        let _ = std::fs::remove_dir_all(d);
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_preset_paths_are_skipped_not_mangled() {
        use std::os::unix::ffi::OsStrExt;
        let d = tree();
        let odd = d.join(std::ffi::OsStr::from_bytes(b"bad-\xff.milk"));
        // some filesystems (macOS) refuse such names: nothing to test there
        if std::fs::write(&odd, b"").is_err() {
            let _ = std::fs::remove_dir_all(d);
            return;
        }
        // the scan itself returns the real path
        assert!(scan_presets(&d, false).contains(&odd));
        let mut p = Playlist::new(1);
        assert_eq!(p.add_path(&d, false, false), 3);
        assert!(p.items().iter().all(|i| Path::new(i).is_file()));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn add_and_insert_path_follow_playlist_rules() {
        let d = tree();
        let mut p = Playlist::new(1);
        assert_eq!(p.add_path(&d, false, false), 3);
        // the same files again are duplicates
        assert_eq!(p.add_path(&d, true, false), 1);
        assert_eq!(p.len(), 4);
        assert_eq!(p.add_path(&d, false, true), 3);

        let mut q = Playlist::new(1);
        q.add_preset("first", false);
        q.add_preset("last", false);
        assert_eq!(q.insert_path(&d, 1, true, false), 4);
        let items = names(
            &q.items()
                .iter()
                .skip(1)
                .take(4)
                .map(PathBuf::from)
                .collect::<Vec<_>>(),
            &d,
        );
        assert_eq!(items, ["a.PRJM", "b.milk", "c.milk2", "sub/d.milk"]);
        assert_eq!(q.item(0), Some("first"));
        assert_eq!(q.item(5), Some("last"));

        q.set_filter(vec!["-*.milk2".into()]);
        assert_eq!(q.insert_path(&d, 0, true, true), 3);
        let _ = std::fs::remove_dir_all(d);
    }
}
