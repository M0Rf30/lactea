//! Downloadable preset packs. A [`Catalog`] lists packs, each a GitHub repository pinned to one
//! commit and to the SHA-256 of its tarball; a [`PackStore`] installs them into a folder the host
//! chooses (`<root>/<id>/`). After that the presets and textures are ordinary directories, so the
//! usual scans ([`crate::scan_presets`], [`crate::DirTextures`]) work offline.
//!
//! The download goes through the [`Fetch`] trait, so the host picks the HTTP client; with the
//! `packs-ureq` feature [`UreqFetch`] is one. Nothing here runs unless the host calls it: the engine
//! and the default features never touch the network.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

const BUILTIN_CATALOG: &str = include_str!("../packs/catalog.toml");

/// Name of the metadata file in every installed pack folder.
const PACK_FILE: &str = "pack.toml";

/// Why a catalog, an install or a removal failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum PackError {
    /// A filesystem operation failed; the string says which.
    Io(String, io::Error),
    /// A catalog or `pack.toml` is not valid TOML of the expected shape.
    Parse(String),
    /// The download failed (the [`Fetch`] implementation's message).
    Fetch(String),
    /// The downloaded archive does not hash to the catalog's `sha256`.
    Checksum { expected: String, actual: String },
    /// The archive has a link, a device, an absolute or `..` path, or no single top-level folder.
    UnsafeArchive(String),
    /// A [`PackSpec`] cannot be installed: unusable id or sub-path, or a sub-path the archive lacks.
    InvalidSpec(String),
    /// No pack with that id is installed.
    NotInstalled(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackError::Io(what, e) => write!(f, "{what}: {e}"),
            PackError::Parse(e) => write!(f, "invalid pack metadata: {e}"),
            PackError::Fetch(e) => write!(f, "download failed: {e}"),
            PackError::Checksum { expected, actual } => {
                write!(f, "checksum mismatch: expected {expected}, got {actual}")
            }
            PackError::UnsafeArchive(e) => write!(f, "unsafe archive: {e}"),
            PackError::InvalidSpec(e) => write!(f, "invalid pack: {e}"),
            PackError::NotInstalled(id) => write!(f, "pack `{id}` is not installed"),
        }
    }
}

impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PackError::Io(_, e) => Some(e),
            _ => None,
        }
    }
}

/// `map_err` adapter; the message is built only on failure, which matters in the per-file loop.
fn io_err(what: impl FnOnce() -> String) -> impl FnOnce(io::Error) -> PackError {
    move |e| PackError::Io(what(), e)
}

/// One downloadable pack.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct PackSpec {
    /// Folder name under the store root, and the name used on command lines: `[A-Za-z0-9._-]`,
    /// not starting with `.`.
    pub id: String,
    pub name: String,
    pub description: String,
    /// `owner/name` on GitHub.
    pub repo: String,
    /// Full commit sha the archive is taken at.
    pub rev: String,
    /// Hex SHA-256 of the tarball at [`archive_url`](Self::archive_url).
    pub sha256: String,
    pub license: String,
    pub homepage: String,
    /// Download size in bytes, for UIs.
    #[serde(default)]
    pub size: Option<u64>,
    /// Folders of the archive that hold presets. In a catalog a single string is accepted too;
    /// `""` or `[]` means the archive root.
    #[serde(default, deserialize_with = "one_or_many")]
    pub presets: Vec<String>,
    /// Folders of the archive that hold textures the presets use.
    #[serde(default)]
    pub textures: Vec<String>,
    /// Folders of the archive that are not installed (sources, previews and the like that would
    /// otherwise show up in a scan of a `presets` folder).
    #[serde(default)]
    pub exclude: Vec<String>,
    /// Installed on first run when a host finds no presets at all ([`PackStore::ensure_defaults`]).
    #[serde(default)]
    pub default: bool,
}

impl PackSpec {
    /// The pinned tarball: GitHub's codeload endpoint serves the same bytes for a commit sha
    /// every time, which is what the `sha256` pins.
    pub fn archive_url(&self) -> String {
        format!(
            "https://codeload.github.com/{}/tar.gz/{}",
            self.repo, self.rev
        )
    }

    fn validate(&self) -> Result<(), PackError> {
        check_id(&self.id)?;
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(PackError::InvalidSpec(format!(
                "{}: sha256 is not 64 hex digits",
                self.id
            )));
        }
        self.presets
            .iter()
            .chain(&self.textures)
            .chain(&self.exclude)
            .try_for_each(|t| check_subpath(t))
    }
}

/// A set of packs, normally [`Catalog::builtin`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Catalog {
    pub packs: Vec<PackSpec>,
}

impl Catalog {
    /// Parse a catalog (`[[packs]]` tables with the [`PackSpec`] fields). Ids must be unique.
    pub fn parse(toml: &str) -> Result<Catalog, PackError> {
        let catalog: Catalog = toml::from_str(toml).map_err(|e| PackError::Parse(e.to_string()))?;
        for (i, p) in catalog.packs.iter().enumerate() {
            p.validate()?;
            if catalog.packs[..i].iter().any(|q| q.id == p.id) {
                return Err(PackError::InvalidSpec(format!("duplicate id `{}`", p.id)));
            }
        }
        Ok(catalog)
    }

    /// The catalog shipped in the crate (`packs/catalog.toml`).
    pub fn builtin() -> Catalog {
        // The file is compiled into the crate and a test parses it: a failure is a packaging bug,
        // not something a caller can cause.
        Catalog::parse(BUILTIN_CATALOG).expect("built-in pack catalog is valid")
    }

    pub fn get(&self, id: &str) -> Option<&PackSpec> {
        self.packs.iter().find(|p| p.id == id)
    }

    /// Packs marked `default = true`.
    pub fn defaults(&self) -> impl Iterator<Item = &PackSpec> {
        self.packs.iter().filter(|p| p.default)
    }
}

/// Downloads one URL. Hosts implement it with their HTTP client; [`UreqFetch`] is one.
pub trait Fetch {
    /// Stream the body of `url` into `sink`; call `progress(bytes_done, total_if_known)` after each
    /// chunk. Errors are a human-readable message.
    fn fetch(
        &self,
        url: &str,
        sink: &mut dyn Write,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(), String>;
}

/// An installed pack, as recorded in `<root>/<id>/pack.toml`.
#[derive(Clone, Debug)]
pub struct InstalledPack {
    pub id: String,
    pub rev: String,
    /// `<root>/<id>`.
    pub dir: PathBuf,
    /// Folders to scan for presets; the pack folder itself when the pack has no `presets` folders.
    pub preset_dirs: Vec<PathBuf>,
    pub texture_dirs: Vec<PathBuf>,
}

/// What `pack.toml` holds. The sub-paths are stored so an installed pack is usable without the
/// catalog that installed it (a later catalog may change or drop the entry).
#[derive(Serialize, Deserialize)]
struct PackMeta {
    id: String,
    rev: String,
    // Older stores wrote a single string.
    #[serde(default, deserialize_with = "one_or_many")]
    presets: Vec<String>,
    #[serde(default)]
    textures: Vec<String>,
}

/// A TOML string or list of strings; `""` is the same as an empty list (the archive root).
fn one_or_many<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(s) if s.is_empty() => Vec::new(),
        OneOrMany::One(s) => vec![s],
        OneOrMany::Many(v) => v,
    })
}

fn preset_dirs_of(dir: &Path, presets: &[String]) -> Vec<PathBuf> {
    if presets.is_empty() {
        vec![dir.to_path_buf()]
    } else {
        presets.iter().map(|p| dir.join(p)).collect()
    }
}

/// Packs installed below one root folder.
#[derive(Clone, Debug)]
pub struct PackStore {
    root: PathBuf,
}

impl PackStore {
    pub fn new(root: impl Into<PathBuf>) -> PackStore {
        PackStore { root: root.into() }
    }

    /// The conventional store folder, `lactea/packs` below the user's data directory
    /// (`$XDG_DATA_HOME` or `~/.local/share` on Linux and the BSDs, `~/Library/Application Support`
    /// on macOS, `%LOCALAPPDATA%` on Windows). `None` when the environment names no home.
    pub fn default_root() -> Option<PathBuf> {
        let base = if cfg!(windows) {
            PathBuf::from(std::env::var_os("LOCALAPPDATA")?)
        } else if cfg!(target_vendor = "apple") {
            PathBuf::from(std::env::var_os("HOME")?).join("Library/Application Support")
        } else {
            match std::env::var_os("XDG_DATA_HOME").filter(|v| Path::new(v).is_absolute()) {
                Some(d) => PathBuf::from(d),
                None => PathBuf::from(std::env::var_os("HOME")?).join(".local/share"),
            }
        };
        Some(base.join("lactea").join("packs"))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Every installed pack, sorted by id. Folders without a readable `pack.toml` (including the
    /// `.partial-*` / `.staging-*` leftovers of an interrupted install) are not packs and are skipped.
    pub fn installed(&self) -> Vec<InstalledPack> {
        let Ok(rd) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut packs: Vec<InstalledPack> = rd
            .flatten()
            .filter_map(|e| self.read_pack(&e.file_name()))
            .collect();
        packs.sort_by(|a, b| a.id.cmp(&b.id));
        packs
    }

    fn read_pack(&self, name: &OsString) -> Option<InstalledPack> {
        let name = name.to_str()?;
        check_id(name).ok()?;
        let dir = self.root.join(name);
        let meta: PackMeta = toml::from_str(&fs::read_to_string(dir.join(PACK_FILE)).ok()?).ok()?;
        // A pack.toml copied into another folder, or edited to point outside it, is not trusted.
        if meta.id != name {
            return None;
        }
        meta.presets
            .iter()
            .chain(&meta.textures)
            .try_for_each(|t| check_subpath(t))
            .ok()?;
        Some(InstalledPack {
            preset_dirs: preset_dirs_of(&dir, &meta.presets),
            texture_dirs: meta.textures.iter().map(|t| dir.join(t)).collect(),
            id: meta.id,
            rev: meta.rev,
            dir,
        })
    }

    /// Is `spec` installed at exactly its pinned revision?
    pub fn is_current(&self, spec: &PackSpec) -> bool {
        self.installed()
            .iter()
            .any(|p| p.id == spec.id && p.rev == spec.rev)
    }

    /// Download, verify and unpack `spec` into `<root>/<id>`, replacing an older install. The
    /// archive goes to `<root>/.partial-*`, is hashed while it downloads, unpacked into
    /// `<root>/.staging-*` (the single top-level folder stripped) and only then swapped in, so a
    /// failure at any step leaves the previous install untouched and no partial files behind.
    /// Installing a spec with a new `rev` is an update. Several processes may install the same pack at once: each works
    /// on files of its own, and one of the installs stays.
    pub fn install(
        &self,
        spec: &PackSpec,
        fetch: &dyn Fetch,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<InstalledPack, PackError> {
        spec.validate()?;
        // Only folders this store wrote are replaced (as in `remove`): a user's own folder of the
        // same name is refused before anything is touched.
        let existing = self.root.join(&spec.id);
        if existing.symlink_metadata().is_ok() && !existing.join(PACK_FILE).is_file() {
            return Err(PackError::InvalidSpec(format!(
                "{}: `{}` exists and is not an installed pack",
                spec.id,
                existing.display()
            )));
        }
        fs::create_dir_all(&self.root)
            .map_err(io_err(|| format!("creating {}", self.root.display())))?;

        self.remove_stale();
        let scratch = scratch_name(&spec.id);
        let partial = self.root.join(format!(".partial-{scratch}"));
        let staging = self.root.join(format!(".staging-{scratch}"));
        let old = self.root.join(format!(".old-{scratch}"));
        let dest = self.root.join(&spec.id);
        let _cleanup = Cleanup(vec![partial.clone(), staging.clone(), old.clone()]);

        let actual = {
            let file = File::create(&partial)
                .map_err(io_err(|| format!("creating {}", partial.display())))?;
            let mut sink = HashWriter {
                inner: io::BufWriter::new(file),
                hash: Sha256::new(),
            };
            fetch
                .fetch(&spec.archive_url(), &mut sink, progress)
                .map_err(PackError::Fetch)?;
            sink.inner
                .flush()
                .map_err(io_err(|| format!("writing {}", partial.display())))?;
            hex(&sink.hash.finalize())
        };
        let expected = spec.sha256.to_ascii_lowercase();
        if actual != expected {
            return Err(PackError::Checksum { expected, actual });
        }

        let file =
            File::open(&partial).map_err(io_err(|| format!("reading {}", partial.display())))?;
        fs::create_dir(&staging).map_err(io_err(|| format!("creating {}", staging.display())))?;
        extract(file, &staging, &spec.exclude)?;
        for sub in spec.presets.iter().chain(&spec.textures) {
            if !staging.join(sub).is_dir() {
                return Err(PackError::InvalidSpec(format!(
                    "{}: `{sub}` is not a folder of the archive",
                    spec.id
                )));
            }
        }
        let meta = PackMeta {
            id: spec.id.clone(),
            rev: spec.rev.clone(),
            presets: spec.presets.clone(),
            textures: spec.textures.clone(),
        };
        let text = toml::to_string(&meta).map_err(|e| PackError::Parse(e.to_string()))?;
        let meta_path = staging.join(PACK_FILE);
        fs::write(&meta_path, text)
            .map_err(io_err(|| format!("writing {}", meta_path.display())))?;

        // A non-empty directory cannot be renamed over, so the old install steps aside first and
        // comes back if the swap fails.
        let had_old = match fs::rename(&dest, &old) {
            Ok(()) => true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(PackError::Io(format!("replacing {}", dest.display()), e)),
        };
        if let Err(e) = fs::rename(&staging, &dest) {
            // Another process may have put its install there in between; the same revision is as good as ours.
            if !self.is_current(spec) {
                if had_old {
                    let _ = fs::rename(&old, &dest);
                }
                return Err(PackError::Io(format!("installing {}", dest.display()), e));
            }
        }
        Ok(InstalledPack {
            preset_dirs: preset_dirs_of(&dest, &spec.presets),
            texture_dirs: spec.textures.iter().map(|t| dest.join(t)).collect(),
            id: spec.id.clone(),
            rev: spec.rev.clone(),
            dir: dest,
        })
    }

    /// Remove what installs that crashed left behind (best effort). Younger files may belong to a running install.
    fn remove_stale(&self) {
        let now = unix_time().as_secs();
        for entry in fs::read_dir(&self.root).into_iter().flatten().flatten() {
            let name = entry.file_name();
            let started = name.to_str().and_then(|n| {
                let n = [".partial-", ".staging-", ".old-"]
                    .iter()
                    .find_map(|kind| n.strip_prefix(kind))?;
                // a name without a time is a leftover too
                Some(n.split('-').next()?.parse().unwrap_or(0))
            });
            if started.is_some_and(|t: u64| now.saturating_sub(t) > STALE_SECONDS) {
                let _ = remove_path(&entry.path());
            }
        }
    }

    /// Delete an installed pack.
    pub fn remove(&self, id: &str) -> Result<(), PackError> {
        check_id(id)?;
        let dir = self.root.join(id);
        // Only folders this store wrote: a user's own folder under the root is never deleted.
        if !dir.join(PACK_FILE).is_file() {
            return Err(PackError::NotInstalled(id.to_string()));
        }
        fs::remove_dir_all(&dir).map_err(io_err(|| format!("removing {}", dir.display())))
    }

    /// The first-run rule shared by every host: when the host found no presets of its own and no
    /// pack is installed, install every default pack of `catalog`; otherwise do nothing. A pack
    /// that fails stops the run with its error; the ones installed before it stay.
    pub fn ensure_defaults(
        &self,
        catalog: &Catalog,
        has_local_presets: bool,
        fetch: &dyn Fetch,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<Vec<InstalledPack>, PackError> {
        if has_local_presets || !self.installed().is_empty() {
            return Ok(Vec::new());
        }
        catalog
            .defaults()
            .map(|spec| self.install(spec, fetch, progress))
            .collect()
    }

    /// Every preset folder of every installed pack.
    pub fn preset_dirs(&self) -> Vec<PathBuf> {
        self.installed()
            .into_iter()
            .flat_map(|p| p.preset_dirs)
            .collect()
    }

    /// The texture folders of every installed pack.
    pub fn texture_dirs(&self) -> Vec<PathBuf> {
        self.installed()
            .into_iter()
            .flat_map(|p| p.texture_dirs)
            .collect()
    }
}

/// Age after which the working files of an install are leftovers: no download takes a day.
const STALE_SECONDS: u64 = 86_400;

fn unix_time() -> std::time::Duration {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
}

/// `<seconds>-<nanoseconds>-<process>-<count>-<id>`: the working files of one install. The time tells leftovers
/// ([`PackStore::remove_stale`]) and sandboxes that number their processes alike apart.
fn scratch_name(id: &str) -> String {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let now = unix_time();
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let process = std::process::id();
    format!(
        "{}-{}-{process}-{count}-{id}",
        now.as_secs(),
        now.subsec_nanos()
    )
}

fn check_id(id: &str) -> Result<(), PackError> {
    let ok = !id.is_empty()
        && !id.starts_with('.')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if ok {
        Ok(())
    } else {
        Err(PackError::InvalidSpec(format!(
            "`{id}` is not a usable pack id (letters, digits, `.`, `_`, `-`; no leading `.`)"
        )))
    }
}

/// Whether a path component starts with a drive (`C:`). In the middle of a path Windows reads it as an ordinary
/// name, but a path rebuilt from the components after it starts at that drive. Refused everywhere, so an archive is
/// accepted or not regardless of the platform.
fn names_a_drive(part: &std::ffi::OsStr) -> bool {
    matches!(part.as_encoded_bytes(), [d, b':', ..] if d.is_ascii_alphabetic())
}

/// A sub-path of a pack folder: relative, no `..` or drive, so it cannot leave the folder it is joined to.
fn check_subpath(sub: &str) -> Result<(), PackError> {
    if Path::new(sub).components().all(|c| match c {
        Component::Normal(p) => !names_a_drive(p),
        c => c == Component::CurDir,
    }) {
        Ok(())
    } else {
        Err(PackError::InvalidSpec(format!(
            "`{sub}` is not a relative path inside the pack"
        )))
    }
}

fn remove_path(path: &Path) -> Result<(), PackError> {
    let r = match fs::symlink_metadata(path) {
        Ok(m) if m.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => Err(e),
    };
    r.map_err(io_err(|| format!("removing {}", path.display())))
}

/// Removes its paths (best effort) when dropped: the install's partial files on every exit path.
struct Cleanup(Vec<PathBuf>);

impl Drop for Cleanup {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = remove_path(p);
        }
    }
}

struct HashWriter<W> {
    inner: W,
    hash: Sha256,
}

impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn hex(bytes: &[u8]) -> String {
    use fmt::Write as _;
    bytes.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// Unpack a `.tar.gz` into the empty folder `dest` (minus the `exclude` sub-paths), dropping the one top-level folder GitHub wraps
/// around the tree. Only files and folders are accepted, and every path must stay inside `dest`:
/// the archive is verified against a pinned hash, but the extractor does not rely on that.
fn extract(archive: impl Read, dest: &Path, exclude: &[String]) -> Result<(), PackError> {
    let unsafe_entry =
        |path: &Path, why: &str| PackError::UnsafeArchive(format!("{}: {why}", path.display()));
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(archive));
    let entries = tar
        .entries()
        .map_err(io_err(|| "reading the archive".to_string()))?;
    let mut top: Option<OsString> = None;
    for entry in entries {
        let mut entry = entry.map_err(io_err(|| "reading the archive".to_string()))?;
        let kind = entry.header().entry_type();
        // The commit-id comment GitHub prepends to the stream.
        if kind.is_pax_global_extensions() {
            continue;
        }
        let path = entry
            .path()
            .map_err(io_err(|| "reading the archive".to_string()))?
            .into_owned();
        if !(kind.is_file() || kind.is_dir()) {
            return Err(unsafe_entry(&path, "not a plain file or folder"));
        }
        let mut parts = Vec::new();
        for c in path.components() {
            match c {
                Component::Normal(p) if !names_a_drive(p) => parts.push(p.to_owned()),
                Component::CurDir => {}
                _ => return Err(unsafe_entry(&path, "path leaves the pack folder")),
            }
        }
        let Some((first, rest)) = parts.split_first() else {
            continue;
        };
        match &top {
            None => top = Some(first.clone()),
            Some(t) if t == first => {}
            Some(_) => return Err(unsafe_entry(&path, "more than one top-level entry")),
        }
        if rest.is_empty() {
            if kind.is_dir() {
                continue;
            }
            return Err(unsafe_entry(&path, "top-level entry is a file"));
        }
        let rel: PathBuf = rest.iter().collect();
        if exclude.iter().any(|e| rel.starts_with(e)) {
            continue;
        }
        let target = dest.join(&rel);
        let make = |dir: &Path| {
            fs::create_dir_all(dir).map_err(io_err(|| format!("creating {}", dir.display())))
        };
        if kind.is_dir() {
            make(&target)?;
        } else {
            if let Some(parent) = target.parent() {
                make(parent)?;
            }
            let mut out = File::create(&target)
                .map_err(io_err(|| format!("creating {}", target.display())))?;
            io::copy(&mut entry, &mut out)
                .map_err(io_err(|| format!("writing {}", target.display())))?;
        }
    }
    Ok(())
}

/// [`Fetch`] over HTTPS with `ureq` (rustls, bundled root certificates).
#[cfg(feature = "packs-ureq")]
#[derive(Clone, Copy, Debug, Default)]
pub struct UreqFetch;

#[cfg(feature = "packs-ureq")]
impl Fetch for UreqFetch {
    fn fetch(
        &self,
        url: &str,
        sink: &mut dyn Write,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(), String> {
        use std::time::Duration;
        // Connecting and the response head are bounded so an unreachable host fails; the body has
        // no total limit, a large pack on a slow link is legitimate.
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .build()
            .into();
        let response = agent.get(url).call().map_err(|e| format!("{url}: {e}"))?;
        let total = response.body().content_length();
        let mut body = response.into_body().into_reader();
        let mut buf = vec![0u8; 64 * 1024];
        let mut done = 0u64;
        loop {
            let n = body.read(&mut buf).map_err(|e| format!("{url}: {e}"))?;
            if n == 0 {
                return Ok(());
            }
            sink.write_all(&buf[..n])
                .map_err(|e| format!("writing the download: {e}"))?;
            done += n as u64;
            progress(done, total);
        }
    }
}
