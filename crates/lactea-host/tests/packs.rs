//! Preset packs: catalog parsing and installing from an in-memory archive. No network.
#![cfg(feature = "packs")]

use lactea_host::packs::{Catalog, Fetch, PackError, PackSpec, PackStore};
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::io::Write;
use std::path::{Path, PathBuf};

/// A scratch folder removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "lactea-packs-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&d);
        Scratch(d)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Serves fixed bytes and counts the requests.
struct MemFetch {
    body: Vec<u8>,
    calls: Cell<u32>,
}

impl MemFetch {
    fn new(body: Vec<u8>) -> MemFetch {
        MemFetch {
            body,
            calls: Cell::new(0),
        }
    }
}

impl Fetch for MemFetch {
    fn fetch(
        &self,
        _url: &str,
        sink: &mut dyn Write,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(), String> {
        self.calls.set(self.calls.get() + 1);
        let total = self.body.len() as u64;
        let mut done = 0;
        for chunk in self.body.chunks(7) {
            sink.write_all(chunk).map_err(|e| e.to_string())?;
            done += chunk.len() as u64;
            progress(done, Some(total));
        }
        Ok(())
    }
}

enum Entry<'a> {
    Dir(&'a str),
    File(&'a str, &'a [u8]),
    Link(&'a str, &'a str),
}

/// A `.tar.gz`; entry names are written raw so `..` and absolute paths can be tested.
fn tarball(entries: &[Entry]) -> Vec<u8> {
    let mut tar = tar::Builder::new(Vec::new());
    for e in entries {
        let mut h = tar::Header::new_gnu();
        let (name, kind, data, link): (&str, _, &[u8], Option<&str>) = match e {
            Entry::Dir(n) => (n, tar::EntryType::Directory, &[], None),
            Entry::File(n, d) => (n, tar::EntryType::Regular, d, None),
            Entry::Link(n, t) => (n, tar::EntryType::Symlink, &[], Some(t)),
        };
        h.as_old_mut().name[..name.len()].copy_from_slice(name.as_bytes());
        if let Some(t) = link {
            h.as_old_mut().linkname[..t.len()].copy_from_slice(t.as_bytes());
        }
        h.set_entry_type(kind);
        h.set_size(data.len() as u64);
        h.set_mode(0o644);
        h.set_cksum();
        tar.append(&h, data).unwrap();
    }
    let raw = tar.into_inner().unwrap();
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(&raw).unwrap();
    gz.finish().unwrap()
}

fn good_archive(preset: &[u8]) -> Vec<u8> {
    tarball(&[
        Entry::Dir("repo-abc/"),
        Entry::Dir("repo-abc/presets/"),
        Entry::File("repo-abc/presets/a.milk", preset),
        Entry::File("repo-abc/presets/sub/b.milk", b"b"),
        Entry::File("repo-abc/tex/t.png", b"png"),
        Entry::File("repo-abc/README.md", b"readme"),
    ])
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn spec_for(id: &str, rev_digit: char, archive: &[u8]) -> PackSpec {
    PackSpec {
        id: id.into(),
        name: id.into(),
        description: String::new(),
        repo: "o/r".into(),
        rev: rev_digit.to_string().repeat(40),
        sha256: sha(archive),
        license: "MIT".into(),
        homepage: String::new(),
        size: Some(archive.len() as u64),
        presets: vec!["presets".into()],
        textures: vec!["tex".into()],
        exclude: Vec::new(),
        default: false,
    }
}

fn no_progress() -> impl FnMut(u64, Option<u64>) {
    |_, _| {}
}

#[test]
fn catalog_parses_with_defaults() {
    let c = Catalog::parse(
        r#"
        [[packs]]
        id = "a"
        name = "A"
        description = "d"
        repo = "o/a"
        rev = "0123456789012345678901234567890123456789"
        sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
        license = "MIT"
        homepage = "https://example.org"
        default = true

        [[packs]]
        id = "b"
        name = "B"
        description = "d"
        repo = "o/b"
        rev = "0123456789012345678901234567890123456789"
        sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
        license = "MIT"
        homepage = "https://example.org"
        size = 5
        presets = "p"
        textures = ["t1", "t2"]

        [[packs]]
        id = "c"
        name = "C"
        description = "d"
        repo = "o/c"
        rev = "0123456789012345678901234567890123456789"
        sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
        license = "MIT"
        homepage = "https://example.org"
        presets = ["p1", "p2"]
        exclude = ["p2/src"]
        "#,
    )
    .unwrap();
    let a = c.get("a").unwrap();
    assert!(a.default && a.presets.is_empty() && a.textures.is_empty() && a.size.is_none());
    assert!(a.exclude.is_empty());
    assert_eq!(
        a.archive_url(),
        "https://codeload.github.com/o/a/tar.gz/0123456789012345678901234567890123456789"
    );
    let b = c.get("b").unwrap();
    assert!(!b.default);
    assert_eq!(
        (b.size, b.presets.as_slice(), b.textures.len()),
        (Some(5), &["p".to_string()][..], 2)
    );
    let third = c.get("c").unwrap();
    assert_eq!(third.presets, ["p1", "p2"]);
    assert_eq!(third.exclude, ["p2/src"]);
    assert_eq!(
        c.defaults().map(|p| p.id.as_str()).collect::<Vec<_>>(),
        ["a"]
    );
    assert!(c.get("zz").is_none());
}

#[test]
fn catalog_rejects_bad_entries() {
    let entry = |id: &str, extra: &str| {
        format!(
            "[[packs]]\nid = \"{id}\"\nname = \"n\"\ndescription = \"d\"\nrepo = \"o/r\"\n\
             rev = \"{}\"\nsha256 = \"{}\"\nlicense = \"MIT\"\nhomepage = \"h\"\n{extra}\n",
            "1".repeat(40),
            "0".repeat(64)
        )
    };
    assert!(matches!(
        Catalog::parse("packs = 3"),
        Err(PackError::Parse(_))
    ));
    // the id becomes a folder name
    assert!(Catalog::parse(&entry("../x", "")).is_err());
    assert!(Catalog::parse(&entry("a/b", "")).is_err());
    assert!(Catalog::parse(&entry(".hidden", "")).is_err());
    assert!(Catalog::parse(&entry("a", "presets = \"../up\"")).is_err());
    assert!(Catalog::parse(&entry("a", "textures = [\"/abs\"]")).is_err());
    assert!(Catalog::parse(&entry("a", "presets = [\"ok\", \"/abs\"]")).is_err());
    assert!(Catalog::parse(&entry("a", "exclude = [\"../up\"]")).is_err());
    let dup = entry("a", "") + &entry("a", "");
    assert!(Catalog::parse(&dup).is_err());
}

#[test]
fn builtin_catalog_is_well_formed() {
    let c = Catalog::builtin();
    assert!(c.get("cream-of-the-crop").is_some());
    assert!(c.defaults().count() >= 1);
    let mut ids: Vec<&str> = c.packs.iter().map(|p| p.id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), c.packs.len(), "duplicate ids");
    for p in &c.packs {
        assert_eq!(p.rev.len(), 40, "{}", p.id);
        assert!(p.rev.bytes().all(|b| b.is_ascii_hexdigit()), "{}", p.id);
        assert_eq!(p.sha256.len(), 64, "{}", p.id);
        assert!(p.size.is_some_and(|s| s > 0), "{}", p.id);
        assert!(
            !p.license.is_empty() && p.homepage.starts_with("https://"),
            "{}",
            p.id
        );
    }
}

#[test]
fn install_strips_top_dir_and_records_the_pack() {
    let s = Scratch::new("install");
    let store = PackStore::new(&s.0);
    let archive = good_archive(b"a");
    let spec = spec_for("p1", 'a', &archive);
    let fetch = MemFetch::new(archive);

    let mut last = (0, None);
    let got = store
        .install(&spec, &fetch, &mut |d, t| last = (d, t))
        .unwrap();
    assert_eq!(
        last,
        (fetch.body.len() as u64, Some(fetch.body.len() as u64))
    );

    let dir = s.0.join("p1");
    assert_eq!(got.dir, dir);
    assert_eq!(got.rev, spec.rev);
    assert_eq!(got.preset_dirs, [dir.join("presets")]);
    assert_eq!(got.texture_dirs, [dir.join("tex")]);
    assert_eq!(std::fs::read(dir.join("presets/a.milk")).unwrap(), b"a");
    assert_eq!(std::fs::read(dir.join("presets/sub/b.milk")).unwrap(), b"b");
    assert_eq!(std::fs::read(dir.join("README.md")).unwrap(), b"readme");
    assert!(!dir.join("repo-abc").exists());
    assert!(dir.join("pack.toml").is_file());

    // nothing but the pack is left in the root
    let names: Vec<_> = std::fs::read_dir(&s.0)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["p1"]);

    let installed = store.installed();
    assert_eq!(installed.len(), 1);
    assert_eq!(installed[0].id, "p1");
    assert_eq!(installed[0].preset_dirs, [dir.join("presets")]);
    assert_eq!(installed[0].texture_dirs, [dir.join("tex")]);
    assert_eq!(store.preset_dirs(), [dir.join("presets")]);
    assert_eq!(store.texture_dirs(), [dir.join("tex")]);
    assert!(store.is_current(&spec));
    let newer = PackSpec {
        rev: "b".repeat(40),
        ..spec
    };
    assert!(!store.is_current(&newer));
}

#[test]
fn several_preset_folders_and_excluded_paths() {
    let s = Scratch::new("multi");
    let store = PackStore::new(&s.0);
    let archive = tarball(&[
        Entry::File("r/presets/a.milk", b"a"),
        Entry::File("r/doubles/d.milk2", b"d"),
        Entry::File("r/doubles/src/half/a.milk", b"half"),
        Entry::File("r/tools/probe.milk", b"probe"),
    ]);
    let mut spec = spec_for("p", 'a', &archive);
    spec.presets = vec!["presets".into(), "doubles".into()];
    spec.textures = Vec::new();
    spec.exclude = vec!["doubles/src".into(), "tools".into()];
    let got = store
        .install(&spec, &MemFetch::new(archive), &mut no_progress())
        .unwrap();
    let dir = s.0.join("p");
    assert_eq!(got.preset_dirs, [dir.join("presets"), dir.join("doubles")]);
    assert_eq!(store.preset_dirs(), got.preset_dirs);
    assert!(dir.join("doubles/d.milk2").is_file());
    assert!(!dir.join("doubles/src").exists());
    assert!(!dir.join("tools").exists());
    let found: usize = store
        .preset_dirs()
        .iter()
        .map(|d| lactea_host::scan_presets(d, true).len())
        .sum();
    assert_eq!(found, 2);
}

#[test]
fn packs_without_preset_folders_scan_their_root() {
    let s = Scratch::new("root");
    let store = PackStore::new(&s.0);
    let archive = tarball(&[Entry::File("r/a.milk", b"a")]);
    let mut spec = spec_for("p", 'a', &archive);
    spec.presets = Vec::new();
    spec.textures = Vec::new();
    store
        .install(&spec, &MemFetch::new(archive), &mut no_progress())
        .unwrap();
    assert_eq!(store.preset_dirs(), [s.0.join("p")]);
}

#[test]
fn installed_reads_the_single_string_of_older_stores() {
    let s = Scratch::new("old");
    std::fs::create_dir_all(s.0.join("a")).unwrap();
    std::fs::write(
        s.0.join("a/pack.toml"),
        "id = \"a\"\nrev = \"x\"\npresets = \"presets\"\n",
    )
    .unwrap();
    let got = PackStore::new(&s.0).installed();
    assert_eq!(got[0].preset_dirs, [s.0.join("a/presets")]);
}

#[test]
fn update_replaces_the_old_install() {
    let s = Scratch::new("update");
    let store = PackStore::new(&s.0);
    let v1 = good_archive(b"one");
    store
        .install(
            &spec_for("p", 'a', &v1),
            &MemFetch::new(v1.clone()),
            &mut no_progress(),
        )
        .unwrap();
    // v2 drops sub/b.milk: the old file must not survive the swap
    let v2 = tarball(&[
        Entry::File("r2/presets/a.milk", b"two"),
        Entry::File("r2/tex/t.png", b"png"),
    ]);
    let spec2 = spec_for("p", 'b', &v2);
    store
        .install(&spec2, &MemFetch::new(v2), &mut no_progress())
        .unwrap();
    assert_eq!(std::fs::read(s.0.join("p/presets/a.milk")).unwrap(), b"two");
    assert!(!s.0.join("p/presets/sub").exists());
    assert!(store.is_current(&spec2));
    assert_eq!(store.installed().len(), 1);
}

#[test]
fn checksum_mismatch_keeps_the_previous_install() {
    let s = Scratch::new("checksum");
    let store = PackStore::new(&s.0);
    let v1 = good_archive(b"one");
    let spec1 = spec_for("p", 'a', &v1);
    store
        .install(&spec1, &MemFetch::new(v1), &mut no_progress())
        .unwrap();

    let v2 = good_archive(b"two");
    let mut spec2 = spec_for("p", 'b', &v2);
    spec2.sha256 = "0".repeat(64);
    let err = store
        .install(&spec2, &MemFetch::new(v2.clone()), &mut no_progress())
        .unwrap_err();
    match err {
        PackError::Checksum { expected, actual } => {
            assert_eq!(expected, "0".repeat(64));
            assert_eq!(actual, sha(&v2));
        }
        e => panic!("{e}"),
    }
    assert_eq!(std::fs::read(s.0.join("p/presets/a.milk")).unwrap(), b"one");
    assert!(store.is_current(&spec1));
    let mut names: Vec<_> = std::fs::read_dir(&s.0)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    names.sort();
    assert_eq!(names, ["p"], "partial download left behind");
}

#[test]
fn unsafe_archives_are_rejected_and_clean() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "parent dir",
            tarball(&[Entry::File("top/../../evil.milk", b"x")]),
        ),
        ("absolute", tarball(&[Entry::File("/tmp/evil.milk", b"x")])),
        (
            "symlink",
            tarball(&[Entry::Dir("top/"), Entry::Link("top/presets", "/etc")]),
        ),
        (
            "two tops",
            tarball(&[Entry::File("one/a", b"x"), Entry::File("two/b", b"y")]),
        ),
        (
            "drive",
            tarball(&[Entry::File("top/C:/Users/evil.milk", b"x")]),
        ),
        (
            "drive-relative",
            tarball(&[Entry::File("top/C:evil.milk", b"x")]),
        ),
        ("file at top", tarball(&[Entry::File("loose", b"x")])),
    ];
    for (name, archive) in cases {
        let s = Scratch::new("unsafe");
        let store = PackStore::new(s.0.join("store"));
        let mut spec = spec_for("p", 'a', &archive);
        spec.presets = Vec::new();
        spec.textures = Vec::new();
        let err = store
            .install(&spec, &MemFetch::new(archive), &mut no_progress())
            .unwrap_err();
        assert!(matches!(err, PackError::UnsafeArchive(_)), "{name}: {err}");
        assert!(store.installed().is_empty(), "{name}");
        let left: Vec<_> = std::fs::read_dir(s.0.join("store")).unwrap().collect();
        assert!(left.is_empty(), "{name}: staging left behind");
        // nothing escaped next to the store either
        assert!(!s.0.join("evil.milk").exists(), "{name}");
        assert!(!Path::new("/tmp/evil.milk").exists(), "{name}");
    }
}

#[test]
fn spec_folders_missing_from_the_archive_are_rejected() {
    let s = Scratch::new("missing");
    let store = PackStore::new(&s.0);
    let archive = good_archive(b"a");
    let mut spec = spec_for("p", 'a', &archive);
    spec.presets = vec!["nope".into()];
    let err = store
        .install(&spec, &MemFetch::new(archive), &mut no_progress())
        .unwrap_err();
    assert!(matches!(err, PackError::InvalidSpec(_)), "{err}");
    assert!(store.installed().is_empty());
}

#[test]
fn fetch_errors_are_reported_and_leave_nothing() {
    struct Failing;
    impl Fetch for Failing {
        fn fetch(
            &self,
            _: &str,
            sink: &mut dyn Write,
            _: &mut dyn FnMut(u64, Option<u64>),
        ) -> Result<(), String> {
            sink.write_all(b"half").unwrap();
            Err("connection reset".into())
        }
    }
    let s = Scratch::new("fetch");
    let store = PackStore::new(&s.0);
    let spec = spec_for("p", 'a', b"x");
    let err = store
        .install(&spec, &Failing, &mut no_progress())
        .unwrap_err();
    assert!(
        matches!(&err, PackError::Fetch(m) if m == "connection reset"),
        "{err}"
    );
    assert_eq!(std::fs::read_dir(&s.0).unwrap().count(), 0);
}

#[test]
fn remove_deletes_only_installed_packs() {
    let s = Scratch::new("remove");
    let store = PackStore::new(&s.0);
    let archive = good_archive(b"a");
    store
        .install(
            &spec_for("p", 'a', &archive),
            &MemFetch::new(archive),
            &mut no_progress(),
        )
        .unwrap();
    // a folder the user made under the root is not a pack
    std::fs::create_dir_all(s.0.join("mine")).unwrap();

    store.remove("p").unwrap();
    assert!(!s.0.join("p").exists());
    assert!(store.installed().is_empty());
    assert!(matches!(store.remove("p"), Err(PackError::NotInstalled(_))));
    assert!(matches!(
        store.remove("mine"),
        Err(PackError::NotInstalled(_))
    ));
    assert!(s.0.join("mine").is_dir());
    assert!(store.remove("../outside").is_err());
}

#[test]
fn install_refuses_a_users_own_folder() {
    let s = Scratch::new("userdir");
    let store = PackStore::new(&s.0);
    std::fs::create_dir_all(s.0.join("p")).unwrap();
    std::fs::write(s.0.join("p/x.milk"), b"mine").unwrap();
    let archive = good_archive(b"a");
    let r = store.install(
        &spec_for("p", 'a', &archive),
        &MemFetch::new(archive),
        &mut no_progress(),
    );
    assert!(matches!(r, Err(PackError::InvalidSpec(_))));
    assert_eq!(std::fs::read(s.0.join("p/x.milk")).unwrap(), b"mine");
    assert_eq!(std::fs::read_dir(&s.0).unwrap().count(), 1);
}

/// Installs the same pack itself while the download of another install runs.
struct Rival<'a> {
    store: &'a PackStore,
    spec: &'a PackSpec,
    inner: MemFetch,
}

impl Fetch for Rival<'_> {
    fn fetch(
        &self,
        url: &str,
        sink: &mut dyn Write,
        progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(), String> {
        let (head, tail) = self.inner.body.split_at(5);
        sink.write_all(head).map_err(|e| e.to_string())?;
        self.store
            .install(self.spec, &self.inner, &mut no_progress())
            .map_err(|e| e.to_string())?;
        let _ = (url, progress);
        sink.write_all(tail).map_err(|e| e.to_string())
    }
}

#[test]
fn installs_of_the_same_pack_do_not_disturb_each_other() {
    let s = Scratch::new("rivals");
    let store = PackStore::new(&s.0);
    // left by a version that crashed; removed because it is old, unlike the files of the running installs
    std::fs::create_dir_all(s.0.join(".staging-p/x")).unwrap();
    let archive = good_archive(b"a");
    let spec = spec_for("p", 'a', &archive);
    let rival = Rival {
        store: &store,
        spec: &spec,
        inner: MemFetch::new(archive),
    };
    store.install(&spec, &rival, &mut no_progress()).unwrap();
    assert!(store.is_current(&spec));
    let names: Vec<_> = std::fs::read_dir(&s.0)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["p"]);
}

#[test]
fn installed_ignores_foreign_metadata() {
    let s = Scratch::new("foreign");
    let store = PackStore::new(&s.0);
    // pack.toml naming another id, or pointing outside its folder
    std::fs::create_dir_all(s.0.join("a")).unwrap();
    std::fs::write(s.0.join("a/pack.toml"), "id = \"b\"\nrev = \"x\"\n").unwrap();
    std::fs::create_dir_all(s.0.join("c")).unwrap();
    std::fs::write(
        s.0.join("c/pack.toml"),
        "id = \"c\"\nrev = \"x\"\npresets = \"../a\"\n",
    )
    .unwrap();
    std::fs::create_dir_all(s.0.join(".staging-d")).unwrap();
    assert!(store.installed().is_empty());
    // a root that does not exist is simply empty
    assert!(PackStore::new(s.0.join("none")).installed().is_empty());
}

#[test]
fn ensure_defaults_runs_only_on_a_first_run_without_presets() {
    let archive = good_archive(b"a");
    let mut default = spec_for("def", 'a', &archive);
    default.default = true;
    let optional = spec_for("opt", 'b', &archive);
    let catalog = Catalog {
        packs: vec![optional, default],
    };

    // the host has presets of its own: nothing happens
    let s = Scratch::new("defaults-local");
    let fetch = MemFetch::new(archive.clone());
    let store = PackStore::new(&s.0);
    let got = store
        .ensure_defaults(&catalog, true, &fetch, &mut no_progress())
        .unwrap();
    assert!(got.is_empty() && fetch.calls.get() == 0 && !s.0.exists());

    // no presets and nothing installed: the default packs, and only those, are installed
    let s = Scratch::new("defaults-first");
    let fetch = MemFetch::new(archive.clone());
    let store = PackStore::new(&s.0);
    let got = store
        .ensure_defaults(&catalog, false, &fetch, &mut no_progress())
        .unwrap();
    assert_eq!(
        got.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
        ["def"]
    );
    assert_eq!(fetch.calls.get(), 1);
    assert_eq!(store.installed().len(), 1);

    // any installed pack, default or not, means the user has been through this already
    let again = store
        .ensure_defaults(&catalog, false, &fetch, &mut no_progress())
        .unwrap();
    assert!(again.is_empty() && fetch.calls.get() == 1);
    store.remove("def").unwrap();
    store
        .install(catalog.get("opt").unwrap(), &fetch, &mut no_progress())
        .unwrap();
    assert_eq!(fetch.calls.get(), 2);
    let again = store
        .ensure_defaults(&catalog, false, &fetch, &mut no_progress())
        .unwrap();
    assert!(again.is_empty() && fetch.calls.get() == 2);
}
