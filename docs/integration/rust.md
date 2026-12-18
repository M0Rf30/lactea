# Embedding in Rust

```rust
use lactea::{Engine, EngineConfig, FrameClock, Transition};

let mut engine = Engine::new(&device, &queue, EngineConfig {
    width: 1280, height: 720, output_format: surface_format, ..Default::default()
})?;                                                // Err(EngineError), e.g. size beyond the device limit
// engine.resize(1920, 1080)?;                      // fallible too, keeps the old size on error
engine.set_texture_provider(Box::new(my_textures)); // trait TextureProvider { load, random_pool }
engine.load_preset(&std::fs::read("preset.milk")?, "preset", Transition::Cut)?;
// later: blend into the next preset over 3 s (both keep running; projectM's soft cut)
// engine.load_preset(&next_bytes, "next", Transition::Soft { seconds: 3.0 })?;
// each frame:
engine.push_pcm_f32(&interleaved_f32, 2);
let mut enc = device.create_command_encoder(&Default::default());
engine.render(&mut enc, &target_view, FrameClock { time, frame });
queue.submit([enc.finish()]);
```

`target_view` must be a view of a texture of `output_format` with `RENDER_ATTACHMENT`. With a `*Srgb` format the texture also
needs `COPY_SRC` (for a surface: add it to `SurfaceConfiguration::usage` when `get_capabilities(..).usages` has it): user
sprites (`projectm_sprite_*`) drawn over a soft cut are blended on a copy of the frame so they match a non-sRGB render;
without `COPY_SRC` they are drawn straight onto the view and come out brighter. Non-sRGB formats need nothing extra.

## Preset packs (`lactea-host`, feature `packs`)

Hosts that ship no presets can offer downloadable packs. `lactea_host::packs` has a catalog of packs
(`Catalog::builtin()`, built in; each is a GitHub repository pinned to one commit and to the SHA-256
of its tarball) and a `PackStore` that installs them into a folder you choose. Installing downloads
the tarball, verifies the hash, unpacks it (refusing links and paths that leave the folder) and swaps it
in atomically, so a failed install leaves the previous one intact. After that the presets are plain
folders for the usual scans, and everything works offline.

```rust
use lactea_host::packs::{Catalog, PackStore, UreqFetch};   // features = ["packs-ureq"]

let store = PackStore::new(PackStore::default_root().unwrap());   // <user data dir>/lactea/packs
let catalog = Catalog::builtin();
// first run: no presets of your own and no pack installed -> install the packs marked `default`
let mut progress = |done: u64, total: Option<u64>| { /* update a progress bar */ };
store.ensure_defaults(&catalog, !my_presets.is_empty(), &UreqFetch, &mut progress)?;
// or by id; installing a spec with a newer rev is an update
store.install(catalog.get("cream-of-the-crop").unwrap(), &UreqFetch, &mut progress)?;
for dir in store.preset_dirs() { /* every preset folder: lactea_host::scan_presets(&dir, true) */ }
for dir in store.texture_dirs() { /* DirTextures::new(..) */ }
```

`packs` pulls in only parsing, hashing and unpacking crates; `packs-ureq` adds `UreqFetch` (HTTPS over
rustls). To use your own HTTP client implement `Fetch` (stream a URL into a writer). The catalog file is
`crates/lactea-host/packs/catalog.toml`; a pack is bumped by changing `rev`, `sha256` and `size` together.
A pack may have several preset folders (`presets = ["presets", "milk2"]`, `InstalledPack::preset_dirs`; `""` or `[]` is the archive root) and `exclude` sub-paths that are not unpacked.
`system_preset_dirs()` lists the conventional system preset folders (including `lactea/presets` below each
`$XDG_DATA_DIRS` entry, which is where a Flatpak bundles presets). `fdrender packs list|install|update|remove`
manages the same store from the command line.

See also [`../ARCHITECTURE.md`](../ARCHITECTURE.md) and [`../engine.md`](../engine.md).
