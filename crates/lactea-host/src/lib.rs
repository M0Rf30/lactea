//! Host-side helpers shared by the lactea binaries, the C API and Rust hosts embedding the engine.
//! The engine crates never touch the filesystem or open a GPU; the hosts do, and they all need the
//! same pieces: a directory-backed [`lactea::TextureProvider`], image decoding, headless GPU setup,
//! frame read-back ([`readback`]), running on the host's own Vulkan or Metal device (`vulkan`,
//! `metal`), a WAV reader and, with the `packs` feature, downloadable preset packs ([`packs`]).

pub mod gpu;
pub mod md3_cache;
#[cfg(target_vendor = "apple")]
pub mod metal;
#[cfg(feature = "packs")]
pub mod packs;
pub mod presets;
pub mod readback;
pub mod textures;
#[cfg(any(windows, all(unix, not(target_vendor = "apple"))))]
pub mod vulkan;
pub mod wav;

pub use md3_cache::{find_md3_cache_dir, load_md3_cache};
pub use presets::{
    PlaylistFs, is_preset_file, scan_preset_files, scan_presets, system_preset_dirs,
};
pub use readback::FrameReader;
pub use textures::{
    DEFAULT_DECODE_LIMIT, DirTextures, TEXTURE_EXTENSIONS, decode_file, decode_image,
    decode_image_with_limit, decode_media,
};
