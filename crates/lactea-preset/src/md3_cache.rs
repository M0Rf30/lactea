//! MilkDrop 3's encrypted shader cache (`cache/shaders3.bin` + `cache/shaders3.dat`).
//!
//! A preset with an encrypted shader carries a placeholder shader text and a handle (`MD31=` for the warp shader,
//! `MD32=` for the composite shader, [`crate::Preset::md31_handle`] / [`crate::Preset::md32_handle`]). MilkDrop 3
//! resolves the handle against this cache, which holds the compiled Direct3D 9 shader bytecode, and runs that instead
//! of the placeholder. Reading the cache the user's MilkDrop 3 installation ships lets those presets render as they do
//! in MilkDrop 3 (interoperability); nothing from the cache is stored or shipped by lactea.
//!
//! Format (both files are obfuscated with the same 16-byte XOR pad, restarted at the start of every record):
//! * `shaders3.bin`: an array of 24-byte index records `{ key: u64, kind: u32, offset: u64, size: u32 }`
//!   (little endian, packed); `kind` is 0 for a pixel shader and 1 for a vertex shader.
//! * `shaders3.dat`: the bytecode of each record at `offset .. offset + size`.
//!
//! A handle `h` is stored under `key = h.rotate_right(17) ^ HANDLE_MIX`.

use std::collections::HashMap;
use std::fmt;

/// File name of the index inside MilkDrop 3's `cache` directory.
pub const MD3_CACHE_INDEX_FILE: &str = "shaders3.bin";
/// File name of the shader payloads inside MilkDrop 3's `cache` directory.
pub const MD3_CACHE_DATA_FILE: &str = "shaders3.dat";

const RECORD_LEN: usize = 24;
const HANDLE_MIX: u64 = 0x9E37_19B9_7F4A_7C15;
const PAD_SEEDS: [u32; 4] = [0xAA32_B193, 0xDA3E_1A26, 0x1E69_F31E, 0x043A_5401];

/// The XOR pad: byte `i` is byte `i % 4` of seed `i % 4`, xored with `i * 0x25`.
const PAD: [u8; 16] = {
    let mut pad = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        let seed = PAD_SEEDS[i & 3];
        pad[i] = ((seed >> ((i & 3) * 8)) as u8) ^ ((i as u8).wrapping_mul(0x25));
        i += 1;
    }
    pad
};

fn unmask(data: &[u8]) -> Vec<u8> {
    data.iter()
        .zip(PAD.iter().cycle())
        .map(|(b, k)| b ^ k)
        .collect()
}

/// What a cache record holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Md3ShaderKind {
    /// Direct3D 9 pixel shader bytecode (what `MD31` / `MD32` handles refer to).
    Pixel,
    /// Direct3D 9 vertex shader bytecode.
    Vertex,
    /// A kind this reader does not know; the value as stored.
    Other(u32),
}

#[derive(Clone, Copy, Debug)]
struct Record {
    kind: Md3ShaderKind,
    offset: usize,
    size: usize,
}

/// Why a cache could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Md3CacheError {
    /// The index length is not a whole number of 24-byte records.
    IndexLength(usize),
    /// Record `index` points outside the data file.
    RecordOutOfBounds {
        /// Position of the record in the index.
        index: usize,
        /// Start of the payload as stored.
        offset: u64,
        /// Payload length as stored.
        size: u32,
        /// Length of the data file.
        data_len: usize,
    },
}

impl fmt::Display for Md3CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexLength(n) => write!(
                f,
                "{MD3_CACHE_INDEX_FILE}: {n} bytes is not a multiple of {RECORD_LEN}"
            ),
            Self::RecordOutOfBounds {
                index,
                offset,
                size,
                data_len,
            } => write!(
                f,
                "{MD3_CACHE_INDEX_FILE}: record {index} ({size} bytes at {offset}) is outside \
                 {MD3_CACHE_DATA_FILE} ({data_len} bytes)"
            ),
        }
    }
}

impl std::error::Error for Md3CacheError {}

/// MilkDrop 3's encrypted shader cache, read from the bytes of `shaders3.bin` and `shaders3.dat`.
#[derive(Clone)]
pub struct Md3ShaderCache {
    records: HashMap<u64, Record>,
    data: Vec<u8>,
}

impl fmt::Debug for Md3ShaderCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Md3ShaderCache")
            .field("records", &self.records.len())
            .field("data_len", &self.data.len())
            .finish()
    }
}

impl Md3ShaderCache {
    /// Read the index (`shaders3.bin`) and the payloads (`shaders3.dat`). Every record must lie inside `data`; a
    /// later record with the same key replaces an earlier one.
    pub fn parse(index: &[u8], data: &[u8]) -> Result<Self, Md3CacheError> {
        if !index.len().is_multiple_of(RECORD_LEN) {
            return Err(Md3CacheError::IndexLength(index.len()));
        }
        let mut records = HashMap::with_capacity(index.len() / RECORD_LEN);
        for (i, raw) in index.as_chunks::<RECORD_LEN>().0.iter().enumerate() {
            let rec = unmask(raw);
            let u64_at = |o: usize| u64::from_le_bytes(rec[o..o + 8].try_into().expect("8 bytes"));
            let u32_at = |o: usize| u32::from_le_bytes(rec[o..o + 4].try_into().expect("4 bytes"));
            let (key, kind, offset, size) = (u64_at(0), u32_at(8), u64_at(12), u32_at(20));
            let out_of_bounds = || Md3CacheError::RecordOutOfBounds {
                index: i,
                offset,
                size,
                data_len: data.len(),
            };
            let start = usize::try_from(offset).map_err(|_| out_of_bounds())?;
            let len = size as usize;
            if start.checked_add(len).is_none_or(|end| end > data.len()) {
                return Err(out_of_bounds());
            }
            let kind = match kind {
                0 => Md3ShaderKind::Pixel,
                1 => Md3ShaderKind::Vertex,
                k => Md3ShaderKind::Other(k),
            };
            records.insert(
                key,
                Record {
                    kind,
                    offset: start,
                    size: len,
                },
            );
        }
        Ok(Self {
            records,
            data: data.to_vec(),
        })
    }

    /// Number of records.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the cache has no records.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The decrypted bytecode stored for an `MD31` / `MD32` handle and what kind of shader it is, or `None` when the
    /// cache has no record for it.
    pub fn shader(&self, handle: u64) -> Option<(Md3ShaderKind, Vec<u8>)> {
        let rec = self.records.get(&(handle.rotate_right(17) ^ HANDLE_MIX))?;
        Some((
            rec.kind,
            unmask(&self.data[rec.offset..rec.offset + rec.size]),
        ))
    }

    /// Build the two files of a cache holding `shaders` (`(handle, kind, bytecode)`), laid out back to back as MilkDrop
    /// 3 writes them: the inverse of [`Md3ShaderCache::parse`], for tests and tools.
    pub fn build(shaders: &[(u64, Md3ShaderKind, &[u8])]) -> (Vec<u8>, Vec<u8>) {
        let mut index = Vec::with_capacity(shaders.len() * RECORD_LEN);
        let mut data = Vec::new();
        for (handle, kind, code) in shaders {
            let kind = match kind {
                Md3ShaderKind::Pixel => 0,
                Md3ShaderKind::Vertex => 1,
                Md3ShaderKind::Other(k) => *k,
            };
            let mut rec = Vec::with_capacity(RECORD_LEN);
            rec.extend_from_slice(&(handle.rotate_right(17) ^ HANDLE_MIX).to_le_bytes());
            rec.extend_from_slice(&u32::to_le_bytes(kind));
            rec.extend_from_slice(&(data.len() as u64).to_le_bytes());
            rec.extend_from_slice(&(code.len() as u32).to_le_bytes());
            index.extend(unmask(&rec));
            data.extend(unmask(code));
        }
        (index, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_matches_the_cache_files() {
        // the pad that unmasks MilkDrop 3.37's cache: every pixel-shader record then starts with the ps_3_0 token
        assert_eq!(&PAD[..4], &[0x93, 0x3f, 0x23, 0x6b]);
        assert_eq!(PAD[15], 0x2f);
    }

    #[test]
    fn handles_resolve_through_the_key_mix() {
        let warp = [0x00u8, 0x03, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00];
        let comp = [0x00u8, 0x03, 0xff, 0xff, 1, 2, 3, 4, 0xff, 0xff, 0x00, 0x00];
        let (index, data) = Md3ShaderCache::build(&[
            (10_660_768_930_612_169_347, Md3ShaderKind::Pixel, &warp),
            (7_701_374_662_829_573_288, Md3ShaderKind::Pixel, &comp),
        ]);
        // obfuscated on disk
        assert_ne!(&data[..4], &warp[..4]);
        let cache = Md3ShaderCache::parse(&index, &data).unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(
            cache.shader(10_660_768_930_612_169_347),
            Some((Md3ShaderKind::Pixel, warp.to_vec()))
        );
        assert_eq!(
            cache.shader(7_701_374_662_829_573_288),
            Some((Md3ShaderKind::Pixel, comp.to_vec()))
        );
        assert_eq!(cache.shader(1), None);
    }

    #[test]
    fn rejects_truncated_or_out_of_bounds_indexes() {
        assert_eq!(
            Md3ShaderCache::parse(&[0; 23], &[]).unwrap_err(),
            Md3CacheError::IndexLength(23)
        );
        let (index, data) = Md3ShaderCache::build(&[(5, Md3ShaderKind::Pixel, &[1, 2, 3, 4])]);
        assert!(matches!(
            Md3ShaderCache::parse(&index, &data[..3]),
            Err(Md3CacheError::RecordOutOfBounds { index: 0, .. })
        ));
    }
}
