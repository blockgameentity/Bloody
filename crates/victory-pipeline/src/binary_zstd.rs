//! Compressed store entries: zstd with a dictionary taken from one stored entry.
//!
//! b17: the store held 10,237 files of 2.2 MB each (22 GB) and a run read 4.16 GB of them. The
//! files are not 2 MB of distinct data: whatever the kind of pipeline (pre-raster, fragment,
//! vertex input, fragment output), about 1 MB of every driver binary is the same bytes at an
//! unaligned offset, so a long-range match finds it and a plain zstd of one file does not.
//! Measured on five entries with the first as the dictionary (`zstd -3 -D`): 2.12 MB -> 0.72 MB,
//! 2.23 -> 0.82, 2.15 -> 0.74, 2.12 -> 0.73, 2.34 -> 1.06 (3.0x); eight files together with
//! `--long` 18.4 MB -> 2.7 MB.
//!
//! File: `"VPBIN03Z"`, u64 dictionary id, u64 raw length, a zstd frame (with its own checksum)
//! of the whole `VPBIN002` encoding, which keeps its XXH3 sum: a decompressed entry is checked
//! exactly as an uncompressed one. The dictionary is a raw-content file
//! `<driver dir>/dict-<id>.zdict` (the largest binary of the first entry written, at most
//! [`MAX_DICT`] bytes), named by the first eight bytes of its XXH3-128. A reader that cannot
//! find a file's dictionary treats the entry as a miss (it is recompiled and rewritten).

use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use crate::binary_entry::Corrupt;

/// Marks a compressed entry (a different magic from `VPBIN002`: older readers see a corrupt file).
pub const MAGIC_Z: &[u8; 8] = b"VPBIN03Z";
/// The dictionary is cut to this (the shared part of a binary is about 1 MB).
pub const MAX_DICT: usize = 1 << 21;
/// A decompressed entry is never bigger than this (a torn length field).
const MAX_RAW: u64 = 1 << 32;
/// zstd level: the dictionary does the work, a higher level costs time for ~3 %.
const LEVEL: i32 = 3;

/// A dictionary and its id, with a lazily prepared thread-safe zstd decoder
/// dictionary so worker threads share one dictionary table instead of hashing
/// the 2 MiB dictionary once per thread.
#[derive(Clone)]
pub struct Dict {
    pub id: u64,
    pub bytes: Arc<Vec<u8>>,
    prepared: Arc<OnceLock<Arc<zstd::dict::DecoderDictionary<'static>>>>,
}

impl std::fmt::Debug for Dict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dict")
            .field("id", &self.id)
            .field("len", &self.bytes.len())
            .field("prepared", &self.prepared.get().is_some())
            .finish()
    }
}

impl Dict {
    /// The dictionary made of `bytes` (cut to [`MAX_DICT`]).
    pub fn new(mut bytes: Vec<u8>) -> Dict {
        bytes.truncate(MAX_DICT);
        let id = u64::from_le_bytes(victory_core::hash::hash(&bytes).as_bytes()[..8].try_into().expect("8 bytes"));
        Dict { id, bytes: Arc::new(bytes), prepared: Arc::new(OnceLock::new()) }
    }

    fn prepared_decoder(&self) -> Arc<zstd::dict::DecoderDictionary<'static>> {
        self.prepared
            .get_or_init(|| Arc::new(zstd::dict::DecoderDictionary::copy(&self.bytes)))
            .clone()
    }

    /// The file name of this dictionary in a driver directory.
    pub fn file_name(id: u64) -> String {
        format!("dict-{id:016x}.zdict")
    }
}

/// Whether `bytes` is a compressed entry.
pub fn is_compressed(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC_Z)
}

/// The dictionary id a compressed entry names.
pub fn dict_id(bytes: &[u8]) -> Result<u64, Corrupt> {
    if !is_compressed(bytes) {
        return Err(Corrupt::Magic);
    }
    let raw = bytes.get(8..16).ok_or(Corrupt::Truncated)?;
    Ok(u64::from_le_bytes(raw.try_into().expect("8 bytes")))
}

thread_local! {
    /// The compressor and decompressor with their dictionary loaded: preparing one costs a few
    /// milliseconds (the 2 MB dictionary is hashed), an entry only a few more.
    static ENC: RefCell<Option<(u64, zstd::bulk::Compressor<'static>)>> = const { RefCell::new(None) };
    static DEC: RefCell<Option<(u64, zstd::bulk::Decompressor<'static>)>> = const { RefCell::new(None) };
}

/// Drops this thread's cached zstd compressor/decompressor and loaded dictionary tables.
pub fn clear_thread_cache() {
    let _ = ENC.try_with(|c| {
        let _ = c.borrow_mut().take();
    });
    let _ = DEC.try_with(|c| {
        let _ = c.borrow_mut().take();
    });
}

/// `raw` (a `VPBIN002` encoding) compressed against `dict`.
pub fn compress(raw: &[u8], dict: &Dict) -> std::io::Result<Vec<u8>> {
    let frame = ENC.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_none_or(|(id, _)| *id != dict.id) {
            let mut c = zstd::bulk::Compressor::with_dictionary(LEVEL, &dict.bytes)?;
            c.include_checksum(true)?;
            *slot = Some((dict.id, c));
        }
        slot.as_mut().expect("just set").1.compress(raw)
    })?;
    let mut out = Vec::with_capacity(frame.len() + 24);
    out.extend_from_slice(MAGIC_Z);
    out.extend_from_slice(&dict.id.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&frame);
    Ok(out)
}

/// Expected decompressed byte length recorded in a compressed entry header.
pub fn expected_len(bytes: &[u8]) -> Result<usize, Corrupt> {
    if !is_compressed(bytes) {
        return Err(Corrupt::Magic);
    }
    let len = u64::from_le_bytes(bytes.get(16..24).ok_or(Corrupt::Truncated)?.try_into().expect("8 bytes"));
    if len == 0 || len > MAX_RAW {
        return Err(Corrupt::Shape("raw length"));
    }
    usize::try_from(len).map_err(|_| Corrupt::Shape("raw length"))
}

/// Decompresses `bytes` directly into a caller-provided slice `out` (which must
/// be at least [`expected_len`] bytes long), avoiding heap allocation when
/// reusing pooled buffers. Returns the number of bytes written.
pub fn decompress_into(bytes: &[u8], dict: &Dict, out: &mut [u8]) -> Result<usize, Corrupt> {
    let id = dict_id(bytes)?;
    if id != dict.id {
        return Err(Corrupt::Shape("dictionary id"));
    }
    let len = expected_len(bytes)?;
    if out.len() < len {
        return Err(Corrupt::Shape("output buffer too small"));
    }
    let frame = &bytes[24..];
    if crate::binary_fast::load_fast_enabled() {
        let ddict = dict.prepared_decoder();
        let mut d = zstd::bulk::Decompressor::with_prepared_dictionary(&ddict)
            .map_err(|_| Corrupt::Shape("dictionary"))?;
        let written = d.decompress_to_buffer(frame, &mut out[..len]).map_err(|_| Corrupt::Checksum)?;
        return if written == len { Ok(written) } else { Err(Corrupt::Truncated) };
    }
    DEC.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_none_or(|(have, _)| *have != dict.id) {
            let d = zstd::bulk::Decompressor::with_dictionary(&dict.bytes).map_err(|_| Corrupt::Shape("dictionary"))?;
            *slot = Some((dict.id, d));
        }
        let written = slot
            .as_mut()
            .expect("just set")
            .1
            .decompress_to_buffer(frame, &mut out[..len])
            .map_err(|_| Corrupt::Checksum)?;
        if written != len {
            return Err(Corrupt::Truncated);
        }
        Ok(written)
    })
}

/// Decompresses `bytes` using the shared prepared [`zstd::dict::DecoderDictionary`]
/// attached to `dict` (zero per-thread dictionary hashing).
pub fn decompress_shared(bytes: &[u8], dict: &Dict) -> Result<Vec<u8>, Corrupt> {
    let id = dict_id(bytes)?;
    if id != dict.id {
        return Err(Corrupt::Shape("dictionary id"));
    }
    let len = expected_len(bytes)?;
    let frame = &bytes[24..];
    let ddict = dict.prepared_decoder();
    let mut d = zstd::bulk::Decompressor::with_prepared_dictionary(&ddict)
        .map_err(|_| Corrupt::Shape("dictionary"))?;
    let out = d.decompress(frame, len).map_err(|_| Corrupt::Checksum)?;
    if out.len() != len {
        return Err(Corrupt::Truncated);
    }
    Ok(out)
}

/// The `VPBIN002` bytes inside the compressed entry `bytes`, given its dictionary.
pub fn decompress(bytes: &[u8], dict: &Dict) -> Result<Vec<u8>, Corrupt> {
    let id = dict_id(bytes)?;
    if id != dict.id {
        return Err(Corrupt::Shape("dictionary id"));
    }
    let len = expected_len(bytes)?;
    let frame = &bytes[24..];
    DEC.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_none_or(|(have, _)| *have != dict.id) {
            let d = zstd::bulk::Decompressor::with_dictionary(&dict.bytes).map_err(|_| Corrupt::Shape("dictionary"))?;
            *slot = Some((dict.id, d));
        }
        let out = slot.as_mut().expect("just set").1.decompress(frame, len).map_err(|_| Corrupt::Checksum)?;
        if out.len() != len {
            return Err(Corrupt::Truncated);
        }
        Ok(out)
    })
}

/// How a store writes entries (`VICTORY_STORE_COMPRESS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    /// Entries are written as they always were (the default). Compressed files are still read.
    #[default]
    Off,
    /// New entries are written compressed.
    Write,
    /// New entries are compressed, and an uncompressed entry a run reads is rewritten
    /// compressed (once: a store converts itself as the runs use it).
    Migrate,
}

impl Mode {
    /// `VICTORY_STORE_COMPRESS=0|1|migrate` (unset = off).
    pub fn parse(value: Option<&str>) -> Mode {
        match value.map(str::trim) {
            Some("1") | Some("write") => Mode::Write,
            Some("migrate") => Mode::Migrate,
            _ => Mode::Off,
        }
    }

    pub fn from_env() -> Mode {
        Mode::parse(std::env::var("VICTORY_STORE_COMPRESS").ok().as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for driver binaries: a shared body at different offsets and a distinct part.
    fn entry(seed: u8, shift: usize) -> Vec<u8> {
        let mut out = vec![seed; shift];
        let mut x = 0x9e37_79b9_u32;
        for _ in 0..200_000 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push((x >> 24) as u8);
        }
        out.extend((0..20_000u32).map(|i| (i as u8).wrapping_mul(seed)));
        out
    }

    #[test]
    fn an_entry_round_trips_and_shares_the_dictionarys_bytes() {
        let dict = Dict::new(entry(1, 0));
        let raw = entry(7, 333);
        let packed = compress(&raw, &dict).unwrap();
        assert!(is_compressed(&packed) && dict_id(&packed) == Ok(dict.id));
        assert!(packed.len() * 4 < raw.len(), "{} of {}", packed.len(), raw.len());
        assert_eq!(decompress(&packed, &dict).unwrap(), raw);
    }

    #[test]
    fn a_wrong_dictionary_or_a_torn_file_is_corrupt_and_never_a_wrong_entry() {
        let dict = Dict::new(entry(1, 0));
        let other = Dict::new(entry(2, 5));
        let packed = compress(&entry(7, 1), &dict).unwrap();
        assert_eq!(decompress(&packed, &other), Err(Corrupt::Shape("dictionary id")));
        assert!(decompress(&packed[..packed.len() / 2], &dict).is_err());
        let mut flipped = packed.clone();
        let at = flipped.len() - 9;
        flipped[at] ^= 0x55;
        assert!(decompress(&flipped, &dict).is_err(), "the frame checksum catches a flipped byte");
        assert_eq!(dict_id(b"VPBIN002xxxxxxxxxxxxxxxx"), Err(Corrupt::Magic));
        assert_eq!(dict_id(MAGIC_Z), Err(Corrupt::Truncated));
    }

    #[test]
    fn the_dictionary_id_is_its_content_and_it_is_cut() {
        assert_eq!(Dict::new(vec![1; 10]).id, Dict::new(vec![1; 10]).id);
        assert_ne!(Dict::new(vec![1; 10]).id, Dict::new(vec![2; 10]).id);
        assert_eq!(Dict::new(vec![3; MAX_DICT + 100]).bytes.len(), MAX_DICT);
        assert_eq!(Dict::file_name(0xab), "dict-00000000000000ab.zdict");
    }

    #[test]
    fn the_mode_reads_its_switch() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::Write);
        assert_eq!(Mode::parse(Some(" migrate\n")), Mode::Migrate);
    }
}
