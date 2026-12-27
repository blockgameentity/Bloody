//! O8: Single `mmap` shader packfile (`shaders.pack`) for `fast_cache`.
//!
//! Replaces 26,500+ individual `<prefix>/<hash>.zst` `open()`/`read()`/`stat()`
//! syscalls with a single `mmap` + O(log N) binary search over a sorted 24-byte
//! index table (~14 comparisons, zero heap allocation per lookup).
//!
//! On by default; `VICTORY_SHADER_PACKFILE=0` opts out and falls back to
//! per-file `.zst` reads.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use memmap2::Mmap;

const MAGIC: &[u8; 4] = b"VSPK";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 16;
const ENTRY_BYTES: usize = 24;
const FILE_NAME: &str = "shaders.pack";

/// Whether O8 `mmap` packfile lookup is enabled (default ON;
/// `VICTORY_SHADER_PACKFILE=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_SHADER_PACKFILE").is_some_and(|v| v == "0"))
}

/// An open, memory-mapped `shaders.pack` file.
pub struct Packfile {
    map: Mmap,
    count: usize,
}

impl Packfile {
    /// Opens and validates `<dir>/shaders.pack`, if present.
    pub fn open(dir: &Path) -> Option<Self> {
        let path = dir.join(FILE_NAME);
        let file = File::open(path).ok()?;
        // SAFETY: `shaders.pack` is replaced atomically via rename and never
        // mutated in place while mapped.
        let map = unsafe { Mmap::map(&file).ok()? };
        if map.len() < HEADER_BYTES || &map[..4] != MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(map[4..8].try_into().ok()?);
        if version != VERSION {
            return None;
        }
        let count = u32::from_le_bytes(map[8..12].try_into().ok()?) as usize;
        let index_end = HEADER_BYTES.checked_add(count.checked_mul(ENTRY_BYTES)?)?;
        if index_end > map.len() {
            return None;
        }
        Some(Self { map, count })
    }

    fn entry_hash(&self, i: usize) -> u64 {
        let at = HEADER_BYTES + i * ENTRY_BYTES;
        u64::from_le_bytes(self.map[at..at + 8].try_into().unwrap())
    }

    fn entry_slice(&self, i: usize) -> Option<&[u8]> {
        let at = HEADER_BYTES + i * ENTRY_BYTES;
        let offset = u64::from_le_bytes(self.map[at + 8..at + 16].try_into().ok()?) as usize;
        let len = u32::from_le_bytes(self.map[at + 16..at + 20].try_into().ok()?) as usize;
        self.map.get(offset..offset.checked_add(len)?)
    }

    /// Looks up the compressed `zstd` payload for 16-hex-char `hash` in O(log N).
    pub fn get(&self, hash: &str) -> Option<&[u8]> {
        let key = u64::from_str_radix(hash, 16).ok()?;
        self.get_key(key)
    }

    /// Looks up the compressed `zstd` payload for a parsed 64-bit `key` in O(log N).
    pub fn get_key(&self, key: u64) -> Option<&[u8]> {
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.entry_hash(mid).cmp(&key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return self.entry_slice(mid),
            }
        }
        None
    }

    /// Batch lookup for 64-bit `keys`, writing payload slices into `out`.
    /// Uses the 4-way branchless Blood `select_u64` pow2 binary search when enabled
    /// (`VICTORY_BLOOD_SPIRV_COST=0` opts out to the scalar Rust loop).
    pub fn get_batch<'a>(&'a self, keys: &[u64], out: &mut [Option<&'a [u8]>]) {
        assert_eq!(keys.len(), out.len());
        if crate::spirv_cost::blood_enabled()
            && self.map.as_ptr().cast::<u64>().is_aligned()
        {
            let n_u64 = self.map.len() / 8;
            // SAFETY: `Mmap` is aligned to `u64` (checked above), `n_u64 * 8 <= self.map.len()`,
            // and `self.map` is immutable for the lifetime of `&self`.
            let map_u64 = unsafe { std::slice::from_raw_parts(self.map.as_ptr().cast::<u64>(), n_u64) };
            let mut offsets = vec![u64::MAX; keys.len()];
            let mut lens = vec![0u64; keys.len()];
            if victory_blood::spirv_cost::packfile_lookup_batch_u64(
                map_u64,
                self.map.len(),
                self.count,
                keys,
                &mut offsets,
                &mut lens,
            ) {
                for (i, slot) in out.iter_mut().enumerate() {
                    let off = offsets[i];
                    let len = lens[i];
                    *slot = if off != u64::MAX {
                        let start = off as usize;
                        start.checked_add(len as usize).and_then(|end| self.map.get(start..end))
                    } else {
                        None
                    };
                }
                return;
            }
        }
        for (i, &key) in keys.iter().enumerate() {
            out[i] = self.get_key(key);
        }
    }

    /// Number of entries in this packfile.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether this packfile has no entries.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Process-wide lazily-mapped packfile for `dir`.
fn process_packfile(dir: &Path) -> Option<&'static (PathBuf, Packfile)> {
    if !enabled() {
        return None;
    }
    static PACK: OnceLock<Option<(PathBuf, Packfile)>> = OnceLock::new();
    PACK.get_or_init(|| Packfile::open(dir).map(|p| (dir.to_path_buf(), p)))
        .as_ref()
}

/// Process-wide lazily-mapped packfile lookup for `dir`.
pub fn load_bytes(dir: &Path, hash: &str) -> Option<Vec<u8>> {
    let pair = process_packfile(dir)?;
    if pair.0 != dir {
        return Packfile::open(dir)?.get(hash).map(|s| s.to_vec());
    }
    pair.1.get(hash).map(|s| s.to_vec())
}

/// Fast zero-allocation membership check in `<dir>/shaders.pack`.
pub fn contains(dir: &Path, hash: &str) -> bool {
    let Some(pair) = process_packfile(dir) else {
        return false;
    };
    if pair.0 != dir {
        return Packfile::open(dir).is_some_and(|p| p.get(hash).is_some());
    }
    pair.1.get(hash).is_some()
}

/// Packs all `<dir>/<prefix>/<hash>.zst` files into `<dir>/shaders.pack`
/// atomically (`tmp` + rename). Returns the number of entries packed.
pub fn rebuild(dir: &Path) -> Result<usize, String> {
    let mut items: Vec<(u64, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let Ok(sub) = std::fs::read_dir(entry.path()) else {
            continue;
        };
        for f in sub.flatten() {
            let name = f.file_name();
            let Some(stem) = name.to_str().and_then(|s| s.strip_suffix(".zst")) else {
                continue;
            };
            let Ok(hash) = u64::from_str_radix(stem, 16) else {
                continue;
            };
            items.push((hash, f.path()));
        }
    }
    items.sort_unstable_by_key(|(h, _)| *h);
    items.dedup_by_key(|(h, _)| *h);

    let mut payloads: Vec<(u64, Vec<u8>)> = Vec::with_capacity(items.len());
    for (hash, path) in items {
        if let Ok(bytes) = std::fs::read(&path) {
            payloads.push((hash, bytes));
        }
    }

    let count = payloads.len();
    let count_u32 = u32::try_from(count).map_err(|_| "too many shader packfile entries".to_owned())?;
    let mut offset = (HEADER_BYTES + count * ENTRY_BYTES) as u64;

    let tmp_path = dir.join(format!("{FILE_NAME}.tmp.{}", std::process::id()));
    let final_path = dir.join(FILE_NAME);
    {
        let file = File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(1024 * 1024, file);
        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&count_u32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;

        for (hash, bytes) in &payloads {
            let len = u32::try_from(bytes.len()).map_err(|_| "shader entry > 4 GiB".to_owned())?;
            w.write_all(&hash.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&offset.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&len.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;
            offset += u64::from(len);
        }
        for (_, bytes) in &payloads {
            w.write_all(bytes).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    std::fs::rename(&tmp_path, &final_path)
        .map_err(|e| format!("rename {}: {e}", final_path.display()))?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebuild_and_binary_search_mmap_packfile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let entries = [
            ("0000000000000001", b"alpha-zstd-payload".as_slice()),
            ("deadbeefcafebabe", b"beta-zstd-payload".as_slice()),
            ("fffffffffffffffe", b"gamma-zstd-payload".as_slice()),
        ];
        for (h, payload) in entries {
            let sub = dir.path().join(&h[..2]);
            std::fs::create_dir_all(&sub).unwrap();
            std::fs::write(sub.join(format!("{h}.zst")), payload).unwrap();
        }
        let n = rebuild(dir.path()).expect("rebuild");
        assert_eq!(n, 3);

        let pack = Packfile::open(dir.path()).expect("open packfile");
        assert_eq!(pack.len(), 3);
        for (h, payload) in entries {
            assert_eq!(pack.get(h), Some(payload));
        }
        assert_eq!(pack.get("1234567890abcdef"), None);

        let keys: Vec<u64> = entries
            .iter()
            .map(|(h, _)| u64::from_str_radix(h, 16).unwrap())
            .chain(std::iter::once(0x1234567890abcdef))
            .collect();
        let mut out = vec![None; keys.len()];
        pack.get_batch(&keys, &mut out);
        assert_eq!(out[0], Some(entries[0].1));
        assert_eq!(out[1], Some(entries[1].1));
        assert_eq!(out[2], Some(entries[2].1));
        assert_eq!(out[3], None);
    }
}
