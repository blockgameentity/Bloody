//! The identity of the pipeline cache files, for the indexes that remember what
//! the offline warm already built (`victory-gpu`'s `warm-spirv.idx`, the soak's
//! `warm-built*.idx`).
//!
//! An index is only true while the cache files still hold what was built: a
//! file another driver wrote, a purged or replaced file, or one that shrank
//! invalidates it; a grown one keeps it. The identity used to be the first 32
//! bytes of each file plus its length, compared byte for byte. Bytes 20..28 of
//! our header ([`crate::cache`]) are the *data length*, so every save that grew
//! the cache (each checkpoint of another warm, the SIGTERM flush, every game
//! load) changed the "header" and threw the whole index away: all warms in
//! `target/loop/warmd-*.log` (2026-12-11/12) logged `unchanged=0`, and each
//! re-asked the driver for all ~3,245 hot pipelines after any translator
//! change. Now the length field is left out of the comparison; what is kept is
//! our magic, format version and fingerprint (adapter name + format), and the
//! driver's own header (vendor, device, `pipelineCacheUUID`) behind it.

use std::path::Path;

/// The cache files of a pipeline cache directory an index is keyed to.
pub const FILES: [&str; 2] = ["pipeline.cache", "compute/pipeline.cache"];

/// `VICTORIA` in hex: the start of a file in our format.
const MAGIC_HEX: &str = "564943544f524941";
/// Our header is magic (8), version (4), fingerprint (8), data length (8);
/// the driver's `VkPipelineCacheHeaderVersionOne` (32) follows it.
const LENGTH_HEX: std::ops::Range<usize> = 40..56;
/// Bytes read: our header plus the driver's.
const READ: usize = 28 + 32;

/// `header hex : length` of the file at `path` (`-` when it cannot be read).
pub fn file_identity(path: &Path) -> String {
    let Ok(mut f) = std::fs::File::open(path) else {
        return "-".to_owned();
    };
    let Ok(meta) = f.metadata() else {
        return "-".to_owned();
    };
    let mut head = [0u8; READ];
    let mut got = 0;
    while got < READ {
        match std::io::Read::read(&mut f, &mut head[got..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => got += n,
        }
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(got * 2 + 21);
    for &b in &head[..got] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out.push(':');
    use std::fmt::Write as _;
    let _ = write!(out, "{}", meta.len());
    out
}

/// The identity of every file of [`FILES`] under `dir`, space separated.
pub fn identity(dir: &Path) -> String {
    let mut out = String::with_capacity(FILES.len() * (READ * 2 + 22));
    for (i, rel) in FILES.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&file_identity(&dir.join(rel)));
    }
    out
}

/// The binary store's identity file (`victory_pipeline::ID_FILE`), for
/// crates that do not depend on the store itself.
pub const BINARY_ID_FILE: &str = victory_pipeline::ID_FILE;

/// The word that marks an identity (and an index file name) as the binary
/// store's (`VICTORY_PIPELINE_STORE=binary`).
const BINARY_WORD: &str = "store=binary";

/// [`identity`] of the store a run builds into: the cache files, or with
/// `binary` the binary store's `store.id` (which names driver + global key,
/// so a driver update or a purged store invalidates the index and a growing
/// store keeps it). The two never hold for each other.
pub fn identity_in(dir: &Path, binary: bool) -> String {
    if !binary {
        return identity(dir);
    }
    let store = std::env::var_os("VICTORY_PIPELINE_BINARY_DIR")
        .map_or_else(|| crate::pipeline_binary::store_dir(dir), std::path::PathBuf::from);
    format!("{} {BINARY_WORD}", file_identity(&store.join(victory_pipeline::ID_FILE)))
}

/// Bumped when something outside the SPIR-V changes what a *graphics* pipeline
/// compiles to (dynamic states, linking): every index of built pipelines carries it, and `scripts/warmd` reads it from this line.
/// 2 = cull mode and front face are dynamic states (2026-12-25).
/// 3 = the title layout declares the push range of `wg_fold` (2026-12-26): every pipeline is built against another layout.
/// 4 = stores without the driver's dictionary (`pipeline_binary::driver_cache`, 2026-12-26): `warmd` cannot see that the store is another.
/// 5 = depth bias and its enable are dynamic states (2026-12-26): every graphics pipeline and pre-raster part.
/// 6 = depth clamp and depth clip enables are dynamic states when supported (2026-12-27): every graphics pipeline and pre-raster part.
/// 7 = depth bounds test enable and bounds min/max are dynamic states when `depthBounds` is supported (2026-12-27): every graphics pipeline and fragment-shader part.
pub const STATE_VERSION: &str = "warm-state-7";

/// The index file `base` (`warm-spirv.idx`, `warm-built.idx`, ...) of a store:
/// the binary store keeps its own (`warm-spirv.binary.idx`), so switching the
/// store back and forth never throws the other one's index away.
pub fn index_file(base: &str, binary: bool) -> String {
    match (binary, base.strip_suffix(".idx")) {
        (true, Some(stem)) if !stem.ends_with(".binary") => format!("{stem}.binary.idx"),
        _ => base.to_owned(),
    }
}

/// Whether an index file name is a binary store's ([`index_file`]).
pub fn index_is_binary(name: &str) -> bool {
    name.ends_with(".binary.idx")
}

/// The part of a header that does not move when the cache grows, as `(prefix, suffix)`:
/// everything except our data-length field for a file in our format; `(header, "")` otherwise.
fn stable_parts(header: &str) -> (&str, &str) {
    if header.starts_with(MAGIC_HEX) && header.len() >= LENGTH_HEX.end {
        (&header[..LENGTH_HEX.start], &header[LENGTH_HEX.end..])
    } else {
        (header, "")
    }
}

/// Returns whether `(a0, a1)` equals `(b0, b1)` when concatenated, without allocating.
#[inline]
fn concat_eq(a: (&str, &str), b: (&str, &str)) -> bool {
    let (a0, a1) = (a.0.as_bytes(), a.1.as_bytes());
    let (b0, b1) = (b.0.as_bytes(), b.1.as_bytes());
    if a0.len() + a1.len() != b0.len() + b1.len() {
        return false;
    }
    a0.iter().chain(a1).eq(b0.iter().chain(b1))
}

/// Returns whether `(a0, a1)` is a strict prefix of `(b0, b1)` when concatenated, without allocating.
#[inline]
fn concat_is_strict_prefix(a: (&str, &str), b: (&str, &str)) -> bool {
    let (a0, a1) = (a.0.as_bytes(), a.1.as_bytes());
    let (b0, b1) = (b.0.as_bytes(), b.1.as_bytes());
    a0.len() + a1.len() < b0.len() + b1.len()
        && a0
            .iter()
            .chain(a1)
            .zip(b0.iter().chain(b1))
            .all(|(x, y)| x == y)
}

/// Whether one file's identity still holds: same stable header (an index
/// written by the 32-byte reader records less of the driver header, which
/// must then be a prefix of what is read now), and no shorter than recorded.
fn part_holds(recorded: &str, now: &str) -> bool {
    match (recorded.split_once(':'), now.split_once(':')) {
        (Some((rh, rl)), Some((nh, nl))) => {
            let (rs, ns) = (stable_parts(rh), stable_parts(nh));
            let header = concat_eq(rs, ns)
                || (rh.starts_with(MAGIC_HEX) && concat_is_strict_prefix(rs, ns));
            header && nl.parse::<u64>().unwrap_or(0) >= rl.parse::<u64>().unwrap_or(u64::MAX)
        }
        (None, None) => recorded == now,
        _ => false,
    }
}

/// Whether an index recorded with identity `recorded` is still true for a
/// directory whose identity is `now`. Space-separated words that are not file
/// identities (`translator=...`) must match exactly.
pub fn holds(recorded: &str, now: &str) -> bool {
    let mut a = recorded.split(' ');
    let mut b = now.split(' ');
    loop {
        match (a.next(), b.next()) {
            (Some(r), Some(n)) => {
                if !part_holds(r, n) {
                    return false;
                }
            }
            (None, None) => return true,
            _ => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Our header + a driver header, as hex, for a cache whose data is `len` bytes.
    fn header(fingerprint: u64, len: u64, uuid: u8) -> String {
        let mut b = Vec::new();
        b.extend_from_slice(b"VICTORIA");
        b.extend_from_slice(&1u32.to_ne_bytes());
        b.extend_from_slice(&fingerprint.to_ne_bytes());
        b.extend_from_slice(&len.to_ne_bytes());
        b.extend_from_slice(&32u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&0x10deu32.to_le_bytes());
        b.extend_from_slice(&0x2684u32.to_le_bytes());
        b.extend_from_slice(&[uuid; 16]);
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn id(fingerprint: u64, len: u64, uuid: u8) -> String {
        format!("{}:{}", header(fingerprint, len, uuid), len + 28)
    }

    #[test]
    fn a_grown_cache_keeps_the_index() {
        // The real failure: the data length in the header moved with every save.
        let before = format!("{} {}", id(7, 2_129_483, 9), id(7, 274_294_016, 9));
        let after = format!("{} {}", id(7, 2_200_000, 9), id(7, 300_000_000, 9));
        assert!(holds(&before, &after));
        assert!(holds(&before, &before));
    }

    #[test]
    fn a_shrunk_replaced_or_foreign_cache_drops_it() {
        let before = id(7, 1000, 9);
        assert!(!holds(&before, &id(7, 999, 9)), "shrunk");
        assert!(!holds(&before, &id(8, 2000, 9)), "another adapter or format");
        assert!(!holds(&before, &id(7, 2000, 3)), "another driver cache UUID");
        assert!(!holds(&before, "-"), "gone");
        assert!(!holds(&format!("{before} -"), &before), "file count");
        assert!(holds("- -", "- -"));
    }

    #[test]
    fn an_index_written_by_the_32_byte_reader_still_holds() {
        // The identity line of /home/desu/gta6/cache/vulkan-pipelines/warm-spirv.idx (2026-12-12).
        let old = "564943544f5249410100000065e7a3ea1d04a3b14b7e20000000000020000000:2129511";
        // What the new reader sees after the cache grew: same fingerprint, longer data.
        let mut now = header(0, 2_300_000, 9);
        now.replace_range(24..40, "65e7a3ea1d04a3b1");
        assert!(holds(old, &format!("{now}:2300028")));
        // A different fingerprint is still a different cache.
        let other = header(0, 2_300_000, 9);
        assert!(!holds(old, &format!("{other}:2300028")));
    }

    #[test]
    fn non_identity_words_must_match_exactly() {
        let a = format!("{} translator=abc", id(7, 10, 1));
        assert!(holds(&a, &format!("{} translator=abc", id(7, 20, 1))));
        assert!(!holds(&a, &format!("{} translator=abd", id(7, 20, 1))));
    }

    #[test]
    fn the_binary_store_has_its_own_identity_and_index_files() {
        assert_eq!(index_file("warm-spirv.idx", false), "warm-spirv.idx");
        assert_eq!(index_file("warm-spirv.idx", true), "warm-spirv.binary.idx");
        assert_eq!(index_file("warm-built-00ff.idx", true), "warm-built-00ff.binary.idx");
        assert_eq!(index_file("warm-built.binary.idx", true), "warm-built.binary.idx");
        assert!(index_is_binary(&index_file("warm-built.idx", true)));
        assert!(!index_is_binary("warm-built.idx"));

        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("binaries");
        std::fs::create_dir_all(&store).unwrap();
        let none = identity_in(dir.path(), true);
        assert!(none.ends_with(BINARY_WORD), "{none}");
        assert!(!holds(&identity(dir.path()), &none), "never the cache's identity");
        std::fs::write(store.join(victory_pipeline::ID_FILE), "aa".repeat(16) + "\n").unwrap();
        let first = identity_in(dir.path(), true);
        assert!(!holds(&none, &first), "a store that appeared is another store");
        assert!(holds(&first, &identity_in(dir.path(), true)), "a growing store keeps the index");
        // A driver update rewrites store.id with another directory name.
        std::fs::write(store.join(victory_pipeline::ID_FILE), "bb".repeat(16) + "\n").unwrap();
        assert!(!holds(&first, &identity_in(dir.path(), true)));
    }

    #[test]
    fn identity_reads_files_on_disk() {
        let dir = std::env::temp_dir().join(format!("cache-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        let bytes = |len: u64| {
            let h = header(5, len, 2);
            let mut b: Vec<u8> = (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect();
            b.resize(28 + len as usize, 0xab);
            b
        };
        std::fs::write(dir.join("pipeline.cache"), bytes(100)).unwrap();
        let first = identity(&dir);
        assert!(first.ends_with(" -"), "{first}");
        std::fs::write(dir.join("pipeline.cache"), bytes(500)).unwrap();
        assert!(holds(&first, &identity(&dir)));
        std::fs::write(dir.join("pipeline.cache"), bytes(50)).unwrap();
        assert!(!holds(&first, &identity(&dir)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
