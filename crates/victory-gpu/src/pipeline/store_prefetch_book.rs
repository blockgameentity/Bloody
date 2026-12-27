//! Shader containers missing from `shaders.rpf`, read from `<cache>/pipeline-book/known-shaders.bin`.
//!
//! `store_prefetch` looks in `native_unpacked` (`shaders.rpf.containers`) and `shaders.rpf`, skipping hashes cached in
//! `store-prefetch-absent.txt`. Some shaders the title binds are NOT in `shaders.rpf` (they live in `game_scarlett_master.exe`
//! or its DLLs, e.g. `sources::with_binaries`): in w413..w419, 7 such hashes caused all 15 `store_prefetch.no_container`
//! entries — including 5 `post_or_present` pipelines (`5fdfc8d9993a7b3b` + `a65d3d1c7388e353` / `92ad5a003cb11690`),
//! `PS_BlitColourAndDepth` (2 topos), `PS_DistantLights`, and `PS_DeferredTextured` (+ 6 quad twins) — which accounted for
//! nearly all remaining `t.pipe_wait` time after `recent_book` landed (e.g. 39 of 41.2 ms in w419-plain).
//!
//! Every one of those 7 containers is already recorded in `pipeline-book/known-shaders.bin`. This module fills only the
//! hashes that `native_unpacked` / `shaders.rpf` did not provide (without touching `store-prefetch-absent.txt`), checking
//! each read payload's XXH3-128 prefix before inserting it.
//!
//! `VICTORY_STORE_PREFETCH_BOOK_SHADERS=0` = old (do not read `known-shaders.bin`). Runtime, no warm.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use rustc_hash::{FxHashMap, FxHashSet};

use super::{ContainerBytes, hash16_u64, parse_hash16};

/// Whether the fallback to `pipeline-book/known-shaders.bin` is active (default on; `=0` = old).
#[inline]
pub(super) fn enabled() -> bool {
    enabled_from(std::env::var("VICTORY_STORE_PREFETCH_BOOK_SHADERS").ok().as_deref())
}

#[inline]
fn enabled_from(raw: Option<&str>) -> bool {
    raw.map(str::trim) != Some("0")
}

/// Fills entries of `wanted` that `found` does not yet hold from `book_dir/known-shaders.bin`.
/// Returns how many containers were added.
pub(super) fn fill(
    book_dir: &Path,
    wanted: &FxHashSet<String>,
    found: &mut FxHashMap<u64, ContainerBytes>,
) -> usize {
    let mut missing: FxHashSet<u64> = FxHashSet::default();
    for hex in wanted {
        if let Some(key) = parse_hash16(hex)
            && !found.contains_key(&key)
        {
            missing.insert(key);
        }
    }
    if missing.is_empty() {
        return 0;
    }
    let mut places: FxHashMap<u64, (u64, u32)> = FxHashMap::default();
    super::super::record::walk_shaders(book_dir, |_, hash, at, len| {
        let key = u64::from_be_bytes(hash[..8].try_into().expect("8 bytes"));
        if missing.contains(&key) {
            places.entry(key).or_insert((at, len));
        }
    });
    if places.is_empty() {
        return 0;
    }
    let Ok(mut file) = std::fs::File::open(book_dir.join(super::super::record::SHADERS)) else {
        return 0;
    };
    let mut added = 0usize;
    for (key, (at, len)) in places {
        let mut bytes = vec![0u8; len as usize];
        if file.seek(SeekFrom::Start(at)).is_err() || file.read_exact(&mut bytes).is_err() {
            continue;
        }
        if hash16_u64(&bytes) != key {
            continue;
        }
        found.insert(key, ContainerBytes::Owned(bytes));
        added += 1;
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::store_prefetch::hash16;

    fn write_entry(buf: &mut Vec<u8>, stage: u8, hash: [u8; 32], payload: &[u8]) {
        buf.push(stage);
        buf.extend_from_slice(&hash);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    }

    fn full_hash(bytes: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[..16].copy_from_slice(victory_core::hash::hash(bytes).as_bytes());
        out
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("victory-sp-book-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn switch_defaults_on_and_zero_turns_it_off() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("")));
        assert!(enabled_from(Some("1")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some(" 0 ")));
    }

    #[test]
    fn fills_only_missing_verified_hashes_from_known_shaders() {
        let dir = temp_dir("fill");
        let existing_bytes = b"DXBC-already-in-rpf";
        let missing_bytes = b"DXBC-embedded-in-exe-only";
        let bad_bytes = b"DXBC-corrupted-payload";
        let claimed_bad_key = b"DXBC-what-header-claimed";

        let mut file_bytes = Vec::new();
        write_entry(&mut file_bytes, 0, full_hash(existing_bytes), b"should-not-overwrite");
        write_entry(&mut file_bytes, 1, full_hash(missing_bytes), missing_bytes);
        write_entry(&mut file_bytes, 7, full_hash(claimed_bad_key), bad_bytes);
        std::fs::write(dir.join(crate::pipeline::record::SHADERS), file_bytes).unwrap();

        let existing_h = hash16(existing_bytes);
        let missing_h = hash16(missing_bytes);
        let bad_h = hash16(claimed_bad_key);
        let wanted: FxHashSet<String> = [existing_h.clone(), missing_h.clone(), bad_h.clone()].into_iter().collect();

        let mut found: FxHashMap<u64, ContainerBytes> = FxHashMap::default();
        let existing_key = hash16_u64(existing_bytes);
        found.insert(existing_key, ContainerBytes::Owned(existing_bytes.to_vec()));

        let added = fill(&dir, &wanted, &mut found);
        assert_eq!(added, 1, "only the missing verified hash should be added");
        let ContainerBytes::Owned(kept) = &found[&existing_key] else { panic!("owned") };
        assert_eq!(kept, existing_bytes, "existing container must not be replaced");
        let ContainerBytes::Owned(got) = &found[&hash16_u64(missing_bytes)] else { panic!("owned") };
        assert_eq!(got, missing_bytes);
        assert!(!found.contains_key(&hash16_u64(claimed_bad_key)), "hash mismatch must be rejected");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn absent_cached_hash_is_recovered_without_clearing_absent_list() {
        let dir = temp_dir("absent");
        let exe_shader = b"DXBC-blit-not-in-shaders-rpf";
        let mut file_bytes = Vec::new();
        write_entry(&mut file_bytes, 0, full_hash(exe_shader), exe_shader);
        std::fs::write(dir.join(crate::pipeline::record::SHADERS), file_bytes).unwrap();

        let h = hash16(exe_shader);
        let wanted: FxHashSet<String> = [h.clone()].into_iter().collect();
        let absent: FxHashSet<String> = [h.clone()].into_iter().collect();
        let to_scan = super::super::absent::left_to_scan(&wanted, &absent);
        assert!(to_scan.is_empty(), "absent cache skips shaders.rpf scan");

        let mut found: FxHashMap<u64, ContainerBytes> = FxHashMap::default();
        assert_eq!(fill(&dir, &wanted, &mut found), 1, "book fallback recovers it from full wanted");
        assert!(found.contains_key(&hash16_u64(exe_shader)));
        assert_eq!(fill(&dir, &wanted, &mut found), 0, "second call sees nothing missing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_book_file_returns_zero() {
        let dir = temp_dir("empty");
        let wanted: FxHashSet<String> = ["1111111111111111".to_owned()].into_iter().collect();
        let mut found = FxHashMap::default();
        assert_eq!(fill(&dir, &wanted, &mut found), 0);
        assert!(found.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
