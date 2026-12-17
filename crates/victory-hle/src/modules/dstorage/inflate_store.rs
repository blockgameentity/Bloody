//! On-disk format, atomic temp+rename writes, directory scanning, and
//! oldest-mtime eviction for [`super::InflateCache`].

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

pub(super) const MAGIC: [u8; 8] = *b"VDSTINF1";
pub(super) const HEADER_LEN: usize = 40;
pub(super) const EVICT_TARGET_PCT: u64 = 85;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static EVICTED: AtomicU64 = AtomicU64::new(0);

pub(super) struct PendingEntry {
    pub src_hash: [u8; 16],
    pub src_len: u32,
    pub src_crc32: u32,
    pub decoded: Vec<u8>,
}

pub(super) fn entry_path_in(root: &Path, src_hash: &[u8; 16]) -> PathBuf {
    let hex = victory_core::hash::Hash::from_bytes(*src_hash).to_hex();
    root.join(&hex[..2]).join(format!("{hex}.zinf"))
}

pub(super) fn encode_header(
    src_hash: &[u8; 16],
    src_len: u32,
    src_crc32: u32,
    dst_crc32: u32,
    decoded_len: u32,
) -> [u8; HEADER_LEN] {
    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..8].copy_from_slice(&MAGIC);
    hdr[8..24].copy_from_slice(src_hash);
    hdr[24..28].copy_from_slice(&src_len.to_le_bytes());
    hdr[28..32].copy_from_slice(&src_crc32.to_le_bytes());
    hdr[32..36].copy_from_slice(&dst_crc32.to_le_bytes());
    hdr[36..40].copy_from_slice(&decoded_len.to_le_bytes());
    hdr
}

pub(super) fn validate_entry(
    raw: &[u8],
    expected_hash: &[u8; 16],
    expected_src_len: u32,
    expected_src_crc32: u32,
) -> Option<usize> {
    if raw.len() < HEADER_LEN || raw[0..8] != MAGIC || raw[8..24] != expected_hash[..] {
        return None;
    }
    let src_len = u32::from_le_bytes(raw[24..28].try_into().ok()?);
    let src_crc32 = u32::from_le_bytes(raw[28..32].try_into().ok()?);
    let dst_crc32 = u32::from_le_bytes(raw[32..36].try_into().ok()?);
    let decoded_len = u32::from_le_bytes(raw[36..40].try_into().ok()?) as usize;
    if src_len != expected_src_len || src_crc32 != expected_src_crc32 {
        return None;
    }
    if raw.len() != HEADER_LEN.checked_add(decoded_len)? {
        return None;
    }
    if zlib_rs::crc32::crc32(0, &raw[HEADER_LEN..]) != dst_crc32 {
        return None;
    }
    Some(decoded_len)
}

pub(super) fn sub_saturating(atom: &AtomicU64, delta: u64) {
    let mut cur = atom.load(Ordering::Relaxed);
    while let Err(next) = atom.compare_exchange_weak(
        cur,
        cur.saturating_sub(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = next;
    }
}

pub(super) fn persist_entry(
    root: &Path,
    max_bytes: u64,
    total_bytes: &AtomicU64,
    entry: &PendingEntry,
) -> std::io::Result<()> {
    let Ok(decoded_len) = u32::try_from(entry.decoded.len()) else {
        return Ok(());
    };
    let final_path = entry_path_in(root, &entry.src_hash);
    if final_path.exists() {
        return Ok(());
    }
    let entry_size = HEADER_LEN as u64 + entry.decoded.len() as u64;
    if total_bytes.load(Ordering::Relaxed).saturating_add(entry_size) > max_bytes {
        let target = (max_bytes * EVICT_TARGET_PCT / 100).saturating_sub(entry_size);
        evict_to_target(root, total_bytes, target);
    }
    let Some(shard_dir) = final_path.parent() else {
        return Ok(());
    };
    fs::create_dir_all(shard_dir)?;

    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let hex = victory_core::hash::Hash::from_bytes(entry.src_hash).to_hex();
    let tmp_path = shard_dir.join(format!("{hex}.tmp.{pid}.{seq}"));

    let dst_crc32 = zlib_rs::crc32::crc32(0, &entry.decoded);
    let header = encode_header(
        &entry.src_hash,
        entry.src_len,
        entry.src_crc32,
        dst_crc32,
        decoded_len,
    );

    let write_result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(&header)?;
        file.write_all(&entry.decoded)?;
        file.flush()?;
        drop(file);
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        if final_path.exists() {
            return Ok(());
        }
        return Err(err);
    }
    total_bytes.fetch_add(entry_size, Ordering::Relaxed);
    Ok(())
}

pub(super) fn scan_entries(root: &Path) -> (u64, Vec<(PathBuf, u64, SystemTime)>) {
    let mut total = 0u64;
    let mut files = Vec::new();
    let Ok(shards) = fs::read_dir(root) else {
        return (0, files);
    };
    for shard in shards.flatten() {
        let path = shard.path();
        let Ok(ft) = shard.file_type() else { continue };
        if ft.is_file() {
            if is_temp_file(&path) {
                let _ = fs::remove_file(&path);
            }
            continue;
        }
        if !ft.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(&path) else { continue };
        for entry in entries.flatten() {
            let epath = entry.path();
            if is_temp_file(&epath) {
                let _ = fs::remove_file(&epath);
                continue;
            }
            if epath.extension().and_then(|s| s.to_str()) != Some("zinf") {
                continue;
            }
            if let Ok(meta) = entry.metadata() && meta.is_file() {
                let len = meta.len();
                let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                total = total.saturating_add(len);
                files.push((epath, len, modified));
            }
        }
    }
    (total, files)
}

pub(super) fn is_temp_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.contains(".tmp."))
}

pub(super) fn reconcile_store(root: &Path, max_bytes: u64, total_bytes: &AtomicU64) {
    let (total, mut files) = scan_entries(root);
    total_bytes.store(total, Ordering::Relaxed);
    if total > max_bytes {
        let target = max_bytes * EVICT_TARGET_PCT / 100;
        evict_sorted(&mut files, total_bytes, target);
    }
}

pub(super) fn evict_to_target(root: &Path, total_bytes: &AtomicU64, target: u64) {
    let (total, mut files) = scan_entries(root);
    total_bytes.store(total, Ordering::Relaxed);
    if total > target {
        evict_sorted(&mut files, total_bytes, target);
    }
}

fn evict_sorted(
    files: &mut Vec<(PathBuf, u64, SystemTime)>,
    total_bytes: &AtomicU64,
    target: u64,
) {
    files.sort_unstable_by_key(|(_, _, mtime)| *mtime);
    for (path, len, _) in files.drain(..) {
        if total_bytes.load(Ordering::Relaxed) <= target {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            sub_saturating(total_bytes, len);
            EVICTED.fetch_add(1, Ordering::Relaxed);
        }
    }
}
