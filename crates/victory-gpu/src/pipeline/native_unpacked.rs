//! The shader archive's containers, unpacked, kept between runs.
//!
//! A pipeline description built from the archive ([`super::native_index`])
//! needs its container unpacked: an SGD5 record, deflate-packed. That was done
//! on the title thread that asked, the first time each container was needed,
//! and forgotten when the run ended -- so every boot paid it again: ~1.2 CPU-s
//! of zlib and record unpacking on the title's own threads in a 5.5 s perf
//! profile of the boot, for the same few thousand containers every time.
//!
//! So what a run unpacks is written next to the archive's saved index
//! (`<index>.containers`), and the next run maps that file and reads the
//! containers out of it. The file is only used for the archive it was written
//! for (the index's stamp: size and modification time); anything else, or a
//! file that does not parse, is ignored and rebuilt.
//!
//! Writing happens on a thread of its own once the unpacking has been quiet
//! for [`QUIET`]: the old entries and the new go to a temporary file which is
//! then renamed over the old one, so a run killed mid-write (every soak ends
//! with a kill) leaves the previous file whole.
//!
//! Format: `VNCC`, u32 version, u64 archive size, u64 archive mtime, u32
//! count, then per entry u64 record offset, u64 start, u32 length (the start
//! counted from the end of the table), then the bytes.

use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

const MAGIC: &[u8; 4] = b"VNCC";
const VERSION: u32 = 1;
const HEAD: usize = 28;
const ENTRY: usize = 8 + 8 + 4;
/// How long unpacking has to be quiet before what it found is written.
const QUIET: Duration = Duration::from_secs(5);

struct Store {
    path: PathBuf,
    stamp: (u64, u64),
    /// The file as the run began, and where each container is in it.
    kept: Option<(memmap2::Mmap, FxHashMap<u64, (usize, usize)>)>,
}

static STORE: OnceLock<Store> = OnceLock::new();
/// Containers this run unpacked that the file does not hold yet.
static NEW: Mutex<Vec<(u64, &'static [u8])>> = Mutex::new(Vec::new());
static LAST_NEW: Mutex<Option<Instant>> = Mutex::new(None);
static WRITER: AtomicBool = AtomicBool::new(false);
static HITS: AtomicU64 = AtomicU64::new(0);

/// Opens the store for an archive of `stamp`, whose index is saved at `index`.
///
/// `VICTORY_SHADER_KEEP=0` neither reads nor writes it: every container is
/// unpacked on the title's thread, as before.
pub(super) fn open(index: &Path, stamp: (u64, u64)) {
    if std::env::var_os("VICTORY_SHADER_KEEP").is_some_and(|v| v == "0") {
        tracing::info!("VICTORY_SHADER_KEEP=0: shader containers are unpacked every run");
        return;
    }
    let path = index.with_extension("containers");
    let kept = map(&path, stamp);
    tracing::info!(
        path = %path.display(),
        containers = kept.as_ref().map_or(0, |(_, by)| by.len()),
        mib = kept.as_ref().map_or(0, |(m, _)| m.len() >> 20),
        "the shader archive's unpacked containers, kept from earlier runs"
    );
    let _ = STORE.set(Store { path, stamp, kept });
}

/// The container whose record is at `offset`, if an earlier run unpacked it.
pub(super) fn get(offset: u64) -> Option<&'static [u8]> {
    let (map, by) = STORE.get()?.kept.as_ref()?;
    let &(start, len) = by.get(&offset)?;
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if hits.is_power_of_two() && hits >= 256 {
        tracing::info!(hits, "shader containers read back from earlier runs");
    }
    map.get(start..start + len)
}

/// Whether [`open`] has run (or been skipped for good: a store that did not open never will).
pub(super) fn opened() -> bool {
    STORE.get().is_some()
}

/// Calls `f` with every container an earlier run kept (the boot prefetch hashes them to find
/// the ones its book names without unpacking the archive), then lets the file's pages go.
pub(super) fn for_each(mut f: impl FnMut(&'static [u8])) {
    let Some((map, by)) = STORE.get().and_then(|s| s.kept.as_ref()) else { return };
    let mut index = super::shader_borrow::index_wanted();
    for &(start, len) in by.values() {
        if let Some(bytes) = map.get(start..start + len) {
            f(bytes);
            if let Some(index) = &mut index {
                index.add(bytes);
            }
        }
    }
    if let Some(index) = index {
        super::shader_borrow::publish(index);
    }
    release();
}

/// After a pass over all of it the whole file is resident (188 MiB of clean pages that count against the run): lets the
/// pages go. The few thousand containers a load reads fault back from the page cache.
pub(super) fn release() {
    let Some((map, _)) = STORE.get().and_then(|s| s.kept.as_ref()) else { return };
    if release_wanted(std::env::var("VICTORY_SHADER_KEEP_RELEASE").ok().as_deref()) {
        crate::host_os::release_mapped_pages(map);
    }
}

/// `VICTORY_SHADER_KEEP_RELEASE=0` keeps the kept file resident after a pass over all of it.
fn release_wanted(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// Notes a container this run unpacked, to be written for the next.
pub(super) fn note(offset: u64, bytes: &'static [u8]) {
    let Some(store) = STORE.get() else { return };
    NEW.lock().push((offset, bytes));
    *LAST_NEW.lock() = Some(Instant::now());
    if !WRITER.swap(true, Ordering::AcqRel) {
        let _ = std::thread::Builder::new()
            .name("shader-keep".into())
            .spawn(move || writer(store));
    }
}

/// Writes whenever unpacking has been quiet for [`QUIET`], for the rest of the run.
fn writer(store: &'static Store) {
    loop {
        std::thread::sleep(QUIET / 4);
        let quiet = LAST_NEW.lock().is_some_and(|at| at.elapsed() >= QUIET);
        if !quiet || NEW.lock().is_empty() {
            continue;
        }
        let new = std::mem::take(&mut *NEW.lock());
        let began = Instant::now();
        match write(store, &new) {
            Ok((count, bytes)) => tracing::info!(
                new = new.len(),
                containers = count,
                mib = bytes >> 20,
                ms = began.elapsed().as_millis() as u64,
                "shader containers kept for the next run"
            ),
            Err(error) => tracing::warn!(%error, path = %store.path.display(), "shader containers not kept"),
        }
        victory_core::arena::trim();
    }
}

/// The file at `path`, mapped, if it was written for an archive of `stamp`.
fn map(path: &Path, stamp: (u64, u64)) -> Option<(memmap2::Mmap, FxHashMap<u64, (usize, usize)>)> {
    let file = std::fs::File::open(path).ok()?;
    // SAFETY: a cache file of ours, replaced only by rename; a mapping keeps
    // the old inode alive, so a writer never changes the bytes under it.
    let map = unsafe { memmap2::Mmap::map(&file) }.ok()?;
    let by = parse(&map, stamp)?;
    Some((map, by))
}

/// Where each container is in `bytes`, if it is a store for `stamp`.
fn parse(bytes: &[u8], stamp: (u64, u64)) -> Option<FxHashMap<u64, (usize, usize)>> {
    let u32_at = |o: usize| Some(u32::from_le_bytes(bytes.get(o..o + 4)?.try_into().ok()?));
    let u64_at = |o: usize| Some(u64::from_le_bytes(bytes.get(o..o + 8)?.try_into().ok()?));
    if bytes.get(..4)? != MAGIC || u32_at(4)? != VERSION || (u64_at(8)?, u64_at(16)?) != stamp {
        return None;
    }
    let count = u32_at(24)? as usize;
    let body = HEAD + count.checked_mul(ENTRY)?;
    let mut by = FxHashMap::with_capacity_and_hasher(count, Default::default());
    for i in 0..count {
        let at = HEAD + i * ENTRY;
        let (offset, start, len) = (u64_at(at)?, u64_at(at + 8)? as usize, u32_at(at + 16)? as usize);
        let start = body.checked_add(start)?;
        bytes.get(start..start.checked_add(len)?)?;
        by.insert(offset, (start, len));
    }
    Some(by)
}

/// Writes the kept containers and `new` to the store's file; returns how many
/// containers and bytes it now holds.
fn write(store: &Store, new: &[(u64, &'static [u8])]) -> std::io::Result<(usize, usize)> {
    // What the file held, re-read: another run may have added to it since.
    let current = map(&store.path, store.stamp);
    let mut all: Vec<(u64, &[u8])> = Vec::new();
    if let Some((map, by)) = &current {
        all.extend(by.iter().map(|(&offset, &(start, len))| (offset, &map[start..start + len])));
    }
    let known: std::collections::HashSet<u64> = all.iter().map(|(o, _)| *o).collect();
    all.extend(new.iter().filter(|(o, _)| !known.contains(o)).map(|&(o, b)| (o, b)));
    all.sort_by_key(|(o, _)| *o);
    all.dedup_by_key(|(o, _)| *o);
    let out = encode(store.stamp, &all);
    let tmp = store.path.with_extension(format!("containers.{}.tmp", std::process::id()));
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, &store.path)?;
    Ok((all.len(), out.len()))
}

fn encode(stamp: (u64, u64), all: &[(u64, &[u8])]) -> Vec<u8> {
    let total: usize = all.iter().map(|(_, b)| b.len()).sum();
    let mut out = Vec::with_capacity(HEAD + all.len() * ENTRY + total);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&stamp.0.to_le_bytes());
    out.extend_from_slice(&stamp.1.to_le_bytes());
    out.extend_from_slice(&(all.len() as u32).to_le_bytes());
    let mut start = 0u64;
    for (offset, bytes) in all {
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        start += bytes.len() as u64;
    }
    for (_, bytes) in all {
        out.extend_from_slice(bytes);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_store_reads_back_only_for_its_archive() {
        let _serial = crate::test_serial::lock();
        let all: Vec<(u64, &[u8])> = vec![(0x40, b"first container"), (0x9000, b"second")];
        let bytes = encode((10, 20), &all);
        let by = parse(&bytes, (10, 20)).expect("its own stamp");
        let (start, len) = by[&0x9000];
        assert_eq!(&bytes[start..start + len], b"second");
        let (start, len) = by[&0x40];
        assert_eq!(&bytes[start..start + len], b"first container");
        assert!(parse(&bytes, (10, 21)).is_none(), "a changed archive is unpacked again");
    }

    #[test]
    fn a_truncated_store_is_refused_not_read_past() {
        let _serial = crate::test_serial::lock();
        let all: Vec<(u64, &[u8])> = vec![(1, &[7u8; 100][..])];
        let bytes = encode((1, 2), &all);
        assert!(parse(&bytes[..bytes.len() - 1], (1, 2)).is_none());
        assert!(parse(&bytes[..10], (1, 2)).is_none());
    }

    #[test]
    fn only_zero_keeps_the_kept_file_resident() {
        assert!(release_wanted(None));
        assert!(release_wanted(Some("1")));
        assert!(!release_wanted(Some("0")));
        assert!(!release_wanted(Some(" 0\n")));
    }

    /// Resident KiB of the mapping that starts at `start`, from `/proc/self/smaps`.
    #[cfg(target_os = "linux")]
    fn resident_kib(start: usize) -> u64 {
        let text = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let head = format!("{start:x}-");
        let mut lines = text.lines().skip_while(|l| !l.starts_with(&head));
        lines.next().expect("the mapping is listed");
        lines.find_map(|l| l.strip_prefix("Rss:")).and_then(|l| l.split_whitespace().next()?.parse().ok()).unwrap()
    }

    /// The release itself: the pages go, the bytes read back the same. Prints what reading a
    /// released file again costs (containers are a few pages each).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_released_file_mapping_leaves_memory_and_reads_back_the_same() {
        use std::io::Write;
        let _serial = crate::test_serial::lock();
        const LEN: usize = 16 << 20;
        let mut file = tempfile::tempfile().unwrap();
        let data: Vec<u8> = (0..LEN).map(|i| (i * 31 + i / 4096) as u8).collect();
        file.write_all(&data).unwrap();
        // SAFETY: a private temporary file nothing else writes.
        let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        let sum = |m: &[u8]| m.iter().step_by(512).map(|&b| u64::from(b)).sum::<u64>();
        let before = sum(&map);
        let touched = resident_kib(map.as_ptr() as usize);
        assert!(touched >= (LEN >> 10) as u64 / 2, "{touched} KiB resident after a pass");
        crate::host_os::release_mapped_pages(&map);
        let released = resident_kib(map.as_ptr() as usize);
        assert!(released < touched / 8, "{released} KiB still resident of {touched}");
        let began = Instant::now();
        assert_eq!(sum(&map), before);
        let us = began.elapsed().as_secs_f64() * 1e6;
        eprintln!("release: {touched} KiB -> {released} KiB; reading it all again {us:.0} us, {:.2} us per 16 KiB", us / (LEN >> 14) as f64);
    }
}
