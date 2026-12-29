//! Fast-path binary-store loading behind default-OFF `VICTORY_PIPELINE_LOAD_FAST=1`
//! (`1|on|true`, trimmed, case-insensitive; cached `AtomicU8`).
//!
//! Composes cleanly with `VICTORY_BOOT_WARM_FAST=1` (independent flags).
//!
//! Root causes addressed (measured on `r200-native4k-3200` / `r200-reflex2-4k-v2`
//! and active store `c8d9cc73eadd5c4fd8328984a755dc42`, 22,822 files / 3.09 GiB,
//! p50 = 82.6 KiB, p90 = 309.7 KiB, max = 2.16 MiB):
//! 1. `File::read_to_end` issues an extra EOF `read()` syscall per file even when
//!    `metadata().len()` is known. `read_exact_into` reads in a single pass.
//! 2. `BinaryStore::read` performed a synchronous `open(O_WRONLY)` + `futimens`
//!    for every hit older than 1 hour (almost the entire store on boot).
//!    [`MtimeRefresher`] defers those refreshes to a lazy bounded background batch.
//! 3. Repeated allocations of 82 KiB–2.16 MiB buffers cross glibc's 64 KiB
//!    `M_MMAP_THRESHOLD`, cycling `vm_mmap_pgoff` / `__vm_munmap` under `mmap_lock`.
//!    [`ReadPool`] reuses bounded scratch buffers (for compressed reads & batch scans).
//! 4. Absent-key lookups hit `open()`/`stat()` on disk. [`KeyIndex`] builds an
//!    in-memory exact-key set across shard directories in parallel.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use parking_lot::{Mutex, RwLock};

use crate::binary::Driver;
use crate::binary_entry::MAX_KEY;

/// Maximum single file size accepted when pre-sizing a read buffer (256 MiB).
const MAX_ENTRY_FILE_BYTES: u64 = 256 << 20;

/// Bounded buffer pool caps so pooled scratch memory stays tiny (<= 16 MiB).
const MAX_POOL_BUFFERS: usize = 32;
const MAX_POOL_BYTES: usize = 16 << 20;
const MAX_SINGLE_POOLED_BUF: usize = 4 << 20;

/// Bounded async mtime-refresh queue cap.
const MAX_MTIME_QUEUE: usize = 4096;

/// Parses `VICTORY_PIPELINE_LOAD_FAST` (default OFF; accepts `1|on|true`).
pub fn load_fast_enabled_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Whether `VICTORY_PIPELINE_LOAD_FAST` is enabled in this process.
#[inline]
pub fn load_fast_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_load_fast(&ON),
    }
}

#[cold]
fn init_load_fast(cell: &AtomicU8) -> bool {
    let on = load_fast_enabled_from(std::env::var("VICTORY_PIPELINE_LOAD_FAST").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Counters for fast-path binary store operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadStats {
    pub fast_reads: u64,
    pub pool_hits: u64,
    pub pool_misses: u64,
    pub pooled_decompress: u64,
    pub index_hits: u64,
    pub index_misses: u64,
    pub mtime_deferred: u64,
    pub batch_files: u64,
    pub batch_us: u64,
}

static FAST_READS: AtomicU64 = AtomicU64::new(0);
static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);
static POOLED_DECOMPRESS: AtomicU64 = AtomicU64::new(0);
static INDEX_HITS: AtomicU64 = AtomicU64::new(0);
static INDEX_MISSES: AtomicU64 = AtomicU64::new(0);
static MTIME_DEFERRED: AtomicU64 = AtomicU64::new(0);
static BATCH_FILES: AtomicU64 = AtomicU64::new(0);
static BATCH_US: AtomicU64 = AtomicU64::new(0);

/// Snapshot of fast-path binary store counters.
pub fn load_stats() -> LoadStats {
    LoadStats {
        fast_reads: FAST_READS.load(Ordering::Relaxed),
        pool_hits: POOL_HITS.load(Ordering::Relaxed),
        pool_misses: POOL_MISSES.load(Ordering::Relaxed),
        pooled_decompress: POOLED_DECOMPRESS.load(Ordering::Relaxed),
        index_hits: INDEX_HITS.load(Ordering::Relaxed),
        index_misses: INDEX_MISSES.load(Ordering::Relaxed),
        mtime_deferred: MTIME_DEFERRED.load(Ordering::Relaxed),
        batch_files: BATCH_FILES.load(Ordering::Relaxed),
        batch_us: BATCH_US.load(Ordering::Relaxed),
    }
}

pub(crate) fn note_fast_read() {
    FAST_READS.fetch_add(1, Ordering::Relaxed);
}
pub(crate) fn note_pooled_decompress() {
    POOLED_DECOMPRESS.fetch_add(1, Ordering::Relaxed);
}
pub(crate) fn note_batch(files: usize, us: u64) {
    BATCH_FILES.fetch_add(files as u64, Ordering::Relaxed);
    BATCH_US.fetch_add(us, Ordering::Relaxed);
}

#[derive(Default)]
struct PoolInner {
    bufs: Vec<Vec<u8>>,
    total_bytes: usize,
}

/// Bounded reusable read-buffer pool to avoid repeated large allocations and
/// OS `mmap`/`munmap` churn.
#[derive(Debug, Default)]
pub struct ReadPool {
    inner: Mutex<PoolInner>,
}

impl std::fmt::Debug for PoolInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolInner")
            .field("buffers", &self.bufs.len())
            .field("total_bytes", &self.total_bytes)
            .finish()
    }
}

impl ReadPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes a buffer with at least `min_cap` bytes of capacity (cleared).
    /// Prefers the smallest cached buffer that already fits `min_cap` to minimize
    /// memory waste and avoid reallocations.
    pub fn take(&self, min_cap: usize) -> Vec<u8> {
        let mut inner = self.inner.lock();
        if let Some((idx, _)) = inner
            .bufs
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= min_cap)
            .min_by_key(|(_, b)| b.capacity())
        {
            let mut buf = inner.bufs.swap_remove(idx);
            inner.total_bytes = inner.total_bytes.saturating_sub(buf.capacity());
            buf.clear();
            POOL_HITS.fetch_add(1, Ordering::Relaxed);
            return buf;
        }
        POOL_MISSES.fetch_add(1, Ordering::Relaxed);
        Vec::with_capacity(min_cap)
    }

    /// Returns `buf` to the pool if within capacity caps.
    pub fn put(&self, mut buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap == 0 || cap > MAX_SINGLE_POOLED_BUF {
            return;
        }
        buf.clear();
        let mut inner = self.inner.lock();
        if inner.bufs.len() >= MAX_POOL_BUFFERS || inner.total_bytes + cap > MAX_POOL_BYTES {
            return;
        }
        inner.total_bytes += cap;
        inner.bufs.push(buf);
    }

    /// `(buffered_count, total_capacity_bytes)` currently held in the pool.
    pub fn occupancy(&self) -> (usize, usize) {
        let inner = self.inner.lock();
        (inner.bufs.len(), inner.total_bytes)
    }
}

/// Reads an exact file length into `buf`'s uninitialized spare capacity via
/// `Take::read_to_end`: zero userspace `memset`, zero `unsafe`, and zero
/// trailing EOF `read()` syscall (since `Take` stops at `len` in userspace).
pub(crate) fn read_exact_into(file: &mut fs::File, len: usize, buf: &mut Vec<u8>) -> io::Result<()> {
    buf.clear();
    if buf.capacity() < len {
        buf.reserve(len - buf.capacity());
    }
    let read = file.take(len as u64).read_to_end(buf)?;
    if read != len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "file shorter than metadata length",
        ));
    }
    Ok(())
}

/// Reads `path` using `read_exact_into` (no trailing EOF probe syscall) and
/// drops its page-cache pages asynchronously, returning the owned buffer and mtime.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn read_uncached_fast(path: &Path) -> io::Result<(Vec<u8>, Option<SystemTime>)> {
    let mut file = fs::File::open(path)?;
    let meta = file.metadata()?;
    let len = meta.len();
    if len > MAX_ENTRY_FILE_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "binary entry too large"));
    }
    let modified = meta.modified().ok();
    let len_usize = len as usize;
    let mut bytes = Vec::with_capacity(len_usize);
    if len_usize > 0 {
        read_exact_into(&mut file, len_usize, &mut bytes)?;
    }
    victory_core::pagecache::drop_file_later(file, len);
    note_fast_read();
    Ok((bytes, modified))
}

/// Reads only the first bytes of `path` to determine if it is a compressed
/// `VPBIN03Z` entry; if so, loads the compressed bytes into a pooled buffer and
/// returns `ReadOutcome::Decompressed`. If uncompressed, reads directly into a
/// fresh exact-sized `Vec<u8>` (which `Entry::decode_owned` hands directly to
/// the caller as the largest binary buffer).
pub(crate) fn read_entry_fast(
    path: &Path,
    pool: &ReadPool,
    decompress_fn: impl FnOnce(&[u8]) -> Result<Vec<u8>, crate::binary_entry::Corrupt>,
) -> io::Result<ReadOutcome> {
    let mut file = fs::File::open(path)?;
    let meta = file.metadata()?;
    let len = meta.len();
    if len > MAX_ENTRY_FILE_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "binary entry too large"));
    }
    let modified = meta.modified().ok();
    let len_usize = len as usize;
    if len_usize == 0 {
        victory_core::pagecache::drop_file_later(file, 0);
        note_fast_read();
        return Ok(ReadOutcome::Plain { bytes: Vec::new(), modified });
    }
    let mut magic = [0u8; 8];
    let peek = len_usize.min(8);
    file.read_exact(&mut magic[..peek])?;
    note_fast_read();
    if peek == 8 && &magic == crate::binary_zstd::MAGIC_Z {
        let mut scratch = pool.take(len_usize);
        scratch.extend_from_slice(&magic);
        if len_usize > 8 {
            let rem = len_usize - 8;
            let got = (&mut file).take(rem as u64).read_to_end(&mut scratch)?;
            if got != rem {
                pool.put(scratch);
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated compressed entry"));
            }
        }
        victory_core::pagecache::drop_file_later(file, len);
        let res = decompress_fn(&scratch[..len_usize]);
        pool.put(scratch);
        note_pooled_decompress();
        return Ok(match res {
            Ok(raw) => ReadOutcome::Decompressed { bytes: raw, modified },
            Err(why) => ReadOutcome::Corrupt(why),
        });
    }
    let mut bytes = Vec::with_capacity(len_usize);
    bytes.extend_from_slice(&magic[..peek]);
    if len_usize > peek {
        let rem = len_usize - peek;
        let got = (&mut file).take(rem as u64).read_to_end(&mut bytes)?;
        if got != rem {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated entry"));
        }
    }
    victory_core::pagecache::drop_file_later(file, len);
    Ok(ReadOutcome::Plain { bytes, modified })
}

pub(crate) enum ReadOutcome {
    Plain { bytes: Vec<u8>, modified: Option<SystemTime> },
    Decompressed { bytes: Vec<u8>, modified: Option<SystemTime> },
    Corrupt(crate::binary_entry::Corrupt),
}

/// Bounded asynchronous mtime refresher so hot binary-store reads never block
/// on a second `open(O_WRONLY)` + `futimens` syscall per stale entry.
#[derive(Debug, Default)]
pub(crate) struct MtimeRefresher {
    pending: Arc<Mutex<Vec<PathBuf>>>,
    running: Arc<AtomicBool>,
}

impl MtimeRefresher {
    pub(crate) fn queue(&self, path: PathBuf) {
        let should_spawn = {
            let mut q = self.pending.lock();
            if q.len() >= MAX_MTIME_QUEUE {
                return;
            }
            q.push(path);
            MTIME_DEFERRED.fetch_add(1, Ordering::Relaxed);
            !self.running.swap(true, Ordering::AcqRel)
        };
        if !should_spawn {
            return;
        }
        let pending = Arc::clone(&self.pending);
        let running = Arc::clone(&self.running);
        let spawned = std::thread::Builder::new()
            .name("bin-mtime".into())
            .spawn(move || drain_mtime_loop(&pending, &running));
        if spawned.is_err() {
            self.running.store(false, Ordering::Release);
        }
    }

    pub(crate) fn flush_now(&self) {
        let batch = std::mem::take(&mut *self.pending.lock());
        apply_mtime_batch(&batch);
    }
}

fn drain_mtime_loop(pending: &Mutex<Vec<PathBuf>>, running: &AtomicBool) {
    loop {
        let batch = {
            let mut q = pending.lock();
            if q.is_empty() {
                running.store(false, Ordering::Release);
                if q.is_empty() {
                    return;
                }
                if running.swap(true, Ordering::AcqRel) {
                    return;
                }
            }
            std::mem::take(&mut *q)
        };
        apply_mtime_batch(&batch);
        if pending.lock().is_empty() {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn apply_mtime_batch(paths: &[PathBuf]) {
    let now = SystemTime::now();
    for path in paths {
        if let Ok(f) = fs::File::options().write(true).open(path) {
            let _ = f.set_modified(now);
        }
    }
}

/// Exact fixed-size inline key (up to `VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct KeyBytes {
    bytes: [u8; MAX_KEY],
    len: u8,
}

impl KeyBytes {
    fn from_slice(src: &[u8]) -> Option<Self> {
        if src.is_empty() || src.len() > MAX_KEY {
            return None;
        }
        let mut bytes = [0u8; MAX_KEY];
        bytes[..src.len()].copy_from_slice(src);
        Some(Self { bytes, len: src.len() as u8 })
    }

    fn from_hex(hex: &str) -> Option<Self> {
        if hex.is_empty() || !hex.len().is_multiple_of(2) || hex.len() > MAX_KEY * 2 {
            return None;
        }
        let raw = hex.as_bytes();
        let mut bytes = [0u8; MAX_KEY];
        let len = raw.len() / 2;
        for i in 0..len {
            let hi = hex_nibble(raw[i * 2])?;
            let lo = hex_nibble(raw[i * 2 + 1])?;
            bytes[i] = (hi << 4) | lo;
        }
        Some(Self { bytes, len: len as u8 })
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parallel-built in-memory existence index over a driver's `<xx>/<key>.bin` shards.
#[derive(Debug, Default)]
pub(crate) struct KeyIndex {
    inner: RwLock<Option<(Driver, HashSet<KeyBytes>)>>,
}

impl KeyIndex {
    /// Scans all shard directories under `driver_dir` in parallel and replaces
    /// the cached index. Returns the number of indexed `.bin` entries.
    pub(crate) fn warm(&self, driver: Driver, driver_dir: &Path, threads: usize) -> usize {
        let Ok(dirs) = fs::read_dir(driver_dir) else {
            return 0;
        };
        let shards: Vec<PathBuf> = dirs
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                p.is_dir().then_some(p)
            })
            .collect();
        if shards.is_empty() {
            *self.inner.write() = Some((driver, HashSet::new()));
            return 0;
        }
        let workers = threads.clamp(1, shards.len().min(16));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let collected = Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for _ in 0..workers {
                let shards = &shards;
                let next = &next;
                let collected = &collected;
                s.spawn(move || {
                    let mut local = Vec::new();
                    while let Some(dir) = shards.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let Ok(files) = fs::read_dir(dir) else { continue };
                        for file in files.flatten() {
                            let name = file.file_name();
                            let Some(s) = name.to_str() else { continue };
                            let Some(hex) = s.strip_suffix(".bin") else { continue };
                            if let Some(key) = KeyBytes::from_hex(hex) {
                                local.push(key);
                            }
                        }
                    }
                    collected.lock().push(local);
                });
            }
        });
        let chunks = collected.into_inner();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut set = HashSet::with_capacity(total);
        for chunk in chunks {
            for k in chunk {
                set.insert(k);
            }
        }
        let count = set.len();
        *self.inner.write() = Some((driver, set));
        count
    }

    pub(crate) fn contains(&self, driver: &Driver, key: &[u8]) -> Option<bool> {
        let kb = KeyBytes::from_slice(key)?;
        let guard = self.inner.read();
        let (indexed_driver, set) = guard.as_ref()?;
        if indexed_driver != driver {
            return None;
        }
        let hit = set.contains(&kb);
        if hit {
            INDEX_HITS.fetch_add(1, Ordering::Relaxed);
        } else {
            INDEX_MISSES.fetch_add(1, Ordering::Relaxed);
        }
        Some(hit)
    }

    pub(crate) fn insert(&self, driver: &Driver, key: &[u8]) {
        let Some(kb) = KeyBytes::from_slice(key) else { return };
        let mut guard = self.inner.write();
        if let Some((indexed_driver, set)) = guard.as_mut()
            && indexed_driver == driver
        {
            set.insert(kb);
        }
    }

    pub(crate) fn remove(&self, driver: &Driver, key: &[u8]) {
        let Some(kb) = KeyBytes::from_slice(key) else { return };
        let mut guard = self.inner.write();
        if let Some((indexed_driver, set)) = guard.as_mut()
            && indexed_driver == driver
        {
            set.remove(&kb);
        }
    }
}

#[cfg(test)]
#[path = "binary_fast_tests.rs"]
mod tests;
