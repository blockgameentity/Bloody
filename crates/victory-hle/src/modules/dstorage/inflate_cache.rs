//! Persistent content-keyed ZLIB inflate cache (`dstorage-inflate/`).
//!
//! Caches decoded ZLIB chunks under `VICTORY_CACHE_DIR/dstorage-inflate/` (falling
//! back to `victory_core::Config::load()` or system temp dir), keyed by the
//! XXH3-128 hash of the compressed bytes. Every entry stores the compressed
//! length, XXH3-128 hash, compressed CRC-32, and decoded CRC-32 so stale or
//! corrupted files can never be served.
//!
//! Writes happen atomically (`<hash>.tmp.<pid>.<seq>` -> `<hash>.zinf`) on a
//! bounded background writer thread so DirectStorage workers never stall on disk
//! writes and killed runs never leave partial entries.
//!
//! **Off by default** (`VICTORY_DSTORAGE_CACHE=1` turns it on): every chunk pays a
//! source hash and CRC, then a file read or write, so it needs a hit rate of about
//! 70 % to pay and game loads measured below that. A directory an earlier run
//! filled (up to 4 GiB) is left alone while it is off.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

use parking_lot::{Condvar, Mutex};

use super::exec::inflate_zlib;

#[path = "inflate_store.rs"]
mod store;

use store::{
    HEADER_LEN, PendingEntry, entry_path_in, persist_entry, reconcile_store, sub_saturating,
    validate_entry,
};
#[cfg(test)]
use store::{is_temp_file, scan_entries};

const DEFAULT_MAX_BYTES: u64 = 4 << 30;
const DEFAULT_MIN_SRC_BYTES: usize = 256;
const MAX_PENDING_BYTES: usize = 64 << 20;
const MAX_SCRATCH_CAP: usize = 1 << 20;
const RETAIN_SCRATCH_CAP: usize = 256 << 10;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static CORRUPT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static READ_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static MISS_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn shrink_buf(buf: &mut Vec<u8>) {
    if buf.capacity() > MAX_SCRATCH_CAP {
        buf.truncate(RETAIN_SCRATCH_CAP);
        buf.shrink_to(RETAIN_SCRATCH_CAP);
    }
}

struct QueueState {
    items: VecDeque<PendingEntry>,
    pending_bytes: usize,
    closed: bool,
    flush_target: u64,
    flush_done: u64,
}

struct Inner {
    root: PathBuf,
    max_bytes: u64,
    min_src_bytes: usize,
    total_bytes: AtomicU64,
    state: Mutex<QueueState>,
    wake_worker: Condvar,
    wake_flush: Condvar,
}

/// Content-keyed persistent ZLIB inflate cache with bounded storage and atomic writes.
pub(super) struct InflateCache {
    inner: Arc<Inner>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for InflateCache {
    fn drop(&mut self) {
        {
            let mut st = self.inner.state.lock();
            st.closed = true;
            self.inner.wake_worker.notify_all();
        }
        if let Some(handle) = self.worker.lock().take() {
            let _ = handle.join();
        }
    }
}

impl InflateCache {
    /// Opens a persistent inflate cache rooted at `root` capped at `max_bytes`.
    pub(super) fn open(
        root: PathBuf,
        max_bytes: u64,
        min_src_bytes: usize,
    ) -> std::io::Result<Self> {
        fs::create_dir_all(&root)?;
        let inner = Arc::new(Inner {
            root,
            max_bytes,
            min_src_bytes,
            total_bytes: AtomicU64::new(0),
            state: Mutex::new(QueueState {
                items: VecDeque::new(),
                pending_bytes: 0,
                closed: false,
                flush_target: 0,
                flush_done: 0,
            }),
            wake_worker: Condvar::new(),
            wake_flush: Condvar::new(),
        });
        let worker_inner = Arc::clone(&inner);
        let handle = std::thread::Builder::new()
            .name("dstorage-cache-writer".into())
            .spawn(move || writer_loop(&worker_inner))?;
        Ok(Self {
            inner,
            worker: Mutex::new(Some(handle)),
        })
    }

    pub(super) fn min_src_bytes(&self) -> usize {
        self.inner.min_src_bytes
    }

    pub(super) fn max_bytes(&self) -> u64 {
        self.inner.max_bytes
    }

    pub(super) fn entry_path(&self, src_hash: &[u8; 16]) -> PathBuf {
        entry_path_in(&self.inner.root, src_hash)
    }

    /// Blocks until every entry currently queued for writing has landed on disk.
    #[cfg(test)]
    pub(super) fn flush(&self) {
        let mut st = self.inner.state.lock();
        if st.closed {
            return;
        }
        st.flush_target += 1;
        let target = st.flush_target;
        self.inner.wake_worker.notify_all();
        while st.flush_done < target && !st.closed {
            self.inner.wake_flush.wait(&mut st);
        }
    }

    /// Attempts to serve `out` from the persistent cache, verifying both
    /// compressed input integrity and decoded payload integrity.
    pub(super) fn try_get(
        &self,
        source: &[u8],
        src_hash: [u8; 16],
        src_crc32: u32,
        out: &mut [u8],
    ) -> Option<usize> {
        let Ok(src_len) = u32::try_from(source.len()) else {
            return None;
        };
        let path = self.entry_path(&src_hash);
        let mut file = File::open(&path).ok()?;
        let file_len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if file_len < HEADER_LEN {
            CORRUPT.fetch_add(1, Ordering::Relaxed);
            self.remove_corrupt(&path, file_len as u64);
            return None;
        }
        if file_len - HEADER_LEN > out.len() {
            // Caller supplied a smaller destination buffer than the decoded payload;
            // let `inflate_zlib` report INVALID_DATA without deleting a valid entry.
            return None;
        }

        enum Outcome {
            Hit(usize),
            TruncatedOrCorrupt,
            OutputTooSmall,
        }

        let outcome = READ_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < file_len {
                buf.resize(file_len, 0);
            }
            if file.read_exact(&mut buf[..file_len]).is_err() {
                shrink_buf(&mut buf);
                return Outcome::TruncatedOrCorrupt;
            }
            let raw = &buf[..file_len];
            let Some(decoded_len) = validate_entry(raw, &src_hash, src_len, src_crc32) else {
                shrink_buf(&mut buf);
                return Outcome::TruncatedOrCorrupt;
            };
            if decoded_len > out.len() {
                shrink_buf(&mut buf);
                return Outcome::OutputTooSmall;
            }
            out[..decoded_len].copy_from_slice(&raw[HEADER_LEN..HEADER_LEN + decoded_len]);
            shrink_buf(&mut buf);
            Outcome::Hit(decoded_len)
        });

        match outcome {
            Outcome::Hit(n) => {
                let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
                HIT_BYTES.fetch_add(n as u64, Ordering::Relaxed);
                if hits <= 4 || hits.is_power_of_two() || hits.is_multiple_of(4096) {
                    tracing::info!(
                        hits,
                        misses = MISSES.load(Ordering::Relaxed),
                        hit_mib = HIT_BYTES.load(Ordering::Relaxed) >> 20,
                        "dstorage: inflate cache progress"
                    );
                }
                Some(n)
            }
            Outcome::TruncatedOrCorrupt => {
                let corrupt = CORRUPT.fetch_add(1, Ordering::Relaxed) + 1;
                if corrupt <= 8 || corrupt.is_power_of_two() {
                    tracing::warn!(
                        corrupt,
                        path = %path.display(),
                        "dstorage: rejected corrupt inflate cache entry"
                    );
                }
                self.remove_corrupt(&path, file_len as u64);
                None
            }
            Outcome::OutputTooSmall => None,
        }
    }

    fn remove_corrupt(&self, path: &Path, len: u64) {
        if fs::remove_file(path).is_ok() {
            sub_saturating(&self.inner.total_bytes, len);
        }
    }

    /// Whether [`Self::enqueue`] would take `len` decoded bytes now.
    fn has_room(&self, len: usize) -> bool {
        let max = self.inner.max_bytes;
        if max == 0 || HEADER_LEN as u64 + len as u64 > max {
            return false;
        }
        let st = self.inner.state.lock();
        !st.closed && st.pending_bytes + len <= MAX_PENDING_BYTES
    }

    /// Queues a freshly inflated payload for asynchronous atomic persistence.
    pub(super) fn enqueue(
        &self,
        src_hash: [u8; 16],
        src_len: u32,
        src_crc32: u32,
        decoded: Vec<u8>,
    ) -> bool {
        let entry_disk_size = HEADER_LEN as u64 + decoded.len() as u64;
        if self.inner.max_bytes == 0 || entry_disk_size > self.inner.max_bytes {
            return false;
        }
        let mut st = self.inner.state.lock();
        if st.closed || st.pending_bytes + decoded.len() > MAX_PENDING_BYTES {
            return false;
        }
        st.pending_bytes += decoded.len();
        st.items.push_back(PendingEntry {
            src_hash,
            src_len,
            src_crc32,
            decoded,
        });
        self.inner.wake_worker.notify_one();
        true
    }
}

/// Whether `out` of an inflate is ordinary memory, or may be write-combined title memory that must
/// only be written, never read back.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Out {
    Title,
    Scratch,
}

/// Inflates `source` into `out`, consulting `cache` when enabled.
pub(super) fn inflate_zlib_with_cache(
    cache: Option<&InflateCache>,
    source: &[u8],
    out: &mut [u8],
    kind: Out,
) -> Result<usize, i32> {
    let Some(cache) = cache else {
        return inflate_to(source, out, kind, |_| {});
    };
    if source.len() < cache.min_src_bytes() || cache.max_bytes() == 0 {
        return inflate_to(source, out, kind, |_| {});
    }
    let src_hash = *victory_core::hash::hash(source).as_bytes();
    let src_crc32 = zlib_rs::crc32::crc32(0, source);
    if let Some(hit) = cache.try_get(source, src_hash, src_crc32, out) {
        return Ok(hit);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let Ok(src_len) = u32::try_from(source.len()) else {
        return inflate_zlib(source, out);
    };
    // The decoded bytes are copied only if the writer takes them: a full queue (a load inflates
    // faster than the disk writes) used to copy every chunk and then drop the copy.
    let keep = |decoded: &[u8]| {
        if cache.has_room(decoded.len()) {
            cache.enqueue(src_hash, src_len, src_crc32, decoded.to_vec());
        }
    };
    inflate_to(source, out, kind, keep)
}

/// Inflates into `out` and shows `keep` the decoded bytes. Title memory may be write-combined, so
/// it is decoded in cached thread-local RAM first (zlib reads its own output back for matches) and
/// written once, sequentially.
fn inflate_to(source: &[u8], out: &mut [u8], kind: Out, keep: impl FnOnce(&[u8])) -> Result<usize, i32> {
    if kind == Out::Scratch {
        let written = inflate_zlib(source, out)?;
        keep(&out[..written]);
        return Ok(written);
    }
    MISS_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < out.len() {
            scratch.resize(out.len(), 0);
        }
        let result = inflate_zlib(source, &mut scratch[..out.len()]).inspect(|&written| {
            out[..written].copy_from_slice(&scratch[..written]);
            keep(&scratch[..written]);
        });
        shrink_buf(&mut scratch);
        result
    })
}

/// Process-wide cache entry point used by DirectStorage execution.
pub(super) fn inflate_zlib_cached(source: &[u8], out: &mut [u8], kind: Out) -> Result<usize, i32> {
    inflate_zlib_with_cache(global_cache(), source, out, kind)
}

pub(super) fn cache_enabled_value(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

pub(super) fn resolve_store_dir(
    enabled: Option<&str>,
    env_cache_dir: Option<&str>,
) -> Option<PathBuf> {
    if !cache_enabled_value(enabled) {
        return None;
    }
    let base = env_cache_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| victory_core::Config::load().ok().map(|c| c.cache_dir))
        .unwrap_or_else(|| std::env::temp_dir().join("victory-cache"));
    Some(base.join("dstorage-inflate"))
}

fn global_cache() -> Option<&'static InflateCache> {
    static CACHE: OnceLock<Option<InflateCache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let enabled = std::env::var("VICTORY_DSTORAGE_CACHE").ok();
            let env_dir = std::env::var("VICTORY_CACHE_DIR").ok();
            let Some(dir) = resolve_store_dir(enabled.as_deref(), env_dir.as_deref()) else {
                tracing::info!("dstorage: persistent inflate cache off (VICTORY_DSTORAGE_CACHE=1 turns it on)");
                return None;
            };
            let max_bytes = std::env::var("VICTORY_DSTORAGE_CACHE_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|mb| mb << 20)
                .unwrap_or(DEFAULT_MAX_BYTES);
            if max_bytes == 0 {
                tracing::info!("dstorage: persistent inflate cache disabled (max_bytes=0)");
                return None;
            }
            match InflateCache::open(dir.clone(), max_bytes, DEFAULT_MIN_SRC_BYTES) {
                Ok(cache) => {
                    tracing::info!(
                        dir = %dir.display(),
                        max_mib = max_bytes >> 20,
                        "dstorage: persistent zlib inflate cache ready"
                    );
                    Some(cache)
                }
                Err(error) => {
                    tracing::warn!(dir = %dir.display(), %error, "dstorage: failed to open inflate cache, running uncached");
                    None
                }
            }
        })
        .as_ref()
}

fn writer_loop(inner: &Inner) {
    reconcile_store(&inner.root, inner.max_bytes, &inner.total_bytes);
    loop {
        let next = {
            let mut st = inner.state.lock();
            loop {
                if let Some(entry) = st.items.pop_front() {
                    st.pending_bytes -= entry.decoded.len();
                    break Some(entry);
                }
                if st.flush_done < st.flush_target {
                    st.flush_done = st.flush_target;
                    inner.wake_flush.notify_all();
                }
                if st.closed {
                    break None;
                }
                inner.wake_worker.wait(&mut st);
            }
        };
        let Some(entry) = next else {
            break;
        };
        if let Err(error) = persist_entry(&inner.root, inner.max_bytes, &inner.total_bytes, &entry) {
            tracing::warn!(%error, "dstorage: failed writing inflate cache entry");
        }
    }
}

#[cfg(test)]
#[path = "inflate_cache_tests.rs"]
mod tests;
