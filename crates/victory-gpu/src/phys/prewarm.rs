//! Asynchronous background pre-importer for large `XMem` physical backings.
//!
//! When `XMemAllocatePhysicalPages` creates a large (`>= 16 MiB`) `memfd`
//! backing, queuing its 256 MiB chunks onto a single low-priority background
//! worker warms `phys::CHUNKS` while `dstorage` is still reading from disk,
//! eliminating `vkAllocateMemory(ImportMemoryHostPointerInfoEXT)` stalls on the
//! recording / `tex-make` / `stamp` threads later.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::{Condvar, Mutex};

use super::{CHUNK, CHUNKS, Chunk, IN_FLIGHT_CHUNKS, Mode, PINNED, Slot, cap, count, limits, map_view, mode};

/// Backings smaller than 16 MiB are left on-demand so small allocations never
/// bloat Vulkan's `maxMemoryAllocationCount` (`4096`).
pub(crate) const MIN_BACKING_BYTES: u64 = 16 << 20;
const MAX_QUEUE: usize = 64;

struct PrewarmJob {
    backing: u64,
    fd: i32,
    size: u64,
    keep: Weak<dyn Any + Send + Sync>,
}

struct Queue {
    items: Mutex<VecDeque<PrewarmJob>>,
    wake: Condvar,
}

static QUEUE: OnceLock<Queue> = OnceLock::new();

/// Opt-in (`VICTORY_PHYS_PREIMPORT=1`): eager background pinning of untouched
/// `memfd_xmem` backings caused 46x slower `import_vulkan` under pinned-memory
/// pressure (`world-rel-103` vs `world-rel-104`), so on-demand `phys::CHUNKS`
/// + `import_dedup` is the default.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() == Mode::On && !super::trim::enabled() && std::env::var_os("VICTORY_PHYS_PREIMPORT").is_some_and(|v| v == "1")
    })
}

/// Ensures `(backing, chunk_idx)` is imported into `CHUNKS`, deduplicating
/// concurrent callers through `IN_FLIGHT_CHUNKS`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_chunk(
    backing: u64,
    fd: i32,
    start: u64,
    len: u64,
    chunk_idx: u64,
    align: u64,
    keep: &Arc<dyn Any + Send + Sync>,
    pin_limit: u64,
    count_cap_miss: bool,
) -> Option<Arc<Chunk>> {
    let key = (backing, chunk_idx);
    let guard = match IN_FLIGHT_CHUNKS.acquire_key(key) {
        crate::import_dedup::Flight::Joined(Some(chunk)) => return Some(chunk),
        crate::import_dedup::Flight::Joined(None) => return None,
        crate::import_dedup::Flight::Leader(guard) => guard,
    };
    {
        let existing = CHUNKS.read().as_ref().and_then(|m| match m.get(&key) {
            Some(Slot::Ready(c)) if c.keep.strong_count() > 0 => Some(Some(c.clone())),
            Some(Slot::Bad) => Some(None),
            _ => None,
        });
        if let Some(res) = existing {
            guard.finish(res.clone());
            return res;
        }
    }
    sweep_dead_chunks();
    if PINNED.load(Relaxed) + len > pin_limit {
        if count_cap_miss {
            count(5);
        }
        guard.finish(None);
        return None;
    }
    let Some(queue) = crate::record::shared() else {
        guard.finish(None);
        return None;
    };
    let Some(view) = map_view(fd, start, len, align) else {
        count(7);
        guard.finish(None);
        return None;
    };
    super::clip::RESIDENT_BEFORE.fetch_add(super::clip::resident_bytes(view.ptr, len as usize), Relaxed);
    super::clip::IMPORTED.fetch_add(len, Relaxed);
    crate::prefault::before_chunk(fd, start, view.ptr as usize, len);
    let imported = victory_vulkan::mirror::import(queue.device(), view.ptr as usize, len);
    let (import, memory, buffer) = match imported {
        Ok(i) => i,
        Err(why) => {
            count(8);
            tracing::warn!(
                backing,
                chunk = chunk_idx,
                why,
                "a chunk of title pages was refused; those pages keep the per-mapping import"
            );
            CHUNKS
                .write()
                .get_or_insert_with(Default::default)
                .insert(key, Slot::Bad);
            guard.finish(None);
            return None;
        }
    };
    let host_ptr = view.ptr as usize;
    let chunk = Arc::new(Chunk {
        _held: victory_vulkan::mirror::Held::new(
            queue.device(),
            memory,
            buffer,
            import.device_address,
        ),
        _view: view,
        backing,
        start,
        keep: Arc::downgrade(keep),
        len,
        host_ptr,
        memory,
        buffer: import.buffer,
        device: import.device_address,
    });
    PINNED.fetch_add(len, Relaxed);
    count(0);
    crate::counters::import_made(len);
    tracing::debug!(
        backing,
        chunk = chunk_idx,
        bytes = len,
        device = format_args!("{:#x}", import.device_address),
        "a chunk of title pages is imported"
    );
    let displaced = {
        let mut all = CHUNKS.write();
        let map = all.get_or_insert_with(Default::default);
        let mut retired = Vec::new();
        let dead: Vec<_> = map
            .iter()
            .filter(|(_, s)| matches!(s, Slot::Ready(c) if c.keep.strong_count() == 0))
            .map(|(k, _)| *k)
            .collect();
        for k in dead {
            if let Some(Slot::Ready(c)) = map.remove(&k) {
                retired.push(c);
            }
        }
        if let Some(Slot::Ready(other)) = map.insert(key, Slot::Ready(chunk.clone())) {
            retired.push(other);
        }
        retired
    };
    for old in displaced {
        let bytes = old.len;
        crate::remap::retire_unlisted(old, bytes);
    }
    guard.finish(Some(chunk.clone()));
    Some(chunk)
}

pub(crate) fn sweep_dead_chunks() {
    let retired: Vec<Arc<Chunk>> = {
        let mut all = CHUNKS.write();
        let Some(map) = all.as_mut() else {
            return;
        };
        let dead: Vec<_> = map
            .iter()
            .filter(|(_, s)| matches!(s, Slot::Ready(c) if c.keep.strong_count() == 0))
            .map(|(k, _)| *k)
            .collect();
        if dead.is_empty() {
            return;
        }
        dead.into_iter()
            .filter_map(|k| match map.remove(&k) {
                Some(Slot::Ready(c)) => Some(c),
                _ => None,
            })
            .collect()
    };
    for old in retired {
        let bytes = old.len;
        crate::remap::retire_unlisted(old, bytes);
    }
}

/// Queues a large `XMemAllocatePhysicalPages` backing for asynchronous
/// background chunk import (`VICTORY_PHYS_PREIMPORT=0` disables).
pub fn prewarm_physical_backing(
    backing: u64,
    fd: i32,
    size: u64,
    keep: Weak<dyn Any + Send + Sync>,
) {
    if !enabled() || fd < 0 || size < MIN_BACKING_BYTES {
        return;
    }
    let q = QUEUE.get_or_init(|| {
        let q = Queue {
            items: Mutex::new(VecDeque::with_capacity(MAX_QUEUE)),
            wake: Condvar::new(),
        };
        let _ = std::thread::Builder::new()
            .name("phys-preimport".into())
            .spawn(worker_loop);
        q
    });
    let mut items = q.items.lock();
    if items.len() >= MAX_QUEUE {
        items.pop_front();
    }
    items.push_back(PrewarmJob {
        backing,
        fd,
        size,
        keep,
    });
    q.wake.notify_one();
}

fn worker_loop() {
    victory_core::topology::pin_background_worker();
    let Some(q) = QUEUE.get() else {
        return;
    };
    loop {
        let job = {
            let mut items = q.items.lock();
            loop {
                if let Some(job) = items.pop_front() {
                    break job;
                }
                q.wake.wait(&mut items);
            }
        };
        run_prewarm(job);
    }
}

fn run_prewarm(job: PrewarmJob) {
    let Some(keep_alive) = job.keep.upgrade() else {
        return;
    };
    let Some(queue) = crate::record::shared() else {
        return;
    };
    let Some(limits) = limits(queue.device()) else {
        return;
    };
    let chunk_size = CHUNK.min(limits.max_size) & !(limits.alignment - 1);
    if chunk_size == 0 {
        return;
    }
    let usable = job.size & !(limits.alignment - 1);
    let headroom_cap = (cap() / 4).saturating_mul(3);
    let mut chunk_idx = 0u64;
    let mut start = 0u64;
    while start < usable {
        if Arc::strong_count(&keep_alive) <= 1 {
            // Only our local `keep_alive` remains — backing was freed by title.
            return;
        }
        let end = (start + chunk_size).min(usable);
        let len = end - start;
        if len == 0 {
            break;
        }
        if super::clip::any_excluded(job.backing, start, len) {
            chunk_idx += 1;
            start = end;
            continue;
        }
        if ensure_chunk(
            job.backing,
            job.fd,
            start,
            len,
            chunk_idx,
            limits.alignment,
            &keep_alive,
            headroom_cap,
            false,
        )
        .is_none()
        {
            break;
        }
        chunk_idx += 1;
        start = end;
    }
}
