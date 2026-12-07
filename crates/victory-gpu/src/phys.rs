//! P3: the title's physical pages imported in chunks, not one mapping at a time.
//!
//! `resource::import_at` imports the host mapping a view's address sits in
//! (`VK_EXT_external_memory_host` over a 64 MiB window of the title's virtual
//! range), and every `XMemMapPhysicalPages` over that range retires the import
//! (the pages behind the addresses changed): ~8.4k imports of ~1.7 ms in a game
//! load. The *pages* do not change, only where the title shows them. So here
//! an import is made of the pages themselves:
//!
//! 1. the XMem books say which backing (memfd) and which byte offset a title
//!    address shows, and how many bytes from there are one run of consecutive
//!    pages ([`PhysRun`], registered by `victory-hle` with
//!    [`set_title_memory_runs`]);
//! 2. the backing is mapped once more, privately, in chunks of [`CHUNK`]
//!    (256 MiB, or what the adapter allows) and each chunk imported once;
//! 3. the VA window of the run that falls inside one chunk is entered into
//!    `resource::IMPORTS` as `(chunk buffer, device address, offset in the
//!    chunk)`: from there a title address is `device + (address - window
//!    start)`, exactly the shape the per-mapping imports have.
//!
//! A remap only removes the window's VA entry (`retire_imports`); the chunk
//! stays, and the next view of the same pages costs a table lookup.
//!
//! **What it needs, and what it falls back to** (every `None` below is the old
//! per-mapping import, so nothing is lost on a card that lacks a piece):
//! `VK_EXT_external_memory_host` (`host_import_limits`; without it there is no
//! import of any kind); a chunk no larger than `maxMemoryAllocationSize` and a
//! view aligned to `minImportedHostPointerAlignment` (both read from the
//! device: a GTX 1060 reports its own); a run covering the address (anything
//! the XMem books do not show as physical pages -- heaps, thread stacks, memory
//! never mapped -- keeps the old path); a refused import marks the chunk bad
//! for the run; a cap on pinned bytes (`VICTORY_PHYS_IMPORT_MAX_MIB`, default
//! 6144) keeps a small-RAM machine from pinning the whole pool.
//!
//! **On by default** (`VICTORY_PHYS_IMPORT=0` disables it for an A/B; `=check`
//! only verifies, on the CPU, that the translation reads the same bytes as the
//! title's address: no import is made and nothing changes for the GPU).

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;

/// The chunk an import covers at most.
pub(crate) const CHUNK: u64 = 256 << 20;

/// One run of consecutive pages of one backing, shown at consecutive title
/// addresses: what the XMem books know about an address.
#[derive(Clone)]
pub struct PhysRun {
    /// The title address the run starts at.
    pub va: u64,
    /// The byte offset in the backing the run starts at.
    pub offset: u64,
    /// The run's length in bytes.
    pub len: u64,
    /// Which backing (stable while any page of it is shown or held).
    pub backing: u64,
    /// Its memfd, valid while `keep` is held.
    pub fd: i32,
    /// The backing's size in bytes.
    pub size: u64,
    /// Keeps the backing (and its fd) alive.
    pub keep: Arc<dyn Any + Send + Sync>,
}

/// The run showing `address`, if it is physical pages.
pub type RunLookup = fn(u64) -> Option<PhysRun>;
static LOOKUP: OnceLock<RunLookup> = OnceLock::new();

/// Registers the title memory manager's answer (the first one stays).
pub fn set_title_memory_runs(lookup: RunLookup) {
    let _ = LOOKUP.set(lookup);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    Check,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PHYS_IMPORT").as_deref() {
        // On by default: importing the title's physical pages in chunks is
        // what makes the culling shaders' UAV descriptors land inside an
        // imported range, which is both why the pointer guard stops refusing
        // accesses (94,402 refused with it off, **0** with it on) and why the
        // frame is a real picture instead of black. `0`/`off` keeps the old
        // per-mapping import for an A/B; `check` only verifies on the CPU.
        Ok("0" | "off") => Mode::Off,
        Ok("check") => Mode::Check,
        _ => Mode::On,
    })
}

/// The part of a run one chunk can serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Chunk number in the backing.
    pub chunk: u64,
    /// The chunk's first byte in the backing, and its length.
    pub start: u64,
    pub len: u64,
    /// The title addresses `[va_lo, va_hi)` the chunk serves, and where
    /// `va_lo` is in the chunk.
    pub va_lo: u64,
    pub va_hi: u64,
    pub into: u64,
}

/// Which chunk serves `address` of `run` and which title addresses it covers.
/// Pure: `chunk` is the size asked for, cut to `max_size` and to a multiple of
/// `align`; the last chunk of a backing is cut to a multiple of `align` too (a
/// tail smaller than that is not served).
pub(crate) fn plan(run: &PhysRun, address: u64, chunk: u64, align: u64, max_size: u64) -> Option<Plan> {
    if address < run.va || address >= run.va.checked_add(run.len)? || align == 0 || !align.is_power_of_two() {
        return None;
    }
    let size = chunk.min(max_size) & !(align - 1);
    if size == 0 {
        return None;
    }
    let at = run.offset + (address - run.va);
    let index = at / size;
    let start = index * size;
    let end = (start + size).min(run.size & !(align - 1));
    if end <= start || at >= end {
        return None;
    }
    let lo = run.offset.max(start);
    let hi = (run.offset + run.len).min(end);
    Some(Plan {
        chunk: index,
        start,
        len: end - start,
        va_lo: run.va + (lo - run.offset),
        va_hi: run.va + (hi - run.offset),
        into: lo - start,
    })
}

/// A private view of a backing's chunk.
struct View {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: a plain mapping owned by the chunk; nothing in it is aliased by Rust.
unsafe impl Send for View {}
// SAFETY: as above; the view is only read through its imported buffer.
unsafe impl Sync for View {}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: mapped by `map_view`, unmapped once.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

/// Maps `len` bytes of `fd` from `offset`, shared, with the address a multiple
/// of `align`.
fn map_view(fd: i32, offset: u64, len: u64, align: u64) -> Option<View> {
    let slack = if align > 4096 { align } else { 0 };
    // SAFETY: an anonymous reservation first, so the aligned part can be
    // replaced by the file mapping without racing another mmap.
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            (len + slack) as usize,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return None;
    }
    let at = (raw as u64).next_multiple_of(align.max(4096));
    // SAFETY: inside the reservation above.
    let got = unsafe {
        libc::mmap(
            at as *mut _,
            len as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            offset as libc::off_t,
        )
    };
    if got == libc::MAP_FAILED {
        // SAFETY: the reservation made above.
        unsafe { libc::munmap(raw, (len + slack) as usize) };
        return None;
    }
    // Give back the head and tail the alignment left.
    // SAFETY: pieces of the reservation, outside the file mapping.
    unsafe {
        if at > raw as u64 {
            libc::munmap(raw, (at - raw as u64) as usize);
        }
        let tail = raw as u64 + len + slack - (at + len);
        if tail > 0 {
            libc::munmap((at + len) as *mut _, tail as usize);
        }
    }
    Some(View { ptr: at as *mut u8, len: len as usize })
}

/// What `place` answers: where title addresses `[va_lo, va_hi)` are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub va_lo: u64,
    pub va_hi: u64,
    pub buffer: u64,
    /// The device address of `va_lo`, and its offset in `buffer`.
    pub device: u64,
    pub into: u64,
}

/// A chunk of a backing, imported.
struct Chunk {
    // Dropped first: the buffer and memory go before the view they cover.
    _held: victory_vulkan::mirror::Held,
    _view: View,
    keep: Weak<dyn Any + Send + Sync>,
    len: u64,
    buffer: u64,
    device: u64,
}

impl Drop for Chunk {
    fn drop(&mut self) {
        PINNED.fetch_sub(self.len, Relaxed);
    }
}

enum Slot {
    Ready(Arc<Chunk>),
    Bad,
}

static CHUNKS: Mutex<Option<HashMap<(u64, u64), Slot>>> = Mutex::new(None);
/// Bytes of chunks alive.
static PINNED: AtomicU64 = AtomicU64::new(0);

/// Counters, in the order of [`NAMES`].
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const NAMES: [&str; 12] = [
    "chunks_made",
    "places",
    "fallback_no_run",
    "fallback_no_plan",
    "fallback_no_device",
    "fallback_cap",
    "fallback_bad_chunk",
    "fallback_map_failed",
    "fallback_import_refused",
    "check_ok",
    "check_bad",
    "pinned_bytes",
];

fn count(i: usize) {
    COUNTS[i].fetch_add(1, Relaxed);
}

/// `(name, value)` for the counters dump.
pub(crate) fn counts() -> impl Iterator<Item = (&'static str, u64)> {
    NAMES.iter().enumerate().map(|(i, n)| (*n, if i == 11 { PINNED.load(Relaxed) } else { COUNTS[i].load(Relaxed) }))
}

fn default_cap_mib() -> u64 {
    #[cfg(target_os = "linux")]
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:")
                && let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok())
            {
                let total_mib = kib / 1024;
                return (total_mib / 2).clamp(6144, 16384);
            }
        }
    }
    6144
}

fn cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_PHYS_IMPORT_MAX_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or_else(default_cap_mib)
            << 20
    })
}

/// The chunk and window serving `address`, importing the chunk on first use.
/// `None` is the old per-mapping import (see the module's list of reasons).
pub(crate) fn place(address: u64) -> Option<Place> {
    let (run, plan) = match mode() {
        Mode::Off => return None,
        Mode::Check => {
            check(address);
            return None;
        }
        Mode::On => {
            let run = LOOKUP.get()?(address).or_else(|| {
                count(2);
                None
            })?;
            let queue = crate::record::shared().or_else(|| {
                count(4);
                None
            })?;
            let limits = limits(queue.device()).or_else(|| {
                count(4);
                None
            })?;
            let plan = plan(&run, address, CHUNK, limits.alignment, limits.max_size).or_else(|| {
                count(3);
                None
            })?;
            // The buffer offset must not exceed the title address (the
            // import table derives a base from it).
            if plan.va_lo < plan.into {
                count(3);
                return None;
            }
            (run, plan)
        }
    };
    let key = (run.backing, plan.chunk);
    let chunk = {
        let known = CHUNKS.lock().as_ref().and_then(|m| match m.get(&key) {
            Some(Slot::Ready(c)) if c.keep.strong_count() > 0 => Some(Some(c.clone())),
            Some(Slot::Bad) => Some(None),
            _ => None,
        });
        match known {
            Some(Some(chunk)) => chunk,
            Some(None) => {
                count(6);
                return None;
            }
            None => make(&run, &plan, key)?,
        }
    };
    count(1);
    Some(Place {
        va_lo: plan.va_lo,
        va_hi: plan.va_hi,
        buffer: chunk.buffer,
        device: chunk.device + plan.into,
        into: plan.into,
    })
}

/// Returns `(backing, offset)` if `address..address+len` lies inside one
/// contiguous physical-page run in the title's XMem books.
pub(crate) fn backing_of(address: u64, len: u64) -> Option<(u64, u64)> {
    if len == 0 {
        return None;
    }
    let run = LOOKUP.get()?(address)?;
    let end = address.checked_add(len)?;
    let run_end = run.va.checked_add(run.len)?;
    (address >= run.va && end <= run_end).then(|| (run.backing, run.offset + (address - run.va)))
}

/// The adapter's limits, asked once.
fn limits(device: &victory_vulkan::device::Device) -> Option<victory_vulkan::mirror::HostImportLimits> {
    static LIMITS: OnceLock<Option<victory_vulkan::mirror::HostImportLimits>> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        let found = victory_vulkan::mirror::host_import_limits(device);
        tracing::info!(?found, "host-pointer import limits (chunked physical imports need them)");
        found
    })
}

fn make(run: &PhysRun, plan: &Plan, key: (u64, u64)) -> Option<Arc<Chunk>> {
    if PINNED.load(Relaxed) + plan.len > cap() {
        count(5);
        return None;
    }
    let queue = crate::record::shared()?;
    let Some(view) = map_view(run.fd, plan.start, plan.len, limits(queue.device())?.alignment) else {
        count(7);
        return None;
    };
    let imported = victory_vulkan::mirror::import(queue.device(), view.ptr as usize, plan.len);
    let (import, memory, buffer) = match imported {
        Ok(i) => i,
        Err(why) => {
            count(8);
            tracing::warn!(backing = run.backing, chunk = plan.chunk, why, "a chunk of title pages was refused; those pages keep the per-mapping import");
            CHUNKS.lock().get_or_insert_with(Default::default).insert(key, Slot::Bad);
            return None;
        }
    };
    let chunk = Arc::new(Chunk {
        _held: victory_vulkan::mirror::Held::new(
            queue.device(),
            memory,
            buffer,
            import.device_address,
        ),
        _view: view,
        keep: Arc::downgrade(&run.keep),
        len: plan.len,
        buffer: import.buffer,
        device: import.device_address,
    });
    PINNED.fetch_add(plan.len, Relaxed);
    count(0);
    crate::counters::import_made(plan.len);
    tracing::debug!(
        backing = run.backing,
        chunk = plan.chunk,
        bytes = plan.len,
        device = format_args!("{:#x}", import.device_address),
        "a chunk of title pages is imported"
    );
    let mut all = CHUNKS.lock();
    let map = all.get_or_insert_with(Default::default);
    // Chunks of backings nobody holds any more go behind the running
    // submissions (a list may still name their buffers).
    let dead: Vec<_> = map
        .iter()
        .filter(|(_, s)| matches!(s, Slot::Ready(c) if c.keep.strong_count() == 0))
        .map(|(k, _)| *k)
        .collect();
    for k in dead {
        if let Some(Slot::Ready(c)) = map.remove(&k) {
            crate::remap::retire(Box::new(c));
        }
    }
    match map.insert(key, Slot::Ready(chunk.clone())) {
        // Another thread made it meanwhile: keep theirs' slot's chunk alive
        // until the GPU is past it.
        Some(Slot::Ready(other)) => crate::remap::retire(Box::new(other)),
        _ => {}
    }
    Some(chunk)
}

/// `VICTORY_PHYS_IMPORT=check`: maps three samples of the window's backing
/// bytes on the CPU and compares them with the title's own address. A
/// mismatch is a wrong translation, which on the GPU is a read of other pages.
fn check(address: u64) {
    let Some(run) = LOOKUP.get().and_then(|l| l(address)) else {
        count(2);
        return;
    };
    // The real limits when a device exists, else the common ones.
    let (align, max) = crate::record::shared()
        .and_then(|q| limits(q.device()))
        .map_or((4096, 1 << 30), |l| (l.alignment, l.max_size));
    let Some(plan) = plan(&run, address, CHUNK, align, max) else {
        count(3);
        return;
    };
    if compare(&run, &plan) {
        count(9);
    } else {
        count(10);
        tracing::error!(
            address = format_args!("{address:#x}"),
            backing = run.backing,
            offset = run.offset,
            va_lo = format_args!("{:#x}", plan.va_lo),
            va_hi = format_args!("{:#x}", plan.va_hi),
            "the chunk translation of a title address reads other bytes than the address does"
        );
    }
}

/// The window's first, middle and last page through the chunk's view against
/// the title's address.
fn compare(run: &PhysRun, plan: &Plan) -> bool {
    const PAGE: u64 = 4096;
    let len = plan.va_hi - plan.va_lo;
    if len < PAGE {
        return true;
    }
    let Some(view) = map_view(run.fd, plan.start, plan.len, 4096) else { return true };
    let same = |at: u64| {
        let (a, b) = (plan.va_lo + at, plan.into + at);
        // Twice: the title may write between the two reads.
        (0..2).any(|_| {
            // SAFETY: `a` is inside the run (mapped read-write by the books), `b` inside the view.
            let (x, y) = unsafe {
                (
                    std::slice::from_raw_parts(a as *const u8, PAGE as usize),
                    std::slice::from_raw_parts(view.ptr.add(b as usize), PAGE as usize),
                )
            };
            x == y
        })
    };
    same(0) && same((len / 2) & !(PAGE - 1)) && same((len - PAGE) & !(PAGE - 1))
}

#[cfg(test)]
mod tests;
