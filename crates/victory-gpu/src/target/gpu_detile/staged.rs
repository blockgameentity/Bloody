//! A detile source copied into a small host buffer instead of imported (`VICTORY_DETILE_STAGE`, default on, `=0` old).
//!
//! **Why.** A source no import covers and the XMem books show no physical pages for is private anonymous title
//! memory: `import_at` imports a window of its mapping (w252: 1,127 such imports by `tex-make-0/1`, `phys.fallback_no_run`
//! 1,146, p50 2.1 ms, mean 4.6 ms). Each one demotes and pins tiles, prefaults under the whole address-space lock
//! (`MADV_POPULATE_WRITE`) and pins under it again, so the title's `XMemMapPhysicalPages` queues behind it; then the
//! memory stays pinned. Copying the texture's bytes costs a memcpy (a page fault per missing page, under the
//! per-VMA lock) into memory that was pinned once.
//!
//! **What guarantees no GPU write is missed**: shaders and copies reach title memory only by a device address, which
//! only `IMPORTS`, `MIRRORS` or a VRAM tile/shadow hands out. An entry leaves `IMPORTS` only when the title remaps
//! the range (other pages then: an old write goes to pages no longer at the address) or a window goes home. So
//! [`eligible`] refuses any overlap with them, and any physical page (an XMem view of the same pages may be imported
//! under another address; private anonymous pages have no other view).
//! **Title writes**: the bytes are read at record time, as the CPU detile reads them. An import is read later, when
//! the GPU runs the batch, so a write landing between the two is seen by an import and not by this copy.
//! **Faults**: the copy is the host's fault-safe one ([`set_fault_safe_copy`]); a source unmapped or reprotected
//! meanwhile answers false and takes the import path.
//!
//! **Bounded**: blocks are power-of-two sizes from [`MIN_BLOCK`] up to `VICTORY_DETILE_STAGE_MAX_KIB` (4096) per
//! texture, at most `VICTORY_DETILE_STAGE_MIB` (64) allocated in all. A block is lent to one detile job and comes
//! back when the GPU is past it (the job's keep-alive). No block free and no room: the old import path. Read
//! `detile_stage.*` in `counters-*.json`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::device::Device;
use victory_vulkan::staging::memory::HostBuffer;

/// The smallest block.
pub(super) const MIN_BLOCK: u64 = 64 << 10;
/// Low address bits the copy keeps (an import keeps them too).
const KEEP_BITS: u64 = 4095;

static COPIES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static REFUSED_BIG: AtomicU64 = AtomicU64::new(0);
static REFUSED_CAP: AtomicU64 = AtomicU64::new(0);
static REFUSED_FAULT: AtomicU64 = AtomicU64::new(0);
/// Sources [`eligible`] refused, by its first reason: tiled, imported, physical, unreadable.
static INELIGIBLE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static HELD: AtomicU64 = AtomicU64::new(0);
static HELD_PEAK: AtomicU64 = AtomicU64::new(0);

/// `(name, value)` for the counters dump.
pub(crate) fn fields() -> [(&'static str, u64); 13] {
    [
        ("detile_stage.copies", COPIES.load(Relaxed)),
        ("detile_stage.bytes", BYTES.load(Relaxed)),
        ("detile_stage.blocks_made", ALLOCS.load(Relaxed)),
        ("detile_stage.blocks_evicted", EVICTED.load(Relaxed)),
        ("detile_stage.refused_big", REFUSED_BIG.load(Relaxed)),
        ("detile_stage.refused_cap", REFUSED_CAP.load(Relaxed)),
        ("detile_stage.refused_fault", REFUSED_FAULT.load(Relaxed)),
        ("detile_stage.refused_tiled", INELIGIBLE[0].load(Relaxed)),
        ("detile_stage.refused_imported", INELIGIBLE[1].load(Relaxed)),
        ("detile_stage.refused_physical", INELIGIBLE[2].load(Relaxed)),
        ("detile_stage.refused_unreadable", INELIGIBLE[3].load(Relaxed)),
        ("detile_stage.held_bytes", HELD.load(Relaxed)),
        ("detile_stage.held_peak_bytes", HELD_PEAK.load(Relaxed)),
    ]
}

static STAGE_TIME: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("gpu_detile_source_stage");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Config {
    pub on: bool,
    /// The largest block a texture may take.
    pub max_block: u64,
    /// All blocks together.
    pub cap: u64,
}

impl Config {
    fn from_env(get: impl Fn(&str) -> Option<String>) -> Config {
        let number = |k: &str, d: u64| get(k).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(d);
        Config {
            on: !matches!(get("VICTORY_DETILE_STAGE").as_deref(), Some("0" | "off")),
            max_block: (number("VICTORY_DETILE_STAGE_MAX_KIB", 4096) << 10).clamp(MIN_BLOCK, 256 << 20),
            cap: number("VICTORY_DETILE_STAGE_MIB", 64) << 20,
        }
    }
}

fn config() -> Config {
    static C: OnceLock<Config> = OnceLock::new();
    *C.get_or_init(|| Config::from_env(|k| std::env::var(k).ok()))
}

/// The size class of a block of at least `need` bytes and its size; `None` past `max_block`.
pub(super) fn class_of(need: u64, max_block: u64) -> Option<(usize, u64)> {
    let size = need.max(MIN_BLOCK).checked_next_power_of_two()?;
    (size <= max_block).then(|| ((size.trailing_zeros() - MIN_BLOCK.trailing_zeros()) as usize, size))
}

/// Free blocks by size class and the bytes of all blocks alive, lent ones included.
pub(super) struct Pool<B> {
    free: Vec<Vec<B>>,
    pub held: u64,
}

impl<B> Pool<B> {
    pub const fn new() -> Self {
        Pool { free: Vec::new(), held: 0 }
    }

    /// A free block of `class`, or room for a new one (`held` then counts it already; the caller allocates, and
    /// calls [`Pool::forget`] if it cannot). Free blocks of other classes are dropped, largest first, to make
    /// room; they are pushed to `gone` for the caller to drop outside the lock. `Err` = the cap is full of lent
    /// blocks.
    pub fn take(&mut self, class: usize, size: u64, cap: u64, gone: &mut Vec<B>) -> Result<Option<B>, ()> {
        if let Some(b) = self.free.get_mut(class).and_then(Vec::pop) {
            return Ok(Some(b));
        }
        while self.held + size > cap {
            let Some(c) = (0..self.free.len()).rev().find(|&c| !self.free[c].is_empty()) else { return Err(()) };
            gone.extend(self.free[c].pop());
            self.held -= MIN_BLOCK << c;
        }
        self.held += size;
        Ok(None)
    }

    pub fn forget(&mut self, size: u64) {
        self.held -= size;
    }

    pub fn put(&mut self, class: usize, block: B) {
        if self.free.len() <= class {
            self.free.resize_with(class + 1, Vec::new);
        }
        self.free[class].push(block);
    }
}

struct Block {
    buffer: HostBuffer,
    address: u64,
    device: ash::Device,
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: a block is dropped only from the free list (the GPU is past it) or before its first use.
        unsafe { self.buffer.destroy_in_place(&self.device) };
    }
}

static POOL: Mutex<Pool<Block>> = Mutex::new(Pool::new());

/// A block lent to one detile job; dropping it (the GPU is past the job) gives it back.
struct Lease<B: Send + 'static> {
    pool: &'static Mutex<Pool<B>>,
    block: Option<B>,
    class: usize,
}

impl<B: Send + 'static> Drop for Lease<B> {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            self.pool.lock().put(self.class, block);
        }
    }
}

/// A block of `class` out of `pool`, made by `make` when none is free and the cap has room; `None` = no room, or
/// `make` failed.
fn lease<B: Send + 'static>(
    pool: &'static Mutex<Pool<B>>,
    class: usize,
    size: u64,
    cap: u64,
    make: impl FnOnce() -> Result<B, String>,
) -> Option<Lease<B>> {
    let mut gone = Vec::new();
    let (taken, held) = {
        let mut p = pool.lock();
        let taken = p.take(class, size, cap, &mut gone);
        (taken, p.held)
    };
    EVICTED.fetch_add(gone.len() as u64, Relaxed);
    drop(gone);
    HELD.store(held, Relaxed);
    HELD_PEAK.fetch_max(held, Relaxed);
    let block = match taken {
        Err(()) => {
            REFUSED_CAP.fetch_add(1, Relaxed);
            return None;
        }
        Ok(Some(block)) => block,
        Ok(None) => match make() {
            Ok(block) => {
                ALLOCS.fetch_add(1, Relaxed);
                block
            }
            Err(why) => {
                pool.lock().forget(size);
                tracing::warn!(size, why, "detile stage: no block");
                return None;
            }
        },
    };
    Some(Lease { pool, block: Some(block), class })
}

/// What [`eligible`] asks about `[start, end)`.
pub(super) trait Memory {
    /// An import or a mirror covers some of it: the GPU may have written it.
    fn imported(&self, start: u64, end: u64) -> bool;
    /// Some of it is physical pages (other views may alias them; chunk imports serve them).
    fn physical(&self, start: u64, end: u64) -> bool;
    fn tiled(&self, start: u64, len: u64) -> bool;
    /// Where the readable memory at `start` ends.
    fn readable_end(&self, start: u64) -> Option<u64>;
}

/// Whether `[addr, addr + len)` can be copied instead of imported.
pub(super) fn eligible(memory: &impl Memory, addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    let why = if memory.tiled(addr, len) {
        0
    } else if memory.imported(addr, end) {
        1
    } else if memory.physical(addr, end) {
        2
    } else if memory.readable_end(addr).is_none_or(|r| r < end) {
        3
    } else {
        return true;
    };
    INELIGIBLE[why].fetch_add(1, Relaxed);
    false
}

struct Title;

impl Memory for Title {
    fn imported(&self, start: u64, end: u64) -> bool {
        !crate::resource::imported_overlaps(start, end).is_empty() || crate::resource::mirrored_overlaps(start, end)
    }

    fn physical(&self, start: u64, end: u64) -> bool {
        use crate::phys_run::NextRun;
        if crate::phys::run_at(start).is_some() {
            return true;
        }
        match crate::phys_run::next_run_start(start) {
            NextRun::At(next) => next < end,
            NextRun::Never => false,
            NextRun::Unknown => (start..end).step_by(MIN_BLOCK as usize).skip(1).any(|a| crate::phys::run_at(a).is_some()),
        }
    }

    fn tiled(&self, start: u64, len: u64) -> bool {
        // Tiles, shadows and pool views: the bytes at the address may not be the current ones.
        crate::phys::vram::owns(start, len)
    }

    fn readable_end(&self, start: u64) -> Option<u64> {
        crate::resource::readable_end(start)
    }
}

/// Copies `len` bytes at `src` to `dst`, false where a load would fault.
pub type FaultSafeCopy = unsafe fn(*mut u8, u64, usize) -> bool;

static COPY: OnceLock<FaultSafeCopy> = OnceLock::new();

/// Registers the host's fault-safe copy (the first stays). Without one nothing is staged.
pub fn set_fault_safe_copy(copy: FaultSafeCopy) {
    let _ = COPY.set(copy);
}

/// The device address of a copy of `[addr, addr + len)` and what keeps it alive until the GPU is done with it;
/// `None` = import it as before.
pub(super) fn source(device: &Device, addr: u64, len: u64) -> Option<(u64, Box<dyn Send>)> {
    let c = config();
    if !c.on || len == 0 {
        return None;
    }
    let copy = *COPY.get()?;
    let off = addr & KEEP_BITS;
    let Some((class, size)) = class_of(off.checked_add(len)?, c.max_block) else {
        REFUSED_BIG.fetch_add(1, Relaxed);
        return None;
    };
    if !eligible(&Title, addr, len) {
        return None;
    }
    let _time = STAGE_TIME.time();
    let lease = lease(&POOL, class, size, c.cap, || {
        let (buffer, address) = HostBuffer::addressed(device, size)?;
        Ok(Block { buffer, address, device: device.device().clone() })
    })?;
    let block = lease.block.as_ref()?;
    let base = block.buffer.base()?;
    // SAFETY: the block is this lease's alone and holds `off + len` bytes. A title unmap or reprotect racing
    // the copy makes it answer false; the title may write meanwhile, as during a CPU detile.
    if !unsafe { copy(base.as_ptr().add(off as usize), addr, len as usize) } {
        REFUSED_FAULT.fetch_add(1, Relaxed);
        return None;
    }
    COPIES.fetch_add(1, Relaxed);
    BYTES.fetch_add(len, Relaxed);
    Some((block.address + off, Box::new(lease)))
}

#[cfg(test)]
#[path = "staged_tests.rs"]
mod tests;
