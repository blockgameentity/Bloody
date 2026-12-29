//! `VICTORY_MMAP_CENSUS=1`: who holds the address-space lock while the others queue.
//!
//! A title thread asleep in `vm_mmap_pgoff` / `do_mprotect_pkey` / `process_vm_rw` waits for the kernel's `mmap_lock`: for
//! readers to leave (a writer), or behind a queued writer (a reader). The recorder's wchan sampler sees the sleepers
//! (`critpath/wchan.rs`); this finds the thread on the other side of the lock. No root and no `perf_event_paranoid` needed:
//!
//! 1. A *detector* (the `mmap-census` thread, nice 19) reads the `wchan` of every thread of the process every
//!    [`DETECT_MS`]. While none sits in a lock function that is all it does.
//! 2. When one does, an *episode* opens and every thread is sampled every [`SAMPLE_US`] (`stat`, `wchan`, and the `syscall`
//!    file of the blocked ones: number, arguments, user `pc`) until [`track::CLOSE_QUIET_TICKS`] samples in a row see no
//!    waiter.
//! 3. Per episode, [`track`] names the waiters and the **holders**: threads that were running, or in a non-lock wait, inside
//!    one of our sections that takes the lock (a thread-local *op tag*, [`enter`]: an import, a prefault, a tile `mprotect`,
//!    `process_vm_*`, an XMem map, a `VirtualAlloc`) or inside an `mmap`/`mprotect`/`madvise`/`process_vm_*` syscall, or
//!    uninterruptible in a non-lock function (file I/O under a fault).
//!
//! The episodes go to `mmap-census-<suffix>.txt` beside `counters-<suffix>.json` ([`file`]); `victory-soak --critpath DIR`
//! prints the `mmap holders` table from them. `VICTORY_MMAP_CENSUS=raw` also writes every non-idle sample of an episode.
//! Default on with `VICTORY_CRIT_PATH` (`VICTORY_MMAP_CENSUS=0` off). Off, a tag is one relaxed load; on, two relaxed stores.

pub mod file;
pub mod parse;
pub mod track;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod sampler;
#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod tests_live;

use std::marker::PhantomData;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};

use parking_lot::Mutex;

/// How often the detector looks at every thread's `wchan` while no episode is open.
pub const DETECT_MS: u64 = 10;
/// Sampling period inside an episode.
pub const SAMPLE_US: u64 = 1_000;

/// A section of ours that takes the address-space lock (or sits in a kernel call that does).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Op {
    None = 0,
    /// `vram_tiles::pin_host_import` + `demote_overlapping` before an import.
    ImportPin = 1,
    /// The `MADV_POPULATE_WRITE` slices before an import (`prefault::before_import`).
    ImportPrefault = 2,
    /// `vkAllocateMemory` of a host pointer: the driver pins every page under the read lock.
    ImportAlloc = 3,
    /// `prefault::populate_sliced` outside an import.
    Prefault = 4,
    /// An `mprotect` of title memory for the VRAM tiles / the device-memory trap.
    TileProtect = 5,
    /// `process_vm_readv` / `process_vm_writev`.
    ProcessVm = 6,
    /// `XMemMapPhysicalPages*` mapping a memfd (`mmap(MAP_FIXED)`).
    XmemMap = 7,
    /// An XMem map of zero pages / `MADV_DONTNEED`.
    XmemZero = 8,
    /// An XMem unmap (`mmap(PROT_NONE, MAP_FIXED)`).
    XmemUnmap = 9,
    /// A DirectStorage `PageWindow` (a reservation plus its runs).
    XmemWindow = 10,
    /// A `PROCMAP_QUERY` / `smaps` probe.
    XmemProbe = 11,
    /// Decommit / populate of XMem pages.
    XmemDecommit = 12,
    /// The Windows `VirtualAlloc` model: reserve, commit, decommit, release.
    VirtualAlloc = 13,
    /// `phys::map_view` / its unmap: a memfd page of a VRAM tile or a chunk mapped for a copy (`mmap`, `munmap`).
    TileMap = 14,
    /// The self-test.
    Test = 15,
}

impl Op {
    pub const ALL: [Op; 16] = [
        Op::None,
        Op::ImportPin,
        Op::ImportPrefault,
        Op::ImportAlloc,
        Op::Prefault,
        Op::TileProtect,
        Op::ProcessVm,
        Op::XmemMap,
        Op::XmemZero,
        Op::XmemUnmap,
        Op::XmemWindow,
        Op::XmemProbe,
        Op::XmemDecommit,
        Op::VirtualAlloc,
        Op::TileMap,
        Op::Test,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Op::None => "none",
            Op::ImportPin => "import.pin",
            Op::ImportPrefault => "import.prefault",
            Op::ImportAlloc => "import.alloc",
            Op::Prefault => "prefault",
            Op::TileProtect => "tile.mprotect",
            Op::ProcessVm => "process_vm",
            Op::XmemMap => "xmem.map",
            Op::XmemZero => "xmem.zero",
            Op::XmemUnmap => "xmem.unmap",
            Op::XmemWindow => "xmem.window",
            Op::XmemProbe => "xmem.probe",
            Op::XmemDecommit => "xmem.decommit",
            Op::VirtualAlloc => "virtual_alloc",
            Op::TileMap => "tile.map",
            Op::Test => "test",
        }
    }

    pub fn from_u32(v: u32) -> Op {
        Op::ALL.get(v as usize).copied().unwrap_or(Op::None)
    }
}

static STATE: AtomicU8 = AtomicU8::new(0);

/// Set by the recorder's wchan sampler (`critpath/wchan.rs`) when it saw a thread in an address-space-lock function: the census
/// detector then needs no scan of its own.
static POKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// "A thread is asleep in the address-space lock": starts an episode in the piggybacking detector.
#[inline]
pub(crate) fn poke() {
    if STATE.load(Relaxed) == 2 {
        POKED.store(true, Relaxed);
    }
}

/// Takes the poke, if any.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) fn take_poke() -> bool {
    POKED.swap(false, Relaxed)
}

/// Whether the census runs. One relaxed load once decided.
#[inline]
pub fn enabled() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

/// `VICTORY_MMAP_CENSUS`: `0`/`off` no, `1`/`on`/`raw`/a path yes, unset = on exactly when the critical-path recorder runs.
#[cold]
fn init() -> bool {
    static INIT: OnceLock<bool> = OnceLock::new();
    *INIT.get_or_init(|| {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        let on = {
            let var = std::env::var("VICTORY_MMAP_CENSUS").ok();
            let want = match var.as_deref().map(str::trim) {
                Some("0" | "off") => false,
                Some("") | None => crate::critpath::on(),
                Some(_) => true,
            };
            want && sampler::start(var.as_deref().map(str::trim).unwrap_or(""))
        };
        #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
        let on = false;
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    })
}

/// A thread's tag cell: the op it is inside, read by the sampler through the OS thread id.
pub(crate) struct OpCell {
    os_tid: AtomicU32,
    op: AtomicU32,
}

static CELLS: Mutex<Vec<&'static OpCell>> = Mutex::new(Vec::new());
static FREE: Mutex<Vec<&'static OpCell>> = Mutex::new(Vec::new());

/// Holds a thread's cell for its life; a dying thread hands the cell back so thread churn does not grow the table.
struct Mine(&'static OpCell);

impl Drop for Mine {
    fn drop(&mut self) {
        self.0.op.store(0, Relaxed);
        self.0.os_tid.store(0, Relaxed);
        FREE.lock().push(self.0);
    }
}

thread_local! {
    static MINE: Mine = Mine(register());
}

fn os_tid() -> u32 {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: `gettid` has no preconditions and always succeeds on Linux.
        unsafe { libc::syscall(libc::SYS_gettid) as u32 }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        std::fs::read_link("/proc/thread-self").ok().and_then(|p| p.file_name()?.to_str()?.parse().ok()).unwrap_or(0)
    }
}

fn register() -> &'static OpCell {
    let cell = FREE.lock().pop().unwrap_or_else(|| {
        let c: &'static OpCell = Box::leak(Box::new(OpCell { os_tid: AtomicU32::new(0), op: AtomicU32::new(0) }));
        CELLS.lock().push(c);
        c
    });
    cell.os_tid.store(os_tid(), Relaxed);
    cell
}

/// Marks the calling thread as inside `op` until the guard drops (the previous tag is restored: sections nest).
#[inline]
pub fn enter(op: Op) -> Guard {
    if enabled() { enter_on(op) } else { Guard { cell: None, prev: 0, _not_send: PhantomData } }
}

#[inline(never)]
fn enter_on(op: Op) -> Guard {
    let cell = MINE.try_with(|m| m.0).ok();
    let prev = cell.map_or(0, |c| c.op.swap(op as u32, Relaxed));
    Guard { cell, prev, _not_send: PhantomData }
}

/// Like [`enter`], but an enclosing section keeps its (more specific) name: a no-op while the thread is already tagged.
#[inline]
pub fn enter_if_none(op: Op) -> Guard {
    if enabled() { enter_on_if_none(op) } else { Guard { cell: None, prev: 0, _not_send: PhantomData } }
}

#[inline(never)]
fn enter_on_if_none(op: Op) -> Guard {
    let cell = MINE.try_with(|m| m.0).ok();
    let prev = cell.map_or(0, |c| c.op.load(Relaxed));
    if prev == 0
        && let Some(c) = cell
    {
        c.op.store(op as u32, Relaxed);
    }
    Guard { cell, prev, _not_send: PhantomData }
}

/// The tag of one section; dropping it restores the enclosing one. Not `Send`: the tag belongs to the thread.
#[must_use = "the tag lasts as long as the guard"]
pub struct Guard {
    cell: Option<&'static OpCell>,
    prev: u32,
    _not_send: PhantomData<*const ()>,
}

impl Drop for Guard {
    #[inline]
    fn drop(&mut self) {
        if let Some(c) = self.cell {
            c.op.store(self.prev, Relaxed);
        }
    }
}

/// Tests: the tags work without the env switch (and without a sampler).
#[cfg(test)]
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) fn force_on() {
    STATE.store(2, Relaxed);
}

/// `(OS thread id, op)` of every thread that is inside a tagged section.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
pub(crate) fn tagged() -> Vec<(u32, Op)> {
    CELLS
        .lock()
        .iter()
        .filter_map(|c| {
            let op = c.op.load(Relaxed);
            let tid = c.os_tid.load(Relaxed);
            (op != 0 && tid != 0).then(|| (tid, Op::from_u32(op)))
        })
        .collect()
}

/// `mmap-census-<suffix>.txt` beside the `counters-<suffix>.json` of `VICTORY_COUNTERS`, else `mmap-census.txt`.
pub fn default_path() -> std::path::PathBuf {
    match std::env::var_os("VICTORY_COUNTERS").map(std::path::PathBuf::from) {
        Some(counters) => default_path_for(&counters),
        None => std::path::PathBuf::from("mmap-census.txt"),
    }
}

pub fn default_path_for(counters: &std::path::Path) -> std::path::PathBuf {
    let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    counters.with_file_name(format!("mmap-census{}.txt", stem.strip_prefix("counters").unwrap_or("")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_census_file_sits_beside_the_counters() {
        let p = default_path_for(std::path::Path::new("/x/y/counters-1-1.json"));
        assert_eq!(p, std::path::Path::new("/x/y/mmap-census-1-1.txt"));
        assert_eq!(default_path_for(std::path::Path::new("counters.json")), std::path::Path::new("mmap-census.txt"));
    }

    #[test]
    fn op_ids_round_trip_and_unknown_is_none() {
        for op in Op::ALL {
            assert_eq!(Op::from_u32(op as u32), op);
        }
        assert_eq!(Op::from_u32(200), Op::None);
    }
}
