//! The tile registry lock `REG`, with who waits on it and who holds it, by call site.
//!
//! w215 (`VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1`): `reg_held_us` 27.4 s over 29.9k scopes, `reg_wait_us` 11.0 s, but only
//! the promoter's own scopes were clocked (`phase::timed_lock`), so the waiters were unnamed: the title's faulting threads
//! (`devmem-svc`), the job threads' `keep_whole` -> `ensure_span`, the placement census, the finisher. Now every `REG.lock()` is
//! attributed to a [`Site`] and adds to that site's counters (`vram_tiles.reg.<site>.*`):
//!
//! * `waits` / `wait_us` / `wait_max_us` / `wait_over_5ms`: acquisitions that found the lock taken, and how long they waited.
//! * `scopes` / `held_us` / `held_max_us` / `held_over_5ms`: acquisitions and how long the site kept the lock.
//! * `ops` / `op_us` / `op_max_us` / `op_over_20ms`: the whole tagged operation (a `keep_whole` call, a fault answer), lock waits
//!   and everything else included, so a stall of the job thread is told apart from the lock.
//! * `batches` / `batch_us` / `batch_max_us` / `batch_over_20ms`: `promote_batch` calls made by that site (a job thread promotes
//!   synchronously, with its own upload and fence wait, when a `keep_whole` finds a gap).
//!
//! The site of a thread is its name (`vram-promote`, `vram-finish*`, `devmem-svc*`, `placement-census`), else `other`; an operation
//! on a thread that is not one of those is tagged with [`scope`] (`keep_whole`, the census classifier). `VICTORY_VRAM_REG_STATS=0`:
//! no clocks and everything is `other` (the lock is then the bare mutex).

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::{Mutex, MutexGuard};
use victory_devmem::vram_tiles::TileRegistry;

use super::TileState;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Site {
    /// The `vram-promote` worker: scan, make, budget eviction.
    Promoter,
    /// The `vram-finish` threads: bind, publish, ready.
    Finish,
    /// The `devmem-svc` threads: a title thread faulted on a protected tile page.
    Fault,
    /// A job (or any other) thread inside `keep_whole` / a synchronous `ensure_span`.
    KeepWhole,
    /// The placement census classifier (`uncovered_reason_at`).
    Census,
    /// A title thread inside `on_remapped` (every `XMemMapPhysicalPages` remap).
    Remap,
    /// `on_backing_written`: a write through a backing (`pwrite`) that may overlap a tile.
    BackingWrite,
    /// `exclude_host_range` (descriptor tables, texture sources).
    Exclude,
    /// Demotions asked from a title or heap-scan thread (`demote_*`, `evict_writable_keys`, host imports).
    Demote,
    /// The CPU-census / exclusion queries (`range_excluded`, `cpu_census`, `cause::of_view`).
    Cause,
    /// CPU reads of a `PROT_NONE` tile (`snapshot_batch`) and the texture hygiene queries.
    Snapshot,
    Other,
}

const SITES: [(Site, &str); 12] = [
    (Site::Promoter, "promoter"),
    (Site::Finish, "finish"),
    (Site::Fault, "fault"),
    (Site::KeepWhole, "keep_whole"),
    (Site::Census, "census"),
    (Site::Remap, "remap"),
    (Site::BackingWrite, "backing_write"),
    (Site::Exclude, "exclude"),
    (Site::Demote, "demote"),
    (Site::Cause, "cause"),
    (Site::Snapshot, "snapshot"),
    (Site::Other, "other"),
];

struct Stats {
    waits: AtomicU64,
    wait_us: AtomicU64,
    wait_max_us: AtomicU64,
    wait_over_5ms: AtomicU64,
    scopes: crate::sharded::Sharded,
    held_us: crate::sharded::Sharded,
    held_max_us: AtomicU64,
    held_over_5ms: AtomicU64,
    ops: crate::sharded::Sharded,
    op_us: crate::sharded::Sharded,
    op_max_us: AtomicU64,
    op_over_20ms: AtomicU64,
    batches: AtomicU64,
    batch_us: AtomicU64,
    batch_max_us: AtomicU64,
    batch_over_20ms: AtomicU64,
}

static STATS: [Stats; 12] = [const { Stats::new() }; 12];

/// Who holds `REG` now (a `Site as u8`, `NO_HOLDER` when nobody does), set after each acquisition and cleared before each release: a
/// waiter reads it when it finds the lock taken, so `vram_tiles.reg.<waiter>.on_<holder>_us` says which site blocked which (w218: the
/// job threads' `__futex_wait` stalls in `execute_indirect` named no lock at all). Racy by design: it names the holder at the moment the
/// wait began, not the chain of holders it then queued behind.
static HOLDER: AtomicU8 = AtomicU8::new(NO_HOLDER);
const NO_HOLDER: u8 = u8::MAX;
static WAIT_ON: [[AtomicU64; 12]; 12] = [const { [const { AtomicU64::new(0) }; 12] }; 12];

/// One critical-path span family per site (`lock.reg.<site>`), written only when an acquisition really waited.
static FAMS: [crate::critspan::Fam; 12] = [
    crate::critspan::Fam::prefixed("lock.reg.", "promoter"),
    crate::critspan::Fam::prefixed("lock.reg.", "finish"),
    crate::critspan::Fam::prefixed("lock.reg.", "fault"),
    crate::critspan::Fam::prefixed("lock.reg.", "keep_whole"),
    crate::critspan::Fam::prefixed("lock.reg.", "census"),
    crate::critspan::Fam::prefixed("lock.reg.", "remap"),
    crate::critspan::Fam::prefixed("lock.reg.", "backing_write"),
    crate::critspan::Fam::prefixed("lock.reg.", "exclude"),
    crate::critspan::Fam::prefixed("lock.reg.", "demote"),
    crate::critspan::Fam::prefixed("lock.reg.", "cause"),
    crate::critspan::Fam::prefixed("lock.reg.", "snapshot"),
    crate::critspan::Fam::prefixed("lock.reg.", "other"),
];

impl Stats {
    const fn new() -> Self {
        Self {
            waits: AtomicU64::new(0), wait_us: AtomicU64::new(0), wait_max_us: AtomicU64::new(0), wait_over_5ms: AtomicU64::new(0),
            scopes: crate::sharded::Sharded::new(), held_us: crate::sharded::Sharded::new(), held_max_us: AtomicU64::new(0), held_over_5ms: AtomicU64::new(0),
            ops: crate::sharded::Sharded::new(), op_us: crate::sharded::Sharded::new(), op_max_us: AtomicU64::new(0), op_over_20ms: AtomicU64::new(0),
            batches: AtomicU64::new(0), batch_us: AtomicU64::new(0), batch_max_us: AtomicU64::new(0), batch_over_20ms: AtomicU64::new(0),
        }
    }
}

#[cold]
fn init_stats_on(cell: &AtomicU8) -> bool {
    let v = std::env::var("VICTORY_VRAM_REG_STATS").map_or(true, |v| v.trim() != "0");
    cell.store(if v { 2 } else { 1 }, Relaxed);
    v
}

#[inline]
fn stats_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_stats_on(&ON),
    }
}

thread_local! {
    static BASE: Cell<Option<Site>> = const { Cell::new(None) };
    static SCOPED: Cell<Option<Site>> = const { Cell::new(None) };
}

#[cold]
fn init_site_of_thread() -> Site {
    let t = std::thread::current();
    let site = match t.name().unwrap_or("") {
        "vram-promote" => Site::Promoter,
        n if n.starts_with("vram-finish") => Site::Finish,
        n if n.starts_with("devmem-svc") => Site::Fault,
        "placement-census" => Site::Census,
        _ => Site::Other,
    };
    BASE.with(|b| b.set(Some(site)));
    site
}

#[inline]
fn site_of_thread() -> Site {
    match BASE.with(Cell::get) {
        Some(site) => site,
        None => init_site_of_thread(),
    }
}

/// The site `REG` acquisitions on this thread are charged to now.
#[inline]
pub(super) fn current() -> Site {
    if !stats_on() {
        return Site::Other;
    }
    SCOPED.with(Cell::get).unwrap_or_else(site_of_thread)
}

/// Tags the operation running on this thread until the guard drops (nested scopes keep the outer tag), and clocks it.
pub(super) struct Scope {
    prev: Option<Site>,
    own: Option<(Site, Option<Instant>)>,
}

/// Charges every `REG` acquisition of this thread to `site` until the returned guard drops. A thread that is already
/// the promoter, the finisher or a fault server keeps its own site (their threads are named for what they do).
#[inline]
pub(super) fn scope(site: Site) -> Scope {
    if !stats_on() {
        return Scope { prev: None, own: None };
    }
    SCOPED.with(|s| {
        let prev = s.get();
        if prev.is_some() || site_of_thread() != Site::Other {
            return Scope { prev, own: None };
        }
        s.set(Some(site));
        Scope { prev, own: Some((site, Some(Instant::now()))) }
    })
}

/// [`scope`] without the operation clock (no `Instant`, no shared counters on drop): for call sites that run
/// hundreds of thousands of times a run and only need their `REG` waits and holds named.
#[inline]
pub(super) fn tag(site: Site) -> Scope {
    if !stats_on() {
        return Scope { prev: None, own: None };
    }
    SCOPED.with(|s| {
        let prev = s.get();
        if prev.is_some() || site_of_thread() != Site::Other {
            return Scope { prev, own: None };
        }
        s.set(Some(site));
        Scope { prev, own: Some((site, None)) }
    })
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((site, t)) = self.own {
            SCOPED.with(|s| s.set(self.prev));
            let Some(t) = t else { return };
            let us = t.elapsed().as_micros() as u64;
            let st = &STATS[site as usize];
            st.ops.add(1);
            if us != 0 {
                st.op_us.add(us);
                if us > st.op_max_us.load(Relaxed) {
                    st.op_max_us.fetch_max(us, Relaxed);
                }
                if us > 20_000 {
                    st.op_over_20ms.fetch_add(1, Relaxed);
                }
            }
        }
    }
}

/// One `promote_batch` made by the current site, `us` long.
pub(super) fn note_batch(us: u64) {
    if !stats_on() {
        return;
    }
    let st = &STATS[current() as usize];
    st.batches.fetch_add(1, Relaxed);
    if us != 0 {
        st.batch_us.fetch_add(us, Relaxed);
        if us > st.batch_max_us.load(Relaxed) {
            st.batch_max_us.fetch_max(us, Relaxed);
        }
        if us > 20_000 {
            st.batch_over_20ms.fetch_add(1, Relaxed);
        }
    }
}

pub(super) type Registry = TileRegistry<std::sync::Arc<TileState>>;

/// `REG`: the registry in a mutex whose waits and holds are counted by site.
pub(super) struct RegLock(Mutex<Registry>);

pub(super) struct RegGuard<'a> {
    g: MutexGuard<'a, Registry>,
    site: Site,
    since: Option<Instant>,
}

impl Default for RegLock {
    fn default() -> Self {
        Self(Mutex::new(Registry::default()))
    }
}

impl RegLock {
    /// The process's `REG`: the one registry the lock-free filters mirror.
    pub(super) fn global() -> Self {
        let mut reg = Registry::default();
        if let Some(f) = super::remap_fast::filter::filters() {
            reg.attach_filters(f);
        }
        reg.attach_host_views(&super::hostview::VIEWS);
        Self(Mutex::new(reg))
    }

    pub(super) fn lock(&self) -> RegGuard<'_> {
        self.lock_counting_for(None, super::remap_fast::Inflight::All)
    }

    pub(super) fn lock_for(&self, inflight: super::remap_fast::Inflight) -> RegGuard<'_> {
        self.lock_counting_for(None, inflight)
    }

    /// [`Self::lock`], the wait also added to `extra` (the promoter's `reg_wait_us`).
    pub(super) fn lock_counting(&self, extra: Option<&AtomicU64>) -> RegGuard<'_> {
        self.lock_counting_for(extra, super::remap_fast::Inflight::All)
    }

    /// [`Self::lock_counting`] with an explicit [`super::remap_fast::Inflight`] scope.
    pub(super) fn lock_counting_for(
        &self,
        extra: Option<&AtomicU64>,
        inflight: super::remap_fast::Inflight,
    ) -> RegGuard<'_> {
        if !stats_on() {
            let t = extra.map(|_| Instant::now());
            let g = self.0.lock();
            super::remap_fast::begin_lock(inflight);
            if let (Some(t), Some(e)) = (t, extra) {
                e.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
            }
            return RegGuard { g, site: Site::Other, since: None };
        }
        let site = current();
        if let Some(g) = self.0.try_lock() {
            super::remap_fast::begin_lock(inflight);
            HOLDER.store(site as u8, Relaxed);
            return RegGuard { g, site, since: Some(Instant::now()) };
        }
        let holder = HOLDER.load(Relaxed);
        let _span = FAMS[site as usize].span();
        let t = Instant::now();
        #[cfg(test)]
        tests::wait_started();
        let g = self.0.lock();
        let us = t.elapsed().as_micros() as u64;
        super::remap_fast::begin_lock(inflight);
        HOLDER.store(site as u8, Relaxed);
        if us != 0 {
            if let Some(cell) = WAIT_ON[site as usize].get(holder as usize) {
                cell.fetch_add(us, Relaxed);
            }
        }
        let st = &STATS[site as usize];
        st.waits.fetch_add(1, Relaxed);
        if us != 0 {
            st.wait_us.fetch_add(us, Relaxed);
            if us > st.wait_max_us.load(Relaxed) {
                st.wait_max_us.fetch_max(us, Relaxed);
            }
            if us > 5_000 {
                st.wait_over_5ms.fetch_add(1, Relaxed);
            }
            if let Some(e) = extra {
                e.fetch_add(us, Relaxed);
            }
        }
        RegGuard { g, site, since: Some(Instant::now()) }
    }

    pub(super) fn try_lock(&self) -> Option<RegGuard<'_>> {
        let g = self.0.try_lock()?;
        if super::phase::adding_aliases() { return None; }
        super::remap_fast::begin_lock(super::remap_fast::Inflight::All);
        Some(if stats_on() {
            let site = current();
            HOLDER.store(site as u8, Relaxed);
            RegGuard { g, site, since: Some(Instant::now()) }
        } else {
            RegGuard { g, site: Site::Other, since: None }
        })
    }
}

impl std::ops::Deref for RegGuard<'_> {
    type Target = Registry;
    fn deref(&self) -> &Registry {
        &self.g
    }
}

impl std::ops::DerefMut for RegGuard<'_> {
    fn deref_mut(&mut self) -> &mut Registry {
        &mut self.g
    }
}

impl Drop for RegGuard<'_> {
    fn drop(&mut self) {
        super::remap_fast::end_lock(&mut self.g);
        let Some(t) = self.since else { return };
        // Before the mutex guard field drops: the next acquirer stores its own site after this.
        HOLDER.store(NO_HOLDER, Relaxed);
        let us = t.elapsed().as_micros() as u64;
        let st = &STATS[self.site as usize];
        st.scopes.add(1);
        if us != 0 {
            st.held_us.add(us);
            if us > st.held_max_us.load(Relaxed) {
                st.held_max_us.fetch_max(us, Relaxed);
            }
            if us > 5_000 {
                st.held_over_5ms.fetch_add(1, Relaxed);
            }
        }
    }
}

pub(crate) fn push(out: &mut Vec<(String, u64)>) {
    for &(site, name) in &SITES {
        let st = &STATS[site as usize];
        for (what, val) in [
            ("waits", st.waits.load(Relaxed)),
            ("wait_us", st.wait_us.load(Relaxed)),
            ("wait_max_us", st.wait_max_us.load(Relaxed)),
            ("wait_over_5ms", st.wait_over_5ms.load(Relaxed)),
            ("scopes", st.scopes.get()),
            ("held_us", st.held_us.get()),
            ("held_max_us", st.held_max_us.load(Relaxed)),
            ("held_over_5ms", st.held_over_5ms.load(Relaxed)),
            ("ops", st.ops.get()),
            ("op_us", st.op_us.get()),
            ("op_max_us", st.op_max_us.load(Relaxed)),
            ("op_over_20ms", st.op_over_20ms.load(Relaxed)),
            ("batches", st.batches.load(Relaxed)),
            ("batch_us", st.batch_us.load(Relaxed)),
            ("batch_max_us", st.batch_max_us.load(Relaxed)),
            ("batch_over_20ms", st.batch_over_20ms.load(Relaxed)),
        ] {
            out.push((format!("vram_tiles.reg.{name}.{what}"), val));
        }
        // Waits by the site that held the lock when the wait began (`vram_tiles.reg.<waiter>.on_<holder>_us`; only non-zero cells).
        for &(holder, holder_name) in &SITES {
            let us = WAIT_ON[site as usize][holder as usize].load(Relaxed);
            if us != 0 {
                out.push((format!("vram_tiles.reg.{name}.on_{holder_name}_us"), us));
            }
        }
    }
}

#[cfg(test)]
#[path = "vram_tiles_reglock_tests.rs"]
mod tests;
