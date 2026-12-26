//! Taint of dropped compute producers (`VICTORY_TAINT_SKIP=0` turns it off).
//!
//! A title compute pipeline that is still compiling on the async workers binds
//! as no pipeline, and its dispatches are dropped (`CommandBuffer::dispatch`).
//! What such a dispatch would have written stays what the title's reused
//! memory held: foreign words. When the dispatch was a producer of indirect
//! arguments (`meshlet_culling` init/cull kernels) the draw or dispatch that
//! reads them launches whatever those words say, and a record that slips under
//! the indirect clamp's caps is still far too much work (Xid 109).
//!
//! So a dropped dispatch *taints* what it writes, for the rest of the frame,
//! and an indirect call whose arguments or count word lie in a tainted range is
//! not recorded. A skipped indirect *dispatch* taints what it would have
//! written in turn. What a dispatch writes: the UAVs of its tables (whole
//! buffers), else its root UAVs (`Set*RootUnorderedAccessView`, up to
//! [`RAW_SPAN`] each); root SRVs and CBVs are inputs and are not tainted
//! (`VICTORY_TAINT_RAW=all` = the old rule, every root address). A ready
//! dispatch that writes a tainted buffer through a table UAV clears it, unless
//! its program updates memory with atomics ([`accumulates`]: an add onto a
//! counter the dropped reset never zeroed is still garbage;
//! `VICTORY_TAINT_RMW_CLEARS=1` = the old rule).
//!
//! A dispatch skipped by *policy* (`binary shaders off`: the BVH builder's
//! programs, `ray tracing off`, `VICTORY_SKIP_PIPELINES`) is no compile that
//! will finish: it taints nothing (`VICTORY_TAINT_POLICY=taint` = the old
//! rule; the indirect clamp, `VICTORY_INDIRECT_CLAMP`, still zeroes args over
//! the limits). G-buffer 0.18% (wcap-3, old rule) -> 91.11% / 90.24% (tp-1,
//! wcap-4), no Xid. What the old rules would have skipped on top is counted
//! (`taint.would_skip_*`) without skipping.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Once, OnceLock};

use parking_lot::Mutex;

mod accumulates;
#[cfg(test)]
pub(crate) use accumulates::accumulates;
use accumulates::accumulates_cached;
mod binds;
#[cfg(test)]
mod binds_tests;
mod book;
mod book_hash;
mod index;
mod draws;
mod drop_fast;
mod dropped;
pub(crate) mod dead;
mod notes;
mod quick;
mod walk;
pub(crate) use walk::VIEW_TAG;
mod walk_memo;
mod extra_memo;
#[cfg(test)]
mod walk_memo_tests;
#[cfg(test)]
mod quick_tests;
#[cfg(test)]
mod fast_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod walk_tests;
#[cfg(test)]
mod drop_fast_tests;
#[cfg(test)]
mod hook_bench;
#[cfg(test)]
mod chain_bench;
#[cfg(test)]
mod ch_tests;

pub(crate) use book::{Book, Bound, Extra};
pub(crate) use draws::{set_graphics, skip_draw};

/// Whether tainting is on (`VICTORY_TAINT_SKIP=0` is off).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = switch(std::env::var_os("VICTORY_TAINT_SKIP").as_deref());
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

fn switch(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_none_or(|v| v != "0")
}

/// A dispatch skipped by policy taints nothing, by default;
/// `VICTORY_TAINT_POLICY=taint` treats it like a pending compile (the old rule).
#[inline]
fn policy_free() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = free_switch(std::env::var("VICTORY_TAINT_POLICY").ok().as_deref());
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

fn free_switch(v: Option<&str>) -> bool {
    v != Some("taint")
}

/// `VICTORY_TAINT_RAW=all`: root SRVs and CBVs are tainted like root UAVs (the old rule).
#[inline]
fn raw_all() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var("VICTORY_TAINT_RAW").is_ok_and(|v| v == "all");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
fn book() -> &'static Mutex<Book> {
    BOOK.get_or_init(|| Mutex::new(global_book()))
}

/// An empty book over the global binds, with the global summary (`VICTORY_TAINT_QUICK`).
fn global_book() -> Book {
    let b = Book::default().with_binds(Arc::clone(binds::global()));
    if quick::enabled() { b.with_quick(quick_summary()) } else { b }
}

/// The lock-free summary of the global book's frame (`VICTORY_TAINT_QUICK`).
fn quick_summary() -> &'static quick::Quick {
    static Q: OnceLock<quick::Quick> = OnceLock::new();
    Q.get_or_init(quick::Quick::new)
}

static BOOK_STAT: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("taint_book");

/// The global book's lock, its waits counted (`lock.taint_book.*`, and a `lock.taint_book` span on the critical path).
fn book_lock() -> parking_lot::MutexGuard<'static, Book> {
    BOOK_STAT.lock(book())
}

static QUICK_ANSWERED: AtomicU64 = AtomicU64::new(0);

/// Counted in the thread, added to the shared cell every 256 answers.
#[inline]
fn quick_answered() {
    thread_local!(static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
    N.with(|c| {
        let n = c.get() + 1;
        if n >= 256 {
            c.set(0);
            QUICK_ANSWERED.fetch_add(u64::from(n), Relaxed);
        } else {
            c.set(n);
        }
    });
}

static DROPPED: AtomicU64 = AtomicU64::new(0);
static POLICY_DROPPED: AtomicU64 = AtomicU64::new(0);
static UNRESOLVED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static CASCADED: AtomicU64 = AtomicU64::new(0);
static RANGES: AtomicU64 = AtomicU64::new(0);
static RAW: AtomicU64 = AtomicU64::new(0);
static WILD: AtomicU64 = AtomicU64::new(0);
static WILD_SKIPPED: AtomicU64 = AtomicU64::new(0);
static TABLES: AtomicU64 = AtomicU64::new(0);
static CLEARED: AtomicU64 = AtomicU64::new(0);
static KEPT_RMW: AtomicU64 = AtomicU64::new(0);
static WOULD_INPUT: AtomicU64 = AtomicU64::new(0);
static WOULD_POLICY: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("taint.dead_dispatches".into(), dead::count()));
    for (name, v) in [
        ("taint.dropped_dispatches", &DROPPED),
        ("taint.dropped_by_policy", &POLICY_DROPPED),
        ("taint.unresolved", &UNRESOLVED),
        ("taint.skipped_indirect", &SKIPPED),
        ("taint.cascaded_dispatches", &CASCADED),
        ("taint.ranges", &RANGES),
        ("taint.resolved_raw", &RAW),
        ("taint.resolved_frame_wide", &WILD),
        ("taint.skipped_frame_wide", &WILD_SKIPPED),
        ("taint.resolved_tables", &TABLES),
        ("taint.cleared_by_ready_writes", &CLEARED),
        ("taint.kept_by_atomic_writes", &KEPT_RMW),
        ("taint.would_skip_root_inputs", &WOULD_INPUT),
        ("taint.would_skip_policy", &WOULD_POLICY),
        ("taint.quick_answered", &QUICK_ANSWERED),
        ("taint.extra_filtered", &index::FILTERED),
        ("taint.extra_scanned", &index::SCANNED),
        ("view_memo.hit", &crate::descriptor::batch_memo::HITS),
        ("view_memo.miss", &crate::descriptor::batch_memo::MISSES),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
    walk_memo::fields(out);
    extra_memo::fields(out);
    drop_fast::fields(out);
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn say(n: u64) -> bool {
    n <= 8 || n.is_power_of_two()
}

/// `VICTORY_TAINT_LOG=all` (diagnostic): every cascaded skip is logged, not 8 and powers of two.
#[inline]
fn log_all() -> bool {
    static ALL: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var("VICTORY_TAINT_LOG").is_ok_and(|v| v == "all");
        ALL.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ALL.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// The compute pipeline `list` just bound, ready or why not.
pub(crate) fn set_pipeline(list: usize, hash: &str, container: &[u8], bound: Bound) {
    if !enabled() {
        return;
    }
    register();
    let rmw = bound == Bound::Ready && !rmw_clears() && accumulates_cached(hash, container);
    binds::file(list, &Arc::<str>::from(hash), bound, rmw);
}

/// [`set_pipeline`] for a pipeline whose facts were read once (`pipeline::bind_facts`): the shared hash and
/// whether its program accumulates (`accumulates_cached`) come from them, so a bind allocates nothing and asks
/// no map. `VICTORY_BIND_FACTS=0` is the old call.
pub(crate) use accumulates::accumulates_of;

pub(crate) fn set_pipeline_facts(list: usize, hash: &Arc<str>, accumulates: impl FnOnce() -> bool, bound: Bound) {
    if !enabled() {
        return;
    }
    register();
    let rmw = bound == Bound::Ready && !rmw_clears() && accumulates();
    binds::file(list, hash, bound, rmw);
}

/// `VICTORY_TAINT_RMW_CLEARS=1`: a ready dispatch clears what it writes even when its program
/// only adds to it with atomics (the old rule).
#[inline]
fn rmw_clears() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var("VICTORY_TAINT_RMW_CLEARS").is_ok_and(|v| v == "1");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// What the current compute roots name, as (host address, bytes) ranges.
#[derive(Default)]
struct Roots {
    /// UAV views in descriptor tables (exact).
    uav: Vec<(u64, u64)>,
    /// Root UAVs that are an address inside a mirrored title buffer (extent
    /// capped at [`RAW_SPAN`], the buffer's own size is not known here).
    raw: Vec<(u64, u64)>,
    /// Root SRVs and CBVs, the same way: inputs, not written.
    raw_inputs: Vec<(u64, u64)>,
    /// The root UAVs of `raw`, to the end of their import (not capped at [`RAW_SPAN`]).
    raw_full: Vec<(u64, u64)>,
    /// Placed (resource-less) buffer UAVs of the tables, whole resource: only the clamp planner's
    /// hint uses them (taint's own rules never did; adding them there would change what it skips).
    uav_placed: Vec<(u64, u64)>,
    /// UAV views whose resource is not a buffer (a texture holds no indirect record) or is gone.
    uav_other: usize,
    /// Every buffer any table view names (SRV, UAV, CBV): the conservative set.
    tables: Vec<(u64, u64)>,
}

impl Roots {
    /// Empties every list, keeping their capacity.
    fn clear(&mut self) {
        self.uav.clear();
        self.raw.clear();
        self.raw_inputs.clear();
        self.raw_full.clear();
        self.uav_placed.clear();
        self.uav_other = 0;
        self.tables.clear();
    }
}

/// Most bytes tainted behind a raw root address.
pub(crate) const RAW_SPAN: u64 = 16 << 20;

/// The caller keeps `r` alive (`descriptor::live`).
fn buffer_of(r: usize) -> Option<(u64, u64)> {
    (r != 0).then(|| crate::resource::buffer_bytes(r as _)).flatten().map(|(d, s)| (d as u64, s))
}

fn roots(list: usize) -> Roots {
    roots_of(list, true)
}

/// [`roots`] of the compute (`true`) or graphics root signature.
fn roots_of(list: usize, compute: bool) -> Roots {
    if crate::descriptor::batch::enabled() {
        walk::roots_of(list, compute)
    } else {
        roots_of_each(list, compute)
    }
}

fn roots_of_each(list: usize, compute: bool) -> Roots {
    use crate::descriptor::View;
    let mut out = Roots::default();
    for (slot, addr) in crate::list::roots::parameters_in(list as crate::object::This, compute) {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut any_view = false;
        for i in 0..(end.saturating_sub(addr) / 32).min(16) {
            let Some((view, bufs)) = crate::descriptor::live::view_and_buffers(addr + i * 32) else { continue };
            any_view = true;
            match view {
                View::Unordered(res, counter, _) => {
                    for (r, buf) in [res, counter].into_iter().zip(bufs) {
                        if let Some(b) = buf {
                            out.uav.push(b);
                            out.tables.push(b);
                        } else if r != 0 {
                            out.uav_other += 1;
                        }
                    }
                }
                View::Shader(..) => out.tables.extend(bufs[0]),
                View::Constant(buf, size) if buf >= 0x10000 => out.tables.push((buf, u64::from(size))),
                View::Placed(true, res, d) => {
                    let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                    if res[0] == 1 && base >= 0x10000 {
                        out.uav_placed.push((base, (u64::from(res[4]) | u64::from(res[5]) << 32).max(1)));
                    } else {
                        out.uav_other += 1;
                    }
                }
                _ => {}
            }
        }
        if !any_view && let Some((_, _, room)) = crate::resource::device_span(addr) {
            let span = (addr, room.min(RAW_SPAN));
            if raw_all() || crate::list::root_kinds::is_uav(compute, slot) {
                out.raw.push(span);
                out.raw_full.push((addr, room));
            } else {
                out.raw_inputs.push(span);
            }
        }
    }
    out
}

/// How a dropped dispatch's writes are found, in order: its table UAVs
/// (exact); root UAVs; for an args-producing kernel with neither (heap-indexed
/// UAVs, which the CPU cannot resolve) every indirect mesh/dispatch of the
/// frame; every buffer in its tables; else counted as unresolved.
fn resolve<'a>(r: &'a Roots, args_producer: impl FnOnce() -> bool) -> (&'static str, &'a [(u64, u64)]) {
    if !r.uav.is_empty() {
        ("uav", &r.uav)
    } else if !r.raw.is_empty() {
        drop_fast::bump(drop_fast::Tally::Raw, 1);
        ("raw", &r.raw)
    } else if args_producer() {
        drop_fast::bump(drop_fast::Tally::Wild, 1);
        ("frame-wide", &[])
    } else if !r.tables.is_empty() {
        drop_fast::bump(drop_fast::Tally::Tables, 1);
        ("tables", &r.tables)
    } else {
        drop_fast::bump(drop_fast::Tally::Unresolved, 1);
        ("unresolved", &[])
    }
}

fn hex(ranges: &[(u64, u64)]) -> Vec<String> {
    ranges.iter().take(8).map(|(s, l)| format!("{s:#x}+{l:#x}")).collect()
}

/// Scans compute root descriptor tables past `roots_of`'s 16-slot taint cap (up to 256 slots,
/// e.g. `CS_PedStandardSkinning_*` UAVs at slots 24-25) so `vram_tiles::written` demotes them.
fn extra_compute_uavs(list: usize) -> Vec<(u64, u64)> {
    if crate::descriptor::batch::enabled() {
        walk::extra_compute_uavs(list)
    } else {
        extra_compute_uavs_each(list)
    }
}

fn extra_compute_uavs_each(list: usize) -> Vec<(u64, u64)> {
    use crate::descriptor::View;
    let mut out = Vec::new();
    for (_, addr) in crate::list::roots::parameters_in(list as crate::object::This, true) {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut max_slots = (end.saturating_sub(addr) / 32).min(256);
        if let Some(n) = crate::list::count_at(addr) {
            max_slots = max_slots.min(n);
        }
        if max_slots <= 16 {
            continue;
        }
        // Only walk past slot 16 if the head looks like a descriptor table.
        let is_table = (0..4).any(|i| crate::descriptor::record_at(addr + i * 32).is_some());
        if !is_table {
            continue;
        }
        for i in 16..max_slots {
            let slot_addr = addr + i * 32;
            // SAFETY: `slot_addr..slot_addr + 32` is readable (`readable_end`).
            let words = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
            if words[0] != 0x4549_5676 {
                if words == [0; 3] {
                    continue;
                }
                break;
            }
            match crate::descriptor::live::view_and_buffers_of_record(words) {
                Some((View::Unordered(..), bufs)) => out.extend(bufs.into_iter().flatten()),
                Some((View::Placed(true, res, d), _)) => {
                    let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                    if res[0] == 1 && base >= 0x10000 {
                        out.push((base, (u64::from(res[4]) | u64::from(res[5]) << 32).max(1)));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// The table walk of a dispatch hook on `list`, and nothing else of the hook.
#[cfg(test)]
pub(crate) fn test_walk(list: usize) {
    walk::Cache::new(list).both();
}

/// A dispatch of `list` was recorded. Dropped (pipeline not ready): what it
/// writes is tainted. Ready: a tainted buffer it writes through a table UAV
/// is clean again.
pub(crate) fn on_dispatch(list: usize) {
    // The tables are walked once for all of this hook's questions (`VICTORY_VIEW_BATCH=0`: again each time).
    let mut tables = walk::Cache::new(list);
    on_dispatch_with(list, &mut tables);
    // The dispatch's hint asks the same question next (`dispatch_writes`): hand it the answer.
    walk::hand_off(list, tables);
    crate::compute_phase::mark(crate::compute_phase::Phase::Handoff);
}

fn on_dispatch_with(list: usize, tables: &mut walk::Cache) {
    use crate::compute_phase::{Phase as P, mark};
    notes::run(list, tables);
    if !enabled() {
        return;
    }
    let frame = crate::frame::current();
    // Lock-free steady state: a ready pipeline on a frame with no tainted ranges, or a cached policy-dropped
    // pipeline whose drop counts into a sharded counter, needs no book lock (`VICTORY_TAINT_QUICK=0` = lock).
    if quick::enabled() {
        let q = quick_summary();
        if !q.any(frame) && q.is_ready(list) {
            quick_answered();
            mark(P::Book);
            mark(P::Clear);
            return;
        }
        if drop_fast::on(drop_fast::MERGE)
            && crate::compute_hooks::BOOK_LEAN.on()
            && let Some(pf) = q.policy_of(list)
            && pf.loaded == victory_shaders::names::loaded()
        {
            q.inc_policy_drop(pf.counter_idx);
            quick_answered();
            mark(P::Book);
            let found = dropped::Found::lean(book::DropFacts {
                args_producer: pf.args_producer,
                policy: Some(pf.policy),
            });
            dropped::note(list, tables, found, frame);
            mark(P::Dropped);
            return;
        }
    }
    let (dropped, any, clears) = {
        let mut b = book_lock();
        // One lock for the lookup and the count, and no `Arc` clone (`VICTORY_TAINT_DROP_FAST`): a policy drop took the book twice.
        let found = match drop_fast::on(drop_fast::MERGE).then(|| b.drop_facts(list)).flatten() {
            Some(facts) => facts.map(dropped::Found::lean),
            None => b.dropped_info(list).map(dropped::Found::full),
        };
        // A dropped dispatch reads neither: its notes roll the book themselves (`VICTORY_CH_BOOK_LEAN=0` asks anyway).
        if found.is_some() && crate::compute_hooks::BOOK_LEAN.on() { (found, false, false) } else { (found, b.any(frame), b.clears(list)) }
    };
    mark(P::Book);
    let Some(found) = dropped else {
        if any {
            let uav = &tables.roots().uav;
            if uav.is_empty() {
                // Nothing written through a table: nothing to clear.
            } else if clears {
                CLEARED.fetch_add(book_lock().clear(frame, &uav), Relaxed);
            } else if book_lock().hit(frame, &uav).is_some() {
                let n = KEPT_RMW.fetch_add(1, Relaxed) + 1;
                if say(n) {
                    tracing::warn!(
                        writer = book_lock().bound_name(list).unwrap_or_default(),
                        ranges = ?hex(&uav),
                        kept = n,
                        "taint: a ready dispatch adds to a tainted buffer with atomics; it stays tainted"
                    );
                }
            }
        }
        mark(P::Clear);
        return;
    };
    dropped::note(list, tables, found, frame);
    mark(P::Dropped);
}

fn indirect_spans(
    address: u64,
    stride: u32,
    max: u32,
    counter: Option<u64>,
) -> ([(u64, u64); 2], usize) {
    let bytes = u64::from(stride) * u64::from(max.max(1));
    match counter {
        Some(c) => ([(address, bytes), (c, 4)], 2),
        None => ([(address, bytes), (0, 0)], 1),
    }
}

/// An indirect call of `kind` (0 draw, 1 indexed, 2/105 dispatch, 10 mesh)
/// reads `stride * max` bytes at `address` and a count word at `counter`.
/// Returns `true` when it must not be recorded.
pub(crate) fn skip_indirect(
    list: usize,
    kind: u32,
    address: u64,
    stride: u32,
    max: u32,
    counter: Option<u64>,
) -> bool {
    if !enabled() {
        return false;
    }
    let frame = crate::frame::current();
    let (span_buf, span_len) = indirect_spans(address, stride, max, counter);
    let spans = &span_buf[..span_len];
    // Nothing of this frame near these spans: the book would answer `None` three times, under its lock (`VICTORY_TAINT_QUICK=0` = ask it).
    if quick::enabled() && quick_summary().nothing(frame, kind, spans) {
        quick_answered();
        return false;
    }
    let (hit, wild) = {
        let mut b = book_lock();
        match b.hit(frame, spans) {
            Some(h) => (h, false),
            None => match b.wild_hit(frame, kind) {
                Some(p) => (book::Hit { producer: p, start: 0, end: 0 }, true),
                None => {
                    match b.extra_hit(frame, spans) {
                        Some(Extra::RootInputs) => WOULD_INPUT.fetch_add(1, Relaxed),
                        Some(Extra::Policy) => WOULD_POLICY.fetch_add(1, Relaxed),
                        None => 0,
                    };
                    return false;
                }
            },
        }
    };
    let n = SKIPPED.fetch_add(1, Relaxed) + 1;
    if wild {
        WILD_SKIPPED.fetch_add(1, Relaxed);
    }
    if say(n) {
        tracing::warn!(
            producer = hit.producer,
            kind,
            wild,
            address = format_args!("{address:#x}"),
            tainted = format_args!("{:#x}..{:#x}", hit.start, hit.end),
            max,
            skipped = n,
            "taint: an indirect call reads arguments a dropped dispatch should have written; skipped"
        );
    }
    if kind == 2 || kind == 105 {
        let r = roots(list);
        let label = format!("{} (via skipped dispatch)", hit.producer);
        let own = book_lock().bound_name(list);
        let (how, ranges) = resolve(&r, || crate::pipeline::compute::args_producer(Some(own.as_deref().unwrap_or(""))));
        let c = CASCADED.fetch_add(1, Relaxed) + 1;
        if say(c) || log_all() {
            tracing::warn!(
                skipped_dispatch = own.as_deref().unwrap_or("?"),
                producer = hit.producer,
                how,
                cascaded = c,
                "taint: an indirect dispatch was skipped (its arguments are tainted); what it writes is tainted in turn"
            );
        }
        let mut b = book_lock();
        b.add_extra(frame, &label, Extra::RootInputs, &r.raw_inputs);
        if how == "frame-wide" {
            b.add_wild(frame, &label);
        } else {
            b.add(frame, &label, ranges);
        }
    }
    true
}


/// Runs `f` on what a compute dispatch of `list` may write, for the clamp planner's hint
/// (`VICTORY_DISPATCH_BARRIERS=precise`): the buffers of its table UAVs and the import windows
/// of its root UAVs. Passes `None` when nothing could be resolved (the caller says "unknown").
///
/// Borrows the pooled walk buffer instead of stealing `r.uav` so its capacity stays warm in
/// `walk::POOL`, and gathers mixed ranges on the stack up to 16 entries.
pub(crate) fn with_dispatch_writes<R>(list: usize, f: impl FnOnce(Option<&[(u64, u64)]>) -> R) -> R {
    let r = walk::take_handoff_box(list).unwrap_or_else(|| Box::new(roots(list)));
    let total = r.uav.len() + r.raw_full.len() + r.uav_placed.len();
    let other = r.uav_other;
    let out = if total == 0 {
        f((other > 0).then_some(&[][..]))
    } else if r.raw_full.is_empty() && r.uav_placed.is_empty() {
        f(Some(r.uav.as_slice()))
    } else {
        let mut buf: smallvec::SmallVec<[(u64, u64); 16]> = smallvec::SmallVec::with_capacity(total);
        buf.extend_from_slice(&r.uav);
        buf.extend_from_slice(&r.raw_full);
        buf.extend_from_slice(&r.uav_placed);
        f(Some(buf.as_slice()))
    };
    walk::pool_give_box(r);
    out
}

/// Drops the walk `on_dispatch` left for the hint of `list`, for a hint that answered without it: a later
/// dispatch that hands nothing over would be answered with these tables. Walks nothing.
pub(crate) fn discard_handoff(list: usize) {
    if let Some(r) = walk::take_handoff_box(list) {
        walk::pool_give_box(r);
    }
}

/// What a compute dispatch of `list` may write, for the clamp planner's hint
/// (`VICTORY_DISPATCH_BARRIERS=precise`): the buffers of its table UAVs and the import windows
/// of its root UAVs. `None` when nothing could be resolved (the caller says "unknown").
#[cfg(test)]
pub(crate) fn dispatch_writes(list: usize) -> Option<Vec<(u64, u64)>> {
    with_dispatch_writes(list, |r| r.map(|s| s.to_vec()))
}

mod census;
pub(crate) use census::{policy_skipped, with_written_and_read_after_hook, written_and_read, written_and_read_after_hook};
