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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Once, OnceLock};

use parking_lot::Mutex;

mod accumulates;
#[cfg(test)]
pub(crate) use accumulates::accumulates;
use accumulates::accumulates_cached;
mod book;
mod index;
mod draws;
mod quick;
mod walk;
mod walk_memo;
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
mod hook_bench;

pub(crate) use book::{Book, Bound, Extra};
pub(crate) use draws::{set_graphics, skip_draw};

/// Whether tainting is on (`VICTORY_TAINT_SKIP=0` is off).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(std::env::var_os("VICTORY_TAINT_SKIP").as_deref()))
}

fn switch(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_none_or(|v| v != "0")
}

/// A dispatch skipped by policy taints nothing, by default;
/// `VICTORY_TAINT_POLICY=taint` treats it like a pending compile (the old rule).
fn policy_free() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| free_switch(std::env::var("VICTORY_TAINT_POLICY").ok().as_deref()))
}

fn free_switch(v: Option<&str>) -> bool {
    v != Some("taint")
}

/// `VICTORY_TAINT_RAW=all`: root SRVs and CBVs are tainted like root UAVs (the old rule).
fn raw_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TAINT_RAW").is_ok_and(|v| v == "all"))
}

static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
fn book() -> &'static Mutex<Book> {
    BOOK.get_or_init(|| Mutex::new(if quick::enabled() { Book::default().with_quick(quick_summary()) } else { Book::default() }))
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
fn quick_answered() {
    thread_local!(static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
    let n = N.with(|n| {
        n.set(n.get() + 1);
        n.get()
    });
    if n >= 256 {
        N.with(|n| n.set(0));
        QUICK_ANSWERED.fetch_add(u64::from(n), Relaxed);
    }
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
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn say(n: u64) -> bool {
    n <= 8 || n.is_power_of_two()
}

/// `VICTORY_TAINT_LOG=all` (diagnostic): every cascaded skip is logged, not 8 and powers of two.
fn log_all() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| std::env::var("VICTORY_TAINT_LOG").is_ok_and(|v| v == "all"))
}

/// The compute pipeline `list` just bound, ready or why not.
pub(crate) fn set_pipeline(list: usize, hash: &str, container: &[u8], bound: Bound) {
    if !enabled() {
        return;
    }
    register();
    let rmw = bound == Bound::Ready && !rmw_clears() && accumulates_cached(hash, container);
    let mut b = book_lock();
    b.set_pipeline(list, hash, bound);
    if rmw {
        b.set_accumulating(list);
    }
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
    let mut b = book_lock();
    b.set_pipeline(list, Arc::clone(hash), bound);
    if rmw {
        b.set_accumulating(list);
    }
}

/// `VICTORY_TAINT_RMW_CLEARS=1`: a ready dispatch clears what it writes even when its program
/// only adds to it with atomics (the old rule).
fn rmw_clears() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TAINT_RMW_CLEARS").is_ok_and(|v| v == "1"))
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

/// Most bytes tainted behind a raw root address.
const RAW_SPAN: u64 = 16 << 20;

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
            let Some(view) = crate::descriptor::view(addr + i * 32) else { continue };
            any_view = true;
            match view {
                View::Unordered(res, counter, _) => {
                    for r in [res, counter] {
                        if let Some(b) = buffer_of(r) {
                            out.uav.push(b);
                            out.tables.push(b);
                        } else if r != 0 {
                            out.uav_other += 1;
                        }
                    }
                }
                View::Shader(res, _) => out.tables.extend(buffer_of(res)),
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
        RAW.fetch_add(1, Relaxed);
        ("raw", &r.raw)
    } else if args_producer() {
        WILD.fetch_add(1, Relaxed);
        ("frame-wide", &[])
    } else if !r.tables.is_empty() {
        TABLES.fetch_add(1, Relaxed);
        ("tables", &r.tables)
    } else {
        UNRESOLVED.fetch_add(1, Relaxed);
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
            match crate::descriptor::view_of_record(words) {
                Some(View::Unordered(res, counter, _)) => {
                    for r in [res, counter] {
                        if let Some(b) = buffer_of(r) {
                            out.push(b);
                        }
                    }
                }
                Some(View::Placed(true, res, d)) => {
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

/// A dispatch of `list` was recorded. Dropped (pipeline not ready): what it
/// writes is tainted. Ready: a tainted buffer it writes through a table UAV
/// is clean again.
pub(crate) fn on_dispatch(list: usize) {
    // The tables are walked once for all of this hook's questions (`VICTORY_VIEW_BATCH=0`: again each time).
    let mut tables = walk::Cache::new(list);
    on_dispatch_with(list, &mut tables);
    // The dispatch's hint asks the same question next (`dispatch_writes`): hand it the answer.
    walk::hand_off(list, tables);
}

fn on_dispatch_with(list: usize, tables: &mut walk::Cache) {
    if crate::phys::vram_tiles_wait::ledger_on() {
        let w = |v: &[(u64, u64)]| crate::phys::vram_tiles_wait::record_list(list, v);
        let (r, extra) = tables.both();
        w(&r.uav);
        w(&r.raw_full);
        w(&r.uav_placed);
        w(extra);
    }
    let shadows = crate::phys::vram_shadow::enabled();
    let tracking = crate::phys::vram_tiles::written::tracking();
    if tracking || shadows {
        let (r, extra) = tables.both();
        if shadows {
            // The exact extents of the buffers a dispatch writes (`VICTORY_VRAM_SHADOW`).
            for ranges in [&r.uav, &r.uav_placed, extra] {
                use crate::phys::vram_shadow::{note_ranges, scratch}; scratch::note(list, ranges); note_ranges(list, ranges);
            }
        }
        if tracking {
            let w = crate::phys::vram_tiles::written::note;
            let demoted = w(&r.uav) + w(&r.raw_full) + w(&r.uav_placed) + w(extra);
            if demoted != 0 {
                crate::list::roots::refresh_compute_roots(list as crate::object::This);
                tables.forget();
            }
        }
    }
    if !enabled() {
        return;
    }
    let frame = crate::frame::current();
    let (dropped, any, clears) = {
        let mut b = book_lock();
        (b.dropped_info(list), b.any(frame), b.clears(list))
    };
    let Some(d) = dropped else {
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
        return;
    };
    let r = tables.roots();
    let (label, policy) = (&*d.label, d.policy);
    let n = DROPPED.fetch_add(1, Relaxed) + 1;
    let free = policy.is_some() && policy_free();
    if policy.is_some() {
        POLICY_DROPPED.fetch_add(1, Relaxed);
    }
    let (how, ranges) = resolve(&r, || d.args_producer);
    let mut b = book_lock();
    b.count_dropped(&d);
    // What the old rules took on top: root inputs, and (when free) all of it.
    b.add_extra(frame, label, Extra::RootInputs, &r.raw_inputs);
    if free {
        b.add_extra(frame, label, Extra::Policy, ranges);
    } else if how == "frame-wide" {
        b.add_wild(frame, label);
    } else {
        b.add(frame, label, ranges);
    }
    RANGES.fetch_add(ranges.len() as u64, Relaxed);
    if say(n) {
        match policy {
            Some(why) => tracing::warn!(
                producer = label,
                why,
                how,
                tainted = !free,
                ranges = ?hex(ranges),
                inputs_not_tainted = ?hex(&r.raw_inputs),
                dropped = n,
                "taint: a compute dispatch was skipped by policy, not a pending compile"
            ),
            None => tracing::warn!(
                producer = label,
                how,
                ranges = ?hex(ranges),
                inputs_not_tainted = ?hex(&r.raw_inputs),
                dropped = n,
                "taint: a compute dispatch was dropped (pending compile), its writes are tainted for the frame"
            ),
        }
    }
    top_drops(&b);
}

/// Logs the most dropped producers every 30 s: what to compile first.
fn top_drops(b: &Book) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    thread_local!(static TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
    // The clock is read once per 64 drops (`VICTORY_TAINT_FAST`); a log 30 s apart does not need more.
    if index::enabled() && TICK.with(|t| { t.set(t.get().wrapping_add(1)); t.get() % 64 != 0 }) {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let due = NEXT.load(Relaxed);
    if now < due || NEXT.compare_exchange(due, now + 30, Relaxed, Relaxed).is_err() {
        return;
    }
    let lines: Vec<String> = b.top_drops(20).iter().map(|(k, v)| format!("{v} {k}")).collect();
    tracing::warn!(top = ?lines, "taint: the 20 most dropped compute pipelines (pending compile, or skipped by policy as marked)");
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


/// What a compute dispatch of `list` may write, for the clamp planner's hint
/// (`VICTORY_DISPATCH_BARRIERS=precise`): the buffers of its table UAVs and the import windows
/// of its root UAVs. `None` when nothing could be resolved (the caller says "unknown").
pub(crate) fn dispatch_writes(list: usize) -> Option<Vec<(u64, u64)>> {
    let r = walk::take_handoff(list).unwrap_or_else(|| roots(list));
    let mut out = r.uav;
    out.extend(r.raw_full);
    out.extend(r.uav_placed);
    (!out.is_empty() || r.uav_other > 0).then_some(out)
}

mod census;
pub(crate) use census::{written_and_read, written_and_read_after_hook};
