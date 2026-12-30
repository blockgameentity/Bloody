//! VICTORY_TRACE_TABLE_BYTES=N samples buffer descriptors of exactly N bytes
//! on compute root flushes for VICTORY_PLACEMENT_KERNELS. This observes the
//! source table at record time, before any subsequent writes or GPU execution.
//!
//! With the shared counters on (`phys/vram_shadow/counters.rs`) it is also what lets a small range move into VRAM: every slot
//! stamped with the range's address, by a dispatch or a draw, is noted under its list's parameter slice and repaired when the list
//! is issued. A sample that cannot be kept (the trace or a slice is full, a stamp is cut) is told to `counters::lost`, which
//! puts off the moves it could concern; while a move is under way nothing is dropped (`counters::held`).
//! Counters `vram_shadow.trace.{pending,full,slice_full,flushes,samples,cut,raw_root}` (`trace_pending.rs`); `raw_root` = root pointers into a watched range, which are
//! in the slice and not in a table: their word in the slice is written again (`phys/vram_shadow/large_move.rs`).
use super::{trace_memo, which, with_list};
use crate::phys::vram_shadow::counters;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[path = "trace_pending.rs"]
pub(super) mod trace_pending;
#[path = "trace_once.rs"]
mod trace_once;
#[path = "trace_tables.rs"]
mod trace_tables;

/// Whether a table is looked at once a recording (`VICTORY_TRACE_ONCE`).
pub(super) fn once() -> bool {
    trace_once::enabled()
}

#[cfg(test)]
pub(crate) fn once_enabled_for_test() -> bool {
    trace_once::enabled()
}

#[cfg(test)]
pub(crate) fn tables_enabled_for_test() -> bool {
    trace_tables::enabled()
}

use trace_pending::{PENDING, Sample, Slice, take};
pub(crate) use trace_pending::locked;

struct Filter {
    bytes: u64,
    kernels: Vec<String>,
    trace: bool,
    repair: bool,
    /// `VICTORY_REPAIR_SMALL_BYTES=watched`: any size, any program, only ranges `counters::Watch` holds, only while armed.
    watched: bool,
}

fn parse(get: impl Fn(&str) -> Option<String>) -> Option<Filter> {
    let repair = get("VICTORY_REPAIR_SMALL_STAMP").as_deref() == Some("1");
    let trace_bytes = get("VICTORY_TRACE_TABLE_BYTES");
    let trace = trace_bytes.is_some();
    let (size, names) = if trace {
        (trace_bytes?, get("VICTORY_PLACEMENT_KERNELS")?)
    } else if repair {
        (
            get("VICTORY_REPAIR_SMALL_BYTES")?,
            get("VICTORY_REPAIR_SMALL_KERNELS")?,
        )
    } else {
        return None;
    };
    let watched = !trace && size == "watched";
    let bytes = if watched { counters::LONGEST } else { u64::from(size.parse::<u32>().ok()?) };
    let kernels: Vec<_> = names
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    (bytes != 0 && !kernels.is_empty()).then_some(Filter {
        bytes,
        kernels,
        trace,
        repair,
        watched,
    })
}

#[cfg(test)]
pub(crate) fn parse_for_test(get: impl Fn(&str) -> Option<String>) -> Option<(u64, Vec<String>, bool, bool)> {
    parse(get).map(|f| (f.bytes, f.kernels, f.repair, f.trace))
}

/// Whether `filter` has work on this device: only a shadow moves a range, and unified memory has none. A trace asked for
/// by name runs anywhere.
fn useful(filter: &Filter, unified: bool) -> bool {
    filter.trace || !unified
}

fn config() -> Option<&'static Filter> {
    static FILTER: OnceLock<Option<Filter>> = OnceLock::new();
    FILTER
        .get_or_init(|| parse(|key| crate::phys::vram_shadow::raybin::var(key)))
        .as_ref()
        .filter(|f| useful(f, crate::devmem::unified_memory()))
}

pub(crate) fn enabled() -> bool {
    config().is_some()
}

/// Whether the trace notes every watched range: not with other sizes asked for, nor where tables are stamped after the flush.
pub(crate) fn covers() -> bool {
    config().is_some_and(|f| f.watched && f.repair) && !crate::list::stamp_defer::enabled()
}

pub(super) fn after_flush(id: usize, compute: bool, published: bool) {
    after_flush_with(id, compute, published, None);
}

pub(super) fn after_flush_with(
    id: usize,
    compute: bool,
    published: bool,
    snap: Option<super::ei_flush_fast::FlushSnapshot<'_>>,
) {
    let Some(filter) = config() else { return };
    let (hash, compiled) = if filter.watched {
        if !counters::armed() {
            return;
        }
        (String::new(), true)
    } else {
        if !compute {
            return;
        }
        let Some(found) = crate::indirect_audit::matching_compute(id, &filter.kernels, filter.trace) else { return };
        found
    };
    let lean = crate::list::dispatch_lean::enabled();
    let watch = (filter.watched && !filter.trace && lean).then(counters::watching);
    if watch.as_ref().is_some_and(|w| w.is_empty()) {
        return;
    }
    // The words below are the stamps'. With `once` they are waited for only where a table is looked at.
    let mut unsettled = filter.watched && once();
    if !unsettled {
        crate::list::stamp_late::settle(crate::list::stamp_late::Why::Trace);
    }
    let owned_roots;
    let (roots, mask, offset, recording): (&[(u32, u64)], u64, Option<u32>, u64) = match snap {
        Some(s) => (s.roots, s.mask, Some(s.offset), s.recording),
        None => {
            let w = which(compute);
            let Some((r, m, off, rec)) = with_list(id, |lists| {
                lists
                    .get(&id)
                    .map(|e| (super::collect_roots_masked(&e.roots[w], e.addr_mask[w]), e.table_mask[w], e.meta.offset(w), e.meta.history.recording()))
            }) else {
                return;
            };
            owned_roots = r;
            (&owned_roots, m, off, rec)
        }
    };
    let slice = offset.map(super::carry::slice_at);
    // One snapshot for all slots: a range watched from now on asks for lists recorded later (`counters::LOOK_MS`).
    let watch = watch.unwrap_or_else(counters::watching);
    let resolve = if filter.watched && trace_memo::enabled() { trace_memo::resolve } else { trace_memo::look_up };
    let most = if filter.watched { watch.most() } else { filter.bytes };
    // A sample needs a slice, and the list hands in those of its history.
    let once = (unsettled && slice.is_some()).then_some(recording);
    let by_table = filter.watched && once.is_none() && trace_tables::enabled();
    trace_pending::gather(slice, |new| {
        for &(root, base) in roots {
            if base < 0x10000 {
                continue;
            }
            if mask & (1u64 << root) == 0 {
                if filter.watched && watch.holds(base, 4) {
                    RAW_ROOT.fetch_add(1, Relaxed);
                    match slice {
                        Some(_) => new.push(Sample { at: u64::from(root), host: base, len: 4, stamped: 0, record: [0; 3], root: true }),
                        None => counters::lost(Some((base, 4))),
                    }
                }
                continue;
            }
            let look = match once {
                Some(recording) => match trace_once::due(id, recording, base, watch.names()) {
                    Some(look) => Some(look),
                    None => continue,
                },
                None => None,
            };
            if std::mem::take(&mut unsettled) {
                crate::list::stamp_late::settle(crate::list::stamp_late::Why::Trace);
            }
            let mut open = false;
            let Some(max) = crate::list::table_cache::max_slots_at(base) else {
                continue;
            };
            let count = crate::list::count_at(base);
            // A table of unknown length is stamped as far as it can be read.
            let known = if filter.watched { max } else { 128 };
            let slots = max.min(count.unwrap_or(known)).min(256);
            let marks = by_table.then(|| trace_tables::marks(base, slots, most, &watch));
            if marks.is_none()
                && !filter.trace
                && slots >= 16
                && (base as usize).is_multiple_of(4)
                && (victory_blood::root_args_v2::enabled()
                    || victory_blood::roots_flush_v2::enabled())
                && ((filter.watched && most <= u64::from(u32::MAX))
                    || (!filter.watched && filter.bytes <= u64::from(u32::MAX)))
            {
                let ra2 = victory_blood::root_args_v2::enabled();
                // SAFETY: `max_slots_at(base)` guarantees `slots * 32` readable bytes and 4 B aligned.
                let table = unsafe { std::slice::from_raw_parts(base as *const u32, (slots * 8) as usize) };
                let (cands, zero_tag) = if filter.watched && look.is_some() {
                    let (sm, zm, _, _) = if ra2 {
                        victory_blood::root_args_v2::desc_size_and_tag_mask(table, slots as usize, most as u32, VIEW_TAG)
                    } else {
                        victory_blood::roots_flush_v2::desc_size_and_tag_mask(table, slots as usize, most as u32, VIEW_TAG)
                    };
                    (sm, Some(zm))
                } else if filter.watched {
                    let (sm, _) = if ra2 {
                        victory_blood::root_args_v2::desc_size_mask(table, slots as usize, most as u32)
                    } else {
                        victory_blood::roots_flush_v2::desc_size_mask(table, slots as usize, most as u32)
                    };
                    (sm, None)
                } else {
                    let (em, _) = if ra2 {
                        victory_blood::root_args_v2::desc_exact_mask(table, slots as usize, filter.bytes as u32)
                    } else {
                        victory_blood::roots_flush_v2::desc_exact_mask(table, slots as usize, filter.bytes as u32)
                    };
                    (em, None)
                };
                let ctx = SlotCtx { filter, id, root, base, count, offset, published, compiled, hash: &hash, slice, watch: &watch, resolve };
                for slot in trace_tables::slots(cands) {
                    check_slot(&ctx, slot, new);
                }
                if let Some(zm) = zero_tag {
                    for slot in trace_tables::slots(zm) {
                        let w = (slot * 8) as usize;
                        if trace_once::open([table[w], table[w + 1], table[w + 2]], 0, |at, len| watch.holds(at, len)) {
                            open = true;
                            break;
                        }
                    }
                }
                if let Some(look) = look.filter(|_| !open) {
                    trace_once::done(look);
                }
                continue;
            }
            let every = if marks.is_some() { 0 } else { slots };
            for slot in marks.into_iter().flat_map(trace_tables::slots).chain(0..every) {
                let at = base + slot * 32;
                // SAFETY: max_slots_at limits the scan to complete readable slots.
                let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
                // A partial stamp cannot pass the size check in replace().
                let size = u64::from(words[3]);
                if !filter.trace && if filter.watched { size == 0 || size > most } else { size != filter.bytes } {
                    open |= look.is_some() && size == 0 && trace_once::open([words[0], words[1], words[2]], size, |at, len| watch.holds(at, len));
                    continue;
                }
                let Some((host, len)) = resolve([words[0], words[1], words[2]]) else {
                    open |= look.is_some() && trace_once::open([words[0], words[1], words[2]], size, |_, _| false);
                    continue;
                };
                let wanted = if filter.watched { watch.holds(host, len) } else { len == filter.bytes };
                if !wanted || host < 0x10000 {
                    continue;
                }
                // A large view cut by its import keeps the length it was stamped with.
                let len = if filter.watched && size < len && watch.holds_large(host, len) { size } else { len };
                if filter.watched && (len != size || slice.is_none()) {
                    // `repair` takes whole stamps only, and one without a slice is never looked up.
                    CUT.fetch_add(1, Relaxed);
                    counters::lost(Some((host, len)));
                    continue;
                }
                let stamped = u64::from(words[4]) | (u64::from(words[5]) << 32);
                if slice.is_some() {
                    new.push(Sample { at, host, len, stamped, record: [words[0], words[1], words[2]], root: false });
                }
                if !filter.trace {
                    continue;
                }
                let current = crate::resource::device_address_for(host, len);
                let shadow = crate::phys::vram_shadow::serves(host, len);
                tracing::info!(
                    "table-stamp|{hash}|frame={}|list={id:#x}|offset={offset:?}|published={published}|compiled={compiled}|root={root}|slot={slot}|count={count:?}|at={at:#x}|host={host:#x}+{len}|size={}|stamp={stamped:#x}|current={current:#x}|shadow={shadow}|match={}",
                    crate::frame::current(),
                    words[3],
                    stamped == current
                );
            }
            if let Some(look) = look.filter(|_| !open) {
                trace_once::done(look);
            }
        }
    });
}

pub(in crate::list::roots) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

struct SlotCtx<'a> {
    filter: &'a Filter,
    id: usize,
    root: u32,
    base: u64,
    count: Option<u64>,
    offset: Option<u32>,
    published: bool,
    compiled: bool,
    hash: &'a str,
    slice: Option<Slice>,
    watch: &'a counters::Watch,
    resolve: fn([u32; 3]) -> Option<(u64, u64)>,
}

fn check_slot(ctx: &SlotCtx<'_>, slot: u64, new: &mut Vec<Sample>) {
    let at = ctx.base + slot * 32;
    // SAFETY: max_slots_at limits the scan to complete readable slots.
    let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
    let size = u64::from(words[3]);
    let Some((host, len)) = (ctx.resolve)([words[0], words[1], words[2]]) else { return };
    let wanted = if ctx.filter.watched { ctx.watch.holds(host, len) } else { len == ctx.filter.bytes };
    if !wanted || host < 0x10000 {
        return;
    }
    let len = if ctx.filter.watched && size < len && ctx.watch.holds_large(host, len) { size } else { len };
    if ctx.filter.watched && (len != size || ctx.slice.is_none()) {
        CUT.fetch_add(1, Relaxed);
        counters::lost(Some((host, len)));
        return;
    }
    let stamped = u64::from(words[4]) | (u64::from(words[5]) << 32);
    if ctx.slice.is_some() {
        new.push(Sample { at, host, len, stamped, record: [words[0], words[1], words[2]], root: false });
    }
    if !ctx.filter.trace {
        return;
    }
    let current = crate::resource::device_address_for(host, len);
    let shadow = crate::phys::vram_shadow::serves(host, len);
    tracing::info!(
        "table-stamp|{}|frame={}|list={:#x}|offset={:?}|published={}|compiled={}|root={}|slot={slot}|count={:?}|at={at:#x}|host={host:#x}+{len}|size={}|stamp={stamped:#x}|current={current:#x}|shadow={shadow}|match={}",
        ctx.hash,
        crate::frame::current(),
        ctx.id,
        ctx.offset,
        ctx.published,
        ctx.compiled,
        ctx.root,
        ctx.count,
        words[3],
        stamped == current
    );
}

static CUT: AtomicU64 = AtomicU64::new(0);
static RAW_ROOT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in trace_pending::counts().into_iter().chain([("cut", CUT.load(Relaxed)), ("raw_root", RAW_ROOT.load(Relaxed))]) {
        out.push((format!("vram_shadow.trace.{n}"), v));
    }
    for (n, v) in trace_tables::counts().into_iter().chain(trace_once::counts()) {
        out.push((format!("vram_shadow.trace.{n}"), v));
    }
}

// Before taking the submit lock, after the lane's slot wait. A title table can
// have disappeared or changed identity while its list was waiting to issue.
// The guard goes once the submission is issued: a move under way waits for it (`phys/vram_shadow/seal.rs`).
// `args(start, end)`: the submission reads indirect arguments there, which the caller repairs next.
pub(crate) fn before_submit(slices: &[Slice], args: impl Fn(u64, u64) -> bool) -> crate::phys::vram_shadow::seal::Issuing {
    let Some(filter) = config() else { return crate::phys::vram_shadow::seal::enter(args) };
    let samples = take(&PENDING, slices);
    let (roots, samples): (Vec<_>, Vec<_>) = samples.into_iter().partition(|(_, s)| s.root);
    let samples: Vec<Sample> = samples.into_iter().map(|(_, s)| s).collect();
    let issuing = crate::phys::vram_shadow::seal::enter(|start, end| args(start, end) || samples.iter().chain(roots.iter().map(|(_, s)| s)).any(|s| start < s.host + s.len && s.host < end));
    repair_roots(&roots);
    for mut s in samples {
        // Avoid the cross-process read syscall on every steady-state bind.
        // A live small shadow must actually have moved since recording.
        if !filter.trace
            && !needs_check(
                s.stamped,
                crate::phys::vram_shadow::moved_device(s.host, s.len),
            )
        {
            continue;
        }
        let mut bytes = [0; 24];
        let stamp = crate::host_os::read_own_memory(s.at, &mut bytes)
            .then(|| decode(&bytes, s.record))
            .flatten();
        if filter.watched && once() && let Some(stamp) = stamp {
            // Another list's bind may have stamped the slot again since the one look.
            s.stamped = stamp;
        }
        let current = crate::resource::device_address_for(s.host, s.len);
        let shadow = crate::phys::vram_shadow::serves(s.host, s.len);
        let repaired = filter.repair
            && shadow
            && stamp == Some(s.stamped)
            && current != s.stamped
            && repair(s, current);
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if filter.watched && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 256 {
            continue;
        }
        tracing::info!(
            "table-issue|at={:#x}|host={:#x}+{}|recorded={:#x}|stamp={stamp:x?}|repaired={repaired}|current={current:#x}|shadow={shadow}|match={}",
            s.at,
            s.host,
            s.len,
            s.stamped,
            stamp == Some(current)
        );
    }
    issuing
}

/// Turns the root pointers whose range a live shadow serves to it. A slice of a list that is not issued yet is read by nobody.
fn repair_roots(roots: &[(Slice, Sample)]) {
    for (offset, word) in root_words(roots) {
        if victory_vulkan::table_mirror::patch_slice(offset, &[word]) {
            crate::phys::vram_shadow::large_move::note_root();
        }
    }
}

/// `(slice offset, (root slot, address))` of the words to write.
fn root_words(roots: &[(Slice, Sample)]) -> impl Iterator<Item = (u32, (u32, u64))> + '_ {
    roots.iter().filter_map(|&((idx, lap), s)| {
        // A slice of another lap is somebody else's.
        if victory_vulkan::slice_carry::lap_of(idx as usize) != lap {
            return None;
        }
        let to = crate::phys::vram_shadow::moved_device(s.host, s.len)?;
        Some((idx * victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES as u32, (s.at as u32, to)))
    })
}

fn needs_check(stamp: u64, device: Option<u64>) -> bool {
    device.is_some_and(|address| address != stamp)
}

fn decode(bytes: &[u8; 24], record: [u32; 3]) -> Option<u64> {
    for (chunk, expected) in bytes[..12].chunks_exact(4).zip(record) {
        if chunk != expected.to_ne_bytes() {
            return None;
        }
    }
    Some(u64::from_ne_bytes(bytes[16..].try_into().ok()?))
}

#[cfg(test)]
#[path = "stamp_trace_tests.rs"]
mod trace_tests;

#[cfg(test)]
#[path = "trace_bench.rs"]
pub(crate) mod trace_bench;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_repair_requires_explicit_filters_and_an_address_change() {
        let vars = [
            ("VICTORY_REPAIR_SMALL_STAMP", "1"),
            ("VICTORY_REPAIR_SMALL_BYTES", "480"),
            ("VICTORY_REPAIR_SMALL_KERNELS", "ABcd, 1234"),
        ];
        let decode = |mask: usize| {
            parse(|key| {
                vars.iter()
                    .enumerate()
                    .find(|(i, (k, _))| *k == key && (mask & (1 << i)) != 0)
                    .map(|(_, (_, v))| v.to_string())
            })
        };
        for mask in 0..7 {
            assert!(decode(mask).is_none());
        }
        let f = decode(7).unwrap();
        assert!(f.repair && !f.trace);
        assert_eq!(f.bytes, 480);
        assert_eq!(f.kernels, ["abcd", "1234"]);
        assert!(!needs_check(42, None));
        assert!(!needs_check(42, Some(42)));
        assert!(needs_check(42, Some(45)));
    }

    #[test]
    fn unified_memory_drops_the_repair_and_keeps_an_asked_for_trace() {
        let filter = |trace| Filter { bytes: 480, kernels: vec!["abcd".to_owned()], trace, repair: !trace, watched: false };
        assert!(useful(&filter(false), false) && useful(&filter(true), false), "a discrete card is as before");
        assert!(!useful(&filter(false), true));
        assert!(useful(&filter(true), true));
    }

    #[test]
    fn rejects_reused_slot_and_keeps_high_address_bits() {
        let mut bytes = [0; 24];
        bytes[16..].copy_from_slice(&0x1234_5678_9abc_def0u64.to_ne_bytes());
        assert_eq!(decode(&bytes, [0; 3]), Some(0x1234_5678_9abc_def0));
        assert_eq!(decode(&bytes, [0, 0, 1]), None);
    }
}

/// Experimental. A promotion between recording and issue can leave a complete
/// list pointing at the old import. Never patch a demotion or a partial view.
fn repair(s: Sample, current: u64) -> bool {
    if s.stamped == 0
        || current == 0
        || current == s.host
        || !s.at.is_multiple_of(8)
        || crate::list::table_mirror::at_publish()
        || crate::phys::vram_shadow::moved_device(s.host, s.len) != Some(current)
    {
        return false;
    }
    let Some(_pin) = crate::resource::device_address_pinned(s.at, 32) else {
        return false;
    };
    // SAFETY: the issued table must remain mapped through execution. The
    // slot is aligned, covered by the import, and was reread at issue.
    let slot = unsafe { &*(s.at as *const [std::sync::atomic::AtomicU64; 4]) };
    replace(slot, s, current)
}

fn replace(slot: &[std::sync::atomic::AtomicU64; 4], s: Sample, current: u64) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let [tag, index, generation] = s.record;
    let pair = |lo, hi| u64::from(lo) | (u64::from(hi) << 32);
    let Ok(size) = u32::try_from(s.len) else {
        return false;
    };
    if slot[0].load(Acquire) != pair(tag, index)
        || slot[1].load(Acquire) != pair(generation, size)
        || (slot[3].load(Acquire) >> 32) as u32 != crate::list::stamp::seal_of(index, generation)
    {
        return false;
    }
    slot[2]
        .compare_exchange(s.stamped, current, AcqRel, Acquire)
        .is_ok()
}

#[test]
fn repair_requires_the_original_record_full_size_seal_and_address() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let s = Sample {
        at: 0,
        host: 0,
        len: 480,
        stamped: 123,
        record: [1, 2, 3],
        root: false,
    };
    let slot = [
        1 | (2 << 32),
        3 | (480 << 32),
        123,
        u64::from(crate::list::stamp::seal_of(2, 3)) << 32,
    ]
    .map(AtomicU64::new);
    for (i, bit) in [(0, 1), (1, 1), (1, 1 << 32), (2, 1), (3, 1 << 32)] {
        slot[i].fetch_xor(bit, Relaxed);
        assert!(!replace(&slot, s, 456));
        slot[i].fetch_xor(bit, Relaxed);
    }
    assert!(replace(&slot, s, 456));
    assert_eq!(slot[2].load(Relaxed), 456);
    assert!(!replace(&slot, s, 789));
}
