//! VICTORY_TRACE_TABLE_BYTES=N samples buffer descriptors of exactly N bytes
//! on compute root flushes for VICTORY_PLACEMENT_KERNELS. This observes the
//! source table at record time, before any subsequent writes or GPU execution.
//!
//! With the shared counters on (`phys/vram_shadow/counters.rs`) it is also what lets a small range move into VRAM: every slot
//! stamped with the range's address, by a dispatch or a draw, is noted under its list's parameter slice and repaired when the list
//! is issued. A sample that cannot be kept (the trace or a slice is full, a stamp is cut) is told to `counters::lost`, which
//! puts off the moves it could concern; while a move is under way nothing is dropped (`counters::held`).
//! Counters `vram_shadow.trace.{pending,full,slice_full,cut,raw_root}`; `raw_root` = root pointers into a watched range, which are
//! in the slice and not in a table: their word in the slice is written again (`phys/vram_shadow/large_move.rs`).
use super::{trace_memo, which, with_list};
use crate::phys::vram_shadow::counters;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[path = "trace_tables.rs"]
mod trace_tables;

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
    // The words below are the stamps'.
    crate::list::stamp_late::settle(crate::list::stamp_late::Why::Trace);
    let w = which(compute);
    let Some((roots, mask, offset)) = with_list(id, |lists| {
        lists
            .get(&id)
            .map(|e| (super::collect_roots_masked(&e.roots[w], e.addr_mask[w]), e.table_mask[w], e.meta.offset(w)))
    }) else {
        return;
    };
    let slice = offset.map(super::carry::slice_at);
    // One snapshot for all slots: a range watched from now on asks for lists recorded later (`counters::LOOK_MS`).
    let watch = counters::watching();
    let resolve = if filter.watched && trace_memo::enabled() { trace_memo::resolve } else { trace_memo::look_up };
    let most = if filter.watched { watch.most() } else { filter.bytes };
    let by_table = filter.watched && trace_tables::enabled();
    for (root, base) in roots {
        if base < 0x10000 {
            continue;
        }
        if mask & (1u64 << root) == 0 {
            if filter.watched && watch.holds(base, 4) {
                RAW_ROOT.fetch_add(1, Relaxed);
                match slice {
                    Some(slice) => remember(slice, Sample { at: u64::from(root), host: base, len: 4, stamped: 0, record: [0; 3], root: true }),
                    None => counters::lost(Some((base, 4))),
                }
            }
            continue;
        }
        let Some(max) = crate::list::table_cache::max_slots_at(base) else {
            continue;
        };
        let count = crate::list::count_at(base);
        // A table of unknown length is stamped as far as it can be read.
        let known = if filter.watched { max } else { 128 };
        let slots = max.min(count.unwrap_or(known)).min(256);
        let marks = by_table.then(|| trace_tables::marks(base, slots, most, &watch));
        let every = if marks.is_some() { 0 } else { slots };
        for slot in marks.into_iter().flat_map(trace_tables::slots).chain(0..every) {
            let at = base + slot * 32;
            // SAFETY: max_slots_at limits the scan to complete readable slots.
            let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
            // A partial stamp cannot pass the size check in replace().
            let size = u64::from(words[3]);
            if !filter.trace && if filter.watched { size == 0 || size > most } else { size != filter.bytes } {
                continue;
            }
            let Some((host, len)) = resolve([words[0], words[1], words[2]]) else {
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
            if let Some(slice) = slice {
                remember(
                    slice,
                    Sample {
                        at,
                        host,
                        len,
                        stamped,
                        record: [words[0], words[1], words[2]],
                        root: false,
                    },
                );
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
    }
}

type Slice = (u32, u64);
#[derive(Clone, Copy)]
struct Sample {
    at: u64,
    host: u64,
    len: u64,
    stamped: u64,
    record: [u32; 3],
    /// A root pointer: `at` is its slot in the parameter slice.
    root: bool,
}

type Samples = rustc_hash::FxHashMap<Slice, Vec<Sample>>;
static PENDING: std::sync::LazyLock<parking_lot::Mutex<Samples>> =
    std::sync::LazyLock::new(Default::default);

/// Slices kept. Discarded lists never reach issue, so there is a limit; up to 19,616 slices wait for issue at once
/// (`xqueue.async_max_unissued_slices`, w314..w322).
const SLICES_MOST: usize = 32_768;
/// Samples kept of one slice.
const SAMPLES_MOST: usize = 256;

static FULL: AtomicU64 = AtomicU64::new(0);
static SLICE_FULL: AtomicU64 = AtomicU64::new(0);
static CUT: AtomicU64 = AtomicU64::new(0);
static RAW_ROOT: AtomicU64 = AtomicU64::new(0);

/// What [`add`] had to drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dropped {
    Nothing,
    /// Every sample so far.
    All,
    /// The one given.
    This,
}

/// `held`: a move is under way or just happened, so nothing may be dropped (it lasts seconds: the limits may be passed).
fn add(pending: &mut Samples, key: Slice, sample: Sample, held: bool) -> Dropped {
    let mut dropped = Dropped::Nothing;
    if !held && pending.len() >= SLICES_MOST && !pending.contains_key(&key) {
        pending.clear();
        dropped = Dropped::All;
    }
    let slots = pending.entry(key).or_default();
    if let Some(s) = slots.iter_mut().find(|s| (s.at, s.root) == (sample.at, sample.root)) {
        // Stamped again since: the GPU reads what the slot holds last.
        *s = sample;
    } else if held || slots.len() < SAMPLES_MOST {
        slots.push(sample);
    } else {
        dropped = Dropped::This;
    }
    dropped
}

fn remember(key: Slice, sample: Sample) {
    // `counters::begin` decides under this lock: a drop is either known to it or comes after it and does not happen.
    let mut pending = PENDING.lock();
    match add(&mut pending, key, sample, counters::held()) {
        Dropped::Nothing => {}
        Dropped::All => {
            FULL.fetch_add(1, Relaxed);
            counters::lost(None);
        }
        Dropped::This => {
            SLICE_FULL.fetch_add(1, Relaxed);
            counters::lost(Some((sample.host, sample.len)));
        }
    }
}

/// `f` with no sample added or dropped meanwhile.
pub(crate) fn locked<R>(f: impl FnOnce() -> R) -> R {
    let _pending = PENDING.lock();
    f()
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    let pending = PENDING.lock().len() as u64;
    let c = |v: &AtomicU64| v.load(Relaxed);
    for (n, v) in [("pending", pending), ("full", c(&FULL)), ("slice_full", c(&SLICE_FULL)), ("cut", c(&CUT)), ("raw_root", c(&RAW_ROOT))] {
        out.push((format!("vram_shadow.trace.{n}"), v));
    }
    for (n, v) in trace_tables::counts() {
        out.push((format!("vram_shadow.trace.{n}"), v));
    }
}

fn take(pending: &mut Samples, slices: &[Slice]) -> Vec<(Slice, Sample)> {
    slices
        .iter()
        .filter_map(|s| Some((*s, pending.remove(s)?)))
        .flat_map(|(at, all)| all.into_iter().map(move |s| (at, s)))
        .collect()
}

// Before taking the submit lock, after the lane's slot wait. A title table can
// have disappeared or changed identity while its list was waiting to issue.
// The guard goes once the submission is issued: a move under way waits for it (`phys/vram_shadow/seal.rs`).
// `args(start, end)`: the submission reads indirect arguments there, which the caller repairs next.
pub(crate) fn before_submit(slices: &[Slice], args: impl Fn(u64, u64) -> bool) -> crate::phys::vram_shadow::seal::Issuing {
    let Some(filter) = config() else { return crate::phys::vram_shadow::seal::enter(args) };
    let samples = take(&mut PENDING.lock(), slices);
    let (roots, samples): (Vec<_>, Vec<_>) = samples.into_iter().partition(|(_, s)| s.root);
    let samples: Vec<Sample> = samples.into_iter().map(|(_, s)| s).collect();
    let issuing = crate::phys::vram_shadow::seal::enter(|start, end| args(start, end) || samples.iter().chain(roots.iter().map(|(_, s)| s)).any(|s| start < s.host + s.len && s.host < end));
    repair_roots(&roots);
    for s in samples {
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

    #[test]
    fn issue_matches_lap_and_consumes_only_once() {
        let mut pending = Samples::default();
        pending.insert(
            (7, 3),
            vec![Sample {
                at: 1,
                host: 2,
                len: 4,
                stamped: 3,
                record: [0; 3],
                root: false,
            }],
        );
        assert!(take(&mut pending, &[(7, 4)]).is_empty());
        assert_eq!(take(&mut pending, &[(7, 3), (7, 3)]).len(), 1);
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
