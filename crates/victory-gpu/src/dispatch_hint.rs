//! What a compute dispatch may write and where an indirect one's record is, for the clamp planner
//! (`VICTORY_DISPATCH_BARRIERS=precise`, `victory_vulkan::indirect_clamp::precise`).
//!
//! The stream crate sees no addresses; here they exist. Right before a `Dispatch` /
//! `DispatchIndirect` the recorder pushes a `Command::DispatchHint` holding
//!
//! * the dispatch's write set: the buffers of the UAVs in its root tables (placed buffer UAVs
//!   included) and the import windows of its root UAVs (`taint::dispatch_writes`), or *unknown*
//!   when the program has a UAV given as a root address the scan did not resolve;
//! * for a program that takes a UAV from the resource heap (or past the 16 views the table scan
//!   reads) and has no root-address UAV: `WriteSet::Heap`, those ranges plus "whatever a UAV
//!   descriptor names" ([`crate::uav_memory`]); such a dispatch conflicts only with a record that
//!   lies in memory some UAV descriptor names (`DispatchHint::args_in_uav`);
//! * for an indirect dispatch, the address of its record.
//!
//! Nothing is recorded unless the mode is `precise` (no cost for the other modes).
//! `VICTORY_PRECISE_HEAP=unknown` also makes every program whose root signature has a resource
//! heap parameter a heap program (paranoid setting); `VICTORY_PRECISE_BOUND=0` makes heap
//! programs unknown again (the first `precise`).
//! `VICTORY_PRECISE_DEEP=1` (off) names the exact writes of a program whose UAVs all sit at fixed table
//! slots, some past those 16 views ([`deep`]); `=2` also when no fill told a table's length.

use std::sync::Arc;
use std::sync::{LazyLock, Once, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_vulkan::indirect_clamp::precise::{DispatchHint, Range, WriteSet};
use victory_vulkan::stream::Command;

use crate::sharded::Sharded;

pub(crate) mod deep;

/// What the program does with UAVs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Writes nothing the CPU can name: no UAV at all.
    None,
    /// Every UAV comes through a root table or a root address.
    Roots,
    /// A UAV comes from the resource heap or from far into a table.
    Heap,
    /// Every UAV sits at one of these fixed table slots, some past the scan (`VICTORY_PRECISE_DEEP`, [`deep`]).
    Deep(&'static deep::Proof),
}

/// A program's class, and whether it has a UAV that is not a descriptor-table / heap entry (a root
/// address, which no descriptor bounds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Info {
    pub class: Class,
    pub root_uav: bool,
}

/// A table slot at or past this index is not looked at by the root scan.
const SCAN_VIEWS: u32 = 16;

/// Whether hints are recorded for the clamp planner (the mode is `precise` and the clamp is on).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = victory_vulkan::indirect_clamp::enabled()
                && victory_vulkan::indirect_clamp::barriers() == victory_vulkan::indirect_clamp::Barriers::Precise;
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

const HINT_ENABLED: u8 = 1;
const HINT_RANGES: u8 = 2;
const HINT_INIT: u8 = 4;
const HINT_DISJOINT_ELIDE: u8 = 8;
const HINT_DISJOINT_V2: u8 = 16;

/// Cached bitmask of [`enabled`], `barrier_ranges::mode() != Off`, and `disjoint` flags.
#[inline]
fn hint_mode() -> u8 {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let m = MODE.load(std::sync::atomic::Ordering::Relaxed);
    if m != 0 { return m; }
    init_hint_mode(&MODE)
}

#[cold]
fn init_hint_mode(cell: &std::sync::atomic::AtomicU8) -> u8 {
    let mut m = HINT_INIT;
    if enabled() { m |= HINT_ENABLED; }
    let elide = victory_vulkan::barrier_ranges::disjoint_elide_enabled();
    let v2 = victory_vulkan::barrier_ranges::disjoint_v2_enabled();
    if elide { m |= HINT_DISJOINT_ELIDE; }
    if v2 { m |= HINT_DISJOINT_V2; }
    if victory_vulkan::barrier_ranges::active_mode() != victory_vulkan::barrier_ranges::Mode::Off || elide { m |= HINT_RANGES; }
    cell.store(m, std::sync::atomic::Ordering::Relaxed);
    m
}

static EMPTY_RANGES: LazyLock<Arc<[Range]>> = LazyLock::new(|| Arc::<[Range]>::from(&[][..]));

#[inline]
fn arc_ranges(ranges: &[Range]) -> Arc<[Range]> {
    if ranges.is_empty() {
        Arc::clone(&EMPTY_RANGES)
    } else {
        Arc::from(ranges)
    }
}

fn heap_unknown() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PRECISE_HEAP").is_ok_and(|v| v == "unknown"))
}

/// `VICTORY_PRECISE_BOUND=0`: a heap program's write set is unknown (no UAV-memory bound).
fn bound_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PRECISE_BOUND").is_ok_and(|v| v != "0") || std::env::var_os("VICTORY_PRECISE_BOUND").is_none())
}

/// A compute container's class (`Class::Heap` / `root_uav: true` if unparsable).
pub(crate) fn classify(container: &[u8]) -> Info {
    use victory_shader::native::{ResourceType, RootType};
    let all = Info { class: Class::Heap, root_uav: true };
    let Ok(c) = victory_shader::Container::parse(container) else { return all };
    let Some(part) = c.part(victory_shader::FourCC::DXIL) else { return all };
    let Ok(programs) = victory_shader::native::native_programs(part.data) else { return all };
    let Some(p) = programs.iter().find(|p| p.stage == victory_shader::native::HwStage::Cs) else { return all };
    let root_uav = p.used.iter().filter(|u| u.kind == ResourceType::Uav)
        .any(|u| !matches!(u.root, RootType::Table | RootType::ResourceHeap));
    if heap_unknown() && p.layout.iter().any(|l| l.root == RootType::ResourceHeap) {
        return Info { class: Class::Heap, root_uav };
    }
    let mut any = false;
    for u in p.used.iter().filter(|u| u.kind == ResourceType::Uav) {
        any = true;
        let reachable = match u.root {
            RootType::Descriptor => true,
            RootType::Table => u.table_offset_dwords / 8 < SCAN_VIEWS,
            _ => false,
        };
        if !reachable { return Info { class: deep::class(p), root_uav }; }
    }
    Info { class: if any { Class::Roots } else { Class::None }, root_uav }
}

const BOUND_SHARDS: usize = 64;

#[repr(align(128))]
struct BoundShard {
    map: Mutex<Option<FxHashMap<usize, Bound>>>,
    version: std::sync::atomic::AtomicU64,
}

impl BoundShard {
    const fn new() -> Self {
        Self { map: Mutex::new(None), version: std::sync::atomic::AtomicU64::new(0) }
    }
}

static CLASSES: Mutex<Option<FxHashMap<String, Info>>> = Mutex::new(None);
static BOUND: [BoundShard; BOUND_SHARDS] = [const { BoundShard::new() }; BOUND_SHARDS];
type BoundTlsEntry = (usize, u64, Info, crate::dispatch_access::Prog);
const EMPTY_BOUND_TLS: BoundTlsEntry = (0, u64::MAX, Info { class: Class::Heap, root_uav: true }, crate::dispatch_access::Prog::UNRESOLVABLE);

thread_local! {
    static BOUND_TLS: std::cell::Cell<[BoundTlsEntry; 16]> = const { std::cell::Cell::new([EMPTY_BOUND_TLS; 16]) };
}
/// Per program hash: `[heap_bounded, heap_unknown, unresolved_bounded, unresolved_unknown]`.
type ByHash = FxHashMap<Arc<str>, [u64; 4]>;

#[repr(align(128))]
struct HashShard(Mutex<Option<ByHash>>);

/// One map a recording thread (by [`Sharded::shard_index`]), summed for the report: one map for all took 1,189 ns a
/// call on five threads against 54 on one.
static BY_HASH: [HashShard; Sharded::SHARDS] = [const { HashShard(Mutex::new(None)) }; Sharded::SHARDS];
static UNKNOWN_HASH: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from("?"));

#[inline]
fn bound_slot(list: usize) -> &'static BoundShard {
    &BOUND[((list as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize]
}

#[inline]
fn bound_shard(list: usize) -> &'static Mutex<Option<FxHashMap<usize, Bound>>> {
    &bound_slot(list).map
}

#[inline]
fn cached_bound(list: usize) -> (Info, crate::dispatch_access::Prog) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let shard = bound_slot(list);
    let idx = (((list as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 60) as usize;
    let ver = shard.version.load(Acquire);
    let mut cache = BOUND_TLS.get();
    let e = cache[idx];
    if e.0 == list && e.1 == ver && list != 0 { return (e.2, e.3); }
    let guard = shard.map.lock();
    let ver = shard.version.load(Relaxed);
    let val = guard.as_ref().and_then(|m| m.get(&list).map(|(i, _, p)| (*i, *p))).unwrap_or((EMPTY_BOUND_TLS.2, EMPTY_BOUND_TLS.3));
    drop(guard);
    cache[idx] = (list, ver, val.0, val.1);
    BOUND_TLS.set(cache);
    val
}

/// Hashes listed in the counters (the programs with the most unknown write sets).
const TOP: usize = 24;

static NONE: Sharded = Sharded::new();
static KNOWN: Sharded = Sharded::new();
static UNRESOLVED: Sharded = Sharded::new();
static HEAP: Sharded = Sharded::new();
static ARGS: Sharded = Sharded::new();
static BOUNDED: Sharded = Sharded::new();
static ARGS_FREE: Sharded = Sharded::new();

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("dispatch_hint.no_uav", &NONE), ("dispatch_hint.known", &KNOWN), ("dispatch_hint.unresolved", &UNRESOLVED), ("dispatch_hint.heap", &HEAP), ("dispatch_hint.args", &ARGS), ("dispatch_hint.bounded", &BOUNDED), ("dispatch_hint.args_not_in_uav", &ARGS_FREE)] {
        out.push((name.to_owned(), v.get()));
    }
    deep::fields(out);
    crate::dispatch_access::fields(out);
    let (n, saturated, bufs, textures) = crate::uav_memory::stats();
    out.extend([("uav_memory.intervals".to_owned(), n as u64), ("uav_memory.saturated".to_owned(), u64::from(saturated)), ("uav_memory.buffer_uavs".to_owned(), bufs), ("uav_memory.texture_uavs".to_owned(), textures)]);
    // The programs behind `heap` / `unresolved`, the most unknown first, then the most bounded.
    let mut sums = ByHash::default();
    for shard in &BY_HASH {
        for (h, c) in shard.0.lock().iter().flatten() {
            let sum = sums.entry(Arc::clone(h)).or_default();
            sum.iter_mut().zip(c).for_each(|(s, c)| *s += c);
        }
    }
    let mut rows: Vec<_> = sums.iter().collect();
    rows.sort_by_key(|(h, c)| (std::cmp::Reverse((c[1] + c[3], c[0] + c[2])), (*h).clone()));
    for (h, c) in rows.into_iter().take(TOP) {
        for (k, name) in ["heap_bounded", "heap_unknown", "unresolved_bounded", "unresolved_unknown"].iter().enumerate() {
            out.push((format!("dispatch_hint.by_hash.{h}.{name}"), c[k]));
        }
    }
}

/// What a compute pipeline's bind tells [`hint`]: its class, hash and program summary; `None` when no hint is
/// wanted. Made once per pipeline (`pipeline::bind_facts`), [`set_bound`] files it per bind.
pub(crate) type Bound = (Info, Arc<str>, crate::dispatch_access::Prog);

pub(crate) fn bind_parts(hash: &Arc<str>, container: &[u8]) -> Option<Bound> {
    let mode = hint_mode();
    if mode == HINT_INIT { return None; }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let info = *CLASSES.lock().get_or_insert_with(Default::default).entry(hash.to_string()).or_insert_with(|| classify(container));
    let prog = if (mode & HINT_RANGES) == 0 { crate::dispatch_access::Prog::UNRESOLVABLE } else { crate::dispatch_access::program(hash, container) };
    Some((info, Arc::clone(hash), prog))
}

/// [`set_pipeline`] with [`bind_parts`] already made: one map insert, no allocation.
pub(crate) fn set_bound(list: usize, parts: &Bound) {
    let shard = bound_slot(list);
    let mut guard = shard.map.lock();
    guard.get_or_insert_with(Default::default).insert(list, parts.clone());
    shard.version.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// [`set_bound`], skipping the `Arc<str>` clone/drop and version bump when `list` already holds the same parts.
pub(crate) fn set_bound_fast(list: usize, parts: &Bound) {
    let shard = bound_slot(list);
    let mut guard = shard.map.lock();
    let map = guard.get_or_insert_with(Default::default);
    if let Some(cur) = map.get(&list)
        && cur.0 == parts.0 && Arc::ptr_eq(&cur.1, &parts.1) && cur.2 == parts.2
    {
        return;
    }
    map.insert(list, parts.clone());
    shard.version.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// A compute pipeline was bound on `list`.
pub(crate) fn set_pipeline(list: usize, hash: &str, container: &[u8]) {
    let mode = hint_mode();
    if mode == HINT_INIT { return; }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let info = *CLASSES.lock().get_or_insert_with(Default::default).entry(hash.to_owned()).or_insert_with(|| classify(container));
    let prog = if (mode & HINT_RANGES) == 0 { crate::dispatch_access::Prog::UNRESOLVABLE } else { crate::dispatch_access::program(hash, container) };
    let shard = bound_slot(list);
    let mut guard = shard.map.lock();
    guard.get_or_insert_with(Default::default).insert(list, (info, hash.into(), prog));
    shard.version.fetch_add(1, std::sync::atomic::Ordering::Release);
}

const BY_HASH_FLUSH: u64 = 64;

type LocalHashBuf = Vec<(Arc<str>, [u64; 4])>;

thread_local! {
    /// Small per-thread batch for `BY_HASH` (`VICTORY_ROOT_DISPATCH_FAST=1`) so `Class::Heap`
    /// dispatches avoid locking `BY_HASH` and cloning/hashing `Arc<str>` on every call.
    static BY_HASH_LOCAL: std::cell::RefCell<LocalHashBuf> = const { std::cell::RefCell::new(Vec::new()) };
}

fn flush_hash_entry(hash: Arc<str>, counts: [u64; 4]) {
    let mut shard = BY_HASH[Sharded::shard_index()].0.lock();
    let map = shard.get_or_insert_with(Default::default);
    if let Some(c) = map.get_mut(&*hash) {
        for (dst, src) in c.iter_mut().zip(counts) { *dst += src; }
    } else {
        map.insert(hash, counts);
    }
}

#[cold]
fn bump_hash(list: usize, hash: Option<Arc<str>>, k: usize) {
    let hash = hash.unwrap_or_else(|| {
        bound_shard(list).lock().as_ref().and_then(|m| m.get(&list).map(|(_, h, _)| Arc::clone(h)))
            .unwrap_or_else(|| Arc::clone(&UNKNOWN_HASH))
    });
    if victory_vulkan::pipeline::root_dispatch_fast() {
        let flush = BY_HASH_LOCAL.with(|cell| {
            let mut buf = cell.borrow_mut();
            if let Some((i, (_, counts))) = buf.iter_mut().enumerate().find(|(_, (h, _))| Arc::ptr_eq(h, &hash) || **h == *hash) {
                counts[k] += 1;
                return (counts[k] >= BY_HASH_FLUSH).then(|| buf.swap_remove(i));
            }
            let mut counts = [0u64; 4];
            counts[k] = 1;
            if buf.len() >= 4 {
                let evicted = buf.swap_remove(0);
                buf.push((hash, counts));
                return Some(evicted);
            }
            buf.push((hash, counts));
            None
        });
        if let Some((h, c)) = flush { flush_hash_entry(h, c); }
        return;
    }
    let mut shard = BY_HASH[Sharded::shard_index()].0.lock();
    let map = shard.get_or_insert_with(Default::default);
    if let Some(c) = map.get_mut(&*hash) { c[k] += 1; } else { map.entry(hash).or_default()[k] += 1; }
}

/// Checks `BY_HASH_LOCAL` by pointer while holding `bound_shard` (never locks `BY_HASH`).
/// Returns `(counted, flush_entry, cloned_hash_on_miss)`.
#[inline]
fn try_bump_hash_local(hash: &Arc<str>, k: usize) -> (bool, Option<(Arc<str>, [u64; 4])>, Option<Arc<str>>) {
    BY_HASH_LOCAL.with(|cell| {
        let mut buf = cell.borrow_mut();
        if let Some((i, (_, counts))) = buf.iter_mut().enumerate().find(|(_, (h, _))| Arc::ptr_eq(h, hash)) {
            counts[k] += 1;
            let flush = (counts[k] >= BY_HASH_FLUSH).then(|| buf.swap_remove(i));
            return (true, flush, None);
        }
        (false, None, Some(Arc::clone(hash)))
    })
}

static READ_ONLY_ALL: LazyLock<victory_vulkan::barrier_ranges::Access> =
    LazyLock::new(victory_vulkan::barrier_ranges::Access::read_only_all);

#[inline]
fn lean_ranges_access(list: usize, mode: u8, args: Option<u64>) -> Option<victory_vulkan::barrier_ranges::Access> {
    let (_, prog) = cached_bound(list);
    let (elide, v2) = ((mode & HINT_DISJOINT_ELIDE) != 0, (mode & HINT_DISJOINT_V2) != 0);
    if elide && !v2 && prog.read_only && prog.heap_reads {
        return Some(READ_ONLY_ALL.clone());
    }
    prog.can_resolve(elide, v2).then(|| crate::dispatch_access::access(list, prog, args)).flatten()
}

#[inline]
fn lean_ranges_access_memo(list: usize, mode: u8, args: Option<u64>) -> Option<victory_vulkan::barrier_ranges::Access> {
    if !crate::list::hooks_memo_v3::enabled() { return lean_ranges_access(list, mode, args); }
    let bv = bound_slot(list).version.load(std::sync::atomic::Ordering::Acquire);
    let base = crate::list::hooks_memo_v3::probe_hint_access(list, bv, mode).unwrap_or_else(|| {
        let before = crate::list::hooks_memo_v3::begin_hint_miss(list);
        let b = lean_ranges_access(list, mode, None);
        let bv2 = bound_slot(list).version.load(std::sync::atomic::Ordering::Acquire);
        crate::list::hooks_memo_v3::store_hint_access(list, bv, bv2, mode, before, &b);
        b
    });
    match (base, args) { (Some(b), Some(a)) => Some(with_args_access(&b, a)), (b, _) => b }
}

/// Fast-path hint for `VICTORY_EI_DISPATCH_V2=1`: uses the lock-free versioned `BoundShard`
/// TLS cache and cached `HINT_DISJOINT_*` bits on the `HINT_RANGES`-only lean path.
pub(crate) fn hint_v2(list: usize, args: Option<u64>, _roots_dirty: bool) -> Option<Command> {
    let mode = hint_mode();
    if mode & (HINT_ENABLED | HINT_RANGES) == HINT_RANGES && crate::list::dispatch_lean::enabled() {
        let access = lean_ranges_access_memo(list, mode, args);
        return Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args: args.map(|a| (a, 12)), args_in_uav: true, access }));
    }
    hint_memo_full(list, args, mode)
}

/// Derives `Access` for an indirect dispatch reading 12 bytes at `arg_addr` from `base` (resolved
/// with `args = None`). Shares `base.writes` unconditionally and `base.reads` when covered.
#[inline]
pub(crate) fn with_args_access(base: &victory_vulkan::barrier_ranges::Access, arg_addr: u64) -> victory_vulkan::barrier_ranges::Access {
    use victory_vulkan::barrier_ranges::Access;
    if base.reads_unknown { return base.clone(); }
    let (a_start, a_end) = (arg_addr, arg_addr.saturating_add(12));
    let reads = &*base.reads;
    if reads.is_empty() { return Access { reads: Arc::from([(a_start, a_end - a_start)]), writes: Arc::clone(&base.writes), reads_unknown: false }; }
    let idx = reads.partition_point(|&(s, _)| s <= a_start);
    if idx > 0 && a_end <= reads[idx - 1].0.saturating_add(reads[idx - 1].1) { return base.clone(); }
    let (mut lo, mut m_start, mut m_end) = (idx, a_start, a_end);
    if lo > 0 && m_start <= reads[lo - 1].0.saturating_add(reads[lo - 1].1) {
        lo -= 1;
        m_start = reads[lo].0;
        m_end = m_end.max(reads[lo].0.saturating_add(reads[lo].1));
    }
    let mut hi = idx;
    while hi < reads.len() && reads[hi].0 <= m_end {
        m_end = m_end.max(reads[hi].0.saturating_add(reads[hi].1));
        hi += 1;
    }
    let mut merged: smallvec::SmallVec<[Range; 16]> = smallvec::SmallVec::with_capacity(reads.len() - (hi - lo) + 1);
    merged.extend_from_slice(&reads[..lo]);
    merged.push((m_start, m_end - m_start));
    merged.extend_from_slice(&reads[hi..]);
    Access { reads: Arc::from(merged.as_slice()), writes: Arc::clone(&base.writes), reads_unknown: false }
}

/// Coalesced hints for a multi-dispatch indirect run (`VICTORY_EI_DISPATCH_V2=1`): resolves
/// `BoundShard` and root-table `Access` once, then splices each command's `(arg_addr, 12)`.
pub(crate) fn hint_run_v2(list: usize, address: u64, stride: u32, max: u32, out: &mut smallvec::SmallVec<[Option<Command>; 4]>) {
    let mode = hint_mode();
    if mode & (HINT_ENABLED | HINT_RANGES) != HINT_RANGES || !crate::list::dispatch_lean::enabled() {
        out.extend((0..max).map(|i| hint(list, Some(address + u64::from(i) * u64::from(stride)))));
        return;
    }
    let base = lean_ranges_access_memo(list, mode, None);
    out.extend((0..max).map(|i| {
        let arg = address + u64::from(i) * u64::from(stride);
        Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args: Some((arg, 12)), args_in_uav: true, access: base.as_ref().map(|b| with_args_access(b, arg)) }))
    }));
}

#[cfg(test)]
pub(crate) fn clear_bound_for_test(list: usize) {
    let shard = bound_slot(list);
    let mut guard = shard.map.lock();
    if let Some(m) = guard.as_mut() { m.remove(&list); }
    shard.version.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn hint_memo_full(list: usize, args: Option<u64>, mode: u8) -> Option<Command> {
    use crate::list::hooks_memo_v3::{self as m, HintStat as S};
    if !m::enabled() || (mode & HINT_ENABLED) == 0 { return hint(list, args); }
    let bv = bound_slot(list).version.load(std::sync::atomic::Ordering::Acquire);
    let (writes, base) = if let Some((w, stat, b)) = m::probe_hint_full(list, bv, mode) {
        match stat {
            S::None => NONE.add(1), S::Known => KNOWN.add(1),
            S::HeapBounded => { HEAP.add(1); BOUNDED.add(1); } S::HeapUnknown => HEAP.add(1),
            S::UnresolvedBounded => { UNRESOLVED.add(1); BOUNDED.add(1); } S::UnresolvedUnknown => UNRESOLVED.add(1),
        }
        (w, b)
    } else {
        let before = m::begin_hint_miss(list);
        let out = hint_inner(list, None, true);
        let bv2 = bound_slot(list).version.load(std::sync::atomic::Ordering::Acquire);
        let Some((Command::DispatchHint(h), stat)) = out else { return out.map(|(c, _)| c); };
        if let Some(s) = stat { m::store_hint_full(list, bv, bv2, mode, before, &h.writes, s, &h.access); }
        (h.writes, h.access)
    };
    let args_in_uav = args.is_none_or(|a| crate::uav_memory::covers(a, 12));
    if args.is_some() { ARGS.add(1); if !args_in_uav { ARGS_FREE.add(1); } }
    let access = match (base, args) { (Some(b), Some(a)) => Some(with_args_access(&b, a)), (b, _) => b };
    Some(Command::DispatchHint(DispatchHint { writes, args: args.map(|a| (a, 12)), args_in_uav, access }))
}

/// The hint for the dispatch `list` is about to record; `args` is an indirect record's address.
pub(crate) fn hint(list: usize, args: Option<u64>) -> Option<Command> {
    hint_inner(list, args, false).map(|(c, _)| c)
}

fn hint_inner(list: usize, args: Option<u64>, for_memo: bool) -> Option<(Command, Option<crate::list::hooks_memo_v3::HintStat>)> {
    use crate::list::hooks_memo_v3::HintStat as S;
    let mode = hint_mode();
    if mode == HINT_INIT { return None; }
    if mode & (HINT_ENABLED | HINT_RANGES) == HINT_RANGES && crate::list::dispatch_lean::enabled() {
        let prog = bound_shard(list).lock().as_ref().and_then(|m| m.get(&list).map(|(_, _, p)| *p)).unwrap_or(crate::dispatch_access::Prog::UNRESOLVABLE);
        let access = prog.can_resolve((mode & HINT_DISJOINT_ELIDE) != 0, (mode & HINT_DISJOINT_V2) != 0).then(|| crate::dispatch_access::access(list, prog, args)).flatten();
        return Some((Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args: args.map(|a| (a, 12)), args_in_uav: true, access }), None));
    }
    let (fast, bounded_cfg) = (victory_vulkan::pipeline::root_dispatch_fast(), bound_on());
    let (mut heap_bumped, mut flush_pending) = (false, None);
    let (info, prog, hash) = bound_shard(list).lock().as_ref().and_then(|m| {
        m.get(&list).map(|(info, h, prog)| {
            let hash = if fast && matches!(info.class, Class::Heap) && (mode & HINT_ENABLED) != 0 {
                let (hit, flush, miss) = try_bump_hash_local(h, usize::from(!(!info.root_uav && bounded_cfg)));
                heap_bumped = hit; flush_pending = flush; miss
            } else { matches!(info.class, Class::Heap | Class::Deep(_)).then(|| Arc::clone(h)) };
            (*info, *prog, hash)
        })
    }).unwrap_or_else(|| (Info { class: Class::Heap, root_uav: true }, crate::dispatch_access::Prog::UNRESOLVABLE, Some(Arc::clone(&UNKNOWN_HASH))));
    if let Some((h, c)) = flush_pending { flush_hash_entry(h, c); }
    let access = ((mode & HINT_RANGES) != 0).then(|| crate::dispatch_access::access(list, prog, args)).flatten();
    if (mode & HINT_ENABLED) == 0 {
        return Some((Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args: args.map(|a| (a, 12)), args_in_uav: true, access }), None));
    }
    let bounded = !info.root_uav && bounded_cfg;
    let deep = match info.class { Class::Deep(proof) => deep::writes(list, proof), _ => None };
    let (writes, stat) = match (info.class, deep) {
        (_, Some(ranges)) => { KNOWN.add(1); (WriteSet::Deep(ranges), Some(S::Known)) }
        (Class::None, None) => { NONE.add(1); (WriteSet::Known(Arc::clone(&EMPTY_RANGES)), Some(S::None)) }
        (Class::Heap | Class::Deep(_), None) if bounded => {
            HEAP.add(1); BOUNDED.add(1); if !heap_bumped { bump_hash(list, hash, 0); }
            (WriteSet::Heap(crate::taint::with_dispatch_writes(list, |r| r.map_or_else(|| Arc::clone(&EMPTY_RANGES), arc_ranges))), Some(S::HeapBounded))
        }
        (Class::Heap | Class::Deep(_), None) => {
            HEAP.add(1); if !heap_bumped { bump_hash(list, hash, 1); }
            (WriteSet::Unknown, Some(S::HeapUnknown))
        }
        (Class::Roots, None) => match crate::taint::with_dispatch_writes(list, |r| r.map(arc_ranges)) {
            Some(r) => { KNOWN.add(1); (WriteSet::Known(r), Some(S::Known)) }
            None if bounded => { UNRESOLVED.add(1); BOUNDED.add(1); bump_hash(list, hash, 2); (WriteSet::Heap(Arc::clone(&EMPTY_RANGES)), Some(S::UnresolvedBounded)) }
            None => { UNRESOLVED.add(1); bump_hash(list, hash, 3); (WriteSet::Unknown, Some(S::UnresolvedUnknown)) }
        },
    };
    let args_in_uav = args.is_none_or(|a| crate::uav_memory::covers(a, 12));
    if !for_memo && args.is_some() { ARGS.add(1); if !args_in_uav { ARGS_FREE.add(1); } }
    Some((Command::DispatchHint(DispatchHint { writes, args: args.map(|a| (a, 12)), args_in_uav, access }), stat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unparsable_container_is_heap_with_a_root_uav() {
        assert_eq!(classify(&[1, 2, 3]), Info { class: Class::Heap, root_uav: true });
    }

    #[test]
    fn an_unbound_list_is_unknown_not_empty() {
        match hint(0x1234, Some(0x40)) {
            None => assert!(!enabled()),
            Some(Command::DispatchHint(h)) => assert!(matches!(h.writes, WriteSet::Unknown)),
            Some(_) => panic!("hint made a command that is not a dispatch hint"),
        }
    }

    #[test]
    fn arc_ranges_reuses_empty_singleton_and_copies_non_empty() {
        let (a, b) = (arc_ranges(&[]), arc_ranges(&[]));
        assert!(a.is_empty() && Arc::ptr_eq(&a, &b) && Arc::ptr_eq(&a, &*EMPTY_RANGES));
        assert_eq!(&*arc_ranges(&[(0x1000, 0x200), (0x3000, 0x400)]), &[(0x1000, 0x200), (0x3000, 0x400)]);
    }

    #[test]
    fn hint_mode_matches_enabled_and_barrier_ranges() {
        let m = hint_mode();
        assert_ne!(m & HINT_INIT, 0);
        assert_eq!((m & HINT_ENABLED) != 0, enabled());
        assert_eq!((m & HINT_RANGES) != 0, victory_vulkan::barrier_ranges::active_mode() != victory_vulkan::barrier_ranges::Mode::Off || victory_vulkan::barrier_ranges::disjoint_elide_enabled());
    }

    #[test]
    fn bound_class_hints_match_write_sets_and_reuse_empty_arc() {
        let _serial = crate::test_serial::lock();
        if !enabled() { return; }
        let prog = crate::dispatch_access::Prog::UNRESOLVABLE;
        let (list_none, list_roots, list_heap) = (0x7f10usize, 0x7f11usize, 0x7f12usize);
        let b = crate::resource::test_buffer(0x4000) as usize;
        let mut mem = vec![0u8; 18 * 32];
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        crate::descriptor::test_record(base, crate::descriptor::View::Unordered(b, 0, None));
        crate::list::roots::set_for(list_roots as crate::object::This, true, 0, base, true);
        crate::list::roots::set_for(list_heap as crate::object::This, true, 0, base, true);
        let expected = crate::taint::dispatch_writes(list_roots).expect("resolved root UAV");
        set_bound(list_none, &(Info { class: Class::None, root_uav: false }, Arc::from("test_none"), prog));
        set_bound(list_roots, &(Info { class: Class::Roots, root_uav: false }, Arc::from("test_roots"), prog));
        set_bound(list_heap, &(Info { class: Class::Heap, root_uav: false }, Arc::from("test_heap"), prog));
        match hint(list_none, None) {
            Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Known(r), .. })) => assert!(Arc::ptr_eq(&r, &*EMPTY_RANGES)),
            _ => panic!("unexpected Class::None hint"),
        }
        match hint(list_roots, None) {
            Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Known(r), .. })) => assert_eq!(&*r, expected.as_slice()),
            _ => panic!("unexpected Class::Roots hint"),
        }
        match hint(list_heap, None) {
            Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Heap(r), .. })) if bound_on() => assert_eq!(&*r, expected.as_slice()),
            Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, .. })) if !bound_on() => {}
            _ => panic!("unexpected Class::Heap hint"),
        }
        for l in [list_none, list_roots, list_heap] {
            clear_bound_for_test(l);
            crate::list::roots::clear_list(l as crate::object::This);
        }
    }
}
