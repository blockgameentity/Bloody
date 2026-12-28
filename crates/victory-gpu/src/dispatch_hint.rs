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

/// Cached bitmask of [`enabled`] (`HINT_ENABLED`) and `barrier_ranges::mode() != Off` (`HINT_RANGES`).
#[inline]
fn hint_mode() -> u8 {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let m = MODE.load(std::sync::atomic::Ordering::Relaxed);
    if m != 0 {
        return m;
    }
    init_hint_mode(&MODE)
}

#[cold]
fn init_hint_mode(cell: &std::sync::atomic::AtomicU8) -> u8 {
    let mut m = HINT_INIT;
    if enabled() {
        m |= HINT_ENABLED;
    }
    if victory_vulkan::barrier_ranges::active_mode() != victory_vulkan::barrier_ranges::Mode::Off
        || victory_vulkan::barrier_ranges::disjoint_elide_enabled()
    {
        m |= HINT_RANGES;
    }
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

/// The class of a compute container (its first compute program).
pub(crate) fn classify(container: &[u8]) -> Info {
    use victory_shader::native::{ResourceType, RootType};
    // Anything unparsed: unknown, and it may write through a root address.
    let all = Info { class: Class::Heap, root_uav: true };
    let Ok(c) = victory_shader::Container::parse(container) else { return all };
    let Some(part) = c.part(victory_shader::FourCC::DXIL) else { return all };
    let Ok(programs) = victory_shader::native::native_programs(part.data) else { return all };
    let Some(p) = programs.iter().find(|p| p.stage == victory_shader::native::HwStage::Cs) else {
        return all;
    };
    // A UAV that is neither a descriptor-table entry nor a heap entry (a root address, anything
    // else a root signature holds) is not bounded by a descriptor.
    let root_uav = p
        .used
        .iter()
        .filter(|u| u.kind == ResourceType::Uav)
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
        if !reachable {
            return Info { class: deep::class(p), root_uav };
        }
    }
    Info { class: if any { Class::Roots } else { Class::None }, root_uav }
}

const BOUND_SHARDS: usize = 64;

#[repr(align(128))]
struct BoundShard(Mutex<Option<FxHashMap<usize, Bound>>>);

static CLASSES: Mutex<Option<FxHashMap<String, Info>>> = Mutex::new(None);
static BOUND: [BoundShard; BOUND_SHARDS] = [const { BoundShard(Mutex::new(None)) }; BOUND_SHARDS];
/// Per program hash: `[heap_bounded, heap_unknown, unresolved_bounded, unresolved_unknown]`.
type ByHash = FxHashMap<Arc<str>, [u64; 4]>;

#[repr(align(128))]
struct HashShard(Mutex<Option<ByHash>>);

/// One map a recording thread (by [`Sharded::shard_index`]), summed for the report: one map for all took 1,189 ns a
/// call on five threads against 54 on one.
static BY_HASH: [HashShard; Sharded::SHARDS] = [const { HashShard(Mutex::new(None)) }; Sharded::SHARDS];
static UNKNOWN_HASH: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from("?"));

#[inline]
fn bound_shard(list: usize) -> &'static Mutex<Option<FxHashMap<usize, Bound>>> {
    let h = (list as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    &BOUND[(h >> 58) as usize].0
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
    for (name, v) in [
        ("dispatch_hint.no_uav", &NONE),
        ("dispatch_hint.known", &KNOWN),
        ("dispatch_hint.unresolved", &UNRESOLVED),
        ("dispatch_hint.heap", &HEAP),
        ("dispatch_hint.args", &ARGS),
        ("dispatch_hint.bounded", &BOUNDED),
        ("dispatch_hint.args_not_in_uav", &ARGS_FREE),
    ] {
        out.push((name.to_owned(), v.get()));
    }
    deep::fields(out);
    crate::dispatch_access::fields(out);
    let (n, saturated, bufs, textures) = crate::uav_memory::stats();
    out.push(("uav_memory.intervals".to_owned(), n as u64));
    out.push(("uav_memory.saturated".to_owned(), u64::from(saturated)));
    out.push(("uav_memory.buffer_uavs".to_owned(), bufs));
    out.push(("uav_memory.texture_uavs".to_owned(), textures));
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
    if mode == HINT_INIT {
        return None;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let info = *CLASSES
        .lock()
        .get_or_insert_with(Default::default)
        .entry(hash.to_string())
        .or_insert_with(|| classify(container));
    let prog = if (mode & HINT_RANGES) == 0 {
        crate::dispatch_access::Prog::UNRESOLVABLE
    } else {
        crate::dispatch_access::program(hash, container)
    };
    Some((info, Arc::clone(hash), prog))
}

/// [`set_pipeline`] with [`bind_parts`] already made: one map insert, no allocation.
pub(crate) fn set_bound(list: usize, parts: &Bound) {
    bound_shard(list).lock().get_or_insert_with(Default::default).insert(list, parts.clone());
}

/// [`set_bound`], skipping the `Arc<str>` clone/drop when `list` already holds the same parts.
pub(crate) fn set_bound_fast(list: usize, parts: &Bound) {
    let mut guard = bound_shard(list).lock();
    let map = guard.get_or_insert_with(Default::default);
    if let Some(cur) = map.get(&list)
        && cur.0 == parts.0
        && Arc::ptr_eq(&cur.1, &parts.1)
        && cur.2 == parts.2
    {
        return;
    }
    map.insert(list, parts.clone());
}

/// A compute pipeline was bound on `list`.
pub(crate) fn set_pipeline(list: usize, hash: &str, container: &[u8]) {
    let mode = hint_mode();
    if mode == HINT_INIT {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let info = *CLASSES
        .lock()
        .get_or_insert_with(Default::default)
        .entry(hash.to_owned())
        .or_insert_with(|| classify(container));
    let prog = if (mode & HINT_RANGES) == 0 {
        crate::dispatch_access::Prog::UNRESOLVABLE
    } else {
        crate::dispatch_access::program(hash, container)
    };
    bound_shard(list).lock().get_or_insert_with(Default::default).insert(list, (info, hash.into(), prog));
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
        for (dst, src) in c.iter_mut().zip(counts) {
            *dst += src;
        }
    } else {
        map.insert(hash, counts);
    }
}

#[cold]
fn bump_hash(list: usize, hash: Option<Arc<str>>, k: usize) {
    let hash = hash.unwrap_or_else(|| {
        bound_shard(list)
            .lock()
            .as_ref()
            .and_then(|m| m.get(&list).map(|(_, h, _)| Arc::clone(h)))
            .unwrap_or_else(|| Arc::clone(&UNKNOWN_HASH))
    });
    if victory_vulkan::pipeline::root_dispatch_fast() {
        let flush = BY_HASH_LOCAL.with(|cell| {
            let mut buf = cell.borrow_mut();
            if let Some((i, (_, counts))) = buf.iter_mut().enumerate().find(|(_, (h, _))| Arc::ptr_eq(h, &hash) || **h == *hash) {
                counts[k] += 1;
                if counts[k] >= BY_HASH_FLUSH {
                    let (h, c) = buf.swap_remove(i);
                    return Some((h, c));
                }
                return None;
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
        if let Some((h, c)) = flush {
            flush_hash_entry(h, c);
        }
        return;
    }
    let mut shard = BY_HASH[Sharded::shard_index()].0.lock();
    let map = shard.get_or_insert_with(Default::default);
    if let Some(c) = map.get_mut(&*hash) {
        c[k] += 1;
    } else {
        map.entry(hash).or_default()[k] += 1;
    }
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

/// The hint for the dispatch `list` is about to record; `args` is an indirect record's address.
pub(crate) fn hint(list: usize, args: Option<u64>) -> Option<Command> {
    let mode = hint_mode();
    if mode == HINT_INIT {
        return None;
    }
    if mode == (HINT_INIT | HINT_RANGES) && crate::list::dispatch_lean::enabled() {
        let prog = bound_shard(list)
            .lock()
            .as_ref()
            .and_then(|m| m.get(&list).map(|(_, _, prog)| *prog))
            .unwrap_or(crate::dispatch_access::Prog::UNRESOLVABLE);
        let can_resolve = prog.can_resolve(victory_vulkan::barrier_ranges::disjoint_elide_enabled(), victory_vulkan::barrier_ranges::disjoint_v2_enabled());
        let access = can_resolve.then(|| crate::dispatch_access::access(list, prog, args)).flatten();
        return Some(Command::DispatchHint(DispatchHint {
            writes: WriteSet::Unknown,
            args: args.map(|a| (a, 12)),
            args_in_uav: true,
            access,
        }));
    }
    let fast = victory_vulkan::pipeline::root_dispatch_fast();
    let bounded_cfg = bound_on();
    // Clone `hash` only for `Class::Heap` and a refused `Class::Deep` (which record into `BY_HASH`); `Class::Roots`
    // only needs it on the rare unresolved path, avoiding atomic refcount traffic on ~73% of dispatches.
    // Under `VICTORY_ROOT_DISPATCH_FAST=1`, `Class::Heap` bumps the per-thread buffer by pointer to skip `Arc::clone` too.
    let mut heap_bumped = false;
    let mut flush_pending: Option<(Arc<str>, [u64; 4])> = None;
    let (info, prog, hash) = bound_shard(list)
        .lock()
        .as_ref()
        .and_then(|m| {
            m.get(&list).map(|(info, h, prog)| {
                let hash = if fast && matches!(info.class, Class::Heap) && (mode & HINT_ENABLED) != 0 {
                    let k = usize::from(!(!info.root_uav && bounded_cfg));
                    let (hit, flush, miss_clone) = try_bump_hash_local(h, k);
                    heap_bumped = hit;
                    flush_pending = flush;
                    miss_clone
                } else {
                    matches!(info.class, Class::Heap | Class::Deep(_)).then(|| Arc::clone(h))
                };
                (*info, *prog, hash)
            })
        })
        .unwrap_or_else(|| {
            (
                Info { class: Class::Heap, root_uav: true },
                crate::dispatch_access::Prog::UNRESOLVABLE,
                Some(Arc::clone(&UNKNOWN_HASH)),
            )
        });
    if let Some((h, c)) = flush_pending {
        flush_hash_entry(h, c);
    }
    // `VICTORY_BARRIER_RANGES` alone (the clamp is not in `precise`): nobody reads the write set.
    let access = ((mode & HINT_RANGES) != 0)
        .then(|| crate::dispatch_access::access(list, prog, args))
        .flatten();
    if (mode & HINT_ENABLED) == 0 {
        return Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args: args.map(|a| (a, 12)), args_in_uav: true, access }));
    }
    // No UAV is a root address: whatever the scan misses is memory a descriptor names.
    let bounded = !info.root_uav && bounded_cfg;
    let deep = match info.class {
        Class::Deep(proof) => deep::writes(list, proof),
        _ => None,
    };
    let writes = match (info.class, deep) {
        (_, Some(ranges)) => {
            KNOWN.add(1);
            WriteSet::Deep(ranges)
        }
        (Class::None, None) => {
            NONE.add(1);
            WriteSet::Known(Arc::clone(&EMPTY_RANGES))
        }
        (Class::Heap | Class::Deep(_), None) => {
            HEAP.add(1);
            if bounded {
                BOUNDED.add(1);
                if !heap_bumped {
                    bump_hash(list, hash, 0);
                }
                let ranges = crate::taint::with_dispatch_writes(list, |r| r.map_or_else(|| Arc::clone(&EMPTY_RANGES), arc_ranges));
                WriteSet::Heap(ranges)
            } else {
                if !heap_bumped {
                    bump_hash(list, hash, 1);
                }
                WriteSet::Unknown
            }
        }
        (Class::Roots, None) => {
            let resolved = crate::taint::with_dispatch_writes(list, |r| r.map(arc_ranges));
            match resolved {
                Some(r) => {
                    KNOWN.add(1);
                    WriteSet::Known(r)
                }
                None => {
                    UNRESOLVED.add(1);
                    if bounded {
                        BOUNDED.add(1);
                        bump_hash(list, hash, 2);
                        WriteSet::Heap(Arc::clone(&EMPTY_RANGES))
                    } else {
                        bump_hash(list, hash, 3);
                        WriteSet::Unknown
                    }
                }
            }
        }
    };
    let args_in_uav = args.is_none_or(|a| crate::uav_memory::covers(a, 12));
    if args.is_some() {
        ARGS.add(1);
        if !args_in_uav {
            ARGS_FREE.add(1);
        }
    }
    Some(Command::DispatchHint(DispatchHint { writes, args: args.map(|a| (a, 12)), args_in_uav, access }))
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
        // With hints off nothing is made; with them on (`precise`, the default since 2026-12-19) a list
        // nothing was bound on is a heap writer with a root UAV: its write set is Unknown, never empty.
        match hint(0x1234, Some(0x40)) {
            None => assert!(!enabled()),
            Some(Command::DispatchHint(h)) => assert!(matches!(h.writes, WriteSet::Unknown)),
            Some(_) => panic!("hint made a command that is not a dispatch hint"),
        }
    }

    #[test]
    fn arc_ranges_reuses_empty_singleton_and_copies_non_empty() {
        let a = arc_ranges(&[]);
        let b = arc_ranges(&[]);
        assert!(a.is_empty());
        assert!(Arc::ptr_eq(&a, &b));
        assert!(Arc::ptr_eq(&a, &*EMPTY_RANGES));
        let c = arc_ranges(&[(0x1000, 0x200), (0x3000, 0x400)]);
        assert_eq!(&*c, &[(0x1000, 0x200), (0x3000, 0x400)]);
    }

    #[test]
    fn hint_mode_matches_enabled_and_barrier_ranges() {
        let m = hint_mode();
        assert_ne!(m & HINT_INIT, 0);
        assert_eq!((m & HINT_ENABLED) != 0, enabled());
        assert_eq!(
            (m & HINT_RANGES) != 0,
            victory_vulkan::barrier_ranges::active_mode() != victory_vulkan::barrier_ranges::Mode::Off
                || victory_vulkan::barrier_ranges::disjoint_elide_enabled()
        );
    }

    #[test]
    fn bound_class_hints_match_write_sets_and_reuse_empty_arc() {
        let _serial = crate::test_serial::lock();
        if !enabled() {
            return;
        }
        let prog = crate::dispatch_access::Prog::UNRESOLVABLE;
        let list_none = 0x7f10usize;
        let list_roots = 0x7f11usize;
        let list_heap = 0x7f12usize;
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

        if let Some(Command::DispatchHint(h)) = hint(list_none, None) {
            match h.writes {
                WriteSet::Known(r) => assert!(Arc::ptr_eq(&r, &*EMPTY_RANGES)),
                other => panic!("expected empty Known for Class::None, got {other:?}"),
            }
        } else {
            panic!("expected DispatchHint for Class::None");
        }
        if let Some(Command::DispatchHint(h)) = hint(list_roots, None) {
            match h.writes {
                WriteSet::Known(r) => assert_eq!(&*r, expected.as_slice()),
                other => panic!("expected Known for Class::Roots, got {other:?}"),
            }
        } else {
            panic!("expected DispatchHint for Class::Roots");
        }
        if let Some(Command::DispatchHint(h)) = hint(list_heap, None) {
            match h.writes {
                WriteSet::Heap(r) if bound_on() => assert_eq!(&*r, expected.as_slice()),
                WriteSet::Unknown if !bound_on() => {}
                other => panic!("unexpected WriteSet for Class::Heap: {other:?}"),
            }
        } else {
            panic!("expected DispatchHint for Class::Heap");
        }
        for l in [list_none, list_roots, list_heap] {
            if let Some(m) = bound_shard(l).lock().as_mut() {
                m.remove(&l);
            }
            crate::list::roots::clear_list(l as crate::object::This);
        }
    }
}
