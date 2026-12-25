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

use std::sync::Arc;
use std::sync::{LazyLock, Once, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_vulkan::indirect_clamp::precise::{DispatchHint, WriteSet};
use victory_vulkan::stream::Command;

use crate::sharded::Sharded;

/// What the program does with UAVs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Writes nothing the CPU can name: no UAV at all.
    None,
    /// Every UAV comes through a root table or a root address.
    Roots,
    /// A UAV comes from the resource heap or from far into a table.
    Heap,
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

/// Whether a hint is recorded at all: the clamp planner wants it, or `VICTORY_BARRIER_RANGES` does.
fn wanted() -> bool {
    enabled() || victory_vulkan::barrier_ranges::mode() != victory_vulkan::barrier_ranges::Mode::Off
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
            return Info { class: Class::Heap, root_uav };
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
    crate::dispatch_access::fields(out);
    let (n, saturated, bufs, textures) = crate::uav_memory::stats();
    out.push(("uav_memory.intervals".to_owned(), n as u64));
    out.push(("uav_memory.saturated".to_owned(), u64::from(saturated)));
    out.push(("uav_memory.buffer_uavs".to_owned(), bufs));
    out.push(("uav_memory.texture_uavs".to_owned(), textures));
    // The programs behind `heap` / `unresolved`, the most unknown first.
    let mut sums = ByHash::default();
    for shard in &BY_HASH {
        for (h, c) in shard.0.lock().iter().flatten() {
            let sum = sums.entry(Arc::clone(h)).or_default();
            sum.iter_mut().zip(c).for_each(|(s, c)| *s += c);
        }
    }
    let mut rows: Vec<_> = sums.iter().collect();
    rows.sort_by_key(|(h, c)| (std::cmp::Reverse(c[1] + c[3]), (*h).clone()));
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
    if !wanted() {
        return None;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let info = *CLASSES
        .lock()
        .get_or_insert_with(Default::default)
        .entry(hash.to_string())
        .or_insert_with(|| classify(container));
    let prog = if victory_vulkan::barrier_ranges::mode() == victory_vulkan::barrier_ranges::Mode::Off {
        crate::dispatch_access::Prog { ok: false, root_uav: true }
    } else {
        crate::dispatch_access::program(hash, container)
    };
    Some((info, Arc::clone(hash), prog))
}

/// [`set_pipeline`] with [`bind_parts`] already made: one map insert, no allocation.
pub(crate) fn set_bound(list: usize, parts: &Bound) {
    bound_shard(list).lock().get_or_insert_with(Default::default).insert(list, parts.clone());
}

/// A compute pipeline was bound on `list`.
pub(crate) fn set_pipeline(list: usize, hash: &str, container: &[u8]) {
    if !wanted() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let info = *CLASSES
        .lock()
        .get_or_insert_with(Default::default)
        .entry(hash.to_owned())
        .or_insert_with(|| classify(container));
    let prog = if victory_vulkan::barrier_ranges::mode() == victory_vulkan::barrier_ranges::Mode::Off {
        crate::dispatch_access::Prog { ok: false, root_uav: true }
    } else {
        crate::dispatch_access::program(hash, container)
    };
    bound_shard(list).lock().get_or_insert_with(Default::default).insert(list, (info, hash.into(), prog));
}

/// The hint for the dispatch `list` is about to record; `args` is an indirect record's address.
pub(crate) fn hint(list: usize, args: Option<u64>) -> Option<Command> {
    if !wanted() {
        return None;
    }
    let (info, hash, prog) = bound_shard(list)
        .lock()
        .as_ref()
        .and_then(|m| m.get(&list).cloned())
        .unwrap_or_else(|| (Info { class: Class::Heap, root_uav: true }, Arc::clone(&UNKNOWN_HASH), crate::dispatch_access::Prog { ok: false, root_uav: true }));
    // `VICTORY_BARRIER_RANGES` alone (the clamp is not in `precise`): nobody reads the write set.
    let access = (victory_vulkan::barrier_ranges::mode() != victory_vulkan::barrier_ranges::Mode::Off)
        .then(|| crate::dispatch_access::access(list, prog, args))
        .flatten();
    if !enabled() {
        return Some(Command::DispatchHint(DispatchHint { writes: WriteSet::Unknown, args: args.map(|a| (a, 12)), args_in_uav: true, access }));
    }
    let bump = |k: usize| {
        let mut shard = BY_HASH[Sharded::shard_index()].0.lock();
        let map = shard.get_or_insert_with(Default::default);
        match map.get_mut(&*hash) {
            Some(c) => c[k] += 1,
            None => map.entry(Arc::clone(&hash)).or_default()[k] += 1,
        }
    };
    // No UAV is a root address: whatever the scan misses is memory a descriptor names.
    let bounded = !info.root_uav && bound_on();
    let writes = match info.class {
        Class::None => {
            NONE.add(1);
            WriteSet::Known(Vec::new().into())
        }
        Class::Heap => {
            HEAP.add(1);
            if bounded {
                BOUNDED.add(1);
                bump(0);
                WriteSet::Heap(crate::taint::dispatch_writes(list).unwrap_or_default().into())
            } else {
                bump(1);
                WriteSet::Unknown
            }
        }
        Class::Roots => match crate::taint::dispatch_writes(list) {
            Some(r) => {
                KNOWN.add(1);
                WriteSet::Known(r.into())
            }
            None => {
                UNRESOLVED.add(1);
                if bounded {
                    BOUNDED.add(1);
                    bump(2);
                    WriteSet::Heap(Vec::new().into())
                } else {
                    bump(3);
                    WriteSet::Unknown
                }
            }
        },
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
}
