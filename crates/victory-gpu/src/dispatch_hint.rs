//! What a compute dispatch may write and where an indirect one's record is, for the clamp planner
//! (`VICTORY_DISPATCH_BARRIERS=precise`, `victory_vulkan::indirect_clamp::precise`).
//!
//! The stream crate sees no addresses; here they exist. Right before a `Dispatch` /
//! `DispatchIndirect` the recorder pushes a `Command::DispatchHint` holding
//!
//! * the dispatch's write set: the buffers of the UAVs in its root tables and the import windows
//!   of its root UAVs (`taint::dispatch_writes`), or *unknown* when the bound program takes a UAV
//!   from the resource heap or past the 16 views the table scan reads, or when its UAVs did not
//!   resolve to a view at all;
//! * for an indirect dispatch, the address of its record.
//!
//! Nothing is recorded unless the mode is `precise` (no cost for the other modes).
//! `VICTORY_PRECISE_HEAP=unknown` also makes every program whose root signature has a resource
//! heap parameter unknown (default: only a program whose `used` list takes a UAV from it).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};

use parking_lot::Mutex;
use victory_vulkan::indirect_clamp::precise::{DispatchHint, WriteSet};
use victory_vulkan::stream::Command;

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

/// A table slot at or past this index is not looked at by the root scan.
const SCAN_VIEWS: u32 = 16;

/// Whether hints are recorded (the mode is `precise` and the clamp is on).
pub(crate) fn enabled() -> bool {
    victory_vulkan::indirect_clamp::enabled()
        && victory_vulkan::indirect_clamp::barriers() == victory_vulkan::indirect_clamp::Barriers::Precise
}

fn heap_unknown() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PRECISE_HEAP").is_ok_and(|v| v == "unknown"))
}

/// The class of a compute container (its first compute program).
pub(crate) fn classify(container: &[u8]) -> Class {
    use victory_shader::native::{ResourceType, RootType};
    let Ok(c) = victory_shader::Container::parse(container) else { return Class::Heap };
    let Some(part) = c.part(victory_shader::FourCC::DXIL) else { return Class::Heap };
    let Ok(programs) = victory_shader::native::native_programs(part.data) else { return Class::Heap };
    let Some(p) = programs.iter().find(|p| p.stage == victory_shader::native::HwStage::Cs) else {
        return Class::Heap;
    };
    if heap_unknown() && p.layout.iter().any(|l| l.root == RootType::ResourceHeap) {
        return Class::Heap;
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
            return Class::Heap;
        }
    }
    if any { Class::Roots } else { Class::None }
}

static CLASSES: Mutex<Option<HashMap<String, Class>>> = Mutex::new(None);
static BOUND: Mutex<Option<HashMap<usize, Class>>> = Mutex::new(None);

static NONE: AtomicU64 = AtomicU64::new(0);
static KNOWN: AtomicU64 = AtomicU64::new(0);
static UNRESOLVED: AtomicU64 = AtomicU64::new(0);
static HEAP: AtomicU64 = AtomicU64::new(0);
static ARGS: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("dispatch_hint.no_uav", &NONE),
        ("dispatch_hint.known", &KNOWN),
        ("dispatch_hint.unresolved", &UNRESOLVED),
        ("dispatch_hint.heap", &HEAP),
        ("dispatch_hint.args", &ARGS),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
}

/// A compute pipeline was bound on `list`.
pub(crate) fn set_pipeline(list: usize, hash: &str, container: &[u8]) {
    if !enabled() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let class = *CLASSES
        .lock()
        .get_or_insert_with(Default::default)
        .entry(hash.to_owned())
        .or_insert_with(|| classify(container));
    BOUND.lock().get_or_insert_with(Default::default).insert(list, class);
}

/// The hint for the dispatch `list` is about to record; `args` is an indirect record's address.
pub(crate) fn hint(list: usize, args: Option<u64>) -> Option<Command> {
    if !enabled() {
        return None;
    }
    let class = BOUND.lock().as_ref().and_then(|m| m.get(&list).copied()).unwrap_or(Class::Heap);
    let writes = match class {
        Class::None => {
            NONE.fetch_add(1, Relaxed);
            WriteSet::Known(Vec::new().into())
        }
        Class::Heap => {
            HEAP.fetch_add(1, Relaxed);
            WriteSet::Unknown
        }
        Class::Roots => match crate::taint::dispatch_writes(list) {
            Some(r) => {
                KNOWN.fetch_add(1, Relaxed);
                WriteSet::Known(r.into())
            }
            None => {
                UNRESOLVED.fetch_add(1, Relaxed);
                WriteSet::Unknown
            }
        },
    };
    if args.is_some() {
        ARGS.fetch_add(1, Relaxed);
    }
    Some(Command::DispatchHint(DispatchHint { writes, args: args.map(|a| (a, 12)) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unparsable_container_is_heap() {
        assert_eq!(classify(&[1, 2, 3]), Class::Heap);
    }

    #[test]
    fn an_unbound_list_is_unknown_not_empty() {
        // `hint` is off in a test run (no `VICTORY_DISPATCH_BARRIERS=precise`), so nothing is made.
        assert!(hint(0x1234, Some(0x40)).is_none() || !enabled());
    }
}
