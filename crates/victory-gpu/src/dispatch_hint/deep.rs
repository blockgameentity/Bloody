//! `VICTORY_PRECISE_DEEP=1` (off by default): the exact write set of a compute program whose UAVs all
//! sit at fixed table slots, some past the 16 views the root scan reads. Such a program is
//! [`super::Class::Heap`] without the switch, so it ends a clamp span in front of every indirect
//! dispatch whose record lies in memory any UAV names.
//!
//! Two proofs, both complete or the dispatch stays the heap writer it was:
//!
//! * **[`prove`], once a program.** The container's resource list names only the *first* descriptor of
//!   a range, so it cannot rule out an indexed array. The machine code can: every instruction that
//!   writes title memory must be a buffer or image access whose descriptor the resource tracer (the one
//!   the translator emits from) finds at a constant offset of a root table, on every path, at the start
//!   of a slot the list names as a UAV. A computed index, a pointer store, a heap or root-address UAV, a
//!   counter half of a slot or anything the tracer refuses: no proof.
//! * **[`resolve`], once a dispatch.** Every one of those slots must hold a live buffer UAV inside the
//!   count its table was filled with, with its counter buffer resolved, over pages the title memory
//!   books know and show at no second address. The planner compares title addresses, so a write set
//!   with an alias would miss a record read through the other address. View and buffer are read under
//!   one lock (`descriptor::live`), pages and aliases of a range under one lock of the books
//!   (`phys_run::range_alone`): asked in two steps, a page unmapped in between looked mapped to the
//!   first and unaliased to the second.
//!
//! `VICTORY_PRECISE_DEEP=2` also takes a table no fill told the length of. The slots are the ones the program itself
//! loads, so whatever descriptor lies there is the one the GPU uses, inside the table or not; the length only refuses
//! a table known to be shorter. `.known_uncounted` counts the dispatches that needed it.
//!
//! What it shares with [`super::Class::Roots`]: tables and page mappings are read when the dispatch is
//! recorded, and a view is taken to bound its accesses to its resource.
//!
//! The first proof decodes and traces the whole program: ~0.1-0.3 s for a 60 KiB one. On the recording thread that ended a
//! load (w373: 216 programs, one after another, until the title's 30 s watchdog), so `worker` makes it on a thread of its
//! own, short programs first; `.pending` counts the dispatches recorded before their program's turn.
//!
//! Counters: `dispatch_hint.deep.known` and `.refused.<reason>` a dispatch, `.programs_proved` and
//! `.program_refused.<reason>` a program; the clamp passes saved are `indirect.clamp_deep_spared`.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use smallvec::SmallVec;
use victory_core::ab::live::Live;
use victory_shader::gfx10::Fields;
use victory_shader::ir::Exit;
use victory_shader::native::{NativeProgram, ResourceType, RootType};
use victory_shader::resource::Source;
use victory_vulkan::indirect_clamp::precise::Range;

use super::Class;
use crate::descriptor::View;
use crate::descriptor::live::view_and_buffers;
use crate::sharded::Sharded;

/// Bytes and dwords of a table slot.
const SLOT: u32 = 32;
const SLOT_DWORDS: u32 = SLOT / 4;
/// A longer range is not looked up: the books are asked page (64 KiB) by page, every dispatch.
const MOST: u64 = 64 << 20;

/// A UAV at a fixed place: descriptor `slot` of the table in root parameter `root`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Uav {
    pub root: u32,
    pub slot: u32,
}

/// What the environment asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Mode {
    /// Dispatches are resolved unless the in-run A/B says otherwise.
    on: bool,
    /// Programs are proved: `on`, or an arm of the in-run A/B may turn it on.
    prove: bool,
    /// A table of unknown length is taken (`=2`).
    uncounted: bool,
}

impl Mode {
    fn of(var: impl Fn(&str) -> Option<String>) -> Self {
        let set = |k: &str| var(k).is_some_and(|v| v.trim() == "1");
        // Under these the books or the roots of a list may describe another moment or another list.
        if set("VICTORY_ROOTS_GLOBAL") || set("VICTORY_XMEM_ALIAS_ASYNC") {
            return Self::default();
        }
        let value = var("VICTORY_PRECISE_DEEP").unwrap_or_default();
        let on = matches!(value.trim(), "1" | "2");
        let flipped = var(victory_core::ab::SWITCHES_ENV).is_some_and(|v| v.contains("VICTORY_PRECISE_DEEP="));
        // An arm can only say 0 or 1: to test `=2` make it the base, against an arm with 0.
        Self { on, prove: on || flipped, uncounted: value.trim() == "2" }
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| Mode::of(|k| std::env::var(k).ok()))
}

/// Whether this thread's dispatches are resolved now. Either way leaves the same state behind (the taint walk's
/// handoff is consumed), so the in-run A/B may flip it between lists.
fn on() -> bool {
    mode().prove && victory_core::ab::live::get(Live::PreciseDeep).unwrap_or(mode().on)
}

/// The class of a program the root scan cannot see all UAVs of. Asked once per program hash
/// (`super::CLASSES`), so the leaked slots are bounded by the title's programs.
pub(super) fn class(p: &NativeProgram) -> Class {
    if !mode().prove {
        return Class::Heap;
    }
    let proof: &'static Proof = Box::leak(Box::default());
    worker::ask(p.clone(), proof);
    Class::Deep(proof)
}

/// What [`prove`] said of a program, once `worker` came to it: its UAV slots, or `None` for a refused one. Until then
/// its dispatches stay the heap writers they were.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Proof(OnceLock<Option<Vec<Uav>>>);

impl Proof {
    fn settle(&self, p: &NativeProgram) {
        let uavs = match prove(p) {
            Ok(uavs) => {
                PROVED.add(1);
                Some(uavs)
            }
            Err(why) => {
                UNPROVED[why as usize].add(1);
                None
            }
        };
        let _ = self.0.set(uavs);
    }

    #[cfg(test)]
    pub(super) fn of(uavs: Option<Vec<Uav>>) -> Self {
        Self(OnceLock::from(uavs))
    }
}

/// Why a program's UAVs are not proved to sit at fixed table slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unproved {
    /// A UAV that is no table entry (heap, root address), or lies off a slot's start.
    NotTable,
    /// A UAV's table is no root parameter, or no UAV is named at all.
    NoTable,
    /// The code does not decode, jumps through a register, or has a descriptor the tracer refuses.
    Code,
    /// A write through a descriptor that is not at a constant slot the list names as a UAV.
    Unplaced,
    /// A write through an address, to GDS, or an access this does not know.
    Pointer,
}

const UNPROVED_REASONS: [&str; 5] = ["not_table", "no_table", "code", "unplaced", "pointer"];

/// Every UAV slot of `p`, or why its code may write through something else (see the module).
pub(super) fn prove(p: &NativeProgram) -> Result<Vec<Uav>, Unproved> {
    let mut named = BTreeSet::new();
    for u in p.used.iter().filter(|u| u.kind == ResourceType::Uav) {
        if u.root != RootType::Table || !u.table_offset_dwords.is_multiple_of(SLOT_DWORDS) {
            return Err(Unproved::NotTable);
        }
        let param = p
            .layout
            .iter()
            .find(|l| l.root == RootType::Table && l.user_data == u.user_data)
            .ok_or(Unproved::NoTable)?;
        named.insert(Uav { root: param.slot.into(), slot: u.table_offset_dwords / SLOT_DWORDS });
    }
    if named.is_empty() {
        return Err(Unproved::NoTable);
    }
    // The program as the translator sees it.
    let ir = victory_shader::spill::build(p).map_err(|_| Unproved::Code)?;
    if ir.blocks.iter().any(|b| b.exit == Exit::Indirect) {
        return Err(Unproved::Code);
    }
    let lanes = victory_shader::structure::structure(&ir).ok();
    let found = victory_shader::resource::track(&ir, &p.layout, p.stage, lanes.as_ref()).map_err(|_| Unproved::Code)?;
    for (b, block) in ir.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let writes = name.contains("store") || name.contains("atomic");
            match &inst.fields {
                Fields::Buffer { .. } | Fields::Image { .. } if writes => {
                    // The descriptor of a written resource (an image store has no sampler).
                    let mut sources = found.descriptors.iter().filter(|d| d.site == (b, i)).map(|d| &d.source).peekable();
                    let traced = sources.peek().is_some();
                    if !traced || !sources.all(|s| all_named(s, &found.scalar, p, &named)) {
                        return Err(Unproved::Unplaced);
                    }
                }
                Fields::Buffer { .. } | Fields::Image { .. } if reads(name) => {}
                Fields::Flat { .. } if name.contains("_load_") => {}
                Fields::Smem { .. } if !writes && !name.is_empty() => {}
                Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. } | Fields::Smem { .. } => {
                    return Err(Unproved::Pointer);
                }
                Fields::Ds { gds: true, .. } => return Err(Unproved::Pointer),
                _ => {}
            }
        }
    }
    Ok(named.into_iter().collect())
}

/// Whether every descriptor `source` can be is one of `named`; `false` when it can be none (a join of nothing).
fn all_named(
    source: &Source,
    scalar: &[(victory_shader::resource::Site, victory_shader::resource::Address)],
    p: &NativeProgram,
    named: &BTreeSet<Uav>,
) -> bool {
    let leaves = source.leaves();
    !leaves.is_empty() && leaves.into_iter().all(|leaf| place(leaf, scalar, p).is_some_and(|at| named.contains(&at)))
}

/// A buffer or image instruction that writes no title memory.
fn reads(name: &str) -> bool {
    ["_load", "_sample", "_gather", "_get_", "_bvh"].iter().any(|k| name.contains(k)) || name.ends_with("_inv")
}

/// The slot `source` is loaded from: a constant offset of a root table, at the slot's start.
fn place(
    source: &Source,
    scalar: &[(victory_shader::resource::Site, victory_shader::resource::Address)],
    p: &NativeProgram,
) -> Option<Uav> {
    let &Source::Loaded { load, first } = source else { return None };
    let (_, at) = scalar.iter().find(|s| s.0 == load)?;
    if at.dynamic.is_some() || at.register.is_some() {
        return None;
    }
    let param = p.layout.get(at.param).filter(|l| l.root == RootType::Table)?;
    let offset = at.offset.checked_add(u32::from(first) * 4)?;
    offset.is_multiple_of(SLOT).then_some(Uav { root: param.slot.into(), slot: offset / SLOT })
}

/// Why a dispatch of a proved program is still a heap writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// The table's root argument is not set (or no table address).
    Root,
    /// No fresh fill says how many slots the table has.
    NoCount,
    PastCount,
    Unreadable,
    /// The slot lies in a page the VRAM tiles watch: a read would take the fault path.
    Watched,
    /// The slot holds no record, or one of a view that is gone.
    NoView,
    /// Not an unordered buffer view of a live buffer.
    NotBuffer,
    /// The view reaches past its resource, or its element size is unknown.
    Extent,
    Counter,
    /// A range longer than [`MOST`].
    TooLong,
    /// The books do not show every page of a range (a hole, memory that is not theirs, no books).
    PagesUnknown,
    Aliased,
}

const REASONS: [&str; 12] = [
    "root",
    "no_count",
    "past_count",
    "unreadable",
    "watched",
    "no_view",
    "not_buffer",
    "extent",
    "counter",
    "too_long",
    "pages_unknown",
    "aliased",
];

static PROVED: Sharded = Sharded::new();
static UNPROVED: [Sharded; UNPROVED_REASONS.len()] = [const { Sharded::new() }; UNPROVED_REASONS.len()];
static PENDING: Sharded = Sharded::new();
static KNOWN: Sharded = Sharded::new();
static UNCOUNTED: Sharded = Sharded::new();
static WHY: [Sharded; REASONS.len()] = [const { Sharded::new() }; REASONS.len()];

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    if !mode().prove {
        return;
    }
    for (name, v) in [("programs_proved", &PROVED), ("pending", &PENDING), ("known", &KNOWN), ("known_uncounted", &UNCOUNTED)] {
        out.push((format!("dispatch_hint.deep.{name}"), v.get()));
    }
    for (name, v) in UNPROVED_REASONS.iter().zip(&UNPROVED) {
        out.push((format!("dispatch_hint.deep.program_refused.{name}"), v.get()));
    }
    for (name, v) in REASONS.iter().zip(&WHY) {
        out.push((format!("dispatch_hint.deep.refused.{name}"), v.get()));
    }
}

/// Everything the dispatch `list` is about to record can write, or `None`: treat it as a heap writer.
pub(super) fn writes(list: usize, proof: &Proof) -> Option<Arc<[Range]>> {
    if !on() {
        return None;
    }
    let Some(settled) = proof.0.get() else {
        PENDING.add(1);
        return None;
    };
    resolved(list, settled.as_deref()?)
}

fn resolved(list: usize, uavs: &[Uav]) -> Option<Arc<[Range]>> {
    let mut roots = SmallVec::new();
    crate::list::roots::parameters_into(list as crate::object::This, true, &mut roots);
    let missing = std::cell::Cell::new(false);
    let count = |table| length(crate::list::count_at(table), mode().uncounted, &missing);
    match resolve(uavs, &roots, count, |r| alone(r, crate::phys_run::range_alone)) {
        Ok(ranges) => {
            KNOWN.add(1);
            if missing.get() {
                UNCOUNTED.add(1);
            }
            crate::taint::discard_handoff(list);
            Some(ranges.into())
        }
        Err(why) => {
            WHY[why as usize].add(1);
            None
        }
    }
}

/// The slot count to hold a table to: the one its fill told, or with `uncounted` none at all (noted in `missing`).
fn length(told: Option<u64>, uncounted: bool, missing: &std::cell::Cell<bool>) -> Option<u64> {
    told.or_else(|| {
        uncounted.then(|| {
            missing.set(true);
            u64::MAX
        })
    })
}

/// The ranges `uavs` name through the root arguments `roots`: all of them, or why not. `count` is the
/// slot count of a table, `alone` whether no other title address shows a range.
pub(super) fn resolve(
    uavs: &[Uav],
    roots: &[(u32, u64)],
    count: impl Fn(u64) -> Option<u64>,
    alone: impl Fn(Range) -> Result<(), Why>,
) -> Result<Vec<Range>, Why> {
    let mut out: Vec<Range> = Vec::with_capacity(uavs.len());
    for u in uavs {
        let table = roots.iter().find(|r| r.0 == u.root).map(|r| r.1).ok_or(Why::Root)?;
        if table < 0x10000 || !table.is_multiple_of(SLOT.into()) {
            return Err(Why::Root);
        }
        if u64::from(u.slot) >= count(table).ok_or(Why::NoCount)? {
            return Err(Why::PastCount);
        }
        let at = table.checked_add(u64::from(u.slot) * u64::from(SLOT)).ok_or(Why::Unreadable)?;
        if crate::resource::readable_end(at).is_none_or(|end| end.saturating_sub(at) < SLOT.into()) {
            return Err(Why::Unreadable);
        }
        if !crate::devmem::host_may_read(at, SLOT.into()) {
            return Err(Why::Watched);
        }
        let (view, buffers) = view_and_buffers(at).ok_or(Why::NoView)?;
        for range in ranges_of(&view, buffers)?.into_iter().flatten() {
            if !out.contains(&range) {
                out.push(range);
            }
        }
    }
    out.iter().try_for_each(|&r| alone(r))?;
    Ok(out)
}

/// The whole buffer a UAV writes, and its counter's; `buffers`: those of the resources `view` names, read with it.
fn ranges_of(view: &View, buffers: [Option<Range>; 2]) -> Result<[Option<Range>; 2], Why> {
    let sound = |(at, len): Range| at >= 0x10000 && len != 0 && at.checked_add(len).is_some();
    let [data, counted] = buffers.map(|b| b.filter(|&r| sound(r)));
    match view {
        View::Unordered(_, counter, desc) => {
            let data = data.ok_or(Why::NotBuffer)?;
            if let Some(d) = desc {
                inside(d, data.1)?;
            }
            let counter = match counter {
                0 => None,
                _ => Some(counted.ok_or(Why::Counter)?),
            };
            Ok([Some(data), counter])
        }
        View::Placed(true, res, desc) if res[0] == 1 => {
            let data = (
                u64::from(desc[10]) | u64::from(desc[11]) << 32,
                u64::from(res[4]) | u64::from(res[5]) << 32,
            );
            if !sound(data) {
                return Err(Why::NotBuffer);
            }
            let desc = desc.first_chunk::<10>().ok_or(Why::NotBuffer)?;
            inside(desc, data.1)?;
            // A counter offset with no counter resource to look it up in.
            if desc[6] | desc[7] != 0 {
                return Err(Why::Counter);
            }
            Ok([Some(data), None])
        }
        _ => Err(Why::NotBuffer),
    }
}

/// Whether the buffer view `desc` (`D3D12_UNORDERED_ACCESS_VIEW_DESC`: format, dimension, first element,
/// count, stride, counter offset, flags) ends within `width` bytes.
fn inside(desc: &[u32; 10], width: u64) -> Result<(), Why> {
    if desc[1] != 1 {
        return Err(Why::NotBuffer);
    }
    let element = match (desc[5], desc[8] & 1) {
        (0, 1) => 4,
        (0, _) => crate::resource::element(desc[0]).filter(|e| e.1 == 1).ok_or(Why::Extent)?.0,
        (stride, _) => u64::from(stride),
    };
    (u64::from(desc[2]) | u64::from(desc[3]) << 32)
        .checked_add(desc[4].into())
        .and_then(|n| n.checked_mul(element))
        .filter(|&end| end <= width)
        .map(|_| ())
        .ok_or(Why::Extent)
}

/// Whether the pages of `range` are all in the books and shown nowhere else, inside `range` included. `look` answers
/// for the whole range from one state of the books, and is asked once: two answers may be of two states.
pub(super) fn alone(range: Range, look: impl FnOnce(u64, u64) -> Option<bool>) -> Result<(), Why> {
    if range.1 > MOST {
        return Err(Why::TooLong);
    }
    match look(range.0, range.1) {
        Some(true) => Ok(()),
        Some(false) => Err(Why::Aliased),
        None => Err(Why::PagesUnknown),
    }
}

pub(crate) mod stores;
mod worker;

#[cfg(test)]
mod tests;
