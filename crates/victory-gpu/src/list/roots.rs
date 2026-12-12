//! The root arguments a title has set, as the addresses a shader reads.
//!
//! A console `SetGraphicsRootDescriptorTable`/`ShaderResourceView`/`Constant\
//! BufferView`/`UnorderedAccessView` states a *GPU address*, and the emitted
//! module reads it from a runtime array of `u64`s in descriptor set 0. So the
//! block behind that array must hold what the title set, or every address a
//! shader converts out of it is zero.
//!
//! Hotpath design (120+ FPS host CPU budget):
//! - All per-list state lives in one [`ListRoots`] entry inside a single
//!   `FxHashMap<usize, ListRoots>` (replacing four separate SipHash maps and
//!   eliminating `retain()` scans on reset/signature change).
//! - Root descriptor tables are cached per list in [`TableStampCache`] keyed
//!   by a global descriptor-write generation so repeated binds of static
//!   tables do not rescan 256 descriptor slots per draw.
//! - `Set*Root*` calls mark the bind point dirty instead of eagerly publishing
//!   a parameter-ring slice and `BindDescriptorSets` on every slot; draws,
//!   dispatches, render-pass openings, and pipeline binds flush once via
//!   [`flush_if_dirty`] / [`ensure_published`].

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::table_cache::{self, TableStampCache};

/// The most root parameters any signature here declares: a console signature
/// has at most 64, and a block of 64 addresses is 512 bytes.
const SLOTS: usize = 64;

/// Maximum 32-bit constants in a single root parameter slot (D3D12's hard
/// limit for an entire root signature is 64 dwords).
const MAX_CONSTANTS: usize = 64;

/// First `u64` slot in the 1024-byte parameter slice that holds packed 32-bit
/// root constants (slots `0..64` are root parameter addresses/indices).
const CONSTANTS_BASE_SLOT: u32 = 64;

/// Total `u64` slots in one 1024-byte parameter slice.
const SLICE_U64_SLOTS: u32 = 128;

type ConstantSlot = ([u32; MAX_CONSTANTS], u8);
type ConstantList = SmallVec<[(u8, ConstantSlot); 2]>;
type ConstantSnapshot = SmallVec<[(u32, [u32; MAX_CONSTANTS], u8); 4]>;

/// What a root argument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Root {
    /// Not set.
    None,
    /// The address of a buffer, view or descriptor table.
    Address(u64),
    /// Inline 32-bit root constants (`Set*Root32BitConstant(s)`), stored in
    /// `ListRoots::constants`.
    Constants,
}

/// Consolidated per-command-list root state (`[0]` graphics, `[1]` compute).
struct ListRoots {
    roots: [[Root; SLOTS]; 2],
    constants: [ConstantList; 2],
    offsets: [Option<u32>; 2],
    dirty: [bool; 2],
    heap_dev: [u64; 2],
    sigs: [usize; 2],
    table_cache: TableStampCache,
}

impl Default for ListRoots {
    fn default() -> Self {
        Self {
            roots: [[Root::None; SLOTS]; 2],
            constants: [ConstantList::new(), ConstantList::new()],
            offsets: [None, None],
            dirty: [false, false],
            heap_dev: [0, 0],
            sigs: [0, 0],
            table_cache: TableStampCache::default(),
        }
    }
}

struct Tables {
    lists: FxHashMap<usize, ListRoots>,
    /// Most recent graphics/compute snapshot for [`publish`] (`queue.rs`) and
    /// [`parameters`] (`frame_dump`).
    last: [[Root; SLOTS]; 2],
    last_constants: [ConstantList; 2],
}

impl Tables {
    fn new() -> Self {
        Self {
            lists: FxHashMap::default(),
            last: [[Root::None; SLOTS]; 2],
            last_constants: [ConstantList::new(), ConstantList::new()],
        }
    }
}

/// The graphics and compute root arguments in force, per command list.
static ROOTS: Mutex<Option<Tables>> = Mutex::new(None);

fn with_tables<R>(f: impl FnOnce(&mut Tables) -> R) -> R {
    let mut guard = ROOTS.lock();
    f(guard.get_or_insert_with(Tables::new))
}

/// Which array a call names.
#[inline]
fn which(compute: bool) -> usize {
    usize::from(compute)
}

fn upsert_constant(list: &mut ConstantList, slot: u8, value: ConstantSlot) {
    if let Some((_, existing)) = list.iter_mut().find(|(s, _)| *s == slot) {
        *existing = value;
    } else {
        list.push((slot, value));
    }
}

/// Records `address` at `slot` for `list` (`is_table` only for
/// `Set*RootDescriptorTable`), refusing a slot past the block.
pub(crate) fn set_for(
    list: super::This,
    compute: bool,
    slot: u32,
    address: u64,
    is_table: bool,
) {
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SET: AtomicU64 = AtomicU64::new(0);
        let n = SET.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 12 || n.is_power_of_two() {
            tracing::info!(
                slot,
                address = format_args!("{address:#x}"),
                set = n,
                "a root argument"
            );
        }
    }
    let at = slot as usize;
    let id = list as usize;
    let w = which(compute);
    let check_table = is_table && address >= 0x10000 && !super::table_shared::enabled();
    let cur_gen = if check_table { table_cache::generation() } else { 0 };
    let root = if address == 0 {
        Root::None
    } else {
        Root::Address(address)
    };
    let needs_stamp = with_tables(|t| {
        let entry = t.lists.entry(id).or_default();
        if at < SLOTS {
            if entry.roots[w][at] != root || entry.offsets[w].is_none() {
                entry.roots[w][at] = root;
                entry.dirty[w] = true;
            }
            t.last[w][at] = root;
        }
        check_table && !entry.table_cache.contains(address, cur_gen)
    });
    if is_table && address >= 0x10000 && super::table_shared::enabled() { super::table_shared::ensure(address) }
    if needs_stamp && table_cache::stamp_table_slots(address) {
        with_tables(|t| {
            if let Some(entry) = t.lists.get_mut(&id) {
                entry.table_cache.insert(address, cur_gen);
            }
        });
    }
}

/// Records `address` at `slot` (legacy/test wrapper without a list handle).
#[allow(dead_code)]
pub(crate) fn set(compute: bool, slot: u32, address: u64) {
    set_for(std::ptr::null(), compute, slot, address, false);
}

/// Records inline 32-bit root constants at `(slot, offset..)` for `list`.
pub(crate) fn set_constants_for(
    list: super::This,
    compute: bool,
    slot: u32,
    offset: u32,
    values: &[u32],
) {
    let at = slot as usize;
    if at >= SLOTS || values.is_empty() {
        return;
    }
    let id = list as usize;
    let w = which(compute);
    let slot_u8 = slot as u8;
    with_tables(|t| {
        let entry = t.lists.entry(id).or_default();
        let was_const = entry.roots[w][at] == Root::Constants;
        entry.roots[w][at] = Root::Constants;
        t.last[w][at] = Root::Constants;
        let slot_buf = match entry.constants[w].iter_mut().find(|(s, _)| *s == slot_u8) {
            Some((_, buf)) => buf,
            None => {
                entry.constants[w].push((slot_u8, ([0u32; MAX_CONSTANTS], 0)));
                &mut entry.constants[w].last_mut().expect("just pushed").1
            }
        };
        let mut changed = !was_const || entry.offsets[w].is_none();
        if !was_const {
            *slot_buf = ([0u32; MAX_CONSTANTS], 0);
        }
        let start = offset as usize;
        for (i, &v) in values.iter().enumerate() {
            let idx = start.saturating_add(i);
            if idx >= MAX_CONSTANTS {
                break;
            }
            if slot_buf.0[idx] != v {
                slot_buf.0[idx] = v;
                changed = true;
            }
            let new_len = slot_buf.1.max((idx + 1) as u8);
            if new_len != slot_buf.1 {
                slot_buf.1 = new_len;
                changed = true;
            }
        }
        if changed {
            entry.dirty[w] = true;
        }
        let updated = *slot_buf;
        upsert_constant(&mut t.last_constants[w], slot_u8, updated);
    });
}

/// Invalidates cached stamped root tables for `list` (called on barriers,
/// syncs, and copies that could modify descriptors in GPU memory).
pub(crate) fn invalidate_tables_for(list: super::This) {
    let id = list as usize;
    with_tables(|t| {
        if let Some(entry) = t.lists.get_mut(&id) {
            entry.table_cache.invalidate();
        }
    });
}

/// Clears all root arguments for `list` (called on `Reset`).
pub(crate) fn clear_list(list: super::This) {
    let id = list as usize;
    with_tables(|t| {
        t.lists.remove(&id);
        carry::forget(id);
    });
}

/// Binds `sig` as the graphics or compute root signature on `list`.
/// Per D3D12/D3D12X, re-binding the **same** signature is a no-op and preserves
/// existing root arguments & inline constants; only a different signature clears them.
pub(super) fn set_root_signature(list: super::This, compute: bool, sig: super::This) {
    let id = list as usize;
    let w = which(compute);
    let sig_id = sig as usize;
    with_tables(|t| {
        let entry = t.lists.entry(id).or_default();
        if entry.sigs[w] != sig_id {
            entry.sigs[w] = sig_id;
            entry.roots[w] = [Root::None; SLOTS];
            entry.offsets[w] = None;
            entry.dirty[w] = false;
            entry.constants[w].clear();
        }
    });
}

/// Clears the graphics or compute root arguments for `list` (root-sig change).
pub(crate) fn clear_kind(list: super::This, compute: bool) {
    let id = list as usize;
    let w = which(compute);
    with_tables(|t| {
        if let Some(entry) = t.lists.get_mut(&id) {
            entry.roots[w] = [Root::None; SLOTS];
            entry.offsets[w] = None;
            entry.dirty[w] = false;
            entry.constants[w].clear();
        }
    });
}

// Drops per-list root state when `list` is released.
pub(crate) use clear_list as drop_list;

/// Every set root argument, as `(slot, address)` pairs.
pub(crate) fn parameters(compute: bool) -> Vec<(u32, u64)> {
    let roots = with_tables(|t| t.last[which(compute)]);
    collect_roots(&roots).to_vec()
}

/// [`parameters`] without a heap allocation: a signature has at most 64
/// slots and a draw sets a handful.
fn collect_roots(roots: &[Root; SLOTS]) -> SmallVec<[(u32, u64); 16]> {
    roots
        .iter()
        .enumerate()
        .filter_map(|(slot, root)| match root {
            Root::None | Root::Constants => None,
            Root::Address(address) => Some((slot as u32, *address)),
        })
        .collect()
}

fn snapshot_constants(consts: &ConstantList, roots: &[Root; SLOTS]) -> ConstantSnapshot {
    let mut out = ConstantSnapshot::new();
    for &(slot, (words, len)) in consts {
        if roots[usize::from(slot)] == Root::Constants && len > 0 {
            out.push((u32::from(slot), words, len));
        }
    }
    out
}

/// Stamps one 32-byte descriptor slot (see `table_cache::stamp_table_slots`).
pub(crate) use super::stamp::stamp_slot;

fn content_of(address: u64) -> u64 {
    // A render target or depth view: the resource's bytes rather than the
    // record's.
    if let Some(record) = crate::descriptor::rtv_record(address)
        .or_else(|| crate::descriptor::dsv_record(address))
    {
        if let Some(at) = crate::resource::buffer_address(record.resource) {
            return at;
        }
    }
    // Descriptor tables keep their table base address and get their slots'
    // resolved device addresses stamped at +16 per 32-byte slot.
    address
}

pub(crate) fn publish() -> u32 {
    let (roots, consts) = with_tables(|t| {
        let roots = t.last[0];
        let consts = snapshot_constants(&t.last_constants[0], &roots);
        (roots, consts)
    });
    let (words, _) = device_words(&roots, &consts, None);
    publish_graphics_words(&roots, &consts, &words)
}

/// Publishes `list`'s root arguments only if dirty (or if the bindless heap
/// device address changed). Returns `Some(offset)` when a new parameter slice
/// was written and should be bound, or `None` when the previously bound slice
/// is still current.
pub(crate) fn flush_if_dirty(list: super::This, compute: bool) -> Option<u32> {
    let id = list as usize;
    let w = which(compute);
    enum Action {
        Clean(u64),
        Publish([Root; SLOTS], ConstantSnapshot),
    }
    let action = with_tables(|t| {
        let Some(entry) = t.lists.get_mut(&id) else {
            return Action::Clean(0);
        };
        if entry.dirty[w] || entry.offsets[w].is_none() {
            entry.dirty[w] = false;
            let roots = entry.roots[w];
            t.last[w] = roots;
            let consts = snapshot_constants(&entry.constants[w], &roots);
            Action::Publish(roots, consts)
        } else {
            Action::Clean(entry.heap_dev[w])
        }
    });
    match action {
        Action::Clean(last_heap) => {
            if !super::heap_roots::needs_publish(last_heap) {
                return None;
            }
            let heap_word = super::heap_roots::word();
            let cur_heap = heap_word.map_or(0, |(_, dev)| dev);
            if cur_heap == last_heap {
                return None;
            }
            // Bindless heap base address changed: republish with the new word.
            let (roots, consts) = with_tables(|t| {
                let Some(entry) = t.lists.get(&id) else {
                    return ([Root::None; SLOTS], ConstantSnapshot::new());
                };
                let roots = entry.roots[w];
                let consts = snapshot_constants(&entry.constants[w], &roots);
                (roots, consts)
            });
            Some(write_and_record(id, w, compute, &roots, &consts, Some(heap_word)))
        }
        Action::Publish(roots, consts) => {
            Some(write_and_record(id, w, compute, &roots, &consts, None))
        }
    }
}

/// Ensures `list`'s root arguments for `compute`/`graphics` are published and
/// returns the parameters-ring offset to bind (used by `SetPipelineState` and
/// topology rebinds, which always emit `BindDescriptorSets` after `BindPipeline`).
pub(crate) fn ensure_published(list: super::This, compute: bool) -> u32 {
    flush_if_dirty(list, compute).unwrap_or_else(|| offset_for(list, compute))
}

/// [`publish`] for `list` and `compute` root arguments.
#[allow(dead_code)]
pub(crate) fn publish_for(list: super::This, compute: bool) -> u32 {
    let id = list as usize;
    let w = which(compute);
    let (roots, consts) = with_tables(|t| {
        let (roots, consts) = match t.lists.get_mut(&id) {
            Some(entry) => {
                entry.dirty[w] = false;
                let roots = entry.roots[w];
                let consts = snapshot_constants(&entry.constants[w], &roots);
                (roots, consts)
            }
            None => ([Root::None; SLOTS], ConstantSnapshot::new()),
        };
        t.last[w] = roots;
        (roots, consts)
    });
    write_and_record(id, w, compute, &roots, &consts, None)
}

fn write_and_record(
    id: usize,
    w: usize,
    compute: bool,
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    precomputed_heap: Option<Option<(u32, u64)>>,
) -> u32 {
    let (words, heap_dev) = device_words(roots, consts, precomputed_heap);
    let at = if compute {
        let at = victory_vulkan::pipeline::write_compute_parameters(&words);
        COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
        at
    } else {
        publish_graphics_words(roots, consts, &words)
    };
    carry::note(id, at);
    with_tables(|t| {
        let entry = t.lists.entry(id).or_default();
        entry.offsets[w] = Some(at);
        entry.heap_dev[w] = heap_dev;
    });
    at
}

fn publish_graphics_words(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    words: &[(u32, u64)],
) -> u32 {
    {
        use std::sync::atomic::{AtomicU64, Ordering as O};
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, O::Relaxed) + 1;
        if n <= 3 || n == 8 || n == 32 {
            let all = collect_roots(roots);
            let resolved: Vec<(u32, String)> = all
                .iter()
                .map(|(slot, at)| (*slot, format!("{:#x} -> {:#x}", at, content_of(*at))))
                .collect();
            tracing::warn!(publish = n, resolved = ?resolved, "root parameters at publish");
        }
    }
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            let all = collect_roots(roots);
            tracing::info!(publishes = n, words = ?all, "the block a frame reads");
        }
    }
    let at = victory_vulkan::pipeline::write_parameters(words);
    if crate::frame_dump::active() {
        let r2_val = match roots[2] {
            Root::Address(a) => a,
            Root::Constants => consts
                .iter()
                .find(|(slot, _, _)| *slot == 2)
                .map_or(0, |(_, w, _)| u64::from(w[0]) | (u64::from(w[1]) << 32)),
            Root::None => 0,
        };
        let r012 = [
            match roots[0] { Root::Address(a) => a, _ => 0 },
            match roots[1] { Root::Address(a) => a, _ => 0 },
            r2_val,
        ];
        crate::frame_dump::record_root_tables(at, r012);
        if let Some((_, cwords, _)) = consts.iter().find(|(slot, _, _)| *slot == 4) {
            crate::frame_dump::record_root_constants_slot4(at, [cwords[0], cwords[1]]);
        } else if let Root::Address(addr) = roots[4] {
            crate::frame_dump::record_root_address_slot4(at, addr);
        }
    }
    at
}

/// The compute root arguments' slice, written by [`publish_compute`]: what a
/// compute bind re-binds its sets at.
static COMPUTE_OFFSET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// [`publish`] for the compute root arguments: a slice of its own, so a
/// dispatch reads what `SetComputeRoot*` stated and a draw does not.
#[allow(dead_code)]
pub(crate) fn publish_compute() -> u32 {
    let (roots, consts) = with_tables(|t| {
        let roots = t.last[1];
        let consts = snapshot_constants(&t.last_constants[1], &roots);
        (roots, consts)
    });
    let (words, _) = device_words(&roots, &consts, None);
    let at = victory_vulkan::pipeline::write_compute_parameters(&words);
    COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
    at
}

/// The slice the compute root arguments in force were last written to.
#[allow(dead_code)]
pub(crate) fn compute_offset() -> u32 {
    COMPUTE_OFFSET.load(std::sync::atomic::Ordering::Relaxed)
}

/// The last parameters-ring slice published for `list` at `compute`/`graphics`,
/// falling back to the global offset only if `list` has not published yet.
pub(crate) fn offset_for(list: super::This, compute: bool) -> u32 {
    let found = with_tables(|t| {
        t.lists
            .get(&(list as usize))
            .and_then(|e| e.offsets[which(compute)])
    });
    found.unwrap_or_else(|| {
        if compute {
            COMPUTE_OFFSET.load(std::sync::atomic::Ordering::Relaxed)
        } else {
            victory_vulkan::pipeline::last_parameters_offset()
        }
    })
}

/// The root arguments in force as the device addresses (and packed 32-bit root
/// constants in slots `64..128`) a shader reads, plus the bindless heap device
/// address (or `0` if none).
fn device_words(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    precomputed_heap: Option<Option<(u32, u64)>>,
) -> (SmallVec<[(u32, u64); 16]>, u64) {
    let mut words: SmallVec<[(u32, u64); 16]> = collect_roots(roots)
        .into_iter()
        .map(|(slot, address)| (slot, content_of(address)))
        .map(|(slot, at)| {
            let imported = crate::resource::import_at(at);
            crate::resource::note_published(slot, at, imported);
            (slot, crate::resource::device_address_of(at))
        })
        .collect();
    pack_constants(consts, &mut words);
    let heap = precomputed_heap.unwrap_or_else(super::heap_roots::word);
    let heap_dev = heap.map_or(0, |(_, dev)| dev);
    words.extend(heap);
    words.extend(super::heap_index::for_publish(roots));
    (words, heap_dev)
}

/// Packs inline 32-bit root constants into `u64` slots `64..128` of the
/// parameter slice and writes each slot's starting `u64` index at `block[slot]`.
fn pack_constants(consts: &ConstantSnapshot, out: &mut SmallVec<[(u32, u64); 16]>) {
    let mut cursor = CONSTANTS_BASE_SLOT;
    for &(slot, ref words, len) in consts {
        let len = usize::from(len).min(MAX_CONSTANTS);
        let pairs = (len as u32).div_ceil(2);
        if pairs == 0 || cursor + pairs > SLICE_U64_SLOTS {
            continue;
        }
        out.push((slot, u64::from(cursor)));
        for p in 0..pairs as usize {
            let lo = words[p * 2];
            let hi = if p * 2 + 1 < len { words[p * 2 + 1] } else { 0 };
            out.push((cursor + p as u32, u64::from(lo) | (u64::from(hi) << 32)));
        }
        cursor += pairs;
    }
}

#[cfg(test)]
#[path = "roots_tests.rs"]
mod tests;

pub(crate) mod carry;
mod mesh;
pub(crate) use mesh::publish_with;
