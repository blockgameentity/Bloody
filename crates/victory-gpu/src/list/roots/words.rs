//! The words a slice holds: each root argument as the device address a shader reads, the packed
//! inline constants and the heap words.

use smallvec::SmallVec;

use super::store::{ConstantSnapshot, MAX_CONSTANTS, Root, SLOTS, collect_roots};

/// First `u64` slot in the 1024-byte parameter slice that holds packed 32-bit
/// root constants (slots `0..64` are root parameter addresses/indices).
const CONSTANTS_BASE_SLOT: u32 = 64;

/// Total `u64` slots in one 1024-byte parameter slice.
const SLICE_U64_SLOTS: u32 = 128;

#[inline]
pub(super) fn content_of_with_bounds(address: u64, bounds: Option<(u64, u64)>) -> u64 {
    // A render target or depth view: the resource's bytes rather than the
    // record's. Only read where a record can be (`rtv_ranges`): most root
    // arguments are buffers, often in VRAM tiles a read would trap on.
    if !crate::rtv_ranges::may_hold_record_with_bounds(address, bounds) {
        return address;
    }
    content_of_slow(address)
}

#[cold]
fn content_of_slow(address: u64) -> u64 {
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

pub(super) fn content_of(address: u64) -> u64 {
    content_of_with_bounds(address, crate::rtv_ranges::bounds_snapshot())
}

/// The root arguments in force as the device addresses (and packed 32-bit root
/// constants in slots `64..128`) a shader reads, plus the bindless heap device
/// address (or `0` if none).
pub(super) fn device_words(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    precomputed_heap: Option<Option<(u32, u64)>>,
) -> (SmallVec<[(u32, u64); 16]>, u64) {
    let addrs = collect_roots(roots);
    device_words_addrs(&addrs, Some(roots), consts, precomputed_heap)
}

/// [`device_words`] over the already-collected active `(slot, address)` pairs (no 64-slot scan,
/// no intermediate `SmallVec`). `roots` is only consulted when `desc_heap` is active.
pub(super) fn device_words_addrs(
    addrs: &[(u32, u64)],
    roots: Option<&[Root; SLOTS]>,
    consts: &ConstantSnapshot,
    precomputed_heap: Option<Option<(u32, u64)>>,
) -> (SmallVec<[(u32, u64); 16]>, u64) {
    let const_slots: usize = if consts.is_empty() {
        0
    } else {
        consts
            .iter()
            .map(|(_, words)| words.len().min(MAX_CONSTANTS).div_ceil(2) + 1)
            .sum()
    };
    let mut words: SmallVec<[(u32, u64); 16]> =
        SmallVec::with_capacity(addrs.len() + const_slots + 2);
    let rtv_bounds = crate::rtv_ranges::bounds_snapshot();
    crate::resource::resolve_roots_into(
        addrs,
        |address| content_of_with_bounds(address, rtv_bounds),
        &mut words,
    );
    finish(words, roots, consts, precomputed_heap)
}

/// [`device_words`] the way it was before the per-thread ranges: both table lookups per slot.
#[cfg(test)]
pub(super) fn device_words_uncached(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    precomputed_heap: Option<Option<(u32, u64)>>,
) -> (SmallVec<[(u32, u64); 16]>, u64) {
    let words: SmallVec<[(u32, u64); 16]> = collect_roots(roots)
        .into_iter()
        .map(|(slot, address)| (slot, content_of(address)))
        .map(|(slot, at)| {
            let imported = crate::resource::import_at(at);
            crate::resource::note_published(slot, at, imported);
            (slot, crate::resource::device_address_of(at))
        })
        .collect();
    finish(words, Some(roots), consts, precomputed_heap)
}

fn finish(
    mut words: SmallVec<[(u32, u64); 16]>,
    roots: Option<&[Root; SLOTS]>,
    consts: &ConstantSnapshot,
    precomputed_heap: Option<Option<(u32, u64)>>,
) -> (SmallVec<[(u32, u64); 16]>, u64) {
    if !consts.is_empty() {
        pack_constants(consts, &mut words);
    }
    let heap = precomputed_heap.unwrap_or_else(super::super::heap_roots::word);
    let heap_dev = heap.map_or(0, |(_, dev)| dev);
    if let Some(h) = heap {
        words.push(h);
    }
    if let Some(roots) = roots {
        if victory_vulkan::desc_heap::asked_once() {
            words.extend(super::super::heap_index::for_publish(roots));
        }
    }
    (words, heap_dev)
}

/// Packs inline 32-bit root constants into `u64` slots `64..128` of the
/// parameter slice and writes each slot's starting `u64` index at `block[slot]`.
fn pack_constants(consts: &ConstantSnapshot, out: &mut SmallVec<[(u32, u64); 16]>) {
    if victory_blood::root_args_v2::enabled()
        && consts.len() <= SLOTS
        && std::mem::size_of::<(u32, u64)>() == 16
        && std::mem::align_of::<(u32, u64)>() == 8
    {
        let slot_off = std::mem::offset_of!((u32, u64), 0);
        let val_off = std::mem::offset_of!((u32, u64), 1);
        let slot_first = slot_off == 0 && val_off == 8;
        if slot_first || (val_off == 0 && slot_off == 8) {
            let mut slot_ids = [0u32; SLOTS];
            let mut slot_lens = [0u32; SLOTS];
            let mut max_out = 0usize;
            for (i, (slot, ws)) in consts.iter().enumerate() {
                slot_ids[i] = slot;
                slot_lens[i] = ws.len() as u32;
                max_out += ws.len().min(MAX_CONSTANTS).div_ceil(2) + 1;
            }
            let base = out.len();
            out.reserve(max_out);
            // SAFETY: `(u32, u64)` layout verified above (16 B, align 8, offsets (0,8) or (8,0)),
            // `out.reserve(max_out)` ensures room, and Blood writes both full 8-byte words.
            let n = unsafe {
                victory_blood::root_args_v2::pack_constants_pairs_raw(
                    &slot_ids[..consts.len()],
                    &slot_lens[..consts.len()],
                    consts.raw_words(),
                    out.as_mut_ptr().add(base).cast::<u64>(),
                    max_out,
                    slot_first,
                )
            };
            debug_assert!(n <= max_out);
            // SAFETY: Blood initialized `base..base + n`.
            unsafe { out.set_len(base + n) };
            return;
        }
    }
    if victory_blood::hooks_fast::enabled() && consts.len() >= 2 && consts.len() <= SLOTS {
        let mut slot_ids = [0u32; SLOTS];
        let mut slot_lens = [0u32; SLOTS];
        let mut max_out = 0usize;
        for (i, (slot, ws)) in consts.iter().enumerate() {
            slot_ids[i] = slot;
            slot_lens[i] = ws.len() as u32;
            max_out += ws.len().min(MAX_CONSTANTS).div_ceil(2) + 1;
        }
        let mut out_slots = SmallVec::<[u32; 64]>::with_capacity(max_out);
        let mut out_vals = SmallVec::<[u64; 64]>::with_capacity(max_out);
        out_slots.resize(max_out, 0);
        out_vals.resize(max_out, 0);
        let n = victory_blood::hooks_fast::root_pack_constants(
            &slot_ids[..consts.len()],
            &slot_lens[..consts.len()],
            consts.raw_words(),
            &mut out_slots,
            &mut out_vals,
        );
        out.reserve(n);
        for i in 0..n {
            out.push((out_slots[i], out_vals[i]));
        }
        return;
    }
    let mut cursor = CONSTANTS_BASE_SLOT;
    for (slot, words) in consts.iter() {
        let len = words.len().min(MAX_CONSTANTS);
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
