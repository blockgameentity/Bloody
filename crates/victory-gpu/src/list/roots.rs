//! The root arguments a title has set, as the addresses a shader reads.
//!
//! A console `SetGraphicsRootDescriptorTable`/`ShaderResourceView`/`Constant\
//! BufferView`/`UnorderedAccessView` states a *GPU address*, and the emitted
//! module reads it from a runtime array of `u64`s in descriptor set 0. So the
//! block behind that array must hold what the title set, or every address a
//! shader converts out of it is zero.
//!
//! Hotpath design (120+ FPS host CPU budget):
//! - All per-list state lives in one [`store::ListRoots`] entry, in one of
//!   [`store`]'s sharded maps (the Subrender job threads record lists side by
//!   side; one map behind one mutex was taken ~9 times a draw by all of them).
//! - Root descriptor tables are cached per list in [`TableStampCache`] keyed
//!   by a global descriptor-write generation so repeated binds of static
//!   tables do not rescan 256 descriptor slots per draw.
//! - `Set*Root*` calls mark the bind point dirty instead of eagerly publishing
//!   a parameter-ring slice and `BindDescriptorSets` on every slot; draws,
//!   dispatches, render-pass openings, and pipeline binds flush once via
//!   [`flush_if_dirty`] / [`ensure_published`].
//! - A publish resolves each slot's device address from the thread's own
//!   import ranges when they still hold (`resource::root_device_address`).

use super::table_cache;

mod last_constants;
pub(crate) mod owed;
mod store;
mod words;
pub(crate) use store::Root;
use std::sync::Arc;

use store::{ConstantSnapshot, ListMeta, MAX_CONSTANTS, SLOTS, collect_roots, collect_roots_masked, snapshot_constants, with_list};
use words::{content_of, device_words, device_words_addrs};

/// Which array a call names.
#[inline]
fn which(compute: bool) -> usize {
    usize::from(compute)
}

/// Log rate limit counted per thread (a shared counter was a contended line every recording
/// thread wrote on every call): `true` for this thread's calls `1..=first` and its powers of two.
#[inline]
fn say_on_this_thread(counter: &'static std::thread::LocalKey<std::cell::Cell<u64>>, first: u64) -> (bool, u64) {
    let n = counter.with(|c| {
        let n = c.get() + 1;
        c.set(n);
        n
    });
    (n <= first || n.is_power_of_two(), n)
}

#[cold]
fn log_root_argument(slot: u32, address: u64, set: u64) {
    tracing::info!(slot, address = format_args!("{address:#x}"), set, "a root argument");
}

fn exclude_table_if_needed(address: u64) {
    // `tiles_requested()` is backed by a `OnceLock<bool>` (no env lookup after first call).
    if !victory_vulkan::sparse_window::tiles_requested() {
        return;
    }
    const TABLE_BYTES: u64 = 8192;
    let pages = crate::phys::vram_tiles::host_pages(address, TABLE_BYTES);
    thread_local! {
        static FAST: std::cell::Cell<[(u64, u64); 4]> =
            const { std::cell::Cell::new([(u64::MAX, u64::MAX); 4]) };
        static SEEN: std::cell::RefCell<rustc_hash::FxHashSet<(u64, u64)>> = Default::default();
    }
    if FAST.with(|f| f.get().contains(&pages)) {
        return;
    }
    let fresh = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() >= 4096 {
            s.clear();
        }
        s.insert(pages)
    });
    FAST.with(|f| {
        let mut a = f.get();
        a.rotate_right(1);
        a[0] = pages;
        f.set(a);
    });
    if fresh {
        crate::phys::vram_tiles::exclude_host_range(address, TABLE_BYTES);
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
    thread_local! { static SET: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
    let (say, n) = say_on_this_thread(&SET, 12);
    if say {
        log_root_argument(slot, address, n);
    }
    let is_real_table = is_table && address >= 0x10000;
    if is_real_table {
        exclude_table_if_needed(address);
    }
    let at = slot as usize;
    let id = list as usize;
    let w = which(compute);
    let table_shared = if is_real_table || compute { super::table_shared::enabled() } else { false };
    let check_table = is_real_table && !table_shared;
    let cur_gen = if check_table { table_cache::generation() } else { 0 };
    let root = if address == 0 {
        Root::None
    } else {
        Root::Address(address)
    };
    let mut deferred = false;
    let needs_stamp = with_list(id, |lists| {
        let entry = lists.entry(id).or_default();
        if at < SLOTS {
            let bit = 1u64 << at;
            if is_real_table {
                if entry.table_mask[w] & bit == 0 {
                    entry.table_mask[w] |= bit;
                }
            } else if entry.table_mask[w] & bit != 0 {
                entry.table_mask[w] &= !bit;
            }
            if address != 0 {
                if entry.addr_mask[w] & bit == 0 {
                    entry.addr_mask[w] |= bit;
                }
            } else if entry.addr_mask[w] & bit != 0 {
                entry.addr_mask[w] &= !bit;
            }
            if entry.roots[w][at] != root || entry.meta.offset(w).is_none() {
                entry.roots[w][at] = root;
                entry.dirty[w] = true;
            }
            // A compute table set while the bind point binds nothing is owed, not stamped (`owed`).
            deferred = owed::note_set(entry, w, at, is_real_table && table_shared);
        }
        check_table && !entry.table_cache.contains(address, cur_gen)
    });
    if at < SLOTS {
        store::set_last(w, at, root);
    }
    if is_real_table && table_shared && !deferred {
        owed::stamp(address);
    }
    if needs_stamp && table_cache::stamp_table_slots(address) {
        with_list(id, |lists| {
            if let Some(entry) = lists.get_mut(&id) {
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
    let updated = with_list(id, |lists| {
        let entry = lists.entry(id).or_default();
        let was_const = entry.roots[w][at] == Root::Constants;
        if !was_const {
            entry.roots[w][at] = Root::Constants;
        }
        let bit = 1u64 << at;
        if entry.table_mask[w] & bit != 0 {
            entry.table_mask[w] &= !bit;
        }
        if entry.addr_mask[w] & bit != 0 {
            entry.addr_mask[w] &= !bit;
        }
        let (slot_buf, fresh) = match entry.constants[w].iter_mut().find(|(s, _)| *s == slot_u8) {
            Some((_, buf)) => (buf, false),
            None => {
                entry.constants[w].push((slot_u8, ([0u32; MAX_CONSTANTS], 0)));
                (&mut entry.constants[w].last_mut().expect("just pushed").1, true)
            }
        };
        let mut changed = !was_const || entry.meta.offset(w).is_none();
        if !was_const && !fresh {
            slot_buf.0[..usize::from(slot_buf.1).min(MAX_CONSTANTS)].fill(0);
            slot_buf.1 = 0;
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
        *slot_buf
    });
    store::set_last(w, at, Root::Constants);
    store::set_last_constants(w, slot_u8, &updated);
}

/// Invalidates cached stamped root tables for `list` (called on barriers,
/// syncs, and copies that could modify descriptors in GPU memory).
pub(crate) fn invalidate_tables_for(list: super::This) {
    let id = list as usize;
    with_list(id, |lists| {
        if let Some(entry) = lists.get_mut(&id) {
            entry.table_cache.invalidate();
        }
    });
}

/// Marks compute roots dirty and re-stamps bound compute descriptor tables on `list`
/// after `taint::on_dispatch` demotes VRAM tiles, before the dispatch flushes its roots.
pub(crate) fn refresh_compute_roots(list: super::This) {
    let id = list as usize;
    let mut tables = smallvec::SmallVec::<[u64; 8]>::new();
    with_list(id, |lists| {
        let Some(entry) = lists.get_mut(&id) else {
            return;
        };
        entry.dirty[1] = true;
        entry.table_cache.invalidate();
        let mut mask = entry.table_mask[1];
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Root::Address(addr) = entry.roots[1][slot]
                && addr >= 0x10000
            {
                tables.push(addr);
            }
        }
    });
    if super::table_shared::enabled() {
        for addr in tables {
            super::stamp_defer::ensure(addr);
        }
    } else {
        let cur_gen = table_cache::generation();
        for addr in tables {
            if table_cache::stamp_table_slots(addr) {
                with_list(id, |lists| {
                    if let Some(entry) = lists.get_mut(&id) {
                        entry.table_cache.insert(addr, cur_gen);
                    }
                });
            }
        }
    }
}

/// Clears all root arguments for `list` (called on `Reset`).
pub(crate) fn clear_list(list: super::This) {
    let id = list as usize;
    with_list(id, |lists| {
        lists.remove(&id);
    });
    carry::forget(id);
    crate::indirect_audit::clear_compute_list(id);
}

/// Binds `sig` as the graphics or compute root signature on `list`.
/// Per D3D12/D3D12X, re-binding the **same** signature is a no-op and preserves
/// existing root arguments & inline constants; only a different signature clears them.
pub(super) fn set_root_signature(list: super::This, compute: bool, sig: super::This) {
    let id = list as usize;
    let w = which(compute);
    let sig_id = sig as usize;
    with_list(id, |lists| {
        let entry = lists.entry(id).or_default();
        if entry.sigs[w] != sig_id {
            entry.sigs[w] = sig_id;
            entry.roots[w] = [Root::None; SLOTS];
            entry.addr_mask[w] = 0;
            entry.meta.clear_offset(w);
            entry.dirty[w] = false;
            entry.last_needs_sync[w] = true;
            entry.table_mask[w] = 0;
            entry.constants[w].clear();
            owed::forget(entry, w);
        }
    });
}

/// Clears the graphics or compute root arguments for `list` (root-sig change).
pub(crate) fn clear_kind(list: super::This, compute: bool) {
    let id = list as usize;
    let w = which(compute);
    with_list(id, |lists| {
        if let Some(entry) = lists.get_mut(&id) {
            entry.roots[w] = [Root::None; SLOTS];
            entry.addr_mask[w] = 0;
            entry.meta.clear_offset(w);
            entry.dirty[w] = false;
            entry.last_needs_sync[w] = true;
            entry.table_mask[w] = 0;
            entry.constants[w].clear();
            owed::forget(entry, w);
        }
    });
}

// Drops per-list root state when `list` is released.
pub(crate) use clear_list as drop_list;

/// Every set root argument, as `(slot, address)` pairs.
pub(crate) fn parameters(compute: bool) -> Vec<(u32, u64)> {
    collect_roots(&store::last(which(compute))).to_vec()
}

/// The root tables `list` itself set at this bind point (`(slot, address)`), falling back to
/// the global last-set snapshot when the list has none. `parameters` is whichever thread set a
/// root last: with several recording threads (the Subrender jobs) that is often another list's
/// (why `VICTORY_DUMP_IMAGES` of compute work found no images).
pub(crate) fn parameters_of(list: super::This, compute: bool) -> Vec<(u32, u64)> {
    let w = which(compute);
    let id = list as usize;
    let own = with_list(id, |lists| {
        lists.get(&id).map(|e| collect_roots_masked(&e.roots[w], e.addr_mask[w]).to_vec())
    })
    .unwrap_or_default();
    if own.is_empty() { parameters(compute) } else { own }
}

/// The roots `list` itself set at this bind point, with no fallback: a list that set nothing
/// names nothing (a fresh D3D12 list has no root arguments). Consumers that decide what a
/// dispatch/draw reads or writes (taint, the indirect audit, traces) must use this, not
/// [`parameters`]: that one is whichever thread set a root last, so with the Subrender jobs
/// recording side by side it named another list's tables. `VICTORY_ROOTS_GLOBAL=1` restores
/// the old global snapshot.
pub(crate) fn parameters_in(list: super::This, compute: bool) -> Vec<(u32, u64)> {
    static GLOBAL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    #[cold]
    fn init_global() -> bool {
        let on = std::env::var_os("VICTORY_ROOTS_GLOBAL").is_some_and(|v| v == "1");
        GLOBAL.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        on
    }
    let global = match GLOBAL.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_global(),
    };
    if global {
        return parameters(compute);
    }
    let w = which(compute);
    let id = list as usize;
    with_list(id, |lists| {
        lists.get(&id).map(|e| collect_roots_masked(&e.roots[w], e.addr_mask[w]).to_vec())
    })
    .unwrap_or_default()
}

/// Zero-alloc counterpart to [`parameters_in`]: clears `out` and fills it with `list`'s root
/// `(slot, address)` pairs, avoiding a heap allocation on the common <=16-slot path.
pub(crate) fn parameters_into(
    list: super::This,
    compute: bool,
    out: &mut smallvec::SmallVec<[(u32, u64); 16]>,
) {
    static GLOBAL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    #[cold]
    fn init_global() -> bool {
        let on = std::env::var_os("VICTORY_ROOTS_GLOBAL").is_some_and(|v| v == "1");
        GLOBAL.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        on
    }
    let global = match GLOBAL.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_global(),
    };
    out.clear();
    if global {
        let last = store::last(which(compute));
        out.extend_from_slice(&collect_roots(&last));
        return;
    }
    let w = which(compute);
    let id = list as usize;
    with_list(id, |lists| {
        if let Some(e) = lists.get(&id) {
            let mut mask = e.addr_mask[w];
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Root::Address(address) = e.roots[w][slot] {
                    out.push((slot as u32, address));
                }
            }
        }
    });
}

/// Stamps one 32-byte descriptor slot (see `table_cache::stamp_table_slots`).
pub(crate) use super::stamp::stamp_slot;

pub(crate) fn publish() -> u32 {
    let roots = store::last(0);
    let consts = store::last_constants(0, &roots);
    let (words, _) = device_words(&roots, &consts, None);
    publish_graphics_words(&roots, &consts, &words)
}

/// Publishes `list`'s root arguments only if dirty (or if the bindless heap
/// device address changed). Returns `Some(offset)` when a new parameter slice
/// was written and should be bound, or `None` when the previously bound slice
/// is still current.
pub(crate) fn flush_if_dirty(list: super::This, compute: bool) -> Option<u32> {
    let (result, _) = flush_inner(list, compute, true);
    if compute {
        stamp_trace::after_flush(list as usize, result.is_some());
        scratch_audit::after_flush(list as usize);
    }
    result
}

pub(crate) mod stamp_trace;
mod scratch_audit;

/// `pay`: a dispatch is about to read the roots, so the compute tables owed to it are stamped now
/// (`owed`); a pipeline bind's publish passes `false`: the tables it still names are about to be set again.
///
/// Returns `(published, current_offset)` so [`ensure_published`] avoids a second shard lock when clean.
fn flush_inner(list: super::This, compute: bool, pay: bool) -> (Option<u32>, Option<u32>) {
    super::heap_roots::flush_urgent();
    let id = list as usize;
    let w = which(compute);
    enum Action {
        Clean(u64, Option<u32>),
        Publish {
            addrs: smallvec::SmallVec<[(u32, u64); 16]>,
            has_roots: bool,
            consts: ConstantSnapshot,
            table_mask: u64,
            sync_last: bool,
            meta: Arc<ListMeta>,
        },
    }
    let mut due = smallvec::SmallVec::<[u64; 8]>::new();
    // Written only when `has_roots` is true (`needs_full_roots || sync_last`), avoiding both
    // the 1 KiB `Box::new` heap allocation (`mi_page_malloc_zero`) and untouched stack writes.
    let mut roots_buf = std::mem::MaybeUninit::<[Root; SLOTS]>::uninit();
    let action = with_list(id, |lists| {
        let Some(entry) = lists.get_mut(&id) else {
            return Action::Clean(0, None);
        };
        if pay && compute {
            owed::take_due(entry, &mut due);
        }
        let offset = entry.meta.offset(w);
        if entry.dirty[w] || offset.is_none() {
            entry.dirty[w] = false;
            let sync_last = entry.last_needs_sync[w];
            entry.last_needs_sync[w] = false;
            let addrs = collect_roots_masked(&entry.roots[w], entry.addr_mask[w]);
            let has_roots = sync_last
                || victory_vulkan::desc_heap::asked_once()
                || crate::frame_dump::active()
                || super::table_mirror::active();
            if has_roots {
                roots_buf.write(entry.roots[w]);
            }
            let consts = snapshot_constants(&entry.constants[w], &entry.roots[w]);
            Action::Publish {
                addrs,
                has_roots,
                consts,
                table_mask: entry.table_mask[w],
                sync_last,
                meta: Arc::clone(&entry.meta),
            }
        } else {
            Action::Clean(entry.meta.heap_dev(w), offset)
        }
    });
    if !due.is_empty() {
        owed::pay(due);
    }
    super::ei_phase::mark(super::ei_phase::Phase::FlushLists);
    match action {
        Action::Clean(last_heap, offset) => {
            if !super::heap_roots::needs_publish(last_heap) {
                return (None, offset);
            }
            let heap_word = super::heap_roots::word();
            let cur_heap = heap_word.map_or(0, |(_, dev)| dev);
            if cur_heap == last_heap {
                return (None, offset);
            }
            // Bindless heap base address changed: republish with the new word.
            let needs_full_roots = victory_vulkan::desc_heap::asked_once()
                || crate::frame_dump::active()
                || super::table_mirror::active();
            let (addrs, has_roots, consts, table_mask, meta) = with_list(id, |lists| {
                let Some(entry) = lists.get(&id) else {
                    if needs_full_roots {
                        roots_buf.write([Root::None; SLOTS]);
                    }
                    return (
                        smallvec::SmallVec::new(),
                        needs_full_roots,
                        ConstantSnapshot::new(),
                        0,
                        None,
                    );
                };
                let addrs = collect_roots_masked(&entry.roots[w], entry.addr_mask[w]);
                if needs_full_roots {
                    roots_buf.write(entry.roots[w]);
                }
                let consts = snapshot_constants(&entry.constants[w], &entry.roots[w]);
                (addrs, needs_full_roots, consts, entry.table_mask[w], Some(Arc::clone(&entry.meta)))
            });
            // SAFETY: `roots_buf` was written above iff `has_roots` is true.
            let roots = has_roots.then(|| unsafe { roots_buf.assume_init_ref() });
            let at = write_and_record(
                id,
                w,
                compute,
                &addrs,
                roots,
                &consts,
                table_mask,
                Some(heap_word),
                meta.as_deref(),
            );
            (Some(at), Some(at))
        }
        Action::Publish { addrs, has_roots, consts, table_mask, sync_last, meta } => {
            // SAFETY: `roots_buf` was written above iff `has_roots` is true.
            let roots = has_roots.then(|| unsafe { roots_buf.assume_init_ref() });
            if sync_last && let Some(r) = roots {
                store::set_last_all(w, r);
            }
            let at = write_and_record(
                id,
                w,
                compute,
                &addrs,
                roots,
                &consts,
                table_mask,
                None,
                Some(&meta),
            );
            (Some(at), Some(at))
        }
    }
}

/// Ensures `list`'s root arguments for `compute`/`graphics` are published and
/// returns the parameters-ring offset to bind (used by `SetPipelineState` and
/// topology rebinds, which always emit `BindDescriptorSets` after `BindPipeline`).
pub(crate) fn ensure_published(list: super::This, compute: bool) -> u32 {
    // Pipeline setup can still carry the previous shader’s tables. Trace only at dispatch.
    let (published, cached) = flush_inner(list, compute, false);
    published.or(cached).unwrap_or_else(|| offset_for(list, compute))
}

/// [`publish`] for `list` and `compute` root arguments.
#[allow(dead_code)]
pub(crate) fn publish_for(list: super::This, compute: bool) -> u32 {
    let id = list as usize;
    let w = which(compute);
    let (addrs, roots, consts, table_mask, meta) = with_list(id, |lists| match lists.get_mut(&id) {
        Some(entry) => {
            entry.dirty[w] = false;
            entry.last_needs_sync[w] = false;
            let addrs = collect_roots_masked(&entry.roots[w], entry.addr_mask[w]);
            let roots = entry.roots[w];
            let consts = snapshot_constants(&entry.constants[w], &roots);
            (addrs, roots, consts, entry.table_mask[w], Some(Arc::clone(&entry.meta)))
        }
        None => (smallvec::SmallVec::new(), [Root::None; SLOTS], ConstantSnapshot::new(), 0, None),
    });
    store::set_last_all(w, &roots);
    write_and_record(id, w, compute, &addrs, Some(&roots), &consts, table_mask, None, meta.as_deref())
}

#[allow(clippy::too_many_arguments)]
fn write_and_record(
    id: usize,
    w: usize,
    compute: bool,
    addrs: &[(u32, u64)],
    roots: Option<&[Root; SLOTS]>,
    consts: &ConstantSnapshot,
    table_mask: u64,
    precomputed_heap: Option<Option<(u32, u64)>>,
    meta: Option<&ListMeta>,
) -> u32 {
    let (words, heap_dev) = device_words_addrs(addrs, roots, consts, precomputed_heap);
    super::ei_phase::mark(super::ei_phase::Phase::FlushWords);
    #[cfg(test)]
    if tests::RECORDING.with(std::cell::Cell::get) {
        let fallback_roots;
        let check_roots = match roots {
            Some(r) => r,
            None => {
                fallback_roots = with_list(id, |lists| lists.get(&id).map_or([Root::None; SLOTS], |e| e.roots[w]));
                &fallback_roots
            }
        };
        let uncached = words::device_words_uncached(check_roots, consts, precomputed_heap).0.to_vec();
        tests::WRITTEN.with(|w| w.borrow_mut().push((compute, words.to_vec(), uncached)));
    }
    let at = if compute {
        let at = victory_vulkan::pipeline::write_compute_parameters(&words);
        COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
        // A dispatch's `[VIEWS]` used to read the entry a *graphics* publish left at this ring offset a
        // lap earlier (b16: CS_GenerateMaterialMasks "slot 110 = BC4 8x4" was another table's slot).
        if crate::frame_dump::active() && let Some(roots) = roots {
            crate::frame_dump::record_root_tables(at, frame_dump_tables(roots, consts));
            let slot1 = consts.iter().find(|(slot, _, _)| *slot == 1)
                .map(|(_, words, len)| &words[..usize::from(*len).min(words.len())]);
            crate::frame_dump::dispatches::record_constants(at, slot1);
        }
        at
    } else if let Some(roots) = roots {
        publish_graphics_words(roots, consts, &words)
    } else {
        publish_graphics_addrs(addrs, &words)
    };
    super::ei_phase::mark(super::ei_phase::Phase::FlushSlice);
    if let Some(meta) = meta {
        carry::note_cached(id, at, meta);
        meta.set_offset(w, at);
        meta.set_heap_dev(w, heap_dev);
    } else {
        carry::note(id, at);
        with_list(id, |lists| {
            let entry = lists.entry(id).or_default();
            entry.meta.set_offset(w, at);
            entry.meta.set_heap_dev(w, heap_dev);
        });
    }
    if super::table_mirror::active() && let Some(roots) = roots {
        mirror_tables(at, roots, table_mask);
    }
    at
}

/// `VICTORY_TABLE_MIRROR`: the tables of the slice just written at `at`, in root order, get a device-local copy.
fn mirror_tables(at: u32, roots: &[Root; SLOTS], mask: u64) {
    let mut tables = smallvec::SmallVec::<[(u32, u64); 8]>::new();
    let mut bits = mask;
    while bits != 0 && tables.len() < 8 {
        let slot = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if let Some(Root::Address(a)) = roots.get(slot).copied() {
            tables.push((slot as u32, a));
        }
    }
    super::table_mirror::after_publish(at, carry::slice_at(at), &tables);
}

/// `[r0, r1, r2]` host addresses of the root tables in force (the frame dump's `[VIEWS]`).
fn frame_dump_tables(roots: &[Root; SLOTS], consts: &ConstantSnapshot) -> [u64; 3] {
    let r2_val = match roots[2] {
        Root::Address(a) => a,
        Root::Constants => consts
            .iter()
            .find(|(slot, _, _)| *slot == 2)
            .map_or(0, |(_, w, _)| u64::from(w[0]) | (u64::from(w[1]) << 32)),
        Root::None => 0,
    };
    [
        match roots[0] { Root::Address(a) => a, _ => 0 },
        match roots[1] { Root::Address(a) => a, _ => 0 },
        r2_val,
    ]
}

fn log_graphics_publish(addrs: &[(u32, u64)]) {
    thread_local! { static SAID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
    let n = SAID.with(|c| {
        let n = c.get() + 1;
        c.set(n);
        n
    });
    if n <= 3 || n == 8 || n == 32 {
        let resolved: Vec<(u32, String)> = addrs
            .iter()
            .map(|(slot, at)| (*slot, format!("{:#x} -> {:#x}", at, content_of(*at))))
            .collect();
        tracing::warn!(publish = n, resolved = ?resolved, "root parameters at publish");
    }
    if n <= 4 || n.is_power_of_two() {
        tracing::info!(publishes = n, words = ?addrs, "the block a frame reads");
    }
}

fn publish_graphics_addrs(addrs: &[(u32, u64)], words: &[(u32, u64)]) -> u32 {
    log_graphics_publish(addrs);
    victory_vulkan::pipeline::write_parameters(words)
}

fn publish_graphics_words(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    words: &[(u32, u64)],
) -> u32 {
    log_graphics_publish(&collect_roots(roots));
    let at = victory_vulkan::pipeline::write_parameters(words);
    if crate::frame_dump::active() {
        crate::frame_dump::record_root_tables(at, frame_dump_tables(roots, consts));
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
    let roots = store::last(1);
    let consts = store::last_constants(1, &roots);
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
    let id = list as usize;
    let found = with_list(id, |lists| lists.get(&id).and_then(|e| e.meta.offset(which(compute))));
    found.unwrap_or_else(|| {
        if compute {
            COMPUTE_OFFSET.load(std::sync::atomic::Ordering::Relaxed)
        } else {
            victory_vulkan::pipeline::last_parameters_offset()
        }
    })
}

#[cfg(test)]
#[path = "roots_tests.rs"]
pub(in crate::list) mod tests;

#[cfg(test)]
mod bench;
pub(crate) mod carry;
mod mesh;

pub(crate) use mesh::publish_with;
