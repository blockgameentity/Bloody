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
use super::stamp_stall::{self, Phase};

mod bind_lazy;
pub(crate) mod blood;
mod ei_flush_fast;
pub(crate) mod fast_v3;
mod last_constants;
pub(super) use ei_flush_fast::{enabled as ei_flush_fast_enabled, reuse_count_span};
pub(crate) mod owed;
pub(crate) mod sampler_heap;
pub(in crate::list) mod store;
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

mod set;
mod set_fast;
mod slice_same;
pub(crate) use set::{invalidate_tables_for, refresh_compute_roots, set_constants_for, set_for};
#[allow(unused_imports)]
pub(crate) use set::set;

/// Clears all root arguments for `list` (called on `Release`).
pub(crate) fn clear_list(list: super::This) {
    let id = list as usize;
    set_fast::invalidate_list(id);
    with_list(id, |lists| {
        if let Some(entry) = lists.remove(&id) {
            entry.meta.mark_reset();
        }
    });
    crate::indirect_audit::clear_compute_list(id);
}

/// Resets `list`'s root state in place (called on `Reset`), avoiding `FxHashMap`
/// churn and `Arc<ListMeta>` reallocation when `meta` is unshared.
pub(crate) fn reset_list(list: super::This) {
    let id = list as usize;
    set_fast::invalidate_list(id);
    with_list(id, |lists| {
        if let Some(entry) = lists.get_mut(&id) {
            if entry.pristine {
                return;
            }
            entry.meta.mark_reset();
            owed::forget(entry, 1);
            entry.roots = [[Root::None; SLOTS]; 2];
            entry.addr_mask = [0, 0];
            entry.constants[0].clear();
            entry.constants[1].clear();
            entry.dirty = [false, false];
            entry.last_needs_sync = [false, false];
            entry.sigs = [0, 0];
            entry.table_mask = [0, 0];
            entry.table_cache.invalidate();
            entry.compute_dead = false;
            entry.pristine = true;
            if Arc::strong_count(&entry.meta) == 1 {
                entry.meta.reset();
            } else {
                entry.meta.clear_offset(0);
                entry.meta.clear_offset(1);
                entry.meta = Arc::new(ListMeta::new());
            }
        }
    });
    crate::indirect_audit::clear_compute_list(id);
}

/// Binds `sig` as the graphics or compute root signature on `list`.
/// Per D3D12/D3D12X, re-binding the **same** signature is a no-op and preserves
/// existing root arguments & inline constants; only a different signature clears them.
pub(super) fn set_root_signature(list: super::This, compute: bool, sig: super::This) {
    let id = list as usize;
    let w = which(compute);
    let sig_id = sig as usize;
    if w == 0 {
        set_fast::invalidate_list(id);
    }
    with_list(id, |lists| {
        let entry = if sig_id == 0 {
            let Some(entry) = lists.get_mut(&id).filter(|e| !e.pristine) else {
                return;
            };
            entry
        } else {
            let entry = lists.entry(id).or_default();
            entry.pristine = false;
            entry
        };
        if entry.sigs[w] != sig_id {
            entry.sigs[w] = sig_id;
            entry.roots[w] = [Root::None; SLOTS];
            entry.addr_mask[w] = 0;
            entry.meta.clear_offset(w);
            if w == 1 {
                entry.meta.bump_root_ver();
            }
            entry.dirty[w] = false;
            entry.last_needs_sync[w] = true;
            entry.table_mask[w] = 0;
            entry.constants[w].clear();
            owed::forget(entry, w);
        }
    });
}

/// Clears the graphics or compute root arguments for `list` (root-sig change).
#[cfg(test)]
pub(crate) fn clear_kind(list: super::This, compute: bool) {
    let id = list as usize;
    let w = which(compute);
    if w == 0 {
        set_fast::invalidate_list(id);
    }
    with_list(id, |lists| {
        if let Some(entry) = lists.get_mut(&id) {
            entry.roots[w] = [Root::None; SLOTS];
            entry.addr_mask[w] = 0;
            entry.meta.clear_offset(w);
            if w == 1 {
                entry.meta.bump_root_ver();
            }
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

/// The root constants `list` has set, without their slots.
pub(super) fn constants_of(list: super::This, compute: bool) -> Vec<u32> {
    let (w, id) = (which(compute), list as usize);
    let kept = with_list(id, |lists| lists.get(&id).map(|e| snapshot_constants(&e.constants[w], &e.roots[w])));
    kept.map_or_else(Vec::new, |kept| kept.iter().flat_map(|(_, words)| words.iter().copied()).collect())
}

/// The roots and constants set last on any list at `w`, and the words of a slice of them. A slice that belongs to
/// no list names no sampler heap: a list that set one always writes a slice of its own before it draws.
fn last_words(w: usize) -> ([Root; SLOTS], ConstantSnapshot, smallvec::SmallVec<[(u32, u64); 16]>) {
    let roots = store::last(w);
    let consts = store::last_constants(w, &roots);
    let (words, _) = device_words(&roots, &consts, None);
    (roots, consts, words)
}

pub(crate) fn publish() -> u32 {
    let (roots, consts, words) = last_words(0);
    publish_graphics_words(&roots, &consts, &words)
}

/// Publishes `list`'s root arguments only if dirty (or if the bindless heap
/// device address changed). Returns `Some(offset)` when a new parameter slice
/// was written and should be bound (also when a placed sampler heap moved), or `None` when the previously bound slice
/// is still current.
pub(crate) fn flush_if_dirty(list: super::This, compute: bool) -> Option<u32> {
    let (result, _) = flush_inner(list, compute, true, true);
    result
}

pub(crate) mod stamp_trace;
mod trace_memo;
mod scratch_audit;

// One recording thread at a time owns a given list. Cache only the small shared metadata,
// never a pointer into the movable shard map. Other recording threads can invalidate it.
thread_local! {
    static LAST_LIST: std::cell::RefCell<Option<(usize, Arc<ListMeta>)>> = const { std::cell::RefCell::new(None) };
}

#[inline]
fn cached(id: usize, w: usize, pay: bool) -> Option<(u32, u64, sampler_heap::Published)> {
    use std::sync::atomic::Ordering::Acquire;
    LAST_LIST.with(|last| {
        let last = last.borrow();
        let (key, meta) = last.as_ref()?;
        if *key != id || !meta.clean[w].load(Acquire)
            || (pay && w == 1 && meta.owes_tables.load(Acquire))
        {
            return None;
        }
        Some((meta.offset(w)?, meta.heap_dev(w), sampler_heap::Published::of(meta, w)))
    })
}

/// `pay`: a dispatch is about to read the roots, so the compute tables owed to it are stamped now
/// (`owed`); a pipeline bind's publish passes `false`: the tables it still names are about to be set again.
///
/// Returns `(published, current_offset)` so [`ensure_published`] avoids a second shard lock when clean.
fn flush_inner(list: super::This, compute: bool, pay: bool, run_hooks: bool) -> (Option<u32>, Option<u32>) {
    super::heap_roots::flush_urgent_ready();
    let id = list as usize;
    let w = which(compute);
    if let Some((offset, heap, samplers)) = cached(id, w, pay)
        && !super::heap_roots::needs_publish(heap)
        && !samplers.moved()
    {
        super::ei_phase::mark(super::ei_phase::Phase::FlushLists);
        if run_hooks {
            if compute {
                scratch_audit::after_flush(id);
            }
            stamp_trace::after_flush(id, compute, false);
        }
        return (None, Some(offset));
    }
    flush_slow(id, compute, w, pay, run_hooks)
}

fn flush_slow(id: usize, compute: bool, w: usize, pay: bool, run_hooks: bool) -> (Option<u32>, Option<u32>) {
    enum MetaRef {
        SameAsLast,
        Fresh(Arc<ListMeta>),
    }
    enum Action {
        Clean(u64, sampler_heap::Published, Option<u32>),
        Publish {
            addrs: smallvec::SmallVec<[(u32, u64); 16]>,
            has_roots: bool,
            consts: ConstantSnapshot,
            table_mask: u64,
            sync_last: bool,
            recording: u64,
            meta: MetaRef,
        },
    }
    let mut due = smallvec::SmallVec::<[u64; 8]>::new();
    // Written only when `has_roots` is true (`needs_full_roots || sync_last`), avoiding both
    // the 1 KiB `Box::new` heap allocation (`mi_page_malloc_zero`) and untouched stack writes.
    let mut roots_buf = std::mem::MaybeUninit::<[Root; SLOTS]>::uninit();
    if !pay { stamp_stall::root_phase(Phase::List); }
    let action = with_list(id, |lists| {
        let Some(entry) = lists.get_mut(&id).filter(|e| !e.pristine) else {
            return Action::Clean(0, sampler_heap::Published::default(), None);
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
            let recording = entry.meta.history.recording();
            let meta = LAST_LIST.with(|last| {
                let guard = last.borrow();
                match guard.as_ref() {
                    Some((k, m)) if *k == id && Arc::ptr_eq(m, &entry.meta) => MetaRef::SameAsLast,
                    _ => MetaRef::Fresh(Arc::clone(&entry.meta)),
                }
            });
            Action::Publish {
                addrs,
                has_roots,
                consts,
                table_mask: entry.table_mask[w],
                sync_last,
                recording,
                meta,
            }
        } else {
            Action::Clean(entry.meta.heap_dev(w), sampler_heap::Published::of(&entry.meta, w), offset)
        }
    });
    if !due.is_empty() {
        owed::pay(due);
    }
    super::ei_phase::mark(super::ei_phase::Phase::FlushLists);
    match action {
        Action::Clean(last_heap, samplers, offset) => {
            let samplers_moved = samplers.moved();
            if !samplers_moved && !super::heap_roots::needs_publish(last_heap) {
                if run_hooks {
                    if compute {
                        scratch_audit::after_flush(id);
                    }
                    stamp_trace::after_flush(id, compute, false);
                }
                return (None, offset);
            }
            let heap_word = super::heap_roots::word();
            let cur_heap = heap_word.map_or(0, |(_, dev)| dev);
            if !samplers_moved && cur_heap == last_heap {
                if run_hooks {
                    if compute {
                        scratch_audit::after_flush(id);
                    }
                    stamp_trace::after_flush(id, compute, false);
                }
                return (None, offset);
            }
            // The base address of the bindless heap or of a placed sampler heap changed: republish.
            let needs_full_roots = victory_vulkan::desc_heap::asked_once()
                || crate::frame_dump::active()
                || super::table_mirror::active();
            let (addrs, has_roots, consts, table_mask, recording, meta) = with_list(id, |lists| {
                let Some(entry) = lists.get(&id).filter(|e| !e.pristine) else {
                    if needs_full_roots {
                        roots_buf.write([Root::None; SLOTS]);
                    }
                    return (
                        smallvec::SmallVec::new(),
                        needs_full_roots,
                        ConstantSnapshot::new(),
                        0,
                        0,
                        None,
                    );
                };
                let addrs = collect_roots_masked(&entry.roots[w], entry.addr_mask[w]);
                if needs_full_roots {
                    roots_buf.write(entry.roots[w]);
                }
                let consts = snapshot_constants(&entry.constants[w], &entry.roots[w]);
                (addrs, needs_full_roots, consts, entry.table_mask[w], entry.meta.history.recording(), Some(Arc::clone(&entry.meta)))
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
                meta,
            );
            if run_hooks {
                if compute {
                    scratch_audit::after_flush(id);
                }
                let snap = (ei_flush_fast::enabled() && recording != 0).then_some(
                    ei_flush_fast::FlushSnapshot { roots: &addrs, mask: table_mask, offset: at, recording },
                );
                stamp_trace::after_flush_with(id, compute, true, snap);
            }
            (Some(at), Some(at))
        }
        Action::Publish { addrs, has_roots, consts, table_mask, sync_last, recording, meta } => {
            // SAFETY: `roots_buf` was written above iff `has_roots` is true.
            let roots = has_roots.then(|| unsafe { roots_buf.assume_init_ref() });
            if sync_last && let Some(r) = roots {
                store::set_last_all(w, r);
            }
            let at = match meta {
                MetaRef::SameAsLast => write_and_record_same_last(
                    id,
                    w,
                    compute,
                    &addrs,
                    roots,
                    &consts,
                    table_mask,
                    None,
                ),
                MetaRef::Fresh(m) => write_and_record(
                    id,
                    w,
                    compute,
                    &addrs,
                    roots,
                    &consts,
                    table_mask,
                    None,
                    Some(m),
                ),
            };
            if run_hooks {
                if compute {
                    scratch_audit::after_flush(id);
                }
                let snap = ei_flush_fast::enabled().then_some(
                    ei_flush_fast::FlushSnapshot { roots: &addrs, mask: table_mask, offset: at, recording },
                );
                stamp_trace::after_flush_with(id, compute, true, snap);
            }
            (Some(at), Some(at))
        }
    }
}

/// The parameters-ring offset a `SetPipelineState` or topology rebind of `list` names (it always emits
/// `BindDescriptorSets` after `BindPipeline`). Dirty roots stay dirty for the next draw (`bind_lazy`); with that
/// off they are published here.
pub(crate) fn ensure_published(list: super::This, compute: bool) -> u32 {
    // Pipeline setup can still carry the previous shader’s tables. Trace only at dispatch.
    let _watch = stamp_stall::enter_roots(list as usize);
    if bind_lazy::enabled() {
        return bind_lazy::offset(list, compute, which(compute));
    }
    let (published, cached) = flush_inner(list, compute, false, false);
    published.or(cached).unwrap_or_else(|| offset_for(list, compute))
}

/// [`publish`] for `list` and `compute` root arguments.
#[allow(dead_code)]
pub(crate) fn publish_for(list: super::This, compute: bool) -> u32 {
    let id = list as usize;
    let w = which(compute);
    let (addrs, roots, consts, table_mask, meta) = with_list(id, |lists| match lists.get_mut(&id) {
        Some(entry) if !entry.pristine => {
            entry.dirty[w] = false;
            entry.last_needs_sync[w] = false;
            let addrs = collect_roots_masked(&entry.roots[w], entry.addr_mask[w]);
            let roots = entry.roots[w];
            let consts = snapshot_constants(&entry.constants[w], &roots);
            (addrs, roots, consts, entry.table_mask[w], Some(Arc::clone(&entry.meta)))
        }
        _ => (smallvec::SmallVec::new(), [Root::None; SLOTS], ConstantSnapshot::new(), 0, None),
    });
    store::set_last_all(w, &roots);
    write_and_record(id, w, compute, &addrs, Some(&roots), &consts, table_mask, None, meta)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_slice(
    w: usize,
    compute: bool,
    addrs: &[(u32, u64)],
    roots: Option<&[Root; SLOTS]>,
    consts: &ConstantSnapshot,
    precomputed_heap: Option<Option<(u32, u64)>>,
    samplers: u64,
    key: Option<slice_same::Key>,
) -> (u32, Option<u64>, u64, u64) {
    stamp_stall::root_phase(Phase::Words);
    let (mut words, heap_dev) = device_words_addrs(addrs, roots, consts, precomputed_heap);
    let sampler_dev = sampler_heap::add(&mut words, samplers);
    super::ei_phase::mark(super::ei_phase::Phase::FlushWords);
    #[cfg(test)]
    if tests::RECORDING.with(std::cell::Cell::get) {
        // Handled by caller when `id` is needed; no-op here if unchecked.
        let _ = w;
    }
    stamp_stall::root_phase(Phase::Slice);
    let key = key.filter(|_| slice_same::enabled());
    if let Some(at) = key.and_then(|key| slice_same::find(w, key, &words)) {
        if compute {
            COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
        } else {
            victory_vulkan::pipeline::note_reused_parameters(at);
        }
        super::ei_phase::mark(super::ei_phase::Phase::FlushSlice);
        stamp_stall::root_phase(Phase::Carry);
        return (at, None, heap_dev, sampler_dev);
    }
    let fast = victory_vulkan::pipeline::root_dispatch_fast();
    let (at, lap) = if compute {
        let (at, lap) = if fast {
            let (a, l) = victory_vulkan::pipeline::write_compute_parameters_with_lap(&words);
            (a, Some(l))
        } else {
            (victory_vulkan::pipeline::write_compute_parameters(&words), None)
        };
        COMPUTE_OFFSET.store(at, std::sync::atomic::Ordering::Relaxed);
        // A dispatch's `[VIEWS]` used to read the entry a *graphics* publish left at this ring offset a
        // lap earlier (b16: CS_GenerateMaterialMasks "slot 110 = BC4 8x4" was another table's slot).
        if crate::frame_dump::active() && let Some(roots) = roots {
            crate::frame_dump::record_root_tables(at, frame_dump_tables(roots, consts));
            crate::frame_dump::dispatches::record_constants(at, consts.find(1));
        }
        (at, lap)
    } else if let Some(roots) = roots {
        if fast {
            let (a, l) = publish_graphics_words_with_lap(roots, consts, &words);
            (a, Some(l))
        } else {
            (publish_graphics_words(roots, consts, &words), None)
        }
    } else if fast {
        let (a, l) = publish_graphics_addrs_with_lap(addrs, &words);
        (a, Some(l))
    } else {
        (publish_graphics_addrs(addrs, &words), None)
    };
    if crate::frame_dump::jobs::enabled() {
        crate::frame_dump::jobs::record_roots(at, compute, addrs);
    }
    if let Some(key) = key {
        slice_same::wrote(w, key, &words, at);
    }
    super::ei_phase::mark(super::ei_phase::Phase::FlushSlice);
    stamp_stall::root_phase(Phase::Carry);
    (at, lap, heap_dev, sampler_dev)
}

#[cfg(test)]
fn record_test_words(id: usize, w: usize, compute: bool, addrs: &[(u32, u64)], roots: Option<&[Root; SLOTS]>, consts: &ConstantSnapshot, precomputed_heap: Option<Option<(u32, u64)>>, samplers: u64) {
    if tests::RECORDING.with(std::cell::Cell::get) {
        let (mut words, _) = device_words_addrs(addrs, roots, consts, precomputed_heap);
        sampler_heap::add(&mut words, samplers);
        let fallback_roots;
        let check_roots = match roots {
            Some(r) => r,
            None => {
                fallback_roots = with_list(id, |lists| lists.get(&id).map_or([Root::None; SLOTS], |e| e.roots[w]));
                &fallback_roots
            }
        };
        let mut uncached = words::device_words_uncached(check_roots, consts, precomputed_heap).0;
        sampler_heap::add(&mut uncached, samplers);
        tests::WRITTEN.with(|wr| wr.borrow_mut().push((compute, words.to_vec(), uncached.to_vec())));
    }
}

#[allow(clippy::too_many_arguments)]
fn write_and_record_same_last(
    id: usize,
    w: usize,
    compute: bool,
    addrs: &[(u32, u64)],
    roots: Option<&[Root; SLOTS]>,
    consts: &ConstantSnapshot,
    table_mask: u64,
    precomputed_heap: Option<Option<(u32, u64)>>,
) -> u32 {
    #[cfg(test)]
    record_test_words(id, w, compute, addrs, roots, consts, precomputed_heap, sampler_heap::of(id));
    let need_key = !(victory_vulkan::pipeline::root_dispatch_fast() && !slice_same::enabled());
    if super::dispatch_lean::enabled() {
        if let Some(at) = LAST_LIST.with_borrow(|last| {
            let (k, meta) = last.as_ref()?;
            if *k != id {
                return None;
            }
            let key = need_key.then(|| (id, meta.history.recording()));
            let samplers = meta.samplers();
            let (at, lap, heap_dev, sampler_dev) = write_slice(w, compute, addrs, roots, consts, precomputed_heap, samplers, key);
            match lap {
                Some(l) => carry::note_cached_lap(at, l, meta),
                None => carry::note_cached(at, meta),
            }
            meta.set_offset(w, at);
            meta.set_heap_dev(w, heap_dev);
            sampler_heap::note(meta, w, sampler_dev);
            meta.clean[w].store(true, std::sync::atomic::Ordering::Release);
            Some(at)
        }) {
            if super::table_mirror::takes(compute) && let Some(roots) = roots {
                mirror_tables(at, roots, table_mask, compute);
            }
            return at;
        }
    }
    let (key, samplers) = if ei_flush_fast::enabled() {
        LAST_LIST.with_borrow(|last| {
            last.as_ref().filter(|l| l.0 == id).map_or((None, 0), |(_, meta)| {
                (need_key.then(|| (id, meta.history.recording())), meta.samplers())
            })
        })
    } else {
        let key = if need_key {
            LAST_LIST.with_borrow(|last| last.as_ref().filter(|l| l.0 == id).map(|(_, meta)| (id, meta.history.recording())))
        } else {
            None
        };
        (key, sampler_heap::of(id))
    };
    let (at, lap, heap_dev, sampler_dev) = write_slice(w, compute, addrs, roots, consts, precomputed_heap, samplers, key);
    let updated = LAST_LIST.with(|last| {
        let guard = last.borrow();
        if let Some((k, meta)) = guard.as_ref()
            && *k == id
        {
            match lap {
                Some(l) => carry::note_cached_lap(at, l, meta),
                None => carry::note_cached(at, meta),
            }
            meta.set_offset(w, at);
            meta.set_heap_dev(w, heap_dev);
            sampler_heap::note(meta, w, sampler_dev);
            meta.clean[w].store(true, std::sync::atomic::Ordering::Release);
            true
        } else {
            false
        }
    });
    if !updated {
        carry::note(id, at);
        with_list(id, |lists| {
            let entry = lists.entry(id).or_default();
            entry.meta.set_offset(w, at);
            entry.meta.set_heap_dev(w, heap_dev);
            sampler_heap::note(&entry.meta, w, sampler_dev);
        });
    }
    if super::table_mirror::takes(compute) && let Some(roots) = roots {
        mirror_tables(at, roots, table_mask, compute);
    }
    at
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
    meta: Option<Arc<ListMeta>>,
) -> u32 {
    let samplers = meta.as_ref().map_or(0, |m| m.samplers());
    #[cfg(test)]
    record_test_words(id, w, compute, addrs, roots, consts, precomputed_heap, samplers);
    let key = if victory_vulkan::pipeline::root_dispatch_fast() && !slice_same::enabled() {
        None
    } else {
        meta.as_ref().map(|m| (id, m.history.recording()))
    };
    let (at, lap, heap_dev, sampler_dev) = write_slice(w, compute, addrs, roots, consts, precomputed_heap, samplers, key);
    if let Some(meta) = meta {
        match lap {
            Some(l) => carry::note_cached_lap(at, l, &meta),
            None => carry::note_cached(at, &meta),
        }
        meta.set_offset(w, at);
        meta.set_heap_dev(w, heap_dev);
        sampler_heap::note(&meta, w, sampler_dev);
        meta.clean[w].store(true, std::sync::atomic::Ordering::Release);
        LAST_LIST.with(|last| *last.borrow_mut() = Some((id, meta)));
    } else {
        carry::note(id, at);
        with_list(id, |lists| {
            let entry = lists.entry(id).or_default();
            entry.meta.set_offset(w, at);
            entry.meta.set_heap_dev(w, heap_dev);
            sampler_heap::note(&entry.meta, w, sampler_dev);
        });
    }
    if super::table_mirror::takes(compute) && let Some(roots) = roots {
        mirror_tables(at, roots, table_mask, compute);
    }
    at
}

/// `VICTORY_TABLE_MIRROR`: the tables of the slice just written at `at`, in root order, get a device-local copy.
fn mirror_tables(at: u32, roots: &[Root; SLOTS], mask: u64, compute: bool) {
    let mut tables = smallvec::SmallVec::<[(u32, u64); 8]>::new();
    let mut bits = mask;
    while bits != 0 && tables.len() < 8 {
        let slot = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if let Some(Root::Address(a)) = roots.get(slot).copied() {
            tables.push((slot as u32, a));
        }
    }
    super::table_mirror::after_publish(at, carry::slice_at(at), &tables, compute);
}

/// `[r0, r1, r2]` host addresses of the root tables in force (the frame dump's `[VIEWS]`).
fn frame_dump_tables(roots: &[Root; SLOTS], consts: &ConstantSnapshot) -> [u64; 3] {
    let r2_val = match roots[2] {
        Root::Address(a) => a,
        Root::Constants => consts
            .find(2)
            .filter(|w| w.len() >= 2)
            .map_or(0, |w| u64::from(w[0]) | (u64::from(w[1]) << 32)),
        Root::None => 0,
    };
    [
        match roots[0] { Root::Address(a) => a, _ => 0 },
        match roots[1] { Root::Address(a) => a, _ => 0 },
        r2_val,
    ]
}

fn next_graphics_publish_log() -> Option<u64> {
    thread_local! { static SAID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
    let n = SAID.with(|c| {
        let n = c.get() + 1;
        c.set(n);
        n
    });
    (n <= 4 || n == 32 || n.is_power_of_two()).then_some(n)
}

#[cold]
fn log_graphics_publish(n: u64, addrs: &[(u32, u64)]) {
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
    if let Some(n) = next_graphics_publish_log() {
        log_graphics_publish(n, addrs);
    }
    victory_vulkan::pipeline::write_parameters(words)
}

fn publish_graphics_addrs_with_lap(addrs: &[(u32, u64)], words: &[(u32, u64)]) -> (u32, u64) {
    if let Some(n) = next_graphics_publish_log() {
        log_graphics_publish(n, addrs);
    }
    victory_vulkan::pipeline::write_parameters_with_lap(words)
}

fn publish_graphics_words(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    words: &[(u32, u64)],
) -> u32 {
    if let Some(n) = next_graphics_publish_log() {
        log_graphics_publish(n, &collect_roots(roots));
    }
    let at = victory_vulkan::pipeline::write_parameters(words);
    if crate::frame_dump::active() {
        crate::frame_dump::record_root_tables(at, frame_dump_tables(roots, consts));
        if let Some(cwords) = consts.find(4) && cwords.len() >= 2 {
            crate::frame_dump::record_root_constants_slot4(at, [cwords[0], cwords[1]]);
        } else if let Root::Address(addr) = roots[4] {
            crate::frame_dump::record_root_address_slot4(at, addr);
        }
    }
    at
}

fn publish_graphics_words_with_lap(
    roots: &[Root; SLOTS],
    consts: &ConstantSnapshot,
    words: &[(u32, u64)],
) -> (u32, u64) {
    if let Some(n) = next_graphics_publish_log() {
        log_graphics_publish(n, &collect_roots(roots));
    }
    let (at, lap) = victory_vulkan::pipeline::write_parameters_with_lap(words);
    if crate::frame_dump::active() {
        crate::frame_dump::record_root_tables(at, frame_dump_tables(roots, consts));
        if let Some(cwords) = consts.find(4) && cwords.len() >= 2 {
            crate::frame_dump::record_root_constants_slot4(at, [cwords[0], cwords[1]]);
        } else if let Root::Address(addr) = roots[4] {
            crate::frame_dump::record_root_address_slot4(at, addr);
        }
    }
    (at, lap)
}

/// The compute root arguments' slice, written by [`publish_compute`]: what a
/// compute bind re-binds its sets at.
static COMPUTE_OFFSET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// [`publish`] for the compute root arguments: a slice of its own, so a
/// dispatch reads what `SetComputeRoot*` stated and a draw does not.
#[allow(dead_code)]
pub(crate) fn publish_compute() -> u32 {
    let (_, _, words) = last_words(1);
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
pub(in crate::list) mod bench;
#[cfg(all(test, target_os = "linux"))]
mod flush_bench;
#[cfg(test)]
mod fast_tests;
#[cfg(test)]
mod wide_tests;
pub(crate) mod carry;
mod mesh;

/// Records a compute pipeline bind on `list` for `hooks_memo_v3` (bumps `pipeline_ver`).
pub(crate) fn note_compute_pipeline(list: super::This, ready: bool) {
    let id = list as usize;
    let fast = LAST_LIST.with_borrow(|last| {
        let Some((k, meta)) = last.as_ref() else { return false };
        if *k != id || meta.is_reset() { return false }
        meta.set_compute_pipeline(ready);
        true
    });
    if !fast {
        with_list(id, |lists| {
            let entry = lists.entry(id).or_default();
            entry.pristine = false;
            entry.meta.set_compute_pipeline(ready);
        });
    }
}

/// Bumps `root_ver` on `id` without touching `table_cache` (used by barriers under `hooks_memo_v3`).
pub(super) fn bump_compute_root_ver(id: usize) {
    let fast = LAST_LIST.with_borrow(|last| {
        let Some((k, meta)) = last.as_ref() else { return false };
        if *k != id || meta.is_reset() { return false }
        meta.bump_root_ver();
        true
    });
    if !fast {
        with_list(id, |lists| {
            if let Some(entry) = lists.get(&id) {
                entry.meta.bump_root_ver();
            }
        });
    }
}

/// Snapshots `id`'s `ListMeta`, `MemoToken`, and active compute descriptor-table addresses.
pub(in crate::list) fn capture_compute_memo_state<T>(
    id: usize,
    f: impl FnOnce(&[u64]) -> Option<T>,
) -> Option<(Arc<ListMeta>, super::hooks_memo_v3::MemoToken, T)> {
    with_list(id, |lists| {
        let entry = lists.get(&id).filter(|e| !e.pristine)?;
        let mut addrs = smallvec::SmallVec::<[u64; 8]>::new();
        let mut mask = entry.table_mask[1];
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Root::Address(addr) = entry.roots[1][slot] && addr >= 0x10000 {
                addrs.push(addr);
            }
        }
        let extra = f(&addrs)?;
        Some((Arc::clone(&entry.meta), entry.meta.memo_token(), extra))
    })
}

pub(crate) use mesh::publish_with;
