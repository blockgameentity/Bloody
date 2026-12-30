//! Root mutations and descriptor table invalidation.
use super::*;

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
    let fast_v3 = super::fast_v3::enabled();
    if fast_v3 && super::set_fast::exclude_page_hit(address) {
        return;
    }
    const TABLE_BYTES: u64 = 8192;
    let v5 = crate::list::table_stamp_v2::v5::enabled();
    if v5 && crate::list::table_stamp_v2::v5::last_excluded_hit(address, TABLE_BYTES) {
        if fast_v3 {
            super::set_fast::note_exclude_page(address);
        }
        return;
    }
    let pages = crate::phys::vram_tiles::host_pages(address, TABLE_BYTES);
    const CACHE_LEN: usize = 64;
    const EMPTY: (u64, u64) = (u64::MAX, u64::MAX);
    #[inline]
    fn slot_of(pages: (u64, u64)) -> usize {
        let h = pages.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pages.1.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (h >> 58) as usize
    }
    thread_local! {
        /// 1-entry fast hit for `VICTORY_ROOT_DISPATCH_FAST=1` (avoids `RefCell` borrow + hash).
        static LAST_EXCLUDED: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new(EMPTY) };
        /// Heap-boxed direct-mapped cache (keeps `PT_TLS` at 8 bytes) when `VICTORY_BLOOD_ROOT_ARGS=0`.
        static FAST: std::cell::RefCell<Option<Box<[(u64, u64); CACHE_LEN]>>> = const { std::cell::RefCell::new(None) };
        /// Heap-boxed 4-way set-associative AVX2 SoA cache (1024 B, 0 extra memory) when Blood is enabled.
        static FAST_4WAY: std::cell::RefCell<Option<Box<victory_blood::root_args::ExcludeCache>>> = const { std::cell::RefCell::new(None) };
        static SEEN: std::cell::RefCell<rustc_hash::FxHashSet<(u64, u64)>> = Default::default();
    }
    if victory_vulkan::pipeline::root_dispatch_fast() && LAST_EXCLUDED.with(std::cell::Cell::get) == pages {
        if v5 {
            crate::list::table_stamp_v2::v5::note_excluded_page(address, TABLE_BYTES);
        }
        return;
    }
    let use_blood = super::blood::enabled();
    let idx = if use_blood { 0 } else { slot_of(pages) };
    let fast_hit = if use_blood {
        FAST_4WAY.with(|f| f.borrow().as_ref().is_some_and(|c| c.probe(pages.0, pages.1)))
    } else {
        FAST.with(|f| {
            let guard = f.borrow();
            guard.as_ref().is_some_and(|a| a[idx] == pages)
        })
    };
    if fast_hit {
        if victory_vulkan::pipeline::root_dispatch_fast() {
            LAST_EXCLUDED.with(|c| c.set(pages));
        }
        if v5 {
            crate::list::table_stamp_v2::v5::note_excluded_page(address, TABLE_BYTES);
        }
        if fast_v3 {
            super::set_fast::note_exclude_page(address);
        }
        return;
    }
    let fresh = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() >= 4096 {
            s.clear();
        }
        s.insert(pages)
    });
    if use_blood {
        FAST_4WAY.with(|f| {
            let mut guard = f.borrow_mut();
            let c = guard.get_or_insert_with(|| Box::new(victory_blood::root_args::ExcludeCache::new()));
            c.insert(pages.0, pages.1);
        });
    } else {
        FAST.with(|f| {
            let mut guard = f.borrow_mut();
            let a = guard.get_or_insert_with(|| Box::new([EMPTY; CACHE_LEN]));
            a[idx] = pages;
        });
    }
    if victory_vulkan::pipeline::root_dispatch_fast() {
        LAST_EXCLUDED.with(|c| c.set(pages));
    }
    if v5 {
        crate::list::table_stamp_v2::v5::note_excluded_page(address, TABLE_BYTES);
    }
    if fast_v3 {
        super::set_fast::note_exclude_page(address);
    }
    if fresh {
        crate::phys::vram_tiles::exclude_host_range(address, TABLE_BYTES);
    }
}

#[cfg(test)]
pub(super) fn exclude_table_if_needed_for_test(address: u64) {
    exclude_table_if_needed(address);
}

/// Records `address` at `slot` for `list` (`is_table` only for
/// `Set*RootDescriptorTable`), refusing a slot past the block.
pub(crate) fn set_for(
    list: crate::list::This,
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
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_ROOT_EXCLUDE);
    let at = slot as usize;
    let id = list as usize;
    let w = which(compute);
    let table_shared = is_real_table && crate::list::table_shared::enabled();
    let check_table = is_real_table && !table_shared;
    let cur_gen = if check_table { table_cache::generation() } else { 0 };
    let root = if address == 0 {
        Root::None
    } else {
        Root::Address(address)
    };
    let mut deferred = false;
    let needs_stamp = if super::set_fast::try_dup_hit(id, w, at, root, is_real_table) {
        false
    } else {
        let mut root_changed = false;
        with_list(id, |lists| {
            let entry = lists.entry(id).or_default();
            entry.pristine = false;
            if at < SLOTS {
                let bit = 1u64 << at;
                if is_real_table {
                    if entry.table_mask[w] & bit == 0 {
                        entry.table_mask[w] |= bit;
                        root_changed = true;
                    }
                } else if entry.table_mask[w] & bit != 0 {
                    entry.table_mask[w] &= !bit;
                    root_changed = true;
                }
                if address != 0 {
                    if entry.addr_mask[w] & bit == 0 {
                        entry.addr_mask[w] |= bit;
                        root_changed = true;
                    }
                } else if entry.addr_mask[w] & bit != 0 {
                    entry.addr_mask[w] &= !bit;
                    root_changed = true;
                }
                if entry.roots[w][at] != root || (!entry.dirty[w] && entry.meta.offset(w).is_none()) {
                    entry.roots[w][at] = root;
                    root_changed = true;
                    if !entry.dirty[w] {
                        entry.meta.clean[w].store(false, std::sync::atomic::Ordering::Release);
                        entry.dirty[w] = true;
                    }
                }
                if w == 1 && root_changed {
                    entry.meta.bump_root_ver();
                }
                // A compute table set while the bind point binds nothing is owed, not stamped (`owed`).
                deferred = owed::note_set(entry, w, at, table_shared);
                if (w == 0 || (w == 1 && !entry.compute_dead && entry.owed == 0))
                    && (super::fast_v3::enabled() || super::blood::v2_enabled())
                    && entry.meta.offset(w).is_some()
                {
                    super::set_fast::remember_slot(id, w, at, root, is_real_table, &entry.meta);
                }
            }
            check_table && !entry.table_cache.contains(address, cur_gen)
        })
    };
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_ROOT_LOCK);
    if at < SLOTS {
        store::set_last(w, at, root);
    }
    if table_shared && !deferred {
        super::set_fast::ensure_table_stamped(address);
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
    list: crate::list::This,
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
    super::set_fast::clear_slot(id, w, at);
    let slot_u8 = slot as u8;
    let updated: smallvec::SmallVec<[u32; MAX_CONSTANTS]> = with_list(id, |lists| {
        let entry = lists.entry(id).or_default();
        entry.pristine = false;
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
        let start = (offset as usize).min(MAX_CONSTANTS);
        let count = values.len().min(MAX_CONSTANTS - start);
        if count != 0 {
            let end = start + count;
            let dst = &mut slot_buf.0[start..end];
            if end > usize::from(slot_buf.1) || *dst != values[..count] {
                dst.copy_from_slice(&values[..count]);
                slot_buf.1 = slot_buf.1.max(end as u8);
                changed = true;
            }
        }
        if changed && !entry.dirty[w] {
            entry.meta.clean[w].store(false, std::sync::atomic::Ordering::Release);
            entry.dirty[w] = true;
        }
        if w == 1 {
            if !was_const {
                entry.meta.bump_root_ver();
            } else if changed {
                entry.meta.bump_const_ver();
            }
        }
        let len = usize::from(slot_buf.1).min(MAX_CONSTANTS);
        smallvec::SmallVec::from_slice(&slot_buf.0[..len])
    });
    store::set_last(w, at, Root::Constants);
    store::set_last_constants_slice(w, slot_u8, &updated);
}

/// Invalidates cached stamped root tables for `list` (called on barriers,
/// syncs, and copies that could modify descriptors in GPU memory).
pub(crate) fn invalidate_tables_for(list: crate::list::This) {
    let id = list as usize;
    if crate::list::hooks_memo_v3::enabled() {
        super::bump_compute_root_ver(id);
    }
    if crate::list::table_shared::enabled() {
        return;
    }
    super::set_fast::invalidate_tables();
    with_list(id, |lists| {
        if let Some(entry) = lists.get_mut(&id) {
            entry.table_cache.invalidate();
        }
    });
}

/// Marks compute roots dirty and re-stamps bound compute descriptor tables on `list`
/// after `taint::on_dispatch` demotes VRAM tiles, before the dispatch flushes its roots.
pub(crate) fn refresh_compute_roots(list: crate::list::This) {
    super::set_fast::invalidate_tables();
    let id = list as usize;
    super::set_fast::invalidate_list(id);
    let mut tables = smallvec::SmallVec::<[u64; 8]>::new();
    with_list(id, |lists| {
        let Some(entry) = lists.get_mut(&id) else {
            return;
        };
        entry.meta.clean[1].store(false, std::sync::atomic::Ordering::Release);
        entry.meta.bump_root_ver();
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
    if crate::list::table_shared::enabled() {
        for addr in tables {
            crate::list::stamp_late::ensure(addr);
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
