//! `vram_shadow.scratch.{served,host,host_stale,no_shadow}`: what each dispatch of a scratch kernel's table slots hold.
//!
//! `placement-kernel` lines say a view is `shadow` from the *shadow table* (`serves`); they never read what a table
//! slot was stamped with, and w224 showed the two apart (both of `fa264909`'s buffers `shadow`, the kernel at 4.1 ms).
//! This reads the slots of every dispatch of a `VICTORY_SHADOW_SCRATCH_KERNELS` program at record time and compares
//! each slot over a marked range with the live shadow and the import table. `served` = stamped with the shadow,
//! `host` = the import table itself no longer answers the shadow there (a window overwritten by a host import:
//! `vram_shadow.window.*`), `host_stale` = the table answers the shadow and the slot holds something else (a
//! stamp cache or a copied slot), `no_shadow` = no live shadow over exactly that range.
use super::{Root, which, with_list};
use crate::phys::vram_shadow::scratch::{self, live_device};

/// Also feeds `vram_shadow.audit.*` for every kernel `VICTORY_PLACEMENT_KERNELS` names (each view, not only marked ranges).
pub(super) fn after_flush(id: usize) {
    let may_scratch = scratch::any_marked() && crate::indirect_audit::any_scratch_bound() && scratch::enabled();
    let may_named = crate::placement_kernels::has_kernels();
    if !may_scratch && !may_named {
        return;
    }
    let scratch_on = may_scratch && crate::indirect_audit::matching_compute(id, scratch::kernels(), false).is_some();
    let named = if may_named { crate::placement_kernels::named_label_arc(id) } else { None };
    if !scratch_on && named.is_none() {
        return;
    }
    let w = which(true);
    let Some((roots, mask)) = with_list(id, |lists| lists.get(&id).map(|e| (e.roots[w], e.table_mask[w]))) else { return };
    for (root, value) in roots.iter().enumerate() {
        let Root::Address(base) = *value else { continue };
        if mask & (1u64 << root) == 0 || base < 0x10000 {
            continue;
        }
        let Some(max) = crate::list::table_cache::max_slots_at(base) else { continue };
        let count = crate::list::count_at(base);
        for slot in 0..max.min(count.unwrap_or(128)).min(64) {
            let at = base + slot * 32;
            // SAFETY: max_slots_at limits the scan to complete readable slots.
            let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
            let view = crate::descriptor::view_of_record([words[0], words[1], words[2]]);
            let (Some(host), Some(len)) = crate::frame_dump::host_and_full(view) else { continue };
            if host < 0x10000 {
                continue;
            }
            let stamped = u64::from(words[4]) | (u64::from(words[5]) << 32);
            if let Some(label) = &named {
                crate::phys::vram_shadow::audit::view(label, id, root, slot, host, len, stamped);
            }
            if !scratch_on || !scratch::is_marked(host, len) {
                continue;
            }
            let live = live_device(host, len);
            let table = crate::resource::device_address_for(host, len);
            let class = scratch::classify(stamped, live, table);
            if scratch::tally(class) {
                let state = live.map(|l| crate::resource::window_check::window_state(host, len, 0, l));
                tracing::info!(
                    "scratch-audit|frame={}|list={id:#x}|root={root}|slot={slot}|host={host:#x}+{len}|stamped={stamped:#x}|shadow={live:x?}|table={table:#x}|class={class:?}|window={state:?}",
                    crate::frame::current(),
                );
            }
        }
    }
}
