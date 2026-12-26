//! What the root tables of a list reach.

use super::*;

/// `VICTORY_TAINT_RMW_CLEARS=1`: a ready dispatch clears what it writes even when its program
/// only adds to it with atomics (the old rule).
#[inline]
pub(super) fn rmw_clears() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var("VICTORY_TAINT_RMW_CLEARS").is_ok_and(|v| v == "1");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// What the current compute roots name, as (host address, bytes) ranges.
#[derive(Default)]
pub(super) struct Roots {
    /// UAV views in descriptor tables (exact).
    pub(super) uav: Vec<(u64, u64)>,
    /// Root UAVs that are an address inside a mirrored title buffer (extent
    /// capped at [`RAW_SPAN`], the buffer's own size is not known here).
    pub(super) raw: Vec<(u64, u64)>,
    /// Root SRVs and CBVs, the same way: inputs, not written.
    pub(super) raw_inputs: Vec<(u64, u64)>,
    /// The root UAVs of `raw`, to the end of their import (not capped at [`RAW_SPAN`]).
    pub(super) raw_full: Vec<(u64, u64)>,
    /// Placed (resource-less) buffer UAVs of the tables, whole resource: only the clamp planner's
    /// hint uses them (taint's own rules never did; adding them there would change what it skips).
    pub(super) uav_placed: Vec<(u64, u64)>,
    /// UAV views whose resource is not a buffer (a texture holds no indirect record) or is gone.
    pub(super) uav_other: usize,
    /// Every buffer any table view names (SRV, UAV, CBV): the conservative set.
    pub(super) tables: Vec<(u64, u64)>,
}

impl Roots {
    /// Empties every list, keeping their capacity.
    pub(super) fn clear(&mut self) {
        self.uav.clear();
        self.raw.clear();
        self.raw_inputs.clear();
        self.raw_full.clear();
        self.uav_placed.clear();
        self.uav_other = 0;
        self.tables.clear();
    }
}

/// Most bytes tainted behind a raw root address.
pub(crate) const RAW_SPAN: u64 = 16 << 20;

/// The caller keeps `r` alive (`descriptor::live`).
pub(super) fn buffer_of(r: usize) -> Option<(u64, u64)> {
    (r != 0).then(|| crate::resource::buffer_bytes(r as _)).flatten().map(|(d, s)| (d as u64, s))
}

pub(super) fn roots(list: usize) -> Roots {
    roots_of(list, true)
}

/// [`roots`] of the compute (`true`) or graphics root signature.
pub(super) fn roots_of(list: usize, compute: bool) -> Roots {
    if crate::descriptor::batch::enabled() {
        walk::roots_of(list, compute)
    } else {
        roots_of_each(list, compute)
    }
}

pub(super) fn roots_of_each(list: usize, compute: bool) -> Roots {
    use crate::descriptor::View;
    let mut out = Roots::default();
    for (slot, addr) in crate::list::roots::parameters_in(list as crate::object::This, compute) {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut any_view = false;
        for i in 0..(end.saturating_sub(addr) / 32).min(16) {
            let Some((view, bufs)) = crate::descriptor::live::view_and_buffers(addr + i * 32) else { continue };
            any_view = true;
            match view {
                View::Unordered(res, counter, _) => {
                    for (r, buf) in [res, counter].into_iter().zip(bufs) {
                        if let Some(b) = buf {
                            out.uav.push(b);
                            out.tables.push(b);
                        } else if r != 0 {
                            out.uav_other += 1;
                        }
                    }
                }
                View::Shader(..) => out.tables.extend(bufs[0]),
                View::Constant(buf, size) if buf >= 0x10000 => out.tables.push((buf, u64::from(size))),
                View::Placed(true, res, d) => {
                    let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                    if res[0] == 1 && base >= 0x10000 {
                        out.uav_placed.push((base, (u64::from(res[4]) | u64::from(res[5]) << 32).max(1)));
                    } else {
                        out.uav_other += 1;
                    }
                }
                _ => {}
            }
        }
        if !any_view && let Some((_, _, room)) = crate::resource::device_span(addr) {
            let span = (addr, room.min(RAW_SPAN));
            if raw_all() || crate::list::root_kinds::is_uav(compute, slot) {
                out.raw.push(span);
                out.raw_full.push((addr, room));
            } else {
                out.raw_inputs.push(span);
            }
        }
    }
    out
}

/// How a dropped dispatch's writes are found, in order: its table UAVs
/// (exact); root UAVs; for an args-producing kernel with neither (heap-indexed
/// UAVs, which the CPU cannot resolve) every indirect mesh/dispatch of the
/// frame; every buffer in its tables; else counted as unresolved.
pub(super) fn resolve<'a>(r: &'a Roots, args_producer: impl FnOnce() -> bool) -> (&'static str, &'a [(u64, u64)]) {
    if !r.uav.is_empty() {
        ("uav", &r.uav)
    } else if !r.raw.is_empty() {
        drop_fast::bump(drop_fast::Tally::Raw, 1);
        ("raw", &r.raw)
    } else if args_producer() {
        drop_fast::bump(drop_fast::Tally::Wild, 1);
        ("frame-wide", &[])
    } else if !r.tables.is_empty() {
        drop_fast::bump(drop_fast::Tally::Tables, 1);
        ("tables", &r.tables)
    } else {
        drop_fast::bump(drop_fast::Tally::Unresolved, 1);
        ("unresolved", &[])
    }
}

pub(super) fn hex(ranges: &[(u64, u64)]) -> Vec<String> {
    ranges.iter().take(8).map(|(s, l)| format!("{s:#x}+{l:#x}")).collect()
}

/// Scans compute root descriptor tables past `roots_of`'s 16-slot taint cap (up to 256 slots,
/// e.g. `CS_PedStandardSkinning_*` UAVs at slots 24-25) so `vram_tiles::written` demotes them.
pub(super) fn extra_compute_uavs(list: usize) -> Vec<(u64, u64)> {
    if crate::descriptor::batch::enabled() {
        walk::extra_compute_uavs(list)
    } else {
        extra_compute_uavs_each(list)
    }
}

pub(super) fn extra_compute_uavs_each(list: usize) -> Vec<(u64, u64)> {
    use crate::descriptor::View;
    let mut out = Vec::new();
    for (_, addr) in crate::list::roots::parameters_in(list as crate::object::This, true) {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut max_slots = (end.saturating_sub(addr) / 32).min(256);
        if let Some(n) = crate::list::count_at(addr) {
            max_slots = max_slots.min(n);
        }
        if max_slots <= 16 {
            continue;
        }
        // Only walk past slot 16 if the head looks like a descriptor table.
        let is_table = (0..4).any(|i| crate::descriptor::record_at(addr + i * 32).is_some());
        if !is_table {
            continue;
        }
        for i in 16..max_slots {
            let slot_addr = addr + i * 32;
            // SAFETY: `slot_addr..slot_addr + 32` is readable (`readable_end`).
            let words = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
            if words[0] != 0x4549_5676 {
                if words == [0; 3] {
                    continue;
                }
                break;
            }
            match crate::descriptor::live::view_and_buffers_of_record(words) {
                Some((View::Unordered(..), bufs)) => out.extend(bufs.into_iter().flatten()),
                Some((View::Placed(true, res, d), _)) => {
                    let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                    if res[0] == 1 && base >= 0x10000 {
                        out.push((base, (u64::from(res[4]) | u64::from(res[5]) << 32).max(1)));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// The table walk of a dispatch hook on `list`, and nothing else of the hook.
#[cfg(test)]
pub(crate) fn test_walk(list: usize) {
    walk::Cache::new(list).both();
}
