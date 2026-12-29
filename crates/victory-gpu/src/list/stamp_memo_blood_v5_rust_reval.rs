//! Inline tile, retire-scoped, and mixed-heap helpers for `stamp_memo_blood_v5_rust`.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_blood::stamp_memo::CFG_TRANS_ON;

use super::Ctx;

const REQ_BIT: u64 = 1u64 << 63;
const AREA_SHIFT: u32 = 20;
const AREAS_MASK: u64 = 16383;
const VIEW_AREAS: u64 = 4;

#[inline(always)]
fn unowned_idx(target: u64, want: u64) -> usize {
    let h = target.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ want.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 54) as usize
}

#[inline(always)]
fn granule_idx(page: u64) -> usize {
    ((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize
}

#[inline(always)]
fn promote_idx(start_page: u64, end_page: u64) -> usize {
    let h = (start_page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (end_page >> 16).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 53) as usize
}

#[inline(always)]
fn miss_slot_v2(page: u64) -> usize {
    ((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize
}

#[inline(always)]
unsafe fn retired_entry(retired: *const u64, area: u64) -> u64 {
    let shifted = area.wrapping_add((area >> 14).wrapping_mul(0x9e5));
    let slot = (shifted & AREAS_MASK) as usize;
    // SAFETY: `retired` points to `AREAS_MASK + 1` atomic u64 slots.
    unsafe { (*retired.add(slot).cast::<AtomicU64>()).load(Ordering::Acquire) }
}

#[inline(always)]
pub(super) fn is_window_bda(win_base: u64, win_size: u64, addr: u64) -> bool {
    win_size != 0 && addr >= win_base && addr.wrapping_sub(win_base) < win_size
}

#[inline(always)]
pub(super) unsafe fn heap_all_trans(ctx: &Ctx<'_>, n_slots: usize) -> bool {
    let p = ctx.params;
    if (p.cfg_flags & CFG_TRANS_ON) == 0 || ctx.tb.is_null() || ctx.tb_len == 0 || p.table_addr < p.heap_start {
        return false;
    }
    let delta = p.table_addr - p.heap_start;
    if (delta & 31) != 0 {
        return false;
    }
    let span = (n_slots as u64) << 5;
    if span > p.heap_end - p.heap_start || p.table_addr > p.heap_end - span {
        return false;
    }
    let mut idx = (delta >> 5) as usize;
    let end_idx = idx + n_slots;
    if end_idx > (ctx.tb_len << 6) {
        return false;
    }
    while idx < end_idx {
        let wi = idx >> 6;
        let bi = idx & 63;
        let take = (end_idx - idx).min(64 - bi);
        let m = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bi };
        if (unsafe { ctx.tb.add(wi).read_unaligned() } & m) != m {
            return false;
        }
        idx += take;
    }
    true
}

#[inline(always)]
pub(super) unsafe fn slot_is_trans(ctx: &Ctx<'_>, i: usize) -> bool {
    let p = ctx.params;
    let slot_addr = p.table_addr.wrapping_add((i as u64) << 5);
    if slot_addr < p.heap_start || slot_addr >= p.heap_end {
        return true;
    }
    if (p.cfg_flags & CFG_TRANS_ON) == 0 || ctx.tb.is_null() || ctx.tb_len == 0 {
        return false;
    }
    let delta = slot_addr - p.heap_start;
    if (delta & 31) != 0 {
        return false;
    }
    let idx = (delta >> 5) as usize;
    let wi = idx >> 6;
    if wi >= ctx.tb_len {
        return false;
    }
    ((unsafe { ctx.tb.add(wi).read_unaligned() } >> (idx & 63)) & 1) != 0
}

#[inline(never)]
unsafe fn try_inline_retire_multi(retired: *const u64, first: u64, last: u64, gens: u64) -> bool {
    if last - first >= VIEW_AREAS {
        return false;
    }
    let mut a = first;
    while a <= last {
        if unsafe { retired_entry(retired, a) } > gens {
            return false;
        }
        a += 1;
    }
    true
}

#[inline(always)]
unsafe fn granules_unowned_hit(
    granule: *const victory_blood::stamp_v5::V5GranuleEntry,
    e_target: u64,
    last_addr: u64,
    tg: u64,
) -> bool {
    let first = e_target & !0xffff;
    let last = last_addr & !0xffff;
    if ((last - first) >> 16) >= 4 {
        return false;
    }
    let mut p = first;
    loop {
        let ep = unsafe { granule.add(granule_idx(p)).read_unaligned() };
        if ep.tiles_gen != tg || ep.page != p {
            return false;
        }
        if p == last {
            return true;
        }
        p = p.wrapping_add(0x1_0000);
    }
}

#[inline(always)]
unsafe fn promote_check(ctx: &Ctx<'_>, e_target: u64, want: u64, tg: u64) -> bool {
    let start_page = e_target & !0xffff;
    if ctx.caches.v4.promote_check && !ctx.caches.v4.miss_v2_ptr.is_null() {
        let end_addr = e_target.wrapping_add(want);
        if end_addr >= e_target && ((end_addr - 1) & !0xffff) == start_page {
            let mp = unsafe { ctx.caches.v4.miss_v2_ptr.add(miss_slot_v2(start_page)).read_unaligned() };
            if mp.page == start_page
                && mp.tiles_gen == ctx.caches.v4.front_epoch
                && mp.frame_tagged == (ctx.params.cur_frame | REQ_BIT)
                && mp.skip_epoch == 0
            {
                return true;
            }
        }
    }
    if ctx.caches.promote_seen_ptr.is_null() || (tg & 1) != 0 {
        return false;
    }
    let end_page = e_target.saturating_add(want).saturating_add(0xffff) & !0xffff;
    let ep = unsafe { ctx.caches.promote_seen_ptr.add(promote_idx(start_page, end_page)).read_unaligned() };
    ep.tiles_gen == tg && ep.frame == ctx.params.cur_frame && ep.start_page == start_page && ep.end_page == end_page
}

#[inline(always)]
pub(super) unsafe fn try_inline_retire(
    ctx: &Ctx<'_>,
    e_target: u64,
    e_size: u32,
    c_full: u32,
    exp_dev: u64,
    h_gens: u64,
    has_keys: bool,
) -> bool {
    let c4 = &ctx.caches.v4;
    if c4.retired_ptr.is_null()
        || (c4.unowned_ptr.is_null() && ctx.caches.unowned_granule_ptr.is_null())
        || !c4.host_reval_on
    {
        return false;
    }
    let full_len = if c_full == 0 { e_size } else { c_full };
    if e_size != full_len || exp_dev == 0 || exp_dev == e_target {
        return false;
    }
    if is_window_bda(ctx.params.win_base, ctx.params.win_size, exp_dev) {
        return false;
    }
    let len = u64::from(full_len);
    let want = if len == 0 { 1 } else { len };
    let end_minus_1 = e_target.wrapping_add(want - 1);
    let no_ovf = end_minus_1 >= e_target;
    let last_addr = if no_ovf { end_minus_1 } else { u64::MAX };
    let first = e_target >> AREA_SHIFT;
    let last = last_addr >> AREA_SHIFT;
    if first == last {
        if unsafe { retired_entry(c4.retired_ptr, first) } > h_gens {
            return false;
        }
    } else if !unsafe { try_inline_retire_multi(c4.retired_ptr, first, last, h_gens) } {
        return false;
    }
    let tg = c4.unowned_tiles_gen;
    let mut ok = false;
    if !c4.unowned_ptr.is_null() {
        let up = unsafe { c4.unowned_ptr.add(unowned_idx(e_target, want)).read_unaligned() };
        ok = up.tiles_gen == tg && up.target == e_target && up.want == want;
    }
    if !ok && !ctx.caches.unowned_granule_ptr.is_null() && no_ovf && (tg & 1) == 0 {
        ok = unsafe { granules_unowned_hit(ctx.caches.unowned_granule_ptr, e_target, last_addr, tg) };
    }
    if !ok {
        return false;
    }
    if !has_keys && !c4.promote_off {
        return unsafe { promote_check(ctx, e_target, want, tg) };
    }
    true
}

#[inline(never)]
unsafe fn try_inline_tile_rest(
    tile_cache: *const victory_blood::stamp_v3::V3TileEntry,
    tile_gen: u64,
    target: u64,
    end_addr: u64,
    exp_dev: u64,
) -> bool {
    for ti in 1..8usize {
        let ep = unsafe { tile_cache.add(ti).read_unaligned() };
        if ep.tiles_gen == tile_gen && ep.lo <= target && end_addr <= ep.end {
            return ep.base_dev.wrapping_add(target - ep.lo) == exp_dev;
        }
    }
    false
}

#[inline(always)]
pub(super) unsafe fn try_inline_tile(
    tile_cache: *const victory_blood::stamp_v3::V3TileEntry,
    tile_gen: u64,
    target: u64,
    size: u32,
    exp_dev: u64,
) -> bool {
    if tile_cache.is_null() || (tile_gen & 1) != 0 {
        return false;
    }
    let end_addr = target.wrapping_add(u64::from(size));
    if end_addr < target {
        return false;
    }
    let ep = unsafe { tile_cache.read_unaligned() };
    if ep.tiles_gen == tile_gen && ep.lo <= target && end_addr <= ep.end {
        return ep.base_dev.wrapping_add(target - ep.lo) == exp_dev;
    }
    unsafe { try_inline_tile_rest(tile_cache, tile_gen, target, end_addr, exp_dev) }
}
