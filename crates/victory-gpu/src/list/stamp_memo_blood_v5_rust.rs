//! Inlined const-generic AVX2 Rust scanner mirroring `blood/kernels/stamp_v5.blood`
//! (`VICTORY_STAMP_MEMO_RUST_V5`: default OFF until proven faster on pinned-core A/B).
//!
//! Eliminates the cross-crate FFI boundary, 320-byte `StampV5Cfg` stack materialization,
//! and hot-loop runtime flag checks by monomorphizing on
//! `(HAS_SKIP, HEAP_ACTIVE, TRACK_UNINDEXED)`.
//! Produces bit-identical `StampV5Out`, `out_slow`, `out_tex`, `out_cb`, and `out_renew`
//! buffers for `victory_blood::stamp_v5::finish_callbacks`.

use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_LIVE_VULKAN,
    CFG_RECORDING, CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED,
    FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TILE, FLAG_TEX_NZ, FLAG_VOLATILE, RENEW_GENS,
    RENEW_TILE, RecordedTex, ScanParams, StampCold, StampHot, VIEW_TAG,
};
use victory_blood::stamp_v5::{StampV5Out, V5InlineCaches, V5_MAX_SLOTS};

#[path = "stamp_memo_blood_v5_rust_reval.rs"]
mod reval;
use reval::{heap_all_trans, is_window_bda, slot_is_trans, try_inline_retire, try_inline_tile};

const CTRL_EMPTY: u8 = 0xff;
const FX_K: u64 = 0xf135_7aea_2e62_a9c5;
const FREES_MASK: u32 = 0x3_ffff;
const EPOCH_MASK: u64 = 0xffff;
const DIRTY_MASK: u64 = 0x0f_ffff;
const UNINDEXED_GRANULES: u64 = 65521;
const SLOT_MARK: u32 = 0x4d54_5376;

const CB_TILE: u64 = 1u64 << 36;
const CB_GENS: u64 = 1u64 << 37;
const CB_FRAME: u64 = 1u64 << 38;
const CB_KIND0: u64 = 1u64 << 39;
const CB_HAS_KEYS: u64 = 1u64 << 40;
const CB_HAS_K1: u64 = 1u64 << 41;
const CB_VOLATILE: u64 = 1u64 << 42;

#[derive(Clone, Copy)]
struct Ctx<'a> {
    frees: *const u32,
    key_epochs: *const u32,
    dirty_bits: *const u64,
    unindexed_bits: *const u64,
    tb: *const u64,
    tb_len: usize,
    tw: *const u8,
    out_slow: *mut u32,
    out_tex: *mut RecordedTex,
    out_tex_cap: usize,
    out_cb: *mut u64,
    out_cb_cap: usize,
    out_renew: *mut u32,
    out_renew_cap: usize,
    params: &'a ScanParams,
    caches: &'a V5InlineCaches,
    skip_bits: [u64; 4],
    skip_base: usize,
    can_renew: bool,
    reval_on: bool,
    frame_on: bool,
    retire_scoped_on: bool,
}

#[inline(always)]
fn seal_of(i: u32, generation: u32) -> u32 {
    SLOT_MARK ^ i.wrapping_mul(0x9e37_79b1) ^ generation.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}

#[inline(always)]
fn epoch_bucket(key: u64) -> usize {
    ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & (EPOCH_MASK as usize)
}

#[inline(always)]
fn dirty_bucket(key: u64) -> usize {
    let mut x = key >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (x >> 32) as usize & (DIRTY_MASK as usize)
}

#[inline(always)]
unsafe fn match_tag_bits(ctrl_ptr: *const u8, tag: u8) -> (u32, u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use core::arch::x86_64::*;
        let g = _mm_loadu_si128(ctrl_ptr.cast());
        let mm = _mm_movemask_epi8(_mm_cmpeq_epi8(g, _mm_set1_epi8(tag as i8))) as u32;
        let em = _mm_movemask_epi8(_mm_cmpeq_epi8(g, _mm_set1_epi8(CTRL_EMPTY as i8))) as u32;
        return (mm, em);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let mut mm = 0u32;
        let mut em = 0u32;
        for j in 0..16usize {
            let b = unsafe { *ctrl_ptr.add(j) };
            if b == tag {
                mm |= 1 << j;
            } else if b == CTRL_EMPTY {
                em |= 1 << j;
            }
        }
        (mm, em)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn validate_slot<const TRACK_UNINDEXED: bool>(
    h: &StampHot, c: &StampCold, slot: usize, ctx: &Ctx<'_>, out: &mut StampV5Out,
    slot_ptr: *const u8, i: usize, w1: u32, w2: u32, slot_size: u32, is_kind0: bool,
    tex_count: usize, cb_tex_reserved: usize, cb_count: usize,
) -> usize {
    let p = ctx.params;
    if is_kind0 && unsafe { ctx.frees.add((w1 & FREES_MASK) as usize).read_unaligned() } != h.frees {
        return 0;
    }
    let e_size = h.size;
    if slot_size != e_size {
        return 0;
    }
    let fl = h.flags;
    let e_target = h.target;
    let mut exp_dev = 0u64;
    let mut act = 0u32;
    let has_keys = (fl & FLAG_HAS_KEYS) != 0;

    if e_target >= 0x10000 {
        exp_dev = h.dev;
        if (fl & FLAG_HAS_TILE) != 0 {
            let c_full = c.full;
            let tg = p.tile_gen;
            if (tg & 1) != 0 || c.tile_mirrors != p.tile_mirrors || (c_full != 0 && c_full != e_size) {
                return 0;
            }
            if c.tile_gen != tg {
                if ctx.reval_on && ctx.can_renew && exp_dev != 0 {
                    if unsafe { try_inline_tile(ctx.caches.v4.tile_cache_ptr, tg, e_target, e_size, exp_dev) } {
                        act |= 1;
                    } else if cb_count < ctx.out_cb_cap {
                        act |= 4;
                    } else {
                        return 0;
                    }
                } else {
                    return 0;
                }
            }
        } else {
            let h_gens = h.gens;
            if h_gens == u64::MAX {
                return 0;
            }
            if h_gens != p.cur_gens {
                if ctx.retire_scoped_on && ctx.can_renew && exp_dev != 0 && exp_dev != e_target {
                    if unsafe { try_inline_retire(ctx, e_target, e_size, c.full, exp_dev, h_gens, has_keys) } {
                        act |= 2;
                    } else if cb_count < ctx.out_cb_cap {
                        act |= 8;
                    } else {
                        return 0;
                    }
                } else {
                    return 0;
                }
            }
        }
    }

    if e_size != 0
        && (fl & FLAG_TEX_NZ) == 0
        && e_target >= 0x10000
        && (exp_dev == 0 || (exp_dev == e_target && (p.cfg_flags & CFG_LIVE_VULKAN) != 0))
    {
        return 0;
    }

    let w45 = unsafe { slot_ptr.add(16).cast::<u64>().read_unaligned() };
    let w67 = unsafe { slot_ptr.add(24).cast::<u64>().read_unaligned() };
    let exp_w67 = u64::from(h.word6) | (u64::from(seal_of(w1, w2)) << 32);
    if ((w45 ^ exp_dev) | (w67 ^ exp_w67)) != 0 {
        return 0;
    }

    let recording = (p.cfg_flags & CFG_RECORDING) != 0;
    let has_k1 = (fl & FLAG_HAS_KEY1) != 0;
    let mut need_tex = 0usize;
    let (mut emit_k0, mut emit_k1) = (0u64, 0u64);

    if has_keys {
        let dirty_any = (p.cfg_flags & CFG_DIRTY_ANY) != 0;
        if dirty_any && (p.cfg_flags & CFG_DIRTY_FILTER) == 0 {
            return 0;
        }
        if recording {
            need_tex = if has_k1 { 2 } else { 1 };
            if tex_count + cb_tex_reserved + need_tex > ctx.out_tex_cap {
                return 0;
            }
        }
        if h.frame != p.cur_frame {
            if !(ctx.frame_on && ctx.can_renew) || cb_count >= ctx.out_cb_cap {
                return 0;
            }
            act |= 16;
        }
        let k0 = c.key0;
        if unsafe { ctx.key_epochs.add(epoch_bucket(k0)).read_unaligned() } != h.epoch0 {
            return 0;
        }
        if dirty_any {
            let db = dirty_bucket(k0);
            if (unsafe { ctx.dirty_bits.add(db >> 6).read_unaligned() } & (1u64 << (db & 63))) != 0 {
                return 0;
            }
        }
        if has_k1 {
            let k1 = c.key1;
            if unsafe { ctx.key_epochs.add(epoch_bucket(k1)).read_unaligned() } != h.epoch1 {
                return 0;
            }
            if dirty_any {
                let db = dirty_bucket(k1);
                if (unsafe { ctx.dirty_bits.add(db >> 6).read_unaligned() } & (1u64 << (db & 63))) != 0 {
                    return 0;
                }
            }
            emit_k1 = k1;
        }
        if recording {
            emit_k0 = k0;
        }
    }

    if TRACK_UNINDEXED && e_target >= 0x10000 {
        let needs_marks = if (fl & FLAG_HAS_TILE) != 0 {
            u64::from(e_size) > 0x10000 - (e_target & 0xffff)
        } else {
            is_window_bda(p.win_base, p.win_size, exp_dev) && e_size > 1
        };
        if needs_marks {
            return 0;
        }
        let gr = (e_target >> 12) % UNINDEXED_GRANULES;
        if (unsafe { ctx.unindexed_bits.add((gr >> 6) as usize).read_unaligned() } & (1u64 << (gr & 63))) == 0 {
            return 0;
        }
    }

    if (act & 28) != 0 {
        if cb_count >= ctx.out_cb_cap {
            return 0;
        }
        let mut flags = (slot as u64) | ((i as u64) << 28);
        if (act & 5) != 0 { flags |= CB_TILE; }
        if (act & 10) != 0 { flags |= CB_GENS; }
        if (act & 16) != 0 { flags |= CB_FRAME; }
        if is_kind0 { flags |= CB_KIND0; }
        if has_keys { flags |= CB_HAS_KEYS; }
        if has_k1 { flags |= CB_HAS_K1; }
        if (fl & FLAG_VOLATILE) != 0 { flags |= CB_VOLATILE; }
        unsafe { ctx.out_cb.add(cb_count).write_unaligned(flags) };
        return 4 + need_tex;
    }

    if (act & 3) != 0 {
        let ti = usize::from((act & 1) != 0);
        let ri = usize::from((act & 2) != 0);
        let mut rn = out.out_renew_count as usize;
        if rn + ti + ri > ctx.out_renew_cap {
            return 0;
        }
        if ti != 0 {
            unsafe { ctx.out_renew.add(rn).write_unaligned((slot as u32) | RENEW_TILE) };
            rn += 1;
            out.out_tile_inline += 1;
        }
        if ri != 0 {
            unsafe { ctx.out_renew.add(rn).write_unaligned((slot as u32) | RENEW_GENS) };
            rn += 1;
            out.out_retire_inline += 1;
            out.out_note_stamps += 1;
            out.out_note_bytes += u64::from(e_size);
        }
        out.out_renew_count = rn as u64;
    }

    if need_tex != 0 {
        let volatile = u32::from((fl & FLAG_VOLATILE) != 0);
        let out_p = unsafe { ctx.out_tex.add(tex_count) };
        unsafe {
            out_p.write_unaligned(RecordedTex { key: emit_k0, epoch: h.epoch0, volatile });
            if need_tex == 2 {
                out_p.add(1).write_unaligned(RecordedTex { key: emit_k1, epoch: h.epoch1, volatile });
            }
        }
    }
    1 + need_tex
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_collision<const TRACK_UNINDEXED: bool>(
    ctrl: &[u8], hot: &[StampHot], cold: &[StampCold], mask: usize, ctx: &Ctx<'_>,
    out: &mut StampV5Out, slot_ptr: *const u8, i: usize, w1: u32, w2: u32, slot_size: u32,
    k: u64, tag: u8, start_pos: usize, is_kind0: bool,
    tex_count: usize, cb_tex_reserved: usize, cb_count: usize,
) -> usize {
    let mut step = 16usize;
    let mut pos = (start_pos + step) & mask;
    loop {
        let (mut mm, em) = unsafe { match_tag_bits(ctrl.as_ptr().add(pos), tag) };
        while mm != 0 {
            let tz = mm.trailing_zeros() as usize;
            let slot = (pos + tz) & mask;
            let h = unsafe { hot.get_unchecked(slot) };
            if h.key == k {
                let c = unsafe { cold.get_unchecked(slot) };
                return unsafe {
                    validate_slot::<TRACK_UNINDEXED>(
                        h, c, slot, ctx, out, slot_ptr, i, w1, w2, slot_size, is_kind0,
                        tex_count, cb_tex_reserved, cb_count,
                    )
                };
            }
            mm &= mm - 1;
        }
        if em != 0 {
            return 0;
        }
        step += 16;
        pos = (pos + step) & mask;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn probe_and_validate<const TRACK_UNINDEXED: bool>(
    ctrl: &[u8], hot: &[StampHot], cold: &[StampCold], mask: usize, ctx: &Ctx<'_>,
    out: &mut StampV5Out, slot_ptr: *const u8, i: usize, w1: u32, w2: u32, slot_size: u32,
    is_kind0: bool, tex_count: usize, cb_tex_reserved: usize, cb_count: usize,
) -> usize {
    let k = u64::from(w1) | (u64::from(w2) << 32);
    let hash = k.wrapping_mul(FX_K);
    let tag = (hash >> 57) as u8;
    let pos = (hash >> 26) as usize & mask;
    let (mut mm, em) = unsafe { match_tag_bits(ctrl.as_ptr().add(pos), tag) };
    while mm != 0 {
        let tz = mm.trailing_zeros() as usize;
        let slot = (pos + tz) & mask;
        let h = unsafe { hot.get_unchecked(slot) };
        if h.key == k {
            let c = unsafe { cold.get_unchecked(slot) };
            return unsafe {
                validate_slot::<TRACK_UNINDEXED>(
                    h, c, slot, ctx, out, slot_ptr, i, w1, w2, slot_size, is_kind0,
                    tex_count, cb_tex_reserved, cb_count,
                )
            };
        }
        mm &= mm - 1;
    }
    if em != 0 {
        return 0;
    }
    unsafe {
        probe_collision::<TRACK_UNINDEXED>(
            ctrl, hot, cold, mask, ctx, out, slot_ptr, i, w1, w2, slot_size, k, tag, pos,
            is_kind0, tex_count, cb_tex_reserved, cb_count,
        )
    }
}

#[inline(always)]
fn next_unskipped(skip_bits: [u64; 4], skip_base: usize, mut cur: usize, n_slots: usize) -> usize {
    while cur < n_slots {
        let abs = skip_base + cur;
        let wi = abs >> 6;
        if wi >= 4 {
            return cur;
        }
        let bi = abs & 63;
        let todo = (!skip_bits[wi]) >> bi;
        if todo != 0 {
            return cur + todo.trailing_zeros() as usize;
        }
        cur += 64 - bi;
    }
    n_slots
}

#[inline]
unsafe fn scan_impl<const HAS_SKIP: bool, const HEAP_ACTIVE: bool, const TRACK_UNINDEXED: bool>(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    mask: usize,
    ctx: &Ctx<'_>,
    n_slots: usize,
) -> StampV5Out {
    let mut out = StampV5Out { out_scanned_len: n_slots as u64, ..StampV5Out::default() };
    let cfg = ctx.params.cfg_flags;
    let kind0_on = (cfg & CFG_KIND0_ON) != 0;
    let title_fast = (cfg & CFG_TITLE_FAST) != 0;
    let (mut slow_count, mut hits, mut kind0_hits, mut zeros, mut extra_zeros) = (0usize, 0u64, 0u64, 0u64, 0u64);
    let (mut tex_count, mut cb_tex_reserved, mut cb_count) = (0usize, 0usize, 0usize);

    let mut run_slot = |i: usize, slot_ptr: *const u8| -> bool {
        let w01 = unsafe { slot_ptr.cast::<u64>().read_unaligned() };
        let w23 = unsafe { slot_ptr.add(8).cast::<u64>().read_unaligned() };
        let w0 = w01 as u32;
        let w2 = w23 as u32;
        if w0 != VIEW_TAG {
            if w01 == 0 && w2 == 0 {
                zeros += 1;
                return false;
            }
            out.out_scanned_len = (i + 1) as u64;
            out.out_stopped_foreign = 1;
            return true;
        }
        let w1 = (w01 >> 32) as u32;
        let slot_size = (w23 >> 32) as u32;
        let kind = w2 >> 30;
        let is_kind0 = kind == 0;
        if (kind != 1 && kind != 2 && !(is_kind0 && kind0_on))
            || (title_fast && (unsafe { slot_ptr.add(20).cast::<u32>().read_unaligned() } & 0x8000_0000) != 0)
            || (HEAP_ACTIVE && !unsafe { slot_is_trans(ctx, i) })
        {
            unsafe { ctx.out_slow.add(slow_count).write_unaligned(i as u32) };
            slow_count += 1;
            return false;
        }
        let res = unsafe {
            probe_and_validate::<TRACK_UNINDEXED>(
                ctrl, hot, cold, mask, ctx, &mut out, slot_ptr, i, w1, w2, slot_size,
                is_kind0, tex_count, cb_tex_reserved, cb_count,
            )
        };
        if res == 0 {
            unsafe { ctx.out_slow.add(slow_count).write_unaligned(i as u32) };
            slow_count += 1;
        } else if res < 4 {
            tex_count += res - 1;
            hits += 1;
            if is_kind0 { kind0_hits += 1; }
        } else {
            cb_tex_reserved += res - 4;
            cb_count += 1;
        }
        false
    };

    if HAS_SKIP && ctx.skip_base + n_slots <= 64 {
        let len_mask = if n_slots == 64 { u64::MAX } else { (1u64 << n_slots) - 1 };
        let mut todo = !(ctx.skip_bits[0] >> ctx.skip_base) & len_mask;
        while todo != 0 {
            let i = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            if run_slot(i, unsafe { ctx.tw.add(i << 5) }) {
                break;
            }
        }
    } else if !HAS_SKIP && !HEAP_ACTIVE {
        let mut i = 0usize;
        while i < n_slots {
            let slot_ptr = unsafe { ctx.tw.add(i << 5) };
            let w01 = unsafe { slot_ptr.cast::<u64>().read_unaligned() };
            let w2 = unsafe { slot_ptr.add(8).cast::<u32>().read_unaligned() };
            if w01 == 0 && w2 == 0 && i + 4 <= n_slots {
                let z = unsafe {
                    (slot_ptr.add(32).cast::<u64>().read_unaligned() | u64::from(slot_ptr.add(40).cast::<u32>().read_unaligned()))
                        | (slot_ptr.add(64).cast::<u64>().read_unaligned() | u64::from(slot_ptr.add(72).cast::<u32>().read_unaligned()))
                        | (slot_ptr.add(96).cast::<u64>().read_unaligned() | u64::from(slot_ptr.add(104).cast::<u32>().read_unaligned()))
                };
                if z == 0 {
                    extra_zeros += 4;
                    i += 4;
                    continue;
                }
            }
            if run_slot(i, slot_ptr) {
                break;
            }
            i += 1;
        }
    } else {
        let mut i = 0usize;
        loop {
            if HAS_SKIP {
                i = next_unskipped(ctx.skip_bits, ctx.skip_base, i, n_slots);
            }
            if i >= n_slots {
                break;
            }
            if run_slot(i, unsafe { ctx.tw.add(i << 5) }) {
                break;
            }
            i += 1;
        }
    }

    out.out_slow_count = slow_count as u64;
    out.out_hits = hits;
    out.out_kind0_hits = kind0_hits;
    out.out_zeros = zeros + extra_zeros;
    out.out_tex_count = tex_count as u64;
    out.out_cb_count = cb_count as u64;
    out
}

/// Const-generic inlined Rust equivalent of `victory_blood::stamp_v5::scan_v5_kernel_raw`.
///
/// # Safety
/// Same raw pointer invariants as `victory_blood::stamp_v5::scan_v5_kernel_raw`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn scan_v5_rust_raw(
    memo: &BloodStampMemo,
    frees_ptr: *const u32,
    key_epochs_ptr: *const u32,
    dirty_bits_ptr: *const u64,
    unindexed_bits_ptr: *const u64,
    trans_bits_ptr: *const u64,
    trans_bits_len: usize,
    table_words_ptr: *const u32,
    n_slots: usize,
    params: &ScanParams,
    out_slow_ptr: *mut u32,
    out_slow_cap: usize,
    out_tex_ptr: *mut RecordedTex,
    out_tex_cap: usize,
    out_renew_ptr: *mut u32,
    out_renew_cap: usize,
    skip_done: Option<(&[u64; 4], usize)>,
    caches: &V5InlineCaches,
    reval_on: bool,
    frame_on: bool,
    retire_scoped_on: bool,
    cb_buf: &mut std::mem::MaybeUninit<[u64; 256]>,
) -> Option<StampV5Out> {
    if n_slots == 0 || n_slots > 256 || n_slots > V5_MAX_SLOTS || out_slow_cap < n_slots
        || (params.cfg_flags & CFG_TABLE_ALIGNED) == 0
        || (params.heap_start != params.heap_end && params.heap_stride != 32)
        || frees_ptr.is_null() || key_epochs_ptr.is_null() || dirty_bits_ptr.is_null()
        || unindexed_bits_ptr.is_null() || table_words_ptr.is_null()
    { return None; }
    let (ctrl, hot, cold, mask_u64) = victory_blood::stamp_v5::memo_raw_parts(memo);
    let mask = (mask_u64 & 0x0fff_ffff) as usize;
    if mask_u64 > 0x0fff_ffff || ctrl.len() < mask + 17 || hot.len() <= mask || cold.len() <= mask {
        return None;
    }
    let can_renew = !out_renew_ptr.is_null() && out_renew_cap != 0;
    let (skip_bits, skip_base) = skip_done.map_or(([0; 4], 0), |(b, s)| (*b, s));
    let ctx = Ctx {
        frees: frees_ptr, key_epochs: key_epochs_ptr, dirty_bits: dirty_bits_ptr,
        unindexed_bits: unindexed_bits_ptr, tb: trans_bits_ptr,
        tb_len: if trans_bits_ptr.is_null() { 0 } else { trans_bits_len },
        tw: table_words_ptr.cast::<u8>(), out_slow: out_slow_ptr, out_tex: out_tex_ptr,
        out_tex_cap: if out_tex_ptr.is_null() { 0 } else { out_tex_cap },
        out_cb: cb_buf.as_mut_ptr().cast::<u64>(), out_cb_cap: if can_renew { 256 } else { 0 },
        out_renew: out_renew_ptr, out_renew_cap: if can_renew { out_renew_cap } else { 0 },
        params, caches, skip_bits, skip_base, can_renew,
        reval_on: reval_on && can_renew, frame_on: frame_on && can_renew,
        retire_scoped_on: retire_scoped_on && can_renew,
    };
    let heap_active = params.heap_start != params.heap_end && !unsafe { heap_all_trans(&ctx, n_slots) };
    let track = (params.cfg_flags & CFG_TRACK_UNINDEXED) != 0;
    let has_skip = skip_done.is_some();
    let out = unsafe {
        match (has_skip, heap_active, track) {
            (false, false, true) => scan_impl::<false, false, true>(ctrl, hot, cold, mask, &ctx, n_slots),
            (false, false, false) => scan_impl::<false, false, false>(ctrl, hot, cold, mask, &ctx, n_slots),
            (true, false, true) => scan_impl::<true, false, true>(ctrl, hot, cold, mask, &ctx, n_slots),
            (true, false, false) => scan_impl::<true, false, false>(ctrl, hot, cold, mask, &ctx, n_slots),
            (false, true, true) => scan_impl::<false, true, true>(ctrl, hot, cold, mask, &ctx, n_slots),
            (false, true, false) => scan_impl::<false, true, false>(ctrl, hot, cold, mask, &ctx, n_slots),
            (true, true, true) => scan_impl::<true, true, true>(ctrl, hot, cold, mask, &ctx, n_slots),
            (true, true, false) => scan_impl::<true, true, false>(ctrl, hot, cold, mask, &ctx, n_slots),
        }
    };
    Some(out)
}
