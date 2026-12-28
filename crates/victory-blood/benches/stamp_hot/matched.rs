use std::hint::black_box;
use std::simd::{cmp::SimdPartialEq, u8x16};

use victory_blood::stamp_hot::{
    HOT_CB_FRAME, HOT_CB_GENS, HOT_CB_HAS_K1, HOT_CB_HAS_KEYS, HOT_CB_I_MASK, HOT_CB_I_SHIFT,
    HOT_CB_KIND0, HOT_CB_SLOT_MASK, HOT_CB_TILE, HOT_CB_VOLATILE,
};
use victory_blood::stamp_memo::{
    CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_RECORDING, CFG_TABLE_ALIGNED,
    CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, FLAG_HAS_KEY1, FLAG_HAS_KEYS, FLAG_HAS_TARGET,
    FLAG_HAS_TILE, FLAG_KIND0, FLAG_VOLATILE, FrameRenewal, RENEW_FRAME_REFRESH,
    RENEW_FRAME_SHARED, RENEW_GENS, RENEW_TILE, RecordedTex, ScanParams, ScanStats, StampCold,
    StampHot, VIEW_TAG, record_key,
};

#[inline(always)]
pub(super) fn seal_of(i: u32, g: u32) -> u32 {
    0x4d54_5376u32
        ^ i.wrapping_mul(0x9e37_79b1)
        ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}

#[inline(always)]
pub(super) fn epoch_bucket(key: u64) -> usize {
    ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & 0xffff
}

#[inline(always)]
fn dirty_bucket(key: u64) -> usize {
    let mut x = key >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    ((x >> 32) & 0x0f_ffff) as usize
}

pub(super) struct MatchedMap {
    pub ctrl: Vec<u8>,
    pub hot: Vec<StampHot>,
    pub cold: Vec<StampCold>,
    pub mask: u64,
}

impl MatchedMap {
    pub(super) fn build(tables: &[[u32; 8]], cap: usize) -> Self {
        let cap = cap.max(256);
        let mask = (cap - 1) as u64;
        let mut ctrl = vec![0xffu8; cap + 16];
        let mut hot = vec![StampHot::default(); cap];
        let mut cold = vec![StampCold::default(); cap];
        for &row in tables {
            let (w1, w2) = (row[1], row[2]);
            let k = record_key(w1, w2);
            let h = k.wrapping_mul(0xf135_7aea_2e62_a9c5);
            let tag = (h >> 57) as u8;
            let mut pos = ((h >> 26) & mask) as usize;
            let mut step = 0usize;
            let mut placed = false;
            loop {
                for b in 0..16usize {
                    let s = (pos + b) & (mask as usize);
                    if ctrl[s] == tag && hot[s].key == k {
                        placed = true;
                        break;
                    }
                    if ctrl[s] == 0xff {
                        ctrl[s] = tag;
                        if s < 16 {
                            ctrl[s + cap] = tag;
                        }
                        let idx = (w1 - 0x10000) / 11;
                        let target = 0x6f00_0000_0000u64 + (idx as u64) * 0x10000;
                        let dev = u64::from(row[4]) | (u64::from(row[5]) << 32);
                        let kind = w2 >> 30;
                        let has_tile = idx % 16 == 0;
                        let has_keys = idx % 3 == 0;
                        let mut flags = FLAG_HAS_TARGET;
                        if has_tile { flags |= FLAG_HAS_TILE; }
                        if has_keys { flags |= FLAG_HAS_KEYS; }
                        if has_keys && idx % 9 == 0 { flags |= FLAG_HAS_KEY1; }
                        if kind == 0 { flags |= FLAG_KIND0; }
                        let k0 = if has_keys { 0x3333_0000 + (idx as u64) * 19 } else { 0 };
                        let k1 = if has_keys && idx % 9 == 0 { 0x4444_0000 + (idx as u64) * 23 } else { 0 };
                        let ep = 7 + (idx % 4);
                        hot[s] = StampHot {
                            key: k,
                            dev,
                            target,
                            gens: if idx % 7 == 0 { 41 } else { 42 },
                            frame: if has_keys && idx % 10 == 0 { 100 } else { 101 },
                            size: 256,
                            word6: row[6],
                            frees: if kind == 0 { 1 + (idx % 5) } else { 0 },
                            flags,
                            epoch0: ep,
                            epoch1: ep,
                        };
                        cold[s] = StampCold {
                            key0: k0,
                            key1: k1,
                            owner_note: 0,
                            tile_gen: if has_tile { 8 } else { 10 },
                            tile_mirrors: 3,
                            full: 256,
                            tex: 0,
                        };
                        placed = true;
                        break;
                    }
                }
                if placed {
                    break;
                }
                step += 16;
                pos = (pos + step) & (mask as usize);
            }
        }
        Self { ctrl, hot, cold, mask }
    }
}

#[inline(never)]
pub(super) fn real_reval_tile(t: u64, _s: u64, _d: u64) -> bool {
    black_box(t != 0)
}
#[inline(never)]
pub(super) fn real_renew_frame(h: &StampHot, _c: &StampCold, _f: u64) -> FrameRenewal {
    if black_box(h.key & 1) == 0 { FrameRenewal::Shared } else { FrameRenewal::Refresh }
}
#[inline(never)]
pub(super) fn real_reval_gens(h: &StampHot, _c: &StampCold) -> bool {
    black_box(h.target != 0)
}

/// Matched-algorithm 100%-safe SIMD Rust implementation using the exact same `out_cb`
/// pending queue design as `blood/kernels/stamp_hot.blood`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn matched_safe_rust<F, G, H>(
    map: &MatchedMap,
    frees: &[u32],
    key_epochs: &[u32],
    dirty_bits: &[u64],
    unindexed_bits: &[u64],
    table_words: &[u32],
    params: &ScanParams,
    skip_done: Option<(&[u64; 4], usize)>,
    out_slow: &mut [u32],
    out_tex: &mut [RecordedTex],
    out_renew: &mut [u32],
    mut reval_tile: F,
    mut renew_frame: G,
    mut reval_gens: H,
) -> ScanStats
where
    F: FnMut(u64, u64, u64) -> bool,
    G: FnMut(&StampHot, &StampCold, u64) -> FrameRenewal,
    H: FnMut(&StampHot, &StampCold) -> bool,
{
    let (ctrl, hot, cold, mask) = (&map.ctrl[..], &map.hot[..], &map.cold[..], map.mask);
    let n_slots = table_words.len() / 8;
    let cfg = params.cfg_flags;
    let dirty_any = (cfg & CFG_DIRTY_ANY) != 0;
    let dirty_filter = (cfg & CFG_DIRTY_FILTER) != 0;
    let kind0_on = (cfg & CFG_KIND0_ON) != 0;
    let recording = (cfg & CFG_RECORDING) != 0;
    let aligned = (cfg & CFG_TABLE_ALIGNED) != 0;
    let track_unindexed = (cfg & CFG_TRACK_UNINDEXED) != 0;
    let title_fast = (cfg & CFG_TITLE_FAST) != 0;
    let cur_gens = params.cur_gens;
    let cur_frame = params.cur_frame;
    let win_base = params.win_base;
    let win_size = params.win_size;
    let p_tile_gen = params.tile_gen;
    let p_tile_mirrors = params.tile_mirrors;
    let out_tex_cap = out_tex.len();
    let out_cb_cap = out_renew.len().min(256);

    let mut cb_buf = [0u64; 256];
    let mut cb_count = 0usize;
    let mut cb_tex_reserved = 0usize;
    let mut slow_count = 0usize;
    let mut hits = 0u64;
    let mut kind0_hits = 0u64;
    let mut zeros = 0u64;
    let mut tex_count = 0usize;
    let mut scanned_len = n_slots;
    let mut stopped_foreign = false;

    let mut i = 0usize;
    while i < n_slots {
        if let Some((bits, base)) = skip_done {
            let abs = base + i;
            if (bits[abs >> 6] >> (abs & 63)) & 1 != 0 {
                i += 1;
                continue;
            }
        }
        let off = i * 8;
        let w0 = table_words[off];
        if w0 != VIEW_TAG {
            if w0 == 0 && table_words[off + 1] == 0 && table_words[off + 2] == 0 {
                zeros += 1;
                i += 1;
                continue;
            }
            scanned_len = i + 1;
            stopped_foreign = true;
            break;
        }
        let w1 = table_words[off + 1];
        let w2 = table_words[off + 2];
        let kind = w2 >> 30;
        let is_kind0 = kind == 0;
        if !aligned
            || (kind != 1 && kind != 2 && !(is_kind0 && kind0_on))
            || (title_fast && (table_words[off + 5] & 0x8000_0000) != 0)
        {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
            i += 1;
            continue;
        }

        let k = record_key(w1, w2);
        let h = k.wrapping_mul(0xf135_7aea_2e62_a9c5);
        let tag = (h >> 57) as u8;
        let mut pos = ((h >> 26) & mask) as usize;
        let mut step = 0usize;
        let mut found = false;
        let mut ok = false;
        let tag_v = u8x16::splat(tag);
        let empty_v = u8x16::splat(0xff);

        loop {
            let g = u8x16::from_slice(&ctrl[pos..pos + 16]);
            let mut mm = g.simd_eq(tag_v).to_bitmask() as u32;
            let em = g.simd_eq(empty_v).to_bitmask() as u32;
            while mm != 0 {
                let tz = mm.trailing_zeros() as usize;
                let slot = (pos + tz) & (mask as usize);
                let e = &hot[slot];
                if e.key == k {
                    found = true;
                    let fl = e.flags;
                    let mut valid = true;
                    let mut need_tile = false;
                    let mut need_gens = false;
                    let mut need_frame = false;

                    if is_kind0 && frees[(w1 & 0x3_ffff) as usize] != e.frees {
                        valid = false;
                    }
                    let mut exp_dev = 0u64;
                    if valid && e.target >= 0x10000 {
                        if (fl & FLAG_HAS_TILE) != 0 {
                            let c = &cold[slot];
                            if (p_tile_gen & 1) != 0
                                || c.tile_mirrors != p_tile_mirrors
                                || (c.full != 0 && c.full != e.size)
                            {
                                valid = false;
                            } else if c.tile_gen != p_tile_gen {
                                if e.dev != 0 && cb_count < out_cb_cap {
                                    need_tile = true;
                                } else {
                                    valid = false;
                                }
                            }
                        } else if e.gens != u64::MAX && e.gens == cur_gens {
                            valid = true;
                        } else if e.gens != u64::MAX && e.dev != 0 && e.dev != e.target && cb_count < out_cb_cap {
                            need_gens = true;
                        } else {
                            valid = false;
                        }
                        exp_dev = e.dev;
                    }
                    if valid {
                        let d0 = table_words[off + 3] ^ e.size;
                        let d1 = table_words[off + 4] ^ (exp_dev as u32);
                        let d2 = table_words[off + 5] ^ ((exp_dev >> 32) as u32);
                        let d3 = table_words[off + 6] ^ e.word6;
                        let d4 = table_words[off + 7] ^ seal_of(w1, w2);
                        valid = (d0 | d1 | d2 | d3 | d4) == 0;
                    }
                    let has_keys = (fl & FLAG_HAS_KEYS) != 0;
                    let has_k1 = (fl & FLAG_HAS_KEY1) != 0;
                    let need_tex = if recording && has_keys { 1 + usize::from(has_k1) } else { 0 };
                    let mut emit_k0 = 0u64;
                    let mut emit_k1 = 0u64;
                    if valid && has_keys {
                        let frame_stale = e.frame != cur_frame;
                        if (dirty_any && !dirty_filter)
                            || (recording && tex_count + cb_tex_reserved + need_tex > out_tex_cap)
                            || (frame_stale && cb_count >= out_cb_cap)
                        {
                            valid = false;
                        } else {
                            let c = &cold[slot];
                            let k0 = c.key0;
                            if key_epochs[epoch_bucket(k0)] != e.epoch0 {
                                valid = false;
                            } else if dirty_any {
                                let d0 = dirty_bucket(k0);
                                if (dirty_bits[d0 >> 6] & (1u64 << (d0 & 63))) != 0 {
                                    valid = false;
                                }
                            }
                            if valid && has_k1 {
                                let k1 = c.key1;
                                if key_epochs[epoch_bucket(k1)] != e.epoch1 {
                                    valid = false;
                                } else if dirty_any {
                                    let d1 = dirty_bucket(k1);
                                    if (dirty_bits[d1 >> 6] & (1u64 << (d1 & 63))) != 0 {
                                        valid = false;
                                    }
                                }
                                emit_k1 = k1;
                            }
                            if valid {
                                need_frame = frame_stale;
                                emit_k0 = k0;
                            }
                        }
                    }
                    if valid && track_unindexed && e.target >= 0x10000 {
                        let needs_marks = if (fl & FLAG_HAS_TILE) != 0 {
                            u64::from(e.size) > 0x10000 - (e.target & 0xffff)
                        } else {
                            win_size != 0 && exp_dev >= win_base && exp_dev - win_base < win_size && e.size > 1
                        };
                        if needs_marks {
                            valid = false;
                        } else {
                            let gr = (e.target >> 12) % 65521;
                            if (unindexed_bits[(gr >> 6) as usize] & (1u64 << (gr & 63))) == 0 {
                                valid = false;
                            }
                        }
                    }
                    if valid {
                        if need_tile || need_gens || need_frame {
                            let mut f = (slot as u64) | ((i as u64) << HOT_CB_I_SHIFT);
                            if need_tile { f |= HOT_CB_TILE; }
                            if need_gens { f |= HOT_CB_GENS; }
                            if need_frame { f |= HOT_CB_FRAME; }
                            if is_kind0 { f |= HOT_CB_KIND0; }
                            if has_keys { f |= HOT_CB_HAS_KEYS; }
                            if has_k1 { f |= HOT_CB_HAS_K1; }
                            if (fl & FLAG_VOLATILE) != 0 { f |= HOT_CB_VOLATILE; }
                            cb_buf[cb_count] = f;
                            cb_count += 1;
                            cb_tex_reserved += need_tex;
                            ok = true;
                        } else {
                            if need_tex != 0 {
                                let volatile = u32::from((fl & FLAG_VOLATILE) != 0);
                                out_tex[tex_count] = RecordedTex { key: emit_k0, epoch: e.epoch0, volatile };
                                tex_count += 1;
                                if need_tex == 2 {
                                    out_tex[tex_count] = RecordedTex { key: emit_k1, epoch: e.epoch1, volatile };
                                    tex_count += 1;
                                }
                            }
                            hits += 1;
                            if is_kind0 {
                                kind0_hits += 1;
                            }
                            ok = true;
                        }
                    }
                    break;
                }
                mm &= mm - 1;
            }
            if found || em != 0 {
                break;
            }
            step += 16;
            pos = (pos + step) & (mask as usize);
        }
        if !ok {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
        }
        i += 1;
    }

    let (mut renew_count, mut tile_revalidated, mut retire_scoped, mut frame_refreshed, mut frame_shared) = (0, 0, 0, 0, 0);
    for &item in &cb_buf[..cb_count] {
        let slot = (item & HOT_CB_SLOT_MASK) as usize;
        let table_i = ((item >> HOT_CB_I_SHIFT) & HOT_CB_I_MASK) as u32;
        let (e, c) = (&hot[slot], &cold[slot]);
        let need_tile = (item & HOT_CB_TILE) != 0;
        let need_gens = (item & HOT_CB_GENS) != 0;
        let need_frame = (item & HOT_CB_FRAME) != 0;
        let mut valid = true;
        if need_tile { valid = reval_tile(e.target, u64::from(e.size), e.dev); }
        let mut fa = FrameRenewal::None;
        if valid && need_frame { fa = renew_frame(e, c, cur_frame); valid = fa != FrameRenewal::None; }
        if valid && need_gens { valid = reval_gens(e, c); }
        if valid {
            if need_tile { out_renew[renew_count] = (slot as u32) | RENEW_TILE; renew_count += 1; tile_revalidated += 1; }
            if need_gens { out_renew[renew_count] = (slot as u32) | RENEW_GENS; renew_count += 1; retire_scoped += 1; }
            if fa != FrameRenewal::None {
                let tag = match fa {
                    FrameRenewal::Refresh => { frame_refreshed += 1; RENEW_FRAME_REFRESH }
                    FrameRenewal::Shared => { frame_shared += 1; RENEW_FRAME_SHARED }
                    FrameRenewal::None => unreachable!(),
                };
                out_renew[renew_count] = (slot as u32) | tag;
                renew_count += 1;
            }
            if recording && (item & HOT_CB_HAS_KEYS) != 0 {
                let volatile = u32::from((item & HOT_CB_VOLATILE) != 0);
                out_tex[tex_count] = RecordedTex { key: c.key0, epoch: e.epoch0, volatile };
                tex_count += 1;
                if (item & HOT_CB_HAS_K1) != 0 {
                    out_tex[tex_count] = RecordedTex { key: c.key1, epoch: e.epoch1, volatile };
                    tex_count += 1;
                }
            }
            hits += 1;
            if (item & HOT_CB_KIND0) != 0 { kind0_hits += 1; }
        } else {
            out_slow[slow_count] = table_i;
            slow_count += 1;
        }
    }

    ScanStats {
        scanned_len,
        slow_count,
        hits,
        kind0_hits,
        zeros,
        stopped_foreign,
        tex_count,
        renew_count,
        tile_revalidated,
        retire_scoped,
        frame_refreshed,
        frame_shared,
    }
}
