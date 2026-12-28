
/// Matched safe Rust reference implementing the exact same inline `retire_scoped` +
/// 8-slot `TileEntry` cache algorithm as `stamp_v3.blood` (re-evaluated with gens=41
/// reset every call via fixed `cur_gens` / `tile_gen` snapshot so both compare identical work).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn matched_v3_safe_rust(
    ctrl: &[u8],
    hot: &[StampHot],
    cold: &[StampCold],
    mask: u64,
    frees: &[u32],
    epochs: &[u32],
    dirty: &[u64],
    unidx: &[u64],
    retired: &[AtomicU64],
    unowned: &[V3UnownedEntry],
    miss_v2: &[V3MissEntry],
    tile_cache: &[V3TileEntry; 8],
    tables: &[[u32; 8]],
    params: &ScanParams,
    skip_done: Option<(&[u64; 4], usize)>,
    out_slow: &mut [u32; 256],
    out_tex: &mut [RecordedTex; 512],
    out_renew: &mut [u32; 512],
) -> (ScanStats, u64, u64) {
    let n_slots = tables.len();
    let empty_vec = u8x16::splat(0xff);
    let mut hits = 0u64;
    let mut kind0_hits = 0u64;
    let mut zeros = 0u64;
    let mut stopped_foreign = false;
    let mut scanned_len = n_slots;
    let mut slow_count = 0usize;
    let mut tex_count = 0usize;
    let mut renew_count = 0usize;
    let mut retire_scoped = 0u64;
    let mut tile_reval = 0u64;
    let mut note_stamps = 0u64;
    let mut note_bytes = 0u64;
    let title_fast = (params.cfg_flags & CFG_TITLE_FAST) != 0;
    let kind0_on = (params.cfg_flags & CFG_KIND0_ON) != 0;
    let dirty_any = (params.cfg_flags & CFG_DIRTY_ANY) != 0;
    let dirty_filter = (params.cfg_flags & CFG_DIRTY_FILTER) != 0;
    let recording = (params.cfg_flags & CFG_RECORDING) != 0;
    let track_unidx = (params.cfg_flags & CFG_TRACK_UNINDEXED) != 0;
    let mut i = 0usize;
    while i < n_slots {
        if let Some((bits, base)) = skip_done {
            let abs = base + i;
            if (bits[abs >> 6] & (1u64 << (abs & 63))) != 0 {
                i += 1;
                continue;
            }
        }
        let s = &tables[i];
        if s[0] != VIEW_TAG {
            if s[0] == 0 && s[1] == 0 && s[2] == 0 {
                zeros += 1;
                i += 1;
                continue;
            }
            scanned_len = i + 1;
            stopped_foreign = true;
            break;
        }
        let w1 = s[1];
        let w2 = s[2];
        let kind = w2 >> 30;
        let is_kind0 = kind == 0;
        if (kind != 1 && kind != 2 && !(is_kind0 && kind0_on))
            || (title_fast && (s[5] & 0x8000_0000) != 0)
        {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
            i += 1;
            continue;
        }
        let k = u64::from(w1) | (u64::from(w2) << 32);
        let h = k.wrapping_mul(FX_K);
        let tag_vec = u8x16::splat((h >> 57) as u8);
        let mut pos = ((h >> 26) & mask) as usize;
        let mut step = 0usize;
        let mut matched_slot = usize::MAX;
        loop {
            let g = u8x16::from_slice(&ctrl[pos..pos + 16]);
            let mut mm = g.simd_eq(tag_vec).to_bitmask();
            while mm != 0 {
                let tz = mm.trailing_zeros() as usize;
                let slot = (pos + tz) & (mask as usize);
                if hot[slot].key == k {
                    matched_slot = slot;
                    break;
                }
                mm &= mm - 1;
            }
            if matched_slot != usize::MAX {
                break;
            }
            if g.simd_eq(empty_vec).to_bitmask() != 0 {
                break;
            }
            step += 16;
            pos = (pos + step) & (mask as usize);
        }
        if matched_slot == usize::MAX {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
            i += 1;
            continue;
        }
        let e = &hot[matched_slot];
        let c = &cold[matched_slot];
        let mut ok = true;
        let mut act = 0u32;
        if is_kind0 && frees[(w1 & 0x3_ffff) as usize] != e.frees {
            ok = false;
        }
        if ok && s[3] != e.size {
            ok = false;
        }
        let has_keys = (e.flags & FLAG_HAS_KEYS) != 0;
        if ok && e.target >= 0x10000 {
            if (e.flags & FLAG_HAS_TILE) != 0 {
                if (params.tile_gen & 1) != 0 || c.tile_mirrors != params.tile_mirrors || (c.full != 0 && c.full != e.size) {
                    ok = false;
                } else if c.tile_gen != params.tile_gen {
                    let end = e.target.wrapping_add(u64::from(e.size));
                    let found = end >= e.target && tile_cache.iter().any(|te| {
                        te.tiles_gen == params.tile_gen
                            && te.lo <= e.target
                            && end <= te.end
                            && te.base_dev.wrapping_add(e.target - te.lo) == e.dev
                    });
                    if found { act |= 1; } else { ok = false; }
                }
            } else if e.gens == u64::MAX {
                ok = false;
            } else if e.gens != params.cur_gens {
                let want = u64::from(e.size).max(1);
                let first = e.target >> 20;
                let last = e.target.saturating_add(want - 1) >> 20;
                let ret_ok = if first == last {
                    retired_entry(retired, first) <= e.gens
                } else {
                    last - first < 4 && (first..=last).all(|a| retired_entry(retired, a) <= e.gens)
                };
                let ue = unowned[unowned_idx(e.target, want)];
                let un_ok = ue.tiles_gen == 10 && ue.target == e.target && ue.want == want;
                let prom_ok = if has_keys {
                    true
                } else {
                    let pg = e.target & !0xffff;
                    let me = miss_v2[miss_slot_v2(pg)];
                    me.page == pg && me.tiles_gen == 77 && me.frame_tagged == (params.cur_frame | REQ_BIT) && me.skip_epoch == 0
                };
                if ret_ok && un_ok && prom_ok {
                    act |= 2;
                } else {
                    ok = false;
                }
            }
        }
        let dev = u64::from(s[4]) | (u64::from(s[5]) << 32);
        if ok && (dev != e.dev || s[6] != e.word6 || s[7] != seal_of(w1, w2)) {
            ok = false;
        }
        let has_k1 = (e.flags & FLAG_HAS_KEY1) != 0;
        let need_tex = if has_keys && recording { if has_k1 { 2 } else { 1 } } else { 0 };
        if ok && has_keys {
            if dirty_any && !dirty_filter {
                ok = false;
            } else if tex_count + need_tex > out_tex.len() || e.frame != params.cur_frame || epochs[epoch_bucket(c.key0)] != e.epoch0 {
                ok = false;
            } else if dirty_any && {
                let db = dirty_bucket(c.key0);
                (dirty[db >> 6] & (1u64 << (db & 63))) != 0
            } {
                ok = false;
            } else if has_k1 {
                if epochs[epoch_bucket(c.key1)] != e.epoch1 {
                    ok = false;
                } else if dirty_any && {
                    let d1 = dirty_bucket(c.key1);
                    (dirty[d1 >> 6] & (1u64 << (d1 & 63))) != 0
                } {
                    ok = false;
                }
            }
        }
        if ok && track_unidx && e.target >= 0x10000 {
            let gr = (e.target >> 12) % 65521;
            if (unidx[(gr >> 6) as usize] & (1u64 << (gr & 63))) == 0 {
                ok = false;
            }
        }
        if ok && act != 0 {
            let need_rn = usize::from((act & 1) != 0) + usize::from((act & 2) != 0);
            if renew_count + need_rn > out_renew.len() {
                ok = false;
            } else {
                if (act & 1) != 0 {
                    out_renew[renew_count] = (matched_slot as u32) | 0x4000_0000;
                    renew_count += 1;
                    tile_reval += 1;
                }
                if (act & 2) != 0 {
                    out_renew[renew_count] = (matched_slot as u32) | 0x1000_0000;
                    renew_count += 1;
                    retire_scoped += 1;
                    note_stamps += 1;
                    note_bytes += u64::from(e.size);
                }
            }
        }
        if ok {
            if need_tex != 0 {
                out_tex[tex_count] = RecordedTex { key: c.key0, epoch: e.epoch0, volatile: 0 };
                tex_count += 1;
                if has_k1 {
                    out_tex[tex_count] = RecordedTex { key: c.key1, epoch: e.epoch1, volatile: 0 };
                    tex_count += 1;
                }
            }
            hits += 1;
            if is_kind0 { kind0_hits += 1; }
        } else {
            out_slow[slow_count] = i as u32;
            slow_count += 1;
        }
        i += 1;
    }
    (
        ScanStats {
            scanned_len,
            slow_count,
            hits,
            kind0_hits,
            zeros,
            stopped_foreign,
            tex_count,
            renew_count,
            tile_revalidated: tile_reval,
            retire_scoped,
            frame_refreshed: 0,
            frame_shared: 0,
        },
        note_stamps,
        note_bytes,
    )
}

struct ScanFixture {
    memo: BloodStampMemo,
    frees: Vec<u32>,
    epochs: Vec<u32>,
    dirty: Vec<u64>,
    unidx: Vec<u64>,
    retired: Box<[AtomicU64]>,
    unowned: Box<[V3UnownedEntry]>,
    miss_v2: Box<[V3MissEntry]>,
    tile_cache: [V3TileEntry; 8],
    tables: Vec<[u32; 8]>,
    n_tables: usize,
    slots_per_table: usize,
}

impl ScanFixture {
    fn new(n_records: usize, n_tables: usize, slots_per_table: usize) -> Self {
        let log2 = (n_records.next_power_of_two().trailing_zeros() + 1).clamp(8, 15);
        let mut memo = BloodStampMemo::new(log2, log2);
        let mut frees = vec![0u32; FREES_LEN];
        let mut epochs = vec![1u32; EPOCH_LEN];
        let dirty = vec![0u64; DIRTY_WORDS];
        let unidx = vec![!0u64; UNINDEXED_WORDS];
        let retired: Box<[AtomicU64]> = (0..AREAS).map(|_| AtomicU64::new(10)).collect();
        let mut unowned = vec![V3UnownedEntry::default(); UNOWNED_LEN].into_boxed_slice();
        let mut miss_v2 = vec![V3MissEntry::default(); MISS_LEN].into_boxed_slice();
        let tile_base = 0x6f00_0000_0000u64;
        let tile_dev = 0xe100_0000_0000u64;
        let tile_cache = [
            V3TileEntry { tiles_gen: 10, lo: tile_base, end: tile_base + 0x400_0000, base_dev: tile_dev },
            V3TileEntry::default(), V3TileEntry::default(), V3TileEntry::default(),
            V3TileEntry::default(), V3TileEntry::default(), V3TileEntry::default(), V3TileEntry::default(),
        ];
        let mut recs = Vec::with_capacity(n_records);

        for i in 0..n_records as u32 {
            let kind = if i % 2 == 0 { 0u32 } else { 2u32 };
            let w1 = 0x10000 + i * 11;
            let w2 = (kind << 30) | (0x4000 + i * 5);
            let k = record_key(w1, w2);
            // Distinct 64 KiB pages that don't collide in 1024-entry caches for working set <= 512
            let target = tile_base + (i as u64) * 0x10000;
            let dev = tile_dev + (i as u64) * 0x10000;
            let has_tile = i % 16 == 0;
            let has_keys = i % 3 == 0;
            let mut flags = FLAG_HAS_TARGET;
            if has_tile { flags |= FLAG_HAS_TILE; }
            if has_keys { flags |= FLAG_HAS_KEYS; }
            if has_keys && i % 9 == 0 { flags |= FLAG_HAS_KEY1; }
            if kind == 0 { flags |= FLAG_KIND0; }
            let k0 = if has_keys { 0x3333_0000 + (i as u64) * 19 } else { 0 };
            let k1 = if has_keys && i % 9 == 0 { 0x4444_0000 + (i as u64) * 23 } else { 0 };
            let ep = 7 + (i % 4);
            if has_keys { epochs[epoch_bucket(k0)] = ep; }
            if k1 != 0 { epochs[epoch_bucket(k1)] = ep; }
            let fr = 1 + (i % 5);
            if kind == 0 { frees[(w1 & 0x3_ffff) as usize] = fr; }
            // ~14% retire_scoped (matching r200-w2-main: 12.7M / 94.2M = 13.5%).
            let gens = if !has_tile && i % 7 == 0 { 41 } else { 42 };
            let tg = if has_tile { 8 } else { 10 };
            let hot = StampHot {
                key: k, dev, target, gens, frame: 101,
                size: 256, word6: 0x50 + i, frees: fr, flags, epoch0: ep, epoch1: ep,
            };
            let cold = StampCold {
                key0: k0, key1: k1, owner_note: 0, tile_gen: tg, tile_mirrors: 3, full: 256, tex: 0,
            };
            memo.put(&hot, &cold);
            unowned[unowned_idx(target, 256)] = V3UnownedEntry { target, want: 256, tiles_gen: 10 };
            miss_v2[miss_slot_v2(target)] = V3MissEntry { page: target, tiles_gen: 77, frame_tagged: 101 | REQ_BIT, skip_epoch: 0 };
            recs.push([VIEW_TAG, w1, w2, 256, dev as u32, (dev >> 32) as u32, 0x50 + i, seal_of(w1, w2)]);
        }

        let mut tables = Vec::with_capacity(n_tables * slots_per_table);
        for t in 0..n_tables {
            for s in 0..slots_per_table {
                tables.push(recs[(t * 7 + s * 3) % n_records]);
            }
        }
        Self { memo, frees, epochs, dirty, unidx, retired, unowned, miss_v2, tile_cache, tables, n_tables, slots_per_table }
    }

    fn reset_renewals(&mut self, n_records: usize) {
        for i in 0..n_records as u32 {
            let kind = if i % 2 == 0 { 0u32 } else { 2u32 };
            let w1 = 0x10000 + i * 11;
            let w2 = (kind << 30) | (0x4000 + i * 5);
            let k = record_key(w1, w2);
            let has_tile = i % 16 == 0;
            if let Some((slot, _, _)) = self.memo.find_ref(k) {
                if has_tile {
                    self.memo.set_cold_tile_gen(slot, 8);
                } else if i % 7 == 0 {
                    self.memo.set_hot_gens(slot, 41);
                }
            }
        }
    }
}

