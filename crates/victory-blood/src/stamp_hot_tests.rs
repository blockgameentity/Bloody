use super::*;
use crate::stamp_memo::{
    CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_LIVE_VULKAN, CFG_RECORDING,
    CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, FLAG_HAS_TARGET,
    FLAG_HAS_TILE, FLAG_TEX_NZ, VIEW_TAG, record_key,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn seal_of(i: u32, g: u32) -> u32 {
    0x4d54_5376u32
        ^ i.wrapping_mul(0x9e37_79b1)
        ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}

fn epoch_bucket(key: u64) -> usize {
    ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 48) as usize & 0xffff
}

fn dirty_bucket(key: u64) -> usize {
    let mut x = key >> 4;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    ((x >> 32) & 0x0f_ffff) as usize
}

struct Env {
    memo: BloodStampMemo,
    frees: Vec<u32>,
    epochs: Vec<u32>,
    dirty: Vec<u64>,
    unidx: Vec<u64>,
    trans: Vec<u64>,
}

impl Env {
    fn new(rng: &mut Rng) -> Self {
        let mut memo = BloodStampMemo::new(8, 12);
        let mut frees = vec![0u32; FREES_LEN];
        let mut epochs = vec![1u32; EPOCH_LEN];
        let mut dirty = vec![0u64; DIRTY_WORDS];
        let mut unidx = vec![!0u64; UNINDEXED_WORDS];
        let trans = vec![0xaaaa_5555_ffff_0000u64; 16];
        for i in 0..160u32 {
            let kind = i % 3;
            let w1 = 0x1000 + i * 7;
            let w2 = (kind << 30) | (0x200 + i * 3);
            let k = record_key(w1, w2);
            let has_target = i % 5 != 0;
            let target = if has_target { 0x6f00_0000_0000u64 + (i as u64) * 0x10000 } else { 0 };
            let dev = if has_target { 0xe100_0000_0000u64 + (i as u64) * 0x10000 } else { 0 };
            let has_tile = has_target && i % 4 == 0;
            let has_keys = i % 2 == 0;
            let has_k1 = has_keys && i % 6 == 0;
            let mut flags = 0u32;
            if has_target { flags |= FLAG_HAS_TARGET; }
            if has_tile { flags |= FLAG_HAS_TILE; }
            if has_keys { flags |= FLAG_HAS_KEYS; }
            if has_k1 { flags |= FLAG_HAS_KEY1; }
            if i % 7 == 0 { flags |= FLAG_VOLATILE; }
            if i % 11 == 0 { flags |= FLAG_TEX_NZ; }
            if kind == 0 { flags |= FLAG_KIND0; }
            let k0 = if has_keys { 0x1111_0000 + (i as u64) * 13 } else { 0 };
            let k1 = if has_k1 { 0x2222_0000 + (i as u64) * 17 } else { 0 };
            let ep0 = 10 + (i % 5);
            let ep1 = 20 + (i % 5);
            if has_keys {
                epochs[epoch_bucket(k0)] = ep0;
                if i % 19 == 0 {
                    let d = dirty_bucket(k0);
                    dirty[d >> 6] |= 1u64 << (d & 63);
                }
            }
            if has_k1 {
                epochs[epoch_bucket(k1)] = ep1;
            }
            if kind == 0 {
                frees[(w1 & 0x3_ffff) as usize] = 5 + (i % 4);
            }
            if i % 23 == 0 && has_target {
                let gr = (target >> 12) % 65521;
                unidx[(gr >> 6) as usize] &= !(1u64 << (gr & 63));
            }
            let gens = if i % 9 == 0 { 999 } else { 42 };
            let frame = if i % 8 == 0 { 100 } else { 101 };
            let tg = if has_tile && i % 12 == 0 { 8 } else { 10 };
            let hot = StampHot {
                key: k,
                dev,
                target,
                gens,
                frame,
                size: 64 + (i % 16) * 4,
                word6: 0x100 + i,
                frees: if kind == 0 && i % 17 != 0 { 5 + (i % 4) } else { 999 },
                flags,
                epoch0: ep0,
                epoch1: ep1,
            };
            let cold = StampCold {
                key0: k0,
                key1: k1,
                owner_note: i as u64,
                tile_gen: tg,
                tile_mirrors: 3,
                full: if i % 10 == 0 { hot.size } else { 0 },
                tex: u32::from(i % 11 == 0),
            };
            memo.put(&hot, &cold);
            let _ = rng.next();
        }
        Self { memo, frees, epochs, dirty, unidx, trans }
    }

    fn make_table(&self, rng: &mut Rng, n_slots: usize, with_zero: bool, with_foreign: bool) -> Vec<[u32; 8]> {
        let mut out = Vec::with_capacity(n_slots);
        for s in 0..n_slots {
            let r = rng.next();
            if with_zero && r % 9 == 0 {
                out.push([0u32; 8]);
                continue;
            }
            if with_foreign && s > 3 && r % 31 == 0 {
                out.push([0xdead_beef, 1, 2, 3, 4, 5, 6, 7]);
                continue;
            }
            let i = (r % 165) as u32;
            let kind = i % 3;
            let w1 = 0x1000 + i * 7;
            let w2 = (kind << 30) | (0x200 + i * 3);
            let has_target = i % 5 != 0;
            let dev = if has_target { 0xe100_0000_0000u64 + (i as u64) * 0x10000 } else { 0 };
            let size = 64 + (i % 16) * 4;
            let word6 = 0x100 + i;
            let seal = if r % 29 == 0 { 0xbad0_0000 } else { seal_of(w1, w2) };
            let mut w5 = (dev >> 32) as u32;
            if r % 37 == 0 {
                w5 |= 0x8000_0000;
            }
            out.push([VIEW_TAG, w1, w2, size, dev as u32, w5, word6, seal]);
        }
        out
    }
}

#[allow(clippy::too_many_arguments)] // test parity harness
fn assert_parity(
    env: &Env,
    table: &[[u32; 8]],
    params: &ScanParams,
    skip_done: Option<(&[u64; 4], usize)>,
    reval_on: bool,
    frame_on: bool,
    retire_scoped_on: bool,
    tex_cap: usize,
    renew_cap: usize,
    case: &str,
) {
    let n = table.len();
    let mut r_slow = vec![0xaaaa_aaaau32; n];
    let mut b_slow = vec![0xaaaa_aaaau32; n];
    let mut r_tex = vec![RecordedTex::default(); tex_cap.max(1)];
    let mut b_tex = vec![RecordedTex::default(); tex_cap.max(1)];
    let mut r_renew = vec![0u32; renew_cap.max(1)];
    let mut b_renew = vec![0u32; renew_cap.max(1)];

    let r_tile = |t: u64, _s: u64, _d: u64| (t >> 16) % 2 == 0;
    let r_frame = |h: &StampHot, _c: &StampCold, _f: u64| match (h.key >> 3) % 3 {
        0 => FrameRenewal::None,
        1 => FrameRenewal::Refresh,
        _ => FrameRenewal::Shared,
    };
    let r_gens = |h: &StampHot, _c: &StampCold| (h.target >> 16) % 3 != 0;

    let r_res = unsafe {
        if retire_scoped_on {
            env.memo.scan_batch_record_fast_skip_v2_raw(
                env.frees.as_ptr(),
                env.epochs.as_ptr(),
                env.dirty.as_ptr(),
                env.unidx.as_ptr(),
                env.trans.as_ptr(),
                env.trans.len(),
                table.as_ptr().cast::<u32>(),
                n,
                params,
                r_slow.as_mut_ptr(),
                n,
                if tex_cap == 0 { std::ptr::null_mut() } else { r_tex.as_mut_ptr() },
                tex_cap,
                if renew_cap == 0 { std::ptr::null_mut() } else { r_renew.as_mut_ptr() },
                renew_cap,
                skip_done,
                reval_on,
                r_tile,
                frame_on,
                r_frame,
                r_gens,
            )
        } else {
            env.memo.scan_batch_record_fast_skip_raw(
                env.frees.as_ptr(),
                env.epochs.as_ptr(),
                env.dirty.as_ptr(),
                env.unidx.as_ptr(),
                env.trans.as_ptr(),
                env.trans.len(),
                table.as_ptr().cast::<u32>(),
                n,
                params,
                r_slow.as_mut_ptr(),
                n,
                if tex_cap == 0 { std::ptr::null_mut() } else { r_tex.as_mut_ptr() },
                tex_cap,
                if renew_cap == 0 { std::ptr::null_mut() } else { r_renew.as_mut_ptr() },
                renew_cap,
                skip_done,
                reval_on,
                r_tile,
                frame_on,
                r_frame,
            )
        }
    }
    .unwrap();

    let b_res = unsafe {
        scan_hot_record_raw(
            &env.memo,
            env.frees.as_ptr(),
            env.epochs.as_ptr(),
            env.dirty.as_ptr(),
            env.unidx.as_ptr(),
            env.trans.as_ptr(),
            env.trans.len(),
            table.as_ptr().cast::<u32>(),
            n,
            params,
            b_slow.as_mut_ptr(),
            n,
            if tex_cap == 0 { std::ptr::null_mut() } else { b_tex.as_mut_ptr() },
            tex_cap,
            if renew_cap == 0 { std::ptr::null_mut() } else { b_renew.as_mut_ptr() },
            renew_cap,
            skip_done,
            reval_on,
            r_tile,
            frame_on,
            r_frame,
            retire_scoped_on,
            r_gens,
        )
    }
    .unwrap();

    assert_eq!(b_res, r_res, "stats mismatch in {case}");
    assert_eq!(&b_slow[..b_res.slow_count], &r_slow[..r_res.slow_count], "slow mismatch in {case}");
    let mut rt = r_tex[..r_res.tex_count].to_vec();
    let mut bt = b_tex[..b_res.tex_count].to_vec();
    rt.sort_by_key(|t| (t.key, t.epoch, t.volatile));
    bt.sort_by_key(|t| (t.key, t.epoch, t.volatile));
    assert_eq!(bt, rt, "tex mismatch in {case}");
    let mut rr = r_renew[..r_res.renew_count].to_vec();
    let mut br = b_renew[..b_res.renew_count].to_vec();
    rr.sort_unstable();
    br.sort_unstable();
    assert_eq!(br, rr, "renew mismatch in {case}");
}

#[test]
fn stamp_hot_matches_rust_across_all_flag_combinations() {
    let mut rng = Rng(0x5eed_cafe_1234_5678);
    let env = Env::new(&mut rng);
    let base_cfg = CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_RECORDING | CFG_TRACK_UNINDEXED;

    for iter in 0..80usize {
        let n = 1 + (rng.next() as usize % 256);
        let table = env.make_table(&mut rng, n, iter % 2 == 0, iter % 3 == 0);
        let mut cfg = base_cfg;
        if iter & 1 != 0 { cfg |= CFG_DIRTY_ANY | CFG_DIRTY_FILTER; }
        if iter & 2 != 0 { cfg |= CFG_LIVE_VULKAN; }
        if iter & 4 != 0 { cfg |= CFG_TITLE_FAST; }
        if iter & 8 != 0 { cfg &= !CFG_TABLE_ALIGNED; }
        if iter & 16 != 0 { cfg |= CFG_TRANS_ON; }
        let table_addr = if iter % 5 == 0 { 0x7000_0000_0000u64 } else { table.as_ptr() as u64 };
        let (hs, he) = if iter % 5 == 0 { (0x7000_0000_0000u64, 0x7000_0000_2000u64) } else { (0, 0) };
        let params = ScanParams {
            cur_gens: 42,
            cur_frame: 101,
            win_base: 0xe100_0000_0000,
            win_size: if iter % 7 == 0 { 0x10_0000 } else { 0 },
            table_addr,
            heap_start: hs,
            heap_end: he,
            heap_stride: 32,
            cfg_flags: cfg,
            pad: 0,
            tile_gen: if iter % 11 == 0 { 11 } else { 10 },
            tile_mirrors: 3,
        };
        let skip_bits = [rng.next(), rng.next(), rng.next(), rng.next()];
        let skip_base = if n < 256 { rng.next() as usize % (256 - n + 1) } else { 0 };
        let skip_done = if iter % 2 == 0 { Some((&skip_bits, skip_base)) } else { None };
        let tex_cap = if iter % 13 == 0 { 4 } else { 512 };
        let renew_cap = if iter % 17 == 0 { 3 } else { 512 };
        assert_parity(
            &env,
            &table,
            &params,
            skip_done,
            iter % 3 != 0,
            iter % 4 != 0,
            iter % 2 == 0,
            tex_cap,
            renew_cap,
            &format!("iter={iter} n={n} cfg={cfg:#x}"),
        );
    }
}

#[test]
fn stamp_hot_handles_dirty_without_filter_and_zero_caps() {
    let mut rng = Rng(0xbeef_1234_9999_0001);
    let env = Env::new(&mut rng);
    let table = env.make_table(&mut rng, 64, true, false);
    let params = ScanParams {
        cur_gens: 42,
        cur_frame: 101,
        win_base: 0,
        win_size: 0,
        table_addr: table.as_ptr() as u64,
        heap_start: 0,
        heap_end: 0,
        heap_stride: 32,
        cfg_flags: CFG_DIRTY_ANY | CFG_KIND0_ON | CFG_TABLE_ALIGNED | CFG_RECORDING,
        pad: 0,
        tile_gen: 10,
        tile_mirrors: 3,
    };
    assert_parity(&env, &table, &params, None, true, true, true, 0, 0, "dirty_no_filter_zero_caps");
}
