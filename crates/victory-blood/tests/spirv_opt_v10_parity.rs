//! Parity, edge-case, and core-0 benchmark tests for `victory_blood::spirv_opt_v10` (W11-04).

use std::time::Instant;
use victory_blood::spirv_opt_v10::{self, FilterOutcome, NONE_U32};

#[test]
fn u32_scan_primitives_parity() {
    if !spirv_opt_v10::supported() { return; }
    for len in [0usize, 1, 7, 8, 9, 15, 31, 32, 33, 63, 64, 65, 257] {
        let zeros = vec![0u32; len];
        assert_eq!(spirv_opt_v10::u32_any_nz(&zeros), Some(false));
        let mut out = vec![0u32; len + 1];
        assert_eq!(spirv_opt_v10::u32_collect_nz(&zeros, &mut out), Some(0));
        assert_eq!(spirv_opt_v10::u32_collect_zero(&zeros, &mut out), Some(len));
        for (k, &v) in out[..len].iter().enumerate() { assert_eq!(v, k as u32); }
        assert_eq!(spirv_opt_v10::u32_count_eq(&zeros, 0), Some(len));
        assert_eq!(spirv_opt_v10::u32_count_eq(&zeros, 42), Some(0));
        assert_eq!(spirv_opt_v10::u32_find_eq(&zeros, 42), Some(len));

        let mut data = zeros;
        let (mut want_nz, mut want_z) = (Vec::new(), Vec::new());
        for (i, slot) in data.iter_mut().enumerate() {
            if i % 5 == 0 || i == len.saturating_sub(1) {
                *slot = [1, 0x7fff_ffff, 0x8000_0000, u32::MAX][i % 4];
                want_nz.push(i as u32);
            } else {
                want_z.push(i as u32);
            }
        }
        assert_eq!(spirv_opt_v10::u32_any_nz(&data), Some(!want_nz.is_empty()));
        let nz_n = spirv_opt_v10::u32_collect_nz(&data, &mut out).unwrap();
        assert_eq!(&out[..nz_n], &want_nz[..], "nz len={len}");
        let z_n = spirv_opt_v10::u32_collect_zero(&data, &mut out).unwrap();
        assert_eq!(&out[..z_n], &want_z[..], "zero len={len}");
        for needle in [0u32, 1, 0x7fff_ffff, 0x8000_0000, u32::MAX, 12345] {
            let want_cnt = data.iter().filter(|&&x| x == needle).count();
            let want_first = data.iter().position(|&x| x == needle).unwrap_or(len);
            assert_eq!(spirv_opt_v10::u32_count_eq(&data, needle), Some(want_cnt));
            assert_eq!(spirv_opt_v10::u32_find_eq(&data, needle), Some(want_first));
        }
    }
    let (data, zeros) = (vec![1u32; 16], vec![0u32; 16]);
    let mut small = vec![0u32; 4];
    assert_eq!(spirv_opt_v10::u32_collect_nz(&data, &mut small), None);
    assert_eq!(spirv_opt_v10::u32_collect_zero(&zeros, &mut small), None);
}

#[test]
fn scan_zero_len_headers_and_defined_id_batch_parity() {
    if !spirv_opt_v10::supported() { return; }
    for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 100] {
        let ok: Vec<u32> = (0..len).map(|i| (((i % 10) as u32 + 1) << 16) | (i as u32 & 0xff)).collect();
        assert_eq!(spirv_opt_v10::scan_zero_len_headers(&ok), Some(len));
        if len > 0 {
            for pos in [0, len / 2, len - 1] {
                let mut bad = ok.clone();
                bad[pos] = 0x0000_ffff;
                assert_eq!(spirv_opt_v10::scan_zero_len_headers(&bad), Some(pos));
            }
        }
    }
    let mut lut = vec![0xffu8; 384];
    lut[248] = 0; lut[61] = 1; lut[62] = 0xfe; lut[128] = 1;
    let ops = vec![248, 61, 62, 128, 383, 384, 5632, u32::MAX, 61, 248, 128];
    let want: Vec<u8> = ops.iter().map(|&op| lut.get(op as usize).copied().unwrap_or(0xff)).collect();
    let mut out = vec![0u8; ops.len()];
    assert_eq!(spirv_opt_v10::defined_id_index_batch(&ops, &lut, &mut out), Some(ops.len()));
    assert_eq!(out, want);
    assert_eq!(spirv_opt_v10::defined_id_index_batch(&ops, &lut, &mut out[..3]), None);
}

#[test]
fn remap_words_and_index_func_section_parity() {
    if !spirv_opt_v10::supported() { return; }
    fn resolve_rust(alias: &mut [u32], mut id: u32) -> u32 {
        let start = id;
        while let Some(&next) = alias.get(id as usize) {
            if next == 0 || next == id { break; }
            id = next;
        }
        if start != id && (start as usize) < alias.len() { alias[start as usize] = id; }
        id
    }
    let bound = 64usize;
    let mut alias_b = vec![0u32; bound];
    alias_b[3] = 2; alias_b[4] = 3; alias_b[5] = 4; alias_b[10] = 10; alias_b[20] = 15; alias_b[33] = 1;
    let mut alias_r = alias_b.clone();
    let mut words_b: Vec<u32> = (0..137u32).map(|i| if i % 11 == 0 { 0x8000_0001 } else { i % 80 }).collect();
    words_b[0] = 0; words_b[7] = 5; words_b[8] = 4; words_b[63] = 33; words_b[64] = 64; words_b[136] = 20;
    // Also exercise the all-in-bound (mask == 0xff) fast path at indices 80..88.
    for (k, w) in words_b[80..88].iter_mut().enumerate() { *w = (k as u32) + 1; }
    let mut words_r = words_b.clone();
    let mut want_changed = 0usize;
    for w in &mut words_r {
        if *w != 0 && (*w as usize) < bound && alias_r[*w as usize] != 0 {
            let rep = resolve_rust(&mut alias_r, *w);
            if rep != *w { *w = rep; want_changed += 1; }
        }
    }
    assert_eq!(spirv_opt_v10::remap_words(&mut words_b, &mut alias_b), Some(want_changed));
    assert_eq!(words_b, words_r);
    assert_eq!(alias_b, alias_r);

    let mut op_flags = vec![0u8; 384];
    op_flags[54] = 3; op_flags[56] = 1; op_flags[248] = 1; op_flags[128] = 3; op_flags[253] = 1;
    let words = vec![
        (5 << 16) | 54, 1, 2, 0, 3,
        (2 << 16) | 248, 4,
        (5 << 16) | 128, 5, 6, 7, 8,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let (mut off, mut head, mut meta) = (vec![0u32; 8], vec![0u32; 8], [0u32; 4]);
    assert_eq!(spirv_opt_v10::index_func_section(&words, &op_flags, &mut off, &mut head, &mut meta), Some(5));
    assert_eq!(meta, [5, 1, 1, 2]);
    assert_eq!(&off[..5], &[0, 5, 7, 12, 13]);
    assert_eq!(&head[..5], &[(5 << 16) | 54, (2 << 16) | 248, (5 << 16) | 128, (1 << 16) | 253, (1 << 16) | 56]);
    for bad_w in [(5 << 16) | 300, 128, (99 << 16) | 128] {
        let mut bad = words.clone(); bad[7] = bad_w;
        assert_eq!(spirv_opt_v10::index_func_section(&bad, &op_flags, &mut off, &mut head, &mut meta), None);
    }
}

#[test]
fn seed_zero_uses_and_dce_live_mark_parity() {
    if !spirv_opt_v10::supported() { return; }
    let (bound, n_insts) = (73usize, 40usize);
    let mut use_count = vec![1u32; bound];
    let mut def_inst = vec![NONE_U32; bound];
    let (mut dead, mut pure_ok, mut want) = (vec![0u8; n_insts], vec![0u8; n_insts], Vec::new());
    for id in 0..bound {
        if id % 3 == 0 { use_count[id] = 0; }
        let d = (id * 7) % (n_insts + 5);
        if d < n_insts {
            def_inst[id] = d as u32;
            if d % 2 == 0 { pure_ok[d] = 1; }
            if d == 14 { dead[d] = 1; }
            if use_count[id] == 0 && dead[d] == 0 && pure_ok[d] != 0 { want.push(d as u32); }
        }
    }
    let mut out_work = vec![0u32; bound];
    let n = spirv_opt_v10::seed_zero_uses(&use_count, &def_inst, &dead, &pure_ok, &mut out_work).unwrap();
    assert_eq!(&out_work[..n], &want[..]);

    let nodes = 70usize;
    let mut roots = vec![0u8; nodes];
    for &r in &[0usize, 3, 35, 69] { roots[r] = 1; }
    let mut adj = vec![Vec::<u32>::new(); nodes];
    adj[0].push(1); adj[1].push(2); adj[2].push(0);
    adj[35].push(36); adj[36].push(37); adj[10].push(11);
    let (mut dep_off, mut dep_dst) = (vec![0u32], Vec::new());
    for edges in &adj { dep_dst.extend_from_slice(edges); dep_off.push(dep_dst.len() as u32); }
    let (mut live, mut work) = (vec![0u8; nodes], vec![0u32; nodes]);
    let dead_cnt = spirv_opt_v10::dce_live_mark(&roots, &dep_off, &dep_dst, &mut live, &mut work).unwrap();
    let expected = [0usize, 1, 2, 3, 35, 36, 37, 69];
    assert_eq!(dead_cnt, nodes - expected.len());
    for (idx, &lv) in live.iter().enumerate() {
        assert_eq!(lv, u8::from(expected.contains(&idx)), "node={idx}");
    }
}

#[test]
fn mark_deleted_compact_and_filter_section_parity() {
    if !spirv_opt_v10::supported() { return; }
    let mut op_has_res = vec![0u8; 384]; op_has_res[128] = 1;
    let (n_insts, bound) = (105usize, 200usize);
    let (mut func_words, mut inst_off, mut inst_head) = (Vec::new(), Vec::new(), Vec::new());
    let mut dead = vec![0u8; n_insts];
    for (i, dslot) in dead.iter_mut().enumerate() {
        let wc = (i % 4) + 3;
        let op = if i % 5 == 0 { 62u32 } else { 128u32 };
        let head = ((wc as u32) << 16) | op;
        inst_off.push(func_words.len() as u32);
        inst_head.push(head);
        func_words.extend_from_slice(&[head, 1, (i + 10) as u32]);
        for extra in 3..wc { func_words.push(1000 + i as u32 * 10 + extra as u32); }
        *dslot = u8::from((32..64).contains(&i) || ((64..96).contains(&i) && i % 3 == 0) || i == 104);
    }
    let (mut del_b, mut meta) = (vec![0u8; bound], [0u32; 3]);
    assert!(spirv_opt_v10::mark_deleted_and_count(
        &func_words, &inst_off, &inst_head, &op_has_res, &dead, &mut del_b, &mut meta
    ));
    let (mut del_r, mut kept_r, mut dead_cnt_r, mut want_words) = (vec![0u8; bound], 0u32, 0u32, Vec::new());
    for i in 0..n_insts {
        let (wc, off) = ((inst_head[i] >> 16) as usize, inst_off[i] as usize);
        if dead[i] != 0 {
            dead_cnt_r += 1;
            if wc >= 3 && op_has_res[(inst_head[i] & 0xffff) as usize] != 0 {
                del_r[func_words[off + 2] as usize] = 1;
            }
        } else {
            kept_r += wc as u32;
            want_words.extend_from_slice(&func_words[off..off + wc]);
        }
    }
    assert_eq!(meta, [1, kept_r, dead_cnt_r]);
    assert_eq!(del_b, del_r);
    let mut out_words = vec![0u32; kept_r as usize];
    assert_eq!(spirv_opt_v10::compact_live_words(&func_words, &inst_off, &inst_head, &dead, &mut out_words), Some(kept_r as usize));
    assert_eq!(out_words, want_words);

    let mut sec = vec![
        (3 << 16) | 71, 5, 11, (3 << 16) | 71, 42, 11, (4 << 16) | 72, 7, 1, 2,
        (3 << 16) | 71, 43, 30, (2 << 16) | 73, 42, (3 << 16) | 71, 114, 0,
    ];
    let mut fout = vec![0u32; sec.len()];
    assert_eq!(spirv_opt_v10::filter_section_ids(&sec, &del_b, 71, 72, &mut fout), FilterOutcome::Compacted(9));
    assert_eq!(&fout[..9], &[(3 << 16) | 71, 5, 11, (4 << 16) | 72, 7, 1, 2, (2 << 16) | 73, 42]);
    let kept_sec = vec![(3 << 16) | 71, 5, 11, (4 << 16) | 72, 7, 1, 2];
    assert_eq!(spirv_opt_v10::filter_section_ids(&kept_sec, &del_b, 71, 72, &mut fout), FilterOutcome::Unchanged);
    sec[0] = 71;
    assert_eq!(spirv_opt_v10::filter_section_ids(&sec, &del_b, 71, 72, &mut fout), FilterOutcome::Invalid);
}

#[test]
fn liveness_fixpoint_parity() {
    if !spirv_opt_v10::supported() { return; }
    for wlen in [1usize, 2, 3, 4, 5, 9, 16] {
        let nb = 48usize;
        let (mut pred_off, mut pred_dst) = (vec![0u32; nb + 1], Vec::new());
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rng = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for (b, slot) in pred_off.iter_mut().enumerate().take(nb) {
            *slot = pred_dst.len() as u32;
            if b > 0 { pred_dst.push((b - 1) as u32); }
            if b > 3 && rng() & 1 != 0 { pred_dst.push((b - 3) as u32); }
            if b + 2 < nb && rng() & 3 == 0 { pred_dst.push((b + 2) as u32); }
        }
        pred_off[nb] = pred_dst.len() as u32;
        let cells = nb * wlen;
        let (mut gen_, mut kill) = (vec![0u64; cells], vec![0u64; cells]);
        for i in 0..cells {
            if rng() & 3 == 0 { gen_[i] = rng() & rng(); }
            if rng() & 3 == 0 { kill[i] = rng() & rng(); }
        }
        let (mut live_r, mut bi_r, mut q_r, mut w_r) = (vec![0u64; cells], vec![0u64; wlen], vec![0u32; nb], Vec::new());
        for b in 0..nb {
            if gen_[b * wlen..(b + 1) * wlen].iter().any(|&x| x != 0) && pred_off[b] < pred_off[b + 1] {
                q_r[b] = 1; w_r.push(b as u32);
            }
        }
        let (mut live_b, mut bi_b, mut q_b, mut w_b) = (live_r.clone(), vec![0u64; wlen], q_r.clone(), vec![0u32; nb]);
        w_b[..w_r.len()].copy_from_slice(&w_r);
        let init_len = w_r.len();
        while let Some(bu) = w_r.pop() {
            let (b, brow) = (bu as usize, bu as usize * wlen);
            q_r[b] = 0;
            for w in 0..wlen { bi_r[w] = gen_[brow + w] | (live_r[brow + w] & !kill[brow + w]); }
            for &pu in &pred_dst[pred_off[b] as usize..pred_off[b + 1] as usize] {
                let (p, prow, mut grew) = (pu as usize, pu as usize * wlen, false);
                for w in 0..wlen {
                    let (nw, prev) = (bi_r[w], live_r[prow + w]);
                    if nw & !prev != 0 { live_r[prow + w] = prev | nw; grew = true; }
                }
                if grew && q_r[p] == 0 { q_r[p] = 1; w_r.push(pu); }
            }
        }
        assert!(spirv_opt_v10::liveness_fixpoint(
            nb, wlen, &pred_off, &pred_dst, &gen_, &kill,
            &mut live_b, &mut bi_b, &mut q_b, 1, &mut w_b, init_len
        ));
        assert_eq!(live_b, live_r, "wlen={wlen}");
    }
}

#[test]
#[ignore = "perf benchmark — run with: taskset -c 0 cargo test --release -p victory-blood --test spirv_opt_v10_parity bench_v10 -- --ignored --nocapture"]
fn bench_v10_vs_rust() {
    if !spirv_opt_v10::supported() { return; }
    let (n_words, bound, n_insts, iters) = (380_000usize, 80_000usize, 95_000usize, 200usize);
    let words: Vec<u32> = (0..n_words).map(|i| (((i % 7) as u32 + 1) << 16) | ((i % 200) as u32)).collect();
    let use_count: Vec<u32> = (0..bound).map(|i| if i % 19 == 0 { 0 } else { (i % 7) as u32 + 1 }).collect();
    let def_inst: Vec<u32> = (0..bound).map(|i| if i % 2 == 0 { (i % n_insts) as u32 } else { NONE_U32 }).collect();
    let dead: Vec<u8> = (0..n_insts).map(|i| u8::from(i % 29 == 0)).collect();
    let pure_ok: Vec<u8> = (0..n_insts).map(|i| u8::from(i % 3 != 0)).collect();
    let (mut work_b, mut work_r) = (vec![0u32; bound], Vec::with_capacity(bound));

    fn bench(name: &str, iters: usize, mut r: impl FnMut(), mut b: impl FnMut()) {
        let t0 = Instant::now(); for _ in 0..iters { r(); } let dr = t0.elapsed();
        let t1 = Instant::now(); for _ in 0..iters { b(); } let db = t1.elapsed();
        eprintln!("{name:24} rust={dr:>12?} blood={db:>12?} speedup={:.2}x", dr.as_secs_f64() / db.as_secs_f64());
    }
    bench("scan_zero_len_headers", iters,
        || { std::hint::black_box(words.iter().position(|&w| (w >> 16) == 0).unwrap_or(words.len())); },
        || { std::hint::black_box(spirv_opt_v10::scan_zero_len_headers(&words)); });
    bench("u32_count_eq", iters,
        || { std::hint::black_box(words.iter().filter(|&&w| w == 0x0003_007f).count()); },
        || { std::hint::black_box(spirv_opt_v10::u32_count_eq(&words, 0x0003_007f)); });
    bench("seed_zero_uses", iters,
        || {
            work_r.clear();
            for id in 0..bound {
                if use_count[id] == 0 {
                    let d = def_inst[id];
                    if d != NONE_U32 && dead[d as usize] == 0 && pure_ok[d as usize] != 0 { work_r.push(d); }
                }
            }
            std::hint::black_box(work_r.len());
        },
        || { std::hint::black_box(spirv_opt_v10::seed_zero_uses(&use_count, &def_inst, &dead, &pure_ok, &mut work_b)); });
    bench("u32_collect_zero", iters,
        || {
            work_r.clear();
            for (i, &v) in use_count.iter().enumerate() { if v == 0 { work_r.push(i as u32); } }
            std::hint::black_box(work_r.len());
        },
        || { std::hint::black_box(spirv_opt_v10::u32_collect_zero(&use_count, &mut work_b)); });

    for wlen in [2usize, 3, 4, 8, 16] {
        let nb = 512usize;
        let (mut pred_off, mut pred_dst) = (vec![0u32; nb + 1], Vec::new());
        for (b, slot) in pred_off.iter_mut().enumerate().take(nb) {
            *slot = pred_dst.len() as u32;
            if b > 0 { pred_dst.push((b - 1) as u32); }
            if b > 4 && b % 5 == 0 { pred_dst.push((b - 4) as u32); }
        }
        pred_off[nb] = pred_dst.len() as u32;
        let gen_: Vec<u64> = (0..nb * wlen).map(|i| if i % 13 == 0 { 1u64 << (i % 64) } else { 0 }).collect();
        let kill: Vec<u64> = (0..nb * wlen).map(|i| if i % 23 == 0 { 1u64 << ((i * 3) % 64) } else { 0 }).collect();
        let init_work: Vec<u32> = (0..nb)
            .filter(|&b| gen_[b * wlen..(b + 1) * wlen].iter().any(|&x| x != 0) && pred_off[b] < pred_off[b + 1])
            .map(|b| b as u32).collect();
        let (mut lr, mut br, mut qr, mut wr) = (vec![0u64; nb * wlen], vec![0u64; wlen], vec![0u32; nb], Vec::with_capacity(nb));
        let (mut lb, mut bb, mut qb, mut wb) = (vec![0u64; nb * wlen], vec![0u64; wlen], vec![0u32; nb], vec![0u32; nb]);
        let lv_iters = 50;
        let t0 = Instant::now();
        for _ in 0..lv_iters {
            lr.fill(0); qr.fill(0); wr.clear();
            for &b in &init_work { qr[b as usize] = 1; wr.push(b); }
            while let Some(bu) = wr.pop() {
                let (b, brow) = (bu as usize, bu as usize * wlen); qr[b] = 0;
                for w in 0..wlen { br[w] = gen_[brow + w] | (lr[brow + w] & !kill[brow + w]); }
                for &pu in &pred_dst[pred_off[b] as usize..pred_off[b + 1] as usize] {
                    let (p, prow, mut grew) = (pu as usize, pu as usize * wlen, false);
                    for w in 0..wlen {
                        let (nw, prev) = (br[w], lr[prow + w]);
                        if nw & !prev != 0 { lr[prow + w] = prev | nw; grew = true; }
                    }
                    if grew && qr[p] == 0 { qr[p] = 1; wr.push(pu); }
                }
            }
            std::hint::black_box(&lr);
        }
        let dr = t0.elapsed();
        let t1 = Instant::now();
        for _ in 0..lv_iters {
            lb.fill(0); qb.fill(0);
            for &b in &init_work { qb[b as usize] = 1; }
            wb[..init_work.len()].copy_from_slice(&init_work);
            spirv_opt_v10::liveness_fixpoint(nb, wlen, &pred_off, &pred_dst, &gen_, &kill, &mut lb, &mut bb, &mut qb, 1, &mut wb, init_work.len());
            std::hint::black_box(&lb);
        }
        let db = t1.elapsed();
        assert_eq!(lb, lr);
        eprintln!("liveness_fixpoint({wlen:2}):   rust={dr:>12?} blood={db:>12?} speedup={:.2}x", dr.as_secs_f64() / db.as_secs_f64());
    }

    let (mut inst_off, mut inst_head, mut fw) = (Vec::with_capacity(n_insts), Vec::with_capacity(n_insts), Vec::with_capacity(n_insts * 4));
    for i in 0..n_insts {
        let wc = (i % 3) + 3;
        let h = ((wc as u32) << 16) | 128;
        inst_off.push(fw.len() as u32); inst_head.push(h);
        fw.extend_from_slice(&[h, 1, i as u32 + 1]);
        for _ in 3..wc { fw.push(i as u32); }
    }
    let (mut out_r, mut out_b) = (Vec::with_capacity(fw.len()), vec![0u32; fw.len()]);
    bench("compact_live_words", iters,
        || {
            out_r.clear();
            for i in 0..n_insts {
                if dead[i] == 0 {
                    let (s, wc) = (inst_off[i] as usize, (inst_head[i] >> 16) as usize);
                    out_r.extend_from_slice(&fw[s..s + wc]);
                }
            }
            std::hint::black_box(out_r.len());
        },
        || { std::hint::black_box(spirv_opt_v10::compact_live_words(&fw, &inst_off, &inst_head, &dead, &mut out_b)); });
    let mut op_has_res = vec![0u8; 384]; op_has_res[128] = 1;
    let (mut del_r, mut del_b, mut meta) = (vec![0u8; n_insts + 1], vec![0u8; n_insts + 1], [0u32; 3]);
    bench("mark_deleted_and_count", iters,
        || {
            del_r.fill(0); let (mut kw, mut dc) = (0u32, 0u32);
            for i in 0..n_insts {
                let wc = inst_head[i] >> 16;
                if dead[i] != 0 {
                    dc += 1;
                    if wc >= 3 && op_has_res[(inst_head[i] & 0xffff) as usize] != 0 {
                        del_r[fw[inst_off[i] as usize + 2] as usize] = 1;
                    }
                } else { kw += wc; }
            }
            std::hint::black_box((kw, dc));
        },
        || {
            del_b.fill(0);
            std::hint::black_box(spirv_opt_v10::mark_deleted_and_count(&fw, &inst_off, &inst_head, &op_has_res, &dead, &mut del_b, &mut meta));
        });

    let mut sec = Vec::with_capacity(300_000);
    let mut del = vec![0u8; 100_001];
    for i in 0..100_000u32 {
        sec.extend_from_slice(&[(3 << 16) | 71, i + 1, i]);
        if i % 20 == 0 { del[i as usize + 1] = 1; }
    }
    let (mut f_out_b, mut f_out_r) = (vec![0u32; sec.len()], Vec::with_capacity(sec.len()));
    bench("filter_section_ids", iters,
        || {
            f_out_r.clear(); let mut at = 0;
            while at < sec.len() {
                let (wc, op) = ((sec[at] >> 16) as usize, sec[at] & 0xffff);
                if !((op == 71 || op == 72) && wc >= 2 && del.get(sec[at + 1] as usize).copied().unwrap_or(0) != 0) {
                    f_out_r.extend_from_slice(&sec[at..at + wc]);
                }
                at += wc;
            }
            std::hint::black_box(f_out_r.len());
        },
        || { std::hint::black_box(spirv_opt_v10::filter_section_ids(&sec, &del, 71, 72, &mut f_out_b)); });

    let mut alias_b = vec![0u32; bound];
    for i in (1..bound).step_by(20) { alias_b[i] = (i - 1) as u32; }
    let mut rw_b: Vec<u32> = (0..n_words).map(|i| (i % bound) as u32).collect();
    let (mut rw_r, alias_r) = (rw_b.clone(), alias_b.clone());
    let t0 = Instant::now();
    for _ in 0..100 {
        for w in &mut rw_r {
            let cur = *w as usize;
            if cur != 0 && cur < bound && alias_r[cur] != 0 { *w = alias_r[cur]; }
        }
        std::hint::black_box(&rw_r);
    }
    let dr = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..100 { std::hint::black_box(spirv_opt_v10::remap_words(&mut rw_b, &mut alias_b)); }
    let db = t1.elapsed();
    eprintln!("{:24} rust={dr:>12?} blood={db:>12?} speedup={:.2}x", "remap_words", dr.as_secs_f64() / db.as_secs_f64());
}
