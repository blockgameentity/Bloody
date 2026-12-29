//! Parity, edge-case, and core-0 benchmark tests for `victory_blood::spirv_opt_v9` (W10-02).

use victory_blood::spirv_opt_v9::{self, DomGvnScratch, LCLS_COMM, LCLS_CSE, LCLS_EXT, ROLE_LOAD, ROLE_TABLE};

#[test]
fn u8_any_nz_and_collect_nz_parity() {
    if !spirv_opt_v9::supported() {
        return;
    }
    for len in [0usize, 1, 15, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 257, 1025] {
        let zeros = vec![0u8; len];
        assert_eq!(spirv_opt_v9::u8_any_nz(&zeros), Some(false));
        let mut out = vec![0u32; len + 1];
        assert_eq!(spirv_opt_v9::u8_collect_nz(&zeros, &mut out), Some(0));

        let mut data = zeros;
        let mut want = Vec::new();
        for i in (0..len).step_by(17) {
            data[i] = ((i * 7 + 1) & 0xff) as u8;
            if data[i] == 0 { data[i] = 1; }
            want.push(i as u32);
        }
        if len > 0 {
            data[len - 1] = 0x80;
            if want.last() != Some(&((len - 1) as u32)) {
                want.push((len - 1) as u32);
            }
        }
        assert_eq!(spirv_opt_v9::u8_any_nz(&data), Some(!want.is_empty()));
        let n = spirv_opt_v9::u8_collect_nz(&data, &mut out).expect("collect fits");
        assert_eq!(&out[..n], &want[..], "len={len}");
    }
    // High-bit bytes (0x80, 0xff) and 0x01 edge cases for movemask trick.
    for val in [1u8, 2, 0x7f, 0x80, 0xfe, 0xff] {
        let mut data = vec![0u8; 160];
        data[0] = val;
        data[31] = val;
        data[32] = val;
        data[127] = val;
        data[159] = val;
        let mut out = vec![0u32; 8];
        let n = spirv_opt_v9::u8_collect_nz(&data, &mut out).unwrap();
        assert_eq!(&out[..n], &[0, 31, 32, 127, 159], "val={val:#x}");
        assert_eq!(spirv_opt_v9::u8_any_nz(&data), Some(true));
    }
    // Too-small output buffer returns None cleanly (zero trap).
    let data = vec![1u8; 64];
    let mut small = vec![0u32; 4];
    assert_eq!(spirv_opt_v9::u8_collect_nz(&data, &mut small), None);
}

#[test]
fn u32_any_nz_parity() {
    if !spirv_opt_v9::supported() {
        return;
    }
    for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 65] {
        let mut data = vec![0u32; len];
        assert_eq!(spirv_opt_v9::u32_any_nz(&data), Some(false));
        if len > 0 {
            data[len - 1] = 0x8000_0000;
            assert_eq!(spirv_opt_v9::u32_any_nz(&data), Some(true));
            data[len - 1] = 0;
            data[0] = 1;
            assert_eq!(spirv_opt_v9::u32_any_nz(&data), Some(true));
        }
    }
}

#[test]
fn classify_words_parity() {
    if !spirv_opt_v9::supported() {
        return;
    }
    // Header(5) + OpFunction(4) + OpLabel(2) + OpVariable(Function,4) + OpDecorate(3) + OpFunctionEnd(1)
    let words = vec![
        0x0723_0203, 0x0001_0300, 0, 10, 0,
        (4 << 16) | 54, 1, 2, 0,
        (2 << 16) | 248, 3,
        (4 << 16) | 59, 4, 5, 7,
        (3 << 16) | 71, 5, 0,
        (1 << 16) | 56,
    ];
    let mut inst_op = vec![0u32; 10];
    let mut inst_at = vec![0u32; 10];
    let mut inst_len = vec![0u32; 10];
    let mut meta = [0u32; 5];
    assert_eq!(spirv_opt_v9::classify_words(&words, &mut inst_op, &mut inst_at, &mut inst_len, &mut meta), Some(5));
    assert_eq!(meta, [5, 1, 1, 1, 1]);
    assert_eq!(&inst_op[..5], &[54, 248, 59, 71, 56]);
    assert_eq!(&inst_at[..5], &[5, 9, 11, 15, 18]);
    assert_eq!(&inst_len[..5], &[4, 2, 4, 3, 1]);
}

#[test]
fn gvn_dom_parity() {
    if !spirv_opt_v9::supported() {
        return;
    }
    // Diamond: block 0 (entry) dominates 1 (then), 2 (else), 3 (join).
    // Helper 2 is table; helper 3 is load.
    // b0: %10 = call helper2(%7)
    // b1: %11 = call helper2(%7) -> rep %10
    // b2: %12 = call helper2(%7) -> rep %10
    // b3: %13 = call helper2(%7) -> rep %10; %14 = call helper3(%7); %15 = call helper3(%7) (smem-only if writes_mem)
    let mut words = vec![0x0723_0203u32, 0x0001_0300, 0, 20, 0];
    let mut inst_op = Vec::new();
    let mut inst_at = Vec::new();
    let mut inst_len = Vec::new();
    let mut push = |op: u32, ops: &[u32]| {
        let at = words.len() as u32;
        let wc = (ops.len() + 1) as u32;
        words.push((wc << 16) | op);
        words.extend_from_slice(ops);
        inst_op.push(op);
        inst_at.push(at);
        inst_len.push(wc);
    };
    push(57, &[1, 10, 2, 7]); // 0
    push(57, &[1, 11, 2, 7]); // 1
    push(57, &[1, 12, 2, 7]); // 2
    push(57, &[1, 13, 2, 7]); // 3
    push(57, &[1, 14, 3, 7]); // 4
    push(57, &[1, 15, 3, 7]); // 5

    let bound = 20usize;
    let class_of_ptr = vec![0u32; bound];
    let mut role_flag = vec![0u8; bound];
    role_flag[2] = ROLE_TABLE;
    role_flag[3] = ROLE_LOAD;
    let blk_first = [0u32, 1, 2, 3];
    let blk_end = [1u32, 2, 3, 6];
    let child_off = [0u32, 3, 3, 3, 3];
    let child_dst = [1u32, 2, 3];
    let mut sc = DomGvnScratch::default();
    sc.ensure(bound, 6, 4, 32, 64);

    // writes_mem=false: 11->10, 12->10, 13->10, 15->14 (4 replaced)
    let n = spirv_opt_v9::gvn_dom(
        &words, &inst_op, &inst_at, &inst_len,
        0, 6, 4, bound, false, false,
        &class_of_ptr, &role_flag, &[], &[],
        &blk_first, &blk_end, &child_off, &child_dst, &mut sc,
    ).unwrap();
    assert_eq!(n, 4);
    assert_eq!(&sc.replaced[..6], &[0, 10, 10, 10, 0, 14]);

    // writes_mem=true, only %15 is smem (not %14): %14 and %15 must NOT merge!
    let n2 = spirv_opt_v9::gvn_dom(
        &words, &inst_op, &inst_at, &inst_len,
        0, 6, 4, bound, false, true,
        &class_of_ptr, &role_flag, &[15], &[16],
        &blk_first, &blk_end, &child_off, &child_dst, &mut sc,
    ).unwrap();
    assert_eq!(n2, 3);
    assert_eq!(&sc.replaced[..6], &[0, 10, 10, 10, 0, 0]);

    // writes_mem=true, both %14 and %15 are smem -> merge!
    let n3 = spirv_opt_v9::gvn_dom(
        &words, &inst_op, &inst_at, &inst_len,
        0, 6, 4, bound, false, true,
        &class_of_ptr, &role_flag, &[14], &[16],
        &blk_first, &blk_end, &child_off, &child_dst, &mut sc,
    ).unwrap();
    assert_eq!(n3, 4);
    assert_eq!(&sc.replaced[..6], &[0, 10, 10, 10, 0, 14]);
}

#[test]
fn late_gvn_dom_parity() {
    if !spirv_opt_v9::supported() {
        return;
    }
    let mut words = vec![0x0723_0203u32, 0x0001_0300, 0, 32, 0];
    let mut inst_op = Vec::new();
    let mut inst_at = Vec::new();
    let mut inst_len = Vec::new();
    let mut push = |op: u32, ops: &[u32]| {
        let at = words.len() as u32;
        let wc = (ops.len() + 1) as u32;
        words.push((wc << 16) | op);
        words.extend_from_slice(ops);
        inst_op.push(op);
        inst_at.push(at);
        inst_len.push(wc);
    };
    push(128, &[1, 10, 2, 3]); // IAdd(2, 3) -> 10
    push(128, &[1, 11, 3, 2]); // IAdd(3, 2) -> commutative dup of 10!
    push(129, &[1, 12, 2, 3]); // FAdd(2, 3) -> 12 (dec=0)
    push(129, &[1, 13, 3, 2]); // FAdd(3, 2) -> NOT comm, stays!
    push(129, &[1, 14, 2, 3]); // FAdd(2, 3) -> dec=1 (NoContraction), stays!
    push(12, &[1, 15, 9, 4, 2]); // ExtInst GLSL FAbs(2) -> 15
    push(12, &[1, 16, 9, 4, 2]); // ExtInst GLSL FAbs(2) -> dup of 15!

    let mut op_cls = vec![0u8; 256];
    op_cls[128] = LCLS_CSE | LCLS_COMM; // IAdd
    op_cls[129] = LCLS_CSE;             // FAdd
    op_cls[12] = LCLS_EXT;              // ExtInst
    let bound = 32usize;
    let mut dec_state = vec![0u8; bound];
    dec_state[14] = 1; // NoContraction
    let blk_bs = [0u32];
    let blk_be = [7u32];
    let child_off = [0u32, 0];
    let child_dst: Vec<u32> = Vec::new();
    let mut dead = vec![0u8; 7];
    let mut alias = vec![0u32; bound];
    let mut sc = DomGvnScratch::default();
    sc.ensure(bound, 7, 1, 32, 64);

    let nd = spirv_opt_v9::late_gvn_dom(
        &words, &inst_op, &inst_at, &inst_len,
        &op_cls, &dec_state, 9, false, false, 1, bound,
        &blk_bs, &blk_be, &child_off, &child_dst,
        &mut dead, &mut alias, &mut sc,
    ).unwrap();
    assert_eq!(nd, 2);
    assert_eq!(dead, vec![0, 1, 0, 0, 0, 0, 1]);
    assert_eq!(alias[11], 10);
    assert_eq!(alias[16], 15);
    assert_eq!(alias[13], 0);
    assert_eq!(alias[14], 0);
}

#[test]
fn m2r_liveness_avx2_parity() {
    if !spirv_opt_v9::supported() {
        return;
    }
    // 40 blocks (covers both u8x32.movemask chunk AND tail!), 300 locals (wlen=5 -> u64x4 + scalar tail).
    let nb = 40usize;
    let wlen = 5usize;
    let mut succ_off = vec![0u32; nb + 1];
    let mut succ_dst = Vec::new();
    let mut pred_off = vec![0u32; nb + 1];
    let mut pred_dst = Vec::new();
    let mut preds_v = vec![Vec::<u32>::new(); nb];
    for b in 0..nb {
        succ_off[b] = succ_dst.len() as u32;
        if b + 1 < nb {
            succ_dst.push((b + 1) as u32);
            preds_v[b + 1].push(b as u32);
        }
        // Back-edge creating a loop every 10 blocks
        if b >= 5 && b % 10 == 0 {
            succ_dst.push((b - 4) as u32);
            preds_v[b - 4].push(b as u32);
        }
    }
    succ_off[nb] = succ_dst.len() as u32;
    for (b, ps) in preds_v.iter().enumerate() {
        pred_off[b] = pred_dst.len() as u32;
        pred_dst.extend_from_slice(ps);
    }
    pred_off[nb] = pred_dst.len() as u32;

    let mut gen_live = vec![0u64; nb * wlen];
    let mut kill = vec![0u64; nb * wlen];
    gen_live[39 * wlen] = 0x101;
    gen_live[39 * wlen + 4] = 0x8000_0000_0000_0001;
    kill[15 * wlen] = 0x001; // kills bit 0 at block 15
    kill[20 * wlen + 4] = 1; // kills bit 256 at block 20
    gen_live[10 * wlen + 2] = 0xdead_beef;

    // Scalar reference
    let mut want = vec![0u64; nb * wlen];
    let mut chg = true;
    while chg {
        chg = false;
        for b in (0..nb).rev() {
            for w in 0..wlen {
                let mut o = 0u64;
                for &s in &succ_dst[succ_off[b] as usize..succ_off[b + 1] as usize] {
                    o |= want[s as usize * wlen + w];
                }
                let nv = gen_live[b * wlen + w] | (o & !kill[b * wlen + w]);
                if nv != want[b * wlen + w] {
                    want[b * wlen + w] = nv;
                    chg = true;
                }
            }
        }
    }

    let mut got = vec![0u64; nb * wlen];
    let mut dirty = vec![0u8; nb];
    let mut next_dirty = vec![0u8; nb];
    assert!(spirv_opt_v9::m2r_liveness_avx2(
        nb, wlen, &succ_off, &succ_dst, &pred_off, &pred_dst,
        &gen_live, &kill, &mut got, &mut dirty, &mut next_dirty,
    ));
    assert_eq!(got, want);
}

#[test]
fn m2r_sweep_check_parity() {
    if !spirv_opt_v9::supported() {
        return;
    }
    // 70 pure ops (covers u8x32.movemask + tail): 0 depends on 1, 2..69 live via mark.
    let n = 70usize;
    let pure_ids: Vec<u32> = (0..n as u32).collect();
    let mut dep_off = vec![0u32; n + 1];
    let mut dep_dst = Vec::new();
    for (i, slot) in dep_off.iter_mut().enumerate().take(n) {
        *slot = dep_dst.len() as u32;
        if i == 0 {
            dep_dst.push(1);
        }
    }
    dep_off[n] = dep_dst.len() as u32;
    let mut pure_flag = vec![1u8; n];
    let mut mark = vec![1u8; n];
    mark[0] = 0;
    mark[1] = 0;
    let mut work = vec![0u32; n];
    // 0 and 1 are unreachable -> dead!
    assert_eq!(spirv_opt_v9::m2r_sweep_check(n, &pure_ids, &dep_off, &dep_dst, n, &mut pure_flag, &mut mark, &mut work), Some(true));

    // Mark 0 -> propagates to 1 -> all live!
    mark.fill(1);
    mark[1] = 0;
    assert_eq!(spirv_opt_v9::m2r_sweep_check(n, &pure_ids, &dep_off, &dep_dst, n, &mut pure_flag, &mut mark, &mut work), Some(false));
    assert_eq!(mark[1], 1);
}

#[test]
#[ignore = "pinned-core kernel microbenchmark (Rust vs Blood AVX2)"]
fn bench_v9_kernels() {
    use std::time::Instant;
    if !spirv_opt_v9::supported() {
        return;
    }
    // 1. u8_collect_nz (19f092b5 bound = 460,222)
    let bound = 460_222usize;
    let mut flags = vec![0u8; bound];
    flags[67] = 1;
    flags[1000] = 1;
    flags[250_000] = 1;
    let mut idx = vec![0u32; bound];
    let iters = 200;
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut cnt = 0usize;
        for (i, &b) in flags.iter().enumerate() {
            if b != 0 { idx[cnt] = i as u32; cnt += 1; }
        }
        std::hint::black_box(cnt);
    }
    let dt_rust = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    for _ in 0..iters {
        let cnt = spirv_opt_v9::u8_collect_nz(&flags, &mut idx).unwrap();
        std::hint::black_box(cnt);
    }
    let dt_blood = t1.elapsed().as_secs_f64() * 1000.0;
    eprintln!("u8_collect_nz (n={bound} x{iters}): rust={dt_rust:.2}ms blood_v9={dt_blood:.2}ms ({:.2}x)", dt_rust / dt_blood.max(0.001));

    // 2. u8_any_nz (all-zero scan, 460,222 bytes)
    flags.fill(0);
    let t2 = Instant::now();
    for _ in 0..iters {
        let any = flags.iter().any(|&b| b != 0);
        std::hint::black_box(any);
    }
    let dt_any_r = t2.elapsed().as_secs_f64() * 1000.0;
    let t3 = Instant::now();
    for _ in 0..iters {
        let any = spirv_opt_v9::u8_any_nz(&flags).unwrap();
        std::hint::black_box(any);
    }
    let dt_any_b = t3.elapsed().as_secs_f64() * 1000.0;
    eprintln!("u8_any_nz (n={bound} x{iters}): rust={dt_any_r:.2}ms blood_v9={dt_any_b:.2}ms ({:.2}x)", dt_any_r / dt_any_b.max(0.001));

    // 3. m2r_liveness_avx2 (19f092b5 scale: nb=7929, wlen=2 vs per-local Vec<bool>)
    let (nb, nl) = (7929usize, 74usize);
    let wlen = nl.div_ceil(64);
    let mut succ_off = vec![0u32; nb + 1];
    let mut succ_dst = Vec::with_capacity(nb * 2);
    let mut pred_v = vec![Vec::<u32>::new(); nb];
    for b in 0..nb {
        succ_off[b] = succ_dst.len() as u32;
        if b + 1 < nb { succ_dst.push((b + 1) as u32); pred_v[b + 1].push(b as u32); }
        if b >= 5 && b % 11 == 0 { succ_dst.push((b - 4) as u32); pred_v[b - 4].push(b as u32); }
    }
    succ_off[nb] = succ_dst.len() as u32;
    let mut pred_off = vec![0u32; nb + 1];
    let mut pred_dst = Vec::with_capacity(nb * 2);
    for (b, ps) in pred_v.iter().enumerate() { pred_off[b] = pred_dst.len() as u32; pred_dst.extend_from_slice(ps); }
    pred_off[nb] = pred_dst.len() as u32;
    let mut gen_live = vec![0u64; nb * wlen];
    let mut kill = vec![0u64; nb * wlen];
    for b in (0..nb).step_by(7) {
        gen_live[b * wlen + (b % wlen)] = 1u64 << (b % 64);
        kill[b * wlen + ((b + 1) % wlen)] = 1u64 << ((b + 5) % 64);
    }
    let mut live_a = vec![0u64; nb * wlen];
    let mut live_b = vec![0u64; nb * wlen];
    let mut dirty = vec![0u8; nb];
    let mut next_dirty = vec![0u8; nb];
    let it_lv = 50;
    let t4 = Instant::now();
    for _ in 0..it_lv {
        for li in 0..nl {
            let (wi, bit) = (li / 64, 1u64 << (li % 64));
            let mut lv = vec![false; nb];
            let mut chg = true;
            while chg {
                chg = false;
                for b in (0..nb).rev() {
                    let mut out = false;
                    for &s in &succ_dst[succ_off[b] as usize..succ_off[b + 1] as usize] {
                        if lv[s as usize] { out = true; break; }
                    }
                    let g = (gen_live[b * wlen + wi] & bit) != 0;
                    let k = (kill[b * wlen + wi] & bit) != 0;
                    let lin = g || (out && !k);
                    if lin != lv[b] { lv[b] = lin; chg = true; }
                }
            }
            std::hint::black_box(lv[0]);
        }
    }
    let dt_lv_r = t4.elapsed().as_secs_f64() * 1000.0;
    // Reference packed result for parity check
    live_a.fill(0);
    let mut chg = true;
    while chg {
        chg = false;
        for b in (0..nb).rev() {
            for w in 0..wlen {
                let mut o = 0u64;
                for &s in &succ_dst[succ_off[b] as usize..succ_off[b + 1] as usize] { o |= live_a[s as usize * wlen + w]; }
                let nv = gen_live[b * wlen + w] | (o & !kill[b * wlen + w]);
                if nv != live_a[b * wlen + w] { live_a[b * wlen + w] = nv; chg = true; }
            }
        }
    }
    let t5 = Instant::now();
    for _ in 0..it_lv {
        assert!(spirv_opt_v9::m2r_liveness_avx2(
            nb, wlen, &succ_off, &succ_dst, &pred_off, &pred_dst,
            &gen_live, &kill, &mut live_b, &mut dirty, &mut next_dirty,
        ));
        std::hint::black_box(live_b[0]);
    }
    let dt_lv_b = t5.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(live_a, live_b);
    eprintln!("m2r_liveness_avx2 (nb={nb} nl={nl} x{it_lv}): rust_per_local={dt_lv_r:.2}ms blood_v9={dt_lv_b:.2}ms ({:.2}x)", dt_lv_r / dt_lv_b.max(0.001));
}
