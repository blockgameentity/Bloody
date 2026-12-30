//! Parity, edge-case, and core-0 benchmark tests for `victory_blood::spirv_opt_v11` (W12-05).

use std::mem::MaybeUninit;
use std::time::Instant;
use victory_blood::spirv_opt_v11::{self, Inst as V11Inst, NONE_U32};

fn xorshift64(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Builds a synthetic valid SPIR-V module of approximately `target_bytes`.
fn build_synthetic_spirv(target_bytes: usize) -> Vec<u32> {
    let target_words = (target_bytes / 4).max(32);
    let mut words = Vec::with_capacity(target_words + 16);
    words.push(0x0723_0203); // magic
    words.push(0x0001_0300); // version 1.3
    words.push(0); // generator
    words.push(0); // bound (patched at end)
    words.push(0); // schema
    words.push((2 << 16) | 17); // OpCapability Shader
    words.push(1);
    words.push((3 << 16) | 14); // OpMemoryModel Logical GLSL450
    words.push(0);
    words.push(1);
    let mut next_id = 1u32;
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    // Emit a mix of 2..6 word instructions mimicking real translated shaders.
    while words.len() + 8 < target_words {
        let r = xorshift64(&mut rng);
        match r % 6 {
            0 => {
                // OpFAdd (5 words: head, ty, res, a, b)
                let res = next_id; next_id += 1;
                let a = 1 + (r as u32 % res.max(1));
                let b = 1 + ((r >> 16) as u32 % res.max(1));
                words.extend_from_slice(&[(5 << 16) | 129, 1, res, a, b]);
            }
            1 => {
                // OpLoad (4 words: head, ty, res, ptr)
                let res = next_id; next_id += 1;
                let p = 1 + (r as u32 % res.max(1));
                words.extend_from_slice(&[(4 << 16) | 61, 1, res, p]);
            }
            2 => {
                // OpStore (3 words: head, ptr, obj)
                let p = 1 + (r as u32 % next_id.max(1));
                let o = 1 + ((r >> 12) as u32 % next_id.max(1));
                words.extend_from_slice(&[(3 << 16) | 62, p, o]);
            }
            3 => {
                // OpFMul (5 words)
                let res = next_id; next_id += 1;
                let a = 1 + (r as u32 % res.max(1));
                let b = 1 + ((r >> 8) as u32 % res.max(1));
                words.extend_from_slice(&[(5 << 16) | 133, 1, res, a, b]);
            }
            4 => {
                // OpCompositeExtract (5 words)
                let res = next_id; next_id += 1;
                let agg = 1 + (r as u32 % res.max(1));
                words.extend_from_slice(&[(5 << 16) | 81, 1, res, agg, (r & 3) as u32]);
            }
            _ => {
                // OpLabel (2 words) or OpPhi (6 words)
                if (r & 8) != 0 {
                    let res = next_id; next_id += 1;
                    words.extend_from_slice(&[(2 << 16) | 248, res]);
                } else {
                    let res = next_id; next_id += 1;
                    let a = 1 + (r as u32 % res.max(1));
                    let b = 1 + ((r >> 16) as u32 % res.max(1));
                    words.extend_from_slice(&[(6 << 16) | 245, 1, res, a, 1, b]);
                }
            }
        }
    }
    words[3] = next_id;
    words
}

fn rust_parse_insts(module: &[u32]) -> Option<Vec<V11Inst>> {
    if module.len() < 5 || module[0] != 0x0723_0203 || !(0x0001_0000..=0x0001_0600).contains(&module[1]) {
        return None;
    }
    let base = module.as_ptr().expose_provenance() as u64;
    let mut out = Vec::with_capacity(module.len());
    let mut at = 5usize;
    while at < module.len() {
        let head = module[at];
        let wc = (head >> 16) as usize;
        if wc == 0 || at + wc > module.len() {
            return None;
        }
        out.push(V11Inst {
            at: base + (at as u64) * 4 + 4,
            len: (wc as u64) * 4 - 4,
            op: head & 0xffff,
            head,
        });
        at += wc;
    }
    Some(out)
}

#[test]
fn spirv_parse_and_validate_parity() {
    if !spirv_opt_v11::supported() { return; }
    let mod_w = build_synthetic_spirv(20 * 1024);
    let mut out_v11: Vec<MaybeUninit<V11Inst>> = vec![MaybeUninit::uninit(); mod_w.len()];
    let got = spirv_opt_v11::spirv_parse_insts(&mod_w, &mut out_v11).expect("v11 parse");
    let want = rust_parse_insts(&mod_w).expect("rust parse");
    assert_eq!(got, &want[..]);

    // Also match `spirv_scan::insts`.
    let mut out_s: Vec<MaybeUninit<victory_blood::spirv_scan::Inst>> = vec![MaybeUninit::uninit(); mod_w.len()];
    let scan = victory_blood::spirv_scan::insts(&mod_w, &mut out_s).expect("spirv_scan");
    assert_eq!(got.len(), scan.len());
    for (a, b) in got.iter().zip(scan.iter()) {
        assert_eq!((a.at, a.len, a.op, a.head), (b.at, b.len, b.op, b.head));
    }

    // Invalid cases.
    let mut short = vec![0x0723_0203u32; 4];
    assert!(spirv_opt_v11::spirv_parse_insts(&short, &mut out_v11).is_none());
    short.push(0x0001_0300);
    assert!(spirv_opt_v11::spirv_parse_insts(&short, &mut out_v11).is_none());
    let mut bad_wc = mod_w.clone();
    bad_wc[5] = 17; // wc == 0
    assert!(spirv_opt_v11::spirv_parse_insts(&bad_wc, &mut out_v11).is_none());
    let mut small_out = vec![MaybeUninit::uninit(); 2];
    assert!(spirv_opt_v11::spirv_parse_insts(&mod_w, &mut small_out).is_none());

    // Header validator parity across boundary lengths.
    for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 65, 130] {
        let ok: Vec<u32> = (0..len).map(|i| (((i % 8) as u32 + 1) << 16) | ((i * 3) as u32 & 0x1ff)).collect();
        assert_eq!(spirv_opt_v11::spirv_validate_headers(&ok, 16, 0x200), Some(len));
        if len > 0 {
            for pos in [0, len / 2, len - 1] {
                for bad_val in [0x0000_0030u32, (20 << 16) | 1, (2 << 16) | 0x300] {
                    let mut bad = ok.clone();
                    bad[pos] = bad_val;
                    assert_eq!(spirv_opt_v11::spirv_validate_headers(&bad, 16, 0x200), Some(pos));
                }
            }
        }
    }
}

#[test]
fn classify_opcodes_vpshufb_parity() {
    if !spirv_opt_v11::supported() { return; }
    let mut lut_lo = [0u8; 16];
    let mut lut_hi = [0u8; 16];
    for i in 0..16 {
        lut_lo[i] = ((i * 17 + 3) & 0xff) as u8;
        lut_hi[i] = ((i * 13 + 7) & 0xff) as u8;
    }
    let ext_class = 0x5au8;
    for len in [0usize, 1, 15, 31, 32, 33, 63, 64, 129] {
        let ops_lo: Vec<u8> = (0..len).map(|i| (i * 29) as u8).collect();
        let ops_hi: Vec<u8> = (0..len).map(|i| if i % 7 == 0 { 1 + (i as u8 & 3) } else { 0 }).collect();
        let mut got = vec![0u8; len];
        assert_eq!(
            spirv_opt_v11::classify_opcodes_vpshufb(&ops_lo, &ops_hi, &lut_lo, &lut_hi, ext_class, &mut got),
            Some(len)
        );
        let want: Vec<u8> = ops_lo.iter().zip(&ops_hi).map(|(&lo, &hi)| {
            if hi != 0 { ext_class } else { lut_lo[(lo & 0xf) as usize] & lut_hi[(lo >> 4) as usize] }
        }).collect();
        assert_eq!(got, want, "len={len}");
    }
}

#[test]
fn index_defs_and_use_hist_parity() {
    if !spirv_opt_v11::supported() { return; }
    let mod_w = build_synthetic_spirv(20 * 1024);
    let bound = mod_w[3] as usize;
    let mut def_off_lut = vec![0xffu8; 300];
    def_off_lut[129] = 2; def_off_lut[133] = 2; def_off_lut[61] = 2;
    def_off_lut[81] = 2; def_off_lut[245] = 2; def_off_lut[248] = 1;

    let (mut hist_b, mut def_b, mut meta_b) = (vec![0u32; 300], vec![NONE_U32; bound], [0u32; 3]);
    let n_b = spirv_opt_v11::spirv_index_defs_hist(&mod_w, &def_off_lut, &mut hist_b, &mut def_b, &mut meta_b).unwrap();

    let (mut hist_r, mut def_r) = (vec![0u32; 300], vec![NONE_U32; bound]);
    let (mut at, mut n_r, mut n_defs, mut max_id) = (5usize, 0u32, 0u32, 0u32);
    while at < mod_w.len() {
        let h = mod_w[at];
        let wc = (h >> 16) as usize;
        let op = (h & 0xffff) as usize;
        if op < hist_r.len() { hist_r[op] += 1; }
        if op < def_off_lut.len() {
            let d = def_off_lut[op] as usize;
            if d != 0xff && d < wc {
                let id = mod_w[at + d];
                max_id = max_id.max(id);
                if (id as usize) < def_r.len() { def_r[id as usize] = at as u32; }
                n_defs += 1;
            }
        }
        n_r += 1;
        at += wc;
    }
    assert_eq!(n_b, n_r as usize);
    assert_eq!(meta_b, [n_r, max_id, n_defs]);
    assert_eq!(hist_b, hist_r);
    assert_eq!(def_b, def_r);

    // Use histogram parity across zero, in-range, out-of-range, and all-valid chunks.
    let ids: Vec<u32> = (0..137u32).map(|i| match i {
        8..=15 => 1 + (i % 5),
        _ if i % 9 == 0 => 0,
        _ if i % 13 == 0 => bound as u32 + 5,
        _ => i % bound as u32,
    }).collect();
    let (mut uc_b, mut uc_r) = (vec![0u32; bound], vec![0u32; bound]);
    let inc_b = spirv_opt_v11::spirv_use_hist_batch(&ids, &mut uc_b).unwrap();
    let mut inc_r = 0usize;
    for &id in &ids {
        if id != 0 && (id as usize) < bound { uc_r[id as usize] += 1; inc_r += 1; }
    }
    assert_eq!(inc_b, inc_r);
    assert_eq!(uc_b, uc_r);
}

#[test]
fn dom_intervals_lca_and_unseen_parity() {
    if !spirv_opt_v11::supported() { return; }
    // Build a deterministic tree of 97 nodes.
    let n = 97usize;
    let mut idom = vec![0u32; n];
    let mut children = vec![Vec::new(); n];
    for (v, slot) in idom.iter_mut().enumerate().skip(1) {
        let p = (v - 1) / 3;
        *slot = p as u32;
        children[p].push(v);
    }
    let (mut span_s, mut span_e) = (vec![0u32; n], vec![0u32; n]);
    let mut clk = 0u32;
    fn dfs(u: usize, ch: &[Vec<usize>], s: &mut [u32], e: &mut [u32], clk: &mut u32) {
        s[u] = *clk; *clk += 1;
        for &c in &ch[u] { dfs(c, ch, s, e, clk); }
        e[u] = *clk;
    }
    dfs(0, &children, &mut span_s, &mut span_e, &mut clk);
    // Mark last node unreachable to test sentinel handling.
    idom[n - 1] = NONE_U32;
    span_s[n - 1] = NONE_U32;
    span_e[n - 1] = NONE_U32;

    for h in [0usize, 1, 2, 10, n - 1] {
        let words_n = n.div_ceil(32);
        let mut out_w = vec![0u32; words_n];
        let hits = spirv_opt_v11::dom_contains_bitmask(&span_s, span_s[h], span_e[h], &mut out_w).unwrap();
        let (mut want_w, mut want_hits) = (vec![0u32; words_n], 0usize);
        for u in 0..n {
            if span_s[u] >= span_s[h] && span_s[u] < span_e[h] {
                want_w[u / 32] |= 1u32 << (u % 32);
                want_hits += 1;
            }
        }
        assert_eq!(hits, want_hits, "h={h}");
        assert_eq!(out_w, want_w, "h={h}");
        assert_eq!(
            spirv_opt_v11::dom_contains_all_linear(&span_s, span_s[h], span_e[h]),
            Some(want_hits == n)
        );
    }
    assert_eq!(spirv_opt_v11::dom_contains_all_linear(&span_s[..n - 1], span_s[0], span_e[0]), Some(true));

    // Pair queries + OOB + unreachable.
    let mut rng = 0x1234_5678_9abc_def1u64;
    let qn = 135usize;
    let (mut hs, mut us) = (Vec::with_capacity(qn), Vec::with_capacity(qn));
    for i in 0..qn {
        hs.push(if i == 17 { n as u32 + 2 } else { (xorshift64(&mut rng) % n as u64) as u32 });
        us.push(if i == 31 { n as u32 } else { (xorshift64(&mut rng) % n as u64) as u32 });
    }
    let mut flags = vec![0u8; qn];
    let phits = spirv_opt_v11::dom_contains_pairs(&span_s, &span_e, &hs, &us, &mut flags).unwrap();
    let mut want_ph = 0usize;
    for i in 0..qn {
        let (h, u) = (hs[i] as usize, us[i] as usize);
        let w = u8::from(h < n && u < n && span_s[u] >= span_s[h] && span_s[u] < span_e[h]);
        assert_eq!(flags[i], w);
        want_ph += w as usize;
    }
    assert_eq!(phits, want_ph);

    // LCA batch parity.
    let mut lca_out = vec![0u32; qn];
    assert_eq!(spirv_opt_v11::dom_lca_batch(&idom, &span_s, &span_e, &hs, &us, &mut lca_out), Some(qn));
    for i in 0..qn {
        let (mut a, b) = (hs[i] as usize, us[i] as usize);
        let want = if a >= n || b >= n || span_s[a] == NONE_U32 || span_s[b] == NONE_U32 {
            NONE_U32
        } else {
            while !(span_s[b] >= span_s[a] && span_s[b] < span_e[a]) {
                a = idom[a] as usize;
            }
            a as u32
        };
        assert_eq!(lca_out[i], want, "lca i={i} ({}, {})", hs[i], us[i]);
    }

    // dom_any_unseen_reach parity.
    for len in [0usize, 1, 31, 32, 33, 100] {
        let reach: Vec<u8> = (0..len).map(|i| u8::from(i % 3 == 0)).collect();
        let seen = reach.clone();
        assert_eq!(spirv_opt_v11::dom_any_unseen_reach(&reach, &seen), Some(false));
        if len > 0 {
            let mut bad_seen = seen;
            bad_seen[0] = 0;
            assert_eq!(spirv_opt_v11::dom_any_unseen_reach(&reach, &bad_seen), Some(true));
        }
    }
}

#[test]
fn live_pressure_blend_and_pack_parity() {
    if !spirv_opt_v11::supported() { return; }
    let mut rng = 0xdead_beef_cafe_babeu64;
    let delta: Vec<i32> = (0..257).map(|_| ((xorshift64(&mut rng) % 11) as i32) - 4).collect();
    let blk_start = [0u32, 17, 17, 65, 130, 250];
    let blk_end = [17u32, 17, 65, 130, 250, 257];
    let blk_live_in = [4i32, 9, 2, 15, 0, 7];
    let cap = 18i32;

    let (mut cur_b, mut peak_b, mut out_b, mut meta_b) = (
        vec![0i32; delta.len()], vec![0i32; blk_start.len()], vec![0i32; blk_start.len()], [0u32; 2],
    );
    assert!(spirv_opt_v11::live_pressure_sweep(
        &delta, &blk_start, &blk_end, &blk_live_in, cap,
        &mut cur_b, &mut peak_b, &mut out_b, &mut meta_b,
    ));

    let (mut cur_r, mut peak_r, mut out_r) = (vec![0i32; delta.len()], vec![0i32; blk_start.len()], vec![0i32; blk_start.len()]);
    let (mut gpeak, mut fover) = (0i32, NONE_U32);
    for b in 0..blk_start.len() {
        let mut c = blk_live_in[b];
        let mut p = c;
        let mut ov = c > cap;
        for i in blk_start[b] as usize..blk_end[b] as usize {
            c += delta[i];
            cur_r[i] = c;
            p = p.max(c);
            ov |= c > cap;
        }
        peak_r[b] = p;
        out_r[b] = c;
        if b == 0 || p > gpeak { gpeak = p; }
        if ov && fover == NONE_U32 { fover = b as u32; }
    }
    assert_eq!(cur_b, cur_r);
    assert_eq!(peak_b, peak_r);
    assert_eq!(out_b, out_r);
    assert_eq!(meta_b, [gpeak as u32, fover]);

    // f32 blendv exact bitwise parity including -0.0 and NaN payload.
    let len = 41usize;
    let prev: Vec<f32> = (0..len).map(|i| if i == 3 { -0.0 } else { i as f32 * 0.5 }).collect();
    let cand: Vec<f32> = (0..len).map(|i| if i == 5 { f32::from_bits(0x7fc0_1234) } else { 100.0 - i as f32 }).collect();
    let mask: Vec<u32> = (0..len).map(|i| if i % 2 == 0 { 0x8000_0000 } else { 0x7fff_ffff }).collect();
    let mut out_f = vec![0.0f32; len];
    let over = spirv_opt_v11::live_cost_blend_f32(&prev, &cand, &mask, 50.0, &mut out_f).unwrap();
    let mut want_over = 0usize;
    for i in 0..len {
        let w = if (mask[i] & 0x8000_0000) != 0 { cand[i] } else { prev[i] };
        assert_eq!(out_f[i].to_bits(), w.to_bits(), "i={i}");
        if w > 50.0 { want_over += 1; }
    }
    assert_eq!(over, want_over);

    // vpackusdw / vpackuswb exact lane-local parity.
    let src32: Vec<i32> = (0..37).map(|i| (i * 5000) - 20_000).collect();
    let mut dst16 = vec![0u16; src32.len()];
    assert_eq!(spirv_opt_v11::live_pack_u16_sat(&src32, &mut dst16), Some(src32.len()));
    let clamp16 = |x: i32| x.clamp(0, 65535) as u16;
    for g in 0..(src32.len() / 16) {
        let o = g * 16;
        for k in 0..4 {
            assert_eq!(dst16[o + k], clamp16(src32[o + k]));
            assert_eq!(dst16[o + 4 + k], clamp16(src32[o + 8 + k]));
            assert_eq!(dst16[o + 8 + k], clamp16(src32[o + 4 + k]));
            assert_eq!(dst16[o + 12 + k], clamp16(src32[o + 12 + k]));
        }
    }
    for i in (src32.len() / 16 * 16)..src32.len() { assert_eq!(dst16[i], clamp16(src32[i])); }

    let src16: Vec<i16> = (0..69).map(|i| ((i * 19) - 200) as i16).collect();
    let mut dst8 = vec![0u8; src16.len()];
    assert_eq!(spirv_opt_v11::live_pack_u8_sat(&src16, &mut dst8), Some(src16.len()));
    let clamp8 = |x: i16| x.clamp(0, 255) as u8;
    for g in 0..(src16.len() / 32) {
        let o = g * 32;
        for k in 0..8 {
            assert_eq!(dst8[o + k], clamp8(src16[o + k]));
            assert_eq!(dst8[o + 8 + k], clamp8(src16[o + 16 + k]));
            assert_eq!(dst8[o + 16 + k], clamp8(src16[o + 8 + k]));
            assert_eq!(dst8[o + 24 + k], clamp8(src16[o + 24 + k]));
        }
    }
    for i in (src16.len() / 32 * 32)..src16.len() { assert_eq!(dst8[i], clamp8(src16[i])); }
}

#[test]
#[ignore]
fn bench_spirv_opt_v11_core0() {
    if !spirv_opt_v11::supported() { return; }
    fn best_of_3<F: FnMut()>(mut f: F) -> std::time::Duration {
        let mut best = std::time::Duration::MAX;
        for _ in 0..3 { let t = Instant::now(); f(); best = best.min(t.elapsed()); }
        best
    }
    for &(label, bytes, iters) in &[("20KB", 20 * 1024, 4000usize), ("256KB", 256 * 1024, 600), ("1.5MB", 1536 * 1024, 100)] {
        let mod_w = build_synthetic_spirv(bytes);
        let mut out_v11 = vec![MaybeUninit::<V11Inst>::uninit(); mod_w.len()];
        let mut out_scan = vec![MaybeUninit::<victory_blood::spirv_scan::Inst>::uninit(); mod_w.len()];
        let dt_v11 = best_of_3(|| { for _ in 0..iters { std::hint::black_box(spirv_opt_v11::spirv_parse_insts(&mod_w, &mut out_v11)); } });
        let dt_scan = best_of_3(|| { for _ in 0..iters { std::hint::black_box(victory_blood::spirv_scan::insts(&mod_w, &mut out_scan)); } });
        let dt_rust = best_of_3(|| { for _ in 0..iters { std::hint::black_box(rust_parse_insts(&mod_w)); } });
        let n_inst = spirv_opt_v11::spirv_parse_insts(&mod_w, &mut out_v11).unwrap().len();
        eprintln!(
            "parse {label} ({n_inst} insts): v11={:?} scan={:?} rust={:?} (vs_rust={:.2}x, vs_scan={:.2}x)",
            dt_v11 / iters as u32, dt_scan / iters as u32, dt_rust / iters as u32,
            dt_rust.as_secs_f64() / dt_v11.as_secs_f64(),
            dt_scan.as_secs_f64() / dt_v11.as_secs_f64(),
        );

        let headers: Vec<u32> = (0..n_inst).map(|i| (4u32 << 16) | (i as u32 & 0xff)).collect();
        let dv_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::spirv_validate_headers(&headers, 64, 512)); } });
        let dv_r = best_of_3(|| {
            for _ in 0..iters * 4 {
                let r = headers.iter().position(|&w| { let wc = w >> 16; let op = w & 0xffff; wc == 0 || wc > 64 || op > 512 }).unwrap_or(headers.len());
                std::hint::black_box(r);
            }
        });
        eprintln!("validate_headers {label}: v11={:?} rust={:?} ({:.2}x)", dv_b / (iters as u32 * 4), dv_r / (iters as u32 * 4), dv_r.as_secs_f64() / dv_b.as_secs_f64());

        let ops_lo: Vec<u8> = (0..n_inst).map(|i| (i * 13) as u8).collect();
        let ops_hi: Vec<u8> = (0..n_inst).map(|i| u8::from(i % 16 == 0)).collect();
        let (lut_lo, lut_hi, mut cls_out) = ([0x0f; 16], [0x07; 16], vec![0u8; n_inst]);
        let dc_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::classify_opcodes_vpshufb(&ops_lo, &ops_hi, &lut_lo, &lut_hi, 0x7f, &mut cls_out)); } });
        let dc_r = best_of_3(|| {
            for _ in 0..iters * 4 {
                for i in 0..n_inst { cls_out[i] = if ops_hi[i] != 0 { 0x7f } else { lut_lo[(ops_lo[i] & 0xf) as usize] & lut_hi[(ops_lo[i] >> 4) as usize] }; }
                std::hint::black_box(&cls_out);
            }
        });
        eprintln!("classify_vpshufb {label}: v11={:?} rust={:?} ({:.2}x)", dc_b / (iters as u32 * 4), dc_r / (iters as u32 * 4), dc_r.as_secs_f64() / dc_b.as_secs_f64());

        let starts: Vec<u32> = (0..n_inst).map(|i| (i * 3 % (n_inst + 10)) as u32).collect();
        let mut mask_out = vec![0u32; n_inst.div_ceil(32)];
        let dd_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::dom_contains_bitmask(&starts, 10, (n_inst / 2) as u32, &mut mask_out)); } });
        let dd_r = best_of_3(|| {
            for _ in 0..iters * 4 {
                mask_out.fill(0);
                let mut h = 0usize;
                let (s, e) = (10u32, (n_inst / 2) as u32);
                for (u, &x) in starts.iter().enumerate() { if x >= s && x < e { mask_out[u / 32] |= 1 << (u % 32); h += 1; } }
                std::hint::black_box(h);
            }
        });
        eprintln!("dom_bitmask {label}: v11={:?} rust={:?} ({:.2}x)", dd_b / (iters as u32 * 4), dd_r / (iters as u32 * 4), dd_r.as_secs_f64() / dd_b.as_secs_f64());

        // dom_contains_all_linear & dom_any_unseen_reach
        let all_in: Vec<u32> = (0..n_inst).map(|i| 10 + (i % 100) as u32).collect();
        let da_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::dom_contains_all_linear(&all_in, 10, 200)); } });
        let da_r = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(all_in.iter().all(|&x| (10..200).contains(&x))); } });
        eprintln!("dom_all_linear {label}: v11={:?} rust={:?} ({:.2}x)", da_b / (iters as u32 * 4), da_r / (iters as u32 * 4), da_r.as_secs_f64() / da_b.as_secs_f64());

        let (reach, seen) = (vec![1u8; n_inst], vec![1u8; n_inst]);
        let du_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::dom_any_unseen_reach(&reach, &seen)); } });
        let du_r = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(reach.iter().zip(&seen).any(|(&r, &s)| r != 0 && s == 0)); } });
        eprintln!("dom_any_unseen {label}: v11={:?} rust={:?} ({:.2}x)", du_b / (iters as u32 * 4), du_r / (iters as u32 * 4), du_r.as_secs_f64() / du_b.as_secs_f64());

        // use_hist_batch
        let bound = mod_w[3] as usize;
        let ids: Vec<u32> = (0..n_inst).map(|i| 1 + (i as u32 * 37) % (bound as u32 - 1)).collect();
        let mut uc = vec![0u32; bound];
        let dh_b = best_of_3(|| { for _ in 0..iters { std::hint::black_box(spirv_opt_v11::spirv_use_hist_batch(&ids, &mut uc)); } });
        let dh_r = best_of_3(|| {
            for _ in 0..iters {
                let mut tot = 0usize;
                for &id in &ids { if id != 0 && (id as usize) < bound { uc[id as usize] += 1; tot += 1; } }
                std::hint::black_box(tot);
            }
        });
        eprintln!("use_hist_batch {label}: v11={:?} rust={:?} ({:.2}x)", dh_b / iters as u32, dh_r / iters as u32, dh_r.as_secs_f64() / dh_b.as_secs_f64());

        // live_pressure_sweep
        let deltas: Vec<i32> = (0..n_inst).map(|i| ((i * 7) % 9) as i32 - 4).collect();
        let (bs, be, lin) = ([0u32], [n_inst as u32], [16i32]);
        let (mut cur, mut pk, mut lo, mut meta) = (vec![0i32; n_inst], vec![0i32; 1], vec![0i32; 1], [0u32; 2]);
        let dp_b = best_of_3(|| { for _ in 0..iters * 2 { std::hint::black_box(spirv_opt_v11::live_pressure_sweep(&deltas, &bs, &be, &lin, 128, &mut cur, &mut pk, &mut lo, &mut meta)); } });
        let dp_r = best_of_3(|| {
            for _ in 0..iters * 2 {
                let (mut c, mut p) = (16i32, 16i32);
                for (i, &d) in deltas.iter().enumerate() { c += d; cur[i] = c; p = p.max(c); }
                std::hint::black_box((c, p));
            }
        });
        eprintln!("live_pressure {label}: v11={:?} rust={:?} ({:.2}x)", dp_b / (iters as u32 * 2), dp_r / (iters as u32 * 2), dp_r.as_secs_f64() / dp_b.as_secs_f64());

        // live_cost_blend_f32
        let prev_f: Vec<f32> = (0..n_inst).map(|i| i as f32).collect();
        let cand_f: Vec<f32> = (0..n_inst).map(|i| (n_inst - i) as f32).collect();
        let sel_m: Vec<u32> = (0..n_inst).map(|i| if i % 3 == 0 { 0x8000_0000 } else { 0 }).collect();
        let mut out_f = vec![0.0f32; n_inst];
        let db_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::live_cost_blend_f32(&prev_f, &cand_f, &sel_m, 50.0, &mut out_f)); } });
        let db_r = best_of_3(|| {
            for _ in 0..iters * 4 {
                let mut ov = 0usize;
                for i in 0..n_inst { let v = if sel_m[i] & 0x8000_0000 != 0 { cand_f[i] } else { prev_f[i] }; out_f[i] = v; if v > 50.0 { ov += 1; } }
                std::hint::black_box(ov);
            }
        });
        eprintln!("cost_blend_f32 {label}: v11={:?} rust={:?} ({:.2}x)", db_b / (iters as u32 * 4), db_r / (iters as u32 * 4), db_r.as_secs_f64() / db_b.as_secs_f64());

        // live_pack_u16_sat & live_pack_u8_sat
        let n16 = n_inst & !31;
        let src32: Vec<i32> = (0..n16).map(|i| (i as i32 * 13) - 1000).collect();
        let mut dst16 = vec![0u16; n16];
        let du16_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::live_pack_u16_sat(&src32, &mut dst16)); } });
        let du16_r = best_of_3(|| { for _ in 0..iters * 4 { for i in 0..n16 { dst16[i] = src32[i].clamp(0, 65535) as u16; } std::hint::black_box(&dst16); } });
        eprintln!("pack_u16_sat {label}: v11={:?} rust={:?} ({:.2}x)", du16_b / (iters as u32 * 4), du16_r / (iters as u32 * 4), du16_r.as_secs_f64() / du16_b.as_secs_f64());

        let src16: Vec<i16> = (0..n16).map(|i| ((i % 400) as i16) - 100).collect();
        let mut dst8 = vec![0u8; n16];
        let du8_b = best_of_3(|| { for _ in 0..iters * 4 { std::hint::black_box(spirv_opt_v11::live_pack_u8_sat(&src16, &mut dst8)); } });
        let du8_r = best_of_3(|| { for _ in 0..iters * 4 { for i in 0..n16 { dst8[i] = src16[i].clamp(0, 255) as u8; } std::hint::black_box(&dst8); } });
        eprintln!("pack_u8_sat {label}: v11={:?} rust={:?} ({:.2}x)", du8_b / (iters as u32 * 4), du8_r / (iters as u32 * 4), du8_r.as_secs_f64() / du8_b.as_secs_f64());
    }
}
