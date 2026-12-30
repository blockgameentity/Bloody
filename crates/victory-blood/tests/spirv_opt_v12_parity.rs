//! Parity tests and pinned `--release` benchmark harness for `spirv_opt_v12` (W13-07).

use victory_blood::spirv_opt_v12 as v12;

fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn ref_alias_flatten(alias: &mut [u32]) -> usize {
    let b = alias.len();
    let mut changed = 0;
    for idx in 0..b {
        let first = alias[idx];
        if first != 0 && first as usize != idx {
            let mut cur = first;
            let mut steps = 0;
            while (cur as usize) < b && steps < b {
                let nxt = alias[cur as usize];
                if nxt == 0 || nxt == cur { break; }
                cur = nxt;
                steps += 1;
            }
            if cur != first {
                alias[idx] = cur;
                changed += 1;
            }
        }
    }
    changed
}

fn ref_chase(alias: &mut [u32], id: u32) -> u32 {
    let start = id;
    let mut cur = id;
    let mut steps = 0;
    while (cur as usize) < alias.len() && steps < alias.len() {
        let nxt = alias[cur as usize];
        if nxt == 0 || nxt == cur { break; }
        cur = nxt;
        steps += 1;
    }
    if start != cur && (start as usize) < alias.len() {
        alias[start as usize] = cur;
    }
    cur
}

fn ref_id_remap_stream(words: &mut [u32], alias: &mut [u32]) -> usize {
    let mut changed = 0;
    for w in words.iter_mut() {
        let old = *w;
        if (old as usize) < alias.len() {
            let nxt = alias[old as usize];
            if nxt != 0 && nxt != old {
                let fin = ref_chase(alias, old);
                if fin != old {
                    *w = fin;
                    changed += 1;
                }
            }
        }
    }
    changed
}

fn ref_visit_kind(kind: u8, ops_len: usize, mut f: impl FnMut(usize)) {
    match kind {
        v12::OPK_NO_IDS => {}
        v12::OPK_ALL_FROM_0 => (0..ops_len).for_each(f),
        v12::OPK_ALL_FROM_2 => (2..ops_len).for_each(f),
        v12::OPK_RANGE_0_1 => if ops_len > 0 { f(0); },
        v12::OPK_RANGE_0_2 => (0..ops_len.min(2)).for_each(f),
        v12::OPK_RANGE_0_3 => (0..ops_len.min(3)).for_each(f),
        v12::OPK_RANGE_2_3 => if ops_len > 2 { f(2); },
        v12::OPK_RANGE_2_4 => (2..ops_len.min(4)).for_each(f),
        v12::OPK_GROUP_OR_EXT => { if ops_len > 2 { f(2); } (4..ops_len).for_each(f); }
        v12::OPK_FN_OR_VAR => if ops_len > 3 { f(3); },
        v12::OPK_LOAD => if ops_len > 2 { f(2); },
        v12::OPK_STORE => if ops_len >= 2 { f(0); f(1); },
        v12::OPK_IMG_2_4 => { (2..ops_len.min(4)).for_each(&mut f); (5..ops_len).for_each(f); }
        v12::OPK_IMG_2_5 => { (2..ops_len.min(5)).for_each(&mut f); (6..ops_len).for_each(f); }
        v12::OPK_IMG_0_3 => { (0..ops_len.min(3)).for_each(&mut f); (4..ops_len).for_each(f); }
        _ => {}
    }
}

fn ref_dce_seed_zero(use_count: &[u32], def_inst: &[u32], dead: &[u8], pure_flag: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    for id in 0..use_count.len().min(def_inst.len()) {
        if use_count[id] == 0 {
            let d = def_inst[id];
            if d != u32::MAX && (d as usize) < dead.len() && dead[d as usize] == 0 && pure_flag[d as usize] != 0 {
                out.push(d);
            }
        }
    }
    out
}

fn ref_count_fn_blocks(func_buf: &[u32], inst_off: &[u32], inst_op: &[u16], bound: usize) -> (usize, Vec<u32>) {
    let mut fb = vec![0u32; bound];
    let mut cur_fn = 0usize;
    let mut total = 0usize;
    for i in 0..inst_op.len() {
        match inst_op[i] {
            54 => cur_fn = func_buf.get(inst_off[i] as usize + 2).copied().unwrap_or(0) as usize,
            56 => cur_fn = 0,
            248 => {
                if cur_fn < bound { fb[cur_fn] += 1; }
                total += 1;
            }
            _ => {}
        }
    }
    (total, fb)
}

fn ref_filter_section_ids(src: &[u32], deleted: &[u8], op_a: u32, op_b: u32) -> (bool, Vec<u32>) {
    let mut out = Vec::new();
    let mut changed = false;
    let mut at = 0usize;
    while at < src.len() {
        let head = src[at];
        let wc = (head >> 16) as usize;
        let op = head & 0xffff;
        let drop = (op == op_a || op == op_b)
            && wc >= 2
            && deleted.get(src[at + 1] as usize).copied().unwrap_or(0) != 0;
        if drop { changed = true; } else { out.extend_from_slice(&src[at..at + wc]); }
        at += wc;
    }
    (changed, out)
}

type SynthStream = (Vec<u32>, Vec<u32>, Vec<u16>, Vec<u16>, Vec<u8>, Vec<u8>, Vec<u8>);

fn build_synthetic_stream(n_insts: usize, bound: u32, seed: u64) -> SynthStream {
    let mut rng = seed;
    let mut lut = vec![v12::OPK_NO_IDS; 300];
    let mut has_res = vec![0u8; 300];
    let spec: &[(usize, u8, u8, usize)] = &[
        (128, v12::OPK_ALL_FROM_2, 1, 5), (129, v12::OPK_ALL_FROM_2, 1, 5),
        (12, v12::OPK_GROUP_OR_EXT, 1, 6), (61, v12::OPK_LOAD, 1, 4),
        (62, v12::OPK_STORE, 0, 3), (81, v12::OPK_RANGE_2_3, 1, 5),
        (79, v12::OPK_RANGE_2_4, 1, 6), (249, v12::OPK_ALL_FROM_0, 0, 2),
        (250, v12::OPK_RANGE_0_3, 0, 4), (247, v12::OPK_RANGE_0_2, 0, 3),
        (246, v12::OPK_RANGE_0_1, 0, 2), (59, v12::OPK_FN_OR_VAR, 1, 5),
        (87, v12::OPK_IMG_2_4, 1, 7), (90, v12::OPK_IMG_2_5, 1, 8),
        (99, v12::OPK_IMG_0_3, 0, 6), (248, v12::OPK_NO_IDS, 0, 2),
        (54, v12::OPK_FN_OR_VAR, 1, 5), (56, v12::OPK_NO_IDS, 0, 1),
        (251, v12::OPK_SPECIAL, 0, 6),
    ];
    for &(op, k, hr, _) in spec { lut[op] = k; has_res[op] = hr; }
    let (mut buf, mut off, mut words, mut ops, mut dead) = (
        Vec::with_capacity(n_insts * 5), Vec::with_capacity(n_insts),
        Vec::with_capacity(n_insts), Vec::with_capacity(n_insts), Vec::with_capacity(n_insts),
    );
    for i in 0..n_insts {
        let pick = match (i % 64, i % 16) {
            (0, _) => 16, (1, _) => 15, (63, _) => 17, (_, 0) => 15,
            _ => (xorshift64(&mut rng) as usize) % spec.len(),
        };
        let (op, kind, _, wc) = spec[pick];
        off.push(buf.len() as u32); words.push(wc as u16); ops.push(op as u16);
        buf.push(((wc as u32) << 16) | (op as u32));
        for k in 0..(wc - 1) {
            let mut val = ((xorshift64(&mut rng) as u32) % bound.max(1)) + 1;
            if kind == v12::OPK_LOAD && k == 3 {
                val = match xorshift64(&mut rng) % 8 { 0 => 1, 1 => 8, 2 => 16, _ => 0 };
            } else if kind == v12::OPK_STORE && k == 2 {
                val = match xorshift64(&mut rng) % 8 { 0 => 1, 1 => 16, _ => 2 };
            }
            buf.push(val);
        }
        dead.push(u8::from((xorshift64(&mut rng) & 3) == 0));
    }
    (buf, off, words, ops, lut, has_res, dead)
}

#[test]
fn env_parse_and_anchor() {
    assert!(v12::parse_enabled(None));
    assert!(v12::parse_enabled(Some("1")));
    assert!(v12::parse_enabled(Some("true")));
    assert!(!v12::parse_enabled(Some("0")));
    assert!(!v12::parse_enabled(Some("off")));
    assert!(!v12::parse_enabled(Some("FALSE")));
    assert_ne!(v12::anchor(), 0);
}

#[test]
fn alias_flatten_and_id_remap_stream_parity() {
    if !v12::supported() { return; }
    for &len in &[0usize, 1, 7, 8, 9, 15, 16, 33, 257, 4099] {
        let mut rng = 0x1234_5678_9abc_def0 ^ len as u64;
        let mut a = vec![0u32; len];
        for slot in a.iter_mut().take(len).skip(1) {
            if xorshift64(&mut rng) & 3 == 0 {
                *slot = ((xorshift64(&mut rng) as usize) % len) as u32;
            }
        }
        let mut b = a.clone();
        assert_eq!(v12::alias_flatten(&mut a), Some(ref_alias_flatten(&mut b)));
        assert_eq!(a, b);
        let mut ws: Vec<u32> = (0..len.max(1) * 2)
            .map(|_| (xorshift64(&mut rng) as u32) % (len as u32 + 5)).collect();
        let mut wr = ws.clone();
        let mut ar = b.clone();
        assert_eq!(v12::id_remap_stream(&mut ws, &mut b), Some(ref_id_remap_stream(&mut wr, &mut ar)));
        assert_eq!(ws, wr);
        assert_eq!(b, ar);
    }
    let mut cyc = vec![0, 2, 3, 1];
    assert!(v12::alias_flatten(&mut cyc).is_some());
}

#[test]
fn id_remap_count_defs_and_simple_vars_parity() {
    if !v12::supported() { return; }
    let bound = 512usize;
    let (buf0, off, words, ops, lut, has_res, dead) = build_synthetic_stream(1200, bound as u32 - 1, 0xfeed_face_cafe_babe);
    let mut rng = 0xdead_beef_1234_5678u64;
    let mut alias = vec![0u32; bound];
    for slot in alias.iter_mut().take(bound).skip(1) {
        if xorshift64(&mut rng).is_multiple_of(5) {
            *slot = ((xorshift64(&mut rng) as usize) % (bound - 1) + 1) as u32;
        }
    }

    let (mut buf_b, mut buf_r) = (buf0.clone(), buf0.clone());
    let (mut alias_b, mut alias_r) = (alias.clone(), alias.clone());
    let mut sp = vec![0u32; off.len()];
    let n_sp = v12::id_remap_insts(&mut buf_b, &off, &words, &ops, &lut, &dead, &mut alias_b, &mut sp).unwrap();
    let mut ref_sp = Vec::new();
    for i in 0..off.len() {
        if dead[i] != 0 { continue; }
        let kind = lut[ops[i] as usize];
        let base = off[i] as usize + 1;
        let olen = words[i] as usize - 1;
        if kind == v12::OPK_SPECIAL
            || (kind == v12::OPK_LOAD && olen > 3 && (buf_r[base + 3] & 0x18) != 0)
            || (kind == v12::OPK_STORE && olen > 2 && (buf_r[base + 2] & 0x18) != 0)
        {
            ref_sp.push(i as u32);
            continue;
        }
        ref_visit_kind(kind, olen, |k| {
            let old = buf_r[base + k];
            if (old as usize) < alias_r.len() && alias_r[old as usize] != 0 {
                buf_r[base + k] = ref_chase(&mut alias_r, old);
            }
        });
    }
    assert_eq!(&sp[..n_sp], ref_sp.as_slice());
    assert_eq!(buf_b, buf_r);

    let (mut di_b, mut uc_b, mut lc_b) = (vec![u32::MAX; bound], vec![0u32; bound], vec![0u32; bound]);
    let (mut di_r, mut uc_r, mut lc_r) = (vec![u32::MAX; bound], vec![0u32; bound], vec![0u32; bound]);
    let n_sp2 = v12::count_defs_uses_insts(
        &buf0, &off, &words, &ops, &lut, &has_res, &dead, &mut di_b, &mut uc_b, &mut lc_b, &mut sp,
    ).unwrap();
    let mut ref_sp2 = Vec::new();
    for i in 0..off.len() {
        if dead[i] != 0 { continue; }
        let op = ops[i] as usize;
        let kind = lut[op];
        let base = off[i] as usize + 1;
        let olen = words[i] as usize - 1;
        if kind == v12::OPK_SPECIAL
            || (kind == v12::OPK_LOAD && olen > 3 && (buf0[base + 3] & 0x18) != 0)
            || (kind == v12::OPK_STORE && olen > 2 && (buf0[base + 2] & 0x18) != 0)
        {
            ref_sp2.push(i as u32);
            continue;
        }
        if has_res[op] != 0 && olen >= 2 && (buf0[base + 1] as usize) < bound {
            di_r[buf0[base + 1] as usize] = i as u32;
        }
        if kind == v12::OPK_LOAD && olen >= 3 && (buf0[base + 2] as usize) < bound {
            lc_r[buf0[base + 2] as usize] += 1;
        }
        ref_visit_kind(kind, olen, |k| {
            let id = buf0[base + k] as usize;
            if id < bound { uc_r[id] += 1; }
        });
    }
    assert_eq!(&sp[..n_sp2], ref_sp2.as_slice());
    assert_eq!(di_b, di_r);
    assert_eq!(uc_b, uc_r);
    assert_eq!(lc_b, lc_r);

    let (mut sv_b, mut sv_r) = (vec![1u8; bound], vec![1u8; bound]);
    let n_sp3 = v12::mark_simple_vars(&buf0, &off, &words, &ops, &lut, &mut sv_b, &mut sp).unwrap();
    let mut ref_sp3 = Vec::new();
    for i in 0..off.len() {
        let kind = lut[ops[i] as usize];
        let base = off[i] as usize + 1;
        let olen = words[i] as usize - 1;
        if kind == v12::OPK_LOAD {
            if olen > 3 && (buf0[base + 3] & 0x19) != 0 { ref_sp3.push(i as u32); }
        } else if kind == v12::OPK_STORE {
            if olen > 2 && (buf0[base + 2] & 0x19) != 0 { ref_sp3.push(i as u32); }
            else if olen >= 2 && (buf0[base + 1] as usize) < bound { sv_r[buf0[base + 1] as usize] = 0; }
        } else if kind == v12::OPK_SPECIAL {
            ref_sp3.push(i as u32);
        } else {
            ref_visit_kind(kind, olen, |k| {
                let id = buf0[base + k] as usize;
                if id < bound { sv_r[id] = 0; }
            });
        }
    }
    assert_eq!(&sp[..n_sp3], ref_sp3.as_slice());
    assert_eq!(sv_b, sv_r);
}

#[test]
fn dce_seed_sad_blocks_classify_filter_pack_diff_parity() {
    if !v12::supported() { return; }
    let mut rng = 0x51a7_c0de_f00d_babeu64;
    for &b in &[0usize, 1, 7, 8, 9, 31, 33, 513] {
        let uc: Vec<u32> = (0..b).map(|_| if xorshift64(&mut rng) & 3 == 0 { 0 } else { 1 + (xorshift64(&mut rng) as u32 & 7) }).collect();
        let di: Vec<u32> = (0..b).map(|i| if xorshift64(&mut rng) & 3 == 0 { u32::MAX } else { i as u32 }).collect();
        let dead: Vec<u8> = (0..b).map(|_| u8::from((xorshift64(&mut rng) & 3) == 0)).collect();
        let pure: Vec<u8> = (0..b).map(|_| u8::from((xorshift64(&mut rng) & 1) == 0)).collect();
        let mut out = vec![0u32; b];
        let n = v12::dce_seed_zero(&uc, &di, &dead, &pure, &mut out).unwrap();
        assert_eq!(&out[..n], ref_dce_seed_zero(&uc, &di, &dead, &pure).as_slice());
    }
    for &n in &[0usize, 1, 15, 31, 32, 33, 63, 64, 65, 1029] {
        let flags: Vec<u8> = (0..n).map(|_| (xorshift64(&mut rng) % 4) as u8).collect();
        assert_eq!(v12::count_dead_sad(&flags), Some(flags.iter().filter(|&&x| x != 0).count()));
        let a: Vec<u8> = (0..n).map(|_| xorshift64(&mut rng) as u8).collect();
        let b: Vec<u8> = (0..n).map(|i| if xorshift64(&mut rng) & 3 == 0 { xorshift64(&mut rng) as u8 } else { a[i] }).collect();
        let want_sad: u64 = a.iter().zip(&b).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
        assert_eq!(v12::diff_bytes_sad(&a, &b), Some(want_sad));
        assert_eq!(v12::diff_bytes_sad(&a, &a), Some(0));
    }
    let (buf, off, _, ops, _, _, _) = build_synthetic_stream(777, 250, 0x9988_7766_5544_3322);
    let mut fb_b = vec![0u32; 256];
    let tot_b = v12::count_fn_blocks(&buf, &off, &ops, &mut fb_b).unwrap();
    let (tot_r, fb_r) = ref_count_fn_blocks(&buf, &off, &ops, 256);
    assert_eq!(tot_b, tot_r);
    assert_eq!(fb_b, fb_r);

    let lut_lo: [u8; 16] = std::array::from_fn(|i| ((i * 7 + 3) & 0x0f) as u8);
    let lut_hi: [u8; 16] = std::array::from_fn(|i| (((i * 5 + 1) & 0x0f) << 4) as u8);
    for &n in &[0usize, 1, 31, 32, 33, 259] {
        let lo: Vec<u8> = (0..n).map(|_| xorshift64(&mut rng) as u8).collect();
        let hi: Vec<u8> = (0..n).map(|_| u8::from(xorshift64(&mut rng).is_multiple_of(5))).collect();
        let mut out = vec![0u8; n];
        let ext = v12::classify_opcodes_p16(&lo, &hi, &lut_lo, &lut_hi, 0xee, &mut out).unwrap();
        let mut want_ext = 0;
        for i in 0..n {
            if hi[i] != 0 { assert_eq!(out[i], 0xee); want_ext += 1; }
            else { assert_eq!(out[i], lut_lo[(lo[i] & 0x0f) as usize] | lut_hi[(lo[i] >> 4) as usize]); }
        }
        assert_eq!(ext, want_ext);
    }

    let mut sec = Vec::new();
    let mut deleted = vec![0u8; 128];
    for i in (0..128).step_by(7) { deleted[i] = 1; }
    for i in 0..300 {
        let op = match i % 4 { 0 => 71u32, 1 => 332u32, 2 => 5u32, _ => 17u32 };
        let wc = 2 + (i % 9);
        sec.push(((wc as u32) << 16) | op);
        sec.push(((i * 3) % 128) as u32);
        for k in 2..wc { sec.push((i * 10 + k) as u32); }
    }
    let mut out_sec = vec![0u32; sec.len()];
    let (chg, want_sec) = ref_filter_section_ids(&sec, &deleted, 71, 332);
    assert!(chg);
    assert_eq!(v12::filter_section_ids(&sec, &deleted, 71, 332, &mut out_sec), v12::FilterOutcome::Compacted(want_sec.len()));
    assert_eq!(&out_sec[..want_sec.len()], want_sec.as_slice());
    let none_del = vec![0u8; 128];
    assert_eq!(v12::filter_section_ids(&sec, &none_del, 71, 332, &mut out_sec), v12::FilterOutcome::Unchanged);

    let src: Vec<i16> = (0..69).map(|i| (i as i16 * 9) - 40).collect();
    let mut dst = vec![0u8; src.len()];
    assert_eq!(v12::pack_wc_u8_sat(&src, &mut dst), Some(src.len()));
    let clamp = |x: i16| x.clamp(0, 255) as u8;
    for g in 0..2 {
        let b = g * 32;
        for k in 0..8 {
            assert_eq!(dst[b + k], clamp(src[b + k]));
            assert_eq!(dst[b + 8 + k], clamp(src[b + 16 + k]));
            assert_eq!(dst[b + 16 + k], clamp(src[b + 8 + k]));
            assert_eq!(dst[b + 24 + k], clamp(src[b + 24 + k]));
        }
    }
    for i in 64..69 { assert_eq!(dst[i], clamp(src[i])); }
}

#[test]
#[ignore]
fn bench_v12_vs_rust() {
    use std::hint::black_box;
    use std::time::Instant;
    let bound = 65_536usize;
    let n_insts = 120_000usize;
    let (buf0, off, words, ops, lut, has_res, dead) = build_synthetic_stream(n_insts, bound as u32 - 1, 0xabcd_ef01_2345_6789);
    let mut rng = 0x1111_2222_3333_4444u64;
    let mut alias0 = vec![0u32; bound];
    for slot in alias0.iter_mut().take(bound).skip(1) {
        if xorshift64(&mut rng).is_multiple_of(16) {
            *slot = ((xorshift64(&mut rng) as usize) % (bound - 1) + 1) as u32;
        }
    }
    let iters = 50;
    fn bench(name: &str, iters: usize, mut f_rust: impl FnMut(), mut f_blood: impl FnMut()) {
        for _ in 0..3 { f_rust(); f_blood(); }
        let t0 = Instant::now();
        for _ in 0..iters { f_rust(); }
        let dr = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters { f_blood(); }
        let db = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("{name:28} rust={dr:9.2} us  blood={db:9.2} us  speedup={:.2}x", dr / db);
    }

    let (mut a_r, mut a_b) = (alias0.clone(), alias0.clone());
    bench("alias_flatten(65K)", iters, || { a_r.copy_from_slice(&alias0); black_box(ref_alias_flatten(&mut a_r)); }, || { a_b.copy_from_slice(&alias0); black_box(v12::alias_flatten(&mut a_b)); });

    let uc: Vec<u32> = (0..bound).map(|i| if i % 8 == 0 { 0 } else { 2 }).collect();
    let dead_b = vec![0u8; n_insts];
    let pure_b: Vec<u8> = (0..n_insts).map(|i| u8::from(i & 1 == 0)).collect();
    let di_u32: Vec<u32> = (0..bound).map(|i| if i % 3 != 0 { (i % n_insts) as u32 } else { u32::MAX }).collect();
    let mut out_w = vec![0u32; bound];
    bench("dce_seed_zero(65K)", iters, || { black_box(ref_dce_seed_zero(&uc, &di_u32, &dead_b, &pure_b)); }, || { black_box(v12::dce_seed_zero(&uc, &di_u32, &dead_b, &pure_b, &mut out_w)); });

    let mut fb_b = vec![0u32; bound];
    bench("count_fn_blocks(120K)", iters, || { black_box(ref_count_fn_blocks(&buf0, &off, &ops, bound)); }, || { fb_b.fill(0); black_box(v12::count_fn_blocks(&buf0, &off, &ops, &mut fb_b)); });

    let flags: Vec<u8> = (0..n_insts).map(|i| u8::from(i & 7 == 0)).collect();
    bench("count_dead_sad(120K)", iters, || { black_box(flags.iter().filter(|&&x| x != 0).count()); }, || { black_box(v12::count_dead_sad(&flags)); });

    let (mut buf_r, mut buf_b) = (buf0.clone(), buf0.clone());
    let mut sp = vec![0u32; n_insts];
    bench("id_remap_insts(120K)", iters, || {
        let mut al = alias0.clone();
        for i in 0..n_insts {
            if dead[i] != 0 { continue; }
            let kind = lut[ops[i] as usize];
            let base = off[i] as usize + 1;
            let olen = words[i] as usize - 1;
            if kind == v12::OPK_SPECIAL || (kind == v12::OPK_LOAD && olen > 3 && (buf_r[base + 3] & 0x18) != 0) || (kind == v12::OPK_STORE && olen > 2 && (buf_r[base + 2] & 0x18) != 0) { continue; }
            ref_visit_kind(kind, olen, |k| { let o = buf_r[base + k]; if (o as usize) < al.len() && al[o as usize] != 0 { buf_r[base + k] = ref_chase(&mut al, o); } });
        }
        black_box(&buf_r[0]);
    }, || {
        let mut al = alias0.clone();
        black_box(v12::id_remap_insts(&mut buf_b, &off, &words, &ops, &lut, &dead, &mut al, &mut sp));
    });

    let (mut di2_r, mut uc2_r, mut lc2_r) = (vec![u32::MAX; bound], vec![0u32; bound], vec![0u32; bound]);
    let (mut di2_b, mut uc2_b, mut lc2_b) = (vec![u32::MAX; bound], vec![0u32; bound], vec![0u32; bound]);
    bench("count_defs_uses(120K)", iters, || {
        di2_r.fill(u32::MAX); uc2_r.fill(0); lc2_r.fill(0);
        for i in 0..n_insts {
            if dead[i] != 0 { continue; }
            let op = ops[i] as usize;
            let kind = lut[op];
            let base = off[i] as usize + 1;
            let olen = words[i] as usize - 1;
            if kind == v12::OPK_SPECIAL || (kind == v12::OPK_LOAD && olen > 3 && (buf0[base + 3] & 0x18) != 0) || (kind == v12::OPK_STORE && olen > 2 && (buf0[base + 2] & 0x18) != 0) { continue; }
            if has_res[op] != 0 && olen >= 2 && (buf0[base + 1] as usize) < bound { di2_r[buf0[base + 1] as usize] = i as u32; }
            if kind == v12::OPK_LOAD && olen >= 3 && (buf0[base + 2] as usize) < bound { lc2_r[buf0[base + 2] as usize] += 1; }
            ref_visit_kind(kind, olen, |k| { let id = buf0[base + k] as usize; if id < bound { uc2_r[id] += 1; } });
        }
        black_box(uc2_r[0]);
    }, || {
        di2_b.fill(u32::MAX); uc2_b.fill(0); lc2_b.fill(0);
        black_box(v12::count_defs_uses_insts(&buf0, &off, &words, &ops, &lut, &has_res, &dead, &mut di2_b, &mut uc2_b, &mut lc2_b, &mut sp));
    });

    let (mut sv_r, mut sv_b) = (vec![1u8; bound], vec![1u8; bound]);
    bench("mark_simple_vars(120K)", iters, || {
        sv_r.fill(1);
        for i in 0..n_insts {
            let kind = lut[ops[i] as usize];
            let base = off[i] as usize + 1;
            let olen = words[i] as usize - 1;
            if kind == v12::OPK_LOAD || kind == v12::OPK_SPECIAL { continue; }
            if kind == v12::OPK_STORE {
                if olen >= 2 && (buf0[base + 1] as usize) < bound { sv_r[buf0[base + 1] as usize] = 0; }
                continue;
            }
            ref_visit_kind(kind, olen, |k| { let id = buf0[base + k] as usize; if id < bound { sv_r[id] = 0; } });
        }
        black_box(sv_r[0]);
    }, || {
        sv_b.fill(1);
        black_box(v12::mark_simple_vars(&buf0, &off, &words, &ops, &lut, &mut sv_b, &mut sp));
    });

    let mut sec = Vec::new();
    let mut del = vec![0u8; bound];
    for i in (0..bound).step_by(17) { del[i] = 1; }
    for i in 0..32_000 {
        let op = match i % 3 { 0 => 71u32, 1 => 332u32, _ => 5u32 };
        sec.push((4u32 << 16) | op); sec.push((i % bound) as u32); sec.push(i as u32); sec.push(i as u32 + 1);
    }
    let mut out_s = vec![0u32; sec.len()];
    bench("filter_section(128Kw)", iters, || { black_box(ref_filter_section_ids(&sec, &del, 71, 332)); }, || { black_box(v12::filter_section_ids(&sec, &del, 71, 332, &mut out_s)); });

    let ba: Vec<u8> = (0..n_insts).map(|i| i as u8).collect();
    let mut bb = ba.clone();
    bb[n_insts / 2] ^= 7;
    bench("diff_bytes_sad(120KB)", iters, || { black_box(ba.iter().zip(&bb).map(|(&x, &y)| x.abs_diff(y) as u64).sum::<u64>()); }, || { black_box(v12::diff_bytes_sad(&ba, &bb)); });

    let mut ws_r: Vec<u32> = (0..120_000).map(|i| (i * 7) as u32 % (bound as u32 + 8)).collect();
    let mut ws_b = ws_r.clone();
    bench("id_remap_stream(120K)", iters, || { let mut al = alias0.clone(); black_box(ref_id_remap_stream(&mut ws_r, &mut al)); }, || { let mut al = alias0.clone(); black_box(v12::id_remap_stream(&mut ws_b, &mut al)); });

    let lo: Vec<u8> = (0..n_insts).map(|i| i as u8).collect();
    let hi: Vec<u8> = (0..n_insts).map(|i| u8::from(i % 13 == 0)).collect();
    let (lut_lo, lut_hi): ([u8; 16], [u8; 16]) = (std::array::from_fn(|i| i as u8), std::array::from_fn(|i| (i << 4) as u8));
    let (mut cls_r, mut cls_b) = (vec![0u8; n_insts], vec![0u8; n_insts]);
    bench("classify_opcodes_p16(120K)", iters, || {
        for i in 0..n_insts { cls_r[i] = if hi[i] != 0 { 0xee } else { lut_lo[(lo[i] & 15) as usize] | lut_hi[(lo[i] >> 4) as usize] }; }
        black_box(cls_r[0]);
    }, || { black_box(v12::classify_opcodes_p16(&lo, &hi, &lut_lo, &lut_hi, 0xee, &mut cls_b)); });

    let s16: Vec<i16> = (0..n_insts).map(|i| (i as i16).wrapping_mul(3) - 100).collect();
    let (mut d8_r, mut d8_b) = (vec![0u8; n_insts], vec![0u8; n_insts]);
    bench("pack_wc_u8_sat(120K)", iters, || {
        for i in 0..n_insts { d8_r[i] = s16[i].clamp(0, 255) as u8; }
        black_box(d8_r[0]);
    }, || { black_box(v12::pack_wc_u8_sat(&s16, &mut d8_b)); });
}
