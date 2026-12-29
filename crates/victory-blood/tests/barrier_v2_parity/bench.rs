use super::*;

fn ref_stage_covers(sup: u64, sub: u64) -> bool {
    sup & sub == sub || matches!((ref_expand_stages(sup), ref_expand_stages(sub)), (Some(a), Some(b)) if a & b == b)
}

fn ref_access_covers(sup: u64, sub: u64) -> bool {
    sup & sub == sub || matches!((ref_expand_access(sup), ref_expand_access(sub)), (Some(a), Some(b)) if a & b == b)
}

fn ref_earlier_stage(s: u64) -> u64 {
    let order = [PS_DRAW_INDIRECT, PS_INDEX_INPUT, PS_VERTEX_ATTR_INPUT, PS_VERTEX_SHADER, PS_EARLY_FRAG_TESTS, PS_FRAGMENT_SHADER, PS_LATE_FRAG_TESTS, PS_COLOR_OUT];
    let mut o = s;
    if let Some(last) = order.iter().rposition(|&b| s & b == b) {
        for &b in &order[..last] { o |= b; }
    }
    if s & PS_COMPUTE_SHADER != 0 { o |= PS_DRAW_INDIRECT; }
    o
}

fn ref_later_stage(s: u64) -> u64 {
    let order = [PS_DRAW_INDIRECT, PS_INDEX_INPUT, PS_VERTEX_ATTR_INPUT, PS_VERTEX_SHADER, PS_EARLY_FRAG_TESTS, PS_FRAGMENT_SHADER, PS_LATE_FRAG_TESTS, PS_COLOR_OUT];
    let mut o = s;
    if let Some(first) = order.iter().position(|&b| s & b == b) {
        for &b in &order[first + 1..] { o |= b; }
    }
    if s & PS_DRAW_INDIRECT != 0 { o |= PS_COMPUTE_SHADER; }
    o
}

#[allow(clippy::too_many_arguments)]
fn ref_dedup_mixed(
    img: &[u64], k0: &[u64], k1: &[u64], k2: &[u64], lqf: &[u64],
    ss: &[u64], ds: &[u64], sa: &mut [u64], da: &mut [u64], plain: &[u8],
) -> u64 {
    let n = img.len();
    let mut alive = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    for i in 0..n {
        if plain[i] != 0 && sa[i] == 0 && da[i] == 0 && (ss[i] == 0 || ds[i] == 0) {
            alive &= !(1u64 << i);
        }
    }
    for i in 0..n {
        if plain[i] == 0 || alive & (1u64 << i) == 0 { continue; }
        for j in (i + 1)..n {
            if plain[j] != 0 && alive & (1u64 << j) != 0
                && img[i] == img[j] && k0[i] == k0[j] && k1[i] == k1[j] && k2[i] == k2[j] && lqf[i] == lqf[j]
                && ss[i] == ss[j] && ds[i] == ds[j]
            {
                sa[i] |= sa[j]; da[i] |= da[j]; alive &= !(1u64 << j);
            }
        }
    }
    for k in 0..n {
        if plain[k] == 0 || alive & (1u64 << k) == 0 { continue; }
        let exec = sa[k] == 0 && da[k] == 0;
        let hit = (0..n).any(|j| {
            j != k && plain[j] != 0 && alive & (1u64 << j) != 0
                && img[j] == img[k] && k0[j] == k0[k] && k1[j] == k1[k] && k2[j] == k2[k] && lqf[j] == lqf[k]
                && if exec {
                    matches!((ref_expand_stages(ss[j]), ref_expand_stages(ds[j]), ref_expand_stages(ss[k]), ref_expand_stages(ds[k])),
                        (Some(a), Some(b), Some(c), Some(d)) if ref_earlier_stage(a) & c == c && ref_later_stage(b) & d == d)
                } else {
                    ref_stage_covers(ss[j], ss[k]) && ref_stage_covers(ds[j], ds[k])
                        && ref_access_covers(sa[j], sa[k]) && ref_access_covers(da[j], da[k])
                }
        });
        if hit { alive &= !(1u64 << k); }
    }
    alive
}

#[test]
fn bv2_dedup_images_mixed_parity() {
    let stages = [0, PS_COMPUTE_SHADER, PS_FRAGMENT_SHADER, PS_COLOR_OUT, PS_ALL_GRAPHICS, PS_ALL_COMMANDS, PS_ALL_TRANSFER];
    let accesses = [0, AC_SHADER_READ, AC_SHADER_WRITE, AC_SHADER_SAMPLED_READ, AC_SHADER_STORAGE_WRITE, AC_COLOR_WRITE, AC_MEMORY_READ | AC_MEMORY_WRITE];
    let mut rng = Rng(0xc0de_1234_babe_0042);
    for case in 0..500usize {
        let n = if case < 64 { case + 1 } else { ((rng.next() % 64) + 1) as usize };
        let img: Vec<u64> = (0..n).map(|_| 100 + (rng.next() % 4)).collect();
        let k0: Vec<u64> = (0..n).map(|_| rng.next() % 2).collect();
        let k1: Vec<u64> = (0..n).map(|_| rng.next() % 2).collect();
        let k2: Vec<u64> = (0..n).map(|_| rng.next() % 2).collect();
        let lqf: Vec<u64> = (0..n).map(|_| rng.next() % 3).collect();
        let ss: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let ds: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let sa0: Vec<u64> = (0..n).map(|_| accesses[(rng.next() as usize) % accesses.len()]).collect();
        let da0: Vec<u64> = (0..n).map(|_| accesses[(rng.next() as usize) % accesses.len()]).collect();
        let plain: Vec<u8> = (0..n).map(|_| u8::from(!rng.next().is_multiple_of(5))).collect();
        let (mut sa_b, mut da_b) = (sa0.clone(), da0.clone());
        let (mut sa_r, mut da_r) = (sa0.clone(), da0.clone());
        let kb = bv2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa_b, &mut da_b, &plain, n).unwrap();
        let kr = ref_dedup_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa_r, &mut da_r, &plain);
        assert_eq!(kb, kr, "case={case} n={n}");
        for i in 0..n {
            if kb & (1u64 << i) != 0 {
                assert_eq!((sa_b[i], da_b[i]), (sa_r[i], da_r[i]), "case={case} i={i}");
            }
        }
    }
}

fn matched_intersect_aos(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (na, nb) = (a.len(), b.len());
    if na == 0 || nb == 0 { return false; }
    let a_max = a[na - 1].0.saturating_add(a[na - 1].1);
    let b_max = b[nb - 1].0.saturating_add(b[nb - 1].1);
    if a[0].0 >= b_max || b[0].0 >= a_max { return false; }
    let (mut i, mut j) = (0usize, 0usize);
    while i < na && j < nb {
        let (as_, al) = a[i];
        let (bs, bl) = b[j];
        let ae = as_.saturating_add(al);
        let be = bs.saturating_add(bl);
        if al != 0 && bl != 0 && as_ < be && bs < ae { return true; }
        let adv = usize::from(ae <= be);
        i += adv;
        j += 1 - adv;
    }
    false
}

fn orig_intersect_aos(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (as_, al) = a[i];
        let (bs, bl) = b[j];
        let ae = as_.saturating_add(al);
        let be = bs.saturating_add(bl);
        if al > 0 && bl > 0 && as_ < be && bs < ae { return true; }
        if ae <= be { i += 1; } else { j += 1; }
    }
    false
}

fn matched_cover_aos(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    let mut i = 0usize;
    for &(bs, bl) in sub {
        if bl == 0 { continue; }
        let be = bs.saturating_add(bl);
        while i < sup.len() && sup[i].0.saturating_add(sup[i].1) <= bs { i += 1; }
        if i >= sup.len() || sup[i].0 > bs || sup[i].0.saturating_add(sup[i].1) < be { return false; }
    }
    true
}

fn matched_merge_aos(a: &[(u64, u64)], b: &[(u64, u64)], out: &mut [(u64, u64)]) -> Option<usize> {
    let (mut ia, mut ib, mut n) = (0usize, 0usize, 0usize);
    let (mut have, mut cs, mut ce) = (false, 0u64, 0u64);
    while ia < a.len() || ib < b.len() {
        let take_a = if ia < a.len() && ib < b.len() { a[ia].0 <= b[ib].0 } else { ia < a.len() };
        let (ns, nl) = if take_a { let r = a[ia]; ia += 1; r } else { let r = b[ib]; ib += 1; r };
        if nl == 0 { continue; }
        let ne = ns.saturating_add(nl);
        if !have { cs = ns; ce = ne; have = true; }
        else if ns <= ce { ce = ce.max(ne); }
        else {
            if n >= out.len() { return None; }
            out[n] = (cs, ce - cs); n += 1; cs = ns; ce = ne;
        }
    }
    if have {
        if n >= out.len() { return None; }
        out[n] = (cs, ce - cs); n += 1;
    }
    Some(n)
}

fn orig_disjoint_images(prev: &[u64], next: &[u64]) -> bool {
    for &b in next {
        if prev.contains(&b) { return false; }
    }
    true
}

#[inline(never)]
fn orig_lower_one(src: u64, dst: u64, sa_in: u64, da_in: u64, exact_gfx: bool) -> (u64, u64, u64) {
    ref_lower(src, dst, sa_in, da_in, exact_gfx).unwrap_or((bv2::DEP_NONE, 0, 0))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn matched_lower_batch(ss: &[u64], ds: &[u64], sa: &[u64], da: &[u64], exact_gfx: bool, op: &mut [u64], ov: &mut [u64], om: &mut [u64]) {
    let bm = |nz: u64, mask: u64| -> u64 { let b = (nz | nz.wrapping_neg()) >> 63; b.wrapping_neg() & mask };
    let exp_s = |s: u64| -> u64 {
        if s & !EVERYTHING != 0 { return u64::MAX; }
        s | bm(s & PS_ALL_COMMANDS, EVERYTHING)
            | bm(s & PS_ALL_GRAPHICS, GRAPHICS_ALL)
            | bm(s & PS_VERTEX_INPUT, PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT)
            | bm(s & PS_PRE_RAST, PRE_RAST_EXP)
            | bm(s & PS_ALL_TRANSFER, TRANSFER_ALL)
    };
    let exp_a = |a: u64| -> u64 {
        if a & !MODELLED_ACCESS != 0 { return u64::MAX; }
        a | bm(a & AC_MEMORY_READ, READS_MODEL)
            | bm(a & AC_MEMORY_WRITE, WRITES_MODEL)
            | bm(a & AC_SHADER_READ, AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ)
            | bm(a & AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE)
    };
    let col_ft = |e: u64| -> (u16, u16) {
        let mask_gfx = exact_gfx && (e & GFX_EXT_BITS == 0 || e & GFX_EXT_BITS == GFX_EXT_BITS) && (e & RT_AS_BITS == 0 || e & RT_AS_BITS == RT_AS_BITS);
        let te = if mask_gfx { e & !GFX_EXT_BITS } else { e };
        let pre_m = PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_TASK_SHADER | PS_MESH_SHADER;
        let xfer_m = PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR;
        let oth_m = GFX_EXT_BITS | RT_AS_BITS;
        let full = bm(e & PS_DRAW_INDIRECT, 1 << 0) | bm(e & PS_INDEX_INPUT, 1 << 1) | bm(e & PS_VERTEX_ATTR_INPUT, 1 << 2)
            | bm(e & PS_VERTEX_SHADER, 1 << 3) | bm(e & PS_EARLY_FRAG_TESTS, 1 << 4) | bm(e & PS_FRAGMENT_SHADER, 1 << 5)
            | bm(e & PS_LATE_FRAG_TESTS, 1 << 6) | bm(e & PS_COLOR_OUT, 1 << 7) | bm(e & PS_COMPUTE_SHADER, 1 << 8)
            | if e & pre_m == pre_m { 1 << 9 } else { 0 } | if e & xfer_m == xfer_m { 1 << 10 } else { 0 } | if e & oth_m == oth_m { 1 << 11 } else { 0 };
        let touched = bm(te & PS_DRAW_INDIRECT, 1 << 0) | bm(te & PS_INDEX_INPUT, 1 << 1) | bm(te & PS_VERTEX_ATTR_INPUT, 1 << 2)
            | bm(te & PS_VERTEX_SHADER, 1 << 3) | bm(te & PS_EARLY_FRAG_TESTS, 1 << 4) | bm(te & PS_FRAGMENT_SHADER, 1 << 5)
            | bm(te & PS_LATE_FRAG_TESTS, 1 << 6) | bm(te & PS_COLOR_OUT, 1 << 7) | bm(te & PS_COMPUTE_SHADER, 1 << 8)
            | bm(te & pre_m, 1 << 9) | bm(te & xfer_m, 1 << 10) | bm(te & oth_m, 1 << 11);
        (full as u16, touched as u16)
    };
    for i in 0..ss.len() {
        let (es, ed, ea, eb) = (exp_s(ss[i]), exp_s(ds[i]), exp_a(sa[i]), exp_a(da[i]));
        if es == u64::MAX || ed == u64::MAX || ea == u64::MAX || eb == u64::MAX {
            op[i] = bv2::DEP_NONE; ov[i] = 0; om[i] = 0; continue;
        }
        let ((s, st), (d, dt)) = (col_ft(es), col_ft(ed));
        let mut writes = 0u64;
        writes |= bm(ea & AC_SHADER_STORAGE_WRITE, (s & ((1 << 3) | (1 << 9) | (1 << 5) | (1 << 8) | (1 << 11))) as u64);
        writes |= bm(ea & AC_COLOR_WRITE, (s & (1 << 7)) as u64);
        writes |= bm(ea & AC_DS_WRITE, (s & ((1 << 4) | (1 << 6))) as u64);
        writes |= bm(ea & AC_TRANSFER_WRITE, (s & (1 << 10)) as u64);
        writes |= bm(ea & AC_AS_WRITE, bm((s & (1 << 11)) as u64, 1 << 12));
        let sh4 = bm(eb & AC_UNIFORM_READ, 1) | bm(eb & AC_SHADER_SAMPLED_READ, 2) | bm(eb & AC_SHADER_STORAGE_READ, 4) | bm(eb & AC_SHADER_STORAGE_WRITE, 8);
        let ds2 = bm(eb & AC_DS_READ, 1) | bm(eb & AC_DS_WRITE, 2);
        let vis = (bm((d & (1 << 3)) as u64, sh4 | bm(eb & AC_AS_READ, 1 << 28))
            | bm((d & (1 << 9)) as u64, sh4 << 4)
            | bm((d & (1 << 5)) as u64, (sh4 << 8) | bm(eb & AC_INPUT_ATTACH_READ, 1 << 27) | bm(eb & AC_AS_READ, 1 << 29))
            | bm((d & (1 << 8)) as u64, (sh4 << 12) | bm(eb & AC_AS_READ, 1 << 30))
            | bm((d & (1 << 0)) as u64, bm(eb & AC_INDIRECT_CMD_READ, 1 << 16))
            | bm((d & (1 << 1)) as u64, bm(eb & AC_INDEX_READ, 1 << 17))
            | bm((d & (1 << 2)) as u64, bm(eb & AC_VERTEX_ATTR_READ, 1 << 18))
            | bm((d & (1 << 4)) as u64, ds2 << 19)
            | bm((d & (1 << 6)) as u64, ds2 << 21)
            | bm((d & (1 << 7)) as u64, bm(eb & AC_COLOR_READ, 1 << 23) | bm(eb & AC_COLOR_WRITE, 1 << 24))
            | bm((d & (1 << 10)) as u64, bm(eb & AC_TRANSFER_READ, 1 << 25) | bm(eb & AC_TRANSFER_WRITE, 1 << 26))
            | bm((d & (1 << 11)) as u64, (sh4 << 31) | bm(eb & AC_AS_READ, 1 << 35) | bm(eb & AC_AS_WRITE, 1 << 36) | bm(eb & AC_COND_READ, 1 << 37) | bm(eb & AC_INDIRECT_CMD_READ, 1 << 38))) << 24;
        let fuzzy = ref_later_cols(if s == st { dt & !d } else { dt });
        op[i] = bv2::pack_global_dep(ref_earlier_cols(s), ref_later_cols(d), writes as u16, s == st && d == dt);
        ov[i] = vis;
        om[i] = (s as u64) | ((d as u64) << 16) | ((fuzzy as u64) << 32);
    }
}

fn bench_ns(iters: u32, mut f: impl FnMut()) -> f64 {
    for _ in 0..(iters / 10).max(5) { f(); }
    let t0 = std::time::Instant::now();
    for _ in 0..iters { f(); }
    t0.elapsed().as_nanos() as f64 / iters as f64
}

#[test]
#[ignore]
fn bench_3way_core0() {
    use std::hint::black_box;
    let mut rng = Rng(0x2026_1229_0714_cafe);
    println!("kernel                       orig_ns  match_ns  blood_ns   vs_orig  vs_match");

    // 1. later_back_images
    for &(n_ev, iters) in &[(16usize, 40_000u32), (48, 15_000)] {
        let mut events = Vec::new();
        let mut deps = Vec::new();
        for ci in 0..n_ev {
            if ci % 2 == 0 {
                events.push((u8::from(ci % 6 == 0), rng.next() & 0xfff));
            } else {
                let first = deps.len() as u32;
                let cnt = 1 + (ci % 2);
                for _ in 0..cnt {
                    match rng.next() % 5 {
                        0..=2 => deps.push(RefDep::Global { se: (rng.next() & 0xfff) as u16, de: (rng.next() & 0xfff) as u16, wr: (rng.next() & 0x1fff) as u16, vis: (rng.next() & 0x007f_ffff_ffff) << 24, exact: true }),
                        3 => deps.push(RefDep::Image((rng.next() & 0x3ff) as u16)),
                        _ => deps.push(RefDep::Opaque),
                    }
                }
                events.push((2, (ci as u64) | ((first as u64) << 32)));
            }
        }
        let ek: Vec<u8> = events.iter().map(|e| e.0).collect();
        let ea: Vec<u64> = events.iter().map(|e| e.1).collect();
        let dp: Vec<u64> = deps.iter().map(|d| match *d { RefDep::Global { se, de, wr, exact, .. } => bv2::pack_global_dep(se, de, wr, exact), RefDep::Image(se) => bv2::pack_image_dep(se), RefDep::Opaque => bv2::DEP_NONE }).collect();
        let dv: Vec<u64> = deps.iter().map(|d| match *d { RefDep::Global { vis, .. } => vis, _ => 0 }).collect();
        let (mut oc, mut of_, mut ocol) = (vec![0u32; events.len()], vec![0u32; events.len()], vec![0u16; deps.len()]);
        let orig = bench_ns(iters, || { black_box(ref_later_back_images(black_box(&events), black_box(&deps))); });
        let blood = bench_ns(iters, || { black_box(bv2::later_back_images(black_box(&ek), black_box(&ea), ek.len(), black_box(&dp), black_box(&dv), dp.len(), &mut oc, &mut of_, &mut ocol)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("later_back_images_ev{n_ev}"), orig, orig, blood, orig / blood, orig / blood);
    }

    // 2. lower_batch
    for &(n, iters) in &[(8usize, 60_000u32), (32, 20_000), (128, 6_000)] {
        let stages = [PS_COMPUTE_SHADER, PS_FRAGMENT_SHADER, PS_COLOR_OUT, PS_ALL_GRAPHICS, PS_ALL_TRANSFER, PS_ALL_COMMANDS, PS_VERTEX_SHADER | PS_FRAGMENT_SHADER];
        let accs = [AC_SHADER_READ, AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE, AC_COLOR_WRITE, AC_MEMORY_READ | AC_MEMORY_WRITE, AC_TRANSFER_WRITE];
        let ss: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let ds: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let sa: Vec<u64> = (0..n).map(|_| accs[(rng.next() as usize) % accs.len()]).collect();
        let da: Vec<u64> = (0..n).map(|_| accs[(rng.next() as usize) % accs.len()]).collect();
        let (mut op, mut ov, mut om) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        let orig = bench_ns(iters, || { for i in 0..n { (op[i], ov[i], om[i]) = orig_lower_one(ss[i], ds[i], sa[i], da[i], true); } black_box(&op); });
        let matched = bench_ns(iters, || { matched_lower_batch(&ss, &ds, &sa, &da, true, &mut op, &mut ov, &mut om); black_box(&op); });
        let blood = bench_ns(iters, || { black_box(bv2::lower_batch(&ss, &ds, &sa, &da, true, &mut op, &mut ov, &mut om)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("lower_batch_n{n}"), orig, matched, blood, orig / blood, matched / blood);
    }

    // 3. ranges_intersect_aos (disjoint)
    for &(n, iters) in &[(16usize, 80_000u32), (64, 40_000), (256, 10_000)] {
        let a: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100, 10)).collect();
        let b: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100 + 50, 10)).collect();
        let orig = bench_ns(iters, || { black_box(orig_intersect_aos(black_box(&a), black_box(&b))); });
        let matched = bench_ns(iters, || { black_box(matched_intersect_aos(black_box(&a), black_box(&b))); });
        let blood = bench_ns(iters, || { black_box(bv2::ranges_intersect_aos(black_box(&a), black_box(&b))); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("ranges_intersect_aos_n{n}"), orig, matched, blood, orig / blood, matched / blood);
    }

    // 4. ranges_cover_aos & ranges_merge_aos
    for &(n, iters) in &[(16usize, 80_000u32), (64, 30_000)] {
        let sup: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100, 80)).collect();
        let sub: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100 + 10, 20)).collect();
        let orig = bench_ns(iters, || { black_box(matched_cover_aos(black_box(&sup), black_box(&sub))); });
        let blood = bench_ns(iters, || { black_box(bv2::ranges_cover_aos(black_box(&sup), black_box(&sub))); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("ranges_cover_aos_n{n}"), orig, orig, blood, orig / blood, orig / blood);

        let b: Vec<(u64, u64)> = (0..n).map(|i| ((i as u64) * 100 + 50, 60)).collect();
        let mut out = vec![(0u64, 0u64); n * 2 + 1];
        let orig_m = bench_ns(iters, || { black_box(matched_merge_aos(black_box(&sup), black_box(&b), &mut out)); });
        let blood_m = bench_ns(iters, || { black_box(bv2::ranges_merge_aos(black_box(&sup), black_box(&b), &mut out)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("ranges_merge_aos_n{n}"), orig_m, orig_m, blood_m, orig_m / blood_m, orig_m / blood_m);
    }

    // 5. barriers_disjoint_images
    for &(n, iters) in &[(4usize, 100_000u32), (8, 80_000), (16, 40_000), (32, 15_000), (64, 5_000)] {
        let prev: Vec<u64> = (0..n).map(|i| 1000 + i as u64).collect();
        let next: Vec<u64> = (0..n).map(|i| 5000 + i as u64).collect();
        let orig = bench_ns(iters, || { black_box(orig_disjoint_images(black_box(&prev), black_box(&next))); });
        let blood = bench_ns(iters, || { black_box(bv2::barriers_disjoint_images(black_box(&prev), black_box(&next))); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x", format!("disjoint_images_n{n}"), orig, orig, blood, orig / blood, orig / blood);
    }

    // 6. dedup_images_mixed (bv2 vs Rust vs vr2)
    for &(n, iters) in &[(16usize, 40_000u32), (32, 15_000), (64, 5_000)] {
        let img: Vec<u64> = (0..n).map(|i| 100 + (i as u64 % 8)).collect();
        let k0 = vec![1u64; n]; let k1 = vec![1u64; n]; let k2 = vec![1u64; n];
        let lqf: Vec<u64> = (0..n).map(|i| (i % 3) as u64).collect();
        let ss = vec![PS_COMPUTE_SHADER; n];
        let ds = vec![PS_FRAGMENT_SHADER; n];
        let sa0 = vec![AC_SHADER_WRITE; n];
        let da0 = vec![AC_SHADER_READ; n];
        let plain = vec![1u8; n];
        let (mut sa, mut da) = (sa0.clone(), da0.clone());
        let orig = bench_ns(iters, || { sa.copy_from_slice(&sa0); da.copy_from_slice(&da0); black_box(ref_dedup_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa, &mut da, &plain)); });
        let vr2 = bench_ns(iters, || { sa.copy_from_slice(&sa0); da.copy_from_slice(&da0); black_box(victory_blood::vk_replay_v2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa, &mut da, &plain, n)); });
        let blood = bench_ns(iters, || { sa.copy_from_slice(&sa0); da.copy_from_slice(&da0); black_box(bv2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa, &mut da, &plain, n)); });
        println!("{:<28} {:7.1}  {:8.1}  {:8.1}  {:7.2}x  {:7.2}x (vr2={vr2:.1})", format!("dedup_mixed_n{n}"), orig, orig, blood, orig / blood, vr2 / blood);
    }
}
