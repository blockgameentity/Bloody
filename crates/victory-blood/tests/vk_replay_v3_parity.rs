//! Exhaustive + randomized parity tests and pinned-core Rust-vs-v2-vs-v3 benchmarks
//! for `blood/kernels/vk_replay_v3.blood` (W11-08, Patch #14 `vmovmskps` / `vpmovmskb`).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::vk_replay_v2 as vr2;
use victory_blood::vk_replay_v3 as vr3;

const PS_DRAW_INDIRECT: u64 = 0x2;
const PS_VERTEX_SHADER: u64 = 0x8;
const PS_FRAGMENT_SHADER: u64 = 0x80;
const PS_EARLY_FRAG_TESTS: u64 = 0x100;
const PS_LATE_FRAG_TESTS: u64 = 0x200;
const PS_COLOR_OUT: u64 = 0x400;
const PS_COMPUTE_SHADER: u64 = 0x800;
const PS_ALL_TRANSFER: u64 = 0x1000;
const PS_ALL_GRAPHICS: u64 = 0x8000;
const PS_ALL_COMMANDS: u64 = 0x1_0000;
const PS_COPY: u64 = 0x1_0000_0000;
const PS_INDEX_INPUT: u64 = 0x10_0000_0000;
const PS_VERTEX_ATTR_INPUT: u64 = 0x20_0000_0000;
const PS_PRE_RAST: u64 = 0x40_0000_0000;

const AC_SHADER_READ: u64 = 0x20;
const AC_SHADER_WRITE: u64 = 0x40;
const AC_COLOR_WRITE: u64 = 0x100;
const AC_DS_WRITE: u64 = 0x400;
const AC_TRANSFER_READ: u64 = 0x800;
const AC_TRANSFER_WRITE: u64 = 0x1000;
const AC_MEMORY_READ: u64 = 0x8000;
const AC_MEMORY_WRITE: u64 = 0x1_0000;
const AC_SHADER_SAMPLED_READ: u64 = 0x1_0000_0000;
const AC_SHADER_STORAGE_READ: u64 = 0x2_0000_0000;
const AC_SHADER_STORAGE_WRITE: u64 = 0x4_0000_0000;

const VALID_TAGS: [u8; 10] = [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x7f, 0x80];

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
    fn range(&mut self, hi: usize) -> usize {
        if hi == 0 { 0 } else { (self.next() as usize) % hi }
    }
}

fn ref_u32_diff_copy(cache: &mut [u32], off: usize, data: &[u32]) -> bool {
    if data.is_empty() || off + data.len() > cache.len() {
        return false;
    }
    if cache[off..off + data.len()] == *data {
        return true;
    }
    cache[off..off + data.len()].copy_from_slice(data);
    false
}

fn ref_push_diff_copy(cache: &mut [u8], off: usize, data: &[u8]) -> bool {
    if data.is_empty() || off + data.len() > cache.len() {
        return false;
    }
    if cache[off..off + data.len()] == *data {
        return true;
    }
    cache[off..off + data.len()].copy_from_slice(data);
    false
}

fn ref_desc_bind_diff(cs: &[u64], s: &[u64], cd: &[u32], d: &[u32]) -> bool {
    cs.len() >= s.len() && cd.len() >= d.len() && cs[..s.len()] == *s && cd[..d.len()] == *d
}

fn ref_elide_u32_binds(keys: &[u32], out: &mut [u8]) -> Option<usize> {
    if keys.is_empty() {
        return Some(0);
    }
    let need = keys.len().div_ceil(8);
    if out.len() < need {
        return None;
    }
    out[..need].fill(0);
    let mut kept = 0usize;
    for i in 0..keys.len() {
        if i == 0 || keys[i] != keys[i - 1] {
            out[i >> 3] |= 1u8 << (i & 7);
            kept += 1;
        }
    }
    Some(kept)
}

fn ref_dirty_indices(prev: &[u32], curr: &[u32], out: &mut [u32]) -> usize {
    let n = prev.len().min(curr.len());
    let mut count = 0usize;
    for i in 0..n {
        if prev[i] != curr[i] {
            if count < out.len() {
                out[count] = i as u32;
            }
            count += 1;
        }
    }
    count
}

fn ref_dirty_mask64(prev: &[u32], curr: &[u32]) -> u64 {
    let n = prev.len().min(curr.len()).min(64);
    let mut m = 0u64;
    for i in 0..n {
        if prev[i] != curr[i] {
            m |= 1u64 << i;
        }
    }
    m
}

fn ref_scan_tags(
    tags: &[u8],
    out_bar: &mut Vec<u32>,
    out_pass: &mut Vec<u32>,
    out_work: &mut Vec<u32>,
) -> vr3::TagScanCounts {
    let mut c = vr3::TagScanCounts::default();
    for (i, &t) in tags.iter().enumerate() {
        if t == 0x04 {
            out_bar.push(i as u32);
            c.barriers += 1;
        } else if (t & 0x40) != 0 {
            out_work.push(i as u32);
            c.work += 1;
        } else if (t & 0x38) != 0 {
            out_pass.push(i as u32);
            c.passes += 1;
        } else if t == 0x01 {
            c.bind_gfx += 1;
        } else if t == 0x02 {
            c.clears += 1;
        } else if (t & 0x80) != 0 {
            c.begin_cond += 1;
        }
    }
    c
}

fn ref_index_passes(tags: &[u8]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut in_pass = false;
    let mut start = 0u32;
    for (i, &t) in tags.iter().enumerate() {
        if (t & 0x40) != 0 {
            continue;
        }
        if (t & 0x30) != 0 {
            if in_pass {
                out.push((start, i as u32));
            }
            start = i as u32;
            in_pass = true;
        } else if t == 0x08 && in_pass {
            out.push((start, (i + 1) as u32));
            in_pass = false;
        }
    }
    if in_pass {
        out.push((start, tags.len() as u32));
    }
    out
}

fn ref_index_passes_into(tags: &[u8], out_s: &mut [u32], out_e: &mut [u32]) -> usize {
    let cap = out_s.len().min(out_e.len());
    let mut n = 0usize;
    let mut in_pass = false;
    let mut start = 0u32;
    for (i, &t) in tags.iter().enumerate() {
        if (t & 0x40) != 0 {
            continue;
        }
        if (t & 0x30) != 0 {
            if in_pass {
                if n < cap { out_s[n] = start; out_e[n] = i as u32; }
                n += 1;
            }
            start = i as u32;
            in_pass = true;
        } else if t == 0x08 && in_pass {
            if n < cap { out_s[n] = start; out_e[n] = (i + 1) as u32; }
            n += 1;
            in_pass = false;
        }
    }
    if in_pass {
        if n < cap { out_s[n] = start; out_e[n] = tags.len() as u32; }
        n += 1;
    }
    n
}

fn ref_scan_indirect_runs_into(kind: &[u8], lo: &[u32], hi: &[u32], out_s: &mut [u32], out_l: &mut [u32]) -> usize {
    let n = kind.len().min(lo.len()).min(hi.len());
    let cap = out_s.len().min(out_l.len());
    let mut runs = 0usize;
    let mut i = 0;
    while i < n {
        if kind[i] == 0 { i += 1; continue; }
        let s = i;
        let (k0, l0, h0) = (kind[i], lo[i], hi[i]);
        i += 1;
        while i < n && kind[i] == k0 && lo[i] == l0 && hi[i] == h0 { i += 1; }
        if runs < cap { out_s[runs] = s as u32; out_l[runs] = (i - s) as u32; }
        runs += 1;
    }
    runs
}

#[test]
fn vr3_anchor_and_supported() {
    assert_eq!(vr3::anchor(), 0x564b_5245_504c_5933u64);
    assert!(vr3::supported());
}

#[test]
fn vr3_diff_copy_and_desc_bind_parity() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    // Exhaustive lengths 0..=80 for u32_diff_copy and 0..=256 for push_diff_copy.
    for len in 0..=80usize {
        let mut c_ref = vec![0u32; 96];
        for v in &mut c_ref { *v = rng.next() as u32; }
        let mut c_got = c_ref.clone();
        let off = rng.range(96 - len.max(1));
        let mut data = c_ref[off..off + len].to_vec();
        // Match case.
        assert_eq!(vr3::u32_diff_copy(&mut c_got, off, &data), ref_u32_diff_copy(&mut c_ref, off, &data));
        assert_eq!(c_got, c_ref);
        // Single-element mismatch at random position.
        if len > 0 {
            let pos = rng.range(len);
            data[pos] ^= 1 << rng.range(32);
            assert_eq!(vr3::u32_diff_copy(&mut c_got, off, &data), ref_u32_diff_copy(&mut c_ref, off, &data));
            assert_eq!(c_got, c_ref);
            // High-bit-only mismatch (catches broken movemask!).
            data[rng.range(len)] ^= 0x8000_0000;
            assert_eq!(vr3::u32_diff_copy(&mut c_got, off, &data), ref_u32_diff_copy(&mut c_ref, off, &data));
            assert_eq!(c_got, c_ref);
            // Low-bit-only mismatch (catches broken `(d - 1) & ~d` / `d | -d`).
            data[rng.range(len)] ^= 1;
            assert_eq!(vr3::u32_diff_copy(&mut c_got, off, &data), ref_u32_diff_copy(&mut c_ref, off, &data));
            assert_eq!(c_got, c_ref);
        }
    }
    for len in 0..=256usize {
        let mut c_ref = vec![0u8; 288];
        for v in &mut c_ref { *v = rng.next() as u8; }
        let mut c_got = c_ref.clone();
        let off = rng.range(288 - len.max(1));
        let mut data = c_ref[off..off + len].to_vec();
        assert_eq!(vr3::push_diff_copy(&mut c_got, off, &data), ref_push_diff_copy(&mut c_ref, off, &data));
        if len > 0 {
            data[rng.range(len)] ^= 1 << rng.range(8);
            assert_eq!(vr3::push_diff_copy(&mut c_got, off, &data), ref_push_diff_copy(&mut c_ref, off, &data));
            assert_eq!(c_got, c_ref);
        }
    }
    for set_n in 0..=12usize {
        for dyn_n in 0..=24usize {
            let cs: Vec<u64> = (0..set_n).map(|_| rng.next()).collect();
            let cd: Vec<u32> = (0..dyn_n).map(|_| rng.next() as u32).collect();
            let mut s = cs.clone();
            let mut d = cd.clone();
            assert_eq!(vr3::desc_bind_diff(&cs, &s, &cd, &d), ref_desc_bind_diff(&cs, &s, &cd, &d));
            if set_n > 0 {
                let p = rng.range(set_n);
                s[p] ^= 1;
                assert_eq!(vr3::desc_bind_diff(&cs, &s, &cd, &d), ref_desc_bind_diff(&cs, &s, &cd, &d));
                s[p] ^= 1;
            }
            if dyn_n > 0 {
                let p = rng.range(dyn_n);
                d[p] ^= 1 << rng.range(32);
                assert_eq!(vr3::desc_bind_diff(&cs, &s, &cd, &d), ref_desc_bind_diff(&cs, &s, &cd, &d));
            }
        }
    }
}

#[test]
fn vr3_elide_dirty_parity() {
    let mut rng = Rng(0xfeed_face_cafe_babe);
    for len in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130, 513] {
        let mut keys = Vec::with_capacity(len);
        let mut cur = rng.next() as u32;
        for _ in 0..len {
            if rng.range(3) == 0 { cur = rng.next() as u32; }
            else if rng.range(5) == 0 { cur ^= 0x8000_0000; }
            keys.push(cur);
        }
        let need = len.div_ceil(8).max(1);
        let mut got = vec![0xaau8; need];
        let mut exp = vec![0xaau8; need];
        assert_eq!(vr3::elide_u32_binds(&keys, &mut got), ref_elide_u32_binds(&keys, &mut exp));
        assert_eq!(&got[..len.div_ceil(8)], &exp[..len.div_ceil(8)], "len={len}");

        let prev: Vec<u32> = (0..len).map(|_| rng.next() as u32).collect();
        let mut curr = prev.clone();
        for _ in 0..(len / 4).max(1).min(len) {
            let p = rng.range(len);
            curr[p] ^= 1u32 << rng.range(32);
        }
        let mut gi = vec![0u32; len];
        let mut ei = vec![0u32; len];
        let gn = vr3::dirty_u32_indices(&prev, &curr, &mut gi);
        let en = ref_dirty_indices(&prev, &curr, &mut ei);
        assert_eq!(gn, en);
        assert_eq!(&gi[..gn], &ei[..en]);
        assert_eq!(vr3::dirty_u32_mask64(&prev, &curr), ref_dirty_mask64(&prev, &curr));
    }
    // Truncated output buffer check.
    assert_eq!(vr3::elide_u32_binds(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &mut [0u8; 1]), None);
    let mut small = [0u32; 2];
    assert_eq!(vr3::dirty_u32_indices(&[0; 10], &[1; 10], &mut small), 10);
    assert_eq!(small, [0, 1]);
}

#[test]
fn vr3_tag_scan_passes_and_indirect_runs_parity() {
    let mut rng = Rng(0xc0ff_ee00_dead_beef);
    for len in [0usize, 1, 31, 32, 33, 63, 64, 65, 255, 1025] {
        let tags: Vec<u8> = (0..len).map(|_| VALID_TAGS[rng.range(VALID_TAGS.len())]).collect();
        let (mut gb, mut gp, mut gw) = (vec![0u32; len], vec![0u32; len], vec![0u32; len]);
        let (mut eb, mut ep, mut ew) = (Vec::new(), Vec::new(), Vec::new());
        let gc = vr3::scan_tags(&tags, &mut gb, &mut gp, &mut gw);
        let ec = ref_scan_tags(&tags, &mut eb, &mut ep, &mut ew);
        assert_eq!(gc, ec, "len={len}");
        assert_eq!(&gb[..gc.barriers], eb.as_slice());
        assert_eq!(&gp[..gc.passes], ep.as_slice());
        assert_eq!(&gw[..gc.work], ew.as_slice());

        let mut gs = vec![0u32; len + 1];
        let mut ge = vec![0u32; len + 1];
        let gn = vr3::index_passes(&tags, &mut gs, &mut ge);
        let ep_ranges = ref_index_passes(&tags);
        assert_eq!(gn, ep_ranges.len(), "passes len={len}");
        for k in 0..gn {
            assert_eq!((gs[k], ge[k]), ep_ranges[k]);
        }

        // Indirect run coalescing.
        let mut kind = vec![0u8; len];
        let mut lo = vec![0u32; len];
        let mut hi = vec![0u32; len];
        let mut i = 0;
        while i < len {
            if rng.range(4) == 0 {
                let run = (1 + rng.range(24)).min(len - i);
                let k = 1 + (rng.range(4) as u8);
                let l = rng.next() as u32;
                let h = rng.next() as u32;
                for j in 0..run {
                    kind[i + j] = k; lo[i + j] = l; hi[i + j] = h;
                }
                i += run;
            } else {
                i += 1;
            }
        }
        let mut rs = vec![0u32; len + 1];
        let mut rl = vec![0u32; len + 1];
        let mut es = vec![0u32; len + 1];
        let mut el = vec![0u32; len + 1];
        let rn = vr3::scan_indirect_runs(&kind, &lo, &hi, &mut rs, &mut rl);
        let en = ref_scan_indirect_runs_into(&kind, &lo, &hi, &mut es, &mut el);
        assert_eq!(rn, en, "indirect len={len}");
        assert_eq!(&rs[..rn], &es[..en]);
        assert_eq!(&rl[..rn], &el[..en]);
    }
}

#[test]
fn vr3_dedup_images_matches_vr2() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let stages = [
        0u64, PS_DRAW_INDIRECT, PS_VERTEX_SHADER, PS_FRAGMENT_SHADER,
        PS_EARLY_FRAG_TESTS, PS_LATE_FRAG_TESTS, PS_COLOR_OUT, PS_COMPUTE_SHADER,
        PS_ALL_TRANSFER, PS_ALL_GRAPHICS, PS_ALL_COMMANDS, PS_COPY,
        PS_INDEX_INPUT, PS_VERTEX_ATTR_INPUT, PS_PRE_RAST,
    ];
    let accesses = [
        0u64, AC_SHADER_READ, AC_SHADER_WRITE, AC_COLOR_WRITE, AC_DS_WRITE,
        AC_TRANSFER_READ, AC_TRANSFER_WRITE, AC_MEMORY_READ, AC_MEMORY_WRITE,
        AC_SHADER_SAMPLED_READ, AC_SHADER_STORAGE_READ, AC_SHADER_STORAGE_WRITE,
    ];
    for n in [0usize, 1, 7, 8, 9, 16, 31, 32, 48, 64] {
        for _ in 0..20 {
            let mut img = vec![0u64; n];
            let mut img_lo = vec![0u32; n];
            let mut img_hi = vec![0u32; n];
            let mut k0 = vec![0u64; n];
            let mut k1 = vec![0u64; n];
            let mut k2 = vec![0u64; n];
            let mut lqf = vec![0u64; n];
            let mut ss = vec![0u64; n];
            let mut ds = vec![0u64; n];
            let mut sa2 = vec![0u64; n];
            let mut da2 = vec![0u64; n];
            let mut plain = vec![0u8; n];
            for i in 0..n {
                let hi_part = if rng.range(3) == 0 { 0x1_0000_0000u64 } else { 0 };
                let lo_part = 100 + (rng.range(6) as u64);
                img[i] = hi_part | lo_part;
                img_lo[i] = img[i] as u32;
                img_hi[i] = (img[i] >> 32) as u32;
                k0[i] = rng.range(2) as u64;
                k1[i] = 1;
                k2[i] = 1;
                lqf[i] = rng.range(3) as u64;
                ss[i] = stages[rng.range(stages.len())];
                ds[i] = stages[rng.range(stages.len())];
                sa2[i] = accesses[rng.range(accesses.len())];
                da2[i] = accesses[rng.range(accesses.len())];
                plain[i] = u8::from(rng.range(8) != 0);
            }
            let mut sa3 = sa2.clone();
            let mut da3 = da2.clone();
            let m2 = vr2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa2, &mut da2, &plain, n);
            let m3 = vr3::dedup_images_v3(&img_lo, &img_hi, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa3, &mut da3, &plain, n);
            assert_eq!(m3, m2, "n={n}");
            if let Some(mask) = m3 {
                for i in 0..n {
                    if (mask & (1u64 << i)) != 0 {
                        assert_eq!(sa3[i], sa2[i]);
                        assert_eq!(da3[i], da2[i]);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "pinned-core microbenchmark; run with --release -- --ignored --nocapture"]
fn vr3_pinned_core_bench() {
    let mut rng = Rng(0x2026_1230_1108_0001);
    let run = |name: &str, iters: usize, f: &mut dyn FnMut()| -> f64 {
        for _ in 0..(iters / 10).max(1) { f(); }
        let t0 = Instant::now();
        for _ in 0..iters { f(); }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        println!("{name:<28} {ns:8.2} ns/op");
        ns
    };
    let ratio = |label: &str, base: f64, opt: f64| {
        println!("  -> {label}: {:.2}x", base / opt);
    };

    // 1. push_diff_copy (256 B hit)
    let mut c_rust = vec![0x5au8; 256];
    let mut c_v2 = c_rust.clone();
    let mut c_v3 = c_rust.clone();
    let p_data = c_rust.clone();
    let r = run("push_256B_hit/rust", 200_000, &mut || { black_box(ref_push_diff_copy(&mut c_rust, 0, &p_data)); });
    let v2 = run("push_256B_hit/vr2", 200_000, &mut || { black_box(vr2::push_diff_copy(&mut c_v2, 0, &p_data)); });
    let v3 = run("push_256B_hit/vr3", 200_000, &mut || { black_box(vr3::push_diff_copy(&mut c_v3, 0, &p_data)); });
    ratio("vr3 vs rust", r, v3);
    ratio("vr3 vs vr2", v2, v3);

    // 2. u32_diff_copy (64 u32 = 256 B hit & miss)
    let mut u_rust = (0..64u32).collect::<Vec<_>>();
    let mut u_v3 = u_rust.clone();
    let u_same = u_rust.clone();
    let mut u_miss = u_rust.clone(); u_miss[0] ^= 1;
    let r = run("u32_64_hit/rust", 200_000, &mut || { black_box(ref_u32_diff_copy(&mut u_rust, 0, &u_same)); });
    let v3 = run("u32_64_hit/vr3", 200_000, &mut || { black_box(vr3::u32_diff_copy(&mut u_v3, 0, &u_same)); });
    ratio("vr3 vs rust", r, v3);
    let r = run("u32_64_miss/rust", 200_000, &mut || { black_box(ref_u32_diff_copy(&mut u_rust, 0, &u_miss)); });
    let v3 = run("u32_64_miss/vr3", 200_000, &mut || { black_box(vr3::u32_diff_copy(&mut u_v3, 0, &u_miss)); });
    ratio("vr3 vs rust", r, v3);

    // 3. elide_u32_binds (4096 keys)
    let keys: Vec<u32> = (0..4096).map(|i| (i / 3) as u32).collect();
    let mut kb_r = vec![0u8; 512];
    let mut kb_3 = vec![0u8; 512];
    let r = run("elide_u32_4096/rust", 20_000, &mut || { black_box(ref_elide_u32_binds(&keys, &mut kb_r)); });
    let v3 = run("elide_u32_4096/vr3", 20_000, &mut || { black_box(vr3::elide_u32_binds(&keys, &mut kb_3)); });
    ratio("vr3 vs rust", r, v3);

    // 4. dirty_u32_indices (256 slots, 4 dirty)
    let d_prev: Vec<u32> = (0..256).map(|i| i * 3 + 1).collect();
    let mut d_curr = d_prev.clone();
    for p in [11, 77, 150, 251] { d_curr[p] ^= 0x8000_0000; }
    let mut di = vec![0u32; 256];
    let r = run("dirty_idx_256_4/rust", 100_000, &mut || { black_box(ref_dirty_indices(&d_prev, &d_curr, &mut di)); });
    let v3 = run("dirty_idx_256_4/vr3", 100_000, &mut || { black_box(vr3::dirty_u32_indices(&d_prev, &d_curr, &mut di)); });
    ratio("vr3 vs rust", r, v3);

    // 5. scan_tags + index_passes (13,632 commands)
    let tags: Vec<u8> = (0..13_632).map(|_| VALID_TAGS[rng.range(VALID_TAGS.len())]).collect();
    let (mut b, mut p, mut w) = (vec![0u32; 13_632], vec![0u32; 13_632], vec![0u32; 13_632]);
    let (mut bv, mut pv, mut wv) = (Vec::with_capacity(13_632), Vec::with_capacity(13_632), Vec::with_capacity(13_632));
    let r = run("scan_tags_13632/rust", 5_000, &mut || {
        bv.clear(); pv.clear(); wv.clear();
        black_box(ref_scan_tags(&tags, &mut bv, &mut pv, &mut wv));
    });
    let v3 = run("scan_tags_13632/vr3", 5_000, &mut || { black_box(vr3::scan_tags(&tags, &mut b, &mut p, &mut w)); });
    ratio("vr3 vs rust", r, v3);
    let r = run("index_passes_13632/rust", 5_000, &mut || { black_box(ref_index_passes_into(&tags, &mut b, &mut p)); });
    let v3 = run("index_passes_13632/vr3", 5_000, &mut || { black_box(vr3::index_passes(&tags, &mut b, &mut p)); });
    ratio("vr3 vs rust", r, v3);

    // 5b. Realistic game-like tag stream (50% pure, 15% bind_gfx, 25% work, 6% barrier, 3% pass, 1% clear)
    let game_tags: Vec<u8> = (0..13_632).map(|_| match rng.range(100) {
        0..50 => 0x00, 50..65 => 0x01, 65..90 => 0x7f, 90..96 => 0x04, 96..97 => 0x10, 97..98 => 0x08, 98..99 => 0x02, _ => 0x40,
    }).collect();
    let r = run("scan_game_13632/rust", 5_000, &mut || {
        bv.clear(); pv.clear(); wv.clear();
        black_box(ref_scan_tags(&game_tags, &mut bv, &mut pv, &mut wv));
    });
    let v3 = run("scan_game_13632/vr3", 5_000, &mut || { black_box(vr3::scan_tags(&game_tags, &mut b, &mut p, &mut w)); });
    ratio("vr3 vs rust", r, v3);

    // 6. scan_indirect_runs (4096 cmds, sparse runs)
    let mut kind = vec![0u8; 4096];
    let mut lo = vec![0u32; 4096];
    let mut hi = vec![0u32; 4096];
    for base in (0..4096).step_by(256) {
        for j in 0..32 { kind[base + j] = 2; lo[base + j] = 0x1000 + base as u32; hi[base + j] = 1; }
    }
    let r = run("indirect_runs_4096/rust", 20_000, &mut || { black_box(ref_scan_indirect_runs_into(&kind, &lo, &hi, &mut b, &mut p)); });
    let v3 = run("indirect_runs_4096/vr3", 20_000, &mut || { black_box(vr3::scan_indirect_runs(&kind, &lo, &hi, &mut b, &mut p)); });
    ratio("vr3 vs rust", r, v3);

    // 7. dedup_images_v3 vs vr2 vs rust (n=48)
    let n = 48usize;
    let img: Vec<u64> = (0..n).map(|i| 100 + (i % 8) as u64).collect();
    let img_lo: Vec<u32> = img.iter().map(|&x| x as u32).collect();
    let img_hi: Vec<u32> = img.iter().map(|&x| (x >> 32) as u32).collect();
    let (k0, k1, k2) = (vec![0u64; n], vec![1u64; n], vec![1u64; n]);
    let lqf: Vec<u64> = (0..n).map(|i| (i % 2) as u64).collect();
    let ss: Vec<u64> = (0..n).map(|i| if i & 1 == 0 { PS_COMPUTE_SHADER } else { PS_ALL_GRAPHICS }).collect();
    let ds = vec![PS_FRAGMENT_SHADER; n];
    let mut sa2 = vec![AC_SHADER_WRITE; n];
    let mut da2 = vec![AC_SHADER_READ; n];
    let mut sa3 = sa2.clone();
    let mut da3 = da2.clone();
    let plain = vec![1u8; n];
    let v2 = run("dedup_img_48/vr2", 20_000, &mut || {
        black_box(vr2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa2, &mut da2, &plain, n));
    });
    let v3 = run("dedup_img_48/vr3", 20_000, &mut || {
        black_box(vr3::dedup_images_v3(&img_lo, &img_hi, &k0, &k1, &k2, &lqf, &ss, &ds, &mut sa3, &mut da3, &plain, n));
    });
    ratio("vr3 vs vr2", v2, v3);

    // 8. desc_bind_diff (set_n=8, dyn_n=16, DISTINCT buffers!)
    let cs = vec![0x1111_2222_3333_4444u64; 8];
    let cs2 = cs.clone();
    let cd = vec![0x100u32; 16];
    let cd2 = cd.clone();
    let r = run("desc_bind_8_16/rust", 200_000, &mut || { black_box(ref_desc_bind_diff(black_box(&cs), black_box(&cs2), black_box(&cd), black_box(&cd2))); });
    let v2 = run("desc_bind_8_16/vr2", 200_000, &mut || { black_box(vr2::desc_bind_diff(&cs, &cs2, &cd, &cd2)); });
    let v3 = run("desc_bind_8_16/vr3", 200_000, &mut || { black_box(vr3::desc_bind_diff(&cs, &cs2, &cd, &cd2)); });
    ratio("vr3 vs rust", r, v3);
    ratio("vr3 vs vr2", v2, v3);
}
