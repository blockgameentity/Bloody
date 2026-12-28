//! Exhaustive parity & edge-case tests for `blood/kernels/record_fast.blood`.

use victory_blood::record_fast as rf;

const PS_DRAW_INDIRECT: u64 = 0x2;
const PS_VERTEX_INPUT: u64 = 0x4;
const PS_VERTEX_SHADER: u64 = 0x8;
const PS_FRAGMENT_SHADER: u64 = 0x80;
const PS_EARLY_FRAG_TESTS: u64 = 0x100;
const PS_LATE_FRAG_TESTS: u64 = 0x200;
const PS_COLOR_OUT: u64 = 0x400;
const PS_COMPUTE_SHADER: u64 = 0x800;
const PS_ALL_TRANSFER: u64 = 0x1000;
const PS_ALL_GRAPHICS: u64 = 0x8000;
const PS_ALL_COMMANDS: u64 = 0x1_0000;
const PS_PRE_RAST: u64 = 0x40_0000_0000;
const PS_COPY: u64 = 0x1_0000_0000;
const PS_INDEX_INPUT: u64 = 0x10_0000_0000;
const PS_VERTEX_ATTR_INPUT: u64 = 0x20_0000_0000;

const AC_SHADER_READ: u64 = 0x20;
const AC_SHADER_WRITE: u64 = 0x40;
const AC_COLOR_WRITE: u64 = 0x100;
const AC_TRANSFER_READ: u64 = 0x800;
const AC_MEMORY_WRITE: u64 = 0x1_0000;
const AC_SHADER_SAMPLED_READ: u64 = 0x1_0000_0000;
const AC_SHADER_STORAGE_READ: u64 = 0x2_0000_0000;
const AC_SHADER_STORAGE_WRITE: u64 = 0x4_0000_0000;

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

fn make_sorted_disjoint(rng: &mut Rng, n: usize, max_step: u64) -> (Vec<u64>, Vec<u64>) {
    let mut s = Vec::with_capacity(n);
    let mut e = Vec::with_capacity(n);
    let mut cur = rng.next() % 1000;
    for _ in 0..n {
        cur = cur.saturating_add(1 + (rng.next() % max_step));
        let len = 1 + (rng.next() % (max_step / 2).max(1));
        s.push(cur);
        e.push(cur.saturating_add(len));
        cur = cur.saturating_add(len);
    }
    (s, e)
}

fn ref_intersect(a_s: &[u64], a_e: &[u64], b_s: &[u64], b_e: &[u64]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a_s.len() && j < b_s.len() {
        if a_s[i] < b_e[j] && b_s[j] < a_e[i] {
            return true;
        }
        if a_e[i] <= b_e[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

fn ref_cover(sup_s: &[u64], sup_e: &[u64], sub_s: &[u64], sub_e: &[u64]) -> bool {
    let mut i = 0;
    for (&bs, &be) in sub_s.iter().zip(sub_e) {
        if bs >= be {
            continue;
        }
        while i < sup_s.len() && sup_e[i] <= bs {
            i += 1;
        }
        if i >= sup_s.len() || sup_s[i] > bs || sup_e[i] < be {
            return false;
        }
    }
    true
}

fn ref_merge(a_s: &[u64], a_e: &[u64], b_s: &[u64], b_e: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let mut all: Vec<(u64, u64)> = a_s
        .iter()
        .zip(a_e)
        .chain(b_s.iter().zip(b_e))
        .filter(|(s, e)| s < e)
        .map(|(&s, &e)| (s, e))
        .collect();
    all.sort_unstable();
    let mut os = Vec::new();
    let mut oe = Vec::new();
    for (s, e) in all {
        if let Some(last_e) = oe.last_mut()
            && s <= *last_e
        {
            *last_e = (*last_e).max(e);
            continue;
        }
        os.push(s);
        oe.push(e);
    }
    (os, oe)
}

fn ref_reduce_globals(ss: &[u64], ds: &[u64], sa: &[u64], da: &[u64], plain: &[u8]) -> u64 {
    let mut items: Vec<(usize, u64, u64, u64, u64, u8)> = (0..ss.len())
        .map(|i| (i, ss[i], ds[i], sa[i], da[i], plain[i]))
        .collect();
    let mut i = 0;
    while i < items.len() {
        let (_, iss, ids, isa, ida, ip) = items[i];
        let covered = ip != 0
            && items.iter().enumerate().any(|(j, &(_, jss, jds, jsa, jda, jp))| {
                j != i
                    && jp != 0
                    && (jss & iss) == iss
                    && (jds & ids) == ids
                    && (jsa & isa) == isa
                    && (jda & ida) == ida
            });
        if covered {
            items.remove(i);
        } else {
            i += 1;
        }
    }
    let mut mask = 0u64;
    for (idx, ..) in items {
        mask |= 1u64 << idx;
    }
    mask
}

#[test]
fn ranges_intersect_cover_merge_parity() {
    if !rf::supported() {
        return;
    }
    assert_ne!(rf::anchor(), 0);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);

    // Edge cases: empty, touching, single vs many.
    assert!(!rf::ranges_intersect(&[], &[], &[1], &[2]));
    assert!(!rf::ranges_intersect(&[10], &[20], &[20], &[30]));
    assert!(rf::ranges_intersect(&[10], &[21], &[20], &[30]));
    assert!(rf::ranges_cover(&[], &[], &[], &[]));
    assert!(rf::ranges_cover(&[], &[], &[5], &[5]));
    assert!(!rf::ranges_cover(&[], &[], &[5], &[6]));

    for _ in 0..500 {
        let na = (rng.next() % 24) as usize;
        let nb = (rng.next() % 24) as usize;
        let (a_s, a_e) = make_sorted_disjoint(&mut rng, na, 20);
        let (b_s, b_e) = make_sorted_disjoint(&mut rng, nb, 20);
        assert_eq!(
            rf::ranges_intersect(&a_s, &a_e, &b_s, &b_e),
            ref_intersect(&a_s, &a_e, &b_s, &b_e),
        );
        assert_eq!(
            rf::ranges_cover(&a_s, &a_e, &b_s, &b_e),
            ref_cover(&a_s, &a_e, &b_s, &b_e),
        );
        let (ws, we) = ref_merge(&a_s, &a_e, &b_s, &b_e);
        let mut os = vec![0u64; na + nb + 1];
        let mut oe = vec![0u64; na + nb + 1];
        let got_n = rf::ranges_merge(&a_s, &a_e, &b_s, &b_e, &mut os, &mut oe).unwrap();
        assert_eq!((&os[..got_n], &oe[..got_n]), (ws.as_slice(), we.as_slice()));
        if !ws.is_empty() {
            let mut small_s = vec![0u64; ws.len() - 1];
            let mut small_e = vec![0u64; ws.len() - 1];
            assert_eq!(rf::ranges_merge(&a_s, &a_e, &b_s, &b_e, &mut small_s, &mut small_e), None);
        }
        // Single-vs-many AVX2 branch.
        if na >= 4 {
            let qs = [rng.next() % 250];
            let qe = [qs[0] + 1 + (rng.next() % 30)];
            assert_eq!(
                rf::ranges_intersect(&a_s, &a_e, &qs, &qe),
                ref_intersect(&a_s, &a_e, &qs, &qe),
            );
            assert_eq!(
                rf::ranges_intersect(&qs, &qe, &a_s, &a_e),
                ref_intersect(&qs, &qe, &a_s, &a_e),
            );
        }
    }
}

#[test]
fn reduce_globals_parity() {
    if !rf::supported() {
        return;
    }
    let stages = [
        PS_COMPUTE_SHADER,
        PS_FRAGMENT_SHADER,
        PS_COMPUTE_SHADER | PS_FRAGMENT_SHADER,
        PS_ALL_GRAPHICS,
        PS_ALL_COMMANDS,
        PS_DRAW_INDIRECT | PS_COMPUTE_SHADER,
        PS_COPY,
    ];
    let accesses = [0, AC_SHADER_READ, AC_SHADER_WRITE, AC_SHADER_READ | AC_SHADER_WRITE, AC_MEMORY_WRITE];
    let mut rng = Rng(0xbf58_476d_1ce4_e5b9);
    for _ in 0..400 {
        let n = 1 + (rng.next() % 20) as usize;
        let ss: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let ds: Vec<u64> = (0..n).map(|_| stages[(rng.next() as usize) % stages.len()]).collect();
        let sa: Vec<u64> = (0..n).map(|_| accesses[(rng.next() as usize) % accesses.len()]).collect();
        let da: Vec<u64> = (0..n).map(|_| accesses[(rng.next() as usize) % accesses.len()]).collect();
        let plain: Vec<u8> = (0..n).map(|_| u8::from(rng.next() % 8 != 0)).collect();
        assert_eq!(
            rf::reduce_globals(&ss, &ds, &sa, &da, &plain, n),
            ref_reduce_globals(&ss, &ds, &sa, &da, &plain),
        );
    }
}

#[test]
fn dedup_images_and_scanners_parity() {
    if !rf::supported() {
        return;
    }
    // dedup_images: 0=drop empty sync, 1+2 coalesce same key, 3 subsumed by 1, 4 exec-only covered by 5, 6 non-plain kept.
    let img = [10u64, 1, 1, 1, 2, 2, 1];
    let k0 = [1u64; 7];
    let k1 = [1u64; 7];
    let k2 = [1u64; 7];
    let ss = [0, PS_COMPUTE_SHADER, PS_COMPUTE_SHADER, PS_COMPUTE_SHADER, PS_FRAGMENT_SHADER, PS_COLOR_OUT, PS_COMPUTE_SHADER];
    let ds = [PS_COMPUTE_SHADER, PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER, PS_COLOR_OUT, PS_EARLY_FRAG_TESTS, PS_FRAGMENT_SHADER];
    let mut sa = [0, AC_SHADER_WRITE, AC_COLOR_WRITE, AC_SHADER_WRITE, 0, AC_SHADER_WRITE, AC_SHADER_WRITE];
    let mut da = [0, AC_SHADER_READ, AC_TRANSFER_READ, AC_SHADER_READ, 0, AC_SHADER_READ, AC_SHADER_READ];
    let plain = [1u8, 1, 1, 1, 1, 1, 0];
    let mask = rf::dedup_images(&img, &k0, &k1, &k2, &ss, &ds, &mut sa, &mut da, &plain, 7).unwrap();
    // Surviving: 1 (coalesced with 2 and covers 3), 5 (exec-covers 4), 6 (non-plain).
    assert_eq!(mask, (1 << 1) | (1 << 5) | (1 << 6));
    assert_eq!(sa[1], AC_SHADER_WRITE | AC_COLOR_WRITE);
    assert_eq!(da[1], AC_SHADER_READ | AC_TRANSFER_READ);

    // Extra sanity: expanded stage/access coverage (PRE_RAST/VERTEX_INPUT/SHADER_READ/SHADER_WRITE).
    let img2 = [7u64, 7];
    let k = [0u64; 2];
    let ss2 = [PS_ALL_GRAPHICS | PS_ALL_TRANSFER, PS_PRE_RAST | PS_VERTEX_INPUT | PS_COPY];
    let ds2 = [PS_ALL_COMMANDS, PS_VERTEX_SHADER | PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT | PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS];
    let mut sa2 = [AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE];
    let mut da2 = [AC_SHADER_READ, AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ];
    let p2 = [1u8, 1];
    assert_eq!(rf::dedup_images(&img2, &k, &k, &k, &ss2, &ds2, &mut sa2, &mut da2, &p2, 2), Some(1));

    // trace_pending_find parity.
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for n in [0usize, 1, 3, 4, 7, 16, 63, 128, 255] {
        let ats: Vec<u64> = (0..n).map(|i| { let _ = rng.next(); 0x1000 + (i as u64) * 32 }).collect();
        let roots: Vec<u8> = (0..n).map(|i| (i & 1) as u8).collect();
        if n > 0 {
            let pick = (rng.next() as usize) % n;
            assert_eq!(rf::trace_pending_find(&ats, &roots, n, ats[pick], roots[pick]), Some(pick));
            assert_eq!(rf::trace_pending_find(&ats, &roots, n, ats[pick], roots[pick] ^ 1), None);
        }
        assert_eq!(rf::trace_pending_find(&ats, &roots, n, 0xdead_beef, 0), None);
    }

    // view_tag_mask parity.
    const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
    for n in [0usize, 1, 5, 8, 15, 16, 23, 64] {
        let w0: Vec<u32> = (0..n).map(|_| if rng.next() % 3 == 0 { VIEW_TAG } else { rng.next() as u32 }).collect();
        let want: u64 = w0.iter().enumerate().fold(0u64, |acc, (i, &w)| acc | (u64::from(w == VIEW_TAG) << i));
        assert_eq!(rf::view_tag_mask(&w0, n, VIEW_TAG), want);
    }
}
