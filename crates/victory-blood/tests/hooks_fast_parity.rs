//! Exact parity and bounds-safety tests for `blood/kernels/hooks_fast.blood`.

use victory_blood::hooks_fast as hf;

fn ref_normal_placed_and_shape(
    unordered: bool,
    mut resource: [u32; 14],
    mut desc: [u32; 16],
) -> ([u32; 14], [u32; 16], [u32; 14], u64) {
    resource[1] = 0;
    resource[13] = 0;
    let (start, used) = if unordered {
        (2usize, match desc[1] { 1 => 7, 2 => 1, 3 => 3, 4 => 2, 5 => 4, 6 => 1, 7 => 2, 8 => 3, _ => 8 })
    } else {
        desc[3] = 0;
        (4usize, match desc[1] { 1 => 5, 2 => 3, 3 => 5, 4 => 4, 5 => 6, 6 => 1, 7 => 2, 8 => 3, 9 => 3, 10 => 5, 11 => 2, _ => 6 })
    };
    let tail = (start + used).min(10);
    desc[tail..10].fill(0);
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    let addr = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    (resource, desc, rest, addr)
}

#[test]
fn placed_norm_pack_and_shape_hash_eq_parity() {
    if !hf::supported() {
        return;
    }
    for unordered in [false, true] {
        for dim in 0u32..=15 {
            let res: [u32; 14] = std::array::from_fn(|i| 0x100 + i as u32 * 17 + dim);
            let mut desc: [u32; 16] = std::array::from_fn(|i| 0xa00 + i as u32 * 31 + dim);
            desc[1] = dim;
            desc[10] = 0xdead_beef;
            desc[11] = 0x0012;
            let (er, ed, erest, eaddr) = ref_normal_placed_and_shape(unordered, res, desc);
            let (mut br, mut bd, mut brest) = (res, desc, [0u32; 14]);
            let (baddr, bhash) = hf::placed_norm_pack(unordered, &mut br, &mut bd, &mut brest);
            assert_eq!(baddr, eaddr, "unordered={unordered} dim={dim}");
            assert_eq!(br, er, "resource unordered={unordered} dim={dim}");
            assert_eq!(bd, ed, "desc unordered={unordered} dim={dim}");
            assert_eq!(brest, erest, "rest unordered={unordered} dim={dim}");
            assert_eq!(bhash, hf::shape_hash(unordered, &br, &brest));
            assert!(hf::shape_eq(unordered, &br, &brest, unordered, &er, &erest));
            assert!(!hf::shape_eq(unordered, &br, &brest, !unordered, &er, &erest));
            let mut tweaked = erest;
            tweaked[13] ^= 1;
            assert!(!hf::shape_eq(unordered, &br, &brest, unordered, &er, &tweaked));
        }
    }
}

#[test]
fn kept_shape_find_parity() {
    if !hf::supported() {
        return;
    }
    let mut entries = [0u64; 32];
    for i in 0..4 {
        for w in 0..8 {
            entries[i * 8 + w] = (i as u64 + 1) * 100 + w as u64;
        }
    }
    for count in 0..=5 {
        for i in 0..4 {
            let q: [u64; 8] = entries[i * 8..i * 8 + 8].try_into().unwrap();
            let expect = if i < count.min(4) { Some(i) } else { None };
            assert_eq!(hf::kept_shape_find(&entries, count, &q), expect);
        }
        let miss = [0x9999u64; 8];
        assert_eq!(hf::kept_shape_find(&entries, count, &miss), None);
    }
}

#[test]
fn root_collect_pairs_and_pack_constants_parity() {
    if !hf::supported() {
        return;
    }
    let mut roots = [0u64; 128];
    let mut mask = 0u64;
    for s in 0..64 {
        if s % 3 == 0 {
            roots[s * 2] = 1;
            roots[s * 2 + 1] = 0x5000_0000 + s as u64 * 8;
            mask |= 1u64 << s;
        } else if s % 5 == 0 {
            roots[s * 2] = 2;
            mask |= 1u64 << s; // wrong tag in mask: must be ignored
        }
    }
    for slot_first in [true, false] {
        let mut out = [0u64; 128];
        let n = unsafe { hf::root_collect_pairs_raw(roots.as_ptr(), mask, out.as_mut_ptr(), 64, slot_first) };
        let expected: Vec<(u64, u64)> = (0..64).filter(|s| s % 3 == 0).map(|s| (s as u64, 0x5000_0000 + s as u64 * 8)).collect();
        assert_eq!(n, expected.len());
        for (i, &(s, a)) in expected.iter().enumerate() {
            if slot_first {
                assert_eq!((out[i * 2], out[i * 2 + 1]), (s, a));
            } else {
                assert_eq!((out[i * 2], out[i * 2 + 1]), (a, s));
            }
        }
    }
    // Pack constants including odd length, empty length, and >64 clamp.
    let ids = [1u32, 3, 5, 9];
    let lens = [0u32, 5, 4, 2];
    let words: Vec<u32> = (10..21u32).collect();
    let mut os = [0u32; 32];
    let mut ov = [0u64; 32];
    let n = hf::root_pack_constants(&ids, &lens, &words, &mut os, &mut ov);
    assert_eq!(
        (0..n).map(|i| (os[i], ov[i])).collect::<Vec<_>>(),
        vec![
            (3, 64),
            (64, 10 | (11u64 << 32)),
            (65, 12 | (13u64 << 32)),
            (66, 14),
            (5, 67),
            (67, 15 | (16u64 << 32)),
            (68, 17 | (18u64 << 32)),
            (9, 69),
            (69, 19 | (20u64 << 32)),
        ]
    );
}

#[test]
fn indirect_span_overlap_and_merge_parity() {
    if !hf::supported() {
        return;
    }
    let starts = [10u64, 30, 50, 70, 90, 110, 130];
    let ends = [20u64, 40, 60, 80, 100, 120, 140];
    assert_eq!(hf::indirect_span_overlap(&starts, &ends, 20, 30), None);
    assert_eq!(hf::indirect_span_overlap(&starts, &ends, 25, 31), Some(1));
    assert_eq!(hf::indirect_span_overlap(&starts, &ends, 139, 150), Some(6));
    assert_eq!(hf::indirect_span_overlap(&starts, &ends, 140, 200), None);
    assert_eq!(hf::indirect_span_overlap(&starts, &ends, 50, 50), None);

    let ms = [0u64, 5, 10, 15, 25, 30, 40];
    let me = [10u64, 8, 10, 20, 30, 35, 50]; // [10,10) empty; [0,10)+[5,8)->[0,10); [25,30)+[30,35)->[25,35]
    let (mut os, mut oe) = ([0u64; 8], [0u64; 8]);
    let n = hf::indirect_span_merge(&ms, &me, &mut os, &mut oe);
    assert_eq!((&os[..n], &oe[..n]), (&[0, 15, 25, 40][..], &[10, 20, 35, 50][..]));
}
