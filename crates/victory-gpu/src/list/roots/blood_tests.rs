use super::super::store::{Root, SLOTS, address_mask, collect_roots, collect_roots_masked};
use super::super::set::exclude_table_if_needed_for_test;
use super::set_test_override;

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        set_test_override(None);
    }
}

#[test]
fn root_repr_matches_blood_abi() {
    let r_none = Root::None;
    let r_addr = Root::Address(0x1234_5678_9abc_def0);
    let r_const = Root::Constants;
    let read = |r: &Root| -> [u64; 2] {
        // SAFETY: `Root` is `#[repr(C, u64)]` (16 bytes, verified by compile-time assert).
        unsafe { (r as *const Root as *const [u64; 2]).read() }
    };
    assert_eq!(read(&r_none)[0], 0);
    assert_eq!(read(&r_addr), [1, 0x1234_5678_9abc_def0]);
    assert_eq!(read(&r_const)[0], 2);
}

#[test]
fn root_mask_and_collect_parity_on_and_off() {
    let _g = Guard;
    let mut roots = [Root::None; SLOTS];
    for slot in [0usize, 1, 3, 7, 15, 22, 31, 32, 48, 62, 63] {
        roots[slot] = Root::Address(0x7000_0000 + (slot as u64) * 0x100);
    }
    for slot in [2usize, 8, 33, 61] {
        roots[slot] = Root::Constants;
    }
    let test_masks = [
        0u64,
        1u64,
        1u64 << 63,
        0xffff_ffff_ffff_ffff,
        (1u64 << 0) | (1u64 << 2) | (1u64 << 7) | (1u64 << 32) | (1u64 << 63),
    ];

    set_test_override(Some(false));
    let mask_off = address_mask(&roots);
    let col_off = collect_roots(&roots);
    let masked_off: Vec<_> = test_masks.iter().map(|&m| collect_roots_masked(&roots, m)).collect();

    set_test_override(Some(true));
    let mask_on = address_mask(&roots);
    let col_on = collect_roots(&roots);
    let masked_on: Vec<_> = test_masks.iter().map(|&m| collect_roots_masked(&roots, m)).collect();

    assert_eq!(mask_on, mask_off);
    assert_eq!(col_on, col_off);
    assert_eq!(masked_on, masked_off);
}

#[test]
fn recent_probe_and_victim_parity_on_and_off() {
    use crate::list::table_store::recent;
    let _g = Guard;
    let mut rng = 0xfeed_face_1234_5678u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    const TABLE_MASK: u64 = (1u64 << 35) - 1;
    for case in 0..512u64 {
        let mut keys = [0u64; 4];
        let mut frames = [0u32; 4];
        let frame = case.wrapping_mul(37) as u32;
        for w in 0..4 {
            keys[w] = match next() % 6 {
                0 => 0,
                _ => ((next() & TABLE_MASK) | 1) | (((next() & 0x1fff_ffff) | 1) << 35),
            };
            frames[w] = frame.wrapping_sub((next() % 300) as u32);
        }
        let qkey = match case % 4 {
            0 => keys[(case as usize) % 4],
            1 => (keys[(case as usize) % 4] & TABLE_MASK) | (((next() & 0x1fff_ffff) | 1) << 35),
            _ => ((next() & TABLE_MASK) | 1) | (((next() & 0x1fff_ffff) | 1) << 35),
        };
        let off = recent::probe_and_victim_ref(&keys, &frames, qkey, frame);
        let on = (
            victory_blood::root_args::recent_probe(&keys, &frames, qkey, frame),
            victory_blood::root_args::recent_victim(&keys, &frames, qkey, frame),
        );
        assert_eq!(on, off, "case {case} keys={keys:?} frames={frames:?} qkey={qkey:#x} frame={frame}");
    }
}

#[test]
fn write_gen_parity_on_and_off() {
    use crate::list::write_gen;
    let _g = Guard;
    let spans = [
        (0x5000_0000u64, 256u64),
        (0x5000_0fe0u64, 256 * 32u64),
        (0x5000_1000u64, 8192u64),
        (0x5000_0020u64, 0u64),
    ];
    for fine in [false, true] {
        set_test_override(Some(false));
        let off: Vec<_> = spans.iter().map(|&(t, b)| write_gen::write_gen_as_for_test(fine, t, b)).collect();
        set_test_override(Some(true));
        let on: Vec<_> = spans.iter().map(|&(t, b)| write_gen::write_gen_as_for_test(fine, t, b)).collect();
        assert_eq!(on, off, "fine={fine}");
    }
}

#[test]
fn exclude_cache_parity_on_and_off() {
    let _g = Guard;
    for on in [false, true] {
        set_test_override(Some(on));
        let mut cache = victory_blood::root_args::ExcludeCache::new();
        for i in 0..80u64 {
            let p0 = 0x100 + i;
            let p1 = p0 + (i & 1);
            assert!(!cache.probe(p0, p1) || i >= 4);
            cache.insert(p0, p1);
            assert!(cache.probe(p0, p1));
        }
        exclude_table_if_needed_for_test(0x5000_0000);
    }
}

#[test]
fn ra2_diff_hash_and_compute_dup_hit_parity() {
    let mut a = [Root::None; SLOTS];
    a[0] = Root::Address(0x1000_0000);
    a[17] = Root::Constants;
    a[63] = Root::Address(0x2000_0000);
    let mut b = a;
    assert_eq!(super::diff_mask_64(&a, &b), 0);
    let h0 = super::hash_64(&a);
    b[17] = Root::Address(0x3000_0000);
    b[42] = Root::Address(0x4000_0000);
    assert_eq!(super::diff_mask_64(&a, &b), (1u64 << 17) | (1u64 << 42));
    assert_ne!(h0, super::hash_64(&b));
}
