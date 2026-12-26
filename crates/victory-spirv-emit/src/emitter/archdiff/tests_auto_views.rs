//! The comparison of image writes sees a program that lost one of them.

use super::wg::WgVerdict;
use super::{archive, auto_views, wg_ab};

/// `module` without its `n`-th `OpImageWrite`.
fn without_write(module: &[u8], n: usize) -> Vec<u8> {
    let mut w: Vec<u32> = module.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut seen) = (5, 0);
    while at < w.len() {
        let len = (w[at] >> 16) as usize;
        if w[at] & 0xffff == 99 {
            if seen == n {
                w.drain(at..at + len);
                seen += 1;
                continue;
            }
            seen += 1;
        }
        at += len;
    }
    assert!(n < seen, "{seen} image writes");
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn a_lost_image_write_is_a_mismatch() {
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("ARCHDIFF_HASH", "e484f336e784b54e");
        std::env::set_var("ARCHDIFF_FLOATS", "1");
    }
    let Some(data) = archive::open() else { return };
    let e = &archive::compute(&data, "CS_AerialPerspectiveVolumes", 1)[0];
    let host = |run: &dyn Fn() -> Vec<u8>| victory_shader::emit::with_host_max_wave(32, run);
    let good = host(&|| crate::driver::translate_program(&e.program).expect("translates").spirv);
    // Seeds that take the way through the loops and the way past them.
    let against = |other: &[u8]| {
        (7..17).map(|seed| {
            assert!(auto_views::lay(&e.program, seed).0 >= 10);
            wg_ab::compare_sides(&e.program, seed, 32, &|_| {}, [Some(&good), Some(other)])
        }).collect::<Vec<_>>()
    };
    let same = against(&good);
    assert!(same.iter().all(|v| matches!(v, WgVerdict::Match { .. })), "{same:?}");
    assert!(same.iter().any(|v| matches!(v, WgVerdict::Match { stores: 320, .. })), "{same:?}");
    let differs = |m: &[u8]| against(m).iter().any(|v| matches!(v, WgVerdict::Mismatch(_)));
    // Ten stores, each as a uint and as a float write. The first five need a constant (+0xd0) that is not 0, the other five the
    // constant 0: floats never hold it, the small words do. The harness silences panics, so say which were missed.
    let lost: Vec<usize> = (0..10).filter(|&n| !differs(&without_write(&good, n))).collect();
    println!("first block, lost writes not seen: {lost:?}");
    assert!(lost.is_empty());
    // SAFETY: as above.
    unsafe {
        std::env::remove_var("ARCHDIFF_FLOATS");
    }
    super::fake::PATTERN.set(Some(&[0x3f80_0000, 2, 0x3f00_0000, 1, 0]));
    let seen = (10..20).filter(|&n| differs(&without_write(&good, n))).count();
    println!("second block, lost writes seen: {seen} of 10");
    assert!(seen >= 5);
}
