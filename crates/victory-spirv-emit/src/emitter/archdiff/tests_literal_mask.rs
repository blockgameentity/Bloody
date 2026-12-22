//! `literal_mask.rs` against the console reference: a `v_cndmask_b32` on a constant SGPR mask,
//! its result stored (a register nothing reads is not translated).

use super::run::{self, Verdict};
use super::tests_bounds::program;

#[test]
fn a_constant_mask_selects_by_the_lanes_bit() {
    let p = program(&[
        0xBE86_03FF, // s_mov_b32 s6, 0xaaaaaaaa
        0xAAAA_AAAA,
        0xBE87_03FF, // s_mov_b32 s7, 0xaaaaaaaa
        0xAAAA_AAAA,
        0xD501_0004, // v_cndmask_b32 v4, 0, v0, s[6:7]
        0x001A_0080,
    ]);
    let lanes = [1usize, 2, 33, 34];
    for lane in lanes {
        let v = run::compare(&p, 7, lane);
        println!("lane {lane}: {v:?}");
        assert!(matches!(v, Verdict::Match { stores, .. } if stores > 0), "lane {lane}: {v:?}");
    }
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LITERAL_MASK", "0") };
    // The test against zero takes the lanes the mask leaves out.
    let old = run::compare(&p, 7, 2);
    println!("old: {old:?}");
    assert!(matches!(old, Verdict::Mismatch(_)), "{old:?}");
}
