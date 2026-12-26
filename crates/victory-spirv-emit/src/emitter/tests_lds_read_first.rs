//! `VICTORY_LDS_READ_FIRST` (`lds_barrier/read_first.rs`): every lane of a console wave64 reads its neighbour's LDS word
//! before one of them writes, also as two 32-lane host halves (`ShallowWaterSim:CS_Sweep`).

use victory_spirv::ops::Op;

use super::tests::count;
use super::tests_lds_no_skip::{module, program, sums};

/// `lds[i] = i; s_barrier; v3 = lds[i ^ 32];` then `write`, with v1 the lane's own address and v4 zero.
fn reads_then(write: &[u32]) -> Vec<u32> {
    let mut w = vec![
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
        0xBF8A_0000, // s_barrier
        0x3A04_02FF, 0x0000_0080, // v_xor_b32 v2, 128, v1
        0x7E08_0280, // v_mov_b32 v4, 0
        0xD8D8_0000, 0x0300_0002, // ds_read_b32 v3, v2
    ];
    w.extend(write);
    w.push(0xBF81_0000);
    w
}

fn switch(on: bool) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LDS_READ_FIRST", if on { "1" } else { "0" }) };
}

fn ordered_with_the_switch(write: &[u32]) {
    let p = program(&reads_then(write), [64, 1, 1]);
    let console: Vec<u32> = (0..64).map(|i| i ^ 32).collect();
    switch(false);
    let (old, notes) = sums(&p, true, 32);
    assert!(old != console || !notes.is_empty(), "the race this is about");
    let before = count(&module(&p, true), Op::ControlBarrier);
    switch(true);
    let (new, notes) = sums(&p, true, 32);
    assert_eq!(new, console);
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(count(&module(&p, true), Op::ControlBarrier), before + 1);
    assert_eq!(sums(&p, true, 64).0, console, "control: a 64-lane host needs nothing");
}

#[test]
fn a_write_waits_for_the_other_halfs_reads() {
    ordered_with_the_switch(&[0xD834_0000, 0x0000_0401]); // ds_write_b32 v1, v4
}

/// The write lies behind a lane branch: the barrier stands before the branch, where every lane comes.
#[test]
fn a_write_on_a_divergent_path_waits_before_the_branch() {
    ordered_with_the_switch(&[0x7D88_00C0, 0xBF86_0002, 0xD834_0000, 0x0000_0401]); // if (64 > v0)
}

/// Reads alone, and a write the title's own barrier already orders, get nothing.
#[test]
fn nothing_is_added_without_a_write_after_a_read() {
    for tail in [&[][..], &[0xBF8A_0000, 0xD834_0000, 0x0000_0401]] {
        let p = program(&reads_then(tail), [64, 1, 1]);
        switch(false);
        let old = module(&p, true);
        switch(true);
        assert!(old == module(&p, true));
    }
}

/// `VICTORY_LDS_LOOP_BARRIERS` (`lds_barrier/loops.rs`): `for s0 in 0..4 { lds[i] = i + s0; v3 = lds[i ^ 32] }`. Lane 0
/// must read what lane 32 wrote in the same trip.
#[test]
fn a_loop_every_lane_runs_together_orders_its_phases() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x3A04_02FF, 0x0000_0080, // v_xor_b32 v2, 128, v1
        0xBE80_0380, // s_mov_b32 s0, 0
        0x4A0A_0000, // v_add_nc_u32 v5, s0, v0
        0xD834_0000, 0x0000_0501, // ds_write_b32 v1, v5
        0xD8D8_0000, 0x0300_0002, // ds_read_b32 v3, v2
        0x8100_8100, // s_add_i32 s0, s0, 1
        0xBF07_8400, // s_cmp_lg_u32 s0, 4
        0xBF85_FFF8, // s_cbranch_scc1 to the add
        0xBF81_0000,
    ];
    let p = program(&words, [64, 1, 1]);
    let console: Vec<u32> = (0..64).map(|i| (i ^ 32) + 3).collect();
    let run = |on: &str| {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_LDS_LOOP_BARRIERS", on) };
        sums(&p, true, 32)
    };
    let (old, notes) = run("0");
    assert!(old != console && !notes.is_empty(), "the race this is about: {old:?}");
    let (new, notes) = run("1");
    assert_eq!(new, console);
    assert!(notes.is_empty(), "{notes:?}");
}
