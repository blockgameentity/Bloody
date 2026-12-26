//! `wave_scan.rs` against the reference: two console waves, each two 32-lane host subgroups.
use super::tests_lane_groups::{compare, program};
use crate::emitter::lane_exact::banks_enabled;
use crate::emitter::tests::{count, validate};
use crate::emitter::tests_valu::{V0, vop1, vop2};
use crate::emitter::tests_wave_scan::SCAN;
use victory_shader::native::NativeProgram;
use victory_spirv::ops::Op;

const MOV: u32 = 1;
const ADD: u32 = 0x25;

/// Turns the plan on for this process (nextest runs one test in each).
fn turn_on() {
    // SAFETY: nothing else in this process reads or writes the environment yet.
    unsafe { std::env::set_var("VICTORY_WAVE_SCAN", "1") };
}

/// `v5` = values whose sums pass 2^32, scratch registers with a word of their own, and EXEC.
fn inputs(lo: u32, hi: u32) -> Vec<u32> {
    let mut words = vop2(0x1a, 5, 128 + 26, V0); // v5 = v0 << 26
    words.extend(vop2(ADD, 5, V0 + 5, V0)); // v5 += v0
    words.extend(vop2(ADD, 5, 129, V0 + 5)); // v5 += 1
    words.extend(vop1(MOV, 2, V0));
    words.extend(vop1(MOV, 3, V0));
    words.extend(vop1(MOV, 12, 128));
    words.extend(vop1(MOV, 13, 128));
    words.extend([0xBEFE_03FF, lo, 0xBEFF_03FF, hi]); // s_mov_b32 exec_lo/exec_hi
    words
}

/// The result under EXEC (`v8`, through `v12`: the harness does not count a lane whose only store is the
/// first one) and in every lane (`v9`), and the word read from lane 31 (`v10`).
fn outputs() -> Vec<u32> {
    let mut words = vop1(MOV, 12, V0 + 2);
    words.push(0xBEFE_04C1); // s_mov_b64 exec, -1
    words.extend(vop1(MOV, 8, V0 + 12));
    words.extend(vop1(MOV, 9, V0 + 2));
    words.extend(vop1(MOV, 10, 10));
    words
}

fn one_scan(lo: u32, hi: u32) -> NativeProgram {
    program([inputs(lo, hi), SCAN.to_vec(), outputs()].concat(), true)
}

fn translate(p: &NativeProgram, host: u32) -> Vec<u8> {
    let module =
        victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(p))
            .expect("it translates");
    assert_eq!(validate(&module.spirv), None);
    module.spirv
}

#[test]
fn a_wave_scan_is_one_group_scan_and_one_exchange() {
    turn_on();
    let module = translate(&one_scan(0x0F0F_1234, 0x8000_0001), 32);
    assert_eq!(count(&module, Op::GroupNonUniformIAdd), 1);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
    assert_eq!(count(&module, Op::ControlBarrier), if banks_enabled() { 1 } else { 2 });
}

#[test]
fn a_wave_scan_stays_as_written_without_the_switch_or_on_a_whole_wave_host() {
    // SAFETY: as in `turn_on`.
    unsafe { std::env::remove_var("VICTORY_WAVE_SCAN") };
    let p = one_scan(u32::MAX, u32::MAX);
    assert_eq!(count(&translate(&p, 32), Op::GroupNonUniformIAdd), 0);
    turn_on();
    assert_eq!(count(&translate(&p, 64), Op::GroupNonUniformIAdd), 0);
}

#[test]
fn a_wave_scan_matches_the_console_under_any_exec() {
    turn_on();
    for (lo, hi) in [
        (u32::MAX, u32::MAX),
        (0, 0),
        (u32::MAX, 0),
        (0, u32::MAX),
        (1 << 31, 0),
        (0, 1),
        (0, 1 << 31),
        (1, 1 << 31),
        (0x5555_5555, 0xAAAA_AAAA),
        (0xFFFF_0000, 0x0000_FFFF),
        (0x8001_8001, 0x1234_5678),
    ] {
        let p = one_scan(lo, hi);
        assert_eq!(count(&translate(&p, 32), Op::GroupNonUniformIAdd), 1, "{lo:#x} {hi:#x}");
        compare(&p, &[8, 9, 10], 32);
    }
}

#[test]
fn two_wave_scans_that_share_their_scratch_match_the_console() {
    turn_on();
    let mut words = inputs(0x0FF0_00FF, 0xF000_1111);
    words.extend(SCAN);
    words.extend(vop1(MOV, 13, V0 + 2));
    words.extend(vop2(ADD, 5, V0 + 2, V0 + 5)); // the second scan sums the first one's results
    words.extend(SCAN);
    words.extend(outputs());
    words.extend(vop1(MOV, 11, V0 + 13));
    let p = program(words, true);
    assert_eq!(count(&translate(&p, 32), Op::GroupNonUniformIAdd), 2);
    compare(&p, &[8, 9, 10, 11], 32);
}

/// A step the plan refuses (row_shr:2 twice) keeps the shuffles and their answer.
#[test]
fn a_near_miss_still_matches_the_console() {
    turn_on();
    let mut scan = SCAN.to_vec();
    scan[5] = 0xFF09_1202;
    let p = program([inputs(u32::MAX, 0x00FF_FF00), scan, outputs()].concat(), true);
    assert_eq!(count(&translate(&p, 32), Op::GroupNonUniformIAdd), 0);
    compare(&p, &[8, 9, 10], 32);
}
