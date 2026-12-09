//! `v_readlane_b32` across the two host subgroups of a console wave64
//! (`lane_xchg.rs`): at a uniform point the exchange goes through workgroup
//! memory and two barriers; anywhere else the old answer stands.

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::{compute_module, count};
use super::tests_lane::try_compute;
use super::tests_valu::{V0, smov, vop3};

/// Serializes tests that set the process-wide host wave.
static WAVE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

fn at_wave32<T>(f: impl FnOnce() -> T) -> T {
    let _guard = WAVE.lock();
    // The exchange is opt-in (`VICTORY_LANE_XCHG=1`); these tests are about it.
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "1") };
    victory_shader::emit::set_host_max_wave(32);
    let out = f();
    victory_shader::emit::set_host_max_wave(0);
    out
}

/// `v_readlane_b32 s3, v8, 63` in straight-line code: the last lane of the
/// console wave lives in the other host subgroup for half the workgroup. The
/// word goes through shared memory between two uniform barriers, with no
/// shuffle and no refusal; the module validates (`compute_module` runs
/// `spirv-val`).
#[test]
fn readlane_63_at_a_uniform_point_is_a_shared_memory_exchange() {
    let module = at_wave32(|| {
        let mut words = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
        words.push(0xBF81_0000);
        compute_module(&words, 16)
    });
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
    assert_eq!(count(&module, Op::ControlBarrier), 2, "meet, read, meet");
    // Order: store (the own slot), barrier, load (the wave's lane), barrier.
    let ops: Vec<u32> = parse(&module)
        .expect("parses")
        .iter()
        .map(|i| i.op)
        .filter(|&op| {
            op == Op::Store as u32 || op == Op::ControlBarrier as u32 || op == Op::Load as u32
        })
        .collect();
    let first_barrier = ops.iter().position(|&o| o == Op::ControlBarrier as u32).unwrap();
    let last_barrier = ops.iter().rposition(|&o| o == Op::ControlBarrier as u32).unwrap();
    assert!(ops[..first_barrier].contains(&(Op::Store as u32)), "stored before meeting");
    assert!(
        ops[first_barrier..last_barrier].contains(&(Op::Load as u32)),
        "read between the barriers"
    );
}

/// The slot read is `(LocalInvocationIndex & ~63) + lane`: the constant `!63`
/// (a mask clearing the lane bits) and the lane's own `63` are both there, so a
/// lane of the *second* console wave of a 128-thread group reads its own wave.
#[test]
fn the_exchange_reads_the_lane_of_the_invocations_own_console_wave() {
    let module = at_wave32(|| {
        let mut words = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
        words.push(0xBF81_0000);
        compute_module(&words, 16)
    });
    let consts: Vec<u32> = parse(&module)
        .expect("parses")
        .iter()
        .filter(|i| i.op == Op::Constant as u32)
        .filter_map(|i| i.operands.get(2).copied())
        .collect();
    assert!(consts.contains(&!63u32), "wave base mask");
    assert!(consts.contains(&63), "lane within the wave");
}

/// A lane in an SGPR (`v_readlane_b32 s2, v0, s4`) is exchanged too, at a
/// uniform point, instead of being masked into the first host subgroup.
#[test]
fn a_dynamic_lane_is_exchanged_at_a_uniform_point() {
    let module = at_wave32(|| {
        let mut words = smov(4, 33);
        words.extend(vop3(0x360, 2, [V0, 4, 0]));
        words.push(0xBF81_0000);
        compute_module(&words, 8)
    });
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
    assert_eq!(count(&module, Op::ControlBarrier), 2);
}

/// Inside a loop no barrier is uniform (each console wave may iterate a
/// different number of times, as in `CS_DefragHeap_ComputeRelocations`), so
/// lane 63 is still refused by name.
#[test]
fn readlane_63_in_a_loop_is_still_refused() {
    let err = at_wave32(|| {
        let mut words = smov(0, 0);
        words.extend(vop3(0x360, 3, [V0 + 8, 128 + 63, 0]));
        words.push(0x8000_8100); // s_add_u32 s0, s0, 1
        words.push(0xBF07_8400); // s_cmp_lg_u32 s0, 4
        words.push(0xBF85_FFFB); // s_cbranch_scc1 -> the read
        words.push(0xBF81_0000);
        try_compute(&words, 16).expect_err("refused")
    });
    assert!(err.to_string().contains("of lane 63 on a host of 32-lane waves"));
}

/// A wave64 host, and `VICTORY_LANE_XCHG=0`, keep the old translation: one
/// shuffle and no barrier.
#[test]
fn a_wave64_host_needs_no_exchange() {
    let _guard = WAVE.lock();
    victory_shader::emit::set_host_max_wave(0);
    let mut words = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 16);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1);
    assert_eq!(count(&module, Op::ControlBarrier), 0);
}
