//! `v_readlane_b32` across the two host subgroups of a console wave64
//! (`lane_xchg.rs`): at a uniform point the exchange goes through workgroup
//! memory and two barriers; anywhere else the old answer stands.

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::{compute_module, count};
use super::tests_lane::try_compute;
use super::tests_valu::{V0, smov, vop1, vop3};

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

/// The loop shape of `CS_DefragHeap_ComputeRelocations`: inside a cycle no
/// barrier is uniform (each console wave may iterate its own number of times),
/// so the read is the bounded rendezvous: no shuffle, one entry barrier only
/// (counters zeroed), an arrival (`AtomicIAdd`) and an acquire poll
/// (`AtomicLoad`) per phase, a poll loop with an exit bound, and a valid module.
#[test]
fn readlane_63_in_a_loop_is_a_bounded_rendezvous() {
    let module = at_wave32(|| {
        let mut words = smov(0, 0);
        words.extend(vop3(0x360, 3, [V0 + 8, 128 + 63, 0]));
        words.push(0x8000_8100); // s_add_u32 s0, s0, 1
        words.push(0xBF07_8400); // s_cmp_lg_u32 s0, 4
        words.push(0xBF85_FFFB); // s_cbranch_scc1 -> the read
        words.push(0xBF81_0000);
        compute_module(&words, 16)
    });
    rendezvous_shape(&module);
}

/// The same read in straight line, in the rendezvous mode (`VICTORY_LANE_XCHG=rendezvous`;
/// the rendezvous too, since only `=1` asks for barriers).
#[test]
fn the_default_mode_uses_the_rendezvous_not_barriers() {
    let _guard = WAVE.lock();
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "rendezvous") };
    victory_shader::emit::set_host_max_wave(32);
    let mut words = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 16);
    victory_shader::emit::set_host_max_wave(0);
    rendezvous_shape(&module);
}

fn rendezvous_shape(module: &[u8]) {
    assert_eq!(count(module, Op::GroupNonUniformShuffle), 0);
    assert_eq!(count(module, Op::ControlBarrier), 1, "only the entry barrier");
    assert_eq!(count(module, Op::AtomicIAdd), 2, "an arrival per phase");
    assert_eq!(count(module, Op::AtomicLoad), 2, "a poll per phase");
    assert!(count(module, Op::LoopMerge) >= 2, "a bounded poll per phase");
    let bound = super::lane_rendezvous::SPIN_LIMIT;
    let has = |v: u32| {
        parse(module)
            .expect("parses")
            .iter()
            .any(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&v))
    };
    assert!(has(bound), "the poll is bounded");
    assert!(has(!63), "the slot read is in the invocation's own console wave");
}

/// `VICTORY_LANE_XCHG=0` restores the refusal by name.
#[test]
fn the_exchange_can_be_turned_off() {
    let _guard = WAVE.lock();
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "0") };
    victory_shader::emit::set_host_max_wave(32);
    let mut words = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
    words.push(0xBF81_0000);
    let err = try_compute(&words, 16).expect_err("refused");
    victory_shader::emit::set_host_max_wave(0);
    assert!(err.to_string().contains("of lane 63 on a host of 32-lane waves"));
}

/// The arrival counts the protocol waits for: a half arrives once per phase,
/// two phases per exchange, so exchange `n` is published at `4n+2` and
/// consumed at `4n+4`, and the next one starts above it.
#[test]
fn the_targets_climb_by_four_arrivals_an_exchange() {
    use super::lane_rendezvous::targets;
    for n in 0..1000 {
        let (published, consumed) = targets(n);
        assert_eq!(published, 2 * (2 * n + 1));
        assert_eq!(consumed, 2 * (2 * n + 2));
        assert_eq!(targets(n + 1).0, consumed + 2);
    }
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

fn translate32(words: &[u32]) -> Vec<u8> {
    let module = at_wave32(|| compute_module(words, 16));
    module
}

/// `v_readfirstlane_b32` on a split wave: the first active lane of the *whole*
/// console wave, so a rendezvous of the halves' summaries and no subgroup
/// broadcast (which would give the upper half its own first lane).
#[test]
fn readfirstlane_on_a_split_wave_is_a_rendezvous() {
    let mut words = vop1(0x002, 2, V0 + 8);
    words.push(0xBF81_0000);
    let module = translate32(&words);
    assert_eq!(count(&module, Op::GroupNonUniformBroadcastFirst), 2, "only the two elections");
    assert_eq!(count(&module, Op::AtomicIAdd), 2);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1, "the half's first lane");
}

/// A packed mask is already available in every lane.
#[test]
fn mbcnt_of_a_packed_word_needs_no_exchange() {
    let mut mask = smov(4, 1);
    mask.extend(vop3(0x365, 0, [4, 128, 0])); // v_mbcnt_lo_u32_b32 v0, s4, 0
    mask.push(0xBF81_0000);
    assert_eq!(count(&translate32(&mask), Op::AtomicIAdd), 0);
    let mut idiom = vop3(0x365, 0, [193, 128, 0]);
    idiom.push(0xBF81_0000);
    assert_eq!(count(&translate32(&idiom), Op::AtomicIAdd), 0);
}

#[test]
fn mbcnt_entry_exec_pair_avoids_ballots_and_exchange() {
    let mut words = vop3(0x365, 0, [126, 128, 0]);
    words.extend(vop3(0x366, 0, [127, V0, 0]));
    words.push(0xBF81_0000);
    let module = translate32(&words);
    for op in [Op::GroupNonUniformBallot, Op::AtomicIAdd, Op::BitCount] {
        assert_eq!(count(&module, op), 0);
    }
}

/// `s_bcnt1_i32_b64 s2, exec` counts the console wave: its own half's ballot
/// plus the other half's.
#[test]
fn bcnt1_of_exec_totals_both_halves() {
    let module = translate32(&[0xBE82_107E, 0xBF81_0000]);
    assert_eq!(count(&module, Op::AtomicIAdd), 2);
    assert_eq!(count(&module, Op::GroupNonUniformBallot), 1);
}

/// A lane read under a lane guard (a `v_cmpx` before it) still takes part with
/// every invocation: the module is valid and has the exchange, with no
/// shuffle.
#[test]
fn a_guarded_readlane_still_exchanges() {
    let mut words = vec![0x7DA8_00C0]; // v_cmpx_gt_u32 exec, 64, v0
    words.extend(vop3(0x360, 3, [V0 + 8, 128 + 5, 0]));
    words.push(0xBF81_0000);
    let module = translate32(&words);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
    assert_eq!(count(&module, Op::AtomicIAdd), 2);
}

/// The polls of all of an invocation's rendezvous waits share one budget
/// (`TOTAL_SPIN_LIMIT`): both bounds are in the module and the shared counter
/// is stored to inside the poll loop. `CS_DefragHeap_ComputeRelocations`
/// reads lane 63 in a look-back loop of up to 65,535 trips; with a partner
/// that never arrives each trip's two waits ran their whole bound.
#[test]
fn the_rendezvous_polls_share_a_total_budget() {
    use super::lane_rendezvous::{SPIN_LIMIT, TOTAL_SPIN_LIMIT};
    assert!(SPIN_LIMIT.saturating_mul(2) < TOTAL_SPIN_LIMIT);
    let module = at_wave32(|| {
        let mut words = smov(0, 0);
        words.extend(vop3(0x360, 3, [V0 + 8, 128 + 63, 0]));
        words.push(0x8000_8100); // s_add_u32 s0, s0, 1
        words.push(0xBF07_8400); // s_cmp_lg_u32 s0, 4
        words.push(0xBF85_FFFB); // s_cbranch_scc1 -> the read
        words.push(0xBF81_0000);
        compute_module(&words, 16)
    });
    let ins = parse(&module).expect("parses");
    let has = |v: u32| {
        ins.iter().any(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&v))
    };
    assert!(has(SPIN_LIMIT) && has(TOTAL_SPIN_LIMIT));
}

/// With `VICTORY_LANE_XCHG` unset a console wave64 that is the whole workgroup
/// (64 invocations) gets the exact exchange (`lane_exact.rs`): one workgroup
/// barrier per exchange (two banks) at a point every invocation reaches, no atomics and no poll.
#[test]
fn the_default_is_the_exact_barrier_exchange_not_the_rendezvous() {
    let _guard = WAVE.lock();
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_LANE_XCHG") };
    victory_shader::emit::set_host_max_wave(32);
    let mut words = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 16);
    victory_shader::emit::set_host_max_wave(0);
    // Two banks in turn (`VICTORY_XCHG_BANKS`, default): store, meet, read.
    assert_eq!(count(&module, Op::ControlBarrier), 1, "store, meet, read");
    assert_eq!(count(&module, Op::AtomicIAdd), 0, "no arrival counters");
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
}

/// A lane below 32 is read exactly too: the upper host half names the *lower*
/// half's lane 31 (the scan carry of `CS_GenerateShaderBinOffsets`, `0xd8`).
#[test]
fn readlane_31_is_exchanged_for_the_upper_half() {
    let _guard = WAVE.lock();
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe {
        std::env::remove_var("VICTORY_LANE_XCHG");
        std::env::set_var("VICTORY_LANE_EXACT", "all");
    }
    victory_shader::emit::set_host_max_wave(32);
    let mut words = vop3(0x360, 3, [V0 + 8, 128 + 31, 0]);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 16);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::ControlBarrier), 1);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0, "not the own half's lane 31");
}

/// `VICTORY_LANE_EXACT=0` restores the refusal by name.
#[test]
fn the_exact_exchange_can_be_turned_off() {
    let _guard = WAVE.lock();
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe {
        std::env::remove_var("VICTORY_LANE_XCHG");
        std::env::set_var("VICTORY_LANE_EXACT", "0");
    }
    victory_shader::emit::set_host_max_wave(32);
    let mut words = vop3(0x360, 3, [V0 + 8, 128 + 63, 0]);
    words.push(0xBF81_0000);
    let err = try_compute(&words, 16).expect_err("refused");
    victory_shader::emit::set_host_max_wave(0);
    assert!(err.to_string().contains("of lane 63 on a host of 32-lane waves"));
}

/// `s_ff1_i32_b64 s2, exec` names the first active lane of the *console* wave: on a split
/// wave the halves swap their own first lanes (the rendezvous' two arrivals), where each half
/// used to answer its own and both halves elected a lane for a once-per-wave atomic
/// (`DepthOfField:CS_TileClassificationNeighborhood3x3` doubled the heat-haze dispatch count,
/// `archdiff::tests_heat_haze`). A pair that is not `EXEC` is two dwords, no exchange.
#[test]
fn ff1_of_exec_is_the_console_waves_first_lane() {
    let module = translate32(&[0xBE82_147E, 0xBF81_0000]);
    assert_eq!(count(&module, Op::AtomicIAdd), 2, "one exchange");
    assert_eq!(count(&module, Op::GroupNonUniformBallot), 1);
    let pair = translate32(&[0xBE82_1404, 0xBF81_0000]);
    assert_eq!(count(&pair, Op::AtomicIAdd), 0);
}

/// The default (exact) exchange: a 64-thread program on a 32-lane host meets at a workgroup
/// barrier for the `s_ff1_i32_b64 exec` election; a wave64 host needs none.
#[test]
fn ff1_of_exec_exchanges_by_default_on_a_split_wave() {
    let _guard = WAVE.lock();
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_LANE_XCHG") };
    victory_shader::emit::set_host_max_wave(32);
    let split = compute_module(&[0xBE82_147E, 0xBF81_0000], 16);
    victory_shader::emit::set_host_max_wave(0);
    let whole = compute_module(&[0xBE82_147E, 0xBF81_0000], 16);
    assert!(count(&split, Op::ControlBarrier) >= 1, "the halves meet");
    assert_eq!(count(&whole, Op::ControlBarrier), 0);
}

#[test]
fn adjacent_readlanes_share_one_exact_barrier() {
    let _guard = WAVE.lock();
    // SAFETY: the lock is held; nextest runs each test in its own process.
    unsafe {
        std::env::remove_var("VICTORY_LANE_XCHG");
        std::env::remove_var("VICTORY_LANE_EXACT");
    }
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    words.extend(vop3(0x360, 2, [V0 + 8, 128 + 32, 0]));
    words.extend(vop3(0x360, 3, [V0 + 9, 128 + 33, 0]));
    words.extend(vop3(0x360, 4, [V0 + 10, 128 + 40, 0]));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 16);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::ControlBarrier), 1);
    assert_eq!(count(&module, Op::AtomicIAdd), 0);
}

