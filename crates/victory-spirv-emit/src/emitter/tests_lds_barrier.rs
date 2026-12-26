//! Split-wave Workgroup LDS barrier insertion tests (`lds_barrier`).
//!
//! Validates with `spirv-val` that:
//! 1. A 64-thread Wave64 compute shader on a Wave32 host (`host_max_wave = 32`)
//!    with `if (tid == 0) { lds[0] = 0; } atomicOr(lds[0], x); if (tid == 0) {
//!    out = lds[0]; }` receives uniform `OpControlBarrier(Workgroup, Workgroup,
//!    AcquireRelease | WorkgroupMemory)` between the 3 phases and NONE inside
//!    the divergent `if (tid == 0)` selections.
//! 2. A `<= 32`-thread shader or Wave64 host (`host_max_wave = 0` or `64`)
//!    receives NO extra barriers.
//! 3. Multi-block CFG branches (structured and state-machine) place barriers
//!    strictly at provably uniform reconvergence points and pass `spirv-val`.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::{count, validate};

/// Mutex serializing tests that mutate global `host_max_wave`.
static WAVE_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

fn with_host_wave<T>(wave: u32, f: impl FnOnce() -> T) -> T {
    let _guard = WAVE_LOCK.lock();
    let prev = victory_shader::emit::host_max_wave();
    victory_shader::emit::set_host_max_wave(wave);
    let out = f();
    victory_shader::emit::set_host_max_wave(prev);
    out
}

/// Encodes a DS instruction: opcode, `vdst`, `vaddr`, `data0`, `data1`, 16-bit offset.
fn ds(op: u32, vdst: u32, vaddr: u32, data0: u32, data1: u32, offset: u32) -> [u32; 2] {
    [
        0xD800_0000 | op << 18 | (offset >> 8) << 8 | (offset & 0xFF),
        vaddr | data0 << 8 | data1 << 16 | vdst << 24,
    ]
}

const DS_WRITE_B32: u32 = 0x0D;
const DS_OR_B32: u32 = 0x0A;
const DS_READ_B32: u32 = 0x36;

/// `COMPUTE_PGM_RSRC2`: thread id x in `v0`.
const RSRC2: u32 = 1 << 11;

fn make_cs(words: &[u32], threads: [u32; 3], wave64: bool) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: RSRC2, threads }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Builds the 3-phase single-block guarded LDS pattern:
///   if (v0 == 0) { lds[0] = 0; }
///   atomicOr(lds[0], 1);
///   if (v0 == 0) { v3 = lds[0]; }
fn three_phase_guarded_lds() -> Vec<u32> {
    let mut w = vec![
        0x7E02_0280, // v_mov_b32 v1, 0  (addr = 0)
        0x7E04_0280, // v_mov_b32 v2, 0  (init value = 0)
        0x7E08_0281, // v_mov_b32 v4, 1  (or bit = 1)
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBEBE_246A, // s_and_saveexec_b64 s[62:63], vcc
    ];
    w.extend(ds(DS_WRITE_B32, 0, 1, 2, 0, 0)); // ds_write_b32 v1, v2
    w.push(0xBEFE_043E); // s_mov_b64 exec, s[62:63]
    w.extend(ds(DS_OR_B32, 0, 1, 4, 0, 0)); // ds_or_b32 v1, v4
    w.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBEBE_246A, // s_and_saveexec_b64 s[62:63], vcc
    ]);
    w.extend(ds(DS_READ_B32, 3, 1, 0, 0, 0)); // ds_read_b32 v3, v1
    w.extend([
        0xBEFE_043E, // s_mov_b64 exec, s[62:63]
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// Builds the same 3-phase pattern using explicit CFG branches (`s_cbranch_execz`):
///   block 0: if (v0 != 0) goto block 2; else goto block 1
///   block 1: ds_write_b32 lds[0], 0; goto block 2
///   block 2: ds_or_b32 lds[0], 1; if (v0 != 0) goto block 4; else goto block 3
///   block 3: ds_read_b32 v3, lds[0]; goto block 4
///   block 4: s_endpgm
fn three_phase_branched_lds() -> Vec<u32> {
    let mut w = vec![
        0x7E02_0280, // 0: v_mov_b32 v1, 0
        0x7E04_0280, // 1: v_mov_b32 v2, 0
        0x7E08_0281, // 2: v_mov_b32 v4, 1
        0x7D84_0080, // 3: v_cmp_eq_u32 vcc, 0, v0
        0xBEBE_246A, // 4: s_and_saveexec_b64 s[62:63], vcc
        0xBF88_0002, // 5: s_cbranch_execz +2 -> 8 (skip 2-dword ds_write_b32)
    ];
    w.extend(ds(DS_WRITE_B32, 0, 1, 2, 0, 0)); // 6..7: ds_write_b32 v1, v2
    w.push(0xBEFE_043E); // 8: s_mov_b64 exec, s[62:63]
    w.extend(ds(DS_OR_B32, 0, 1, 4, 0, 0)); // 9..10: ds_or_b32 v1, v4
    w.extend([
        0x7D84_0080, // 11: v_cmp_eq_u32 vcc, 0, v0
        0xBEBE_246A, // 12: s_and_saveexec_b64 s[62:63], vcc
        0xBF88_0002, // 13: s_cbranch_execz +2 -> 16 (skip 2-dword ds_read_b32)
    ]);
    w.extend(ds(DS_READ_B32, 3, 1, 0, 0, 0)); // 14..15: ds_read_b32 v3, v1
    w.extend([
        0xBEFE_043E, // 16: s_mov_b64 exec, s[62:63]
        0xBF81_0000, // 17: s_endpgm
    ]);
    w
}

/// Checks that every `OpControlBarrier` in `module` is at selection depth 0
/// (never inside an `OpSelectionMerge` branch) and returns `(depth, op_index)`
/// for each barrier plus the positions of `OpStore` (Workgroup), `OpAtomicOr`,
/// and `OpLoad` (Workgroup).
fn check_barriers_outside_selections(module: &[u8]) -> (Vec<usize>, Vec<usize>) {
    let insts = parse(module).expect("valid SPIR-V");
    let mut active_merges: Vec<u32> = Vec::new();
    let mut pending_merge: Option<u32> = None;
    let mut barrier_indices = Vec::new();
    let mut barrier_depths = Vec::new();
    for (idx, inst) in insts.iter().enumerate() {
        if inst.op == Op::Label as u32 {
            let lbl = inst.operands[0];
            while active_merges.last() == Some(&lbl) {
                active_merges.pop();
            }
        } else if inst.op == Op::SelectionMerge as u32 {
            pending_merge = Some(inst.operands[0]);
        } else if inst.op == Op::BranchConditional as u32 {
            if let Some(m) = pending_merge.take() {
                active_merges.push(m);
            }
        } else if inst.op == Op::ControlBarrier as u32 {
            barrier_indices.push(idx);
            barrier_depths.push(active_merges.len());
        }
    }
    (barrier_indices, barrier_depths)
}

#[test]
fn split_wave_64_thread_lds_inserts_uniform_barriers_between_phases() {
    let program = make_cs(&three_phase_guarded_lds(), [64, 1, 1], true);
    let translated = with_host_wave(32, || {
        crate::driver::translate_program(&program).expect("translates")
    });
    if let Some(err) = validate(&translated.spirv) {
        panic!("spirv-val failed: {err}");
    }
    assert_eq!(
        count(&translated.spirv, Op::ControlBarrier),
        2,
        "expected 2 uniform barriers between init, atomicOr, and read phases"
    );
    let (indices, depths) = check_barriers_outside_selections(&translated.spirv);
    assert_eq!(indices.len(), 2);
    assert_eq!(
        depths,
        vec![0, 0],
        "no OpControlBarrier may appear inside a divergent if (tid == 0) selection"
    );
    // Verify ordering: OpAtomicOr sits strictly between Barrier #1 and Barrier #2.
    let insts = parse(&translated.spirv).expect("valid SPIR-V");
    let atomic_idx = insts
        .iter()
        .position(|i| i.op == Op::AtomicOr as u32)
        .expect("OpAtomicOr present");
    assert!(
        indices[0] < atomic_idx && atomic_idx < indices[1],
        "barriers ({indices:?}) must bracket OpAtomicOr ({atomic_idx})"
    );
}

#[test]
fn no_extra_barriers_for_32_threads_or_wave64() {
    let words = three_phase_guarded_lds();
    // 1. <= 32 threads on Wave32 host: single warp, no split-wave barrier needed.
    let p32 = make_cs(&words, [32, 1, 1], true);
    let t32 = with_host_wave(32, || crate::driver::translate_program(&p32).expect("translates"));
    if let Some(err) = validate(&t32.spirv) {
        panic!("32-thread spirv-val failed: {err}");
    }
    assert_eq!(count(&t32.spirv, Op::ControlBarrier), 0);

    // 2. host_max_wave == 0 (unspecified -> assume Wave64): no extra barriers.
    let p64 = make_cs(&words, [64, 1, 1], true);
    let t0 = with_host_wave(0, || crate::driver::translate_program(&p64).expect("translates"));
    assert_eq!(count(&t0.spirv, Op::ControlBarrier), 0);

    // 3. host_max_wave == 64 (native Wave64 host): no extra barriers.
    let t64 = with_host_wave(64, || crate::driver::translate_program(&p64).expect("translates"));
    assert_eq!(count(&t64.spirv, Op::ControlBarrier), 0);
}

#[test]
fn split_wave_branched_cfg_places_barriers_at_uniform_reconvergence() {
    let program = make_cs(&three_phase_branched_lds(), [8, 8, 1], true);
    let translated = with_host_wave(32, || {
        crate::driver::translate_program(&program).expect("translates")
    });
    if let Some(err) = validate(&translated.spirv) {
        panic!("branched spirv-val failed: {err}");
    }
    assert_eq!(
        count(&translated.spirv, Op::ControlBarrier),
        2,
        "expected 2 uniform barriers at reconvergence block 2 (entry and exit)"
    );
    let (_, depths) = check_barriers_outside_selections(&translated.spirv);
    assert_eq!(
        depths,
        vec![0, 0],
        "barriers must be outside divergent branches"
    );
}

#[test]
fn no_barrier_inside_divergent_loop_and_reconvergence_gets_uniform_barrier() {
    // Block 0: if (v0 == 0) ds_write_b32 lds[0], 0; jump to loop header (block 1)
    // Block 1 (loop): v4 = v4 + 1; ds_or_b32 lds[0], 1; v_cmp_gt_i32 vcc, 2, v4; s_cbranch_vccnz block 1
    // Block 2 (reconvergence, post-dominates 0, not in cycle): ds_read_b32 v3, lds[0]; s_endpgm
    let mut w = vec![
        0x7E02_0280, // 0: v_mov_b32 v1, 0
        0x7E04_0280, // 1: v_mov_b32 v2, 0
        0x7E08_0280, // 2: v_mov_b32 v4, 0
        0x7E0A_0281, // 3: v_mov_b32 v5, 1
        0x7D84_0080, // 4: v_cmp_eq_u32 vcc, 0, v0
        0xBEBE_246A, // 5: s_and_saveexec_b64 s[62:63], vcc
    ];
    w.extend(ds(DS_WRITE_B32, 0, 1, 2, 0, 0)); // 6..7: ds_write_b32 v1, v2
    w.push(0xBEFE_043E); // 8: s_mov_b64 exec, s[62:63]
    // Loop header (word 9):
    w.push(0x4A08_0881); // 9: v_add_nc_u32 v4, 1, v4
    w.extend(ds(DS_OR_B32, 0, 1, 5, 0, 0)); // 10..11: ds_or_b32 v1, v5
    w.push(0x7D08_0882); // 12: v_cmp_gt_i32 vcc, 2, v4
    w.push(0xBF87_FFFB); // 13: s_cbranch_vccnz -5 -> word 9
    // Reconvergence block (word 14):
    w.extend(ds(DS_READ_B32, 3, 1, 0, 0, 0)); // 14..15: ds_read_b32 v3, v1
    w.push(0xBF81_0000); // 16: s_endpgm

    let program = make_cs(&w, [64, 1, 1], true);
    let translated = with_host_wave(32, || {
        crate::driver::translate_program(&program).expect("translates")
    });
    if let Some(err) = validate(&translated.spirv) {
        panic!("loop spirv-val failed: {err}");
    }
    let insts = parse(&translated.spirv).expect("valid SPIR-V");
    // Verify NO OpControlBarrier sits inside the loop body (between OpLoopMerge
    // and its merge label).
    let mut loop_merge: Option<u32> = None;
    let mut in_loop = false;
    let mut barriers_outside = 0usize;
    for inst in &insts {
        if inst.op == Op::Label as u32 && Some(inst.operands[0]) == loop_merge {
            in_loop = false;
            loop_merge = None;
        } else if inst.op == Op::LoopMerge as u32 {
            loop_merge = Some(inst.operands[0]);
            in_loop = true;
        } else if inst.op == Op::ControlBarrier as u32 {
            assert!(!in_loop, "OpControlBarrier must NEVER be emitted inside a loop");
            barriers_outside += 1;
        }
    }
    assert_eq!(
        barriers_outside, 2,
        "expected 2 uniform barriers: before loop (after init) and after loop (before read)"
    );
}

#[test]
fn state_machine_compute_s_barrier_and_lds_has_zero_barriers_in_switch_cases() {
    // Irreducible CFG (two-entry loop {Block 1, Block 2}) forcing state-machine
    // mode, with divergent-length paths to an explicit `s_barrier` (Block 3)
    // AND split-wave LDS accesses (Blocks 1, 2, 3, 4).
    let mut w = vec![
        0x7E02_0280, // 0: v_mov_b32 v1, 0
        0x7E04_0280, // 1: v_mov_b32 v2, 0
        0x7E08_0280, // 2: v_mov_b32 v4, 0
        0x7E0A_0281, // 3: v_mov_b32 v5, 1
        0x7D84_0080, // 4: v_cmp_eq_u32 vcc, 0, v0
        0xBF87_0004, // 5: s_cbranch_vccnz +4 -> word 10 (Block 2)
        // Block 1 (word 6..9):
        0x4A08_0881, // 6: v_add_nc_u32 v4, 1, v4
    ];
    w.extend(ds(DS_WRITE_B32, 0, 1, 2, 0, 0)); // 7..8: ds_write_b32 v1, v2
    w.push(0xBF87_0005); // 9: s_cbranch_vccnz +5 -> word 15 (Block 3)
    // Block 2 (word 10..14):
    w.extend(ds(DS_OR_B32, 0, 1, 5, 0, 0)); // 10..11: ds_or_b32 v1, v5
    w.extend([
        0x4A08_0881, // 12: v_add_nc_u32 v4, 1, v4
        0x7D08_0882, // 13: v_cmp_gt_i32 vcc, 2, v4
        0xBF87_FFF7, // 14: s_cbranch_vccnz -9 -> word 6 (Block 1)
    ]);
    // Block 3 (word 15..17, uniform reconvergence with explicit s_barrier):
    w.extend(ds(DS_WRITE_B32, 0, 1, 5, 0, 0)); // 15..16: ds_write_b32 v1, v5
    w.push(0xBF8A_0000); // 17: s_barrier
    // Block 4 (word 18..22, uniform block with intra-block atomic + read):
    w.extend(ds(DS_OR_B32, 0, 1, 5, 0, 0)); // 18..19: ds_or_b32 v1, v5
    w.extend(ds(DS_READ_B32, 3, 1, 0, 0, 0)); // 20..21: ds_read_b32 v3, v1
    w.push(0xBF81_0000); // 22: s_endpgm

    let program = make_cs(&w, [64, 1, 1], true);
    let translated = with_host_wave(32, || {
        crate::driver::translate_program(&program).expect("translates")
    });
    if let Some(err) = validate(&translated.spirv) {
        panic!("state-machine spirv-val failed: {err}");
    }
    assert_eq!(
        count(&translated.spirv, Op::Switch),
        1,
        "irreducible CFG must emit state-machine OpSwitch"
    );

    // Walk instructions tracking whether we are inside the OpSwitch's
    // selection construct (from OpSwitch until its OpSelectionMerge label).
    let insts = parse(&translated.spirv).expect("valid SPIR-V");
    let mut pending_merge: Option<u32> = None;
    let mut switch_merge: Option<u32> = None;
    let mut barriers_in_switch = 0usize;
    let mut barriers_in_plain = 0usize;
    for inst in &insts {
        if inst.op == Op::Label as u32 {
            let lbl = inst.operands[0];
            if switch_merge == Some(lbl) {
                switch_merge = None;
            }
        } else if inst.op == Op::SelectionMerge as u32 {
            pending_merge = Some(inst.operands[0]);
        } else if inst.op == Op::Switch as u32 {
            switch_merge = pending_merge.take();
        } else if inst.op == Op::BranchConditional as u32 {
            pending_merge = None;
        } else if inst.op == Op::ControlBarrier as u32 {
            if switch_merge.is_some() {
                barriers_in_switch += 1;
            } else {
                barriers_in_plain += 1;
            }
        }
    }
    assert_eq!(
        barriers_in_switch, 0,
        "must emit 0 OpControlBarrier inside OpSwitch cases"
    );
    assert_eq!(
        barriers_in_plain, 3,
        "clear, tally and read must finish before the next phase of compute_sync_step"
    );
}


/// An early exit on a workgroup-uniform scalar test (`s_cmp_eq_u32 s2, 0; s_cbranch_scc1 end`) keeps
/// the blocks behind it from post-dominating the entry. They are still reached by every invocation
/// or by none, so the write-then-read phases there get their barrier (vodka's lens-flare mip chains,
/// `CS_GeneratePowerOfTwoMips`: archdiff `ub:race` at host 32 before, none after).
#[test]
fn a_uniform_scalar_early_exit_does_not_lose_the_lds_barrier() {
    let mut w = vec![
        0xBF06_8002, // 0: s_cmp_eq_u32 s2, 0
        0xBF85_0006, // 1: s_cbranch_scc1 +6 -> 8 (s_endpgm)
        0x7E02_0280, // 2: v_mov_b32 v1, 0
        0x7E04_0280, // 3: v_mov_b32 v2, 0
    ];
    w.extend(ds(DS_WRITE_B32, 0, 1, 2, 0, 0)); // 4..5: ds_write_b32 v1, v2
    w.extend(ds(DS_READ_B32, 3, 1, 0, 0, 0)); // 6..7: ds_read_b32 v3, v1
    w.push(0xBF81_0000); // 8: s_endpgm
    let mut program = make_cs(&w, [64, 1, 1], true);
    // Eight user SGPRs: s2 is a workgroup-uniform input.
    program.io = StageIo::Cs(ComputeIo { rsrc2: RSRC2 | 8 << 1, threads: [64, 1, 1] });
    let translated = with_host_wave(32, || crate::driver::translate_program(&program).expect("translates"));
    if let Some(err) = validate(&translated.spirv) {
        panic!("spirv-val failed: {err}");
    }
    assert_eq!(count(&translated.spirv, Op::ControlBarrier), 1, "write and read are one barrier apart");
    // (It sits inside the selection of the uniform branch, which every invocation takes alike.)
}

/// The barriers in loops that `lds_barrier/loops.rs` adds where the tile rule does not apply, off: these tests are
/// about the tile rule (`other_loops_get_barriers_every_lane_meets` has the default).
fn tile_rule_only() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LDS_LOOP_BARRIERS", "0") };
}

/// One block writes a shared tile. A self-loop reads it twice, then the
/// outer latch either starts a fresh tile or returns.
fn tiled_loop() -> Vec<u32> {
    let mut w = vec![
        0x3402_0282, // 0: v_lshlrev_b32 v1, 2, v0
        0xBE84_0380, // 1: s_mov_b32 s4, 0
    ];
    w.extend(ds(DS_WRITE_B32, 0, 1, 0, 0, 0)); // 2..3
    w.push(0xBE85_0380); // 4: s_mov_b32 s5, 0
    w.extend(ds(DS_READ_B32, 3, 1, 0, 0, 0)); // 5..6
    w.extend([
        0x8005_8105, // 7: s_add_u32 s5, s5, 1
        0xBF0A_8205, // 8: s_cmp_lt_u32 s5, 2
        0xBF85_FFFB, // 9: s_cbranch_scc1 -> 5
        0x8004_8104, // 10: s_add_u32 s4, s4, 1
        0xBF0A_8204, // 11: s_cmp_lt_u32 s4, 2
        0xBF85_FFF5, // 12: s_cbranch_scc1 -> 2
        0xBF81_0000, // 13: s_endpgm
    ]);
    w
}

fn tile_barriers(code: &[u32], group: [u32; 3], host: u32) -> usize {
    let t = with_host_wave(host, || crate::driver::translate_program(&make_cs(code, group, true)).unwrap());
    assert_eq!(validate(&t.spirv), None);
    count(&t.spirv, Op::ControlBarrier)
}

#[test]
fn shared_tile_brackets_read_loop_only_on_a_split_console_wave() {
    tile_rule_only();
    let words = tiled_loop();
    assert_eq!(tile_barriers(&words, [8, 8, 1], 32), 2);
    assert_eq!(tile_barriers(&words, [8, 8, 1], 64), 0);
    assert_eq!(tile_barriers(&words, [8, 4, 1], 32), 0);
    assert_eq!(tile_barriers(&words, [8, 16, 1], 32), 0);
}

#[test]
fn shared_tile_rejects_nonuniform_inner_or_outer_backedge() {
    tile_rule_only();
    for compare in [8, 11] {
        let mut words = tiled_loop();
        // An uninitialized system SGPR is not a uniform trip bound.
        words[compare] = (words[compare] & !0xff00) | 0x1a00;
        assert_eq!(tile_barriers(&words, [8, 8, 1], 32), 0, "compare at {compare}");
    }
}

#[test]
fn shared_tile_barriers_surround_the_read_loop() {
    let program = make_cs(&tiled_loop(), [8, 8, 1], true);
    let t = with_host_wave(32, || crate::driver::translate_program(&program).unwrap());
    let insts = parse(&t.spirv).unwrap();
    let positions = |op: Op| insts.iter().enumerate().filter(|(_, i)| i.op == op as u32)
        .map(|(i, _)| i).collect::<Vec<_>>();
    let barriers = positions(Op::ControlBarrier);
    let loops = positions(Op::LoopMerge);
    assert_eq!(barriers.len(), 2);
    assert_eq!(loops.len(), 2);
    let inner = loops[1];
    let end = insts[inner].operands[0];
    let merge = positions(Op::Label).into_iter().find(|&at| insts[at].operands[0] == end).unwrap();
    assert!(loops[0] < barriers[0] && barriers[0] < inner && inner < merge && merge < barriers[1]);
}

#[test]
fn divergent_prior_trips_cannot_share_the_tile_loop_budget() {
    tile_rule_only();
    // Prepend a second scalar counter loop. Its bound is either 2 or the
    // uninitialized system SGPR s26, which may differ between subgroups.
    for (cmp, expected) in [(0xBF0A_8206, 2), (0xBF0A_1A06, 0)] {
        let mut words = vec![0xBE86_0380, 0x8006_8106, cmp, 0xBF85_FFFD];
        words.extend(tiled_loop());
        assert_eq!(tile_barriers(&words, [8, 8, 1], 32), expected, "{cmp:x}");
    }
}

#[test]
fn reloaded_bound_can_alias_a_tile_producer_store() {
    use victory_shader::native::{RootParam, RootType};
    for store in [false, true] {
        let mut words = tiled_loop();
        words[11] = 0xBF0A_0804; // s_cmp_lt_u32 s4, s8
        words[12] -= if store { 4 } else { 2 }; // include the new load and optional store in the loop
        words.splice(11..11, [0xF408_0201, 0xFA00_0020]); // s_load_dwordx4 s[8:11], s[2:3], 0x20
        if store {
            // Write a UAV in the same loop. A distinct descriptor is not
            // by itself proof that the underlying memory cannot alias.
            words.splice(4..4, [0xE210_2000, 0x8003_0000]); // buffer_store_format_d16_x v0, v0, s[12:15], 0 idxen
        }
        let mut code = vec![0xF408_0301, 0xFA00_0040]; // s_load_dwordx4 s[12:15], s[2:3], 0x40
        code.extend(words);
        let mut p = make_cs(&code, [8, 8, 1], true);
        p.io = StageIo::Cs(ComputeIo { rsrc2: RSRC2 | 4 << 1, threads: [8, 8, 1] });
        p.layout = vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 0 }];
        let t = with_host_wave(32, || crate::driver::translate_program(&p).unwrap());
        assert_eq!(validate(&t.spirv), None);
        assert_eq!(count(&t.spirv, Op::ControlBarrier), if store { 0 } else { 2 });
    }
}

/// A trip bound out of a constant buffer beside a store: the halves agree on it (one exchange more), and the tile
/// keeps its two barriers.
#[test]
fn a_loaded_tile_bound_is_agreed_on_with_no_skip() {
    use victory_shader::native::{RootParam, RootType};
    let mut words = tiled_loop();
    words[11] = 0xBF0A_0804; // s_cmp_lt_u32 s4, s8
    words[12] -= 2;
    words.splice(4..4, [0xE210_2000, 0x8003_0000]); // buffer_store_format_d16_x v0, v0, s[12:15], 0 idxen
    // s_load_dwordx4 s[12:15], s[2:3], 0x40; s_buffer_load_dword s8, s[12:15], 0x10
    let mut code = vec![0xF408_0301, 0xFA00_0040, 0xF420_0206, 0xFA00_0010];
    code.extend(words);
    let mut p = make_cs(&code, [8, 8, 1], true);
    p.io = StageIo::Cs(ComputeIo { rsrc2: RSRC2 | 4 << 1, threads: [8, 8, 1] });
    p.layout = vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 0 }];
    for (on, barriers) in [("0", 2), ("1", 3)] {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_LDS_NO_SKIP", on) };
        let t = with_host_wave(32, || crate::driver::translate_program(&p).unwrap());
        assert_eq!(validate(&t.spirv), None);
        assert_eq!(count(&t.spirv, Op::ControlBarrier), barriers, "VICTORY_LDS_NO_SKIP={on}");
    }
}

#[test]
fn disabling_tile_sync_reproduces_the_original_emission() {
    tile_rule_only();
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LDS_TILE_LOOP", "0") };
    let n = tile_barriers(&tiled_loop(), [8, 8, 1], 32);
    unsafe { std::env::remove_var("VICTORY_LDS_TILE_LOOP") };
    assert_eq!(n, 0);
}

/// The shapes the tile rule refuses, with `VICTORY_LDS_LOOP_BARRIERS` at its default: a barrier only in a loop the
/// whole workgroup goes round together, never in one bounded by a word lanes may disagree on (s26).
#[test]
fn other_loops_get_barriers_every_lane_meets() {
    let unknown = |at: usize| {
        let mut words = tiled_loop();
        words[at] = (words[at] & !0xff00) | 0x1a00;
        words
    };
    assert_eq!(tile_barriers(&unknown(11), [8, 8, 1], 32), 0, "the outer loop's trips differ");
    // The inner loop's trips differ: the barriers are the outer loop's, around it.
    let program = make_cs(&unknown(8), [8, 8, 1], true);
    let t = with_host_wave(32, || crate::driver::translate_program(&program).unwrap());
    let insts = parse(&t.spirv).unwrap();
    let positions = |op: Op| (0..insts.len()).filter(|&i| insts[i].op == op as u32).collect::<Vec<_>>();
    let (barriers, loops) = (positions(Op::ControlBarrier), positions(Op::LoopMerge));
    let merge = |at: usize| positions(Op::Label).into_iter().find(|&l| insts[l].operands[0] == insts[at].operands[0]).unwrap();
    assert_eq!((barriers.len(), loops.len()), (2, 2));
    assert!(barriers.iter().all(|&b| !(loops[1]..merge(loops[1])).contains(&b)), "{barriers:?} {loops:?}");
}
