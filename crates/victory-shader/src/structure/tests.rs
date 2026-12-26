use super::*;
use crate::ir;

const S_ENDPGM: u32 = 0xBF81_0000;

fn build(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ir::build(&code, wave64, 256).unwrap()
}

fn guarded(s: &Structured) -> usize {
    s.guards.iter().flatten().filter(|g| g.is_some()).count()
}

#[test]
fn divergent_if_becomes_a_lane_branch() {
    let p = build(
        &[
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE80_3C6A, // s_and_saveexec_b32 s0, vcc_lo
            0xBF88_0001, // s_cbranch_execz -> 16
            0x7E02_0280, // v_mov_b32 v1, 0
            0x887E_007E, // 16: s_or_b32 exec_lo, exec_lo, s0
            0x7E04_0280, // v_mov_b32 v2, 0
            S_ENDPGM,
        ],
        false,
    );
    let s = structure(&p).unwrap();
    let LaneExit::Branch {
        when,
        taken: 2,
        not_taken: 1,
    } = s.exits[0]
    else {
        panic!("{:?}", s.exits)
    };
    // Skipped exactly where the compare fails.
    let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
    assert_eq!(
        s.bools.node(when),
        Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
    );
    assert_eq!(guarded(&s), 0, "{:?}", s.guards);
}

#[test]
fn exec_narrowed_without_a_branch_leaves_a_guard() {
    let p = build(
        &[
            0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            S_ENDPGM,
        ],
        true,
    );
    let s = structure(&p).unwrap();
    assert_eq!(s.guards[0][0], None, "the compare runs in every lane");
    let g = s.guards[0][1].expect("guard");
    assert!(matches!(s.bools.support(g)[..], [Atom::Lane(_)]));
}

#[test]
fn divergent_loop_exits_per_lane() {
    let p = build(
        &[
            0xBE82_0480, // s_mov_b64 s[2:3], 0
            0x4A00_0081, // 4: v_add_nc_u32 v0, 1, v0
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
            0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
            0xBF89_FFFB, // s_cbranch_execnz -> 4
            0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
            0x7E02_0280, // v_mov_b32 v1, 0
            S_ENDPGM,
        ],
        true,
    );
    let s = structure(&p).unwrap();
    assert_eq!(guarded(&s), 0, "{:?}", s.guards);
    let LaneExit::Branch {
        when,
        taken: 1,
        not_taken: 2,
    } = s.exits[1]
    else {
        panic!("{:?}", s.exits)
    };
    // Back while the lane's compare fails.
    assert!(matches!(
        s.bools.node(when),
        Some((Atom::Lane(_), Bool::TRUE, Bool::FALSE))
    ));
}

#[test]
fn scalar_branches_stay_uniform() {
    let p = build(
        &[
            0xBF06_0100, // s_cmp_eq_u32 s0, s1
            0xBF85_0001, // s_cbranch_scc1 -> 12
            0x7E02_0280, // v_mov_b32 v1, 0
            S_ENDPGM,    // 12
        ],
        true,
    );
    let s = structure(&p).unwrap();
    let LaneExit::Branch { when, .. } = s.exits[0] else {
        panic!()
    };
    assert!(matches!(s.bools.support(when)[..], [Atom::Uniform(_)]));
    assert_eq!(guarded(&s), 0);
}

#[test]
fn a_meet_only_costs_what_its_constraints_share() {
    // `wide` is the parity of 40 atoms: no assignment of them decides it
    // early, so a search that enumerates them spends 2^40. The two `narrow`
    // constraints contradict each other without touching any of them, and
    // the answer is that contradiction, not the enumeration.
    let mut b = Bools::new();
    let mut wide = Bool::FALSE;
    for i in 0..40 {
        let atom = b.atom(Atom::Lane(Value(i)), 0);
        wide = b.xor(wide, atom);
    }
    let narrow = b.atom(Atom::Lane(Value(40)), 0);
    assert!(!b.meet(&[(wide, true), (narrow, true), (narrow, false)]));
    // The same two without the contradiction still meet, as does `wide`.
    assert!(b.meet(&[(wide, true), (narrow, true)]));
    assert!(b.meet(&[(wide, false)]));
    // Constants stand on their own and still decide.
    assert!(!b.meet(&[(wide, true), (Bool::TRUE, false)]));
    assert!(b.meet(&[(wide, true), (Bool::TRUE, true)]));
}

#[test]
fn irreducible_loops_are_split() {
    let p = build(
        &[
            0xBF06_0100, // s_cmp_eq_u32 s0, s1
            0xBF85_0001, // s_cbranch_scc1 -> 12, into the loop's middle
            0x8002_8102, // 8: s_add_u32 s2, s2, 1
            0xBF84_FFFE, // 12: s_cbranch_scc0 -> 8
            S_ENDPGM,
        ],
        false,
    );
    // The loop keeps 12 as its header; the entry into 8 gets a copy of it.
    let copy = &p.blocks[4];
    assert_eq!((copy.offset, copy.exit), (8, ir::Exit::Jump(2)));
    assert_eq!(p.blocks[0].exit.successors(), [2, 4]);
    assert_eq!(p.blocks[1].preds, [2]);
    assert!(structure(&p).is_ok());
}

/// `s_mov_b32 exec_lo, 0xffff0000` + `s_mov_b32 exec_hi, 0xffff0000`, the second half
/// of a wave64 scan (`DepthOfField:CS_TileClassificationNeighborhood3x3`): the guard is
/// the constant lane set, not an opaque "exec_lo is not zero". Then `exec_lo = 0`,
/// `exec_hi = -1` (lanes 32-63), then both -1 (no guard), then a compare's mask with
/// its low dword cleared (lanes 32-63 where the compare holds).
#[test]
fn exec_dwords_written_apart_are_their_lane_sets() {
    let p = build(
        &[
            0xBE84_25C1, // s_or_saveexec_b64 s[4:5], -1
            0xBEFE_03FF, 0xFFFF_0000, // s_mov_b32 exec_lo, 0xffff0000
            0xBEFF_03FF, 0xFFFF_0000, // s_mov_b32 exec_hi, 0xffff0000
            0x7E06_0302, // v_mov_b32 v3, v2
            0xBEFE_0380, // s_mov_b32 exec_lo, 0
            0xBEFF_03C1, // s_mov_b32 exec_hi, -1
            0x7E06_0302, // v_mov_b32 v3, v2
            0xBEFE_03C1, // s_mov_b32 exec_lo, -1
            0xBEFF_03C1, // s_mov_b32 exec_hi, -1
            0x7E06_0302, // v_mov_b32 v3, v2
            0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
            0xBEFE_0380, // s_mov_b32 exec_lo, 0
            0x7E06_0302, // v_mov_b32 v3, v2
            S_ENDPGM,
        ],
        true,
    );
    let s = structure(&p).unwrap();
    let movs: Vec<Option<Bool>> = p.blocks[0]
        .insts
        .iter()
        .zip(&s.guards[0])
        .filter(|(i, _)| i.name() == "v_mov_b32")
        .map(|(_, g)| *g)
        .collect();
    let support = |g: Option<Bool>| s.bools.support(g.expect("guard"));
    assert_eq!(support(movs[0]), [Atom::Constant(0xFFFF_0000_FFFF_0000)]);
    assert_eq!(support(movs[1]), [Atom::Constant(0xFFFF_FFFF_0000_0000)]);
    assert_eq!(movs[2], None, "exec is -1 again");
    let upper = support(movs[3]);
    assert!(upper.contains(&Atom::Constant(0xFFFF_FFFF_0000_0000)), "{upper:?}");
    assert!(upper.iter().any(|a| matches!(a, Atom::Lane(_))), "{upper:?}");
}

#[test]
fn masked_retry_excludes_inactive_lanes_only_for_private_loop_state() {
    let mut words = vec![
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x7D84_0081, // loop: v_cmp_eq_u32 vcc, 1, v0
        0x8AEA_6A7E, // s_andn2_b64 vcc, exec, vcc
        0xBF86_FFFD, // s_cbranch_vccz loop
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        S_ENDPGM,
    ];
    let p = build(&words, true);
    assert!(seeds::masked_repeat(&p, 1));
    let mut s = structure(&p).unwrap();
    let LaneExit::Branch { when, taken: 1, .. } = s.exits[1] else { panic!("missing back edge") };
    let active = s.masks[&p.blocks[0].insts[1].write(Reg::S(EXEC)).unwrap()];
    assert_ne!(when, Bool::FALSE);
    assert_ne!(active, Bool::TRUE);
    assert!(s.bools.implies(when, active));

    words.insert(5, 0xBE84_046A); // s_mov_b64 s[4:5], vcc (live-out mask)
    assert!(!seeds::masked_repeat(&build(&words, true), 1));
    words.remove(5);
    words[2] = 0xBEFE_0400; // the loop changes EXEC
    assert!(!seeds::masked_repeat(&build(&words, true), 1));
}

/// Whether the retry loop's back edge (block 1) is a subset of the lanes `s_and_saveexec` left
/// active. `None`: the plan did not keep a plain lane branch there, nothing to characterize.
fn back_edge_stays_in_active_lanes(words: &[u32]) -> Option<bool> {
    let p = build(words, true);
    let mut s = structure(&p).ok()?;
    let LaneExit::Branch { when, taken: 1, .. } = s.exits[1] else { return None };
    let active = *s.masks.get(&p.blocks[0].insts[1].write(Reg::S(EXEC))?)?;
    (when != Bool::FALSE).then(|| s.bools.implies(when, active))
}

/// Characterization, not a fix: `masked_repeat` (inactive-lane gating of the back edge) accepts only
/// `VCC = EXEC & !cond` (`s_andn2`). `s_and_b64 vcc, exec, vcc` ends the same loop shape with the
/// opposite polarity under the same fixed EXEC, but is not gated today.
#[test]
fn masked_retry_gating_is_limited_to_andn2_not_s_and() {
    let words = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x7D84_0081, // loop: v_cmp_eq_u32 vcc, 1, v0
        0x87EA_6A7E, // s_and_b64 vcc, exec, vcc
        0xBF86_FFFD, // s_cbranch_vccz loop
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        S_ENDPGM,
    ];
    let p = build(&words, true);
    assert!(matches!(p.blocks[1].exit, ir::Exit::Branch { taken: 1, .. }));
    assert!(!seeds::masked_repeat(&p, 1));
    // Where the lane plan keeps the branch, inactive lanes are not excluded from the retry.
    if let Some(inside) = back_edge_stays_in_active_lanes(&words) {
        assert!(!inside);
    }
    // The existing andn2 form, same prologue and epilogue, is gated.
    let mut gated = words;
    gated[3] = 0x8AEA_6A7E; // s_andn2_b64 vcc, exec, vcc
    assert!(seeds::masked_repeat(&build(&gated, true), 1));
    if let Some(inside) = back_edge_stays_in_active_lanes(&gated) {
        assert!(inside);
    }
}

/// Characterization: a bare `v_cmp` into VCC directly before `s_cbranch_vccz` (no `s_and`/`s_andn2`)
/// is not gated either. Its VCC mask is already `exec & compare` in the lane model, so the same
/// gating would be sound there under fixed EXEC, but it is a separate, unproven pattern.
#[test]
fn masked_retry_gating_ignores_a_bare_compare_into_vcc() {
    let words = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x7D84_0081, // loop: v_cmp_eq_u32 vcc, 1, v0
        0xBF86_FFFE, // s_cbranch_vccz loop
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        S_ENDPGM,
    ];
    let p = build(&words, true);
    assert!(matches!(p.blocks[1].exit, ir::Exit::Branch { taken: 1, .. }));
    assert!(!seeds::masked_repeat(&p, 1));
    if let Some(inside) = back_edge_stays_in_active_lanes(&words) {
        assert!(!inside);
    }
    // `v_cmpx` rewrites EXEC inside the loop: out of scope for any gating.
    let mut cmpx = words;
    cmpx[2] = 0x7DA4_0081; // v_cmpx_eq_u32 exec, 1, v0
    assert!(!seeds::masked_repeat(&build(&cmpx, true), 1));
}

/// The compiler's `s_cbranch_execz` past a branch's reach: `s_cbranch_execnz body` over a far jump
/// to the end. With every lane entering the regions the branch is constant, as an `execz` one is.
#[test]
fn a_far_skip_is_entered_by_every_lane_behind_its_switch() {
    let p = build(
        &[
            0x7D8A_0083, // v_cmp_ne_u32 vcc, 3, v0
            0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
            0xBF89_0005, // s_cbranch_execnz -> 32
            0xBE86_1F00, // s_getpc_b64 s[6:7] (16)
            0x8006_FF06, // s_add_u32 s6, s6, 20 -> 36
            20,
            0x8207_8007, // s_addc_u32 s7, s7, 0
            0xBE80_2006, // s_setpc_b64 s[6:7]
            0x7E02_0280, // 32: v_mov_b32 v1, 0
            S_ENDPGM,    // 36
        ],
        true,
    );
    let entered = || {
        let s = structure_with(&p, true).unwrap();
        (matches!(s.exits[0], LaneExit::Branch { when: Bool::TRUE, taken: 2, not_taken: 1 }), s.guards[2][0].is_some())
    };
    assert_eq!(p.blocks[1].exit, Exit::Jump(3));
    // SAFETY: nextest runs each test in its own process; this one is single-threaded.
    unsafe { std::env::set_var("VICTORY_LANE_EXACT_FAR", "0") };
    assert_eq!(entered(), (false, false), "off: each lane takes the branch on its own");
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_LANE_EXACT_FAR") };
    assert_eq!(entered(), (true, true), "entered by all, the write under its lane guard");
}
