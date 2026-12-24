use super::coalesce;
use crate::ir::{self, Program};

const END: u32 = 0xBF81_0000;
/// `v_cmpx_eq_u32 exec, 0, v1`: narrows EXEC.
const CMPX: u32 = 0x7DA4_0280;
/// `v_add_nc_u32 v0, 1, v0`.
const ADD_V0: u32 = 0x4A00_0081;
/// `v_add_nc_u32 v2, s4, v2`.
const ADD_V2_S4: u32 = 0x4A04_0404;
/// `s_mov_b32 s5, 0`.
const MOV_S5: u32 = 0xBE85_0380;
/// `s_mov_b32 s4, 0`.
const MOV_S4: u32 = 0xBE84_0380;

fn build(words: &[u32]) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ir::build(&code, true, 256).unwrap()
}

fn names(p: &Program) -> Vec<&'static str> {
    p.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()).collect()
}

fn run(words: &[u32]) -> (usize, Vec<&'static str>) {
    let mut p = build(words);
    let moved = coalesce(&mut p);
    (moved, names(&p))
}

#[test]
fn independent_scalars_move_above_the_run_in_order() {
    let (moved, names) = run(&[CMPX, ADD_V0, MOV_S5, MOV_S4, ADD_V0, END]);
    assert_eq!(moved, 2);
    let want = ["v_cmpx_eq_u32", "s_mov_b32", "s_mov_b32", "v_add_nc_u32", "v_add_nc_u32"];
    assert_eq!(names[..5], want);
    let mut p = build(&[CMPX, ADD_V0, MOV_S5, MOV_S4, ADD_V0, END]);
    let before = p.clone();
    coalesce(&mut p);
    let written = |p: &Program| p.blocks[0].insts.iter().take(3).skip(1).map(|i| i.writes[0].0).collect::<Vec<_>>();
    assert_eq!(written(&p), [ir::Reg::S(5), ir::Reg::S(4)]);
    // The same instructions with the same operands and values.
    for inst in &before.blocks[0].insts {
        assert!(p.blocks[0].insts.contains(inst));
    }
}

#[test]
fn a_scalar_the_run_reads_stays() {
    // `s4` is read by the first add: writing it earlier would change that add.
    let (moved, _) = run(&[CMPX, ADD_V2_S4, MOV_S4, ADD_V2_S4, END]);
    assert_eq!(moved, 0);
}

#[test]
fn a_trailing_scalar_and_unguarded_code_stay() {
    assert_eq!(run(&[CMPX, ADD_V0, MOV_S5, END]).0, 0);
    assert_eq!(run(&[ADD_V0, MOV_S5, ADD_V0, END]).0, 0);
}

#[test]
fn an_exec_write_ends_the_run() {
    // `s_mov_b64 exec, s[2:3]` between the adds.
    assert_eq!(run(&[CMPX, ADD_V0, 0xBEFE_0402, ADD_V0, END]).0, 0);
}

#[test]
fn guards_are_shared_after_the_move() {
    let groups = |p: &Program| {
        let st = crate::structure::structure(p).unwrap();
        let mut open = None;
        let mut n = 0;
        for &g in &st.guards[0] {
            n += usize::from(g.is_some() && g != open);
            open = g;
        }
        n
    };
    let mut p = build(&[CMPX, ADD_V0, MOV_S5, ADD_V0, END]);
    assert_eq!(groups(&p), 2);
    coalesce(&mut p);
    assert_eq!(groups(&p), 1);
}

#[test]
fn a_region_exec_covers_is_not_reordered() {
    // `s_and_saveexec_b64 s[2:3], vcc; s_cbranch_execz`: past the branch every
    // lane that arrives is in EXEC, so there is no selection to keep open.
    let (moved, _) = run(&[0xBE82_246A, 0xBF88_0003, ADD_V0, MOV_S5, ADD_V0, END]);
    assert_eq!(moved, 0);
}
