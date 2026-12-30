//! [`super::meanings`] on a hand-made walk: one node test (results v40 to v43) and, after
//! it, a register of every meaning.

use super::meanings::check;
use super::types::{Ends, Meaning, Site, Tmin};
use crate::ir;

const TEST: [u32; 2] = [0xF198_9F01, 0x0000_2814]; // image_bvh_intersect_ray v40, v20.., s0
const RCP: u32 = 0x7E64_5529; // v_rcp_f32 v50, v41
const T: u32 = 0x1066_6528; // v_mul_f32 v51, v40, v50
const I: u32 = 0x1068_652A; // v_mul_f32 v52, v42, v50
const J: u32 = 0x106A_652B; // v_mul_f32 v53, v43, v50
const KIND: [u32; 2] = [0x7E6C_02FF, 0x0000_00FE]; // v_mov_b32 v54, 0xfe
const POINTER: [u32; 2] = [0xD8D8_0000, 0x3700_0000]; // ds_read_b32 v55, v0
const BOTTOM: [u32; 2] = [0xF198_9F01, 0x0000_283C]; // the same of v60..
// s_load_dword s10 (the node) and s12 (some other word), s[0:1]
const LOADS: [u32; 4] = [0xF400_0280, 0xFA00_0000, 0xF400_0300, 0xFA00_0000];
const NODE: u32 = 0x7E28_020A; // v_mov_b32 v20, s10: what the top test reads
const SHARED: u32 = 0x7E70_020A; // v_mov_b32 v56, s10
const COUNT: u32 = 0x4A72_7281; // v_add_nc_u32 v57, 1, v57
const IS_INSTANCE: u32 = 0x7D84_7286; // v_cmp_eq_u32 vcc, 6, v57
const IS_NOT: u32 = 0x7D8A_7286; // v_cmp_ne_u32 vcc, 6, v57
const TAKE: u32 = 0x0274_6F3A; // v_cndmask_b32 v58, v58, v55, vcc
const END: u32 = 0xBF81_0000;

/// The verdict on the listing `outputs` of the walk ending in `tail`.
fn verdict(tail: &[u32], outputs: &'static [(u8, Meaning)]) -> Result<(), String> {
    verdict_of(true, tail, outputs)
}

/// The same; without `two_levels` one node test walks both.
fn verdict_of(two_levels: bool, tail: &[u32], outputs: &'static [(u8, Meaning)]) -> Result<(), String> {
    // (s_branch to the next word: a branch back may not target the program's entry)
    let mut words = vec![0xBF82_0000];
    words.extend(LOADS);
    words.push(NODE);
    let test = 4 * words.len();
    words.extend(TEST);
    let bottom = 4 * words.len();
    words.extend(BOTTOM);
    words.extend([RCP, T, I, J]);
    words.extend(KIND);
    words.extend(POINTER);
    words.push(SHARED);
    words.push(COUNT);
    words.extend(tail);
    // s_cbranch_scc1 back to the walk's first word
    words.push(0xBF85_0000 | u32::from((words.len() as u16).wrapping_neg()));
    let exit = 4 * words.len();
    words.push(END);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let site = Site {
        entry: 4,
        exit,
        test,
        bottom: two_levels.then_some(bottom),
        ray: [22, 23, 24, 25, 26, 27, 28],
        view: 0,
        roots: &[],
        flags: 0,
        mask: 0xff, mask_reg: None,
        tmin: Tmin::Const(0.0),
        outputs,
        loads: &[],
        body: None,
        pair: None,
        ends: Ends::Proven,
        limits: &[],
    };
    let w: Vec<bool> = p.blocks.iter().map(|b| (4..exit).contains(&b.offset)).collect();
    let x = p.blocks.iter().position(|b| b.offset == exit).expect("X starts a block");
    check(&site, &p, &w, x, None)
}

const LISTED: [(u8, Meaning); 7] = [
    (51, Meaning::T),
    (52, Meaning::BaryI),
    (53, Meaning::BaryJ),
    (54, Meaning::HitKind),
    (55, Meaning::Hit),
    (56, Meaning::Instance),
    (57, Meaning::Zero),
];

#[test]
fn every_register_holds_its_meaning_and_no_other() {
    static RIGHT: [(u8, Meaning); 7] = LISTED;
    verdict(&[], &RIGHT).unwrap();
    for a in 0..LISTED.len() {
        for b in a + 1..LISTED.len() {
            let mut swapped = LISTED;
            (swapped[a].1, swapped[b].1) = (swapped[b].1, swapped[a].1);
            let why = verdict(&[], Box::leak(Box::new(swapped))).unwrap_err();
            assert!(why.starts_with("meanings:"), "{why}");
        }
    }
}

#[test]
fn the_node_type_says_whose_pointer_a_select_takes() {
    static INSTANCE: [(u8, Meaning); 1] = [(58, Meaning::Instance)];
    static HIT: [(u8, Meaning); 1] = [(58, Meaning::Hit)];
    verdict(&[IS_INSTANCE, TAKE], &INSTANCE).unwrap();
    assert!(verdict(&[IS_INSTANCE, TAKE], &HIT).is_err());
    // The break: the same select where the node is no instance.
    verdict(&[IS_NOT, TAKE], &HIT).unwrap();
    assert!(verdict(&[IS_NOT, TAKE], &INSTANCE).is_err());
}

/// `v_cndmask_b32 v58, s<s>, v58, vcc`.
const fn select_shared(s: u32) -> u32 {
    0x0200_0000 | 58 << 17 | 58 << 9 | s
}

#[test]
fn an_sgpr_is_the_instances_node_only_where_the_top_test_reads_it() {
    static TAKEN: [(u8, Meaning); 1] = [(58, Meaning::Instance)];
    static COPIED: [(u8, Meaning); 1] = [(56, Meaning::Instance)];
    verdict(&[select_shared(10)], &TAKEN).unwrap();
    verdict(&[], &COPIED).unwrap();
    // Another word of an SGPR, selected or moved (v_mov_b32 v56, s12) ...
    assert!(verdict(&[select_shared(12)], &TAKEN).is_err());
    assert!(verdict(&[0x7E70_020C], &COPIED).is_err());
    // ... the node's register after it was written again (s_mov_b32 s10, s12) ...
    assert!(verdict(&[0xBE8A_030C, SHARED], &COPIED).is_err());
    // ... and a walk whose one node test reads bottom level nodes too.
    assert!(verdict_of(false, &[], &COPIED).is_err());
}
