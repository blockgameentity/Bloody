//! [`super::ray_value`] on hand-made loops: the walk is the loop from E, its "node test" a
//! `v_mov_b32 v30, 1`, and the ray v10 to v16.

use super::ray_value::check;
use super::types::{Ends, Site, Tmin};
use crate::ir;

const TEST: u32 = 0x7E3C_0281; // v_mov_b32 v30, 1
const WIDEN: u32 = 0xBEFE_0304; // s_mov_b32 exec_lo, s4
const END: u32 = 0xBF81_0000;
const ZERO: u32 = 128;
const HALF: u32 = 240;
const ONE: u32 = 242;

/// `v_mov_b32 v<d>, v<s>`.
fn copy(d: u32, s: u32) -> u32 {
    0x7E00_0200 | d << 17 | (256 + s)
}

/// `v_mov_b32 v<d>, <constant>`.
fn set(d: u32, constant: u32) -> u32 {
    0x7E00_0200 | d << 17 | constant
}

/// `v_cndmask_b32 v<d>, v<a>, v<b>, vcc`.
fn select(d: u32, a: u32, b: u32) -> u32 {
    0x0200_0000 | d << 17 | b << 9 | (256 + a)
}

/// The verdict on the loop of `body` entered after `head`.
fn verdict(head: &[u32], body: &[u32]) -> Result<(), String> {
    let mut words = head.to_vec();
    let entry = 4 * words.len();
    words.extend(body);
    // s_cbranch_scc1 back to E
    words.push(0xBF85_0000 | u32::from((body.len() as u16 + 1).wrapping_neg()));
    words.push(END);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let test = entry + 4 * body.iter().position(|&w| w == TEST).expect("a test");
    let site = Site {
        entry,
        exit: 4 * (words.len() - 1),
        test,
        bottom: None,
        ray: [10, 11, 12, 13, 14, 15, 16],
        view: 0,
        roots: &[],
        flags: 0,
        mask: 0xff, mask_reg: None,
        tmin: Tmin::Const(0.0),
        outputs: &[],
        loads: &[],
        body: None,
        pair: None,
        ends: Ends::Proven,
        limits: &[],
    };
    let w: Vec<bool> = p.blocks.iter().map(|b| (entry..site.exit).contains(&b.offset)).collect();
    let e = p.blocks.iter().position(|b| b.offset == entry).expect("E starts a block");
    check(&site, &p, &w, e)
}

/// A head that ends in a branch, so that E starts a block.
fn head(words: &[u32]) -> Vec<u32> {
    let mut words = words.to_vec();
    words.push(0xBF82_0000); // s_branch to the next word
    words
}

#[test]
fn each_ray_register_written_before_the_first_test_is_refused() {
    let names = ["t max", "origin x", "origin y", "origin z", "direction x", "direction y", "direction z"];
    verdict(&head(&[]), &[TEST]).unwrap();
    for (n, name) in names.iter().enumerate() {
        let r = 10 + n as u32;
        let why = verdict(&head(&[]), &[set(r, ZERO), TEST]).unwrap_err();
        assert!(why.contains(&format!("v{r} may not hold the {name} ")), "{why}");
        // After the lane's first test the walk may do as it likes.
        verdict(&head(&[]), &[TEST, set(r, ZERO)]).unwrap();
    }
}

#[test]
fn restoring_a_saved_copy_keeps_the_value() {
    let saved = head(&[copy(20, 10)]);
    verdict(&saved, &[select(10, 10, 20), TEST]).unwrap();
    // The breaks: another register, and a copy made before lanes were added.
    assert!(verdict(&saved, &[select(10, 10, 21), TEST]).is_err());
    assert!(verdict(&head(&[copy(20, 10), WIDEN]), &[select(10, 10, 20), TEST]).is_err());
}

#[test]
fn restoring_a_constant_keeps_the_value() {
    let fixed = head(&[set(10, ONE)]);
    verdict(&fixed, &[set(10, ONE), TEST]).unwrap();
    assert!(verdict(&fixed, &[set(10, HALF), TEST]).is_err());
    // The break: E's value is not known to be that constant.
    assert!(verdict(&head(&[]), &[set(10, ONE), TEST]).is_err());
}
