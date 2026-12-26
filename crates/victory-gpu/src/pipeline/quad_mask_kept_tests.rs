//! The mask test of the spliced code, run on the CPU: the dynamic twin keeps the pixels each fixed twin keeps.

use super::tests::{pixel, text, valid};
use super::*;
use std::collections::HashMap;

/// The ten masks the title uses.
const TITLE_MASKS: [u8; 10] = [0x1, 0x2, 0x4, 0x8, 0x7, 0xb, 0xd, 0xe, 0x6, 0x9];

/// Runs the entry block of `module` for the pixel at `(x, y)` with `push` in the mask word: whether the branch
/// goes round the block that leaves the pixel out.
fn keeps(module: &[u8], push: u32, x: u32, y: u32) -> bool {
    let words: Vec<u32> = module.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut spans: Vec<&[u32]> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        spans.push(&words[at..at + n]);
        at += n;
    }
    let op = |w: &[u32]| w[0] & 0xffff;
    let push_variables: Vec<u32> =
        spans.iter().filter(|w| op(w) == OP_VARIABLE && w[3] == STORAGE_PUSH_CONSTANT).map(|w| w[2]).collect();
    let mut value: HashMap<u32, u32> =
        spans.iter().filter(|w| op(w) == OP_CONSTANT && w.len() == 4).map(|w| (w[2], w[3])).collect();
    let coord = [x as f32 + 0.5, y as f32 + 0.5].map(f32::to_bits);
    let mut mask_words: Vec<u32> = Vec::new();
    let mut coords: Vec<u32> = Vec::new();
    let first = spans.iter().position(|w| op(w) == OP_LABEL).expect("an entry block");
    for w in &spans[first + 1..] {
        let two = |f: fn(u32, u32) -> u32| f(value[&w[3]], value[&w[4]]);
        let result = match op(w) {
            OP_VARIABLE | OP_SELECTION_MERGE => continue,
            OP_ACCESS_CHAIN => {
                assert!(push_variables.contains(&w[3]) && value[&w[4]] == 0);
                mask_words.push(w[2]);
                continue;
            }
            OP_LOAD if mask_words.contains(&w[3]) => push,
            OP_LOAD => {
                coords.push(w[2]);
                continue;
            }
            OP_COMPOSITE_EXTRACT => {
                assert!(coords.contains(&w[3]));
                coord[w[4] as usize]
            }
            OP_CONVERT_F_TO_U => f32::from_bits(value[&w[3]]) as u32,
            OP_BITWISE_AND => two(|a, b| a & b),
            OP_BITWISE_OR => two(|a, b| a | b),
            OP_SHIFT_LEFT_LOGICAL => two(|a, b| a << b),
            OP_SHIFT_RIGHT_LOGICAL => two(|a, b| a >> b),
            OP_IEQUAL => two(|a, b| u32::from(a == b)),
            OP_INOT_EQUAL => two(|a, b| u32::from(a != b)),
            OP_BRANCH_CONDITIONAL => {
                let to = if value[&w[1]] != 0 { w[2] } else { w[3] };
                let block = spans.iter().position(|w| op(w) == OP_LABEL && w[1] == to).expect("a block");
                return !matches!(op(spans[block + 1]), OP_KILL | OP_DEMOTE_TO_HELPER_INVOCATION);
            }
            other => panic!("opcode {other} before the mask's branch"),
        };
        value.insert(w[2], result);
    }
    panic!("no branch in the entry block");
}

#[test]
fn the_dynamic_twin_keeps_what_each_fixed_twin_keeps() {
    for frag_coord in [false, true] {
        for demote in [false, true] {
            let plain = pixel(frag_coord, true);
            let dynamic = masked(&plain, DYNAMIC, demote).unwrap().unwrap();
            for mask in TITLE_MASKS.into_iter().chain([0]) {
                let fixed = masked(&plain, mask, demote).unwrap().unwrap();
                let left_out = u32::from(!mask & 0xf);
                for (x, y) in (0..4).flat_map(|y| (0..4).map(move |x| (x + 1918, y + 1078))) {
                    let kept = keeps(&fixed, 0, x, y);
                    assert_eq!(kept, mask >> ((x & 1) | (y & 1) << 1) & 1 != 0, "fixed {mask:x} at ({x},{y})");
                    assert_eq!(keeps(&dynamic, left_out, x, y), kept, "dynamic {mask:x} at ({x},{y})");
                    assert!(keeps(&dynamic, 0, x, y), "no mask keeps every pixel");
                }
            }
        }
    }
}

#[test]
fn the_dynamic_module_validates_and_reads_one_push_word() {
    for frag_coord in [false, true] {
        for demote in [false, true] {
            let m = masked(&pixel(frag_coord, true), DYNAMIC, demote).unwrap().unwrap();
            valid(&m);
            let t = text(&m);
            assert!(!t.contains("EarlyFragmentTests"), "{t}");
            assert_eq!(t.matches("OpAccessChain").count(), 1, "{t}");
            assert_eq!(t.contains("OpKill"), !demote, "{t}");
            // One more access chain and load than a fixed twin, in place of its constant.
            let fixed = text(&masked(&pixel(frag_coord, true), 6, demote).unwrap().unwrap());
            assert_eq!(t.matches("OpLoad").count(), fixed.matches("OpLoad").count() + 1);
        }
    }
}

/// From SPIR-V 1.4 the entry point must name the push-constant variable (and a storage or image one, which this
/// module has none of).
#[test]
fn a_newer_module_lists_the_push_block_in_its_interface() {
    let mut plain = pixel(false, false);
    let ids = |m: &[u8]| text(m).lines().find(|l| l.contains("OpEntryPoint")).unwrap().matches('%').count();
    let old = ids(&masked(&plain, DYNAMIC, false).unwrap().unwrap());
    plain[4..8].copy_from_slice(&0x0001_0600u32.to_le_bytes());
    let m = masked(&plain, DYNAMIC, false).unwrap().unwrap();
    assert_eq!(ids(&m), old + 1);
}

/// A module that already has a push-constant block is refused, so its bind stays on the plain module.
#[test]
fn a_second_push_block_is_refused() {
    let once = masked(&pixel(false, false), DYNAMIC, false).unwrap().unwrap();
    assert!(masked(&once, DYNAMIC, false).is_err());
    assert!(masked(&once, 6, false).is_ok(), "a fixed mask adds no block");
}
