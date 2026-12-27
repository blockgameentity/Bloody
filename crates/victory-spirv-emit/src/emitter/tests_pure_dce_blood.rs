//! The Blood walk against the Rust one, word for word, on sound and on broken modules.

use super::*;
use crate::emitter::guard_coalesce::pure_dce_with;

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Two functions of instructions of every shape `class` tells apart; ids are named, unused or used at random.
fn module(x: &mut u64, count: u32) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 0, 0];
    let mut put = |op: u32, o: &[u32]| {
        w.push((o.len() as u32 + 1) << 16 | op);
        w.extend_from_slice(o);
    };
    let set = [1, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, u32::from(next(x) % 8 == 0)];
    put(Op::ExtInstImport as u32, &set);
    for _ in 0..next(x) % 6 {
        let op = [Op::Name as u32, Op::Decorate as u32, Op::DecorateId as u32, OP_DECORATE_STRING][next(x) as usize % 4];
        put(op, &[(next(x) as u32) % (count * 2 + 40), 0]);
    }
    let mut id = 20;
    for _ in 0..2 {
        put(Op::Function as u32, &[2, id, 0, 4]);
        put(Op::Label as u32, &[id + 1]);
        id += 2;
        for _ in 0..count {
            let r = next(x);
            let old = |k: u32| id - 1 - (r >> (8 * k)) as u32 % 12;
            match r >> 60 {
                0 => put(Op::Load as u32, &[6, id, old(0), 2, old(1)]),
                1 => put(Op::CompositeExtract as u32, &[6, id, old(0), old(1)]),
                2 => put(Op::Phi as u32, &[6, id, old(0), old(1), old(2), old(3)]),
                3 => put(Op::ExtInst as u32, &[6, id, 1, [35, 51, 37, 4][r as usize % 4], old(1), old(2)]),
                4 => put(Op::ExtInst as u32, &[6, id, old(3), 37, old(1)]),
                5 => put(Op::Store as u32, &[old(0), old(1), 2, old(2)]),
                6 => put(Op::FunctionCall as u32, &[6, id, old(0), old(1)]),
                7 => put(Op::Variable as u32, &[6, id, 7, old(0)]),
                8 => put(Op::ImageWrite as u32, &[old(0), old(1), old(2)]),
                9 => put(Op::Select as u32, &[6, id, old(0), old(0), old(1)]),
                10 => put(Op::Image as u32, &[6, id, old(0)]),
                11 => put(Op::BranchConditional as u32, &[old(0), old(1), old(2)]),
                _ => put(Op::IAdd as u32, &[6, id, old(0), old(1)]),
            }
            id += 1;
        }
        put(Op::Return as u32, &[]);
        put(Op::FunctionEnd as u32, &[]);
    }
    w[3] = id;
    w
}

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn the_two_walks_give_the_same_words() {
    let mut x = 0x9e37_79b9_7f4a_7c15;
    let mut dropped = 0;
    for round in 0..3000 {
        let m = bytes(&module(&mut x, 1 + round % 60));
        let new = sweep(&m).expect("a sound module is taken");
        assert_eq!(new, pure_dce_with(&m, |_, _| false), "round {round}");
        dropped += usize::from(new.is_some());
    }
    assert!(dropped > 1000, "{dropped}");
}

/// Flipped and cut words: the kernel refuses the module or agrees.
#[test]
fn a_broken_module_is_refused_or_answered_alike() {
    let mut x = 0x2545_f491_4f6c_dd1d;
    let mut taken = 0;
    for round in 0..20_000 {
        let mut w = module(&mut x, 1 + round % 20);
        for _ in 0..1 + next(&mut x) % 3 {
            let at = 3 + next(&mut x) as usize % (w.len() - 3);
            w[at] = match next(&mut x) % 4 {
                0 => next(&mut x) as u32 % 64,
                1 => w[at] ^ (1 << (next(&mut x) % 20)),
                2 => w[next(&mut x) as usize % w.len()],
                _ => w[at].wrapping_add(0x1_0000),
            };
        }
        // Not a claim about memory: an id bound of billions is as large in both.
        w[3] = w[3].min(4096);
        w.truncate(w.len() - next(&mut x) as usize % 3);
        let m = bytes(&w);
        if let Some(new) = sweep(&m) {
            taken += 1;
            assert_eq!(new, pure_dce_with(&m, |_, _| false), "round {round}");
        }
    }
    assert!(taken > 2000, "{taken}");
}

#[test]
fn no_opcode_past_the_table_has_a_class_of_its_own() {
    let last = class(CLASSES as u32 - 1);
    assert!((CLASSES as u32..=0xffff).all(|op| class(op) == last));
}
