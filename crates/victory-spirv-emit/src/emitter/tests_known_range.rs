//! `VICTORY_KNOWN_RANGE`: random integer programs over the invocation's place keep every value inside its interval, and the
//! module without the decided checks gives the same words.

use std::collections::HashMap;

use super::*;

/// Ids of the hand-made modules.
const VOID: u32 = 1;
const FN_TYPE: u32 = 2;
const BOOL: u32 = 3;
const U32: u32 = 4;
const V3: u32 = 5;
const PTR: u32 = 6;
const LOCAL: u32 = 7;
const MAIN: u32 = 8;
const GLSL: u32 = 9;
const LOADED: u32 = 11;
/// `LocalInvocationId.x` and `.y`.
const X: u32 = 12;
const FIRST: u32 = 14;

const SIZE: [u32; 3] = [8, 4, 1];

/// A module of one block with `body` after the loads of [`X`] and its neighbour, `consts` as `(id, value)`.
fn module(consts: &[(u32, u32)], body: &[Vec<u32>], bound: u32) -> Vec<u8> {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, bound, 0];
    let mut add = |op: Op, o: &[u32]| w.extend(encode(op as u32, o));
    add(Op::Capability, &[1]);
    add(Op::ExtInstImport, &[&[GLSL][..], &[*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes)].concat());
    add(Op::MemoryModel, &[0, 1]);
    add(Op::EntryPoint, &[5, MAIN, u32::from_le_bytes(*b"main"), 0, LOCAL]);
    add(Op::ExecutionMode, &[&[MAIN, 17][..], &SIZE].concat());
    add(Op::Decorate, &[LOCAL, 11, BuiltIn::LocalInvocationId as u32]);
    add(Op::TypeVoid, &[VOID]);
    add(Op::TypeFunction, &[FN_TYPE, VOID]);
    add(Op::TypeBool, &[BOOL]);
    add(Op::TypeInt, &[U32, 32, 0]);
    add(Op::TypeVector, &[V3, U32, 3]);
    add(Op::TypePointer, &[PTR, 1, V3]);
    add(Op::Variable, &[PTR, LOCAL, 1]);
    for &(id, v) in consts {
        add(Op::Constant, &[U32, id, v]);
    }
    add(Op::Function, &[VOID, MAIN, 0, FN_TYPE]);
    add(Op::Label, &[10]);
    add(Op::Load, &[V3, LOADED, LOCAL]);
    add(Op::CompositeExtract, &[U32, X, LOADED, 0]);
    add(Op::CompositeExtract, &[U32, X + 1, LOADED, 1]);
    w.extend(body.concat());
    w.extend(encode(Op::Return as u32, &[]));
    w.extend(encode(Op::FunctionEnd as u32, &[]));
    to_bytes(&w)
}

/// Every value of the module for the invocation at `(x, y)`; 0 for an undefined shift.
fn values(m: &[u8], x: u32, y: u32) -> HashMap<u32, u32> {
    let (w, insts) = to_words(m).expect("words");
    let mut v = HashMap::from([(X, x), (X + 1, y)]);
    for &i in &insts {
        let o = ops_of(&w, i);
        let at = |k: usize| v[&o[k]];
        let r = match i.op {
            OP_CONSTANT => o[2],
            OP_CONSTANT_TRUE => 1,
            OP_CONSTANT_FALSE => 0,
            OP_IADD => at(2).wrapping_add(at(3)),
            OP_ISUB => at(2).wrapping_sub(at(3)),
            OP_IMUL => at(2).wrapping_mul(at(3)),
            OP_UDIV => at(2).checked_div(at(3)).unwrap_or(0),
            OP_UMOD => at(2).checked_rem(at(3)).unwrap_or(0),
            OP_AND => at(2) & at(3),
            OP_OR => at(2) | at(3),
            OP_XOR => at(2) ^ at(3),
            OP_SHL => at(2).checked_shl(at(3)).unwrap_or(0),
            OP_SHR => at(2).checked_shr(at(3)).unwrap_or(0),
            OP_BIT_COUNT => at(2).count_ones(),
            OP_BFE_U => at(2).checked_shr(at(3)).unwrap_or(0) & ((1u64 << at(4).min(32)) - 1) as u32,
            OP_SELECT => at(if at(2) != 0 { 3 } else { 4 }),
            OP_EXT_INST if o[3] == GLSL_UMIN => at(4).min(at(5)),
            OP_EXT_INST => at(4).max(at(5)),
            OP_ULT => u32::from(at(2) < at(3)),
            OP_ULE => u32::from(at(2) <= at(3)),
            OP_UGT => u32::from(at(2) > at(3)),
            OP_UGT_EQ => u32::from(at(2) >= at(3)),
            OP_SLT => u32::from((at(2) as i32) < at(3) as i32),
            OP_SLE => u32::from(at(2) as i32 <= at(3) as i32),
            OP_SGT => u32::from(at(2) as i32 > at(3) as i32),
            OP_SGE => u32::from(at(2) as i32 >= at(3) as i32),
            OP_EQ => u32::from(at(2) == at(3)),
            OP_NE => u32::from(at(2) != at(3)),
            OP_LOGICAL_AND => at(2) & at(3),
            OP_LOGICAL_OR => at(2) | at(3),
            OP_NOT => 1 - at(2),
            _ => continue,
        };
        v.insert(o[1], r);
    }
    v
}

#[test]
fn random_programs_stay_in_their_intervals_and_keep_their_words() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 20) as usize % n
    };
    let (mut narrow, mut gone, mut kinds) = (0, 0, HashMap::<u32, u32>::new());
    for _ in 0..20_000 {
        let pool = [0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 100, 255, 256, 4096, 0x7fff_ffff, 0x8000_0000, 0xffff_fffc, u32::MAX];
        let consts: Vec<(u32, u32)> = (0..6).map(|k| (FIRST + k, pool[next(pool.len())])).collect();
        let mut ints: Vec<u32> = [X, X + 1].into_iter().chain(consts.iter().map(|c| c.0)).collect();
        let (mut bools, mut body, mut id) = (Vec::new(), Vec::new(), FIRST + 6);
        for _ in 0..12 {
            let [a, b, c] = [(); 3].map(|()| ints[next(ints.len())]);
            let constant = consts[next(consts.len())].0;
            let kind = next(20);
            let int = |op: u32, rest: &[u32]| (true, encode(op, &[&[U32, id][..], rest].concat()));
            let two = |op: u32| int(op, &[a, b]);
            let (is_int, words) = match kind {
                0 | 1 => two(OP_IADD),
                2 => two(OP_ISUB),
                3 => two(OP_IMUL),
                4 => int(OP_UDIV, &[a, constant]),
                5 => int(OP_UMOD, &[a, constant]),
                6 => int(OP_AND, &[a, constant]),
                7 => two(OP_OR),
                8 => two(OP_XOR),
                9 => int(OP_SHL, &[a, constant]),
                10 => int(OP_SHR, &[a, constant]),
                11 => int(OP_BFE_U, &[a, constant, c]),
                12 => int(OP_BIT_COUNT, &[a]),
                13 => int(OP_EXT_INST, &[GLSL, [GLSL_UMIN, GLSL_UMAX][next(2)], a, b]),
                14 | 15 if !bools.is_empty() => int(OP_SELECT, &[bools[next(bools.len())], a, b]),
                16 if bools.len() > 1 => {
                    let op = [OP_LOGICAL_AND, OP_LOGICAL_OR][next(2)];
                    (false, encode(op, &[BOOL, id, bools[next(bools.len())], bools[next(bools.len())]]))
                }
                17 if !bools.is_empty() => (false, encode(OP_NOT, &[BOOL, id, bools[next(bools.len())]])),
                _ => {
                    let ops = [OP_ULT, OP_ULE, OP_UGT, OP_UGT_EQ, OP_SLT, OP_SLE, OP_SGT, OP_SGE, OP_EQ, OP_NE];
                    (false, encode(ops[next(ops.len())], &[BOOL, id, a, [b, constant][next(2)]]))
                }
            };
            if is_int { ints.push(id) } else { bools.push(id) }
            body.push(words);
            id += 1;
        }
        // The last of each kind goes through a select no pass replaces: its operands are read back below.
        let m = module(&consts, &body, id);
        let (w, insts) = to_words(&m).expect("words");
        let meta = scan_meta(&w, &insts);
        let mut ranges = Ranges::new(&w, &insts, &meta);
        let out = run(&m);
        gone += u32::from(out.is_some());
        let found = Ranges::new(&w, &insts, &meta).replaced(&insts);
        for (x, y) in (0..SIZE[0]).flat_map(|x| (0..SIZE[1]).map(move |y| (x, y))) {
            let v = values(&m, x, y);
            for &i in &ints {
                let r = ranges.of(i, 0);
                assert!((r.0..=r.1).contains(&v[&i]), "%{i} = {} is not in {r:?}: {body:x?} {consts:x?}", v[&i]);
                narrow += u32::from(r != ANY);
            }
            for (id, by) in &found {
                let want = match by {
                    By::Id(to) => v[to],
                    By::Bool(b) => u32::from(*b),
                };
                assert_eq!(v[id], want, "%{id} by {by:?}: {body:x?} {consts:x?}");
                *kinds.entry(ops_of(&w, ranges.defs[id])[0]).or_default() += 1;
            }
            // The rewritten module defines every value still, from replaced operands.
            if let Some(out) = &out {
                let after = values(out, x, y);
                assert!(ints.iter().chain(&bools).all(|i| after[i] == v[i]), "{body:x?} {consts:x?}");
            }
        }
    }
    assert!(narrow > 1_000_000 && gone > 5_000 && kinds.len() == 2, "{narrow} {gone} {kinds:?}");
}

/// The shape it is for: `lds[min-redirected index]` of an index made of the invocation's place.
#[test]
fn a_shared_memory_check_the_place_answers_is_dropped() {
    let [two, limit, shifted, index, ok, at] = [14, 15, 16, 17, 18, 19];
    let built = |n: u32| {
        let body = [
            encode(OP_SHL, &[U32, shifted, X, two]),
            encode(OP_IADD, &[U32, index, shifted, X + 1]),
            encode(OP_ULT, &[BOOL, ok, index, limit]),
            encode(OP_SELECT, &[U32, at, ok, index, limit]),
            encode(OP_IADD, &[U32, 20, at, at]),
        ];
        module(&[(two, 2), (limit, n)], &body, 21)
    };
    // The largest index is 7 * 4 + 3 = 31.
    assert!(run(&built(31)).is_none());
    let out = run(&built(32)).expect("decided");
    let (w, insts) = to_words(&out).expect("words");
    let last = insts.iter().rfind(|i| i.op == OP_IADD).expect("the use");
    assert_eq!(ops_of(&w, *last), [U32, 20, index, index]);
}
