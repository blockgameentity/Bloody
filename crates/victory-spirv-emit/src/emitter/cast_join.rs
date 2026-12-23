//! Eliminate closed scalar cast patterns without changing the CFG, memory or arithmetic.
//!
//! Image lowering often bitcasts both floating results to register words, merges the words,
//! then immediately bitcasts back. A phi/select just routes bits. Keep the final result ID
//! and its type at the join and feed it the original values on the same edges. No floating
//! constant construction or arithmetic is involved (including for NaNs and signed zero).
//!
//! A private intermediate must occur exactly twice in the function section:
//! its definition and the use we matched. Counting literal words too is conservative and
//! makes even an unfamiliar opcode, a decoration or a backedge use block deletion.
//! We never need a global alias map or a general operand rewriter.

use super::guard_spv::{Inst, OP_BITCAST, OP_SELECT, OP_TYPE_INT, ops_of, to_bytes, to_words};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

const PHI: u32 = Op::Phi as u32;

pub(super) fn apply(bytes: &mut Vec<u8>) {
    // Both caches already key the explicit 0 separately from unset. 1 additionally
    // enables the experimental guard/variable/ALU pipeline upstream.
    if std::env::var_os("VICTORY_GUARD_COALESCE").is_some_and(|v| v == "0") {
        return;
    }
    if let Some(out) = run(bytes) {
        *bytes = out;
    }
}

#[derive(Default, Clone, Copy)]
struct Value {
    // Index plus one. Zero means no known typed definition.
    def: u32,
    occurrences: u8,
    decorated: bool,
}

fn data_positions(i: Inst) -> impl Iterator<Item = usize> {
    let (start, stride) = if i.op == PHI { (2, 2) } else { (3, 1) };
    (start..i.len - 1).step_by(stride)
}

pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let bound = w[3] as usize;
    if bound == 0 || bound > 0x3f_ffff {
        return None;
    }
    let mut values = vec![Value::default(); bound];
    let mut ints = [0; 2];
    let mut float = 0;
    let mut body = false;
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(&w, i);
        if !body {
            match i.op {
                OP_TYPE_INT if o.len() == 3 && o[1] == 32 => *ints.get_mut(o[2] as usize)? = o[0],
                op if op == Op::TypeFloat as u32 && o.len() == 2 && o[1] == 32 => float = o[0],
                op if super::guard_spv::is_id_annotation(op) => {
                    values.get_mut(*o.first()? as usize)?.decorated = true;
                }
                74 | 75 => return None, // OpGroupDecorate / OpGroupMemberDecorate
                op if op == Op::Function as u32 => body = true,
                _ => {}
            }
            continue;
        }
        for &word in o {
            if let Some(v) = values.get_mut(word as usize) {
                v.occurrences = v.occurrences.saturating_add(1);
            }
        }
        if defined_id_index(i.op as u16) == Some(Some(1)) {
            values.get_mut(*o.get(1)? as usize)?.def = idx as u32 + 1;
        }
    }

    let def = |id: u32| values[id as usize].def.checked_sub(1).map(|d| d as usize);
    let scalar = |ty: u32| ty != 0 && (ty == float || ints.contains(&ty));
    let private = |id: u32| values[id as usize].occurrences == 2 && !values[id as usize].decorated;
    let mut removed = vec![false; insts.len()];

    'outer: for (idx, &cast) in insts.iter().enumerate() {
        if cast.op != OP_BITCAST || cast.len != 4 || removed[idx] {
            continue;
        }
        let [ty, result, src] = w[cast.at + 1..cast.at + 4] else {
            unreachable!()
        };
        if !scalar(ty) || values[result as usize].decorated || !private(src) {
            continue;
        }
        let Some(j) = def(src) else { continue };
        let join = insts[j];
        if !matches!(join.op, PHI | OP_SELECT) || !scalar(w[join.at + 1]) {
            continue;
        }
        let o = ops_of(&w, join);
        for p in data_positions(join) {
            let Some(k) = def(o[p]) else { continue 'outer };
            let input = insts[k];
            if k == idx || removed[k] || input.op != OP_BITCAST || input.len != 4 || !private(o[p])
            {
                continue 'outer;
            }
            let Some(d) = def(w[input.at + 3]) else {
                continue 'outer;
            };
            if w[insts[d].at + 1] != ty {
                continue 'outer;
            }
        }
        for p in data_positions(join) {
            let at = join.at + 1 + p;
            let k = def(w[at])?;
            w[at] = w[insts[k].at + 3];
            removed[k] = true;
        }
        w[join.at + 1] = ty;
        w[join.at + 2] = result;
        removed[idx] = true;
    }

    // Only the integer op's actual operands are rewritten. Its opcode determines
    // signedness, and its result type and every other use stay exactly as emitted.
    for &i in &insts {
        if !super::bitcast_opt::is_int_sign_ignoring_consumer(i.op) {
            continue;
        }
        for at in i.at + 3..i.at + i.len {
            let id = w[at];
            let Some(k) = def(id) else { continue };
            let cast = insts[k];
            if removed[k]
                || cast.op != OP_BITCAST
                || !private(id)
                || !ints.contains(&w[cast.at + 1])
            {
                continue;
            }
            let src = w[cast.at + 3];
            if let Some(d) = def(src)
                && ints.contains(&w[insts[d].at + 1])
            {
                w[at] = src;
                removed[k] = true;
            }
        }
    }
    if !removed.contains(&true) {
        return None;
    }
    let mut end = 5;
    for (i, drop) in insts.iter().zip(removed) {
        if !drop {
            w.copy_within(i.at..i.at + i.len, end);
            end += i.len;
        }
    }
    Some(to_bytes(&w[..end]))
}
