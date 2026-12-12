//! Dead pure calls: a helper call whose result nothing reads is removed (default on,
//! `VICTORY_DEAD_CALLS=0` keeps every call).
//!
//! An `s_load_dwordx4` of a buffer descriptor is a `guarded_load_4` call, and the
//! typed access that consumes the descriptor re-reads the table through
//! `resolve_table_*` instead of using the loaded words: the four registers are
//! never stored (the SSA cache drops dead register writes), the call stays. In
//! `CS_ScreenProbes_ActivateRays` (19f092b5, #1 GPU cost of b9) 1594 of the 2701
//! reachable helper calls are such calls, each a `DontInline` call into the
//! pointer-range scan; `CS_Gather_Classified_*` 116-154 of 374-487.
//!
//! What goes: an instruction of any function body whose result id has no use, when
//! it is a call of a *pure* function or one of the pure value instructions
//! ([`pure_value`]). A function is pure when every instruction of its body is a
//! pure value instruction, control flow, a `Function` variable or a store into
//! one, or a call of a pure function (fixpoint over the call graph): the guard's
//! loads and resolves qualify, anything with a store to memory, an atomic, a
//! barrier, an image write or a non-`GLSL.std.450` extended instruction does not.
//! Repeated to a fixpoint, so a resolve feeding only a removed load goes too.
//!
//! Exact: a removed instruction writes nothing and its value is read by nothing.
//! The only behaviour that could differ is a fault of a load the guard admits,
//! which the guard exists to rule out (and which no console run would show).

use std::collections::{HashMap, HashSet};

use victory_spirv::parse::{Instruction, parse};

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATE_STRING: u32 = 5632;
const FUNCTION_CLASS: u32 = 7;

/// Whether the pass runs (`VICTORY_DEAD_CALLS=0` turns it off).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_DEAD_CALLS").is_none_or(|v| v != "0")
}

/// How many instructions [`run`] removed from one module (for the cost census).
pub(crate) fn run_counted(spirv: Vec<u8>) -> (Vec<u8>, usize) {
    match removed(&spirv) {
        Some((out, n)) => (out, n),
        None => (spirv, 0),
    }
}

/// `spirv` without its dead pure instructions (unchanged when nothing is dead).
pub(crate) fn run(spirv: Vec<u8>) -> Vec<u8> {
    run_counted(spirv).0
}

/// A value instruction with no side effect: conversions, arithmetic, relational and
/// bit operations (`OpConvertFToU`..`OpBitCount`), composites, copies, access chains,
/// pointer conversions and `OpUndef`. `OpLoad` and `OpExtInst` are judged apart.
fn pure_value(op: u32) -> bool {
    matches!(op, 1 | 65..=67 | 70 | 77..=84 | 109..=124 | 126..=205)
}

/// Control flow and bookkeeping a pure function may hold.
fn structural(op: u32) -> bool {
    matches!(op, 0 | 8 | 245..=251 | 253..=255 | 317 | OP_FUNCTION_PARAMETER)
}

fn removed(spirv: &[u8]) -> Option<(Vec<u8>, usize)> {
    let all = parse(spirv)?;
    let glsl: HashSet<u32> = all
        .iter()
        .filter(|i| i.op == OP_EXT_INST_IMPORT && victory_spirv::parse::read_string(&i.operands()[1..]).as_deref() == Some("GLSL.std.450"))
        .map(|i| i.operands()[0])
        .collect();
    // Pointer storage class of every pointer type, and the type of each value a store
    // may target.
    let mut class: HashMap<u32, u32> = HashMap::new();
    let mut ty: HashMap<u32, u32> = HashMap::new();
    for i in &all {
        let o = i.operands();
        if i.op == OP_TYPE_POINTER {
            class.insert(o[0], o[1]);
        } else if (i.op == OP_VARIABLE || i.op == OP_FUNCTION_PARAMETER || pure_value(i.op) || i.op == OP_LOAD) && o.len() >= 2 {
            ty.insert(o[1], o[0]);
        }
    }
    let local_ptr = |p: u32| ty.get(&p).and_then(|t| class.get(t)) == Some(&FUNCTION_CLASS);
    let glsl_inst = |i: &Instruction<'_>| i.op == OP_EXT_INST && glsl.contains(&i.operands()[2]);
    let plain_load = |i: &Instruction<'_>| i.op == OP_LOAD && i.operands().get(3).is_none_or(|m| m & 1 == 0);

    // Function bodies: (function id, first, end) instruction index ranges.
    let mut bodies: Vec<(u32, usize, usize)> = Vec::new();
    let mut open: Option<(u32, usize)> = None;
    for (k, i) in all.iter().enumerate() {
        if i.op == OP_FUNCTION {
            open = Some((i.operands()[1], k + 1));
        } else if i.op == OP_FUNCTION_END
            && let Some((f, s)) = open.take()
        {
            bodies.push((f, s, k));
        }
    }
    // Pure functions: start from all, drop any whose body holds something else.
    let mut pure: HashSet<u32> = bodies.iter().map(|b| b.0).collect();
    loop {
        let before = pure.len();
        for &(f, s, e) in &bodies {
            let clean = all[s..e].iter().all(|i| {
                let o = i.operands();
                structural(i.op)
                    || pure_value(i.op)
                    || plain_load(i)
                    || glsl_inst(i)
                    || (i.op == OP_VARIABLE && o.get(2) == Some(&FUNCTION_CLASS))
                    || (i.op == OP_STORE && local_ptr(o[0]) && o.get(2).is_none_or(|m| m & 1 == 0))
                    || (i.op == OP_FUNCTION_CALL && pure.contains(&o[2]))
            });
            if !clean {
                pure.remove(&f);
            }
        }
        if pure.len() == before {
            break;
        }
    }
    let removable = |i: &Instruction<'_>| {
        pure_value(i.op) || plain_load(i) || glsl_inst(i) || (i.op == OP_FUNCTION_CALL && pure.contains(&i.operands()[2]))
    };
    let in_body: Vec<bool> = {
        let mut v = vec![false; all.len()];
        for &(_, s, e) in &bodies {
            v[s..e].iter_mut().for_each(|x| *x = true);
        }
        v
    };
    let mut gone = vec![false; all.len()];
    loop {
        // Uses: every operand word of every live instruction outside names and
        // decorations, but not the result id of a removable instruction itself.
        let mut uses: HashMap<u32, u32> = HashMap::new();
        for (k, i) in all.iter().enumerate() {
            if gone[k] || matches!(i.op, OP_NAME | OP_MEMBER_NAME | OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_STRING) {
                continue;
            }
            let o = i.operands();
            // A constant's value words are literals, not ids (a value equal to a dead
            // call's id kept the call alive).
            let o = if matches!(i.op, OP_CONSTANT | OP_SPEC_CONSTANT) { &o[..1] } else { o };
            let skip = (in_body[k] && removable(i) && o.len() >= 2).then_some(1);
            for (n, w) in o.iter().enumerate() {
                if Some(n) != skip {
                    *uses.entry(*w).or_default() += 1;
                }
            }
        }
        let mut changed = false;
        for (k, i) in all.iter().enumerate() {
            if !gone[k] && in_body[k] && removable(i) && i.operands().len() >= 2 && !uses.contains_key(&i.operands()[1]) {
                gone[k] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let dead: HashSet<u32> = all.iter().enumerate().filter(|(k, _)| gone[*k]).map(|(_, i)| i.operands()[1]).collect();
    if dead.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(spirv.len());
    out.extend_from_slice(&spirv[..20]);
    for (k, i) in all.iter().enumerate() {
        let names_dead = matches!(i.op, OP_NAME | OP_DECORATE | OP_DECORATE_STRING | OP_MEMBER_NAME | OP_MEMBER_DECORATE)
            && dead.contains(&i.operands()[0]);
        if gone[k] || names_dead {
            continue;
        }
        out.extend_from_slice(&(i.word_count() << 16 | i.op).to_le_bytes());
        for w in i.operands() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    Some((out, dead.len()))
}
