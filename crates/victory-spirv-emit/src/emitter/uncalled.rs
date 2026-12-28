//! Takes the functions no entry point reaches out of a finished module (part of [`super::late_fold`]).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{def_id, find_functions, is_id_annotation, ops_of, to_bytes, to_words};

const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_CALL: u32 = Op::FunctionCall as u32;
/// `OpDecorationGroup`, `OpGroupDecorate`, `OpGroupMemberDecorate`.
const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;

/// The module without the functions no entry point reaches, their names and their decorations.
pub(super) fn strip(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    if insts.iter().any(|i| GROUPS.contains(&i.op)) {
        return None;
    }
    let id_of = |&(start, _): &(usize, usize)| ops_of(&w, insts[start]).get(1).copied();
    let span: HashMap<u32, (usize, usize)> = fns.iter().filter_map(|f| Some((id_of(f)?, *f))).collect();
    let mut open: Vec<u32> =
        insts.iter().filter(|i| i.op == OP_ENTRY_POINT).filter_map(|&i| ops_of(&w, i).get(1).copied()).collect();
    // A module without an entry point (a test's fragment) says nothing about what is used.
    if open.is_empty() {
        return None;
    }
    let mut live: HashSet<u32> = HashSet::new();
    while let Some(f) = open.pop() {
        if live.insert(f) {
            let &(start, end) = span.get(&f)?;
            open.extend(insts[start..end].iter().filter(|i| i.op == OP_CALL).filter_map(|&i| ops_of(&w, i).get(2)));
        }
    }
    let mut gone = vec![false; insts.len()];
    let mut ids: HashSet<u32> = HashSet::new();
    for f in fns.iter().filter(|f| id_of(f).is_none_or(|id| !live.contains(&id))) {
        gone[f.0..=f.1].fill(true);
        ids.extend(insts[f.0..=f.1].iter().filter_map(|&i| def_id(&w, i)));
    }
    if ids.is_empty() {
        return None;
    }
    let mut out = w[..5].to_vec();
    for (k, &i) in insts.iter().enumerate() {
        let of_gone = is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|id| ids.contains(id));
        if !gone[k] && !of_gone {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some(to_bytes(&out))
}
