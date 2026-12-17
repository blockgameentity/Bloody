//! Post-emission loop-call expansion: replaces `Inline` `OpFunctionCall`s inside structured loop
//! spans of the entry point with the callee's instructions/blocks at each call site.
//!
//! [`super::inline_loops`] clones `DontInline` loop helpers as `Inline`, which leaves
//! `OpFunctionCall` instructions in loop bodies (`7de70a3e` `loop_calls = 23`, `f3e2d16a` `4`,
//! `394150c6`/`d90c6caa` `2`). Expanding those `Inline` callees (and any nested `Inline` callees
//! they call inside loops) removes every `OpFunctionCall` from loops and exposes their bodies and
//! local `OpVariable`s to [`super::reg_opt`] and driver load scheduling.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
use victory_spirv::opt::{defined_id_index, rewrite_uses};

const OP_NAME: u32 = 5;
const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_DECORATE_ID: u32 = 332;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_RETURN_VALUE: u32 = 254;
const FUNCTION_CLASS: u32 = 7;
const MAX_PASSES: usize = 8;

/// Whether loop-call expansion runs (tied to [`super::inline_loops::enabled`], with dynamic
/// `VICTORY_INLINE_EXPAND=0` opt-out for diagnostics).
pub(crate) fn enabled() -> bool {
    let flag = ["VICTORY", "INLINE", "EXPAND"].join("_");
    super::inline_loops::enabled() && std::env::var_os(flag).is_none_or(|v| v != "0")
}

/// Expands `Inline` loop calls in `spirv` in place when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some((out, expanded)) = run(spirv) {
        tracing::debug!(expanded, "expanded inline calls inside loops");
        *spirv = out;
    }
}

struct Func {
    first: usize,
    end: usize,
    control: u32,
}

#[derive(Clone)]
struct ModuleInsts {
    words: Vec<u32>,
    at: Vec<usize>,
}

impl ModuleInsts {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() % 4 != 0 || bytes.len() < 20 {
            return None;
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut at = Vec::with_capacity(words.len() / 3);
        let mut p = 5;
        while p < words.len() {
            let n = (words[p] >> 16) as usize;
            if n == 0 || p + n > words.len() {
                return None;
            }
            at.push(p);
            p += n;
        }
        Some(Self { words, at })
    }

    fn op(&self, i: usize) -> u32 {
        self.words[self.at[i]] & 0xffff
    }

    fn ops(&self, i: usize) -> &[u32] {
        let end = self.at.get(i + 1).copied().unwrap_or(self.words.len());
        &self.words[self.at[i] + 1..end]
    }

    fn raw(&self, i: usize) -> &[u32] {
        let end = self.at.get(i + 1).copied().unwrap_or(self.words.len());
        &self.words[self.at[i]..end]
    }

    fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// Checks that `func` has supported instructions, Function-class locals only, and a single
/// `OpReturn`/`OpReturnValue` terminator at its last block, returning `(multi_block, params, vars, ret_val)`.
fn inspect_callee(m: &ModuleInsts, f: &Func) -> Option<(bool, usize)> {
    let mut labels = 0usize;
    let mut ends = 0usize;
    for i in f.first + 1..f.end - 1 {
        let op = m.op(i);
        defined_id_index(op as u16)?;
        let ops = m.ops(i);
        let mut test = ops.to_vec();
        if !rewrite_uses(op as u16, &mut test, |id| id) {
            return None;
        }
        if op == OP_LABEL {
            labels += 1;
        } else if op == OP_VARIABLE && ops.get(2) != Some(&FUNCTION_CLASS) {
            return None;
        } else if matches!(op, OP_RETURN | OP_RETURN_VALUE) {
            ends += 1;
            if i + 2 != f.end {
                return None;
            }
        } else if !matches!(
            op,
            OP_FUNCTION_PARAMETER
                | OP_LOOP_MERGE
                | OP_SELECTION_MERGE
                | OP_BRANCH
                | OP_BRANCH_CONDITIONAL
                | OP_PHI
        ) {
            // Non-terminator ok; any unknown terminator in earlier blocks would break structured CFG.
        }
        if labels == 1 && op == OP_PHI {
            return None;
        }
    }
    if ends != 1 || labels == 0 {
        return None;
    }
    Some((labels > 1, labels))
}

fn find_loop_spans(m: &ModuleInsts, main: &Func) -> Vec<(usize, usize)> {
    let mut label_at: HashMap<u32, usize> = HashMap::new();
    for i in main.first..main.end {
        if m.op(i) == OP_LABEL {
            label_at.insert(m.ops(i)[0], i);
        }
    }
    let mut spans = Vec::new();
    let mut header = main.first;
    for i in main.first..main.end {
        match m.op(i) {
            OP_LABEL => header = i,
            OP_LOOP_MERGE => {
                if let Some(&merge_idx) = label_at.get(&m.ops(i)[0]).filter(|&&idx| idx > header) {
                    spans.push((header, merge_idx));
                }
            }
            _ => {}
        }
    }
    spans
}

fn collect_functions(m: &ModuleInsts) -> Option<(u32, HashMap<u32, Func>, Vec<u32>)> {
    let mut funcs = HashMap::new();
    let mut order = Vec::new();
    let mut entry = None;
    let mut open: Option<(u32, usize, u32)> = None;
    for i in 0..m.at.len() {
        match m.op(i) {
            OP_ENTRY_POINT if entry.is_none() => entry = Some(m.ops(i)[1]),
            OP_FUNCTION => {
                let id = m.ops(i)[1];
                open = Some((id, i, m.ops(i)[2]));
                order.push(id);
            }
            OP_FUNCTION_END => {
                let (id, first, control) = open.take()?;
                funcs.insert(id, Func { first, end: i + 1, control });
            }
            _ => {}
        }
    }
    Some((entry?, funcs, order))
}

fn resolve_id(map: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&next) = map.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

fn emit_inst(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

/// Runs one expansion pass over all loop calls in the entry point whose callee is `Inline`.
fn expand_once(bytes: &[u8], pinned: &HashSet<u32>) -> Option<(Vec<u8>, usize)> {
    let m = ModuleInsts::parse(bytes)?;
    let (entry, funcs, fn_order) = collect_functions(&m)?;
    let main = funcs.get(&entry)?;
    let spans = find_loop_spans(&m, main);
    if spans.is_empty() {
        return None;
    }
    let in_loop = |i: usize| spans.iter().any(|&(h, end)| h <= i && i < end);

    let mut expandable: HashMap<u32, bool> = HashMap::new();
    for (&fid, func) in &funcs {
        if fid == entry
            || (func.control & INLINE) == 0
            || (func.control & DONT_INLINE) != 0
            || pinned.contains(&fid)
        {
            continue;
        }
        if let Some((multi_block, _)) = inspect_callee(&m, func) {
            expandable.insert(fid, multi_block);
        }
    }

    let sites: HashSet<usize> = (main.first..main.end)
        .filter(|&i| m.op(i) == OP_FUNCTION_CALL && in_loop(i) && expandable.contains_key(&m.ops(i)[2]))
        .collect();
    if sites.is_empty() {
        return None;
    }

    let mut next_id = m.words[3];
    let mut new_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Index OpDecorate / OpDecorateId for copying onto cloned instructions.
    let mut target_decos: HashMap<u32, Vec<usize>> = HashMap::new();
    for i in 0..m.at.len() {
        if matches!(m.op(i), OP_DECORATE | OP_DECORATE_ID)
            && let Some(&target) = m.ops(i).first()
        {
            target_decos.entry(target).or_default().push(i);
        }
    }

    let mut hoisted_vars: Vec<u32> = Vec::new();
    let mut new_decos: Vec<u32> = Vec::new();
    let mut value_remap: HashMap<u32, u32> = HashMap::new();
    let mut dead_call_results: HashSet<u32> = HashSet::new();
    let mut exit_label_map: HashMap<u32, u32> = HashMap::new();
    let mut main_body: Vec<u32> = Vec::new();

    // Split main into header (`OpFunction`..entry `OpVariable`s) and basic blocks.
    let mut cur_i = main.first;
    while cur_i < main.end && matches!(m.op(cur_i), OP_FUNCTION | OP_FUNCTION_PARAMETER) {
        main_body.extend_from_slice(m.raw(cur_i));
        cur_i += 1;
    }
    if cur_i >= main.end || m.op(cur_i) != OP_LABEL {
        return None;
    }
    // Emit entry label and existing entry Function variables, reserving a placeholder for hoisted_vars.
    main_body.extend_from_slice(m.raw(cur_i));
    cur_i += 1;
    while cur_i < main.end && m.op(cur_i) == OP_VARIABLE {
        main_body.extend_from_slice(m.raw(cur_i));
        cur_i += 1;
    }
    let vars_insert_at = main_body.len();
    // Emit the rest of the entry block cleanly (note: entry block has no loop calls, spans start at OpLabel).
    let mut first_block = true;
    while cur_i < main.end - 1 {
        let blk_start = if first_block {
            first_block = false;
            cur_i
        } else if m.op(cur_i) == OP_LABEL {
            cur_i
        } else {
            return None;
        };
        let mut blk_end = cur_i;
        while blk_end < main.end - 1 {
            if blk_end > blk_start && m.op(blk_end) == OP_LABEL {
                break;
            }
            blk_end += 1;
        }
        cur_i = blk_end;

        let blk_sites: Vec<usize> = (blk_start..blk_end).filter(|i| sites.contains(i)).collect();
        if blk_sites.is_empty() {
            for k in blk_start..blk_end {
                main_body.extend_from_slice(m.raw(k));
            }
            continue;
        }

        let orig_lbl = if m.op(blk_start) == OP_LABEL {
            Some(m.ops(blk_start)[0])
        } else {
            None
        };
        let has_multi = blk_sites.iter().any(|&s| expandable[&m.ops(s)[2]]);
        let loop_merge_at = (blk_start..blk_end).find(|&k| m.op(k) == OP_LOOP_MERGE);
        let mut cur_lbl = orig_lbl.unwrap_or(0);
        let mut pos = blk_start;

        // If a multi-block call sits inside a loop header, keep Phis + OpLoopMerge in the header
        // and branch to a fresh body label where multi-block expansion is legal.
        if has_multi
            && let Some(lm_idx) = loop_merge_at
            && let Some(_hdr_lbl) = orig_lbl
        {
            main_body.extend_from_slice(m.raw(blk_start));
            pos = blk_start + 1;
            while pos < blk_end && m.op(pos) == OP_PHI {
                main_body.extend_from_slice(m.raw(pos));
                pos += 1;
            }
            let body_lbl = new_id();
            main_body.extend_from_slice(m.raw(lm_idx));
            emit_inst(&mut main_body, OP_BRANCH, &[body_lbl]);
            emit_inst(&mut main_body, OP_LABEL, &[body_lbl]);
            cur_lbl = body_lbl;
        }

        for k in pos..blk_end {
            if Some(k) == loop_merge_at && has_multi {
                continue;
            }
            if !sites.contains(&k) {
                main_body.extend_from_slice(m.raw(k));
                continue;
            }
            let call_ops = m.ops(k);
            let call_res = call_ops[1];
            let callee_id = call_ops[2];
            let args = &call_ops[3..];
            let callee = &funcs[&callee_id];
            let multi = expandable[&callee_id];

            let mut remap: HashMap<u32, u32> = HashMap::new();
            let mut param_idx = 0usize;
            for ci in callee.first + 1..callee.end - 1 {
                let cop = m.op(ci);
                if cop == OP_FUNCTION_PARAMETER {
                    let arg = resolve_id(&value_remap, *args.get(param_idx)?);
                    remap.insert(m.ops(ci)[1], arg);
                    param_idx += 1;
                } else if let Some(Some(idx)) = defined_id_index(cop as u16) {
                    let cid = m.ops(ci)[idx];
                    let fresh = new_id();
                    remap.insert(cid, fresh);
                    if let Some(dlist) = target_decos.get(&cid) {
                        for &di in dlist {
                            let mut inst = m.raw(di).to_vec();
                            inst[1] = fresh;
                            new_decos.extend_from_slice(&inst);
                        }
                    }
                }
            }

            // Determine callee entry label (first OpLabel) and continuation label if multi-block.
            let mut callee_entry_lbl = None;
            for ci in callee.first + 1..callee.end - 1 {
                if m.op(ci) == OP_LABEL {
                    callee_entry_lbl = Some(remap[&m.ops(ci)[0]]);
                    break;
                }
            }
            let callee_entry_lbl = callee_entry_lbl?;
            let cont_lbl = if multi { Some(new_id()) } else { None };
            if multi {
                emit_inst(&mut main_body, OP_BRANCH, &[callee_entry_lbl]);
            }

            let mut skipped_entry_label = false;
            for ci in callee.first + 1..callee.end - 1 {
                let cop = m.op(ci);
                if cop == OP_FUNCTION_PARAMETER {
                    continue;
                }
                let mut words = m.raw(ci).to_vec();
                if let Some(Some(idx)) = defined_id_index(cop as u16) {
                    words[1 + idx] = remap[&words[1 + idx]];
                }
                rewrite_uses(cop as u16, &mut words[1..], |id| {
                    remap.get(&id).copied().unwrap_or(id)
                });
                if cop == OP_VARIABLE {
                    hoisted_vars.extend_from_slice(&words);
                    continue;
                }
                if cop == OP_LABEL && !multi && !skipped_entry_label {
                    skipped_entry_label = true;
                    continue;
                }
                if matches!(cop, OP_RETURN | OP_RETURN_VALUE) {
                    if cop == OP_RETURN_VALUE {
                        let ret_val = words[1];
                        value_remap.insert(call_res, ret_val);
                    }
                    dead_call_results.insert(call_res);
                    if let Some(clbl) = cont_lbl {
                        emit_inst(&mut main_body, OP_BRANCH, &[clbl]);
                    }
                    continue;
                }
                main_body.extend_from_slice(&words);
            }

            if let Some(clbl) = cont_lbl {
                emit_inst(&mut main_body, OP_LABEL, &[clbl]);
                cur_lbl = clbl;
            }
        }

        if let Some(orig) = orig_lbl
            && cur_lbl != orig
        {
            exit_label_map.insert(orig, cur_lbl);
        }
    }
    main_body.extend_from_slice(m.raw(main.end - 1)); // OpFunctionEnd

    // Splice hoisted Function OpVariables into main's entry block and rewrite main's uses & OpPhis.
    let mut spliced = Vec::with_capacity(main_body.len() + hoisted_vars.len());
    spliced.extend_from_slice(&main_body[..vars_insert_at]);
    spliced.extend_from_slice(&hoisted_vars);
    spliced.extend_from_slice(&main_body[vars_insert_at..]);

    let mut at = 0usize;
    while at < spliced.len() {
        let head = spliced[at];
        let wc = (head >> 16) as usize;
        if wc == 0 || at + wc > spliced.len() {
            return None;
        }
        let op = (head & 0xffff) as u16;
        let ops = &mut spliced[at + 1..at + wc];
        rewrite_uses(op, ops, |id| resolve_id(&value_remap, id));
        if u32::from(op) == OP_PHI {
            let mut k = 3usize;
            while k < ops.len() {
                if let Some(&new_pred) = exit_label_map.get(&ops[k]) {
                    ops[k] = new_pred;
                }
                k += 2;
            }
        }
        at += wc;
    }

    // Reassemble the module replacing `main` and inserting new decorations.
    let note_end = (0..m.at.len())
        .take_while(|&i| m.op(i) < OP_FUNCTION)
        .filter(|&i| matches!(m.op(i), 71..=75 | 332 | 333))
        .last()
        .map_or_else(
            || {
                (0..m.at.len())
                    .take_while(|&i| matches!(m.op(i), 2..=17 | 330 | 331))
                    .last()
                    .map_or(0, |i| i + 1)
            },
            |i| i + 1,
        );

    let mut out = Vec::with_capacity(m.words.len() + hoisted_vars.len() + new_decos.len() + spliced.len());
    out.extend_from_slice(&m.words[..5]);
    out[3] = next_id;
    let mut i = 0usize;
    while i < m.at.len() {
        if i == note_end {
            out.extend_from_slice(&new_decos);
        }
        if i == main.first {
            out.extend_from_slice(&spliced);
            i = main.end;
            continue;
        }
        if matches!(m.op(i), OP_NAME | OP_DECORATE | OP_DECORATE_ID)
            && m.ops(i).first().is_some_and(|id| dead_call_results.contains(id))
        {
            i += 1;
            continue;
        }
        out.extend_from_slice(m.raw(i));
        i += 1;
    }
    if note_end >= m.at.len() {
        out.extend_from_slice(&new_decos);
    }
    let _ = fn_order;
    let m2 = ModuleInsts { words: out, at: Vec::new() };
    Some((m2.bytes(), sites.len()))
}

/// Removes non-entry `OpFunction`s unreachable from the entry point and strips their annotations.
fn prune_dead_functions(bytes: &[u8]) -> Option<Vec<u8>> {
    let m = ModuleInsts::parse(bytes)?;
    let (entry, funcs, fn_order) = collect_functions(&m)?;
    let mut live: HashSet<u32> = HashSet::new();
    let mut work = vec![entry];
    while let Some(fid) = work.pop() {
        if !live.insert(fid) {
            continue;
        }
        let Some(f) = funcs.get(&fid) else { continue };
        for i in f.first..f.end {
            if m.op(i) == OP_FUNCTION_CALL {
                work.push(m.ops(i)[2]);
            }
        }
    }
    if live.len() == fn_order.len() {
        return None;
    }
    let mut dead_ids: HashSet<u32> = HashSet::new();
    for (&fid, f) in &funcs {
        if live.contains(&fid) {
            continue;
        }
        dead_ids.insert(fid);
        for i in f.first + 1..f.end {
            if let Some(Some(idx)) = defined_id_index(m.op(i) as u16)
                && let Some(&id) = m.ops(i).get(idx)
            {
                dead_ids.insert(id);
            }
        }
    }
    let mut out = Vec::with_capacity(m.words.len());
    out.extend_from_slice(&m.words[..5]);
    let mut in_dead_fn = false;
    for i in 0..m.at.len() {
        let op = m.op(i);
        if op == OP_FUNCTION {
            in_dead_fn = !live.contains(&m.ops(i)[1]);
        }
        if in_dead_fn {
            if op == OP_FUNCTION_END {
                in_dead_fn = false;
            }
            continue;
        }
        if matches!(op, OP_NAME | OP_DECORATE | OP_DECORATE_ID)
            && m.ops(i).first().is_some_and(|id| dead_ids.contains(id))
        {
            continue;
        }
        out.extend_from_slice(m.raw(i));
    }
    Some(ModuleInsts { words: out, at: Vec::new() }.bytes())
}

pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, usize)> {
    let pinned = super::inline_auto::pinned_ids(spirv);
    let mut cur = spirv.to_vec();
    let mut total = 0usize;
    for _ in 0..MAX_PASSES {
        let Some((next, count)) = expand_once(&cur, &pinned) else { break };
        cur = next;
        total += count;
    }
    if total == 0 {
        return None;
    }
    if let Some(pruned) = prune_dead_functions(&cur) {
        cur = pruned;
    }
    Some((cur, total))
}
