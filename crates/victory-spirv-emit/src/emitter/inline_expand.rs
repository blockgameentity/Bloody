//! Post-emission loop-call expansion: replaces `Inline` `OpFunctionCall`s inside structured loop
//! spans of the entry point with the callee's instructions/blocks at each call site.
//!
//! [`super::inline_loops`] clones `DontInline` loop helpers as `Inline`, which leaves
//! `OpFunctionCall` instructions in loop bodies (`7de70a3e` `loop_calls = 23`, `f3e2d16a` `4`,
//! `394150c6`/`d90c6caa` `2`). Expanding those `Inline` callees (and any nested `Inline` callees
//! they call inside loops) removes every `OpFunctionCall` from loops and exposes their bodies and
//! local `OpVariable`s to [`super::reg_opt`] and driver load scheduling.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::inline_loops::{DenseU32, ModuleInsts};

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
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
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
    id: u32,
    first: usize,
    end: usize,
    control: u32,
}

/// Checks that `func` has supported instructions, Function-class locals only, and a single
/// `OpReturn`/`OpReturnValue` terminator at its last block, returning `multi_block`.
fn inspect_callee(m: &ModuleInsts, f: &Func, scratch: &mut Vec<u32>) -> Option<bool> {
    let mut labels = 0usize;
    let mut ends = 0usize;
    for i in f.first + 1..f.end - 1 {
        let op = m.op(i);
        defined_id_index(op as u16)?;
        let ops = m.ops(i);
        scratch.clear();
        scratch.extend_from_slice(ops);
        if !rewrite_uses(op as u16, scratch, |id| id) {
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
        }
        if labels == 1 && op == OP_PHI {
            return None;
        }
    }
    if ends != 1 || labels == 0 {
        return None;
    }
    Some(labels > 1)
}

fn collect_functions(m: &ModuleInsts) -> Option<(usize, HashMap<u32, usize>, Vec<Func>)> {
    let mut func_idx = HashMap::default();
    let mut funcs = Vec::new();
    let mut entry = None;
    let mut open: Option<(u32, usize, u32)> = None;
    for i in 0..m.at.len() {
        match m.op(i) {
            OP_ENTRY_POINT if entry.is_none() => entry = Some(m.ops(i)[1]),
            OP_FUNCTION => {
                let ops = m.ops(i);
                open = Some((ops[1], i, ops[2]));
            }
            OP_FUNCTION_END => {
                let (id, first, control) = open.take()?;
                func_idx.insert(id, funcs.len());
                funcs.push(Func { id, first, end: i + 1, control });
            }
            _ => {}
        }
    }
    let &entry_idx = func_idx.get(&entry?)?;
    Some((entry_idx, func_idx, funcs))
}

#[inline]
fn resolve_id(map: &DenseU32, mut id: u32) -> u32 {
    while let Some(next) = map.get(id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

#[inline]
fn emit_inst(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

/// Runs one expansion pass over all loop calls in the entry point whose callee is `Inline`.
fn expand_once(m: &ModuleInsts, pinned: &HashSet<u32>) -> Option<(ModuleInsts, usize)> {
    let orig_bound = m.words[3] as usize;
    let (entry_idx, func_idx, funcs) = collect_functions(m)?;
    let main = &funcs[entry_idx];
    let main_len = main.end - main.first;

    // Build loop coverage using O(main_len) difference array.
    let mut label_at: HashMap<u32, usize> = HashMap::default();
    for i in main.first..main.end {
        if m.op(i) == OP_LABEL {
            label_at.insert(m.ops(i)[0], i);
        }
    }
    let mut diff = vec![0i32; main_len + 1];
    let mut header = main.first;
    let mut has_loop = false;
    for i in main.first..main.end {
        match m.op(i) {
            OP_LABEL => header = i,
            OP_LOOP_MERGE => {
                if let Some(&m_idx) = label_at.get(&m.ops(i)[0]).filter(|&&idx| idx > header) {
                    diff[header - main.first] += 1;
                    diff[m_idx - main.first] -= 1;
                    has_loop = true;
                }
            }
            _ => {}
        }
    }
    if !has_loop {
        return None;
    }

    let mut expandable = vec![-1i8; funcs.len()]; // -1 = no, 0 = single-block, 1 = multi-block
    let mut scratch = Vec::with_capacity(16);
    for (fi, func) in funcs.iter().enumerate() {
        if fi == entry_idx
            || (func.control & INLINE) == 0
            || (func.control & DONT_INLINE) != 0
            || pinned.contains(&func.id)
        {
            continue;
        }
        if let Some(multi) = inspect_callee(m, func, &mut scratch) {
            expandable[fi] = i8::from(multi);
        }
    }

    let mut is_site = vec![false; main_len];
    let mut site_count = 0usize;
    let mut depth = 0i32;
    for i in main.first..main.end {
        depth += diff[i - main.first];
        if depth > 0
            && m.op(i) == OP_FUNCTION_CALL
            && func_idx.get(&m.ops(i)[2]).is_some_and(|&fi| expandable[fi] >= 0)
        {
            is_site[i - main.first] = true;
            site_count += 1;
        }
    }
    if site_count == 0 {
        return None;
    }

    let mut next_id = m.words[3];
    let mut new_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Index OpDecorate / OpDecorateId for copying onto cloned instructions (sparse: few targets).
    let mut target_decos: HashMap<u32, Vec<usize>> = HashMap::default();
    for i in 0..m.at.len() {
        if matches!(m.op(i), OP_DECORATE | OP_DECORATE_ID)
            && let Some(&target) = m.ops(i).first()
        {
            target_decos.entry(target).or_default().push(i);
        }
    }

    let mut hoisted_vars: Vec<u32> = Vec::new();
    let mut new_decos: Vec<u32> = Vec::new();
    let mut value_remap = DenseU32::new(orig_bound, 0);
    let mut has_value_remap = false;
    let mut dead_call_results: HashSet<u32> = HashSet::default();
    let mut exit_label_map: HashMap<u32, u32> = HashMap::default();
    let mut remap = DenseU32::new(orig_bound, 0);
    let mut remap_dirty: Vec<u32> = Vec::new();
    let mut inst_buf: Vec<u32> = Vec::with_capacity(16);
    let mut main_body: Vec<u32> = Vec::with_capacity(
        m.at.get(main.end).copied().unwrap_or(m.words.len()) - m.at[main.first],
    );

    let mut cur_i = main.first;
    while cur_i < main.end && matches!(m.op(cur_i), OP_FUNCTION | OP_FUNCTION_PARAMETER) {
        main_body.extend_from_slice(m.raw(cur_i));
        cur_i += 1;
    }
    if cur_i >= main.end || m.op(cur_i) != OP_LABEL {
        return None;
    }
    main_body.extend_from_slice(m.raw(cur_i));
    cur_i += 1;
    while cur_i < main.end && m.op(cur_i) == OP_VARIABLE {
        main_body.extend_from_slice(m.raw(cur_i));
        cur_i += 1;
    }
    let vars_insert_at = main_body.len();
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

        let mut has_site = false;
        let mut has_multi = false;
        let mut loop_merge_at = None;
        for k in blk_start..blk_end {
            let op = m.op(k);
            if op == OP_LOOP_MERGE && loop_merge_at.is_none() {
                loop_merge_at = Some(k);
            }
            if is_site[k - main.first] {
                has_site = true;
                if let Some(&fi) = func_idx.get(&m.ops(k)[2])
                    && expandable[fi] == 1
                {
                    has_multi = true;
                }
            }
        }
        if !has_site {
            let w_start = m.at[blk_start];
            let w_end = m.at.get(blk_end).copied().unwrap_or(m.words.len());
            main_body.extend_from_slice(&m.words[w_start..w_end]);
            continue;
        }

        let orig_lbl = (m.op(blk_start) == OP_LABEL).then(|| m.ops(blk_start)[0]);
        let mut cur_lbl = orig_lbl.unwrap_or(0);
        let mut pos = blk_start;

        if has_multi
            && let Some(lm_idx) = loop_merge_at
            && orig_lbl.is_some()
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
            if !is_site[k - main.first] {
                main_body.extend_from_slice(m.raw(k));
                continue;
            }
            let call_ops = m.ops(k);
            let call_res = call_ops[1];
            let &fi = func_idx.get(&call_ops[2])?;
            let args = &call_ops[3..];
            let callee = &funcs[fi];
            let multi = expandable[fi] == 1;

            for id in remap_dirty.drain(..) {
                remap.clear_key(id);
            }
            let mut param_idx = 0usize;
            for ci in callee.first + 1..callee.end - 1 {
                let cop = m.op(ci);
                if cop == OP_FUNCTION_PARAMETER {
                    let arg = if has_value_remap {
                        resolve_id(&value_remap, *args.get(param_idx)?)
                    } else {
                        *args.get(param_idx)?
                    };
                    let pid = m.ops(ci)[1];
                    remap.insert(pid, arg);
                    remap_dirty.push(pid);
                    param_idx += 1;
                } else if let Some(Some(idx)) = defined_id_index(cop as u16) {
                    let cid = m.ops(ci)[idx];
                    let fresh = new_id();
                    remap.insert(cid, fresh);
                    remap_dirty.push(cid);
                    if let Some(dlist) = target_decos.get(&cid) {
                        for &di in dlist {
                            inst_buf.clear();
                            inst_buf.extend_from_slice(m.raw(di));
                            inst_buf[1] = fresh;
                            new_decos.extend_from_slice(&inst_buf);
                        }
                    }
                }
            }

            let mut callee_entry_lbl = None;
            for ci in callee.first + 1..callee.end - 1 {
                if m.op(ci) == OP_LABEL {
                    callee_entry_lbl = remap.get(m.ops(ci)[0]);
                    break;
                }
            }
            let callee_entry_lbl = callee_entry_lbl?;
            let cont_lbl = multi.then(&mut new_id);
            if multi {
                emit_inst(&mut main_body, OP_BRANCH, &[callee_entry_lbl]);
            }

            let mut skipped_entry_label = false;
            for ci in callee.first + 1..callee.end - 1 {
                let cop = m.op(ci);
                if cop == OP_FUNCTION_PARAMETER {
                    continue;
                }
                inst_buf.clear();
                inst_buf.extend_from_slice(m.raw(ci));
                if let Some(Some(idx)) = defined_id_index(cop as u16) {
                    inst_buf[1 + idx] = remap.get(inst_buf[1 + idx])?;
                }
                rewrite_uses(cop as u16, &mut inst_buf[1..], |id| remap.get(id).unwrap_or(id));
                if cop == OP_VARIABLE {
                    hoisted_vars.extend_from_slice(&inst_buf);
                    continue;
                }
                if cop == OP_LABEL && !multi && !skipped_entry_label {
                    skipped_entry_label = true;
                    continue;
                }
                if matches!(cop, OP_RETURN | OP_RETURN_VALUE) {
                    if cop == OP_RETURN_VALUE {
                        value_remap.insert(call_res, inst_buf[1]);
                        has_value_remap = true;
                    }
                    dead_call_results.insert(call_res);
                    if let Some(clbl) = cont_lbl {
                        emit_inst(&mut main_body, OP_BRANCH, &[clbl]);
                    }
                    continue;
                }
                main_body.extend_from_slice(&inst_buf);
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
    main_body.extend_from_slice(m.raw(main.end - 1));

    let mut spliced = Vec::with_capacity(main_body.len() + hoisted_vars.len());
    spliced.extend_from_slice(&main_body[..vars_insert_at]);
    spliced.extend_from_slice(&hoisted_vars);
    spliced.extend_from_slice(&main_body[vars_insert_at..]);

    if has_value_remap || !exit_label_map.is_empty() {
        let mut at = 0usize;
        while at < spliced.len() {
            let head = spliced[at];
            let wc = (head >> 16) as usize;
            if wc == 0 || at + wc > spliced.len() {
                return None;
            }
            let op = (head & 0xffff) as u16;
            let ops = &mut spliced[at + 1..at + wc];
            if has_value_remap {
                rewrite_uses(op, ops, |id| resolve_id(&value_remap, id));
            }
            if !exit_label_map.is_empty() && u32::from(op) == OP_PHI {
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
    }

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
    Some((ModuleInsts::from_words(out)?, site_count))
}

/// Removes non-entry `OpFunction`s unreachable from the entry point and strips their annotations.
fn prune_dead_functions(m: &ModuleInsts) -> Option<ModuleInsts> {
    let (entry_idx, func_idx, funcs) = collect_functions(m)?;
    let mut live = vec![false; funcs.len()];
    let mut live_count = 0usize;
    let mut work = vec![entry_idx];
    while let Some(fi) = work.pop() {
        if live[fi] {
            continue;
        }
        live[fi] = true;
        live_count += 1;
        let f = &funcs[fi];
        for i in f.first..f.end {
            if m.op(i) == OP_FUNCTION_CALL
                && let Some(&ci) = func_idx.get(&m.ops(i)[2])
            {
                work.push(ci);
            }
        }
    }
    if live_count == funcs.len() {
        return None;
    }
    let mut dead_ids: HashSet<u32> = HashSet::default();
    for (fi, f) in funcs.iter().enumerate() {
        if live[fi] {
            continue;
        }
        dead_ids.insert(f.id);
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
            in_dead_fn = func_idx.get(&m.ops(i)[1]).is_none_or(|&fi| !live[fi]);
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
    ModuleInsts::from_words(out)
}

pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, usize)> {
    let pinned = super::inline_auto::pinned_ids(spirv);
    let mut cur = ModuleInsts::parse(spirv)?;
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
    Some((cur.bytes(), total))
}
