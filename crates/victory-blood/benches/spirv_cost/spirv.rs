use std::collections::HashMap;
use victory_blood::spirv_cost::{RawSpirvCost, SpirvScanSummary};
use crate::Rng;

pub(crate) const MAGIC: u32 = 0x0723_0203;
pub(crate) const OP_NAME: u32 = 5;
pub(crate) const OP_LINE: u32 = 8;
pub(crate) const OP_ENTRY_POINT: u32 = 15;
pub(crate) const OP_FUNCTION: u32 = 54;
pub(crate) const OP_FUNCTION_END: u32 = 56;
pub(crate) const OP_FUNCTION_CALL: u32 = 57;
pub(crate) const OP_LOOP_MERGE: u32 = 246;
pub(crate) const OP_SELECTION_MERGE: u32 = 247;
pub(crate) const OP_LABEL: u32 = 248;
pub(crate) const OP_NO_LINE: u32 = 317;
pub(crate) const DONT_INLINE: u32 = 0x2;

pub(crate) const NONCODE_LO: u64 = 0x0140_0000_0000_0100;
pub(crate) const SPECIAL_LO: u64 = 0x0340_0000_0000_8020;

pub(crate) const NAME_GUAR: u32 = 0x7261_7567;
pub(crate) const NAME_DED_: u32 = 0x5f64_6564;
pub(crate) const NAME_PTR_: u32 = 0x5f72_7470;
pub(crate) const NAME_CHEC: u32 = 0x6365_6863;
pub(crate) const NAME_K: u32 = 0x6b;
pub(crate) const NAME_RESO: u32 = 0x6f73_6572;
pub(crate) const NAME_LVE_: u32 = 0x5f65_766c;

pub(crate) const FLAG_GUARD: u32 = 1;
pub(crate) const FLAG_RESOLVE: u32 = 2;
pub(crate) const FLAG_DONT_INLINE: u32 = 4;
pub(crate) const FLAG_SEEN_FUNC: u32 = 8;
pub(crate) const HASH_MIX: u32 = 0x9e37_79b9;


fn push_op(out: &mut Vec<u32>, code: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | code);
    out.extend_from_slice(operands);
}

fn push_name(out: &mut Vec<u32>, id: u32, s: &str) {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    let mut operands = Vec::with_capacity(1 + b.len() / 4);
    operands.push(id);
    operands.extend(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    push_op(out, OP_NAME, &operands);
}

/// Generates a realistic SPIR-V module of approximately `target_words` words.
pub(crate) fn make_spirv_module(target_words: usize) -> Vec<u32> {
    let mut m = Vec::with_capacity(target_words + 256);
    m.extend_from_slice(&[MAGIC, 0x0001_0600, 0, 500_000, 0]);
    let entry_id = 2u32;
    push_op(&mut m, OP_ENTRY_POINT, &[5, entry_id, 0x6e69_616d, 0]);

    // Realistic mix of guarded, ptr_check, resolve, and decoy OpNames.
    let mut next_id = 10u32;
    let mut guard_ids = Vec::new();
    let mut resolve_ids = Vec::new();
    let mut plain_ids = Vec::new();
    let n_helpers = (target_words / 2500).clamp(8, 128);
    for i in 0..n_helpers {
        let id = next_id;
        next_id += 1;
        match i % 4 {
            0 => {
                push_name(&mut m, id, &format!("guarded_load_{i}"));
                guard_ids.push(id);
            }
            1 => {
                push_name(&mut m, id, &format!("ptr_check_addr_{i}"));
                guard_ids.push(id);
            }
            2 => {
                push_name(&mut m, id, &format!("resolve_table_{i}"));
                resolve_ids.push(id);
            }
            _ => {
                push_name(&mut m, id, &format!("helper_math_fn_{i}"));
                plain_ids.push(id);
            }
        }
    }
    // Add extra decoy OpNames (variables, structs) typical of real shaders.
    let n_decoy = (target_words / 400).clamp(16, 400);
    for i in 0..n_decoy {
        push_name(&mut m, 1000 + i as u32, &format!("v_tmp_reg_lane_{i}"));
    }

    // Emit helper functions (half DontInline).
    let mut all_helpers = Vec::new();
    all_helpers.extend_from_slice(&guard_ids);
    all_helpers.extend_from_slice(&resolve_ids);
    all_helpers.extend_from_slice(&plain_ids);
    let mut label_id = 10_000u32;
    for (idx, &fid) in all_helpers.iter().enumerate() {
        let ctrl = if idx % 2 == 0 { DONT_INLINE } else { 0 };
        push_op(&mut m, OP_FUNCTION, &[20, fid, ctrl, 21]);
        push_op(&mut m, OP_LABEL, &[label_id]);
        label_id += 1;
        for j in 0..4u32 {
            // Typical OpFAdd / OpIMul / OpLoad 4-word instructions.
            push_op(&mut m, 129, &[20, next_id, 50 + j, 60 + j]);
            next_id += 1;
        }
        push_op(&mut m, 253, &[]);
        push_op(&mut m, OP_FUNCTION_END, &[]);
    }

    // Entry point with nested loops and realistic ALU/memory mix.
    push_op(&mut m, OP_FUNCTION, &[20, entry_id, 0, 21]);
    push_op(&mut m, OP_LABEL, &[label_id]);
    label_id += 1;
    let mut rng = Rng(0x1234_5678_9abc_def0 ^ target_words as u64);
    let n_outer_loops = (target_words / 10_000).clamp(2, 16);
    let budget_per_loop = ((target_words.saturating_sub(m.len())) / n_outer_loops).max(200);
    for l in 0..n_outer_loops {
        let outer_hdr = label_id;
        let outer_merge = label_id + 1;
        let outer_cont = label_id + 2;
        let inner_hdr = label_id + 3;
        let inner_merge = label_id + 4;
        let inner_cont = label_id + 5;
        label_id += 6;

        push_op(&mut m, 249, &[outer_hdr]);
        push_op(&mut m, OP_LABEL, &[outer_hdr]);
        push_op(&mut m, OP_LOOP_MERGE, &[outer_merge, outer_cont, 0]);
        push_op(&mut m, OP_FUNCTION_CALL, &[20, next_id, resolve_ids[l % resolve_ids.len()]]);
        next_id += 1;
        push_op(&mut m, 249, &[inner_hdr]);
        push_op(&mut m, OP_LABEL, &[inner_hdr]);
        push_op(&mut m, OP_LOOP_MERGE, &[inner_merge, inner_cont, 0]);

        let target_end = m.len() + budget_per_loop;
        let mut step = 0usize;
        while m.len() + 16 < target_end {
            let r = rng.next() & 63;
            if r == 0 {
                let callee = all_helpers[(rng.next() as usize) % all_helpers.len()];
                push_op(&mut m, OP_FUNCTION_CALL, &[20, next_id, callee]);
                next_id += 1;
            } else if r == 1 {
                let sel_merge = label_id;
                label_id += 1;
                push_op(&mut m, OP_SELECTION_MERGE, &[sel_merge, 0]);
                push_op(&mut m, 249, &[sel_merge]);
                push_op(&mut m, OP_LABEL, &[sel_merge]);
            } else if r == 2 {
                push_op(&mut m, OP_LINE, &[1, step as u32, 0]);
            } else if r == 3 {
                push_op(&mut m, OP_NO_LINE, &[]);
            } else {
                // Typical 4-6 word ALU/load instruction (opcodes 65..220).
                let op = 65 + ((r as u32) * 3) % 150;
                match r & 3 {
                    0 => {
                        push_op(&mut m, op, &[20, next_id, 50, 51, 52]);
                    }
                    1 => {
                        push_op(&mut m, op, &[20, next_id, 50, 51]);
                    }
                    2 => {
                        push_op(&mut m, op, &[20, next_id, 50, 51, 52, 53]);
                    }
                    _ => {
                        push_op(&mut m, op, &[20, next_id, 50]);
                    }
                }
                next_id += 1;
            }
            step += 1;
        }
        push_op(&mut m, 249, &[inner_cont]);
        push_op(&mut m, OP_LABEL, &[inner_cont]);
        push_op(&mut m, 249, &[inner_hdr]);
        push_op(&mut m, OP_LABEL, &[inner_merge]);
        push_op(&mut m, 249, &[outer_cont]);
        push_op(&mut m, OP_LABEL, &[outer_cont]);
        push_op(&mut m, 249, &[outer_hdr]);
        push_op(&mut m, OP_LABEL, &[outer_merge]);
    }
    push_op(&mut m, 253, &[]);
    push_op(&mut m, OP_FUNCTION_END, &[]);
    m
}

// --- Exact replica of live `crates/victory-shaders/src/spirv_cost.rs::analyse` ---

fn live_string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn live_structural(op: u32) -> bool {
    matches!(op, OP_LABEL | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_LINE | OP_NO_LINE)
}

fn live_is_guard(name: &str) -> bool {
    name.starts_with("guarded_") || name.starts_with("ptr_check")
}

#[inline(never)]
pub(crate) fn live_spirv_analyse(words: &[u32]) -> Option<RawSpirvCost> {
    if words.len() < 5 || words[0] != MAGIC {
        return None;
    }
    let mut insts: Vec<(u32, usize)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (wc, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if wc == 0 || at + wc > words.len() {
            return None;
        }
        insts.push((op, at));
        at += wc;
    }
    let operand = |i: usize, k: usize| words.get(insts[i].1 + k).copied().unwrap_or(0);
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut control: HashMap<u32, u32> = HashMap::new();
    let mut entry = None;
    for (i, &(op, start)) in insts.iter().enumerate() {
        let wc = (words[start] >> 16) as usize;
        match op {
            OP_NAME => {
                names.insert(operand(i, 1), live_string(&words[start + 2..start + wc]));
            }
            OP_ENTRY_POINT if entry.is_none() => entry = Some(operand(i, 2)),
            OP_FUNCTION => {
                control.insert(operand(i, 2), operand(i, 3));
            }
            _ => {}
        }
    }
    let mut cost = RawSpirvCost {
        bytes: words.len() as u64 * 4,
        functions: control.len() as u32,
        ..RawSpirvCost::default()
    };
    let (mut current, mut in_entry) = (None, false);
    let mut labels: HashMap<u32, usize> = HashMap::new();
    let mut loops: Vec<(usize, u32)> = Vec::new();
    let mut calls: Vec<(usize, u32)> = Vec::new();
    let mut block = 0usize;
    for (i, &(op, _)) in insts.iter().enumerate() {
        match op {
            OP_FUNCTION => {
                current = Some(operand(i, 2));
                in_entry = current == entry;
            }
            OP_FUNCTION_END => {
                current = None;
                in_entry = false;
            }
            _ => {}
        }
        if current.is_none() {
            continue;
        }
        if !live_structural(op) && op != OP_FUNCTION {
            cost.insts += 1;
        }
        if op == OP_FUNCTION_CALL {
            let callee = operand(i, 3);
            cost.calls += 1;
            cost.dont_inline += u32::from(control.get(&callee).is_some_and(|c| c & DONT_INLINE != 0));
            let name = names.get(&callee).map_or("", String::as_str);
            cost.guard += u32::from(live_is_guard(name));
            cost.resolve += u32::from(name.starts_with("resolve_"));
            if in_entry {
                calls.push((i, callee));
            }
        }
        if !in_entry {
            continue;
        }
        match op {
            OP_LABEL => {
                block = i;
                labels.insert(operand(i, 1), i);
            }
            OP_LOOP_MERGE => loops.push((block, operand(i, 1))),
            _ => {}
        }
    }
    let ranges: Vec<(usize, usize)> =
        loops.iter().filter_map(|&(h, merge)| labels.get(&merge).filter(|&&m| m > h).map(|&m| (h, m))).collect();
    cost.loops = ranges.len() as u32;
    let innermost = |p: usize| {
        ranges.iter().enumerate().filter(|(_, r)| r.0 <= p && p < r.1).min_by_key(|(_, r)| r.1 - r.0).map(|(k, _)| k)
    };
    let mut per: Vec<(u32, u32)> = vec![(0, 0); ranges.len()];
    for &(p, callee) in &calls {
        if let Some(k) = innermost(p) {
            per[k].0 += 1;
            per[k].1 += u32::from(control.get(&callee).is_some_and(|c| c & DONT_INLINE != 0));
        }
    }
    if let Some((k, &(n, d))) = per.iter().enumerate().max_by_key(|(k, (n, _))| (*n, std::cmp::Reverse(ranges[*k].1 - ranges[*k].0))) {
        cost.loop_calls = n;
        cost.loop_dont_inline = d;
        let (h, m) = ranges[k];
        cost.loop_insts = (h..m).filter(|&p| innermost(p) == Some(k) && !live_structural(insts[p].0)).count() as u32;
    }
    Some(cost)
}

// --- Matched zero-alloc safe Rust single-pass scanner ---

#[inline(always)]
pub(crate) fn rs_is_code(op: u32) -> u64 {
    let lo_hit = op < 64 && (((NONCODE_LO >> (op & 63)) & 1) != 0);
    let hi_hit = op.wrapping_sub(246) <= 2 || op == 317;
    u64::from(!(lo_hit || hi_hit))
}

#[inline(always)]
pub(crate) fn rs_is_special(op: u32) -> bool {
    let lo_hit = op < 64 && (((SPECIAL_LO >> (op & 63)) & 1) != 0);
    lo_hit || op == OP_LOOP_MERGE || op == OP_LABEL
}

#[inline(always)]
pub(crate) fn rs_classify_name(words: &[u32], str_at: usize, wc: usize) -> u32 {
    if wc < 4 {
        return 0;
    }
    let w0 = words[str_at];
    let w1 = words[str_at + 1];
    if w0 == NAME_GUAR && w1 == NAME_DED_ {
        return FLAG_GUARD;
    }
    if w0 == NAME_RESO && w1 == NAME_LVE_ {
        return FLAG_RESOLVE;
    }
    if w0 == NAME_PTR_ && w1 == NAME_CHEC && wc >= 5 && (words[str_at + 2] & 0xff) == NAME_K {
        return FLAG_GUARD;
    }
    0
}

#[inline(never)]
pub(crate) fn safe_rust_spirv_scan(words: &[u32]) -> Option<SpirvScanSummary> {
    let n = words.len();
    if n < 5 || words[0] != MAGIC {
        return None;
    }
    let (mut insts, mut functions, mut calls) = (0u64, 0u64, 0u64);
    let (mut entry_loops, mut entry_labels) = (0u64, 0u64);
    let (mut guard_names, mut resolve_names, mut di_funcs) = (0u64, 0u64, 0u64);
    let (mut has_entry, mut entry_id) = (false, 0u32);
    let (mut in_func, mut in_entry) = (0u64, 0u64);
    let mut at = 5usize;
    while at < n {
        let word = words[at];
        let wc = (word >> 16) as usize;
        let op = word & 0xffff;
        if wc == 0 || wc > n - at {
            return None;
        }
        if op.wrapping_sub(58) < 188 {
            insts += in_func;
            at += wc;
            continue;
        }
        insts += in_func & rs_is_code(op);
        if rs_is_special(op) {
            match op {
                OP_FUNCTION => {
                    let fid = if wc > 2 { words[at + 2] } else { 0 };
                    let ctrl = if wc > 3 { words[at + 3] } else { 0 };
                    functions += 1;
                    di_funcs += u64::from((ctrl & DONT_INLINE) >> 1);
                    in_func = 1;
                    in_entry = u64::from(has_entry && fid == entry_id);
                }
                OP_FUNCTION_END => {
                    in_func = 0;
                    in_entry = 0;
                }
                OP_FUNCTION_CALL => calls += in_func,
                OP_LABEL => entry_labels += in_entry,
                OP_LOOP_MERGE => entry_loops += in_entry,
                OP_NAME => {
                    let tag = rs_classify_name(words, at + 2, wc);
                    guard_names += u64::from(tag & FLAG_GUARD);
                    resolve_names += u64::from((tag & FLAG_RESOLVE) >> 1);
                }
                OP_ENTRY_POINT if !has_entry => {
                    entry_id = if wc > 2 { words[at + 2] } else { 0 };
                    has_entry = true;
                }
                _ => {}
            }
        }
        at += wc;
    }
    Some(SpirvScanSummary {
        bytes: (n as u64) << 2,
        insts,
        functions,
        calls,
        entry_loops,
        entry_labels,
        guard_names,
        resolve_names,
        dont_inline_funcs: di_funcs,
        entry_id,
    })
}

