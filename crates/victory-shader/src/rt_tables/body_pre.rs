//! Pre-body scalar registers for 32-bit two-level walks:
//! 1. An SGPR holding the candidate's top-level instance node pointer (the same value
//!    the top-level `image_bvh_intersect_ray` reads), kept as `Kind::Address` inside the
//!    body so `s_cmp_lg_u32 s_inst, 0` works as a status test and `cut::listed` writes
//!    `s_inst = 1` in the query head.
//! 2. An SGPR holding a literal constant (`s_mov_b32` / `s_movk_i32`) set in the body's
//!    immediate predecessor block before the body starts (e.g. `s_movk_i32 s3, 0xff`
//!    hoisted above `c`), restored in the query head so no dead walk value is read.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::body::Range;
use super::types::Site;
use super::walk::{address, inst_at};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};

/// Scalar constants `(sgpr, value)` set in the body's sole predecessor block right before `c`
/// (and not overwritten between the move and `c`).
pub(super) fn hoisted_consts(p: &Program, body: &Range) -> Vec<(u8, u32)> {
    let (cb, ci) = body.c;
    // Check instructions in `cb` before `ci` first; if `ci == 0`, check the sole predecessor.
    let slices: Vec<&[Inst]> = if ci > 0 {
        vec![&p.blocks[cb].insts[..ci]]
    } else if p.blocks[cb].preds.len() == 1 {
        let pred = p.blocks[cb].preds[0];
        vec![&p.blocks[pred].insts]
    } else {
        return Vec::new();
    };
    let mut found: HashMap<u8, Option<u32>> = HashMap::new();
    for slice in slices {
        for inst in slice {
            for &(r, _) in &inst.writes {
                if let Reg::S(s) = r {
                    found.insert(s, None);
                }
            }
            if let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 1 }), src, imm } = &inst.fields {
                let val = match (inst.name(), src.first(), imm) {
                    ("s_movk_i32", _, Some(k)) => Some(i32::from(*k as i16) as u32),
                    ("s_mov_b32", Some(Operand::Const(c @ 128..=192)), _) => Some(u32::from(*c) - 128),
                    ("s_mov_b32", Some(Operand::Const(c @ 193..=208)), _) => Some((192 - i32::from(*c)) as u32),
                    ("s_mov_b32", Some(Operand::Literal(x)), _) => Some(*x),
                    _ => None,
                };
                if let Some(v) = val {
                    found.insert(*code, Some(v));
                }
            }
        }
    }
    let mut out: Vec<(u8, u32)> = found
        .into_iter()
        .filter_map(|(s, v)| v.map(|k| (s, k)))
        .collect();
    out.sort_by_key(|x| x.0);
    out
}

/// If `site` is a 32-bit two-level walk (`site.bottom.is_some()`), returns any SGPR read
/// inside `body` whose value at `c` traces through copies/phis directly to the same value
/// read as the top-level `image_bvh_intersect_ray` node pointer.
pub(super) fn body_instance_sgprs(p: &Program, w: &[bool], site: &Site, body: &Range) -> Vec<u8> {
    if site.bottom.is_none() {
        return Vec::new();
    }
    let mut defs: HashMap<Value, &Inst> = HashMap::new();
    let mut phis: HashMap<Value, &[Value]> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if !w[b] {
            continue;
        }
        for ph in &blk.phis {
            phis.insert(ph.value, ph.args.as_slice());
        }
        for inst in &blk.insts {
            for &(_, v) in &inst.writes {
                defs.insert(v, inst);
            }
        }
    }
    let behind = |mut v: Value| -> Value {
        let mut seen = HashSet::new();
        while seen.insert(v) {
            if let Some(args) = phis.get(&v) {
                let mut others = args.iter().copied().filter(|&a| a != v);
                match others.next() {
                    Some(first) if others.all(|a| a == first) => v = first,
                    _ => break,
                }
                continue;
            }
            let Some(&inst) = defs.get(&v) else { break };
            if !matches!(inst.name(), "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32") {
                break;
            }
            let next = match &inst.fields {
                Fields::Valu(v) => v.src.first(),
                Fields::Sop { src, .. } => src.first(),
                _ => None,
            }
            .and_then(|op| match *op {
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
                _ => None,
            });
            let Some(next) = next else { break };
            v = next;
        }
        v
    };
    let Some((_, test)) = inst_at(p, site.test) else { return Vec::new() };
    let Some(node_v) = address(test).and_then(|a| test.read(Reg::V(*a.first()?))) else {
        return Vec::new();
    };
    let top_node = behind(node_v);
    // Find `s_load_dwordx4` / `s_lshl_b64` inside `w` whose base address depends on `top_node`
    // (the candidate instance's header and BLAS/instance base, e.g. `s[24:27]` / `s[14:15]`,
    // `s[30:31]`). Treating them as `Kind::Address` inside the body lets `flow.rs` verify that
    // every use flows exclusively into listed `Field` loads or a `status_test`.
    let mut addr_vals: HashSet<Value> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (b, blk) in p.blocks.iter().enumerate() {
            if !w[b] {
                continue;
            }
            for inst in &blk.insts {
                if inst.machine.offset == site.test || inst.machine.offset == site.bottom.unwrap_or(0) {
                    continue;
                }
                let uses_top = inst.reads[..inst.src_reads]
                    .iter()
                    .any(|&(_, v)| behind(v) == top_node || addr_vals.contains(&v));
                if uses_top
                    && (matches!(inst.fields, Fields::Smem { .. })
                        || matches!(
                            inst.name(),
                            "s_mov_b32" | "s_and_b32" | "s_or_b32" | "s_lshl_b64" | "s_lshr_b64" | "s_lshr_b32"
                        ))
                {
                    for &(_, v) in &inst.writes {
                        changed |= addr_vals.insert(v);
                    }
                }
            }
        }
    }
    let mut found = BTreeSet::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if !body.blocks[b] {
            continue;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            if !body.contains(b, i) {
                continue;
            }
            for &(r, v) in &inst.reads[..inst.src_reads] {
                if let Reg::S(s) = r {
                    let is_cmp = (inst.name() == "s_cmp_lg_u32" || inst.name() == "s_cmp_eq_u32")
                        && behind(v) == top_node;
                    let is_addr = addr_vals.contains(&v)
                        && matches!(inst.fields, Fields::Sop { .. })
                        && matches!(inst.name(), "s_and_b32" | "s_add_u32" | "s_addc_u32" | "s_or_b32");
                    if is_cmp || is_addr {
                        found.insert(s);
                    }
                }
            }
        }
    }
    found.into_iter().collect()
}

/// If a non-opaque body computes its `HitKind` via `v_cndmask_b32 v_kind, 0xff, v_fe, vcc`
/// (reading `vcc` computed just before `c`), returns that instruction's byte offset.
/// Because `cut::listed` writes the exact host `CandidateHitKind` (winding already applied)
/// into `v_kind` at `c`, `cut::listed` NOPs this select so stale `vcc` cannot clobber it.
pub(super) fn body_kind_select(p: &Program, site: &Site, body: &Range) -> Option<usize> {
    let kind_reg = body_kind_reg(site)?;
    for (b, blk) in p.blocks.iter().enumerate() {
        if !body.blocks[b] {
            continue;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            if !body.contains(b, i) || inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            let Some(Operand::Vector { reg: dst, dwords: 1 }) = v.dst else { continue };
            if dst != kind_reg {
                continue;
            }
            let (Some(a), Some(b_op)) = (v.src.first(), v.src.get(1)) else { continue };
            let is_ff = matches!(a, Operand::Literal(0xFF));
            let is_fe = matches!(b_op, Operand::Literal(0xFE))
                || matches!(b_op, Operand::Vector { reg, dwords: 1 } if *reg == dst);
            if is_ff && is_fe {
                return Some(inst.machine.offset);
            }
        }
    }
    None
}

fn body_kind_reg(site: &Site) -> Option<u8> {
    site.body
        .as_ref()?
        .candidates
        .iter()
        .find(|c| c.1 == super::types::Meaning::HitKind)
        .map(|c| c.0)
}

/// Public wrapper for `cut::listed`: returns
/// `(needed_hoisted_consts, cmp_instance_sgprs, kind_select_nop)` for `site`.
/// - `needed_hoisted_consts`: `(sgpr, value)` constants hoisted right before `c` that are
///   actually read inside the body before overwrite (restored with `s_mov_b32` in the head).
/// - `cmp_instance_sgprs`: SGPRs holding the wave32 top-level instance pointer tested by
///   `s_cmp_{eq,lg}_u32 s_inst, 0` inside the body (set to `1` in the head).
/// - `kind_select_nop`: offset of a `v_cndmask_b32 v_kind, 0xff, v_fe, vcc` to NOP.
pub(crate) fn extras_for_cut(
    p: &Program,
    site: &Site,
) -> (Vec<(u8, u32)>, Vec<u8>, Option<usize>) {
    let Some(body_desc) = &site.body else {
        return (Vec::new(), Vec::new(), None);
    };
    let Ok(w) = super::walk::check_site(site, p) else {
        return (Vec::new(), Vec::new(), None);
    };
    let Ok(body) = super::body::check_body(site, body_desc, p, &w) else {
        return (Vec::new(), Vec::new(), None);
    };
    let consts = hoisted_consts(p, &body)
        .into_iter()
        .filter(|&(s, _)| read_before_write_in_body(p, &body, Reg::S(s)))
        .collect();
    let cmp_inst = body_cmp_instance_sgprs(p, &w, site, &body);
    let kind_nop = body_kind_select(p, site, &body);
    (consts, cmp_inst, kind_nop)
}

fn read_before_write_in_body(p: &Program, body: &Range, r: Reg) -> bool {
    let mut visited = HashSet::new();
    let mut work = vec![body.c];
    while let Some((cb, start_i)) = work.pop() {
        let blk = &p.blocks[cb];
        let mut killed = false;
        for (i, inst) in blk.insts.iter().enumerate().skip(start_i) {
            if !body.contains(cb, i) {
                killed = true;
                break;
            }
            if inst.read(r).is_some() {
                return true;
            }
            if inst.write(r).is_some() {
                killed = true;
                break;
            }
        }
        if !killed {
            for s in blk.exit.successors() {
                if body.blocks[s] && s != body.c.0 && visited.insert(s) {
                    work.push((s, 0));
                }
            }
        }
    }
    false
}

fn body_cmp_instance_sgprs(p: &Program, w: &[bool], site: &Site, body: &Range) -> Vec<u8> {
    if site.bottom.is_none() {
        return Vec::new();
    }
    let Some((_, test)) = inst_at(p, site.test) else { return Vec::new() };
    let Some(node_v) = address(test).and_then(|a| test.read(Reg::V(*a.first()?))) else {
        return Vec::new();
    };
    let mut defs: HashMap<Value, &Inst> = HashMap::new();
    let mut phis: HashMap<Value, &[Value]> = HashMap::new();
    for (_b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for ph in &blk.phis {
            phis.insert(ph.value, ph.args.as_slice());
        }
        for inst in &blk.insts {
            for &(_, v) in &inst.writes {
                defs.insert(v, inst);
            }
        }
    }
    let behind = |mut v: Value| -> Value {
        let mut seen = HashSet::new();
        while seen.insert(v) {
            if let Some(args) = phis.get(&v) {
                let mut others = args.iter().copied().filter(|&a| a != v);
                match others.next() {
                    Some(first) if others.all(|a| a == first) => v = first,
                    _ => break,
                }
                continue;
            }
            let Some(&inst) = defs.get(&v) else { break };
            if !matches!(inst.name(), "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32") {
                break;
            }
            let next = match &inst.fields {
                Fields::Valu(v) => v.src.first(),
                Fields::Sop { src, .. } => src.first(),
                _ => None,
            }
            .and_then(|op| match *op {
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
                _ => None,
            });
            let Some(next) = next else { break };
            v = next;
        }
        v
    };
    let top_node = behind(node_v);
    let mut found = BTreeSet::new();
    for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| body.blocks[*b]) {
        for (_i, inst) in blk.insts.iter().enumerate().filter(|(i, _)| body.contains(b, *i)) {
            if matches!(inst.name(), "s_cmp_lg_u32" | "s_cmp_eq_u32") {
                for &(r, v) in &inst.reads[..inst.src_reads] {
                    if let Reg::S(s) = r && behind(v) == top_node {
                        found.insert(s);
                    }
                }
            }
        }
    }
    found.into_iter().collect()
}
