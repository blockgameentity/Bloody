//! The three optimization passes executed by [`super::optimize`]:
//! 1. Copy / algebraic forwarding & intra-block `Function`-var forwarding.
//! 2. O(N) worklist dead-code elimination.
//! 3. Dead `Function` `OpVariable` & store-only variable pruning.

use rustc_hash::FxHashMap;

use crate::enums::StorageClass;
use crate::ops::Op;

use super::Meta;
use super::info::{
    Inst, InstSoa, OpInfo, count_fn_blocks_v12, for_each_id_pos, remap_surviving_v12,
    rewrite_id_operands, seed_zero_dce_v12,
};
use super::cse::{CseKey, cse_candidate};
use super::liveness::{LivenessScratch, dead_stores};

/// Resolves an ID through the alias table with path compression.
#[inline]
fn resolve(alias: &mut [u32], mut id: u32) -> u32 {
    let start = id;
    while let Some(&next) = alias.get(id as usize) {
        if next == 0 || next == id {
            break;
        }
        id = next;
    }
    if start != id && (start as usize) < alias.len() {
        alias[start as usize] = id;
    }
    id
}

/// True when `ptr` points to memory that survives shader exit (i.e., not
/// `Function` or `Workgroup` scratchpad).
fn is_external_ptr(meta: &Meta, is_fn_var: &[bool], ptr: usize) -> bool {
    if is_fn_var.get(ptr).copied().unwrap_or(false) {
        return false;
    }
    let ptr_ty = meta.res_type.get(ptr).copied().unwrap_or(0) as usize;
    let sc = meta.ptr_storage.get(ptr_ty).copied().unwrap_or(u32::MAX);
    sc != StorageClass::Function as u32 && sc != StorageClass::Workgroup as u32
}

/// Computes, for each `OpFunction` result ID, whether that function has an
/// externally observable output/write (or returns a value).
///
/// Void functions whose *only* stores target `Function`-local variables (e.g.
/// synthetic register-simulator or builder unit tests) have no observable
/// external effect, so we keep their `Function`-variable loads/stores intact
/// while still running algebraic folding and pure-op DCE.
pub(super) fn compute_fn_external_effects(
    meta: &Meta,
    insts: &[Inst],
    func_words: &[u32],
    is_fn_var: &[bool],
) -> Vec<bool> {
    let mut has_write = vec![false; meta.bound];
    let mut has_ret_val = vec![false; meta.bound];
    let mut calls: Vec<(usize, usize)> = Vec::new();
    let mut cur_fn = 0usize;

    for &inst in insts {
        let op = u32::from(inst.op);
        let ops = inst.ops(func_words);
        if op == Op::Function as u32 && ops.len() >= 2 && (ops[1] as usize) < meta.bound {
            cur_fn = ops[1] as usize;
            continue;
        }
        if op == Op::FunctionEnd as u32 {
            cur_fn = 0;
            continue;
        }
        if cur_fn == 0 {
            continue;
        }
        if op == Op::ReturnValue as u32 {
            has_ret_val[cur_fn] = true;
        } else if (op == Op::Store as u32
            || op == Op::CopyMemory as u32
            || op == Op::CopyMemorySized as u32
            || op == Op::AtomicStore as u32)
            && !ops.is_empty()
        {
            if is_external_ptr(meta, is_fn_var, ops[0] as usize) {
                has_write[cur_fn] = true;
            }
        } else if (op == Op::AtomicExchange as u32
            || op == Op::AtomicCompareExchange as u32
            || (Op::AtomicIIncrement as u32..=Op::AtomicXor as u32).contains(&op))
            && ops.len() >= 3
        {
            if is_external_ptr(meta, is_fn_var, ops[2] as usize) {
                has_write[cur_fn] = true;
            }
        } else if op == Op::ImageWrite as u32
            || op == Op::EmitVertex as u32
            || op == Op::EndPrimitive as u32
            || op == Op::SetMeshOutputsEXT as u32
            || op == Op::Kill as u32
            || op == Op::BeginInvocationInterlockEXT as u32
            || op == Op::EndInvocationInterlockEXT as u32
        {
            has_write[cur_fn] = true;
        } else if op == Op::FunctionCall as u32 && ops.len() >= 3 && (ops[2] as usize) < meta.bound
        {
            calls.push((cur_fn, ops[2] as usize));
        }
    }

    // Propagate external writes along call edges (e.g., main -> guarded_store).
    let mut changed = true;
    while changed {
        changed = false;
        for &(caller, callee) in &calls {
            if has_write[callee] && !has_write[caller] {
                has_write[caller] = true;
                changed = true;
            }
        }
    }

    let mut external = vec![false; meta.bound];
    for id in 0..meta.bound {
        external[id] = has_write[id] || has_ret_val[id];
    }
    external
}

/// Pass 1: Copy / algebraic forwarding, intra-block simple `Function`-var
/// forwarding & overwritten-store elimination, then full operand rewrite.
#[allow(clippy::too_many_arguments)]
pub(super) fn pass_forward_and_fold(
    meta: &Meta, insts: &[Inst], infos: &[OpInfo], soa: Option<&InstSoa>,
    simple_var: &[bool], fn_external: &[bool], func_buf: &mut [u32], dead: &mut [bool],
) {
    let mut alias = vec![0u32; meta.bound];
    let mut bitcast_src = vec![0u32; meta.bound];
    let mut bb_val = vec![0u32; meta.bound];
    let mut bb_val_epoch = vec![0u32; meta.bound];
    let mut bb_last_store = vec![0usize; meta.bound];
    let mut bb_store_epoch = vec![0u32; meta.bound];
    let mut bb_epoch = 1u32;
    let mut bb_bitcast: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut bb_cse: FxHashMap<CseKey, u32> = FxHashMap::default();
    let mut fn_blocks = vec![0u32; meta.bound];
    if !count_fn_blocks_v12(func_buf, soa, &mut fn_blocks) {
        let mut scan_fn = 0usize;
        for &inst in insts {
            let op = u32::from(inst.op);
            if op == Op::Function as u32 {
                scan_fn = inst.ops(func_buf).get(1).copied().unwrap_or(0) as usize;
            } else if op == Op::FunctionEnd as u32 {
                scan_fn = 0;
            } else if op == Op::Label as u32 && scan_fn < meta.bound {
                fn_blocks[scan_fn] += 1;
            }
        }
    }
    let mut cur_ext = false;
    let mut cur_multi_block = false;
    let mut block_idx = 0u32;

    for (i, &inst) in insts.iter().enumerate() {
        let op = u32::from(inst.op);
        if op == Op::Function as u32 {
            let fn_id = inst.ops(func_buf).get(1).copied().unwrap_or(0) as usize;
            cur_ext = fn_external.get(fn_id).copied().unwrap_or(false);
            cur_multi_block = fn_blocks.get(fn_id).copied().unwrap_or(0) > 1;
            block_idx = 0;
            bb_epoch = bb_epoch.wrapping_add(1);
            if bb_epoch == 0 {
                bb_val_epoch.fill(0);
                bb_store_epoch.fill(0);
                bb_epoch = 1;
            }
            bb_bitcast.clear();
            bb_cse.clear();
            continue;
        }
        if op == Op::FunctionEnd as u32 || op == Op::Label as u32 {
            if op == Op::FunctionEnd as u32 {
                cur_ext = false;
                cur_multi_block = false;
                block_idx = 0;
            } else {
                block_idx += 1;
            }
            bb_epoch = bb_epoch.wrapping_add(1);
            if bb_epoch == 0 {
                bb_val_epoch.fill(0);
                bb_store_epoch.fill(0);
                bb_epoch = 1;
            }
            bb_bitcast.clear();
            bb_cse.clear();
            continue;
        }
        let ops = inst.ops_mut(func_buf);
        if op == Op::Load as u32 && ops.len() >= 3 {
            let (ty, res, ptr) = (ops[0], ops[1], ops[2]);
            let p = ptr as usize;
            if cur_ext && p < meta.bound && simple_var[p] && !meta.decorated[res as usize] {
                if bb_val_epoch[p] == bb_epoch {
                    let val = resolve(&mut alias, bb_val[p]);
                    if meta.res_type.get(val as usize).copied().unwrap_or(0) == ty {
                        alias[res as usize] = val;
                        dead[i] = true;
                        continue;
                    }
                }
                bb_val_epoch[p] = bb_epoch;
                bb_val[p] = res;
            }
        } else if op == Op::Store as u32 && ops.len() >= 2 {
            let ptr = ops[0];
            let p = ptr as usize;
            if cur_ext && p < meta.bound && simple_var[p] {
                let val = resolve(&mut alias, ops[1]);
                let in_prologue = cur_multi_block && block_idx == 1;
                if bb_store_epoch[p] == bb_epoch && !in_prologue {
                    dead[bb_last_store[p]] = true;
                }
                bb_store_epoch[p] = bb_epoch;
                bb_last_store[p] = i;
                bb_val_epoch[p] = bb_epoch;
                bb_val[p] = val;
            }
        } else if op == Op::Bitcast as u32 && ops.len() == 3 {
            let (ty, res) = (ops[0], ops[1]);
            if !meta.decorated[res as usize] {
                let mut src = resolve(&mut alias, ops[2]);
                if meta.res_type.get(src as usize).copied().unwrap_or(0) == ty {
                    alias[res as usize] = src;
                    dead[i] = true;
                    continue;
                }
                let inner = bitcast_src.get(src as usize).copied().unwrap_or(0);
                if inner != 0 {
                    let inner = resolve(&mut alias, inner);
                    if meta.res_type.get(inner as usize).copied().unwrap_or(0) == ty {
                        alias[res as usize] = inner;
                        dead[i] = true;
                        continue;
                    }
                    src = inner;
                    ops[2] = src;
                }
                if let Some(&existing) = bb_bitcast.get(&(ty, src)) {
                    alias[res as usize] = existing;
                    dead[i] = true;
                    continue;
                }
                bitcast_src[res as usize] = src;
                bb_bitcast.insert((ty, src), res);
            }
        } else if op == Op::Select as u32 && ops.len() == 5 {
            let (ty, res) = (ops[0], ops[1]);
            if !meta.decorated[res as usize] {
                let cond = resolve(&mut alias, ops[2]);
                let a = resolve(&mut alias, ops[3]);
                let b = resolve(&mut alias, ops[4]);
                let folded = if a == b
                    || (meta.bool_const.get(cond as usize).copied() == Some(2)
                        && meta.res_type.get(a as usize).copied() == Some(ty))
                {
                    Some(a)
                } else if meta.bool_const.get(cond as usize).copied() == Some(1)
                    && meta.res_type.get(b as usize).copied() == Some(ty)
                {
                    Some(b)
                } else {
                    None
                };
                if let Some(target) = folded {
                    alias[res as usize] = target;
                    dead[i] = true;
                }
            }
        } else if op == Op::CopyObject as u32 && ops.len() == 3 {
            let (ty, res) = (ops[0], ops[1]);
            if !meta.decorated[res as usize] {
                let src = resolve(&mut alias, ops[2]);
                if meta.res_type.get(src as usize).copied().unwrap_or(0) == ty {
                    alias[res as usize] = src;
                    dead[i] = true;
                }
            }
        }
        if !dead[i] && cse_candidate(meta, inst, infos[i], func_buf) {
            let ops = inst.ops_mut(func_buf);
            let res = ops[1];
            if !meta.decorated[res as usize] {
                rewrite_id_operands(infos[i], ops, &meta.res_type, &meta.int_width, |cur| {
                    if (cur as usize) < meta.bound && alias[cur as usize] != 0 {
                        resolve(&mut alias, cur)
                    } else {
                        cur
                    }
                });
                let key = CseKey::from_parts(op, ops[0], u32::from(meta.exact[res as usize]), &ops[2..]);
                match bb_cse.get(&key) {
                    Some(&existing) => {
                        alias[res as usize] = existing;
                        dead[i] = true;
                    }
                    None => {
                        bb_cse.insert(key, res);
                    }
                }
            }
        }
    }

    // Rewrite every surviving instruction's ID operands (including OpPhi back-edges).
    if remap_surviving_v12(meta, insts, infos, soa, dead, &mut alias, func_buf, resolve) {
        return;
    }
    for (i, (&inst, &info)) in insts.iter().zip(infos).enumerate() {
        if dead[i] {
            continue;
        }
        let ops = inst.ops_mut(func_buf);
        rewrite_id_operands(info, ops, &meta.res_type, &meta.int_width, |cur| {
            if (cur as usize) < meta.bound && alias[cur as usize] != 0 {
                resolve(&mut alias, cur)
            } else {
                cur
            }
        });
    }
}

/// Pass 2 (O(N) worklist DCE) + Pass 3 (dead `Function` `OpVariable` &
/// load-less store pruning).
#[allow(clippy::too_many_arguments)]
pub(super) fn pass_dce_and_prune(
    meta: &Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    is_fn_var: &[bool],
    simple_var: &[bool],
    fn_external: &[bool],
    func_buf: &[u32],
    dead: &mut [bool],
) {
    let mut def_inst = vec![u32::MAX; meta.bound];
    let mut use_count = vec![0u32; meta.bound];
    let mut load_count = vec![0u32; meta.bound];
    let mut inst_in_ext_fn = vec![false; insts.len()];
    let mut ext_stores: Vec<usize> = Vec::new();
    let mut ext_vars: Vec<usize> = Vec::new();
    let mut cur_ext = false;

    for (i, (&inst, &info)) in insts.iter().zip(infos).enumerate() {
        let op = u32::from(inst.op);
        let ops = inst.ops(func_buf);
        if op == Op::Function as u32 {
            cur_ext = ops
                .get(1)
                .and_then(|&id| fn_external.get(id as usize).copied())
                .unwrap_or(false);
        } else if op == Op::FunctionEnd as u32 {
            cur_ext = false;
        }
        inst_in_ext_fn[i] = cur_ext;
        if dead[i] {
            continue;
        }
        if cur_ext {
            if op == Op::Store as u32 && ops.len() >= 2 && (ops[0] as usize) < meta.bound && simple_var[ops[0] as usize] {
                ext_stores.push(i);
            } else if op == Op::Variable as u32 && ops.len() >= 2 && (ops[1] as usize) < meta.bound && is_fn_var[ops[1] as usize] {
                ext_vars.push(i);
            }
        }
        if info.has_res_ty_and_id && ops.len() >= 2 && (ops[1] as usize) < meta.bound {
            def_inst[ops[1] as usize] = i as u32;
        }
        if op == Op::Load as u32 && ops.len() >= 3 && (ops[2] as usize) < meta.bound {
            load_count[ops[2] as usize] += 1;
        }
        for_each_id_pos(info, ops, &meta.res_type, &meta.int_width, |idx| {
            let id = ops[idx] as usize;
            if id < meta.bound {
                use_count[id] += 1;
            }
        });
    }

    let mut worklist = Vec::new();
    let seeded_blood = seed_zero_dce_v12(
        meta, insts, infos, func_buf, dead, &use_count, &def_inst, &mut worklist,
    ) || if meta.bound >= 256 && victory_blood::spirv_opt_v10::enabled() {
        let mut zeros = vec![0u32; meta.bound];
        if let Some(nz) = victory_blood::spirv_opt_v10::u32_collect_zero(&use_count, &mut zeros) {
            for &id in &zeros[..nz] {
                let d = def_inst[id as usize];
                if d != u32::MAX && !dead[d as usize] && meta.is_pure_inst(insts[d as usize], infos[d as usize], func_buf) {
                    worklist.push(d as usize);
                }
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if !seeded_blood {
        for (i, (&inst, &info)) in insts.iter().zip(infos).enumerate() {
            if dead[i] || !info.has_res_ty_and_id {
                continue;
            }
            let ops = inst.ops(func_buf);
            if ops.len() >= 2
                && (ops[1] as usize) < meta.bound
                && use_count[ops[1] as usize] == 0
                && meta.is_pure_inst(inst, info, func_buf)
            {
                worklist.push(i);
            }
        }
    }
    drain_dce(
        meta,
        insts,
        infos,
        func_buf,
        &def_inst,
        &mut use_count,
        &mut load_count,
        dead,
        &mut worklist,
    );

    // Pass 2b: stores no later load can observe (liveness over the CFG),
    // then the loads and values that only they kept alive.
    let mut lv_scratch = LivenessScratch::default();
    let mut dead_store_list = Vec::new();
    for _ in 0..4 {
        dead_stores(
            meta, insts, infos, simple_var, &inst_in_ext_fn, func_buf, dead,
            &mut lv_scratch, &mut dead_store_list,
        );
        if dead_store_list.is_empty() {
            break;
        }
        for &i in &dead_store_list {
            dead[i] = true;
            let ops = insts[i].ops(func_buf);
            dec_operands(
                meta, insts, infos, func_buf, &def_inst, infos[i], ops,
                &mut use_count, dead, &mut worklist,
            );
        }
        drain_dce(
            meta, insts, infos, func_buf, &def_inst, &mut use_count,
            &mut load_count, dead, &mut worklist,
        );
    }

    // Pass 3a: In functions with external effects, drop dead stores to simple
    // Function variables that have 0 remaining loads, cascading into DCE.
    loop {
        let mut removed_store = false;
        for &i in &ext_stores {
            if dead[i] {
                continue;
            }
            let ops = insts[i].ops(func_buf);
            if load_count[ops[0] as usize] == 0 {
                dead[i] = true;
                removed_store = true;
                dec_operands(
                    meta,
                    insts,
                    infos,
                    func_buf,
                    &def_inst,
                    infos[i],
                    ops,
                    &mut use_count,
                    dead,
                    &mut worklist,
                );
            }
        }
        if !removed_store {
            break;
        }
        drain_dce(
            meta,
            insts,
            infos,
            func_buf,
            &def_inst,
            &mut use_count,
            &mut load_count,
            dead,
            &mut worklist,
        );
    }

    // Pass 3b: Prune any Function OpVariable with 0 remaining uses (in
    // functions with external effects, preserving register slots for void
    // simulator tests).
    for &i in &ext_vars {
        if dead[i] {
            continue;
        }
        let ops = insts[i].ops(func_buf);
        if use_count[ops[1] as usize] == 0 {
            dead[i] = true;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dec_operands(
    meta: &Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    func_buf: &[u32],
    def_inst: &[u32],
    info: OpInfo,
    ops: &[u32],
    use_count: &mut [u32],
    dead: &[bool],
    worklist: &mut Vec<usize>,
) {
    for_each_id_pos(info, ops, &meta.res_type, &meta.int_width, |idx| {
        let id = ops[idx] as usize;
        if id < meta.bound && use_count[id] > 0 {
            use_count[id] -= 1;
            if use_count[id] == 0 {
                let d = def_inst[id];
                if d != u32::MAX
                    && !dead[d as usize]
                    && meta.is_pure_inst(insts[d as usize], infos[d as usize], func_buf)
                {
                    worklist.push(d as usize);
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn drain_dce(
    meta: &Meta,
    insts: &[Inst],
    infos: &[OpInfo],
    func_buf: &[u32],
    def_inst: &[u32],
    use_count: &mut [u32],
    load_count: &mut [u32],
    dead: &mut [bool],
    worklist: &mut Vec<usize>,
) {
    while let Some(i) = worklist.pop() {
        if dead[i] {
            continue;
        }
        dead[i] = true;
        let ops = insts[i].ops(func_buf);
        if u32::from(insts[i].op) == Op::Load as u32
            && ops.len() >= 3
            && (ops[2] as usize) < meta.bound
            && load_count[ops[2] as usize] > 0
        {
            load_count[ops[2] as usize] -= 1;
        }
        dec_operands(
            meta, insts, infos, func_buf, def_inst, infos[i], ops, use_count, dead, worklist,
        );
    }
}
