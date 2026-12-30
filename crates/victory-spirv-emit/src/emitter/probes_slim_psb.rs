//! Read-only dominator-tree `PhysicalStorageBuffer` load & `OpConvertUToPtr`
//! CSE for [`super::desc`] (`probes_slim_desc.rs`).

use std::collections::HashMap;

use super::ir::{
    FnCfg, ModInfo, OP_CONVERT_U_TO_PTR, OP_LOAD, SC_PHYSICAL_STORAGE_BUFFER,
};
use super::ops::apply_subst_to_fn;

fn is_psb_ptr_ty(info: &ModInfo, ty: u32) -> bool {
    info.ptr_storage.get(&ty).is_some_and(|&(sc, _)| sc == SC_PHYSICAL_STORAGE_BUFFER)
}

pub(super) fn cse_psb_loads(
    cfg: &mut FnCfg,
    info: &ModInfo,
    is_write_or_sync: fn(&[u32]) -> bool,
) -> usize {
    let n = cfg.blocks.len();
    let mut blk_writes = vec![false; n];
    for (b, blk) in cfg.blocks.iter().enumerate() {
        if blk.insts.iter().any(|i| is_write_or_sync(i)) {
            blk_writes[b] = true;
        }
    }
    let mut after_write = vec![false; n];
    let mut stack: Vec<usize> = (0..n).filter(|&b| blk_writes[b]).collect();
    while let Some(u) = stack.pop() {
        for &s in &cfg.blocks[u].succs {
            if !after_write[s] {
                after_write[s] = true;
                stack.push(s);
            }
        }
    }
    let mut subst: HashMap<u32, u32> = HashMap::new();
    let mut ptr_addr: HashMap<u32, u32> = HashMap::new();
    let mut dom_ld: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut dom_c2p: HashMap<(u32, u32), u32> = HashMap::new();
    let mut saved = 0usize;
    if !cfg.blocks.is_empty() {
        dom_walk_psb(
            0,
            cfg,
            info,
            is_write_or_sync,
            &after_write,
            &blk_writes,
            &mut ptr_addr,
            &mut dom_ld,
            &mut dom_c2p,
            &mut subst,
            &mut saved,
        );
    }
    if saved > 0 {
        apply_subst_to_fn(cfg, &subst);
    }
    saved
}

#[allow(clippy::too_many_arguments)]
fn dom_walk_psb(
    b: usize,
    cfg: &mut FnCfg,
    info: &ModInfo,
    is_write_or_sync: fn(&[u32]) -> bool,
    after_write: &[bool],
    blk_writes: &[bool],
    ptr_addr: &mut HashMap<u32, u32>,
    dom_ld: &mut HashMap<Vec<u32>, u32>,
    dom_c2p: &mut HashMap<(u32, u32), u32>,
    subst: &mut HashMap<u32, u32>,
    saved: &mut usize,
) {
    let mut added_ld = Vec::new();
    let mut added_c2p = Vec::new();
    let mut added_pa = Vec::new();
    let mut local_ld: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut local_c2p: HashMap<(u32, u32), u32> = HashMap::new();
    let mut in_written_region = after_write[b];
    let mut kept = Vec::with_capacity(cfg.blocks[b].insts.len());

    for mut inst in std::mem::take(&mut cfg.blocks[b].insts) {
        if is_write_or_sync(&inst) {
            in_written_region = true;
            local_ld.clear();
            kept.push(inst);
            continue;
        }
        let op = inst[0] & 0xFFFF;
        if op == OP_CONVERT_U_TO_PTR && inst.len() == 4 && is_psb_ptr_ty(info, inst[1]) {
            let addr = resolve(subst, inst[3]);
            let key = (inst[1], addr);
            if let Some(&prev) = dom_c2p.get(&key).or_else(|| local_c2p.get(&key)) {
                subst.insert(inst[2], prev);
                if ptr_addr.insert(inst[2], addr).is_none() {
                    added_pa.push(inst[2]);
                }
                *saved += 1;
                continue;
            }
            inst[3] = addr;
            if in_written_region {
                local_c2p.insert(key, inst[2]);
            } else {
                dom_c2p.insert(key, inst[2]);
                added_c2p.push(key);
            }
            if ptr_addr.insert(inst[2], addr).is_none() {
                added_pa.push(inst[2]);
            }
            kept.push(inst);
            continue;
        }
        if op == OP_LOAD
            && inst.len() >= 4
            && let Some(&addr) = ptr_addr.get(&resolve(subst, inst[3]))
        {
            let mut key = Vec::with_capacity(inst.len());
            key.push(inst[1]);
            key.push(addr);
            key.extend_from_slice(&inst[4..]);
            if let Some(&prev) = if in_written_region {
                local_ld.get(&key)
            } else {
                dom_ld.get(&key)
            } {
                subst.insert(inst[2], prev);
                *saved += 1;
                continue;
            }
            inst[3] = resolve(subst, inst[3]);
            if in_written_region {
                local_ld.insert(key, inst[2]);
            } else {
                dom_ld.insert(key.clone(), inst[2]);
                added_ld.push(key);
            }
        }
        kept.push(inst);
    }
    cfg.blocks[b].insts = kept;
    let children = cfg.dom_children[b].clone();
    if !blk_writes[b] && !after_write[b] {
        for ch in children {
            dom_walk_psb(
                ch,
                cfg,
                info,
                is_write_or_sync,
                after_write,
                blk_writes,
                ptr_addr,
                dom_ld,
                dom_c2p,
                subst,
                saved,
            );
        }
    } else {
        for ch in children {
            let mut empty_ld = HashMap::new();
            let mut empty_c2p = HashMap::new();
            dom_walk_psb(
                ch,
                cfg,
                info,
                is_write_or_sync,
                after_write,
                blk_writes,
                ptr_addr,
                &mut empty_ld,
                &mut empty_c2p,
                subst,
                saved,
            );
        }
    }
    for k in added_ld {
        dom_ld.remove(&k);
    }
    for k in added_c2p {
        dom_c2p.remove(&k);
    }
    for k in added_pa {
        ptr_addr.remove(&k);
    }
}

fn resolve(subst: &HashMap<u32, u32>, mut id: u32) -> u32 {
    let mut steps = 0;
    while let Some(&n) = subst.get(&id) {
        if n == id || steps > 64 {
            break;
        }
        id = n;
        steps += 1;
    }
    id
}
