//! Pressure-gated dominator-tree CSE for proven read-only `OpFunctionCall`s (such as
//! `resolve_table_bounds_root` in PBR/composite pixel shaders) and read-only `OpImage*`
//! fetch/sample/query ops in [`super::tiled_taa_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{find_functions, ops_of, rewrite_values, to_words};
use super::super::hoist_gate::{Gate, Widths};
use super::ir::{
    Block, Cfg, ModMeta, OP_CALL, OP_CONTROL_BARRIER, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED,
    OP_DEMOTE_TO_HELPER, OP_IMAGE_FETCH, OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD, OP_IMAGE_WRITE, OP_KILL, OP_LOAD, OP_MEMORY_BARRIER, OP_STORE,
    OP_TERMINATE_INVOCATION, build_cfg, is_atomic_op, rebuild_module, scan_mod_meta, serialize_fn,
    split_fn,
};

#[derive(Clone, Copy, Default)]
pub(super) struct ResolveStats {
    pub(super) call_cse: usize,
    pub(super) img_cse: usize,
}

impl ResolveStats {
    pub(super) fn any(self) -> bool {
        self.call_cse + self.img_cse > 0
    }
}

/// Computes the set of functions proven to have no memory writes, barriers, atomics,
/// image writes, or kills/demotes (transitively across callees).
fn read_only_functions(w: &[u32], insts: &[super::super::guard_spv::Inst], fns: &[(usize, usize)], meta: &ModMeta) -> HashSet<u32> {
    let mut fn_id_by_idx: Vec<u32> = Vec::with_capacity(fns.len());
    let mut local_ok: HashMap<u32, bool> = HashMap::default();
    let mut callees: HashMap<u32, Vec<u32>> = HashMap::default();

    for &(fstart, fend) in fns {
        let fid = ops_of(w, insts[fstart])[1];
        fn_id_by_idx.push(fid);
        let mut ok = true;
        let mut local_fn_vars: HashSet<u32> = HashSet::default();
        for &inst in &insts[fstart..=fend] {
            if inst.op == super::ir::OP_VARIABLE {
                let o = ops_of(w, inst);
                if o.len() >= 3 && o[2] == StorageClass::Function as u32 {
                    local_fn_vars.insert(o[1]);
                }
            }
        }
        let mut deps = Vec::new();
        for &inst in &insts[fstart..=fend] {
            let o = ops_of(w, inst);
            match inst.op {
                OP_STORE if !o.is_empty() && !local_fn_vars.contains(&o[0]) => ok = false,
                OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE | OP_CONTROL_BARRIER
                | OP_MEMORY_BARRIER | OP_KILL | OP_DEMOTE_TO_HELPER | OP_TERMINATE_INVOCATION => {
                    ok = false;
                }
                OP_CALL if o.len() >= 3 => deps.push(o[2]),
                x if is_atomic_op(x) => ok = false,
                OP_LOAD if o.len() >= 3 => {
                    // Disallow Workgroup loads so cross-thread races can't invalidate CSE.
                    if let Some(&sc) = meta.var_storage.get(&o[2])
                        && sc == StorageClass::Workgroup as u32
                    {
                        ok = false;
                    }
                    if o.len() > 3 && (o[3] & 0x1) != 0 {
                        ok = false;
                    }
                }
                _ => {}
            }
        }
        local_ok.insert(fid, ok);
        callees.insert(fid, deps);
    }

    // Fixed-point propagation: a function is read-only iff locally ok AND all callees are.
    let mut ro: HashSet<u32> = local_ok.iter().filter(|(_, v)| **v).map(|(&k, _)| k).collect();
    let mut changed = true;
    while changed {
        changed = false;
        let to_drop: Vec<u32> = ro
            .iter()
            .copied()
            .filter(|fid| callees.get(fid).is_some_and(|ds| ds.iter().any(|d| !ro.contains(d))))
            .collect();
        for fid in to_drop {
            ro.remove(&fid);
            changed = true;
        }
    }
    ro
}

/// True if the module performs zero writes to StorageBuffer / PhysicalStorageBuffer / Uniform.
fn module_has_no_global_writes(w: &[u32], insts: &[super::super::guard_spv::Inst], meta: &ModMeta) -> bool {
    let mut local_vars: HashSet<u32> = HashSet::default();
    for &inst in &insts[meta.first_fn..] {
        let o = ops_of(w, inst);
        if inst.op == super::ir::OP_VARIABLE && o.len() >= 3 {
            let sc = o[2];
            if sc == StorageClass::Function as u32
                || sc == StorageClass::Private as u32
                || sc == StorageClass::Output as u32
            {
                local_vars.insert(o[1]);
            }
        }
    }
    for &inst in &insts[meta.first_fn..] {
        let o = ops_of(w, inst);
        match inst.op {
            OP_STORE if !o.is_empty() => {
                if !local_vars.contains(&o[0]) && !meta.var_storage.get(&o[0]).is_some_and(|&sc| {
                    sc == StorageClass::Function as u32
                        || sc == StorageClass::Private as u32
                        || sc == StorageClass::Output as u32
                }) {
                    return false;
                }
            }
            OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => return false,
            x if is_atomic_op(x) => return false,
            _ => {}
        }
    }
    true
}

fn module_has_no_image_writes(insts: &[super::super::guard_spv::Inst], first_fn: usize) -> bool {
    !insts[first_fn..].iter().any(|i| i.op == OP_IMAGE_WRITE)
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct CseKey {
    op: u32,
    ty: u32,
    args: Vec<u32>,
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

fn is_cse_image_op(op: u32) -> bool {
    matches!(
        op,
        OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_FETCH | OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_QUERY_LEVELS
    )
}

fn cse_function(
    blocks: &mut [Block],
    cfg: &Cfg,
    ro_fns: &HashSet<u32>,
    no_global_writes: bool,
    no_img_writes: bool,
    widths: &Widths,
) -> ResolveStats {
    let mut gate = {
        let view: Vec<(u32, _)> = blocks
            .iter()
            .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
            .collect();
        Gate::new(widths, &view, cfg.preds.clone(), None)
    };
    let mut stats = ResolveStats::default();
    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut env: HashMap<CseKey, (usize, u32)> = HashMap::default();
    let mut stack: Vec<(usize, bool, Vec<CseKey>)> = vec![(0, false, Vec::new())];

    while let Some((bi, exit, added)) = stack.pop() {
        if exit {
            for k in added {
                env.remove(&k);
            }
            continue;
        }
        if !cfg.reachable[bi] {
            continue;
        }
        let mut my_added = Vec::new();
        let mut kept: Vec<Vec<u32>> = Vec::with_capacity(blocks[bi].insts.len());
        let mut hit_barrier = false;

        for mut iw in blocks[bi].insts.drain(..) {
            let op = iw[0] & 0xffff;
            if matches!(op, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_DEMOTE_TO_HELPER | OP_KILL) {
                hit_barrier = true;
            }
            let mut buf = iw[1..].to_vec();
            let _ = rewrite_values(op, &mut buf, |id| resolve(&alias, id));
            iw[1..].copy_from_slice(&buf);

            let is_ro_call = no_global_writes
                && op == OP_CALL
                && iw.len() >= 4
                && ro_fns.contains(&iw[3]);
            let is_ro_img = no_img_writes && is_cse_image_op(op) && iw.len() >= 4;

            if (is_ro_call || is_ro_img) && !hit_barrier {
                let (ty, dst) = (iw[1], iw[2]);
                let key = CseKey { op, ty, args: iw[3..].to_vec() };
                if let Some(&(def_bi, first_id)) = env.get(&key) {
                    if def_bi == bi || gate.admit(def_bi, Some(first_id), &[(bi, kept.len(), dst)], &iw[3..]) {
                        alias.insert(dst, first_id);
                        if is_ro_call {
                            stats.call_cse += 1;
                        } else {
                            stats.img_cse += 1;
                        }
                        continue;
                    }
                } else {
                    env.insert(key.clone(), (bi, dst));
                    my_added.push(key);
                }
            }
            kept.push(iw);
        }
        blocks[bi].insts = kept;
        stack.push((bi, true, my_added));
        if !hit_barrier {
            for &ch in cfg.children[bi].iter().rev() {
                stack.push((ch, false, Vec::new()));
            }
        }
    }

    if !alias.is_empty() {
        for b in blocks.iter_mut() {
            for iw in &mut b.insts {
                let op = iw[0] & 0xffff;
                let mut buf = iw[1..].to_vec();
                let _ = rewrite_values(op, &mut buf, |id| resolve(&alias, id));
                iw[1..].copy_from_slice(&buf);
            }
        }
    }
    stats
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, ResolveStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }
    let no_global_writes = module_has_no_global_writes(&w, &insts, &meta);
    let no_img_writes = module_has_no_image_writes(&insts, meta.first_fn);
    if !no_global_writes && !no_img_writes {
        return None;
    }
    let ro_fns = if no_global_writes {
        read_only_functions(&w, &insts, &fns, &meta)
    } else {
        HashSet::default()
    };
    let widths = Widths::of(&w, &insts);
    let mut total = ResolveStats::default();
    let mut repl = Vec::new();
    for (fstart, fend) in fns {
        let Some(mut fn_ir) = split_fn(&w, &insts, fstart, fend) else { continue };
        let cfg = build_cfg(&fn_ir.blocks);
        let st = cse_function(&mut fn_ir.blocks, &cfg, &ro_fns, no_global_writes, no_img_writes, &widths);
        if st.any() {
            total.call_cse += st.call_cse;
            total.img_cse += st.img_cse;
            repl.push((fstart, fend, serialize_fn(&fn_ir)));
        }
    }
    let _ = defined_id_index(OP_CALL as u16);
    if !total.any() || repl.is_empty() {
        return None;
    }
    let empty_set = HashSet::default();
    let out = rebuild_module(&w, &insts, w[3], &[], meta.first_const, &repl, &empty_set);
    (out != bytes).then_some((out, total))
}
