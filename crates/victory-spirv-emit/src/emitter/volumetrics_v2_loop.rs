//! Pressure-gated loop optimizations for [`super::volumetrics_v2`]:
//! 1. **Extended `always_exec` preheader LICM** (innermost-first, per-loop peak-gated):
//!    hoists loop-invariant pure ops (including `OpFDiv`), `UniformConstant`
//!    `OpAccessChain`/`OpLoad`, read-only `PhysicalStorageBuffer` `OpLoad` (when
//!    `!has_buffer_write`, ignoring opaque `OpImageWrite`), `OpImageQuerySizeLod`/
//!    `OpImageQueryLevels` (cloning their `OpImage` producer into the preheader so
//!    Vulkan standalone `OpImage` same-block rules stay valid), and unmodified
//!    non-escaped `Function`-variable loads.
//! 2. **Structured loop-invariant `if` unswitching** ([`unswitch::unswitch_one`]).

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{OP_FUNCTION, find_functions, to_words};
use super::super::hoist_gate::Widths;
use super::ir::{
    Block, Cfg, LoopInfo, MEM_OP_BLOCKED, ModMeta, OP_ACCESS_CHAIN, OP_IMAGE,
    OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD, OP_IN_BOUNDS_AC, OP_LOAD, OP_PHI, OP_STORE,
    build_cfg, collect_local_vars, find_loops, fn_peak_dwords, has_buffer_write,
    inst_value_operands, is_pure_hoistable, rebuild_module, serialize_fn, split_fn,
};

#[path = "volumetrics_v2_unswitch.rs"]
mod unswitch;

const MAX_PEAK_CHECKS_PER_FN: usize = 48;
const MAX_UNSWITCHES_PER_FN: usize = 4;

#[derive(Clone, Copy, Default)]
pub(super) struct LoopStats {
    pub(super) loops_unswitched: usize,
    pub(super) licm_hoisted: usize,
    pub(super) licm_loads: usize,
    pub(super) licm_queries: usize,
}

impl LoopStats {
    pub(super) fn any(self) -> bool {
        self.loops_unswitched + self.licm_hoisted + self.licm_loads + self.licm_queries > 0
    }
}

pub(super) fn run(
    bytes: &[u8],
    allow_unswitch: bool,
    global_cap: u32,
) -> Option<(Vec<u8>, LoopStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let widths = Widths::of(&w, &insts);
    let funcs = find_functions(&insts);
    let mut bound = w[3];
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::default();
    let mut total = LoopStats::default();

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        let mut fn_st = LoopStats::default();

        if allow_unswitch {
            let snap_blocks = fd.blocks.clone();
            let snap_bound = bound;
            let snap_types = meta.type_of.clone();
            let mut unswitched = 0usize;
            while unswitched < MAX_UNSWITCHES_PER_FN {
                let Some(n) =
                    unswitch::unswitch_one(&mut fd.blocks, &mut meta, &widths, &mut bound, global_cap)
                else {
                    break;
                };
                unswitched += n;
            }
            if unswitched > 0 {
                let (h, ld, q) = hoist_always_exec(&mut fd.blocks, &meta, &widths, &mut bound);
                if ld > 0 || q > 0 {
                    fn_st.loops_unswitched += unswitched;
                    fn_st.licm_hoisted += h;
                    fn_st.licm_loads += ld;
                    fn_st.licm_queries += q;
                } else {
                    // Revert speculative unswitch when it unlocked zero hoisted loads/queries.
                    fd.blocks = snap_blocks;
                    bound = snap_bound;
                    meta.type_of = snap_types;
                    let (h, ld, q) = hoist_always_exec(&mut fd.blocks, &meta, &widths, &mut bound);
                    fn_st.licm_hoisted += h;
                    fn_st.licm_loads += ld;
                    fn_st.licm_queries += q;
                }
            } else {
                let (h, ld, q) = hoist_always_exec(&mut fd.blocks, &meta, &widths, &mut bound);
                fn_st.licm_hoisted += h;
                fn_st.licm_loads += ld;
                fn_st.licm_queries += q;
            }
        } else {
            let (h, ld, q) = hoist_always_exec(&mut fd.blocks, &meta, &widths, &mut bound);
            fn_st.licm_hoisted += h;
            fn_st.licm_loads += ld;
            fn_st.licm_queries += q;
        }

        if fn_st.any() {
            total.loops_unswitched += fn_st.loops_unswitched;
            total.licm_hoisted += fn_st.licm_hoisted;
            total.licm_loads += fn_st.licm_loads;
            total.licm_queries += fn_st.licm_queries;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, bound, &[], &fn_out);
    (out != bytes).then_some((out, total))
}

fn always_exec_chain(lp: &LoopInfo, cfg: &Cfg) -> Vec<usize> {
    let mut chain = vec![lp.header];
    let mut cur = lp.header;
    while cfg.succs[cur].len() == 1 {
        let next = cfg.succs[cur][0];
        if lp.body.contains(&next) && !chain.contains(&next) && cfg.preds[next].len() == 1 {
            chain.push(next);
            cur = next;
        } else {
            break;
        }
    }
    chain
}

fn hoist_always_exec(
    blocks: &mut [Block],
    meta: &ModMeta,
    widths: &Widths,
    bound: &mut u32,
) -> (usize, usize, usize) {
    let (fn_vars, priv_vars) = collect_local_vars(blocks, meta);
    let local_vars: HashSet<u32> = fn_vars.union(&priv_vars).copied().collect();
    let has_buf_wr = has_buffer_write(blocks, &local_vars);

    let mut escaped_fn_vars: HashSet<u32> = HashSet::default();
    for b in blocks.iter() {
        for iw in &b.insts {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if (op == OP_LOAD && o.len() >= 3 && fn_vars.contains(&o[2]))
                || (op == OP_STORE && o.len() >= 2 && fn_vars.contains(&o[0]))
            {
                continue;
            }
            for &arg in o {
                if fn_vars.contains(&arg) {
                    escaped_fn_vars.insert(arg);
                }
            }
        }
    }

    let cfg = build_cfg(blocks);
    let loops = find_loops(blocks, &cfg);
    if loops.is_empty() {
        return (0, 0, 0);
    }
    let base_peak = fn_peak_dwords(widths, blocks, &cfg);
    let mut def_block: HashMap<u32, usize> = HashMap::default();
    let mut def_inst: HashMap<u32, (usize, usize)> = HashMap::default();
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                def_block.insert(o[1], bi);
                def_inst.insert(o[1], (bi, ii));
            }
        }
    }

    let mut peak_checks = 0usize;
    let mut total_hoisted = 0usize;
    let mut total_loads = 0usize;
    let mut total_queries = 0usize;

    for lp in &loops {
        if peak_checks >= MAX_PEAK_CHECKS_PER_FN {
            break;
        }
        let mut in_loop_defs: HashSet<u32> = HashSet::default();
        let mut stored_in_loop: HashSet<u32> = HashSet::default();
        for &bi in &lp.body {
            for iw in &blocks[bi].insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_STORE && !o.is_empty() {
                    stored_in_loop.insert(o[0]);
                }
                if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                    in_loop_defs.insert(o[1]);
                }
            }
        }

        let ae = always_exec_chain(lp, &cfg);
        let mut hoisted: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut hoisted_ids: HashSet<u32> = HashSet::default();
        let mut cloned_img_for_query: HashMap<usize, Vec<u32>> = HashMap::default();
        let mut img_clone_map: HashMap<u32, u32> = HashMap::default();
        let mut lp_loads = 0usize;
        let mut lp_queries = 0usize;

        let mut progress = true;
        while progress {
            progress = false;
            for &bi in &ae {
                for (ii, iw) in blocks[bi].insts.iter().enumerate() {
                    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                    if op == OP_PHI || o.len() < 2 {
                        continue;
                    }
                    if !matches!(defined_id_index(op as u16), Some(Some(1))) {
                        continue;
                    }
                    let res = o[1];
                    if hoisted_ids.contains(&res) || meta.other_dec.contains(&res) {
                        continue;
                    }
                    let is_inv = |id: u32| -> bool {
                        if hoisted_ids.contains(&id) {
                            return true;
                        }
                        if in_loop_defs.contains(&id) {
                            return false;
                        }
                        match def_block.get(&id) {
                            Some(&db) => cfg.iv.contains(db, lp.preheader),
                            None => true,
                        }
                    };

                    // Case 1: Image query (`OpImageQueryLevels` / `OpImageQuerySizeLod`).
                    // Clone its `OpImage` producer right before the query in the preheader
                    // so Vulkan's standalone `OpImage` same-block rule holds.
                    if (op == OP_IMAGE_QUERY_LEVELS && o.len() == 3)
                        || (op == OP_IMAGE_QUERY_SIZE_LOD && o.len() == 4)
                    {
                        let img_id = o[2];
                        let lod_ok = op == OP_IMAGE_QUERY_LEVELS || is_inv(o[3]);
                        if !lod_ok {
                            continue;
                        }
                        let Some(&(img_bi, img_ii)) = def_inst.get(&img_id) else {
                            continue;
                        };
                        let img_iw = &blocks[img_bi].insts[img_ii];
                        if (img_iw[0] & 0xffff) != OP_IMAGE || img_iw.len() != 4 {
                            continue;
                        }
                        let sampled_id = img_iw[3];
                        if !is_inv(sampled_id) {
                            continue;
                        }
                        let pre_img_id = match img_clone_map.get(&sampled_id) {
                            Some(&existing) => existing,
                            None => {
                                let fresh = *bound;
                                *bound += 1;
                                img_clone_map.insert(sampled_id, fresh);
                                cloned_img_for_query
                                    .insert(hoisted.len(), vec![img_iw[0], img_iw[1], fresh, sampled_id]);
                                fresh
                            }
                        };
                        let mut q_iw = iw.clone();
                        q_iw[3] = pre_img_id;
                        hoisted_ids.insert(res);
                        hoisted.push((bi, ii, q_iw));
                        lp_queries += 1;
                        progress = true;
                        continue;
                    }

                    // Case 2: Loads (`Function`, `UniformConstant`, read-only `PSB`).
                    if op == OP_LOAD && o.len() >= 3 {
                        let mem_ops = if o.len() >= 4 { o[3] } else { 0 };
                        if (mem_ops & MEM_OP_BLOCKED) != 0 {
                            continue;
                        }
                        let ptr = o[2];
                        let ptr_ty = meta.type_of.get(&ptr).copied().unwrap_or(0);
                        let is_fn_ld = fn_vars.contains(&ptr)
                            && !escaped_fn_vars.contains(&ptr)
                            && !stored_in_loop.contains(&ptr)
                            && def_block
                                .get(&ptr)
                                .is_some_and(|&db| cfg.iv.contains(db, lp.preheader));
                        let is_uc_ld = meta.is_uc_ptr_ty(ptr_ty) && is_inv(ptr);
                        let is_psb_ld = !has_buf_wr && meta.is_psb_ptr_ty(ptr_ty) && is_inv(ptr);
                        let is_sb_ld = !has_buf_wr && meta.is_sb_ptr_ty(ptr_ty) && is_inv(ptr);
                        if is_fn_ld || is_uc_ld || is_psb_ld || is_sb_ld {
                            hoisted_ids.insert(res);
                            hoisted.push((bi, ii, iw.clone()));
                            lp_loads += 1;
                            progress = true;
                        }
                        continue;
                    }

                    // Case 3: `UniformConstant` / `StorageBuffer` `OpAccessChain` / `OpInBoundsAccessChain`.
                    let is_uc_ac = (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC)
                        && (meta.is_uc_ptr_ty(o[0]) || meta.is_sb_ptr_ty(o[0]));
                    if is_uc_ac || is_pure_hoistable(op, &o[2..], meta.glsl_id) {
                        let ops = inst_value_operands(iw);
                        if ops.iter().all(|&id| is_inv(id)) {
                            hoisted_ids.insert(res);
                            hoisted.push((bi, ii, iw.clone()));
                            progress = true;
                        }
                    }
                }
            }
        }

        if hoisted.is_empty() {
            continue;
        }
        let rem: HashSet<(usize, usize)> = hoisted.iter().map(|&(bi, ii, _)| (bi, ii)).collect();
        let touched: HashSet<usize> = rem.iter().map(|&(bi, _)| bi).collect();
        let mut saved_blocks: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
        saved_blocks.insert(lp.preheader, blocks[lp.preheader].insts.clone());
        for bi in touched {
            saved_blocks.insert(bi, blocks[bi].insts.clone());
            let mut ii = 0usize;
            blocks[bi].insts.retain(|_| {
                let keep = !rem.contains(&(bi, ii));
                ii += 1;
                keep
            });
        }
        let saved_defs: Vec<(u32, Option<usize>)> = hoisted
            .iter()
            .map(|(_, _, iw)| (iw[2], def_block.insert(iw[2], lp.preheader)))
            .collect();

        let pre_insts = &mut blocks[lp.preheader].insts;
        let term = pre_insts.pop().unwrap();
        for (h_idx, (_, _, iw)) in hoisted.iter().enumerate() {
            if let Some(ciw) = cloned_img_for_query.get(&h_idx) {
                pre_insts.push(ciw.clone());
            }
            pre_insts.push(iw.clone());
        }
        pre_insts.push(term);

        peak_checks += 1;
        let new_peak = fn_peak_dwords(widths, blocks, &cfg);
        if new_peak <= base_peak {
            total_hoisted += hoisted.len();
            total_loads += lp_loads;
            total_queries += lp_queries;
            continue;
        }
        // Revert full batch and retry only high-value root closures (`OpImageQuery*`,
        // `OpLoad`, `OpFDiv`, `OpConvert*`, `OpExtInst` transcendentals) that stay <= base_peak.
        for (bi, old) in &saved_blocks {
            blocks[*bi].insts = old.clone();
        }
        for (id, prev) in saved_defs.into_iter().rev() {
            match prev {
                Some(b) => {
                    def_block.insert(id, b);
                }
                None => {
                    def_block.remove(&id);
                }
            }
        }
        let (sub_h, sub_l, sub_q) = hoist_selective(
            blocks,
            lp,
            &cfg,
            widths,
            base_peak,
            &hoisted,
            &cloned_img_for_query,
            &mut def_block,
            &mut peak_checks,
        );
        total_hoisted += sub_h;
        total_loads += sub_l;
        total_queries += sub_q;
    }

    (total_hoisted, total_loads, total_queries)
}

fn hoist_priority(iw: &[u32]) -> u8 {
    match iw[0] & 0xffff {
        OP_IMAGE_QUERY_LEVELS | OP_IMAGE_QUERY_SIZE_LOD => 4,
        OP_LOAD => 3,
        x if x == victory_spirv::ops::Op::FDiv as u32 => 3,
        x if x == victory_spirv::ops::Op::ConvertSToF as u32
            || x == victory_spirv::ops::Op::ConvertUToF as u32
            || x == victory_spirv::ops::Op::ConvertFToS as u32
            || x == victory_spirv::ops::Op::ConvertFToU as u32 =>
        {
            2
        }
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC => 2,
        _ => 1,
    }
}

#[allow(clippy::too_many_arguments)]
fn hoist_selective(
    blocks: &mut [Block],
    lp: &LoopInfo,
    cfg: &Cfg,
    widths: &Widths,
    base_peak: u32,
    hoisted: &[(usize, usize, Vec<u32>)],
    cloned_img_for_query: &HashMap<usize, Vec<u32>>,
    def_block: &mut HashMap<u32, usize>,
    peak_checks: &mut usize,
) -> (usize, usize, usize) {
    let mut def_to_hidx: HashMap<u32, usize> = HashMap::default();
    for (idx, (_, _, iw)) in hoisted.iter().enumerate() {
        def_to_hidx.insert(iw[2], idx);
    }
    let mut accepted: HashSet<usize> = HashSet::default();
    let mut total_h = 0usize;
    let mut total_l = 0usize;
    let mut total_q = 0usize;

    let mut roots: Vec<(u8, usize)> = hoisted
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, _, iw))| {
            let p = hoist_priority(iw);
            (p >= 2).then_some((p, idx))
        })
        .collect();
    roots.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for (_, root_idx) in roots {
        if *peak_checks >= MAX_PEAK_CHECKS_PER_FN || accepted.contains(&root_idx) {
            continue;
        }
        let mut need: Vec<usize> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::default();
        let mut stack = vec![root_idx];
        while let Some(cur) = stack.pop() {
            if accepted.contains(&cur) || !seen.insert(cur) {
                continue;
            }
            need.push(cur);
            for op_id in inst_value_operands(&hoisted[cur].2) {
                if let Some(&dep) = def_to_hidx.get(&op_id)
                    && !accepted.contains(&dep)
                {
                    stack.push(dep);
                }
            }
        }
        need.sort_unstable();
        if need.is_empty() {
            continue;
        }
        let saved_pre = blocks[lp.preheader].insts.clone();
        let mut saved_src: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
        let rem: HashSet<(usize, usize)> = need.iter().map(|&k| (hoisted[k].0, hoisted[k].1)).collect();
        for &k in &need {
            let bi = hoisted[k].0;
            saved_src.entry(bi).or_insert_with(|| blocks[bi].insts.clone());
        }
        let src_blocks: Vec<usize> = saved_src.keys().copied().collect();
        for bi in src_blocks {
            let mut ii = 0usize;
            blocks[bi].insts.retain(|_| {
                let keep = !rem.contains(&(bi, ii));
                ii += 1;
                keep
            });
        }
        let pre = &mut blocks[lp.preheader].insts;
        let term = pre.pop().unwrap();
        for &k in &need {
            if let Some(ciw) = cloned_img_for_query.get(&k) {
                pre.push(ciw.clone());
            }
            pre.push(hoisted[k].2.clone());
        }
        pre.push(term);

        *peak_checks += 1;
        if fn_peak_dwords(widths, blocks, cfg) <= base_peak {
            for &k in &need {
                let iw = &hoisted[k].2;
                let op = iw[0] & 0xffff;
                def_block.insert(iw[2], lp.preheader);
                accepted.insert(k);
                total_h += 1;
                if op == OP_LOAD {
                    total_l += 1;
                } else if op == OP_IMAGE_QUERY_LEVELS || op == OP_IMAGE_QUERY_SIZE_LOD {
                    total_q += 1;
                }
            }
        } else {
            blocks[lp.preheader].insts = saved_pre;
            for (bi, old) in saved_src {
                blocks[bi].insts = old;
            }
        }
    }
    (total_h, total_l, total_q)
}
