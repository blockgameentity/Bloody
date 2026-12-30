//! Per-op `hoist_gate::Gate::admit`-gated LICM helper for [`super::licm`].

use victory_spirv::det::HashSet;
use victory_spirv::enums::StorageClass;

use super::super::super::compute_opt::visit_value_uses;
use super::super::super::guard_spv::{find_functions, to_words};
use super::super::super::hoist_gate::{Gate, Widths};
use super::super::ir::{
    OP_ACCESS_CHAIN, OP_CONVERT_U_TO_PTR, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PHI, OP_VARIABLE,
    analyze_fns, build_cfg, def_id_of, rebuild_module, scan_mod_meta, serialize_fn, split_fn,
};
use super::{LicmMode, LicmStats, find_natural_loops, inst_is_licm_safe};

/// Tries hoisting each invariant op individually using `hoist_gate::Gate::admit`,
/// hoisting every op (and dependency chain) that fits within `max_peak`.
pub(in super::super) fn run_gated(bytes: &[u8], max_peak: u32) -> Option<(Vec<u8>, LicmStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let facts = analyze_fns(&w, &insts, &meta);
    let widths = Widths::of(&w, &insts);
    let fns = find_functions(&insts);
    let mut stats = LicmStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    let const_ids: HashSet<u32> = meta
        .const_u32
        .keys()
        .chain(meta.const_i32_bits.keys())
        .chain(meta.const_u64.keys())
        .copied()
        .collect();
    let mut global_sc = meta.var_storage.clone();
    let mut global_const_nw: HashSet<u32> = HashSet::default();
    for (&vid, &sc) in &meta.var_storage {
        if sc == StorageClass::UniformConstant as u32
            || (sc == StorageClass::StorageBuffer as u32
                && (meta.is_non_writable_var(vid) || facts.no_global_writes))
        {
            global_const_nw.insert(vid);
        }
    }
    for &inst in &insts[meta.first_fn..] {
        if inst.op == OP_VARIABLE && inst.len >= 4 {
            global_sc.insert(w[inst.at + 2], w[inst.at + 3]);
        }
    }

    for &(fstart, fend) in &fns {
        let (header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.len() < 3 {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut var_sc = global_sc.clone();
        let mut const_nw_ptrs = global_const_nw.clone();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_VARIABLE && ins.len() >= 4 {
                    var_sc.insert(ins[2], ins[3]);
                } else if op == OP_CONVERT_U_TO_PTR && ins.len() == 4 {
                    var_sc.insert(ins[2], StorageClass::PhysicalStorageBuffer as u32);
                } else if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) && ins.len() >= 4
                {
                    if let Some(&sc) = var_sc.get(&ins[3]) {
                        var_sc.insert(ins[2], sc);
                    }
                    if const_nw_ptrs.contains(&ins[3])
                        && ins[4..].iter().all(|id| const_ids.contains(id))
                    {
                        const_nw_ptrs.insert(ins[2]);
                    }
                }
            }
        }
        let cfg = build_cfg(&blocks);
        let loops = find_natural_loops(&blocks, &cfg);
        if loops.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut gate = {
            let views: Vec<_> = blocks
                .iter()
                .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
                .collect();
            Gate::new(&widths, &views, cfg.preds.clone(), Some(max_peak))
        };
        let mut fn_changed = false;
        let mut moved_pos: HashSet<(usize, usize)> = HashSet::default();
        let mut moved_ids: HashSet<u32> = HashSet::default();
        let mut to_ph: Vec<Vec<Vec<u32>>> = vec![Vec::new(); blocks.len()];
        for lp in loops {
            let mut loop_defs: HashSet<u32> = HashSet::default();
            for &bi in &lp.blocks {
                for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                    if !moved_pos.contains(&(bi, ii))
                        && let Some(id) = def_id_of(ins)
                    {
                        loop_defs.insert(id);
                    }
                }
            }
            let mut lp_hoisted = 0usize;
            let mut progress = true;
            while progress {
                progress = false;
                for &bi in &lp.blocks {
                    for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                        if moved_pos.contains(&(bi, ii)) {
                            continue;
                        }
                        if bi == lp.hdr && (ins[0] & 0xffff) == OP_PHI {
                            continue;
                        }
                        let Some(res) = def_id_of(ins) else {
                            continue;
                        };
                        if !inst_is_licm_safe(
                            ins,
                            &meta,
                            &var_sc,
                            &const_nw_ptrs,
                            &facts.read_only,
                            facts.no_global_writes,
                            LicmMode::All,
                        ) {
                            continue;
                        }
                        let mut args = Vec::new();
                        let mut ok = true;
                        visit_value_uses((ins[0] & 0xffff) as u16, &ins[1..], |u| {
                            if loop_defs.contains(&u) && !moved_ids.contains(&u) {
                                ok = false;
                            }
                            args.push(u);
                        });
                        if !ok {
                            continue;
                        }
                        if !gate.admit(lp.preheader, None, &[(bi, ii, res)], &args) {
                            continue;
                        }
                        moved_pos.insert((bi, ii));
                        moved_ids.insert(res);
                        to_ph[lp.preheader].push(ins.clone());
                        lp_hoisted += 1;
                        progress = true;
                    }
                }
            }
            if lp_hoisted > 0 {
                stats.hoisted += lp_hoisted;
                stats.loops_touched += 1;
                fn_changed = true;
            }
        }
        if fn_changed {
            for (bi, b) in blocks.iter_mut().enumerate() {
                let mut i = 0;
                b.insts.retain(|_| {
                    let keep = !moved_pos.contains(&(bi, i));
                    i += 1;
                    keep
                });
            }
            for (ph, mut hoisted) in to_ph.into_iter().enumerate() {
                if !hoisted.is_empty() {
                    let at = blocks[ph].insts.len() - 1;
                    blocks[ph].insts.splice(at..at, hoisted.drain(..));
                }
            }
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }
    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}
