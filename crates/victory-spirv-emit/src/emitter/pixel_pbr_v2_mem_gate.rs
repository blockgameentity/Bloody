//! Per-candidate `hoist_gate::Gate::admit` pressure-gated `Function`-var
//! forwarding and unconditional DSE for [`super::pixel_pbr_v2`].
//!
//! Unlocks dead stores and scalar forwards in shaders like `a08d5ded` (where
//! all-at-once forwarding grew peak `204 -> 212`, leaving 442 `Function`
//! stores untouched) and `000d0757` (`202 -> 204`).

use victory_spirv::det::{HashMap, HashSet};

use super::super::super::guard_spv::{find_functions, to_words};
use super::super::super::hoist_gate::{Gate, Widths};
use super::super::ir::{
    OP_LOAD, OP_STORE, OP_VARIABLE, build_cfg, def_id_of, rebuild_module, rewrite_inst,
    scan_mod_meta, serialize_fn, split_fn,
};
use super::{
    MemStats, bitset_and_not, bitset_clear, bitset_or, bitset_set, bitset_test, collect_promotable,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lat {
    Bot,
    Val(u32),
    Top,
}

#[inline]
fn lat_meet(a: Lat, b: Lat) -> Lat {
    match (a, b) {
        (Lat::Bot, x) | (x, Lat::Bot) => x,
        (Lat::Val(x), Lat::Val(y)) if x == y => Lat::Val(x),
        _ => Lat::Top,
    }
}

pub(in super::super) fn run_gated(bytes: &[u8], cap: u32) -> Option<(Vec<u8>, MemStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let widths = Widths::of(&w, &insts);
    let fns = find_functions(&insts);
    let mut stats = MemStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    for &(fstart, fend) in &fns {
        let (header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let info = collect_promotable(&blocks);
        if info.promotable.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let cfg = build_cfg(&blocks);
        let n_blk = blocks.len();
        let n_vars = info.promotable.len();
        let words_per = n_vars.div_ceil(64);
        let mut fn_changed = false;

        // 1. Always safe: backward liveness DSE + dead var drop.
        let (d0, v0) = run_dse_and_drop(&mut blocks, &cfg, &info, n_blk, n_vars, words_per);
        if d0 > 0 || v0 > 0 {
            stats.stores_dead += d0;
            stats.vars_dropped += v0;
            fn_changed = true;
        }

        // 2. Reaching-value analysis (only when bounded).
        if n_blk.saturating_mul(n_vars) <= 650_000 {
            let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
            let mut val_ty: HashMap<u32, u32> = HashMap::default();
            for (bi, b) in blocks.iter().enumerate() {
                for (ii, ins) in b.insts.iter().enumerate() {
                    if let Some(d) = def_id_of(ins) {
                        def_loc.insert(d, (bi, ii));
                        if ins.len() >= 3 {
                            val_ty.insert(d, ins[1]);
                        }
                    }
                }
            }
            let mut gen_val = vec![Lat::Bot; n_blk * n_vars];
            let mut blk_st = vec![false; n_blk * n_vars];
            for (bi, b) in blocks.iter().enumerate() {
                let base = bi * n_vars;
                for ins in &b.insts {
                    if (ins[0] & 0xffff) == OP_STORE
                        && ins.len() == 3
                        && let Some(&vi) = info.id_to_bit.get(&ins[1])
                    {
                        blk_st[base + vi] = true;
                        gen_val[base + vi] = Lat::Val(ins[2]);
                    }
                }
            }
            let mut in_lat = vec![Lat::Bot; n_blk * n_vars];
            let mut out_lat = vec![Lat::Bot; n_blk * n_vars];
            for vi in 0..n_vars {
                in_lat[vi] = Lat::Top;
                out_lat[vi] = if blk_st[vi] { gen_val[vi] } else { Lat::Top };
            }
            for _ in 0..n_blk.saturating_add(4) {
                let mut ch = false;
                for &bi in cfg.rpo.iter().skip(1) {
                    let base = bi * n_vars;
                    for vi in 0..n_vars {
                        let mut mi = Lat::Bot;
                        for &p in &cfg.preds[bi] {
                            if cfg.tin[p] != 0 {
                                mi = lat_meet(mi, out_lat[p * n_vars + vi]);
                                if mi == Lat::Top {
                                    break;
                                }
                            }
                        }
                        let mo = if blk_st[base + vi] { gen_val[base + vi] } else { mi };
                        if mi != in_lat[base + vi] || mo != out_lat[base + vi] {
                            in_lat[base + vi] = mi;
                            out_lat[base + vi] = mo;
                            ch = true;
                        }
                    }
                }
                if !ch {
                    break;
                }
            }

            let mut const_fwds: Vec<(usize, usize, u32, u32)> = Vec::new();
            let mut ssa_groups: HashMap<u32, Vec<(usize, usize, u32)>> = HashMap::default();
            let mut ssa_order: Vec<u32> = Vec::new();
            for &bi in &cfg.rpo {
                if cfg.tin[bi] == 0 {
                    continue;
                }
                let base = bi * n_vars;
                let mut cur = in_lat[base..base + n_vars].to_vec();
                for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                    let op = ins[0] & 0xffff;
                    if op == OP_STORE
                        && ins.len() == 3
                        && let Some(&vi) = info.id_to_bit.get(&ins[1])
                    {
                        cur[vi] = Lat::Val(ins[2]);
                    } else if op == OP_LOAD
                        && ins.len() == 4
                        && let Some(&vi) = info.id_to_bit.get(&ins[3])
                        && let Lat::Val(val) = cur[vi]
                        && val != ins[2]
                    {
                        match def_loc.get(&val) {
                            None => const_fwds.push((bi, ii, ins[2], val)),
                            Some(&(db, di))
                                if (db == bi && di < ii)
                                    || (db != bi && cfg.dominates(db, bi)) =>
                            {
                                let e = ssa_groups.entry(val).or_insert_with(|| {
                                    ssa_order.push(val);
                                    Vec::new()
                                });
                                e.push((bi, ii, ins[2]));
                            }
                            _ => {}
                        }
                    }
                }
            }

            let mut repl: HashMap<u32, u32> = HashMap::default();
            let mut kill: HashSet<(usize, usize)> = HashSet::default();
            for (bi, ii, lid, val) in const_fwds {
                repl.insert(lid, val);
                kill.insert((bi, ii));
                stats.loads_fwd += 1;
            }
            if !ssa_order.is_empty() {
                let views: Vec<_> = blocks
                    .iter()
                    .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
                    .collect();
                let mut gate = Gate::new(&widths, &views, cfg.preds.clone(), Some(cap));
                ssa_order.sort_by_key(|&val| {
                    let loads = &ssa_groups[&val];
                    let (db, _) = def_loc[&val];
                    let wd = val_ty.get(&val).map_or(1, |&t| widths.word_of(t)).max(1);
                    let span = loads.iter().map(|&(bi, _, _)| bi.abs_diff(db)).max().unwrap_or(0);
                    (std::cmp::Reverse(loads.len()), wd, span, val)
                });
                for val in ssa_order {
                    let Some(&(db, di)) = def_loc.get(&val) else { continue };
                    let loads = &ssa_groups[&val];
                    let mut whole = Vec::with_capacity(loads.len() + 1);
                    whole.push((db, di, val));
                    whole.extend(loads.iter().copied());
                    if gate.admit(db, Some(val), &whole, &[]) {
                        for &(bi, ii, lid) in loads {
                            repl.insert(lid, val);
                            kill.insert((bi, ii));
                            stats.loads_fwd += 1;
                        }
                    } else {
                        for &(bi, ii, lid) in loads {
                            let pair = [(db, di, val), (bi, ii, lid)];
                            if gate.admit(db, Some(val), &pair, &[]) {
                                repl.insert(lid, val);
                                kill.insert((bi, ii));
                                stats.loads_fwd += 1;
                            }
                        }
                    }
                }
            }
            if !kill.is_empty() {
                for (bi, b) in blocks.iter_mut().enumerate() {
                    let mut idx = 0usize;
                    b.insts.retain(|_| {
                        let keep = !kill.contains(&(bi, idx));
                        idx += 1;
                        keep
                    });
                }
                for b in &mut blocks {
                    for ins in &mut b.insts {
                        rewrite_inst(ins, &repl);
                    }
                }
                let (d1, v1) = run_dse_and_drop(&mut blocks, &cfg, &info, n_blk, n_vars, words_per);
                stats.stores_dead += d1;
                stats.vars_dropped += v1;
                fn_changed = true;
            }
        }
        if fn_changed {
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}

fn run_dse_and_drop(
    blocks: &mut [super::super::ir::FnBlock],
    cfg: &super::super::ir::Cfg,
    info: &super::VarInfo,
    n_blk: usize,
    n_vars: usize,
    words_per: usize,
) -> (usize, usize) {
    let mut blk_use = vec![vec![0u64; words_per]; n_blk];
    let mut blk_def = vec![vec![0u64; words_per]; n_blk];
    for (bi, b) in blocks.iter().enumerate() {
        for ins in &b.insts {
            let op = ins[0] & 0xffff;
            if op == OP_LOAD
                && ins.len() == 4
                && let Some(&bit) = info.id_to_bit.get(&ins[3])
                && !bitset_test(&blk_def[bi], bit)
            {
                bitset_set(&mut blk_use[bi], bit);
            } else if op == OP_STORE
                && ins.len() == 3
                && let Some(&bit) = info.id_to_bit.get(&ins[1])
            {
                bitset_set(&mut blk_def[bi], bit);
            }
        }
    }
    let mut live_in = vec![vec![0u64; words_per]; n_blk];
    let mut live_out = vec![vec![0u64; words_per]; n_blk];
    let mut tmp = vec![0u64; words_per];
    for _ in 0..32 {
        let mut changed = false;
        for &bi in cfg.rpo.iter().rev() {
            tmp.fill(0);
            for &s in &cfg.succs[bi] {
                bitset_or(&mut tmp, &live_in[s]);
            }
            if tmp != live_out[bi] {
                live_out[bi].copy_from_slice(&tmp);
            }
            bitset_and_not(&mut tmp, &blk_def[bi]);
            bitset_or(&mut tmp, &blk_use[bi]);
            if tmp != live_in[bi] {
                live_in[bi].copy_from_slice(&tmp);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut dead_st = 0usize;
    for bi in 0..n_blk {
        let mut live = live_out[bi].clone();
        let mut keep = vec![true; blocks[bi].insts.len()];
        for (ii, ins) in blocks[bi].insts.iter().enumerate().rev() {
            let op = ins[0] & 0xffff;
            if op == OP_STORE
                && ins.len() == 3
                && let Some(&bit) = info.id_to_bit.get(&ins[1])
            {
                if !bitset_test(&live, bit) {
                    keep[ii] = false;
                    dead_st += 1;
                } else {
                    bitset_clear(&mut live, bit);
                }
            } else if op == OP_LOAD
                && ins.len() == 4
                && let Some(&bit) = info.id_to_bit.get(&ins[3])
            {
                bitset_set(&mut live, bit);
            }
        }
        if keep.iter().any(|&k| !k) {
            let mut i = 0;
            blocks[bi].insts.retain(|_| {
                let k = keep[i];
                i += 1;
                k
            });
        }
    }
    let mut live_vars = vec![false; n_vars];
    for b in blocks.iter() {
        for ins in &b.insts {
            let op = ins[0] & 0xffff;
            if op == OP_LOAD
                && ins.len() == 4
                && let Some(&bit) = info.id_to_bit.get(&ins[3])
            {
                live_vars[bit] = true;
            } else if op == OP_STORE
                && ins.len() == 3
                && let Some(&bit) = info.id_to_bit.get(&ins[1])
            {
                live_vars[bit] = true;
            }
        }
    }
    let dead_vars: HashSet<u32> = info
        .promotable
        .iter()
        .enumerate()
        .filter_map(|(i, &vid)| (!live_vars[i]).then_some(vid))
        .collect();
    let mut dropped = 0usize;
    if !dead_vars.is_empty() {
        for b in blocks.iter_mut() {
            let before = b.insts.len();
            b.insts.retain(|ins| {
                !((ins[0] & 0xffff) == OP_VARIABLE
                    && ins.len() >= 4
                    && dead_vars.contains(&ins[2]))
            });
            dropped += before - b.insts.len();
        }
    }
    (dead_st, dropped)
}
