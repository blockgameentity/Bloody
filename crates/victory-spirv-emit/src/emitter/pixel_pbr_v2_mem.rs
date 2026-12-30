//! Cross-block `Function`-variable dominator store-to-load forwarding,
//! backward bitset liveness dead-store elimination, and dead variable removal
//! for [`super::pixel_pbr_v2`].
//!
//! Specifically targets the 1,097+ redundant `OpLoad Function` instructions left
//! in `a08d5ded` (402), `4768db2b` (427), `61876387` (141), `000d0757` (49),
//! and `ed39f2d0` (49) after `pixel_4k_slim`.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::{encode, find_functions, to_words};
use super::ir::{
    FnBlock, OP_ACCESS_CHAIN, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_LOAD, OP_PHI, OP_STORE, OP_VARIABLE, build_cfg, rebuild_module, rewrite_inst, scan_mod_meta,
    serialize_fn, split_fn,
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MemStats {
    pub(super) loads_fwd: usize,
    pub(super) stores_dead: usize,
    pub(super) vars_dropped: usize,
}

#[derive(Default)]
struct VarInfo {
    /// Local `Function` variables with no initializer and no escaping address.
    promotable: Vec<u32>,
    id_to_bit: HashMap<u32, usize>,
    var_val_ty: HashMap<u32, u32>,
    var_init: HashSet<u32>,
}

fn collect_promotable(blocks: &[FnBlock]) -> VarInfo {
    let mut info = VarInfo::default();
    let mut candidates: Vec<u32> = Vec::new();
    let mut cand_set: HashSet<u32> = HashSet::default();
    let mut escaped: HashSet<u32> = HashSet::default();

    for b in blocks {
        for ins in &b.insts {
            let op = ins[0] & 0xffff;
            if op == OP_VARIABLE && ins.len() >= 4 && ins[3] == StorageClass::Function as u32 {
                let vid = ins[2];
                candidates.push(vid);
                cand_set.insert(vid);
                if ins.len() >= 5 {
                    info.var_init.insert(vid);
                }
            }
        }
    }
    if candidates.is_empty() {
        return info;
    }

    // Any use other than direct OpLoad/OpStore pointer operand escapes the variable.
    for b in blocks {
        for ins in &b.insts {
            let op = ins[0] & 0xffff;
            match op {
                OP_VARIABLE => continue,
                OP_LOAD if ins.len() == 4 => {
                    if cand_set.contains(&ins[3]) {
                        info.var_val_ty.entry(ins[3]).or_insert(ins[1]);
                    }
                }
                OP_STORE if ins.len() == 3 => {
                    if cand_set.contains(&ins[2]) {
                        // Value operand uses the variable's address itself.
                        escaped.insert(ins[2]);
                    }
                }
                OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => {
                    for &w in &ins[1..] {
                        if cand_set.contains(&w) {
                            escaped.insert(w);
                        }
                    }
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                    for &w in &ins[3..] {
                        if cand_set.contains(&w) {
                            escaped.insert(w);
                        }
                    }
                }
                _ => {
                    // Reject any non-load/store use of a candidate pointer ID.
                    for &w in &ins[1..] {
                        if cand_set.contains(&w) {
                            escaped.insert(w);
                        }
                    }
                }
            }
        }
    }

    // Also reject volatile/aligned-mismatch loads/stores or mixed types.
    for b in blocks {
        for ins in &b.insts {
            let op = ins[0] & 0xffff;
            if op == OP_LOAD && ins.len() > 4 && cand_set.contains(&ins[3]) {
                // Memory operands (e.g. Volatile) on a Function var: skip promotion.
                escaped.insert(ins[3]);
            }
            if op == OP_STORE && ins.len() > 3 && cand_set.contains(&ins[1]) {
                escaped.insert(ins[1]);
            }
        }
    }

    for vid in candidates {
        if !escaped.contains(&vid) {
            let bit = info.promotable.len();
            info.id_to_bit.insert(vid, bit);
            info.promotable.push(vid);
        }
    }
    info
}

fn bitset_or(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d |= s;
    }
}

fn bitset_and_not(dst: &mut [u64], kill: &[u64]) {
    for (d, &k) in dst.iter_mut().zip(kill.iter()) {
        *d &= !k;
    }
}

fn bitset_test(bits: &[u64], i: usize) -> bool {
    (bits[i / 64] & (1u64 << (i % 64))) != 0
}

fn bitset_set(bits: &mut [u64], i: usize) {
    bits[i / 64] |= 1u64 << (i % 64);
}

fn bitset_clear(bits: &mut [u64], i: usize) {
    bits[i / 64] &= !(1u64 << (i % 64));
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, MemStats)> {
    run_inner(bytes, true)
}

pub(super) fn run_no_phi(bytes: &[u8]) -> Option<(Vec<u8>, MemStats)> {
    run_inner(bytes, false)
}

#[path = "pixel_pbr_v2_mem_gate.rs"]
mod gate;
pub(super) use self::gate::run_gated;

fn run_inner(bytes: &[u8], allow_phi: bool) -> Option<(Vec<u8>, MemStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let fns = find_functions(&insts);
    let mut stats = MemStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    for &(fstart, fend) in &fns {
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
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
        let mut repl: HashMap<u32, u32> = HashMap::default();

        // Detect store counts & single-store locations per promotable var.
        let mut store_count = vec![0usize; n_vars];
        let mut single_store: Vec<Option<(usize, usize, u32)>> = vec![None; n_vars];
        for (bi, b) in blocks.iter().enumerate() {
            for (ii, ins) in b.insts.iter().enumerate() {
                if (ins[0] & 0xffff) == OP_STORE
                    && ins.len() == 3
                    && let Some(&bit) = info.id_to_bit.get(&ins[1])
                {
                    store_count[bit] += 1;
                    single_store[bit] = Some((bi, ii, ins[2]));
                }
            }
        }

        // Cross-block forward dataflow with eager OpPhi synthesis at 2-pred merge blocks
        // (for non-loop edges where every predecessor has a reaching stored value).
        let mut out_maps: Vec<Option<HashMap<u32, u32>>> = vec![None; n_blk];
        let mut in_maps: Vec<HashMap<u32, u32>> = vec![HashMap::default(); n_blk];
        let mut synth_phis: Vec<Vec<(u32, Vec<u32>)>> = vec![Vec::new(); n_blk];
        for &bi in &cfg.rpo {
            let mut cur: HashMap<u32, u32> = HashMap::default();
            if cfg.preds[bi].len() == 1 {
                if let Some(pm) = out_maps[cfg.preds[bi][0]].as_ref() {
                    cur = pm.clone();
                }
            } else if cfg.preds[bi].len() >= 2
                && cfg.preds[bi].iter().all(|&p| out_maps[p].is_some())
            {
                let first_p = cfg.preds[bi][0];
                let first_map = out_maps[first_p].as_ref().unwrap();
                for (&var, &v0) in first_map {
                    let mut all_same = true;
                    let mut all_have = true;
                    for &p in &cfg.preds[bi][1..] {
                        match out_maps[p].as_ref().unwrap().get(&var) {
                            Some(&vp) => {
                                if vp != v0 {
                                    all_same = false;
                                }
                            }
                            None => {
                                all_have = false;
                                break;
                            }
                        }
                    }
                    if !all_have {
                        continue;
                    }
                    if all_same {
                        cur.insert(var, v0);
                    } else if allow_phi
                        && let Some(&ty) = info.var_val_ty.get(&var)
                        && !info.var_init.contains(&var)
                    {
                        let phi_id = meta.next_bound;
                        meta.next_bound += 1;
                        let mut ops = Vec::with_capacity(2 + cfg.preds[bi].len() * 2);
                        ops.push(ty);
                        ops.push(phi_id);
                        let mut seen_lbls: HashSet<u32> = HashSet::default();
                        for &p in &cfg.preds[bi] {
                            let plbl = blocks[p].label;
                            if seen_lbls.insert(plbl) {
                                let vp = out_maps[p].as_ref().unwrap()[&var];
                                ops.push(vp);
                                ops.push(plbl);
                            }
                        }
                        if ops.len() >= 6 {
                            synth_phis[bi].push((var, encode(OP_PHI, &ops)));
                            cur.insert(var, phi_id);
                        }
                    }
                }
            } else if cfg.preds[bi].len() >= 2
                && cfg.preds[bi]
                    .iter()
                    .all(|&p| out_maps[p].is_some() || cfg.dominates(bi, p))
            {
                // Reducible loop header: carry forward variables written NOWHERE in
                // the dominated subtree (conservative superset of the loop body)
                // when every external predecessor agrees on the reaching value.
                let ext_preds: Vec<usize> = cfg.preds[bi]
                    .iter()
                    .copied()
                    .filter(|&p| !cfg.dominates(bi, p))
                    .collect();
                if !ext_preds.is_empty() && ext_preds.iter().all(|&p| out_maps[p].is_some()) {
                    let mut written_in_sub: HashSet<u32> = HashSet::default();
                    for (sub_bi, sb) in blocks.iter().enumerate() {
                        if !cfg.dominates(bi, sub_bi) {
                            continue;
                        }
                        for ins in &sb.insts {
                            if (ins[0] & 0xffff) == OP_STORE
                                && ins.len() == 3
                                && info.id_to_bit.contains_key(&ins[1])
                            {
                                written_in_sub.insert(ins[1]);
                            }
                        }
                    }
                    let first_map = out_maps[ext_preds[0]].as_ref().unwrap();
                    for (&var, &v0) in first_map {
                        if written_in_sub.contains(&var) {
                            continue;
                        }
                        if ext_preds[1..]
                            .iter()
                            .all(|&p| out_maps[p].as_ref().unwrap().get(&var) == Some(&v0))
                        {
                            cur.insert(var, v0);
                        }
                    }
                }
            }
            in_maps[bi] = cur.clone();
            for ins in &blocks[bi].insts {
                let op = ins[0] & 0xffff;
                if op == OP_STORE
                    && ins.len() == 3
                    && info.id_to_bit.contains_key(&ins[1])
                {
                    cur.insert(ins[1], ins[2]);
                }
            }
            out_maps[bi] = Some(cur);
        }

        // Only emit synthesized OpPhis whose IDs are actually used after forwarding.
        let mut used_synth: HashSet<u32> = HashSet::default();

        // Apply cross-block forwarding + unique-store forwarding.
        for &bi in &cfg.rpo {
            let mut cur = std::mem::take(&mut in_maps[bi]);
            let mut kept = Vec::with_capacity(blocks[bi].insts.len());
            for (ii, mut ins) in blocks[bi].insts.drain(..).enumerate() {
                if !repl.is_empty() {
                    rewrite_inst(&mut ins, &repl);
                }
                let op = ins[0] & 0xffff;
                if op == OP_LOAD
                    && ins.len() == 4
                    && let Some(&bit) = info.id_to_bit.get(&ins[3])
                {
                    let var = ins[3];
                    let fwd = cur.get(&var).copied().or_else(|| {
                        if store_count[bit] == 1
                            && !info.var_init.contains(&var)
                            && let Some((sbi, sii, sval)) = single_store[bit]
                            && cfg.dominates(sbi, bi)
                            && (sbi != bi || sii < ii)
                        {
                            Some(sval)
                        } else {
                            None
                        }
                    });
                    if let Some(val) = fwd {
                        repl.insert(ins[2], val);
                        used_synth.insert(val);
                        stats.loads_fwd += 1;
                        fn_changed = true;
                        continue;
                    }
                } else if op == OP_STORE
                    && ins.len() == 3
                    && info.id_to_bit.contains_key(&ins[1])
                {
                    let (var, val) = (ins[1], ins[2]);
                    if cur.get(&var) == Some(&val) {
                        stats.stores_dead += 1;
                        fn_changed = true;
                        continue;
                    }
                    cur.insert(var, val);
                }
                kept.push(ins);
            }
            blocks[bi].insts = kept;
        }

        // Rewrite all uses after forwarding, transitively keep live synth OpPhis, and splice them.
        if fn_changed {
            // Mark any synth phi transitively referenced by another live synth phi (or rewrite map).
            let mut changed_live = true;
            while changed_live {
                changed_live = false;
                for &bi in cfg.rpo.iter().rev() {
                    for (_, phi) in &synth_phis[bi] {
                        if !used_synth.contains(&phi[2]) {
                            continue;
                        }
                        for &pair in phi[3..].as_chunks::<2>().0 {
                            let mut cur = pair[0];
                            for _ in 0..8 {
                                match repl.get(&cur) {
                                    Some(&next) if next != cur => cur = next,
                                    _ => break,
                                }
                            }
                            if used_synth.insert(cur) {
                                changed_live = true;
                            }
                        }
                    }
                }
            }
            for bi in 0..n_blk {
                if synth_phis[bi].is_empty() {
                    continue;
                }
                let mut live_phis: Vec<Vec<u32>> = Vec::new();
                for (_, mut phi) in synth_phis[bi].drain(..) {
                    if used_synth.contains(&phi[2]) {
                        rewrite_inst(&mut phi, &repl);
                        live_phis.push(phi);
                    }
                }
                if !live_phis.is_empty() {
                    blocks[bi].insts.splice(0..0, live_phis);
                }
            }
            for h in &mut header {
                rewrite_inst(h, &repl);
            }
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
                }
            }
        }

        // Backward bitset liveness analysis for dead-store elimination.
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
        let mut changed = true;
        let mut iters = 0usize;
        while changed && iters < 32 {
            changed = false;
            iters += 1;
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
        }

        // Drop dead stores.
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
                        stats.stores_dead += 1;
                        fn_changed = true;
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

        // Drop any promotable variable with zero remaining loads or stores.
        let mut live_vars = vec![false; n_vars];
        for b in &blocks {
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
        if !dead_vars.is_empty() {
            for b in &mut blocks {
                let before = b.insts.len();
                b.insts.retain(|ins| {
                    !((ins[0] & 0xffff) == OP_VARIABLE
                        && ins.len() >= 4
                        && dead_vars.contains(&ins[2]))
                });
                let dropped = before - b.insts.len();
                if dropped > 0 {
                    stats.vars_dropped += dropped;
                    fn_changed = true;
                }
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
