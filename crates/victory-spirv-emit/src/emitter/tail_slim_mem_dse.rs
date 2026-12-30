//! Promotable `Function`-variable collection, backward bitset liveness DSE,
//! and dead `Function`-variable removal for [`super::mem`].

use victory_spirv::det::{HashMap, HashSet};

use super::super::ir::{
    FnBlock, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_LOAD, OP_STORE, OP_VARIABLE, SC_FUNCTION,
    build_cfg, inst_op,
};
use super::MemStats;

pub(super) fn collect_promotable_fn_vars(blocks: &[FnBlock]) -> (Vec<u32>, HashMap<u32, usize>, HashSet<u32>) {
    let mut cands = Vec::new();
    let mut cand_set = HashSet::default();
    let mut escaped = HashSet::default();
    let mut init_vars = HashSet::default();
    for b in blocks {
        for ins in &b.insts {
            if inst_op(ins) == OP_VARIABLE && ins.len() >= 4 && ins[3] == SC_FUNCTION {
                cands.push(ins[2]);
                cand_set.insert(ins[2]);
                if ins.len() >= 5 {
                    init_vars.insert(ins[2]);
                }
            }
        }
    }
    if cands.is_empty() {
        return (Vec::new(), HashMap::default(), HashSet::default());
    }
    for b in blocks {
        for ins in &b.insts {
            match inst_op(ins) {
                OP_VARIABLE => {}
                OP_LOAD if ins.len() >= 4 => {
                    if ins.get(4).is_some_and(|&fl| (fl & 1) != 0) {
                        escaped.insert(ins[3]);
                    }
                }
                OP_STORE if ins.len() >= 3 => {
                    if ins.get(3).is_some_and(|&fl| (fl & 1) != 0) {
                        escaped.insert(ins[1]);
                    }
                    if cand_set.contains(&ins[2]) {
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
                _ => {
                    for &w in &ins[1..] {
                        if cand_set.contains(&w) {
                            escaped.insert(w);
                        }
                    }
                }
            }
        }
    }
    let mut promo = Vec::new();
    let mut id_to_bit = HashMap::default();
    for v in cands {
        if !escaped.contains(&v) && !init_vars.contains(&v) {
            let bit = promo.len();
            promo.push(v);
            id_to_bit.insert(v, bit);
        }
    }
    let promo_set: HashSet<u32> = promo.iter().copied().collect();
    (promo, id_to_bit, promo_set)
}

pub(super) fn eliminate_dead_fn_stores(
    f_blocks: &mut [FnBlock],
    id_to_bit: &HashMap<u32, usize>,
    local_vars: &HashSet<u32>,
    words_per_var: usize,
    stats: &mut MemStats,
) {
            let cfg2 = build_cfg(f_blocks);
            let n2 = f_blocks.len();
            let mut live_in = vec![vec![0u64; words_per_var]; n2];
            let mut live_out = vec![vec![0u64; words_per_var]; n2];
            let mut use_gen = vec![vec![0u64; words_per_var]; n2];
            let mut def_kill = vec![vec![0u64; words_per_var]; n2];
            for (bi, b) in f_blocks.iter().enumerate() {
                for ins in &b.insts {
                    match inst_op(ins) {
                        OP_LOAD if ins.len() >= 4 => {
                            if let Some(&bit) = id_to_bit.get(&ins[3])
                                && (def_kill[bi][bit / 64] & (1u64 << (bit % 64))) == 0
                            {
                                use_gen[bi][bit / 64] |= 1u64 << (bit % 64);
                            }
                        }
                        OP_STORE if ins.len() >= 3 => {
                            if let Some(&bit) = id_to_bit.get(&ins[1]) {
                                def_kill[bi][bit / 64] |= 1u64 << (bit % 64);
                            }
                        }
                        _ => {}
                    }
                }
            }
            let mut changed = true;
            let mut iters = 0usize;
            while changed && iters < 64 {
                changed = false;
                iters += 1;
                for &u in cfg2.rpo.iter().rev() {
                    for w in 0..words_per_var {
                        let mut lo = 0u64;
                        for &s in &cfg2.succs[u] {
                            lo |= live_in[s][w];
                        }
                        if lo != live_out[u][w] {
                            live_out[u][w] = lo;
                            changed = true;
                        }
                        let li = use_gen[u][w] | (lo & !def_kill[u][w]);
                        if li != live_in[u][w] {
                            live_in[u][w] = li;
                            changed = true;
                        }
                    }
                }
            }
            // Collect dead stores backwards per block.
            for (bi, b) in f_blocks.iter_mut().enumerate() {
                let mut live = live_out[bi].clone();
                let mut keep = vec![true; b.insts.len()];
                for (ii, ins) in b.insts.iter().enumerate().rev() {
                    match inst_op(ins) {
                        OP_STORE if ins.len() >= 3 => {
                            if let Some(&bit) = id_to_bit.get(&ins[1]) {
                                let mask = 1u64 << (bit % 64);
                                if (live[bit / 64] & mask) == 0 {
                                    keep[ii] = false;
                                    stats.fn_stores_dead += 1;
                                } else {
                                    live[bit / 64] &= !mask;
                                }
                            }
                        }
                        OP_LOAD if ins.len() >= 4 => {
                            if let Some(&bit) = id_to_bit.get(&ins[3]) {
                                live[bit / 64] |= 1u64 << (bit % 64);
                            }
                        }
                        _ => {}
                    }
                }
                if keep.iter().any(|&k| !k) {
                    let mut idx = 0usize;
                    b.insts.retain(|_| {
                        let k = keep[idx];
                        idx += 1;
                        k
                    });
                }
            }
            // Drop dead `Function` variables with zero remaining references.
            let mut ref_vars: HashSet<u32> = HashSet::default();
            for b in f_blocks.iter() {
                for ins in &b.insts {
                    if inst_op(ins) == OP_VARIABLE {
                        continue;
                    }
                    for &w in &ins[1..] {
                        if local_vars.contains(&w) {
                            ref_vars.insert(w);
                        }
                    }
                }
            }
            for b in f_blocks.iter_mut() {
                let before = b.insts.len();
                b.insts.retain(|ins| {
                    !(inst_op(ins) == OP_VARIABLE
                        && ins.len() >= 4
                        && local_vars.contains(&ins[2])
                        && !ref_vars.contains(&ins[2]))
                });
                stats.fn_vars_dropped += before - b.insts.len();
            }

}
