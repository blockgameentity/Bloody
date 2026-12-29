//! Lightweight block-local & cross-block live-dword estimator for [`super::wave_split_v3`].
//!
//! Computes an upper-bound peak live SSA count across every basic block of a function so that
//! fusion rules (`wave_split_v3_fuse`) never raise a shader's peak live dwords.

use victory_spirv::det::{HashMap, HashSet};

use super::wave_split_v3_ir::{Inst, OP_PHI, OP_VARIABLE};

/// Returns the peak number of simultaneously live defined SSA IDs across all blocks of `blocks`
/// (ignoring `OpPhi` edge bookkeeping and treating cross-block defs as live through block exits
/// where reachable via `succs`).
pub(super) fn peak_live_dwords(blocks: &[Vec<Inst>], succs: &[Vec<usize>]) -> usize {
    let n = blocks.len();
    if n == 0 {
        return 0;
    }
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    let mut def_set: Vec<HashSet<u32>> = vec![HashSet::default(); n];
    let mut use_gen: Vec<HashSet<u32>> = vec![HashSet::default(); n];

    for (bi, b) in blocks.iter().enumerate() {
        let mut defined_here = HashSet::default();
        for inst in b {
            if inst.op != OP_PHI {
                for &op in inst.value_operands() {
                    if !defined_here.contains(&op) {
                        use_gen[bi].insert(op);
                    }
                }
            }
            if let Some(d) = inst.def()
                && inst.op != OP_VARIABLE
            {
                def_blk.insert(d, bi);
                defined_here.insert(d);
            }
        }
        def_set[bi] = defined_here;
    }
    // Keep only IDs that are actually defined inside this function body.
    for gen_set in &mut use_gen {
        gen_set.retain(|id| def_blk.contains_key(id));
    }

    // Standard backward liveness fixpoint (bounded iterations for safety on giant CFGs).
    let mut live_in: Vec<HashSet<u32>> = use_gen.clone();
    let mut live_out: Vec<HashSet<u32>> = vec![HashSet::default(); n];
    // Include OpPhi incoming values in their predecessor's live_out.
    let mut lbl_to_idx: HashMap<u32, usize> = HashMap::default();
    for (bi, b) in blocks.iter().enumerate() {
        if let Some(first) = b.first()
            && !first.ops.is_empty()
        {
            lbl_to_idx.insert(first.ops[0], bi);
        }
    }
    let mut phi_out: Vec<Vec<u32>> = vec![Vec::new(); n];
    for b in blocks {
        for inst in b {
            if inst.op != OP_PHI {
                continue;
            }
            for pair in inst.ops.get(2..).unwrap_or(&[]).chunks(2) {
                if pair.len() == 2
                    && def_blk.contains_key(&pair[0])
                    && let Some(&p) = lbl_to_idx.get(&pair[1])
                {
                    phi_out[p].push(pair[0]);
                }
            }
        }
    }
    for (p, ids) in phi_out.iter().enumerate() {
        for &id in ids {
            live_out[p].insert(id);
            if !def_set[p].contains(&id) {
                live_in[p].insert(id);
            }
        }
    }

    let max_iters = 64usize;
    for _ in 0..max_iters {
        let mut changed = false;
        for bi in (0..n).rev() {
            let mut new_out_added = false;
            for &s in &succs[bi] {
                if s >= n {
                    continue;
                }
                let (lo_len, add) = {
                    let lo = &mut live_out[bi];
                    let before = lo.len();
                    for &id in &live_in[s] {
                        lo.insert(id);
                    }
                    (before, lo.len() > before)
                };
                if add && lo_len < live_out[bi].len() {
                    new_out_added = true;
                }
            }
            if new_out_added {
                let li = &mut live_in[bi];
                let before = li.len();
                for &id in &live_out[bi] {
                    if !def_set[bi].contains(&id) {
                        li.insert(id);
                    }
                }
                if li.len() > before {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Forward walk to estimate peak live count at every instruction boundary.
    let mut peak = 0usize;
    for (bi, b) in blocks.iter().enumerate() {
        let mut last_use: HashMap<u32, usize> = HashMap::default();
        for (ki, inst) in b.iter().enumerate() {
            if inst.op == OP_PHI {
                continue;
            }
            for &op in inst.value_operands() {
                if def_blk.contains_key(&op) {
                    last_use.insert(op, ki);
                }
            }
        }
        let mut live: HashSet<u32> = live_in[bi].clone();
        peak = peak.max(live.len());
        for (ki, inst) in b.iter().enumerate() {
            if inst.op != OP_PHI {
                for &op in inst.value_operands() {
                    if !live_out[bi].contains(&op) && last_use.get(&op) == Some(&ki) {
                        live.remove(&op);
                    }
                }
            }
            if let Some(d) = inst.def()
                && inst.op != OP_VARIABLE
                && (live_out[bi].contains(&d) || last_use.contains_key(&d))
            {
                live.insert(d);
            }
            peak = peak.max(live.len());
        }
    }
    peak
}
