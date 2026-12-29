//! Fast O(N) peak-live SSA register-pressure estimator for [`super::ftz_slim`].
//!
//! Assigns dense bitset indices only to cross-block live values (defined in one
//! block and used in another or in an `OpPhi`), while tracking block-local defs
//! in a single reverse scan per block. This keeps liveness checks fast even on
//! 90k-instruction shaders (`51a1d44a`, 4,356 blocks).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{Inst, OP_LABEL, def_id, ops_of};

const OP_PHI: u32 = Op::Phi as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const MAX_ITERS: usize = 64;

#[inline]
fn set_bit(words: &mut [u64], idx: usize) -> bool {
    let w = &mut words[idx >> 6];
    let mask = 1u64 << (idx & 63);
    let was = (*w & mask) != 0;
    *w |= mask;
    !was
}

#[inline]
fn get_bit(words: &[u64], idx: usize) -> bool {
    (words[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn clear_bit(words: &mut [u64], idx: usize) {
    words[idx >> 6] &= !(1u64 << (idx & 63));
}

#[inline]
fn or_into(dst: &mut [u64], src: &[u64]) -> bool {
    let mut changed = false;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let next = *d | s;
        if next != *d {
            *d = next;
            changed = true;
        }
    }
    changed
}

/// Returns the peak number of simultaneously live non-`OpVariable` SSA values
/// across all blocks in `blocks` (each entry is a slice range into `insts`).
/// Returns `None` if a block contains an instruction whose value operands
/// cannot be visited safely.
pub(super) fn peak_live_ssa(
    w: &[u32],
    insts: &[Inst],
    blocks: &[(usize, usize)],
    succs: &[Vec<usize>],
    dropped: &HashSet<usize>,
) -> Option<usize> {
    let n = blocks.len();
    if n == 0 {
        return Some(0);
    }

    let mut lbl_to_bi: HashMap<u32, usize> = HashMap::default();
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    let mut cross_block: HashSet<u32> = HashSet::default();

    for (bi, &(s, e)) in blocks.iter().enumerate() {
        if s < e && insts[s].op == OP_LABEL {
            let o = ops_of(w, insts[s]);
            if !o.is_empty() {
                lbl_to_bi.insert(o[0], bi);
            }
        }
        for (idx, &inst) in insts.iter().enumerate().take(e).skip(s) {
            if dropped.contains(&idx) || inst.op == OP_VARIABLE {
                continue;
            }
            if let Some(id) = def_id(w, inst) {
                def_blk.insert(id, bi);
            }
        }
    }

    // Identify cross-block SSA IDs (any value used outside its defining block, or in an OpPhi).
    for (bi, &(s, e)) in blocks.iter().enumerate() {
        for (idx, &inst) in insts.iter().enumerate().take(e).skip(s) {
            if dropped.contains(&idx) {
                continue;
            }
            let o = ops_of(w, inst);
            if inst.op == OP_PHI {
                for pair in o.get(2..).unwrap_or(&[]).chunks(2) {
                    if pair.len() == 2 && def_blk.contains_key(&pair[0]) {
                        cross_block.insert(pair[0]);
                    }
                }
                continue;
            }
            let ok = visit_value_uses(inst.op as u16, o, |u| {
                if let Some(&db) = def_blk.get(&u)
                    && db != bi
                {
                    cross_block.insert(u);
                }
            });
            if !ok {
                return None;
            }
        }
    }

    let mut global_ids: Vec<u32> = cross_block.into_iter().collect();
    global_ids.sort_unstable();
    let mut gid_of: HashMap<u32, usize> = HashMap::default();
    for (i, &id) in global_ids.iter().enumerate() {
        gid_of.insert(id, i);
    }
    let words_per = global_ids.len().div_ceil(64);

    let mut def_g: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut use_g: Vec<Vec<u64>> = vec![vec![0u64; words_per]; n];
    let mut phi_out: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (bi, &(s, e)) in blocks.iter().enumerate() {
        for (idx, &inst) in insts.iter().enumerate().take(e).skip(s) {
            if dropped.contains(&idx) {
                continue;
            }
            let o = ops_of(w, inst);
            if inst.op == OP_PHI {
                for pair in o.get(2..).unwrap_or(&[]).chunks(2) {
                    if pair.len() == 2
                        && let Some(&gi) = gid_of.get(&pair[0])
                        && let Some(&pred) = lbl_to_bi.get(&pair[1])
                    {
                        phi_out[pred].push(gi);
                    }
                }
            } else {
                let _ = visit_value_uses(inst.op as u16, o, |u| {
                    if let Some(&gi) = gid_of.get(&u)
                        && def_blk.get(&u).copied() != Some(bi)
                    {
                        set_bit(&mut use_g[bi], gi);
                    }
                });
            }
            if inst.op != OP_VARIABLE
                && let Some(id) = def_id(w, inst)
                && let Some(&gi) = gid_of.get(&id)
            {
                def_g[bi].push(gi);
            }
        }
    }

    let mut live_in: Vec<Vec<u64>> = use_g.clone();
    let mut live_out: Vec<Vec<u64>> = vec![vec![0u64; words_per]; n];
    for (p, gis) in phi_out.iter().enumerate() {
        for &gi in gis {
            set_bit(&mut live_out[p], gi);
            if def_blk.get(&global_ids[gi]).copied() != Some(p) {
                set_bit(&mut live_in[p], gi);
            }
        }
    }

    if words_per > 0 {
        let mut scratch = vec![0u64; words_per];
        for _ in 0..MAX_ITERS {
            let mut changed = false;
            for bi in (0..n).rev() {
                for &su in &succs[bi] {
                    if su < n && or_into(&mut live_out[bi], &live_in[su]) {
                        changed = true;
                    }
                }
                scratch.copy_from_slice(&live_out[bi]);
                for &gi in &def_g[bi] {
                    clear_bit(&mut scratch, gi);
                }
                or_into(&mut scratch, &use_g[bi]);
                if or_into(&mut live_in[bi], &scratch) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Reverse scan per block counting exact live cross-block + local SSA values.
    let mut peak = 0usize;
    let mut cur_g = vec![0u64; words_per];
    let mut cur_local: HashSet<u32> = HashSet::default();
    for (bi, &(s, e)) in blocks.iter().enumerate() {
        cur_g.copy_from_slice(&live_out[bi]);
        let mut cur_g_count: usize = cur_g.iter().map(|x| x.count_ones() as usize).sum();
        cur_local.clear();
        if cur_g_count > peak {
            peak = cur_g_count;
        }
        for idx in (s..e).rev() {
            if dropped.contains(&idx) {
                continue;
            }
            let inst = insts[idx];
            if inst.op == OP_VARIABLE || inst.op == OP_LABEL {
                continue;
            }
            if let Some(id) = def_id(w, inst) {
                if let Some(&gi) = gid_of.get(&id) {
                    if get_bit(&cur_g, gi) {
                        clear_bit(&mut cur_g, gi);
                        cur_g_count -= 1;
                    }
                } else {
                    cur_local.remove(&id);
                }
            }
            if inst.op != OP_PHI {
                let o = ops_of(w, inst);
                let _ = visit_value_uses(inst.op as u16, o, |u| {
                    if !def_blk.contains_key(&u) {
                        return;
                    }
                    if let Some(&gi) = gid_of.get(&u) {
                        if set_bit(&mut cur_g, gi) {
                            cur_g_count += 1;
                        }
                    } else {
                        cur_local.insert(u);
                    }
                });
            }
            let total = cur_g_count + cur_local.len();
            if total > peak {
                peak = total;
            }
        }
    }
    Some(peak)
}
