//! `VICTORY_LDS_NO_SKIP` for the exact plan of one console wave: where its two host halves can part although
//! `lane_flow` calls a branch uniform.
//!
//! [`spread`]: each half makes a scalar load itself, and a store of the program may fall between the two
//! (`scalar_alias`): what is made of such a word is a half's own. `lane_agree` makes them agree on it.
//!
//! [`parted_copies`]: the nesting copies a block that several arms share, and halves that come by different arms
//! would exchange in different copies.

use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Program, Reg};

use super::cfg_norm::{NormCfg, NormKind};
use super::lane_flow::{Flow, control_uniform};
use super::lane_rendezvous::is_collective_kind;
use super::lds_barrier::reachable_from_entry;

pub(super) fn values(p: &Program) -> usize {
    let made = p.blocks.iter().flat_map(|b| {
        b.phis
            .iter()
            .map(|f| f.value.0)
            .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1.0)))
    });
    made.chain(p.inputs.iter().map(|i| i.1.0))
        .max()
        .map_or(0, |m| m as usize + 1)
}

/// Taints, to a fixpoint, what is made of a tainted value. `lost`: blocks the halves do not run together, where a
/// scalar is a half's own. `agreed`: the instructions whose words the plan publishes ([`super::lane_agree`]).
pub(super) fn spread(
    p: &Program,
    lost: &[bool],
    split: &[bool],
    tainted: &mut [bool],
    agreed: impl Fn(usize, usize) -> bool,
) {
    let mut moved = true;
    while moved {
        moved = false;
        let mut mark =
            |v: usize, tainted: &mut [bool]| moved |= !std::mem::replace(&mut tainted[v], true);
        for (b, blk) in p.blocks.iter().enumerate() {
            // The halves came by different arms.
            let parted = blk.preds.iter().any(|&q| lost[q] || split[q]);
            for phi in &blk.phis {
                if parted && !matches!(phi.reg, Reg::V(_))
                    || phi.args.iter().any(|a| tainted[a.0 as usize])
                {
                    mark(phi.value.0 as usize, tainted);
                }
            }
            for (k, inst) in blk.insts.iter().enumerate() {
                if agreed(b, k) {
                    continue;
                }
                // Nothing is exchanged in a lost block: a scalar made there is a half's own.
                let hot = lost[b] && inst.writes.iter().any(|w| !matches!(w.0, Reg::V(_)))
                    || match shared_answer(&blk.insts, k, tainted) {
                        Some(clean) => !clean,
                        None => inst.reads.iter().any(|r| tainted[r.1.0 as usize]),
                    };
                if hot {
                    inst.writes
                        .iter()
                        .for_each(|w| mark(w.1.0 as usize, tainted));
                }
            }
        }
    }
}

/// For an instruction whose scalar result the plan makes the whole wave's word: whether both halves then have the
/// same one. `None` for any other instruction.
fn shared_answer(block: &[Inst], k: usize, tainted: &[bool]) -> Option<bool> {
    let inst = &block[k];
    let hot = |inst: &Inst, vectors: bool| {
        inst.reads
            .iter()
            .any(|&(reg, v)| (vectors || !matches!(reg, Reg::V(_))) && tainted[v.0 as usize])
    };
    let Fields::Valu(_) = &inst.fields else {
        // A count of a mask is balloted; of a word it is the word's.
        return None;
    };
    // A lane mask: each lane's own bit, balloted where a number is made of it.
    if inst.name().starts_with("v_cmp") {
        return Some(true);
    }
    if !is_collective_kind(inst) || !matches!(inst.name(), "v_readlane_b32" | "v_readfirstlane_b32")
    {
        return None;
    }
    // Answered with the SGPR the VGPR was copied from; else the published word, of a lane both name alike.
    Some(
        match super::readfirst_mov::copy_of(block, k)
            .filter(|_| inst.name() == "v_readfirstlane_b32")
        {
            Some(copy) => !hot(copy, true),
            None => inst.reads.iter().all(|&(reg, v)| {
                matches!(reg, Reg::V(_)) || is_exec(reg) || !tainted[v.0 as usize]
            }),
        },
    )
}

fn is_exec(reg: Reg) -> bool {
    matches!(reg, Reg::S(s) if s == victory_shader::ir::EXEC || s == victory_shader::ir::EXEC + 1)
}

/// IR blocks named in `sites` that `cfg` holds more than once, a copy of them where lanes of one workgroup may run
/// different copies. `divergent`: the branches lanes may take apart.
pub(super) fn parted_copies(
    cfg: &NormCfg,
    flow: &Flow,
    divergent: &[bool],
    sites: &[bool],
) -> Vec<usize> {
    let n = cfg.nodes.len();
    let block = |k: usize| match cfg.nodes[k].kind {
        NormKind::Block(b) => Some(b),
        _ => None,
    };
    let succ: Vec<Vec<usize>> = cfg.nodes.iter().map(|node| node.succs.clone()).collect();
    let reach = reachable_from_entry(n, &succ);
    let mut copies = vec![0usize; sites.len()];
    (0..n)
        .filter(|&k| reach[k])
        .filter_map(block)
        .for_each(|b| copies[b] += 1);
    let wanted = |b: usize| sites[b] && copies[b] > 1;
    if !(0..sites.len()).any(wanted) {
        return Vec::new();
    }
    let leaves: Vec<bool> = (0..n)
        .map(|k| block(k).is_some_and(|b| flow.leaves[b]))
        .collect();
    let mut splits: Vec<bool> = (0..n)
        .map(|k| block(k).is_some_and(|b| divergent[b]))
        .collect();
    loop {
        let uniform = control_uniform(&succ, &splits, &leaves, &reach);
        // An exit variable holds one value while every lane runs its setters together.
        let mut moved = false;
        for k in 0..n {
            let NormKind::TestExitVar { var_idx: var, .. } = cfg.nodes[k].kind else {
                continue;
            };
            let apart = (0..n).any(|s| {
                matches!(cfg.nodes[s].kind, NormKind::SetExitVar { var_idx, .. } if var_idx == var)
                    && reach[s]
                    && !uniform[s]
            });
            moved |= apart && !std::mem::replace(&mut splits[k], true);
        }
        if !moved {
            let mut parted: Vec<usize> = (0..n)
                .filter(|&k| reach[k] && !uniform[k])
                .filter_map(block)
                .filter(|&b| wanted(b))
                .collect();
            parted.sort_unstable();
            parted.dedup();
            return parted;
        }
    }
}
