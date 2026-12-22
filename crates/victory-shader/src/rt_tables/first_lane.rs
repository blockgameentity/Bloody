//! Where EXEC surely holds a lane, so that `v_readfirstlane_b32` reads one of EXEC's lanes
//! and no other (with EXEC zero it reads lane 0, whatever that holds).
//!
//! A wave is launched with at least one lane. From there a mask stays known to be not zero
//! through copies to and from SGPRs, or-ing, saving EXEC, and the "some lane" side of a
//! branch on EXEC.

use std::collections::HashSet;

use crate::ir::{self, EXEC, Exit, Inst, Program, Reg};

/// One bit per scalar register code: the mask that starts there is not zero.
type Held = u128;

const fn bit(code: u8) -> Held {
    1 << (code & 127)
}

fn step(wave64: bool, held: Held, inst: &Inst) -> Held {
    let mut now = held;
    let mut dst: Option<u8> = None;
    for &(reg, _) in &inst.writes {
        if let Reg::S(code) = reg {
            now &= !bit(code);
            // A write of a pair's high half also ends what is known of the pair.
            if wave64 && code > 0 {
                now &= !bit(code - 1);
            }
            dst = Some(dst.map_or(code, |d| d.min(code)));
        }
    }
    let Some(dst) = dst else { return now };
    let any = |exec: bool| {
        inst.reads[..inst.src_reads]
            .iter()
            .any(|&(r, _)| matches!(r, Reg::S(c) if (exec || c != EXEC) && held & bit(c) != 0))
    };
    let name = inst.name();
    let lane = if wave64 { "_b64" } else { "_b32" };
    let Some(op) = name.strip_suffix(lane) else { return now };
    let exec_held = held & bit(EXEC) != 0;
    match op {
        "s_mov" | "s_or" if any(true) => now | bit(dst),
        // The destination takes the old EXEC, EXEC the result.
        "s_and_saveexec" | "s_andn1_saveexec" | "s_andn2_saveexec" | "s_xor_saveexec" if exec_held => now | bit(dst),
        "s_or_saveexec" => {
            let exec = if exec_held || any(false) { bit(EXEC) } else { 0 };
            now | exec | if exec_held { bit(dst) } else { 0 }
        }
        _ => now,
    }
}

/// The `v_readfirstlane_b32` instructions, by block and index, reached only with EXEC not
/// zero.
pub(super) fn held(p: &Program) -> HashSet<(usize, usize)> {
    let edge = |held_in: Held, q: usize, s: usize| {
        let block = &p.blocks[q];
        let held = block.insts.iter().fold(held_in, |h, i| step(p.wave64, h, i));
        let (Exit::Branch { taken, not_taken }, Some(branch)) = (block.exit, block.insts.last()) else { return held };
        if taken == not_taken {
            return held;
        }
        // SCC of an operation that writes EXEC says whether it left a lane.
        let from_exec = || {
            let scc = branch.read(Reg::Scc)?;
            let at = block.insts.iter().position(|i| i.write(Reg::Scc) == Some(scc))?;
            let set = &block.insts[at];
            // (wave64: a later write of either dword may have emptied it)
            let exec = |i: &Inst| i.write(Reg::S(EXEC)).is_some() || p.wave64 && i.write(Reg::S(EXEC + 1)).is_some();
            let later = block.insts[at + 1..].iter().any(exec);
            (exec(set) && !later).then_some(())
        };
        let some_lane = match branch.name() {
            "s_cbranch_execz" => s == not_taken,
            "s_cbranch_execnz" => s == taken,
            "s_cbranch_scc1" => s == taken && from_exec().is_some(),
            "s_cbranch_scc0" => s == not_taken && from_exec().is_some(),
            _ => false,
        };
        if some_lane { held | bit(EXEC) } else { held }
    };
    let order = ir::reverse_postorder(&p.blocks);
    // Everything, until a way in says less; the entry knows EXEC alone.
    let mut start = vec![Held::MAX; p.blocks.len()];
    start[0] = bit(EXEC);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let now = p.blocks[b].preds.iter().fold(Held::MAX, |a, &q| a & edge(start[q], q, b));
            changed |= now != start[b];
            start[b] = now;
        }
    }
    let mut at = HashSet::new();
    for &b in &order {
        let mut held = start[b];
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if held & bit(EXEC) != 0 && inst.name() == "v_readfirstlane_b32" {
                at.insert((b, i));
            }
            held = step(p.wave64, held, inst);
        }
    }
    at
}
