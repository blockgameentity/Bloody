//! Guarded `PhysicalStorageBuffer` diamond matcher for [`super::mem`].

use victory_spirv::det::HashMap;

use super::super::ir::{
    Cfg, FnBlock, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONVERT_UTOPTR, OP_LOAD, OP_PHI,
    OP_SELECTION_MERGE, SC_PSB, inst_op,
};

#[derive(Clone, Hash, PartialEq, Eq)]
pub(super) struct GuardedPsbKey {
    cond: u32,
    ty: u32,
    addr_or_ptr: u32,
    is_utoptr: bool,
    flags: Vec<u32>,
    default_val: u32,
}

#[derive(Clone, Copy)]
pub(super) struct GuardedMatch {
    pub(super) phi_res: u32,
    pub(super) phi_ty: u32,
    pub(super) arm_idx: usize,
    pub(super) merge_idx: usize,
}

pub(super) fn match_guarded_psb(
    blocks: &[FnBlock],
    cfg: &Cfg,
    h_idx: usize,
    utoptr_addr: &HashMap<u32, u32>,
    ptr_sc: &HashMap<u32, (u32, u32)>,
    type_of: &HashMap<u32, u32>,
) -> Option<(GuardedPsbKey, GuardedMatch)> {
    let hb = &blocks[h_idx];
    if hb.insts.len() < 2 {
        return None;
    }
    let sm = &hb.insts[hb.insts.len() - 2];
    let bc = &hb.insts[hb.insts.len() - 1];
    if inst_op(sm) != OP_SELECTION_MERGE || inst_op(bc) != OP_BRANCH_CONDITIONAL || bc.len() < 4 {
        return None;
    }
    let merge_lbl = sm[1];
    let cond = bc[1];
    let t_lbl = bc[2];
    let f_lbl = bc[3];
    // Require exact shape: `if (cond) { arm } else { merge }`.
    if f_lbl != merge_lbl || t_lbl == merge_lbl {
        return None;
    }
    let &arm_idx = cfg.lbl_idx.get(&t_lbl)?;
    let &merge_idx = cfg.lbl_idx.get(&merge_lbl)?;
    if cfg.preds[arm_idx].len() != 1 || cfg.preds[arm_idx][0] != h_idx {
        return None;
    }
    if cfg.preds[merge_idx].len() != 2 {
        return None;
    }
    let ab = &blocks[arm_idx];
    // Arm must contain only (optional OpConvertUToPtr +) one PSB OpLoad + OpBranch merge.
    let (load_ins, is_utoptr, addr_or_ptr) = match ab.insts.len() {
        2 => {
            let ld = &ab.insts[0];
            let br = &ab.insts[1];
            if inst_op(ld) != OP_LOAD || inst_op(br) != OP_BRANCH || br[1] != merge_lbl {
                return None;
            }
            if let Some(&addr) = utoptr_addr.get(&ld[3]) {
                (ld, true, addr)
            } else {
                let pty = type_of.get(&ld[3]).copied()?;
                if ptr_sc.get(&pty).map(|x| x.0) != Some(SC_PSB) {
                    return None;
                }
                (ld, false, ld[3])
            }
        }
        3 => {
            let cv = &ab.insts[0];
            let ld = &ab.insts[1];
            let br = &ab.insts[2];
            if inst_op(cv) != OP_CONVERT_UTOPTR
                || cv.len() != 4
                || inst_op(ld) != OP_LOAD
                || ld.len() < 4
                || ld[3] != cv[2]
                || inst_op(br) != OP_BRANCH
                || br[1] != merge_lbl
            {
                return None;
            }
            let pty = cv[1];
            if ptr_sc.get(&pty).map(|x| x.0) != Some(SC_PSB) {
                return None;
            }
            (ld, true, cv[3])
        }
        _ => return None,
    };
    // Reject volatile loads (bit 0 of memory operand mask).
    if load_ins.get(4).is_some_and(|&f| (f & 1) != 0) {
        return None;
    }
    let mb = &blocks[merge_idx];
    // Merge block must have exactly one OpPhi consuming `load_ins[2]` from `t_lbl`.
    let mut phi_count = 0usize;
    let mut matched_phi: Option<(u32, u32, u32)> = None;
    for ins in &mb.insts {
        if inst_op(ins) != OP_PHI {
            break;
        }
        phi_count += 1;
        if ins.len() != 7 {
            return None;
        }
        let (v0, l0, v1, l1) = (ins[3], ins[4], ins[5], ins[6]);
        let def = if l0 == t_lbl && v0 == load_ins[2] && l1 == hb.label {
            Some(v1)
        } else if l1 == t_lbl && v1 == load_ins[2] && l0 == hb.label {
            Some(v0)
        } else {
            None
        };
        if let Some(dv) = def {
            matched_phi = Some((ins[1], ins[2], dv));
        }
    }
    if phi_count != 1 {
        return None;
    }
    let (phi_ty, phi_res, default_val) = matched_phi?;
    if phi_ty != load_ins[1] {
        return None;
    }
    Some((
        GuardedPsbKey {
            cond,
            ty: load_ins[1],
            addr_or_ptr,
            is_utoptr,
            flags: load_ins[4..].to_vec(),
            default_val,
        },
        GuardedMatch { phi_res, phi_ty, arm_idx, merge_idx },
    ))
}

