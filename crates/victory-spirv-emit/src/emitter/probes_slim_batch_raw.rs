//! Fuses the `raw` arm of batched `typed_st_splat` runs when every store
//! shares the same `(base, stride_ge_16, lim15, lim0, lim4, lim8, lim12)` for
//! `VICTORY_PROBES_SLIM=1`.
//!
//! Turns `k` duplicated `if (stride >= 16) { v4uint } else { 4x uint }` diamonds
//! (`6` in `eed314cee7b7ecba` and `80229e66e8afc02b`) into ONE `if (stride >= 16)`
//! dispatch with `k` straight-line bounds-checked stores per arm.

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;

use super::super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SELECTION_MERGE, encode,
};
use super::super::ir::{Block, OP_CONVERT_U_TO_PTR, OP_STORE};

pub(super) struct RawSplatArm {
    pub(super) stride_ge_16: u32,
    pub(super) base: u32,
    pub(super) off: u32,
    pub(super) val: u32,
    pub(super) v4_ty: u32,
    pub(super) ptr_v4_ty: u32,
    pub(super) ptr_u32_ty: u32,
    pub(super) lim15: u32,
    pub(super) lims: [u32; 4],
    pub(super) offs_delta: [u32; 4],
}

/// Matches a raw splat store diamond by following labels (tolerates any block count
/// ordering: 13 or 14 blocks depending on whether the merge block is included).
pub(super) fn match_raw_splat_arm(
    old_blocks: &[Block],
    else_blocks: &[usize],
    base: u32,
    off: u32,
    val: u32,
) -> Option<RawSplatArm> {
    if else_blocks.len() != 14 && else_blocks.len() != 13 {
        return None;
    }
    let by_lbl: HashMap<u32, &Block> =
        else_blocks.iter().map(|&i| (old_blocks[i].label, &old_blocks[i])).collect();
    let head = &old_blocks[else_blocks[0]];
    let hn = head.insts.len();
    if hn < 2 {
        return None;
    }
    let (h_sm, h_bc) = (&head.insts[hn - 2], &head.insts[hn - 1]);
    if (h_sm[0] & 0xFFFF) != OP_SELECTION_MERGE
        || (h_bc[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
        || h_bc.len() < 4
    {
        return None;
    }
    let stride_ge_16 = h_bc[1];
    let outer_m_lbl = h_sm[1];
    let v4_hdr = *by_lbl.get(&h_bc[2])?;
    if v4_hdr.insts.len() < 3 {
        return None;
    }
    let v4_bc = v4_hdr.insts.last()?;
    if (v4_bc[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL || v4_bc.len() < 4 {
        return None;
    }
    let v4_cmp = &v4_hdr.insts[v4_hdr.insts.len() - 3];
    if (v4_cmp[0] & 0xFFFF) != Op::ULessThan as u32
        || v4_cmp.len() != 5
        || v4_cmp[2] != v4_bc[1]
        || v4_cmp[3] != off
    {
        return None;
    }
    let lim15 = v4_cmp[4];
    let v4_st = *by_lbl.get(&v4_bc[2])?;
    let v4_m = *by_lbl.get(&v4_bc[3])?;
    if v4_st.insts.len() != 4 || v4_m.insts.len() != 1 || v4_m.insts[0][1] != outer_m_lbl {
        return None;
    }
    let (cc, c2p, st, br) = (&v4_st.insts[0], &v4_st.insts[1], &v4_st.insts[2], &v4_st.insts[3]);
    if (cc[0] & 0xFFFF) != Op::CompositeConstruct as u32
        || cc.len() != 7
        || cc[3] != val
        || cc[4] != val
        || cc[5] != val
        || cc[6] != val
        || (c2p[0] & 0xFFFF) != OP_CONVERT_U_TO_PTR
        || (st[0] & 0xFFFF) != OP_STORE
        || st[1] != c2p[2]
        || st[2] != cc[2]
        || st[3..] != [2, 4]
        || (br[0] & 0xFFFF) != OP_BRANCH
        || br[1] != v4_m.label
    {
        return None;
    }
    let v4_ty = cc[1];
    let ptr_v4_ty = c2p[1];

    // Walk the 4 sequential scalar store diamonds starting at `h_bc[3]`.
    let mut lims = [0u32; 4];
    let mut offs_delta = [0u32; 4];
    let mut ptr_u32_ty = 0u32;
    let mut cur_lbl = h_bc[3];
    for j in 0..4 {
        let sh = *by_lbl.get(&cur_lbl)?;
        if sh.insts.len() < 3 {
            return None;
        }
        let sbc = sh.insts.last()?;
        let scmp = &sh.insts[sh.insts.len() - 3];
        if (sbc[0] & 0xFFFF) != OP_BRANCH_CONDITIONAL
            || sbc.len() < 4
            || (scmp[0] & 0xFFFF) != Op::ULessThan as u32
            || scmp.len() != 5
            || scmp[2] != sbc[1]
        {
            return None;
        }
        let ss = *by_lbl.get(&sbc[2])?;
        let next_lbl = sbc[3];
        lims[j] = scmp[4];
        if j == 0 {
            if scmp[3] != off || ss.insts.len() != 3 {
                return None;
            }
        } else {
            let add_id = scmp[3];
            let add_inst = sh.insts.iter().find(|i| {
                (i[0] & 0xFFFF) == Op::IAdd as u32 && i.len() == 5 && i[2] == add_id && i[3] == off
            })?;
            offs_delta[j] = add_inst[4];
            if ss.insts.len() != 6 {
                return None;
            }
        }
        let sn = ss.insts.len();
        let (sc2p, sst, sbr) = (&ss.insts[sn - 3], &ss.insts[sn - 2], &ss.insts[sn - 1]);
        if (sc2p[0] & 0xFFFF) != OP_CONVERT_U_TO_PTR
            || (sst[0] & 0xFFFF) != OP_STORE
            || sst[1] != sc2p[2]
            || sst[2] != val
            || sst[3..] != [2, 4]
            || (sbr[0] & 0xFFFF) != OP_BRANCH
            || sbr[1] != next_lbl
        {
            return None;
        }
        if j == 0 {
            ptr_u32_ty = sc2p[1];
        } else if sc2p[1] != ptr_u32_ty {
            return None;
        }
        cur_lbl = next_lbl;
    }
    let sc_exit = *by_lbl.get(&cur_lbl)?;
    if sc_exit.insts.len() != 1
        || (sc_exit.insts[0][0] & 0xFFFF) != OP_BRANCH
        || sc_exit.insts[0][1] != outer_m_lbl
    {
        return None;
    }
    Some(RawSplatArm {
        stride_ge_16,
        base,
        off,
        val,
        v4_ty,
        ptr_v4_ty,
        ptr_u32_ty,
        lim15,
        lims,
        offs_delta,
    })
}

pub(super) struct S4Helper {
    pub(super) fn_id: u32,
    pub(super) fn_ty_id: u32,
    pub(super) void_ty: u32,
    pub(super) ptr_u32_ty: u32,
    pub(super) deltas: [u32; 4],
}

impl S4Helper {
    pub(super) fn build_fn(
        &self,
        bool_ty: u32,
        u32_ty: u32,
        u64_ty: u32,
        c_not3: u32,
        fresh: &mut dyn FnMut() -> u32,
    ) -> Vec<Vec<u32>> {
        let (p_base, p_off, p_l0, p_l1, p_l2, p_l3, p_val) =
            (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
        let lims = [p_l0, p_l1, p_l2, p_l3];
        let mut lines = vec![
            encode(Op::Function as u32, &[self.void_ty, self.fn_id, 0, self.fn_ty_id]),
            encode(Op::FunctionParameter as u32, &[u64_ty, p_base]),
            encode(Op::FunctionParameter as u32, &[u32_ty, p_off]),
            encode(Op::FunctionParameter as u32, &[u32_ty, p_l0]),
            encode(Op::FunctionParameter as u32, &[u32_ty, p_l1]),
            encode(Op::FunctionParameter as u32, &[u32_ty, p_l2]),
            encode(Op::FunctionParameter as u32, &[u32_ty, p_l3]),
            encode(Op::FunctionParameter as u32, &[u32_ty, p_val]),
        ];
        let mut cur_lbl = fresh();
        for j in 0..4 {
            let st_lbl = fresh();
            let next_lbl = fresh();
            lines.push(encode(Op::Label as u32, &[cur_lbl]));
            let off_j = if j == 0 {
                p_off
            } else {
                let id = fresh();
                lines.push(encode(Op::IAdd as u32, &[u32_ty, id, p_off, self.deltas[j]]));
                id
            };
            let (cmp, al_off, o64, addr, ptr) = (fresh(), fresh(), fresh(), fresh(), fresh());
            lines.push(encode(Op::ULessThan as u32, &[bool_ty, cmp, off_j, lims[j]]));
            lines.push(encode(OP_SELECTION_MERGE, &[next_lbl, 0]));
            lines.push(encode(OP_BRANCH_CONDITIONAL, &[cmp, st_lbl, next_lbl]));
            lines.push(encode(Op::Label as u32, &[st_lbl]));
            lines.push(encode(Op::BitwiseAnd as u32, &[u32_ty, al_off, off_j, c_not3]));
            lines.push(encode(Op::UConvert as u32, &[u64_ty, o64, al_off]));
            lines.push(encode(Op::IAdd as u32, &[u64_ty, addr, p_base, o64]));
            lines.push(encode(OP_CONVERT_U_TO_PTR, &[self.ptr_u32_ty, ptr, addr]));
            lines.push(encode(OP_STORE, &[ptr, p_val, 2, 4]));
            lines.push(encode(OP_BRANCH, &[next_lbl]));
            cur_lbl = next_lbl;
        }
        lines.push(encode(Op::Label as u32, &[cur_lbl]));
        lines.push(encode(Op::Return as u32, &[]));
        lines.push(encode(Op::FunctionEnd as u32, &[]));
        lines
    }
}

/// Inserts `raw_st_s4` helper function definition and name into finished module bytes.
pub(super) fn append_s4_helper(
    bytes: Vec<u8>,
    helper: &S4Helper,
    bool_ty: u32,
    u32_ty: u32,
    u64_ty: u32,
    c_not3: u32,
) -> Vec<u8> {
    use super::super::super::guard_spv::{find_functions, to_bytes, to_words};
    let Some((w, insts)) = to_words(&bytes) else { return bytes };
    let mut bound = w[3];
    let mut fresh = || {
        let id = bound;
        bound += 1;
        id
    };
    let fn_lines = helper.build_fn(bool_ty, u32_ty, u64_ty, c_not3, &mut fresh);
    let ty_line = encode(
        Op::TypeFunction as u32,
        &[helper.fn_ty_id, helper.void_ty, u64_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty],
    );
    let mut name_b = b"raw_st_s4\0".to_vec();
    while name_b.len() % 4 != 0 {
        name_b.push(0);
    }
    let mut name_ops = vec![helper.fn_id];
    for &c in name_b.as_chunks::<4>().0 {
        name_ops.push(u32::from_le_bytes(c));
    }
    let name_line = encode(Op::Name as u32, &name_ops);
    let fn_spans = find_functions(&insts);
    let Some(&(_, last_fe)) = fn_spans.last() else { return bytes };
    let first_fn = fn_spans[0].0;
    let mut out = Vec::with_capacity(w.len() + fn_lines.len() * 5 + 16);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    let mut ins_name = false;
    let mut ins_ty = false;
    for (idx, &inst) in insts.iter().enumerate() {
        if !ins_ty && idx == first_fn {
            out.extend_from_slice(&ty_line);
            ins_ty = true;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        if !ins_name && inst.op == Op::Name as u32 {
            out.extend_from_slice(&name_line);
            ins_name = true;
        }
        if idx == last_fe {
            for line in &fn_lines {
                out.extend_from_slice(line);
            }
        }
    }
    to_bytes(&out)
}

/// Emits one fused `if (stride_ge_16)` branching to `k` straight-line `v4uint`
/// stores or `k` scalar 4-dword chains sharing `lim15` / `lims`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_fused_raw(
    out: &mut Vec<Block>,
    entry_lbl: u32,
    exit_lbl: u32,
    old_blocks: &[Block],
    else_lists: &[&[usize]],
    bases: &[u32],
    offs: &[u32],
    vals: &[u32],
    void_ty: u32,
    bool_ty: u32,
    u32_ty: u32,
    u64_ty: u32,
    c_not3: u32,
    s4_helper: &mut Option<S4Helper>,
    fresh: &mut dyn FnMut() -> u32,
) -> bool {
    if else_lists.len() < 2 {
        return false;
    }
    let mut arms = Vec::with_capacity(else_lists.len());
    for i in 0..else_lists.len() {
        let Some(arm) = match_raw_splat_arm(old_blocks, else_lists[i], bases[i], offs[i], vals[i])
        else {
            return false;
        };
        arms.push(arm);
    }
    let s16 = arms[0].stride_ge_16;
    let base = arms[0].base;
    let lim15 = arms[0].lim15;
    let lims = arms[0].lims;
    let deltas = arms[0].offs_delta;
    if arms.iter().any(|a| {
        a.stride_ge_16 != s16
            || a.base != base
            || a.lim15 != lim15
            || a.lims != lims
            || a.offs_delta != deltas
    }) {
        return false;
    }
    let (v4_ty, ptr_v4_ty, ptr_u32_ty) = (arms[0].v4_ty, arms[0].ptr_v4_ty, arms[0].ptr_u32_ty);

    let lbl_v4 = fresh();
    let lbl_sc = fresh();
    let raw_merge_lbl = fresh();
    out.push(Block {
        label: entry_lbl,
        insts: vec![
            encode(OP_SELECTION_MERGE, &[raw_merge_lbl, 0]),
            encode(OP_BRANCH_CONDITIONAL, &[s16, lbl_v4, lbl_sc]),
        ],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });

    // `stride >= 16` arm: `k` straight-line bounds-checked `v4uint` stores!
    let mut cur_lbl = lbl_v4;
    for a in &arms {
        let st_lbl = fresh();
        let next_lbl = fresh();
        let (cmp, al_off, o64, addr, cc, ptr) =
            (fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
        out.push(Block {
            label: cur_lbl,
            insts: vec![
                encode(Op::ULessThan as u32, &[bool_ty, cmp, a.off, lim15]),
                encode(OP_SELECTION_MERGE, &[next_lbl, 0]),
                encode(OP_BRANCH_CONDITIONAL, &[cmp, st_lbl, next_lbl]),
            ],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        out.push(Block {
            label: st_lbl,
            insts: vec![
                encode(Op::BitwiseAnd as u32, &[u32_ty, al_off, a.off, c_not3]),
                encode(Op::UConvert as u32, &[u64_ty, o64, al_off]),
                encode(Op::IAdd as u32, &[u64_ty, addr, base, o64]),
                encode(Op::CompositeConstruct as u32, &[v4_ty, cc, a.val, a.val, a.val, a.val]),
                encode(OP_CONVERT_U_TO_PTR, &[ptr_v4_ty, ptr, addr]),
                encode(OP_STORE, &[ptr, cc, 2, 4]),
                encode(OP_BRANCH, &[next_lbl]),
            ],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        cur_lbl = next_lbl;
    }
    out.push(Block {
        label: cur_lbl,
        insts: vec![encode(OP_BRANCH, &[raw_merge_lbl])],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });

    // `stride < 16` arm: outline into shared `raw_st_s4` helper when `arms.len() >= 3`.
    if arms.len() >= 3
        && let Some(h) = match s4_helper {
            Some(h) if h.ptr_u32_ty == ptr_u32_ty && h.deltas == deltas => Some(h.fn_id),
            None => {
                let fn_id = fresh();
                let fn_ty_id = fresh();
                *s4_helper = Some(S4Helper { fn_id, fn_ty_id, void_ty, ptr_u32_ty, deltas });
                Some(fn_id)
            }
            _ => None,
        }
    {
        let mut call_insts = Vec::with_capacity(arms.len() + 1);
        for a in &arms {
            call_insts.push(encode(
                Op::FunctionCall as u32,
                &[void_ty, fresh(), h, base, a.off, lims[0], lims[1], lims[2], lims[3], a.val],
            ));
        }
        call_insts.push(encode(OP_BRANCH, &[raw_merge_lbl]));
        out.push(Block {
            label: lbl_sc,
            insts: call_insts,
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        out.push(Block {
            label: raw_merge_lbl,
            insts: vec![encode(OP_BRANCH, &[exit_lbl])],
            succs: Vec::new(),
            preds: Vec::new(),
            merge: None,
        });
        return true;
    }

    // `stride < 16` arm: `k` x 4 scalar stores sharing `lims`!
    let mut cur_sc = lbl_sc;
    for a in &arms {
        for j in 0..4 {
            let st_lbl = fresh();
            let next_lbl = fresh();
            let mut hdr_insts = Vec::with_capacity(4);
            let off_j = if j == 0 {
                a.off
            } else {
                let id = fresh();
                hdr_insts.push(encode(Op::IAdd as u32, &[u32_ty, id, a.off, deltas[j]]));
                id
            };
            let (cmp, al_off, o64, addr, ptr) = (fresh(), fresh(), fresh(), fresh(), fresh());
            hdr_insts.push(encode(Op::ULessThan as u32, &[bool_ty, cmp, off_j, lims[j]]));
            hdr_insts.push(encode(OP_SELECTION_MERGE, &[next_lbl, 0]));
            hdr_insts.push(encode(OP_BRANCH_CONDITIONAL, &[cmp, st_lbl, next_lbl]));
            out.push(Block {
                label: cur_sc,
                insts: hdr_insts,
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
            out.push(Block {
                label: st_lbl,
                insts: vec![
                    encode(Op::BitwiseAnd as u32, &[u32_ty, al_off, off_j, c_not3]),
                    encode(Op::UConvert as u32, &[u64_ty, o64, al_off]),
                    encode(Op::IAdd as u32, &[u64_ty, addr, base, o64]),
                    encode(OP_CONVERT_U_TO_PTR, &[ptr_u32_ty, ptr, addr]),
                    encode(OP_STORE, &[ptr, a.val, 2, 4]),
                    encode(OP_BRANCH, &[next_lbl]),
                ],
                succs: Vec::new(),
                preds: Vec::new(),
                merge: None,
            });
            cur_sc = next_lbl;
        }
    }
    out.push(Block {
        label: cur_sc,
        insts: vec![encode(OP_BRANCH, &[raw_merge_lbl])],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });
    out.push(Block {
        label: raw_merge_lbl,
        insts: vec![encode(OP_BRANCH, &[exit_lbl])],
        succs: Vec::new(),
        preds: Vec::new(),
        merge: None,
    });
    true
}
