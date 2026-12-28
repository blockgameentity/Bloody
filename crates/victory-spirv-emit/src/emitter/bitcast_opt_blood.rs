//! Flat CSR + zero-trap Blood backend for [`super::bitcast_opt`] (W3-08).
//!
//! Replaces `index_fn`'s per-round `HashMap`s + `Vec<usize>` use lists and
//! `sweep_dead_bitcasts`'s `HashMap` with reusable flat buffers driven by
//! `victory_blood::spirv_opt_v4::{bc_build_csr, bc_sweep_dead}`.
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V4=0|off|false` to restore the original Rust path.
//! Does not change any SPIR-V word (not in the translation cache key).

use std::collections::HashSet;

use victory_blood::spirv_opt_v4::{self, BcCsrScratch};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_spv::rewrite_values;

const NONE_U32: u32 = u32::MAX;
const MAX_DENSE_ID: usize = 8_000_000;
const OP_LABEL: u32 = Op::Label as u32;
const OP_BITCAST: u32 = Op::Bitcast as u32;

/// Zero-allocation value-use visitor (stack buffer for <=32 operands).
#[inline]
pub(super) fn visit_uses_fast(op: u32, ops: &[u32], mut f: impl FnMut(u32)) -> bool {
    if ops.len() <= 32 {
        let mut buf = [0u32; 32];
        buf[..ops.len()].copy_from_slice(ops);
        rewrite_values(op, &mut buf[..ops.len()], |id| {
            f(id);
            id
        })
    } else {
        let mut buf = ops.to_vec();
        rewrite_values(op, &mut buf, |id| {
            f(id);
            id
        })
    }
}

/// Reusable workspace for one function in `bitcast_opt::opt_fn`.
pub(super) struct BcWorkspace {
    id_len: usize,
    pub(super) csr: BcCsrScratch,
    pub(super) nb: usize,
    inst_dead: Vec<u8>,
    inst_op: Vec<u32>,
    inst_def_id: Vec<u32>,
    inst_res_ty: Vec<u32>,
    inst_label_id: Vec<u32>,
    inst_bc_res: Vec<u32>,
    inst_use_off: Vec<u32>,
    inst_use_ids: Vec<u32>,
    decorated: Vec<u8>,
}

impl BcWorkspace {
    pub(super) fn new(bound: u32, decorated_set: &HashSet<u32>) -> Option<Self> {
        if !super::lca_load_hoist_blood::enabled() {
            return None;
        }
        let id_len = bound as usize;
        if id_len == 0 || id_len > MAX_DENSE_ID {
            return None;
        }
        let mut decorated = vec![0u8; id_len];
        for &id in decorated_set {
            if (id as usize) < id_len {
                decorated[id as usize] = 1;
            }
        }
        Some(Self {
            id_len,
            csr: BcCsrScratch::default(),
            nb: 0,
            inst_dead: Vec::new(),
            inst_op: Vec::new(),
            inst_def_id: Vec::new(),
            inst_res_ty: Vec::new(),
            inst_label_id: Vec::new(),
            inst_bc_res: Vec::new(),
            inst_use_off: Vec::new(),
            inst_use_ids: Vec::new(),
            decorated,
        })
    }

    #[inline]
    #[allow(dead_code)] pub(super) fn is_decorated(&self, id: u32) -> bool {
        self.decorated.get(id as usize).copied().unwrap_or(0) != 0
    }

    /// Re-packs instruction metadata (zero per-instruction heap allocs) and calls
    /// Blood `v4_bc_build_csr`.
    pub(super) fn rebuild<'a>(
        &mut self,
        bound: u32,
        ops: impl ExactSizeIterator<Item = (u32, &'a [u32])>,
        dead: &[bool],
    ) -> bool {
        if bound as usize > self.id_len {
            if bound as usize > MAX_DENSE_ID {
                return false;
            }
            self.id_len = bound as usize;
            self.decorated.resize(self.id_len, 0);
        }
        let ni = ops.len();
        self.inst_dead.clear();
        self.inst_op.clear();
        self.inst_def_id.clear();
        self.inst_res_ty.clear();
        self.inst_label_id.clear();
        self.inst_bc_res.clear();
        self.inst_use_off.clear();
        self.inst_use_ids.clear();

        self.inst_dead.reserve(ni);
        self.inst_op.reserve(ni);
        self.inst_def_id.reserve(ni);
        self.inst_res_ty.reserve(ni);
        self.inst_label_id.reserve(ni);
        self.inst_bc_res.reserve(ni);
        self.inst_use_off.reserve(ni + 1);
        self.inst_use_ids.reserve(ni * 2);

        for (idx, (op, o)) in ops.enumerate() {
            let is_dead = dead[idx];
            self.inst_dead.push(u8::from(is_dead));
            self.inst_op.push(op);
            self.inst_use_off.push(self.inst_use_ids.len() as u32);
            if is_dead {
                self.inst_def_id.push(NONE_U32);
                self.inst_res_ty.push(0);
                self.inst_label_id.push(NONE_U32);
                self.inst_bc_res.push(NONE_U32);
                continue;
            }
            let lbl = if op == OP_LABEL { o.first().copied().unwrap_or(NONE_U32) } else { NONE_U32 };
            self.inst_label_id.push(lbl);
            let mut def_id = NONE_U32;
            let mut res_ty = 0u32;
            if let Some(Some(di)) = defined_id_index(op as u16)
                && let Some(&id) = o.get(di)
            {
                def_id = id;
                if di == 1 && !o.is_empty() {
                    res_ty = o[0];
                }
            }
            self.inst_def_id.push(def_id);
            self.inst_res_ty.push(res_ty);
            let bc_res = if op == OP_BITCAST && o.len() == 3 { o[1] } else { NONE_U32 };
            self.inst_bc_res.push(bc_res);
            if !visit_uses_fast(op, o, |id| self.inst_use_ids.push(id)) {
                return false;
            }
        }
        self.inst_use_off.push(self.inst_use_ids.len() as u32);
        let Some((nb, _total_dedup)) = spirv_opt_v4::bc_build_csr(
            ni,
            self.id_len,
            &self.inst_dead,
            &self.inst_op,
            &self.inst_def_id,
            &self.inst_res_ty,
            &self.inst_label_id,
            &self.inst_use_off,
            &self.inst_use_ids,
            &mut self.csr,
        ) else {
            return false;
        };
        self.nb = nb;
        true
    }

    /// Runs zero-alloc fixpoint dead-`OpBitcast` sweep in Blood over the current CSR `use_count`.
    /// Writes newly dead flags back into `dead[]`.
    pub(super) fn sweep_dead(&mut self, dead: &mut [bool]) -> Option<usize> {
        let ni = dead.len();
        let dropped = spirv_opt_v4::bc_sweep_dead(
            ni,
            self.id_len,
            &self.inst_op,
            &self.inst_bc_res,
            &self.inst_use_off,
            &self.inst_use_ids,
            &self.decorated,
            &mut self.inst_dead,
            &mut self.csr.use_count,
        )?;
        if dropped > 0 {
            for (i, d) in dead.iter_mut().enumerate() {
                if self.inst_dead[i] != 0 {
                    *d = true;
                }
            }
        }
        Some(dropped)
    }

    #[inline]
    pub(super) fn def_idx(&self, id: u32) -> Option<usize> {
        let v = *self.csr.def_idx.get(id as usize)?;
        (v != NONE_U32).then_some(v as usize)
    }

    #[inline]
    pub(super) fn res_ty(&self, id: u32) -> Option<u32> {
        let v = *self.csr.res_ty.get(id as usize)?;
        (v != 0).then_some(v)
    }

    #[inline]
    pub(super) fn use_count(&self, id: u32) -> usize {
        self.csr.use_count.get(id as usize).copied().unwrap_or(0) as usize
    }

    #[inline]
    pub(super) fn uses(&self, id: u32) -> Option<&[u32]> {
        let idu = id as usize;
        if idu >= self.id_len {
            return None;
        }
        let s = self.csr.use_off[idu] as usize;
        let e = self.csr.use_off[idu + 1] as usize;
        (s < e).then_some(&self.csr.use_inst[s..e])
    }

    #[inline]
    pub(super) fn inst_blk(&self, idx: usize) -> usize {
        let v = self.csr.inst_blk[idx];
        if v == NONE_U32 { usize::MAX } else { v as usize }
    }

    #[inline]
    pub(super) fn first_block(&self) -> Option<(usize, usize)> {
        (self.nb > 0).then_some((self.csr.blk_start[0] as usize, self.csr.blk_end[0] as usize))
    }

    #[inline]
    pub(super) fn block(&self, bi: usize) -> (usize, usize) {
        (self.csr.blk_start[bi] as usize, self.csr.blk_end[bi] as usize)
    }

    #[inline]
    pub(super) fn label_to_blk(&self, lbl: u32) -> Option<usize> {
        let v = *self.csr.label_to_blk.get(lbl as usize)?;
        (v != NONE_U32).then_some(v as usize)
    }
}
