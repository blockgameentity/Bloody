//! Inline intra-block CSE key & candidate filter for [`super::passes`].

use crate::ops::Op;

use super::Meta;
use super::info::{Inst, OpInfo};

/// Inline CSE key avoiding a heap `Vec<u32>` allocation for typical 3-7 word instructions.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) enum CseKey {
    Inline { len: u8, words: [u32; 7] },
    Heap(Box<[u32]>),
}

impl CseKey {
    #[inline]
    pub(super) fn from_parts(op: u32, ty: u32, exact: u32, args: &[u32]) -> Self {
        let len = 3 + args.len();
        if len <= 7 {
            let mut words = [0u32; 7];
            words[0] = op;
            words[1] = ty;
            words[2] = exact;
            words[3..len].copy_from_slice(args);
            Self::Inline { len: len as u8, words }
        } else {
            let mut v = Vec::with_capacity(len);
            v.push(op);
            v.push(ty);
            v.push(exact);
            v.extend_from_slice(args);
            Self::Heap(v.into_boxed_slice())
        }
    }
}

/// Whether `inst` is a pure value whose twin in the same block can stand in
/// for it (`pass_forward_and_fold`'s intra-block CSE). Loads, pointers, phis,
/// derivatives (which depend on the neighbouring invocations) and the
/// instructions the pass already forwards by their own rules are left out.
pub(super) fn cse_candidate(meta: &Meta, inst: Inst, info: OpInfo, buf: &[u32]) -> bool {
    let op = u32::from(inst.op);
    info.has_res_ty_and_id
        && inst.words >= 4
        && op != Op::Load as u32
        && op != Op::Variable as u32
        && op != Op::Phi as u32
        && op != Op::AccessChain as u32
        && op != Op::InBoundsAccessChain as u32
        && op != Op::UntypedAccessChainKHR as u32
        && op != Op::Bitcast as u32
        && op != Op::CopyObject as u32
        && !(Op::DPdx as u32..=Op::FwidthCoarse as u32).contains(&op)
        && meta.is_pure_inst(inst, info, buf)
}
