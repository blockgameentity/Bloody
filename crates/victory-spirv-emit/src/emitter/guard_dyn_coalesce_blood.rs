//! Zero-trap AVX2 Blood backend for [`super::guard_dyn_coalesce`] (W6-16).
//!
//! Default ON; set `VICTORY_BLOOD_SPIRV_OPT_V6=0|off|false` to restore the original Rust path.
//! Produces byte-for-byte identical SPIR-V (not in the translation cache key).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::LazyLock;

use victory_blood::spirv_opt_v6::{self, DynCoalesceScratch, LOAD_STRIDE, NONE_U32};
use victory_spirv::enums::memory_access;
use victory_spirv::opt::defined_id_index;

use super::guard_dyn_match::{
    OP_BITCAST, OP_BITWISE_AND, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR,
    OP_IADD, OP_LOAD, OP_PHI, OP_UCONVERT, is_hoistable_sep,
};
use super::guard_spv::{
    GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_EXT_INST,
    OP_ISUB, OP_LABEL, OP_SELECT, OP_SELECTION_MERGE, OP_UGT_EQ, OP_ULT, rewrite_values,
    signed_bounds, to_bytes,
};

static V6_ON: LazyLock<bool> = LazyLock::new(|| {
    super::switch::default_on("VICTORY_BLOOD_SPIRV_OPT_V6") && spirv_opt_v6::supported()
});

static OP_CLASS: LazyLock<Box<[u8; 65536]>> = LazyLock::new(|| {
    let mut t = Box::new([0u8; 65536]);
    for (op, slot) in t.iter_mut().enumerate() {
        let mut c = if is_hoistable_sep(op as u32) { 8u8 } else { 0u8 };
        match defined_id_index(op as u16) {
            Some(Some(0)) => c |= 3,
            Some(Some(1)) => c |= 5,
            Some(_) => c |= 1,
            None => {}
        }
        *slot = c;
    }
    t
});

thread_local! {
    static V6_SCRATCH: RefCell<DynCoalesceScratch> = RefCell::new(DynCoalesceScratch::default());
}

#[inline]
pub(super) fn enabled() -> bool {
    *V6_ON
}

pub(super) fn coalesce_dynamic_base(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 24 || bytes.len() % 4 != 0 {
        return None;
    }
    V6_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.words.clear();
        sc.words
            .extend(bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)));
        let bound = (sc.words[3] as usize).max(1);
        let wlen = sc.words.len();
        sc.reserve_for(wlen, bound);
        let ok = loop {
            match spirv_opt_v6::parse_index(&mut sc, OP_CLASS.as_slice(), bound) {
                Some(v) => break v,
                None => sc.grow_fn_bufs(),
            }
        };
        if !ok {
            return None;
        }
        let n_fns = sc.out_meta[7] as usize;
        for fi in 0..n_fns {
            let (fstart, fend) = (sc.fn_start[fi], sc.fn_end[fi]);
            let Some(nb) =
                spirv_opt_v6::build_fn_stats(&mut sc, OP_CLASS.as_slice(), fstart, fend, bound)
            else {
                return super::guard_dyn_coalesce::coalesce_dynamic_base_rust(bytes);
            };
            if nb == 0 {
                continue;
            }
            let (clen, n_seps) = loop {
                match spirv_opt_v6::find_chain(&mut sc, OP_CLASS.as_slice(), nb, bound) {
                    Some(v) => break v,
                    None => sc.grow_chain_bufs(),
                }
            };
            if clen >= 2 {
                return emit_chain_flat(
                    &mut sc,
                    fstart as usize,
                    fend as usize,
                    clen,
                    n_seps,
                    bound,
                );
            }
        }
        None
    })
}

#[inline]
fn push_inst(out: &mut Vec<u32>, op: u32, ops: &[u32]) {
    out.push((((ops.len() + 1) as u32) << 16) | op);
    out.extend_from_slice(ops);
}

#[inline]
fn get_u32_c(
    v: u32,
    u32_ty: u32,
    u32_map: &mut HashMap<u32, u32>,
    bound: &mut u32,
    new_consts: &mut Vec<u32>,
) -> u32 {
    *u32_map.entry(v).or_insert_with(|| {
        let id = *bound;
        *bound += 1;
        push_inst(new_consts, OP_CONSTANT, &[u32_ty, id, v]);
        id
    })
}

#[inline]
fn get_u64_c(
    v: u64,
    u64_ty: u32,
    u64_map: &mut HashMap<u64, u32>,
    bound: &mut u32,
    new_consts: &mut Vec<u32>,
) -> u32 {
    *u64_map.entry(v).or_insert_with(|| {
        let id = *bound;
        *bound += 1;
        push_inst(
            new_consts,
            OP_CONSTANT,
            &[u64_ty, id, v as u32, (v >> 32) as u32],
        );
        id
    })
}

#[inline]
fn copy_range(out: &mut Vec<u32>, src: &[u32], s: usize, e: usize) {
    let n = e - s;
    if n == 0 {
        return;
    }
    let off = out.len();
    out.resize(off + n, 0);
    if !spirv_opt_v6::copy_u32(src, s, out, off, n) {
        out[off..].copy_from_slice(&src[s..e]);
    }
}

fn emit_chain_flat(
    sc: &mut DynCoalesceScratch,
    fstart: usize,
    fend: usize,
    clen: usize,
    n_seps: usize,
    orig_bound: usize,
) -> Option<Vec<u8>> {
    let (bool_ty, u32_ty, u64_ty, glsl_id, first_fn, ni) = (
        sc.out_meta[0],
        sc.out_meta[1],
        sc.out_meta[3],
        sc.out_meta[4],
        sc.out_meta[5] as usize,
        sc.out_meta[6] as usize,
    );
    let max_end_u64 = (0..clen)
        .map(|i| {
            u64::from(sc.out_loads[i * LOAD_STRIDE + 5])
                + u64::from(sc.out_loads[i * LOAD_STRIDE + 6])
        })
        .max()?;
    if !(2..=u64::from(u32::MAX)).contains(&max_end_u64) {
        return None;
    }
    let max_end = max_end_u64 as u32;
    let base_u64 = sc.out_loads[0];
    let len_id = sc.out_loads[1];
    let reach_id = sc.out_loads[2];
    let base_id = sc.out_loads[3];
    let align_mask = sc.out_loads[4];
    let last_merge_lbl = sc.out_loads[(clen - 1) * LOAD_STRIDE + 13];
    let slow_s = sc.out_loads[14] as usize;
    let slow_e = sc.out_loads[(clen - 1) * LOAD_STRIDE + 18] as usize;
    let first_hdr = sc.out_loads[12];
    let first_phi = sc.out_loads[15] as usize + 1;

    let mut u32_map: HashMap<u32, u32> = HashMap::new();
    let mut u64_map: HashMap<u64, u32> = HashMap::new();
    for idx in 0..first_fn {
        if sc.inst_op[idx] == OP_CONSTANT {
            let (at, len) = (sc.inst_at[idx] as usize, sc.inst_len[idx] as usize);
            if len == 4 && sc.words[at + 1] == u32_ty {
                u32_map.entry(sc.words[at + 3]).or_insert(sc.words[at + 2]);
            } else if len == 5 && sc.words[at + 1] == u64_ty {
                let v = u64::from(sc.words[at + 3]) | (u64::from(sc.words[at + 4]) << 32);
                u64_map.entry(v).or_insert(sc.words[at + 2]);
            }
        }
    }

    let mut bound = orig_bound as u32;
    let mut new_consts = Vec::new();
    let (fast_lbl, slow_lbl, done_lbl) = (bound, bound + 1, bound + 2);
    bound += 3;

    let mut pre = Vec::new();
    for si in 0..n_seps {
        let idx = sc.out_seps[si] as usize;
        let (at, len) = (sc.inst_at[idx] as usize, sc.inst_len[idx] as usize);
        pre.extend_from_slice(&sc.words[at..at + len]);
    }
    let base_u32 = if sc.res_ty.get(base_id as usize).copied() == Some(u32_ty) {
        base_id
    } else {
        let id = bound;
        bound += 1;
        push_inst(&mut pre, OP_BITCAST, &[u32_ty, id, base_id]);
        id
    };
    let m_lr = if glsl_id != 0 {
        let id = bound;
        bound += 1;
        push_inst(&mut pre, OP_EXT_INST, &[u32_ty, id, glsl_id, GLSL_UMIN, len_id, reach_id]);
        id
    } else {
        let (c, id) = (bound, bound + 1);
        bound += 2;
        push_inst(&mut pre, OP_ULT, &[bool_ty, c, len_id, reach_id]);
        push_inst(&mut pre, OP_SELECT, &[u32_ty, id, c, len_id, reach_id]);
        id
    };
    let em1 = get_u32_c(max_end - 1, u32_ty, &mut u32_map, &mut bound, &mut new_consts);
    let m_lim = if glsl_id != 0 {
        let (cut, less) = (bound, bound + 1);
        bound += 2;
        let max_op = if signed_bounds() { GLSL_SMAX } else { GLSL_UMAX };
        push_inst(&mut pre, OP_EXT_INST, &[u32_ty, cut, glsl_id, max_op, m_lr, em1]);
        push_inst(&mut pre, OP_ISUB, &[u32_ty, less, cut, em1]);
        less
    } else {
        let ec = get_u32_c(max_end, u32_ty, &mut u32_map, &mut bound, &mut new_consts);
        let zc = get_u32_c(0, u32_ty, &mut u32_map, &mut bound, &mut new_consts);
        let (okr, sub, lim) = (bound, bound + 1, bound + 2);
        bound += 3;
        push_inst(&mut pre, OP_UGT_EQ, &[bool_ty, okr, m_lr, ec]);
        push_inst(&mut pre, OP_ISUB, &[u32_ty, sub, m_lr, em1]);
        push_inst(&mut pre, OP_SELECT, &[u32_ty, lim, okr, sub, zc]);
        lim
    };
    let ok_all = bound;
    bound += 1;
    push_inst(&mut pre, OP_ULT, &[bool_ty, ok_all, base_u32, m_lim]);
    push_inst(&mut pre, OP_SELECTION_MERGE, &[done_lbl, 0]);
    push_inst(&mut pre, OP_BRANCH_CONDITIONAL, &[ok_all, fast_lbl, slow_lbl]);

    let mut fast = Vec::new();
    push_inst(&mut fast, OP_LABEL, &[fast_lbl]);
    let fast_off = if align_mask != NONE_U32 {
        let mid = get_u32_c(align_mask, u32_ty, &mut u32_map, &mut bound, &mut new_consts);
        let al = bound;
        bound += 1;
        push_inst(&mut fast, OP_BITWISE_AND, &[u32_ty, al, base_u32, mid]);
        al
    } else {
        base_u32
    };
    let (b64e, ptr_base) = (bound, bound + 1);
    bound += 2;
    push_inst(&mut fast, OP_UCONVERT, &[u64_ty, b64e, fast_off]);
    push_inst(&mut fast, OP_IADD, &[u64_ty, ptr_base, base_u64, b64e]);

    let mut fast_res = Vec::with_capacity(clen);
    for i in 0..clen {
        let base = i * LOAD_STRIDE;
        let (coff, val_ty, ptr_ty, align) = (
            sc.out_loads[base + 5],
            sc.out_loads[base + 7],
            sc.out_loads[base + 8],
            sc.out_loads[base + 11],
        );
        let addr = if coff == 0 {
            ptr_base
        } else {
            let c64 = get_u64_c(u64::from(coff), u64_ty, &mut u64_map, &mut bound, &mut new_consts);
            let a = bound;
            bound += 1;
            push_inst(&mut fast, OP_IADD, &[u64_ty, a, ptr_base, c64]);
            a
        };
        let (ptr, lv) = (bound, bound + 1);
        bound += 2;
        push_inst(&mut fast, OP_CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr]);
        if align != 0 {
            push_inst(&mut fast, OP_LOAD, &[val_ty, lv, ptr, memory_access::ALIGNED, align]);
        } else {
            push_inst(&mut fast, OP_LOAD, &[val_ty, lv, ptr]);
        }
        fast_res.push(lv);
    }
    push_inst(&mut fast, OP_BRANCH, &[done_lbl]);

    let (mut slow_tail, mut done, mut done_after) = (Vec::new(), Vec::new(), Vec::new());
    push_inst(&mut done, OP_LABEL, &[done_lbl]);
    let ep = sc.next_remap_epoch(orig_bound);
    for (i, &fv) in fast_res.iter().enumerate() {
        let base = i * LOAD_STRIDE;
        let (val_ty, elem_ty, lanes, phi_id, has_tail) = (
            sc.out_loads[base + 7],
            sc.out_loads[base + 9],
            sc.out_loads[base + 10] as usize,
            sc.out_loads[base + 17],
            sc.out_loads[base + 19] != 0,
        );
        let slow_val = if has_tail {
            let mut comps = vec![val_ty, 0u32];
            for ln in 0..lanes {
                let (ex, sel) = (sc.out_lanes[i * 8 + ln * 2], sc.out_lanes[i * 8 + ln * 2 + 1]);
                comps.push(if sel != NONE_U32 {
                    sel
                } else if ex != NONE_U32 {
                    ex
                } else {
                    let e = bound;
                    bound += 1;
                    push_inst(&mut slow_tail, OP_COMPOSITE_EXTRACT, &[elem_ty, e, phi_id, ln as u32]);
                    e
                });
            }
            let cv = bound;
            bound += 1;
            comps[1] = cv;
            push_inst(&mut slow_tail, OP_COMPOSITE_CONSTRUCT, &comps);
            cv
        } else {
            phi_id
        };
        let dp = bound;
        bound += 1;
        push_inst(&mut done, OP_PHI, &[val_ty, dp, fv, fast_lbl, slow_val, last_merge_lbl]);
        if !has_tail && (phi_id as usize) < orig_bound {
            sc.remap_mark[phi_id as usize] = ep;
            sc.remap_val[phi_id as usize] = dp;
        }
        for ln in 0..lanes {
            let (ex, sel) = (sc.out_lanes[i * 8 + ln * 2], sc.out_lanes[i * 8 + ln * 2 + 1]);
            if ex != NONE_U32 || sel != NONE_U32 {
                let de = bound;
                bound += 1;
                push_inst(&mut done_after, OP_COMPOSITE_EXTRACT, &[elem_ty, de, dp, ln as u32]);
                let from = if sel != NONE_U32 { sel } else { ex };
                if (from as usize) < orig_bound {
                    sc.remap_mark[from as usize] = ep;
                    sc.remap_val[from as usize] = de;
                }
            }
        }
    }
    done.extend_from_slice(&done_after);
    push_inst(&mut slow_tail, OP_BRANCH, &[done_lbl]);

    let extra_w = new_consts.len() + pre.len() + fast.len() + 2 + slow_tail.len() + done.len();
    sc.out_words.clear();
    sc.out_words.reserve(sc.words.len() + extra_w);
    sc.out_words.extend_from_slice(&sc.words[..5]);
    sc.out_words[3] = bound;

    let ff_w = sc.inst_at[first_fn] as usize;
    let fs_w = sc.inst_at[fstart] as usize;
    let ss_w = sc.inst_at[slow_s] as usize;
    let se_w = if slow_e < ni { sc.inst_at[slow_e] as usize } else { sc.words.len() };
    let fe_end_w = sc.inst_at[fend] as usize + sc.inst_len[fend] as usize;

    copy_range(&mut sc.out_words, &sc.words, 5, ff_w);
    sc.out_words.extend_from_slice(&new_consts);
    copy_range(&mut sc.out_words, &sc.words, ff_w, fs_w);

    let rw_range = |out: &mut Vec<u32>, lo: usize, hi: usize| -> bool {
        let dst0 = out.len();
        copy_range(out, &sc.words, lo, hi);
        let mut at = lo;
        while at < hi {
            let h = sc.words[at];
            let (op, len) = (h & 0xffff, (h >> 16) as usize);
            let d = dst0 + (at - lo);
            if op == OP_PHI {
                for p in out[d + 3..d + len].as_chunks_mut::<2>().0.iter_mut() {
                    if p[1] == last_merge_lbl {
                        p[1] = done_lbl;
                    }
                    if (p[0] as usize) < orig_bound && sc.remap_mark[p[0] as usize] == ep {
                        p[0] = sc.remap_val[p[0] as usize];
                    }
                }
            } else if !rewrite_values(op, &mut out[d + 1..d + len], |id| {
                if (id as usize) < orig_bound && sc.remap_mark[id as usize] == ep {
                    sc.remap_val[id as usize]
                } else {
                    id
                }
            }) {
                return false;
            }
            at += len;
        }
        true
    };

    if !rw_range(&mut sc.out_words, fs_w, ss_w) {
        return None;
    }
    sc.out_words.extend_from_slice(&pre);
    sc.out_words.extend_from_slice(&fast);
    push_inst(&mut sc.out_words, OP_LABEL, &[slow_lbl]);
    let mut sp = 0usize;
    let mut idx = slow_s;
    while idx < slow_e {
        if sp < n_seps && idx == sc.out_seps[sp] as usize {
            sp += 1;
            idx += 1;
            continue;
        }
        let (at, len) = (sc.inst_at[idx] as usize, sc.inst_len[idx] as usize);
        let d = sc.out_words.len();
        sc.out_words.extend_from_slice(&sc.words[at..at + len]);
        if idx == first_phi && sc.inst_op[idx] == OP_PHI {
            for p in sc.out_words[d + 3..d + len].as_chunks_mut::<2>().0.iter_mut() {
                if p[1] == first_hdr {
                    p[1] = slow_lbl;
                }
            }
        }
        idx += 1;
    }
    sc.out_words.extend_from_slice(&slow_tail);
    sc.out_words.extend_from_slice(&done);
    if !rw_range(&mut sc.out_words, se_w, fe_end_w) {
        return None;
    }
    copy_range(&mut sc.out_words, &sc.words, fe_end_w, sc.words.len());
    Some(to_bytes(&sc.out_words))
}
