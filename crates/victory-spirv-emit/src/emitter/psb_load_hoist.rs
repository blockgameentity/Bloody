//! `VICTORY_PSB_LOAD_HOIST=1` (default on; keyed): control-flow-aware deduplication
//! and LCA hoisting of `PhysicalStorageBuffer` `OpLoad`s.
//!
//! `read_load_cse` refuses the whole module if any PSB `OpStore`, `OpImageWrite`, or
//! `OpControlBarrier` exists. In shaders where `resolve_table_*` is already inlined
//! (`b2c93c42`, `0c9f3d9e`, `e93df671`), sibling branches repeat guarded descriptor loads
//! (`if (base >= 65536 && end <= size) { ld %p0; ld %p1; }`) and `zero_redirect` loads
//! within one loop iteration with zero intervening memory kills.
//!
//! Fail-closed safety:
//! - Rejects decoration groups (`73..=75`), interlock modes, and `Volatile`/`Coherent`.
//! - Only plain (`[]` or `[Aligned, _]`), undecorated PSB `OpLoad`s.
//! - Kills on calls, atomics, `OpCopyMemory*`, PSB/SB/unknown stores, `Dim::Buffer`/unknown
//!   `OpImageWrite`, and barriers with non-`WorkgroupMemory` (or unknown) semantics.
//! - Never crosses loop-nest boundaries or splits loop-header blocks (`OpLoopMerge`).
//! - Never speculates unguarded faults:
//!   - A: dominating load in same loop nest, kill-free path.
//!   - B: dominating `if (c) { ld }` diamond -> `OpPhi` at merge, reused by later `if (c) { ld }`.
//!   - C1: `zero_redirect`-safe `OpSelect(_, _, zero_page)` (+ offset <= `ZEROS_BYTES - 64`) at LCA.
//!   - C2: self-guarded root-table / `page_dir` loads sharing `(lca, c)` in one `if (c)` diamond.

use victory_spirv::det::HashMap;
use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::enums::{Decoration, Dim, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::cfg_dom::Intervals;
use super::guard_spv::{
    FnCfg, Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_FUNCTION_END, OP_LABEL,
    OP_LOGICAL_AND, OP_LOOP_MERGE, OP_SELECT, OP_SELECTION_MERGE, OP_UGT_EQ, OP_ULE, OP_ULT,
    build_cfg, def_id, encode, find_functions, is_id_annotation, lca, merge_insert_pos, ops_of,
    rewrite_values, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32; const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32; const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32; const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32; const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32; const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_LOAD: u32 = Op::Load as u32; const OP_STORE: u32 = Op::Store as u32;
const OP_IADD: u32 = Op::IAdd as u32; const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32; const OP_PHI: u32 = Op::Phi as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32; const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32; const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32; const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32; const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const SEM_NON_WG_MASK: u32 = 0x2 | 0x40 | 0x80 | 0x800 | 0x1000 | 0x2000;
const MAX_OFFSET: u64 = (ZEROS_BYTES - 64) as u64;
const MAX_ROUNDS: usize = 4;
const SC_PSB: u32 = StorageClass::PhysicalStorageBuffer as u32; const SC_SB: u32 = StorageClass::StorageBuffer as u32;
const DEC_VOLATILE: u32 = Decoration::Volatile as u32; const DEC_COHERENT: u32 = Decoration::Coherent as u32;

/// On by default (`VICTORY_PSB_LOAD_HOIST=0` disables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_PSB_LOAD_HOIST").is_none_or(|v| v != "0")
}

/// Applies [`run`] in place when `VICTORY_PSB_LOAD_HOIST=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled() && let Some(out) = run(spirv) { *spirv = out; }
}

/// Multi-round PSB load hoisting interleaved with `late_gvn`, `lca_hoist`, and `pure_dce`.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut cur_opt: Option<Vec<u8>> = None;
    let mut total = 0usize;
    for _ in 0..MAX_ROUNDS {
        let cur = cur_opt.as_deref().unwrap_or(bytes);
        let Some((mut next, saved)) = hoist_round(cur) else { break };
        total += saved;
        if let Some(g) = super::late_gvn::run(&next) { next = g; }
        if let Some((h, _)) = super::lca_hoist::run_with_stats(&next) { next = h; }
        cur_opt = Some(next);
    }
    if total == 0 { return None; }
    let mut cur = cur_opt?;
    if let Some(pruned) = super::guard_coalesce::pure_dce(&cur) { cur = pruned; }
    tracing::debug!(saved = total, "psb_load_hoist eliminated loads");
    Some(cur)
}

struct ModInfo {
    bound: usize, glsl: Option<u32>, entry: Option<u32>, u64_ty: u32, first_fn: usize,
    ptr_class: Vec<u32>, sb_vars: Vec<bool>, non_buf_imgs: Vec<bool>,
    const_u32: Vec<u64>, const_u64: Vec<u64>, has_u64: Vec<bool>, null_of: Vec<u32>,
    type_bytes: Vec<u64>, decorated: Vec<bool>,
}

impl ModInfo {
    #[inline] fn c32(&self, id: u32) -> Option<u32> {
        let v = *self.const_u32.get(id as usize)?;
        (v != u64::MAX).then_some(v as u32)
    }
    #[inline] fn c64(&self, id: u32) -> Option<u64> {
        let u = id as usize;
        (*self.has_u64.get(u)?).then(|| self.const_u64[u])
    }
}

fn scan_module(w: &[u32], insts: &[Inst]) -> Option<ModInfo> {
    let bound = (w[3] as usize).max(1) + 1;
    let mut info = ModInfo {
        bound, glsl: None, entry: None, u64_ty: 0, first_fn: insts.len(),
        ptr_class: vec![u32::MAX; bound], sb_vars: vec![false; bound], non_buf_imgs: vec![false; bound],
        const_u32: vec![u64::MAX; bound], const_u64: vec![0; bound], has_u64: vec![false; bound],
        null_of: vec![0; bound], type_bytes: vec![0; bound], decorated: vec![false; bound],
    };
    let mut widths = vec![0u32; bound];
    let mut img_tys = vec![false; bound];
    let mut inside = false;
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        if i.op == OP_FUNCTION && !inside { (info.first_fn, inside) = (idx, true); }
        if (73..=75).contains(&i.op) { return None; }
        match i.op {
            OP_EXT_INST_IMPORT if o.len() == 5 && o[1..5] == [*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes) => info.glsl = Some(o[0]),
            OP_ENTRY_POINT if info.entry.is_none() && o.len() >= 2 => info.entry = Some(o[1]),
            OP_EXECUTION_MODE if o.get(1).is_some_and(|m| (5366..=5371).contains(m)) => return None,
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == DEC_VOLATILE || o[1] == DEC_COHERENT { return None; }
                if (o[0] as usize) < bound { info.decorated[o[0] as usize] = true; }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() && (o[0] as usize) < bound => info.decorated[o[0] as usize] = true,
            OP_MEMBER_DECORATE if o.len() >= 3 && (o[2] == DEC_VOLATILE || o[2] == DEC_COHERENT) => return None,
            OP_TYPE_INT if o.len() == 3 && (o[0] as usize) < bound => {
                widths[o[0] as usize] = o[1]; info.type_bytes[o[0] as usize] = u64::from(o[1] / 8);
                if o[1] == 64 && o[2] == 0 { info.u64_ty = o[0]; }
            }
            op if op == Op::TypeFloat as u32 && o.len() == 2 && (o[0] as usize) < bound => info.type_bytes[o[0] as usize] = u64::from(o[1] / 8),
            OP_TYPE_VECTOR if o.len() == 3 && (o[0] as usize) < bound && (o[1] as usize) < bound => {
                let b = info.type_bytes[o[1] as usize];
                if b != 0 { info.type_bytes[o[0] as usize] = b * u64::from(o[2]); }
            }
            OP_TYPE_IMAGE if o.len() >= 3 && o[2] != Dim::Buffer as u32 && (o[0] as usize) < bound => img_tys[o[0] as usize] = true,
            OP_TYPE_POINTER if o.len() == 3 && (o[0] as usize) < bound => info.ptr_class[o[0] as usize] = o[1],
            OP_CONSTANT if o.len() == 3 && (o[0] as usize) < bound && widths[o[0] as usize] == 32 && (o[1] as usize) < bound => {
                info.const_u32[o[1] as usize] = u64::from(o[2]);
            }
            OP_CONSTANT if o.len() == 4 && (o[0] as usize) < bound && widths[o[0] as usize] == 64 && (o[1] as usize) < bound => {
                info.const_u64[o[1] as usize] = u64::from(o[2]) | (u64::from(o[3]) << 32);
                info.has_u64[o[1] as usize] = true;
            }
            OP_CONSTANT_NULL if o.len() == 2 && (o[0] as usize) < bound => info.null_of[o[0] as usize] = o[1],
            OP_VARIABLE if !inside && o.len() >= 3 && o[2] == SC_SB && (o[1] as usize) < bound => info.sb_vars[o[1] as usize] = true,
            _ => {}
        }
        if inside && let Some(id) = def_id(w, i) && (id as usize) < bound
            && let Some(&t) = o.first() && (t as usize) < bound && img_tys[t as usize]
        { info.non_buf_imgs[id as usize] = true; }
    }
    inside.then_some(info)
}

#[inline]
fn plain(access: &[u32]) -> bool { matches!(access, [] | [memory_access::ALIGNED, _]) }

#[inline]
fn is_kill(w: &[u32], i: Inst, info: &ModInfo, ptr_cls: &[u32]) -> bool {
    let o = ops_of(w, i);
    match i.op {
        OP_LOAD => o.len() < 3 || !plain(&o[3..]),
        OP_STORE => o.len() < 2 || !plain(&o[2..]) || {
            let c = ptr_cls.get(o[0] as usize).copied().unwrap_or(u32::MAX);
            !(c == StorageClass::Function as u32 || c == StorageClass::Private as u32
                || c == StorageClass::Output as u32 || c == StorageClass::Workgroup as u32)
        },
        OP_IMAGE_WRITE => !o.first().is_some_and(|&img| (img as usize) < info.bound && info.non_buf_imgs[img as usize]),
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
            let sem = if i.op == OP_CONTROL_BARRIER { o.get(2) } else { o.get(1) };
            sem.and_then(|&id| info.c32(id)).is_none_or(|s| s & SEM_NON_WG_MASK != 0)
        }
        OP_EXT_INST => o.len() < 4 || Some(o[2]) != info.glsl || matches!(o[3], 35 | 51),
        OP_FUNCTION_CALL | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => true,
        op if (227..=242).contains(&op) || (98..=99).contains(&op) => true,
        op => !super::read_load_cse::harmless(op),
    }
}

fn find_zero_page(w: &[u32], insts: &[Inst], info: &ModInfo, fs: usize, fe: usize) -> Option<u32> {
    let mut acs = vec![false; info.bound];
    let mut hdrs = vec![false; info.bound];
    for &i in &insts[fs..fe] {
        let o = ops_of(w, i);
        if i.op == OP_ACCESS_CHAIN && o.len() == 5 && (o[2] as usize) < info.bound && info.sb_vars[o[2] as usize]
            && info.c32(o[3]) == Some(0) && info.c32(o[4]) == Some(62) && (o[1] as usize) < info.bound
        { acs[o[1] as usize] = true; }
        else if i.op == OP_LOAD && o.len() >= 3 && o[0] == info.u64_ty && (o[2] as usize) < info.bound && acs[o[2] as usize] && (o[1] as usize) < info.bound
        { hdrs[o[1] as usize] = true; }
        else if i.op == OP_IADD && o.len() == 4 && o[0] == info.u64_ty {
            let at = |id| info.c64(id) == Some(ZEROS_AT as u64);
            let h = |id: u32| (id as usize) < info.bound && hdrs[id as usize];
            if (h(o[2]) && at(o[3])) || (h(o[3]) && at(o[2])) { return Some(o[1]); }
        }
    }
    None
}

fn def_inst_of(id: u32, defs: &[u32], insts: &[Inst]) -> Option<Inst> {
    let idx = *defs.get(id as usize)?;
    (idx != u32::MAX).then(|| insts[idx as usize])
}

fn is_zero_redir(ptr: u32, zp: Option<u32>, defs: &[u32], insts: &[Inst], w: &[u32], info: &ModInfo) -> bool {
    let (Some(zp), Some(pi)) = (zp, def_inst_of(ptr, defs, insts)) else { return false };
    if pi.op != OP_CONVERT_U_TO_PTR { return false; }
    let mut addr = ops_of(w, pi)[2];
    if let Some(ai) = def_inst_of(addr, defs, insts) && ai.op == OP_IADD {
        let ao = ops_of(w, ai);
        if info.c64(ao[3]).is_some_and(|c| c <= MAX_OFFSET) { addr = ao[2]; }
        else if info.c64(ao[2]).is_some_and(|c| c <= MAX_OFFSET) { addr = ao[3]; }
    }
    def_inst_of(addr, defs, insts).is_some_and(|si| si.op == OP_SELECT && { let so = ops_of(w, si); so[3] == zp || so[4] == zp })
}

fn is_self_guarded(cond: u32, ptr: u32, ty: u32, defs: &[u32], insts: &[Inst], w: &[u32], info: &ModInfo) -> bool {
    let (Some(ci), Some(pi)) = (def_inst_of(cond, defs, insts), def_inst_of(ptr, defs, insts)) else { return false };
    if pi.op != OP_CONVERT_U_TO_PTR { return false; }
    let addr = ops_of(w, pi)[2];
    let elem = info.type_bytes.get(ty as usize).copied().filter(|&b| b != 0).unwrap_or(16);
    if ci.op == OP_LOGICAL_AND {
        let (mut base_ok, mut end_ok) = (None, None);
        for &side in &ops_of(w, ci)[2..4] {
            let Some(si) = def_inst_of(side, defs, insts) else { return false };
            let so = ops_of(w, si);
            if si.op == OP_UGT_EQ && info.c64(so[3]).is_some_and(|k| k >= 65536) { base_ok = Some(so[2]); }
            else if si.op == OP_ULE && let Some(end) = info.c64(so[2]) { end_ok = Some(end); }
        }
        if let (Some(base), Some(end)) = (base_ok, end_ok) {
            let (mut cur, mut extra) = (addr, 0u64);
            for _ in 0..4 {
                if cur == base { return extra + elem <= end.saturating_add(4); }
                let Some(ai) = def_inst_of(cur, defs, insts) else { break };
                let ao = ops_of(w, ai);
                match ai.op {
                    OP_IADD if info.c64(ao[3]).is_some() => { extra = extra.saturating_add(info.c64(ao[3]).unwrap()); cur = ao[2]; }
                    OP_IADD if info.c64(ao[2]).is_some() => { extra = extra.saturating_add(info.c64(ao[2]).unwrap()); cur = ao[3]; }
                    OP_BITWISE_AND if info.c64(ao[3]) == Some(!15u64) => cur = ao[2],
                    OP_BITWISE_AND if info.c64(ao[2]) == Some(!15u64) => cur = ao[3],
                    _ => break,
                }
            }
        }
    }
    if ci.op == OP_ULT
        && let Some(hi) = def_inst_of(ops_of(w, ci)[2], defs, insts).filter(|i| i.op == OP_UCONVERT)
        && let Some(shr) = def_inst_of(ops_of(w, hi)[2], defs, insts).filter(|i| i.op == OP_SHR_L && info.c32(ops_of(w, *i)[3]) == Some(32))
        && let Some(ai) = def_inst_of(addr, defs, insts).filter(|i| i.op == OP_IADD)
    {
        let a = ops_of(w, shr)[2];
        return ops_of(w, ai)[2..4].iter().any(|&idx| {
            def_inst_of(idx, defs, insts).filter(|i| i.op == OP_UCONVERT)
                .and_then(|uc| def_inst_of(ops_of(w, uc)[2], defs, insts).filter(|i| i.op == OP_SHL && info.c32(ops_of(w, *i)[3]) == Some(2)))
                .and_then(|shl| def_inst_of(ops_of(w, shl)[2], defs, insts).filter(|i| i.op == OP_UCONVERT))
                .and_then(|uc2| def_inst_of(ops_of(w, uc2)[2], defs, insts).filter(|i| i.op == OP_SHR_L && info.c32(ops_of(w, *i)[3]) == Some(16)))
                .is_some_and(|shr2| ops_of(w, shr2)[2] == a)
        });
    }
    false
}

#[inline]
fn doms(cfg: &FnCfg, iv: &Intervals, a: usize, b: usize) -> bool {
    cfg.reachable[a] && cfg.reachable[b] && iv.contains(a, b)
}

#[derive(Clone, Copy)]
struct Diamond { hdr: usize, merge: usize, cond: u32, exit_pred: usize }
#[derive(Clone, Copy)]
struct Site { inst: usize, block: usize, id: u32, diamond: Option<Diamond> }
type GuardedLoad = (u32, u32, Vec<u32>, u32);
type WordList = Vec<Vec<u32>>;

fn hoist_round(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = scan_module(&w, &insts)?;
    let (fs, fe) = *find_functions(&insts).iter().find(|&&(s, _)| ops_of(&w, insts[s])[1] == info.entry.unwrap_or(0))?;
    let cfg = build_cfg(&w, &insts, fs + 1, fe)?;
    let n = cfg.blocks.len();
    let bound = info.bound;
    let mut lbl_to_bi = vec![u32::MAX; bound];
    let (mut preds, mut blk_of, mut loop_hdr) = (vec![Vec::new(); n], vec![usize::MAX; insts.len()], vec![false; n]);
    for (k, &(lbl, bs, be)) in cfg.blocks.iter().enumerate() {
        if (lbl as usize) < bound { lbl_to_bi[lbl as usize] = k as u32; }
        blk_of[bs..be].fill(k);
        loop_hdr[k] = insts[bs..be].iter().any(|i| i.op == OP_LOOP_MERGE);
    }
    for (k, ss) in cfg.succs.iter().enumerate() {
        for &v in ss { preds[v].push(k); }
    }
    let (iv, _, _) = Intervals::build(&cfg.reachable, &preds);
    let mut ptr_cls = vec![u32::MAX; bound];
    let mut psb_ptrs = vec![false; bound];
    let mut defs = vec![u32::MAX; bound];
    let mut def_blk = vec![usize::MAX; bound];
    for (off, &i) in insts[fs + 1..fe].iter().enumerate() {
        let idx = fs + 1 + off;
        if let Some(id) = def_id(&w, i) && (id as usize) < bound {
            let iu = id as usize;
            defs[iu] = idx as u32;
            def_blk[iu] = blk_of[idx];
            if let Some(&t) = ops_of(&w, i).first() && (t as usize) < bound {
                let c = info.ptr_class[t as usize];
                if c != u32::MAX {
                    ptr_cls[iu] = c;
                    if c == SC_PSB { psb_ptrs[iu] = true; }
                }
            }
        }
    }
    let kill_inst: Vec<bool> = insts.iter().map(|&i| is_kill(&w, i, &info, &ptr_cls)).collect();
    let kill_blk: Vec<bool> = (0..n).map(|k| cfg.reachable[k] && kill_inst[cfg.blocks[k].1..cfg.blocks[k].2].iter().any(|&x| x)).collect();
    let mut loops = vec![Vec::new(); n];
    for (k, &(_, bs, be)) in cfg.blocks.iter().enumerate().filter(|(k, _)| cfg.reachable[*k]) {
        if let Some(&m) = insts[bs..be].iter().find(|i| i.op == OP_LOOP_MERGE) {
            let ml = ops_of(&w, m)[0] as usize;
            if ml < bound && lbl_to_bi[ml] != u32::MAX {
                let after = lbl_to_bi[ml] as usize;
                for (b, around) in loops.iter_mut().enumerate() {
                    if cfg.reachable[b] && iv.contains(k, b) && !doms(&cfg, &iv, after, b) { around.push(k); }
                }
            }
        }
    }
    let mut diamond_of: Vec<Option<Diamond>> = vec![None; n];
    for (h, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
        if !cfg.reachable[h] || be - bs < 3 || insts[be - 2].op != OP_SELECTION_MERGE || insts[be - 1].op != OP_BRANCH_CONDITIONAL { continue; }
        let (mlbl, bo) = (ops_of(&w, insts[be - 2])[0], ops_of(&w, insts[be - 1]));
        if bo[2] != mlbl { continue; }
        let (t1, m1) = (bo[1] as usize, mlbl as usize);
        if t1 >= bound || m1 >= bound || lbl_to_bi[t1] == u32::MAX || lbl_to_bi[m1] == u32::MAX { continue; }
        let (t, m) = (lbl_to_bi[t1] as usize, lbl_to_bi[m1] as usize);
        if preds[t].len() != 1 || preds[m].len() != 2 { continue; }
        let exit_pred = if preds[m][0] == h { preds[m][1] } else { preds[m][0] };
        if exit_pred != h && doms(&cfg, &iv, t, exit_pred) {
            diamond_of[t] = Some(Diamond { hdr: h, merge: m, cond: bo[0], exit_pred });
        }
    }
    let zero_page = find_zero_page(&w, &insts, &info, fs + 1, fe);
    let mut groups: HashMap<(u32, u32, Vec<u32>), Vec<Site>> = HashMap::default();
    for (k, &(_, bs, be)) in cfg.blocks.iter().enumerate().filter(|(k, _)| cfg.reachable[*k]) {
        #[allow(clippy::needless_range_loop)]
        for idx in bs..be {
            let o = ops_of(&w, insts[idx]);
            if insts[idx].op == OP_LOAD && o.len() >= 3 && (o[2] as usize) < bound && psb_ptrs[o[2] as usize]
                && plain(&o[3..]) && (o[1] as usize) < bound && !info.decorated[o[1] as usize]
            {
                groups.entry((o[0], o[2], o[3..].to_vec())).or_default()
                    .push(Site { inst: idx, block: k, id: o[1], diamond: diamond_of[k] });
            }
        }
    }
    if groups.is_empty() { return None; }
    let mut group_list: Vec<_> = groups.into_iter().filter(|(_, v)| v.len() >= 2).collect();
    if group_list.is_empty() { return None; }
    group_list.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut seen_gen = vec![0u32; n];
    let mut gen_id = 0u32;
    let mut kf_stack = Vec::with_capacity(64);
    let mut kill_free = |src: usize, sa: usize, dst: usize, db: usize| -> bool {
        if src == dst { return sa <= db && !kill_inst[sa..db].iter().any(|&x| x); }
        if kill_inst[sa..cfg.blocks[src].2].iter().any(|&x| x) || kill_inst[cfg.blocks[dst].1..db].iter().any(|&x| x) { return false; }
        gen_id += 1;
        seen_gen[dst] = gen_id;
        kf_stack.clear();
        kf_stack.push(dst);
        while let Some(x) = kf_stack.pop() {
            for &p in &preds[x] {
                if !cfg.reachable[p] || iv.contains(x, p) { continue; }
                if p == src { seen_gen[src] = gen_id; continue; }
                if seen_gen[p] != gen_id {
                    seen_gen[p] = gen_id;
                    if kill_blk[p] { return false; }
                    kf_stack.push(p);
                }
            }
        }
        seen_gen[src] == gen_id
    };

    let (mut cur_bound, mut new_consts) = (w[3], Vec::new());
    let mut null_for = |ty: u32, cur_bound: &mut u32, info: &mut ModInfo| -> u32 {
        let tu = ty as usize;
        if tu < info.null_of.len() && info.null_of[tu] != 0 { return info.null_of[tu]; }
        let id = *cur_bound; *cur_bound += 1;
        new_consts.push(encode(OP_CONSTANT_NULL, &[ty, id]));
        if tu < info.null_of.len() { info.null_of[tu] = id; }
        id
    };
    let mut remove = vec![false; insts.len()];
    let mut rename = vec![0u32; bound];
    let mut saved = 0usize;
    let mut ins_blk: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
    let mut merge_phis: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
    let mut guarded: HashMap<(usize, u32), Vec<GuardedLoad>> = HashMap::default();
    let mut by_loop: Vec<(usize, Vec<Site>)> = Vec::new();
    for ((ty, ptr, mem), sites) in group_list {
        by_loop.clear();
        for s in sites {
            let lp = &loops[s.block];
            if let Some((_, v)) = by_loop.iter_mut().find(|(b, _)| &loops[*b] == lp) { v.push(s); }
            else { by_loop.push((s.block, vec![s])); }
        }
        by_loop.sort_by(|a, b| loops[a.0].cmp(&loops[b.0]));
        for (lp_blk, sub) in by_loop.drain(..).filter(|(_, v)| v.len() >= 2) {
            let mut kept: Vec<Site> = Vec::new();
            for s in sub {
                if let Some(d) = kept.iter().find(|d| ((d.block == s.block && d.inst < s.inst) || (d.block != s.block && doms(&cfg, &iv, d.block, s.block))) && kill_free(d.block, d.inst + 1, s.block, s.inst)) {
                    remove[s.inst] = true; rename[s.id as usize] = d.id; saved += 1;
                } else { kept.push(s); }
            }
            if kept.len() < 2 { continue; }
            let (mut after_b, mut b_phis) = (Vec::<Site>::new(), HashMap::default());
            for s in kept {
                let hit = s.diamond.and_then(|sd| after_b.iter().find(|d| d.diamond.is_some_and(|dd| dd.cond == sd.cond && doms(&cfg, &iv, dd.merge, sd.hdr) && kill_free(d.block, d.inst + 1, s.block, s.inst))));
                if let Some(d) = hit {
                    let dd = d.diamond.unwrap();
                    let phi = *b_phis.entry((dd.merge, d.id)).or_insert_with(|| {
                        let pid = cur_bound; cur_bound += 1;
                        let null_id = null_for(ty, &mut cur_bound, &mut info);
                        merge_phis.entry(dd.merge).or_default().push(encode(OP_PHI, &[ty, pid, d.id, cfg.blocks[dd.exit_pred].0, null_id, cfg.blocks[dd.hdr].0]));
                        pid
                    });
                    remove[s.inst] = true; rename[s.id as usize] = phi; saved += 1;
                } else { after_b.push(s); }
            }
            if after_b.len() < 2 { continue; }
            let target = after_b.iter().skip(1).fold(after_b[0].block, |a, s| lca(&cfg, a, s.block));
            if loops[target] != loops[lp_blk] || def_blk.get(ptr as usize).is_some_and(|&b| b != usize::MAX && !doms(&cfg, &iv, b, target)) { continue; }
            let ins_pos = merge_insert_pos(&insts, cfg.blocks[target].1, cfg.blocks[target].2);
            if !after_b.iter().all(|s| kill_free(target, ins_pos, s.block, s.inst)) { continue; }
            let load_id = after_b[0].id;
            if is_zero_redir(ptr, zero_page, &defs, &insts, &w, &info) {
                ins_blk.entry(target).or_default().push(encode(OP_LOAD, &[&[ty, load_id, ptr], mem.as_slice()].concat()));
            } else if !loop_hdr[target]
                && let Some(cond) = after_b[0].diamond.map(|d| d.cond)
                && after_b.iter().all(|s| s.diamond.is_some_and(|d| d.cond == cond))
                && def_blk.get(cond as usize).is_none_or(|&b| b == usize::MAX || doms(&cfg, &iv, b, target))
                && is_self_guarded(cond, ptr, ty, &defs, &insts, &w, &info)
            {
                guarded.entry((target, cond)).or_default().push((ty, ptr, mem.clone(), load_id));
            } else { continue; }
            for s in &after_b { remove[s.inst] = true; if s.id != load_id { rename[s.id as usize] = load_id; } }
            saved += after_b.len() - 1;
        }
    }
    if saved == 0 { return None; }
    let mut g_keys: Vec<(usize, u32)> = guarded.keys().copied().collect();
    g_keys.sort_unstable();
    #[allow(clippy::type_complexity)]
    let mut splits: Vec<(usize, Vec<(u32, Vec<GuardedLoad>)>)> = Vec::new();
    for (target, cond) in g_keys {
        let loads = guarded.remove(&(target, cond)).unwrap();
        if let Some((last_t, vec)) = splits.last_mut() && *last_t == target { vec.push((cond, loads)); }
        else { splits.push((target, vec![(cond, loads)])); }
    }
    let mut phi_lbl_remap: HashMap<(usize, u32), u32> = HashMap::default();
    let mut split_tail: HashMap<usize, (WordList, WordList)> = HashMap::default();
    for (target, cond_groups) in splits {
        let old_lbl = cfg.blocks[target].0;
        let (mut head, mut cur_lbl) = (Vec::new(), old_lbl);
        for (cond, loads) in cond_groups {
            let (then_lbl, merge_lbl) = (cur_bound, cur_bound + 1); cur_bound += 2;
            head.extend([encode(OP_SELECTION_MERGE, &[merge_lbl, 0]), encode(OP_BRANCH_CONDITIONAL, &[cond, then_lbl, merge_lbl]), encode(OP_LABEL, &[then_lbl])]);
            let mut phis = Vec::with_capacity(loads.len());
            for (ty, ptr, mem, phi_id) in loads {
                let raw = cur_bound; cur_bound += 1;
                head.push(encode(OP_LOAD, &[&[ty, raw, ptr], mem.as_slice()].concat()));
                let null_id = null_for(ty, &mut cur_bound, &mut info);
                phis.push(encode(OP_PHI, &[ty, phi_id, raw, then_lbl, null_id, cur_lbl]));
            }
            head.extend([encode(OP_BRANCH, &[merge_lbl]), encode(OP_LABEL, &[merge_lbl])]);
            head.extend(phis);
            cur_lbl = merge_lbl;
        }
        for &succ in &cfg.succs[target] { phi_lbl_remap.insert((succ, old_lbl), cur_lbl); }
        let ip = merge_insert_pos(&insts, cfg.blocks[target].1, cfg.blocks[target].2);
        split_tail.insert(target, (head, insts[ip..cfg.blocks[target].2].iter().map(|&i| w[i.at..i.at + i.len].to_vec()).collect()));
    }
    let map_id = |mut id: u32| {
        for _ in 0..64 {
            let n = rename.get(id as usize).copied().unwrap_or(0);
            if n == 0 || n == id { break; }
            id = n;
        }
        id
    };
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = cur_bound;
    let mut inside = false;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == info.first_fn { for c in &new_consts { out.extend_from_slice(c); } }
        inside = inside && i.op != OP_FUNCTION_END || i.op == OP_FUNCTION;
        if remove[idx] || (is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|&id| (id as usize) < bound && rename[id as usize] != 0)) { continue; }
        let bk = blk_of[idx];
        if let Some((head, orig_tail)) = split_tail.get(&bk) {
            let ip = merge_insert_pos(&insts, cfg.blocks[bk].1, cfg.blocks[bk].2);
            if idx == ip {
                if let Some(ex) = ins_blk.get(&bk) { for e in ex { out.extend_from_slice(e); } }
                for h in head { out.extend_from_slice(h); }
                for t in orig_tail { let mut tw = t.clone(); let _ = rewrite_values(tw[0] & 0xffff, &mut tw[1..], map_id); out.extend_from_slice(&tw); }
                continue;
            }
            if idx > ip { continue; }
        } else if bk != usize::MAX && idx == merge_insert_pos(&insts, cfg.blocks[bk].1, cfg.blocks[bk].2) && let Some(ex) = ins_blk.get(&bk) {
            for e in ex { out.extend_from_slice(e); }
        }
        let mut words = w[i.at..i.at + i.len].to_vec();
        if inside && i.op == OP_PHI && bk != usize::MAX {
            for pair in words[3..].as_chunks_mut::<2>().0.iter_mut() { pair[0] = map_id(pair[0]); if let Some(&nl) = phi_lbl_remap.get(&(bk, pair[1])) { pair[1] = nl; } }
        } else if inside && i.op != OP_LABEL && i.op != OP_FUNCTION { let _ = rewrite_values(i.op, &mut words[1..], map_id); }
        out.extend_from_slice(&words);
        if i.op == OP_LABEL && let Some(phis) = merge_phis.get(&bk) {
            for p in phis { let mut pw = p.clone(); for pair in pw[3..].as_chunks_mut::<2>().0.iter_mut() { pair[0] = map_id(pair[0]); } out.extend_from_slice(&pw); }
        }
    }
    Some((to_bytes(&out), saved))
}

#[cfg(test)]
#[path = "tests_psb_load_hoist.rs"]
mod tests;
