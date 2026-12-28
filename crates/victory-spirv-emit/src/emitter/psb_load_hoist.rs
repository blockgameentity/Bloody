//! `VICTORY_PSB_LOAD_HOIST=1` (default off; keyed): control-flow-aware deduplication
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

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::enums::{Decoration, Dim, StorageClass, memory_access};
use victory_spirv::ops::Op;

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
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// Multi-round PSB load hoisting interleaved with `late_gvn`, `lca_hoist`, and `pure_dce`.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (mut cur, mut total) = (bytes.to_vec(), 0usize);
    for _ in 0..MAX_ROUNDS {
        let Some((next, saved)) = hoist_round(&cur) else { break };
        cur = next;
        total += saved;
        if let Some(g) = super::late_gvn::run(&cur) {
            cur = g;
        }
        if let Some((h, _)) = super::lca_hoist::run_with_stats(&cur) {
            cur = h;
        }
    }
    if total == 0 {
        return None;
    }
    if let Some(pruned) = super::guard_coalesce::pure_dce(&cur) {
        cur = pruned;
    }
    tracing::debug!(saved = total, "psb_load_hoist eliminated loads");
    Some(cur)
}

#[derive(Default)]
struct ModInfo {
    glsl: Option<u32>, entry: Option<u32>, u64_ty: u32, first_fn: usize,
    ptr_class: HashMap<u32, u32>, sb_vars: HashSet<u32>, non_buf_imgs: HashSet<u32>,
    const_u32: HashMap<u32, u32>, const_u64: HashMap<u32, u64>, null_of: HashMap<u32, u32>,
    type_bytes: HashMap<u32, u64>, decorated: HashSet<u32>,
}

fn scan_module(w: &[u32], insts: &[Inst]) -> Option<ModInfo> {
    let mut info = ModInfo::default();
    let (mut widths, mut img_tys, mut inside) = (HashMap::new(), HashSet::new(), false);
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        if i.op == OP_FUNCTION && !inside { (info.first_fn, inside) = (idx, true); }
        if (73..=75).contains(&i.op) { return None; }
        match i.op {
            OP_EXT_INST_IMPORT if o.len() == 5 && o[1..5] == [*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes) => info.glsl = Some(o[0]),
            OP_ENTRY_POINT if info.entry.is_none() && o.len() >= 2 => info.entry = Some(o[1]),
            OP_EXECUTION_MODE if o.get(1).is_some_and(|m| (5366..=5371).contains(m)) => return None,
            OP_DECORATE if o.len() >= 2 => { if o[1] == DEC_VOLATILE || o[1] == DEC_COHERENT { return None; } info.decorated.insert(o[0]); }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => _ = info.decorated.insert(o[0]),
            OP_MEMBER_DECORATE if o.len() >= 3 && (o[2] == DEC_VOLATILE || o[2] == DEC_COHERENT) => return None,
            OP_TYPE_INT if o.len() == 3 => { widths.insert(o[0], o[1]); info.type_bytes.insert(o[0], u64::from(o[1] / 8)); if o[1] == 64 && o[2] == 0 { info.u64_ty = o[0]; } }
            op if op == Op::TypeFloat as u32 && o.len() == 2 => _ = info.type_bytes.insert(o[0], u64::from(o[1] / 8)),
            OP_TYPE_VECTOR if o.len() == 3 => if let Some(&b) = info.type_bytes.get(&o[1]) { info.type_bytes.insert(o[0], b * u64::from(o[2])); },
            OP_TYPE_IMAGE if o.len() >= 3 && o[2] != Dim::Buffer as u32 => _ = img_tys.insert(o[0]),
            OP_TYPE_POINTER if o.len() == 3 => _ = info.ptr_class.insert(o[0], o[1]),
            OP_CONSTANT if o.len() == 3 && widths.get(&o[0]) == Some(&32) => _ = info.const_u32.insert(o[1], o[2]),
            OP_CONSTANT if o.len() == 4 && widths.get(&o[0]) == Some(&64) => _ = info.const_u64.insert(o[1], u64::from(o[2]) | (u64::from(o[3]) << 32)),
            OP_CONSTANT_NULL if o.len() == 2 => _ = info.null_of.insert(o[0], o[1]),
            OP_VARIABLE if !inside && o.len() >= 3 && o[2] == SC_SB => _ = info.sb_vars.insert(o[1]),
            _ => {}
        }
        if inside && let Some(id) = def_id(w, i) && o.first().is_some_and(|t| img_tys.contains(t)) { info.non_buf_imgs.insert(id); }
    }
    inside.then_some(info)
}

#[inline]
fn plain(access: &[u32]) -> bool { matches!(access, [] | [memory_access::ALIGNED, _]) }

fn is_kill(w: &[u32], i: Inst, info: &ModInfo, ptr_cls: &HashMap<u32, u32>) -> bool {
    let o = ops_of(w, i);
    match i.op {
        OP_LOAD => o.len() < 3 || !plain(&o[3..]),
        OP_STORE => o.len() < 2 || !plain(&o[2..]) || !ptr_cls.get(&o[0]).is_some_and(|&c| {
            c == StorageClass::Function as u32 || c == StorageClass::Private as u32 || c == StorageClass::Output as u32 || c == StorageClass::Workgroup as u32
        }),
        OP_IMAGE_WRITE => !o.first().is_some_and(|img| info.non_buf_imgs.contains(img)),
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
            let sem = if i.op == OP_CONTROL_BARRIER { o.get(2) } else { o.get(1) };
            sem.and_then(|id| info.const_u32.get(id)).is_none_or(|&s| s & SEM_NON_WG_MASK != 0)
        }
        OP_EXT_INST => o.len() < 4 || Some(o[2]) != info.glsl || matches!(o[3], 35 | 51),
        OP_FUNCTION_CALL | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => true,
        op if (227..=242).contains(&op) || (98..=99).contains(&op) => true,
        op => !super::read_load_cse::harmless(op),
    }
}

fn find_zero_page(w: &[u32], insts: &[Inst], info: &ModInfo, fs: usize, fe: usize) -> Option<u32> {
    let (mut acs, mut hdrs) = (HashSet::new(), HashSet::new());
    for &i in &insts[fs..fe] {
        let o = ops_of(w, i);
        if i.op == OP_ACCESS_CHAIN && o.len() == 5 && info.sb_vars.contains(&o[2]) && info.const_u32.get(&o[3]) == Some(&0) && info.const_u32.get(&o[4]) == Some(&62) {
            acs.insert(o[1]);
        } else if i.op == OP_LOAD && o.len() >= 3 && o[0] == info.u64_ty && acs.contains(&o[2]) {
            hdrs.insert(o[1]);
        } else if i.op == OP_IADD && o.len() == 4 && o[0] == info.u64_ty {
            let at = |id| info.const_u64.get(&id) == Some(&(ZEROS_AT as u64));
            if (hdrs.contains(&o[2]) && at(o[3])) || (hdrs.contains(&o[3]) && at(o[2])) { return Some(o[1]); }
        }
    }
    None
}

fn is_zero_redir(ptr: u32, zp: Option<u32>, defs: &HashMap<u32, Inst>, w: &[u32], info: &ModInfo) -> bool {
    let (Some(zp), Some(&pi)) = (zp, defs.get(&ptr)) else { return false };
    if pi.op != OP_CONVERT_U_TO_PTR { return false; }
    let mut addr = ops_of(w, pi)[2];
    if let Some(&ai) = defs.get(&addr) && ai.op == OP_IADD {
        let ao = ops_of(w, ai);
        if info.const_u64.get(&ao[3]).is_some_and(|&c| c <= MAX_OFFSET) { addr = ao[2]; }
        else if info.const_u64.get(&ao[2]).is_some_and(|&c| c <= MAX_OFFSET) { addr = ao[3]; }
    }
    defs.get(&addr).is_some_and(|si| si.op == OP_SELECT && { let so = ops_of(w, *si); so[3] == zp || so[4] == zp })
}

fn is_self_guarded(cond: u32, ptr: u32, ty: u32, defs: &HashMap<u32, Inst>, w: &[u32], info: &ModInfo) -> bool {
    let (Some(&ci), Some(&pi)) = (defs.get(&cond), defs.get(&ptr)) else { return false };
    if pi.op != OP_CONVERT_U_TO_PTR { return false; }
    let (addr, elem) = (ops_of(w, pi)[2], info.type_bytes.get(&ty).copied().unwrap_or(16));
    if ci.op == OP_LOGICAL_AND {
        let (mut base_ok, mut end_ok) = (None, None);
        for &side in &ops_of(w, ci)[2..4] {
            let Some(&si) = defs.get(&side) else { return false };
            let so = ops_of(w, si);
            if si.op == OP_UGT_EQ && info.const_u64.get(&so[3]).is_some_and(|&k| k >= 65536) { base_ok = Some(so[2]); }
            else if si.op == OP_ULE && let Some(&end) = info.const_u64.get(&so[2]) { end_ok = Some(end); }
        }
        if let (Some(base), Some(end)) = (base_ok, end_ok) {
            let (mut cur, mut extra) = (addr, 0u64);
            for _ in 0..4 {
                if cur == base { return extra + elem <= end.saturating_add(4); }
                let Some(&ai) = defs.get(&cur) else { break };
                let ao = ops_of(w, ai);
                match ai.op {
                    OP_IADD if info.const_u64.contains_key(&ao[3]) => { extra = extra.saturating_add(info.const_u64[&ao[3]]); cur = ao[2]; }
                    OP_IADD if info.const_u64.contains_key(&ao[2]) => { extra = extra.saturating_add(info.const_u64[&ao[2]]); cur = ao[3]; }
                    OP_BITWISE_AND if info.const_u64.get(&ao[3]) == Some(&!15u64) => cur = ao[2],
                    OP_BITWISE_AND if info.const_u64.get(&ao[2]) == Some(&!15u64) => cur = ao[3],
                    _ => break,
                }
            }
        }
    }
    if ci.op == OP_ULT
        && let Some(&hi) = defs.get(&ops_of(w, ci)[2]).filter(|i| i.op == OP_UCONVERT)
        && let Some(&shr) = defs.get(&ops_of(w, hi)[2]).filter(|i| i.op == OP_SHR_L && info.const_u32.get(&ops_of(w, **i)[3]) == Some(&32))
        && let Some(&ai) = defs.get(&addr).filter(|i| i.op == OP_IADD)
    {
        let a = ops_of(w, shr)[2];
        return ops_of(w, ai)[2..4].iter().any(|idx| {
            defs.get(idx).filter(|i| i.op == OP_UCONVERT)
                .and_then(|uc| defs.get(&ops_of(w, *uc)[2]).filter(|i| i.op == OP_SHL && info.const_u32.get(&ops_of(w, **i)[3]) == Some(&2)))
                .and_then(|shl| defs.get(&ops_of(w, *shl)[2]).filter(|i| i.op == OP_UCONVERT))
                .and_then(|uc2| defs.get(&ops_of(w, *uc2)[2]).filter(|i| i.op == OP_SHR_L && info.const_u32.get(&ops_of(w, **i)[3]) == Some(&16)))
                .is_some_and(|shr2| ops_of(w, *shr2)[2] == a)
        });
    }
    false
}

fn doms(cfg: &FnCfg, a: usize, mut b: usize) -> bool {
    if !cfg.reachable[a] || !cfg.reachable[b] { return false; }
    while b != a && b != cfg.idom[b] { b = cfg.idom[b]; }
    b == a
}
#[derive(Clone, Copy)]
struct Diamond { hdr: usize, merge: usize, cond: u32, exit_pred: usize }
#[derive(Clone, Copy)]
struct Site { inst: usize, block: usize, id: u32, diamond: Option<Diamond> }

fn hoist_round(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = scan_module(&w, &insts)?;
    let (fs, fe) = *find_functions(&insts).iter().find(|&&(s, _)| ops_of(&w, insts[s])[1] == info.entry.unwrap_or(0))?;
    let cfg = build_cfg(&w, &insts, fs + 1, fe)?;
    let n = cfg.blocks.len();
    let lbl_to_bi: HashMap<u32, usize> = cfg.blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let (mut preds, mut blk_of, mut loop_hdr) = (vec![Vec::new(); n], vec![usize::MAX; insts.len()], vec![false; n]);
    for (k, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
        blk_of[bs..be].fill(k);
        loop_hdr[k] = insts[bs..be].iter().any(|i| i.op == OP_LOOP_MERGE);
        for &v in &cfg.succs[k] { preds[v].push(k); }
    }
    let (mut ptr_cls, mut psb_ptrs, mut defs, mut def_blk) = (HashMap::new(), HashSet::new(), HashMap::new(), HashMap::new());
    for (idx, &i) in insts[fs + 1..fe].iter().enumerate() {
        if let Some(id) = def_id(&w, i) {
            defs.insert(id, i); def_blk.insert(id, blk_of[fs + 1 + idx]);
            if let Some(&c) = ops_of(&w, i).first().and_then(|t| info.ptr_class.get(t)) {
                ptr_cls.insert(id, c); if c == SC_PSB { psb_ptrs.insert(id); }
            }
        }
    }
    let kill_inst: Vec<bool> = insts.iter().map(|&i| is_kill(&w, i, &info, &ptr_cls)).collect();
    let kill_blk: Vec<bool> = (0..n).map(|k| cfg.reachable[k] && kill_inst[cfg.blocks[k].1..cfg.blocks[k].2].iter().any(|&x| x)).collect();
    let mut loops = vec![Vec::new(); n];
    for (k, &(_, bs, be)) in cfg.blocks.iter().enumerate().filter(|(k, _)| cfg.reachable[*k]) {
        if let Some(&m) = insts[bs..be].iter().find(|i| i.op == OP_LOOP_MERGE)
            && let Some(&after) = lbl_to_bi.get(&ops_of(&w, m)[0])
        {
            for (b, around) in loops.iter_mut().enumerate() {
                if cfg.reachable[b] && doms(&cfg, k, b) && !doms(&cfg, after, b) { around.push(k); }
            }
        }
    }
    let mut back_edges = HashSet::new();
    for u in 0..n { if cfg.reachable[u] { for &v in &cfg.succs[u] { if doms(&cfg, v, u) { back_edges.insert((u, v)); } } } }
    let mut diamond_of = HashMap::new();
    for (h, &(_, bs, be)) in cfg.blocks.iter().enumerate() {
        if !cfg.reachable[h] || be - bs < 3 || insts[be - 2].op != OP_SELECTION_MERGE || insts[be - 1].op != OP_BRANCH_CONDITIONAL { continue; }
        let (mlbl, bo) = (ops_of(&w, insts[be - 2])[0], ops_of(&w, insts[be - 1]));
        if bo[2] != mlbl { continue; }
        let (Some(&t), Some(&m)) = (lbl_to_bi.get(&bo[1]), lbl_to_bi.get(&mlbl)) else { continue };
        if preds[t].len() != 1 || preds[m].len() != 2 { continue; }
        let exit_pred = if preds[m][0] == h { preds[m][1] } else { preds[m][0] };
        if exit_pred != h && doms(&cfg, t, exit_pred) { diamond_of.insert(t, Diamond { hdr: h, merge: m, cond: bo[0], exit_pred }); }
    }
    let zero_page = find_zero_page(&w, &insts, &info, fs + 1, fe);
    let mut groups: BTreeMap<(u32, u32, Vec<u32>), Vec<Site>> = BTreeMap::new();
    for (k, &(_, bs, be)) in cfg.blocks.iter().enumerate().filter(|(k, _)| cfg.reachable[*k]) {
        #[allow(clippy::needless_range_loop)] for idx in bs..be {
            let o = ops_of(&w, insts[idx]);
            if insts[idx].op == OP_LOAD && o.len() >= 3 && psb_ptrs.contains(&o[2]) && plain(&o[3..]) && !info.decorated.contains(&o[1]) {
                groups.entry((o[0], o[2], o[3..].to_vec())).or_default()
                    .push(Site { inst: idx, block: k, id: o[1], diamond: diamond_of.get(&k).copied() });
            }
        }
    }
    let kill_free = |src: usize, sa: usize, dst: usize, db: usize| -> bool {
        if src == dst { return sa <= db && !kill_inst[sa..db].iter().any(|&x| x); }
        if kill_inst[sa..cfg.blocks[src].2].iter().any(|&x| x) || kill_inst[cfg.blocks[dst].1..db].iter().any(|&x| x) { return false; }
        let (mut seen, mut stack) = (HashSet::from([dst]), vec![dst]);
        while let Some(x) = stack.pop() {
            for &p in &preds[x] {
                if back_edges.contains(&(p, x)) || !cfg.reachable[p] { continue; }
                if p == src { seen.insert(src); continue; }
                if seen.insert(p) { if kill_blk[p] { return false; } stack.push(p); }
            }
        }
        seen.contains(&src)
    };
    let (mut bound, mut new_consts) = (w[3], Vec::new());
    let mut null_for = |ty: u32, bound: &mut u32, info: &mut ModInfo| -> u32 {
        *info.null_of.entry(ty).or_insert_with(|| {
            let id = *bound; *bound += 1;
            new_consts.push(encode(OP_CONSTANT_NULL, &[ty, id]));
            id
        })
    };
    let (mut remove, mut rename, mut saved) = (HashSet::new(), HashMap::new(), 0usize);
    let (mut ins_blk, mut merge_phis, mut guarded) = (BTreeMap::<usize, Vec<Vec<u32>>>::new(), BTreeMap::<usize, Vec<Vec<u32>>>::new(), BTreeMap::<(usize, u32), Vec<(u32, u32, Vec<u32>, u32)>>::new());
    for ((ty, ptr, mem), sites) in groups {
        let mut by_loop: BTreeMap<Vec<usize>, Vec<Site>> = BTreeMap::new();
        for s in sites { by_loop.entry(loops[s.block].clone()).or_default().push(s); }
        for (lp, sub) in by_loop.into_iter().filter(|(_, v)| v.len() >= 2) {
            let mut kept: Vec<Site> = Vec::new();
            for s in sub { // Case A
                if let Some(d) = kept.iter().find(|d| ((d.block == s.block && d.inst < s.inst) || (d.block != s.block && doms(&cfg, d.block, s.block))) && kill_free(d.block, d.inst + 1, s.block, s.inst)) {
                    remove.insert(s.inst); rename.insert(s.id, d.id); saved += 1;
                } else { kept.push(s); }
            }
            if kept.len() < 2 { continue; }
            let (mut after_b, mut b_phis) = (Vec::<Site>::new(), HashMap::new());
            for s in kept { // Case B
                let hit = s.diamond.and_then(|sd| after_b.iter().find(|d| d.diamond.is_some_and(|dd| dd.cond == sd.cond && doms(&cfg, dd.merge, sd.hdr) && kill_free(d.block, d.inst + 1, s.block, s.inst))));
                if let Some(d) = hit {
                    let dd = d.diamond.unwrap();
                    let phi = *b_phis.entry((dd.merge, d.id)).or_insert_with(|| {
                        let pid = bound; bound += 1;
                        let null_id = null_for(ty, &mut bound, &mut info);
                        merge_phis.entry(dd.merge).or_default().push(encode(OP_PHI, &[ty, pid, d.id, cfg.blocks[dd.exit_pred].0, null_id, cfg.blocks[dd.hdr].0]));
                        pid
                    });
                    remove.insert(s.inst); rename.insert(s.id, phi); saved += 1;
                } else { after_b.push(s); }
            }
            if after_b.len() < 2 { continue; }
            let target = after_b.iter().skip(1).fold(after_b[0].block, |a, s| lca(&cfg, a, s.block));
            if loops[target] != lp || def_blk.get(&ptr).is_some_and(|&b| b != usize::MAX && !doms(&cfg, b, target)) { continue; }
            let ins_pos = merge_insert_pos(&insts, cfg.blocks[target].1, cfg.blocks[target].2);
            if !after_b.iter().all(|s| kill_free(target, ins_pos, s.block, s.inst)) { continue; }
            let load_id = after_b[0].id;
            if is_zero_redir(ptr, zero_page, &defs, &w, &info) { // Case C1
                ins_blk.entry(target).or_default().push(encode(OP_LOAD, &[&[ty, load_id, ptr], mem.as_slice()].concat()));
            } else if !loop_hdr[target]
                && let Some(cond) = after_b[0].diamond.map(|d| d.cond)
                && after_b.iter().all(|s| s.diamond.is_some_and(|d| d.cond == cond))
                && def_blk.get(&cond).is_none_or(|&b| b == usize::MAX || doms(&cfg, b, target))
                && is_self_guarded(cond, ptr, ty, &defs, &w, &info)
            { // Case C2
                guarded.entry((target, cond)).or_default().push((ty, ptr, mem.clone(), load_id));
            } else { continue; }
            for s in &after_b { remove.insert(s.inst); if s.id != load_id { rename.insert(s.id, load_id); } }
            saved += after_b.len() - 1;
        }
    }
    if saved == 0 { return None; }
    #[allow(clippy::type_complexity)] let mut splits: BTreeMap<usize, Vec<(u32, Vec<(u32, u32, Vec<u32>, u32)>)>> = BTreeMap::new();
    for ((target, cond), loads) in guarded { splits.entry(target).or_default().push((cond, loads)); }
    let (mut phi_lbl_remap, mut split_tail) = (HashMap::new(), HashMap::new());
    for (target, cond_groups) in splits {
        let old_lbl = cfg.blocks[target].0;
        let (mut head, mut cur_lbl) = (Vec::new(), old_lbl);
        for (cond, loads) in cond_groups {
            let (then_lbl, merge_lbl) = (bound, bound + 1); bound += 2;
            head.extend([encode(OP_SELECTION_MERGE, &[merge_lbl, 0]), encode(OP_BRANCH_CONDITIONAL, &[cond, then_lbl, merge_lbl]), encode(OP_LABEL, &[then_lbl])]);
            let mut phis = Vec::with_capacity(loads.len());
            for (ty, ptr, mem, phi_id) in loads {
                let raw = bound; bound += 1;
                head.push(encode(OP_LOAD, &[&[ty, raw, ptr], mem.as_slice()].concat()));
                let null_id = null_for(ty, &mut bound, &mut info);
                phis.push(encode(OP_PHI, &[ty, phi_id, raw, then_lbl, null_id, cur_lbl]));
            }
            head.extend([encode(OP_BRANCH, &[merge_lbl]), encode(OP_LABEL, &[merge_lbl])]);
            head.extend(phis);
            cur_lbl = merge_lbl;
        }
        for &succ in &cfg.succs[target] { phi_lbl_remap.insert((succ, old_lbl), cur_lbl); }
        let ip = merge_insert_pos(&insts, cfg.blocks[target].1, cfg.blocks[target].2);
        split_tail.insert(target, (head, insts[ip..cfg.blocks[target].2].iter().map(|&i| w[i.at..i.at + i.len].to_vec()).collect::<Vec<_>>()));
    }
    let map_id = |mut id: u32| { for _ in 0..64 { match rename.get(&id) { Some(&n) if n != id => id = n, _ => break } } id };
    let (mut out, mut inside) = (w[..5].to_vec(), false);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == info.first_fn { for c in &new_consts { out.extend_from_slice(c); } }
        inside = inside && i.op != OP_FUNCTION_END || i.op == OP_FUNCTION;
        if remove.contains(&idx) || (is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|id| rename.contains_key(id))) { continue; }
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
