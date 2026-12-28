//! Dominator-scoped value numbering of the guard's helper calls.
//!
//! NVIDIA inlines every `DontInline` helper of a graphics/mesh pipeline, so
//! each call of `guarded_load_N` / `resolve_table_address` costs the helper's
//! whole expansion (~150 instructions with the pointer-range scan) in SASS.
//! A mesh program such as `MS_VS_TransformTerrainNormalTint` made 463 of them
//! (81,788 expanded SPIR-V instructions, 85 % of them guard) for 96 table
//! resolves of only 18 distinct `(root parameter, table offset)` pairs.
//! [`BlockAddrCache`](super::memory_guard::BlockAddrCache) reuses a resolve
//! only inside one SPIR-V block; this pass reuses it wherever the earlier
//! call's block *dominates* the later one, on the finished module.
//!
//! What is numbered, in the entry function only:
//! - `OpAccessChain` into a `StorageBuffer` (the root-parameter block) and an
//!   `OpLoad` through such a chain, unless the function writes a
//!   `StorageBuffer` (it never does; the host owns the block);
//! - calls of the table helpers (`resolve_table_*`): reads of the
//!   descriptor header only;
//! - calls of `guarded_load_*`, only when the function writes no memory a
//!   load could see (no store/atomic to a `StorageBuffer`, `PhysicalStorage`
//!   or other shared class, no `guarded_store_*`, no unknown call).
//!
//! A repeated instruction becomes `OpCopyObject` of the first one (which is
//! always available where the second ran: its block dominates). The only
//! observable difference is the guard's refusal counter, which now counts a
//! refused access once per distinct access instead of once per execution site.

use std::collections::HashMap;

use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::cfg_dom::{dom_children, dominators_with_idom};

const STORAGE_BUFFER: u32 = 12;
const PHYSICAL_STORAGE_BUFFER: u32 = 5364;

/// Which function ids are which.
#[derive(Default, Clone, Debug)]
pub(crate) struct Roles {
    /// Table-header resolves: depend on descriptor words only.
    pub table: Vec<u32>,
    /// Guarded loads: depend on user memory too.
    pub loads: Vec<u32>,
    /// Functions that write nothing a load could see (the refusal counter
    /// and the pointer-range scan).
    pub neutral: Vec<u32>,
    /// Guarded stores: they write user memory (never the root-parameter block).
    pub stores: Vec<u32>,
    /// Id ranges `[lo, hi)` of SMEM loads' guarded reads (`VICTORY_GVN_SMEM=1`, else empty):
    /// their calls stay numbered against each other in a function that stores.
    pub smem: Vec<(u32, u32)>,
    /// The `format_word` helper (`VICTORY_TYPED_UNSWITCH` finds the typed codes by calls to it).
    pub format_word: Vec<u32>,
    /// `(helper_id, field_index)` pairs that carry a decoded typed-format code directly in
    /// `resolve_table_bounds{_root}` / `resolve_table_view{_root}`'s returned struct.
    pub format_extracts: Vec<(u32, u32)>,
    /// The typed loads and their decode-once twins ([`super::typed_once`]).
    pub typed_once: super::typed_once::Helpers,
    /// The `_root` resolves (`resolve_table_{view,bounds}_root`): they test the table pointer and the
    /// requested offset against the table's reach themselves, so a call made where the path never
    /// needed it reads in range and returns zeros at worst. `VICTORY_RESOLVE_SPECULATE` may hoist
    /// repeats of these onto paths that did not call them (`compute_opt_lca`).
    pub speculable: Vec<u32>,
}

/// One value-number key: opcode, result type, operand ids (mapped).
type Key = (u32, u32, Vec<u32>);

struct Block {
    first: usize,
    end: usize,
    succ: Vec<usize>,
}

/// Rewrites `spirv`'s entry function, or returns it unchanged when it is not
/// a module this pass understands.
pub(crate) fn run(spirv: Vec<u8>, roles: &Roles) -> Vec<u8> {
    match numbered(&spirv, roles) {
        Some(out) => out,
        None => spirv,
    }
}

fn numbered(spirv: &[u8], roles: &Roles) -> Option<Vec<u8>> {
    let all = parse(spirv)?;
    let main = all.iter().find(|i| i.op == Op::EntryPoint as u32)?.operands()[1];
    // Instruction index range of the entry function's body.
    let start = all
        .iter()
        .position(|i| i.op == Op::Function as u32 && i.operands()[1] == main)?;
    let stop = start + all[start..].iter().position(|i| i.op == Op::FunctionEnd as u32)?;
    let body = &all[start + 1..stop];

    // Storage class of each pointer-typed id, and of each variable.
    let mut ptr_ty_class: HashMap<u32, u32> = HashMap::new();
    let mut res_ty: HashMap<u32, u32> = HashMap::new();
    for i in &all {
        let o = i.operands();
        match i.op {
            x if x == Op::TypePointer as u32 => {
                ptr_ty_class.insert(o[0], o[1]);
            }
            x if x == Op::Variable as u32 => {
                res_ty.insert(o[1], o[0]);
            }
            x if [Op::AccessChain, Op::InBoundsAccessChain, Op::CopyObject, Op::ConvertUToPtr]
                .iter()
                .any(|p| *p as u32 == x) =>
            {
                res_ty.insert(o[1], o[0]);
            }
            _ => {}
        }
    }
    let class_of = |ptr: u32| res_ty.get(&ptr).and_then(|t| ptr_ty_class.get(t)).copied();
    let local = |c: Option<u32>| matches!(c, Some(7 | 6 | 3 | 4)); // Function, Private, Output, Workgroup

    let root_ro = root_block_read_only();
    let mut writes_sb = false;
    let mut writes_mem = false;
    for i in body {
        let o = i.operands();
        let target = match i.op {
            x if x == Op::Store as u32 || x == Op::CopyMemory as u32 => Some(o[0]),
            x if x == Op::AtomicStore as u32 => Some(o[0]),
            x if (Op::AtomicExchange as u32..=Op::AtomicXor as u32).contains(&x) || (6035..=6038).contains(&x) => Some(o[2]),
            _ => None,
        };
        if let Some(t) = target {
            let c = class_of(t);
            if !local(c) {
                writes_mem = true;
                writes_sb |= c.is_none_or(|c| c == STORAGE_BUFFER);
            }
        }
        // A UAV texture store may alias buffer memory a guarded load reads.
        // Under `VICTORY_GVN_ROOT=1` neither it nor a guarded store counts as a
        // write of the root-parameter block (host-owned, outside every admitted
        // range), so the block's loads stay numbered in shaders that store.
        if i.op == Op::ImageWrite as u32 {
            writes_mem = true;
            writes_sb |= !root_ro;
        }
        if i.op == Op::FunctionCall as u32 {
            let f = o[2];
            if root_ro && roles.stores.contains(&f) {
                writes_mem = true;
            } else if !roles.table.contains(&f) && !roles.loads.contains(&f) && !roles.neutral.contains(&f) {
                writes_mem = true;
                writes_sb = true;
            }
        }
    }

    // Blocks of the body.
    let mut blocks: Vec<Block> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    for (k, i) in body.iter().enumerate() {
        if i.op == Op::Label as u32 {
            if let Some(b) = blocks.last_mut() {
                b.end = k;
            }
            at.insert(i.operands()[0], blocks.len());
            blocks.push(Block { first: k + 1, end: body.len(), succ: Vec::new() });
        }
    }
    for b in &mut blocks {
        let term = body.get(b.end.checked_sub(1)?)?;
        let o = term.operands();
        let labels: Vec<u32> = match term.op {
            x if x == Op::Branch as u32 => vec![o[0]],
            x if x == Op::BranchConditional as u32 => vec![o[1], o[2]],
            x if x == Op::Switch as u32 => {
                let mut v = vec![o[1]];
                v.extend(o[2..].chunks(2).map(|c| c[1]));
                v
            }
            _ => Vec::new(),
        };
        b.succ = labels.iter().filter_map(|l| at.get(l).copied()).collect();
    }
    let n = blocks.len();
    if n == 0 {
        return None;
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(v) = stack.pop() {
        for &s in &blocks[v].succ {
            if !reachable[s] {
                reachable[s] = true;
                stack.push(s);
            }
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (v, b) in blocks.iter().enumerate() {
        if reachable[v] {
            for &s in &b.succ {
                preds[s].push(v);
            }
        }
    }
    let (_, idom) = dominators_with_idom(&reachable, &preds);
    let children = dom_children(&idom);

    // Walk the dominator tree with a scoped table.
    let mut table: HashMap<Key, u32> = HashMap::new();
    let mut vn: HashMap<u32, u32> = HashMap::new();
    let mut replaced: HashMap<usize, u32> = HashMap::new(); // body index -> representative
    // (block, undo keys) frames; `Enter` pushes the children after the block.
    enum Step {
        Enter(usize),
        Leave(Vec<Key>),
    }
    let mut work = vec![Step::Enter(0)];
    while let Some(step) = work.pop() {
        match step {
            Step::Leave(keys) => {
                for k in keys {
                    table.remove(&k);
                }
            }
            Step::Enter(v) => {
                let mut added: Vec<Key> = Vec::new();
                #[allow(clippy::needless_range_loop)] for k in blocks[v].first..blocks[v].end {
                    let i = &body[k];
                    let Some(key) = key_of(i, &vn, &class_of, roles, writes_sb, writes_mem) else {
                        continue;
                    };
                    let res = i.operands()[1];
                    if let Some(&rep) = table.get(&key) {
                        vn.insert(res, rep);
                        replaced.insert(k, rep);
                    } else {
                        table.insert(key.clone(), res);
                        added.push(key);
                    }
                }
                work.push(Step::Leave(added));
                for &c in children[v].iter().rev() {
                    work.push(Step::Enter(c));
                }
            }
        }
    }
    if replaced.is_empty() {
        return None;
    }

    // Re-emit the module with each repeat turned into an `OpCopyObject`.
    let mut out = Vec::with_capacity(spirv.len());
    out.extend_from_slice(&spirv[..20]);
    for (idx, i) in all.iter().enumerate() {
        let rep = (idx > start && idx < stop).then(|| replaced.get(&(idx - start - 1))).flatten();
        match rep {
            Some(&rep) => {
                let o = i.operands();
                out.extend_from_slice(&(4u32 << 16 | Op::CopyObject as u32).to_le_bytes());
                for w in [o[0], o[1], rep] {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            None => {
                out.extend_from_slice(&(i.word_count() << 16 | i.op).to_le_bytes());
                for w in i.operands() {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
    }
    Some(out)
}

/// The value-number key of `i`, or `None` when it is not numbered.
fn key_of(
    i: &Instruction<'_>,
    vn: &HashMap<u32, u32>,
    class_of: &dyn Fn(u32) -> Option<u32>,
    roles: &Roles,
    writes_sb: bool,
    writes_mem: bool,
) -> Option<Key> {
    let o = i.operands();
    let map = |w: &u32| vn.get(w).copied().unwrap_or(*w);
    match i.op {
        x if x == Op::AccessChain as u32 => {
            let _ = PHYSICAL_STORAGE_BUFFER;
            (class_of(o[1]) == Some(STORAGE_BUFFER)).then(|| (i.op, o[0], o[2..].iter().map(map).collect()))
        }
        x if x == Op::Load as u32 => {
            // Only a plain load through a root-block chain: no memory operands.
            (o.len() == 3 && !writes_sb && class_of(o[2]) == Some(STORAGE_BUFFER))
                .then(|| (i.op, o[0], vec![map(&o[2])]))
        }
        x if x == Op::CompositeExtract as u32 => {
            Some((i.op, o[0], std::iter::once(map(&o[2])).chain(o[3..].iter().copied()).collect()))
        }
        x if x == Op::FunctionCall as u32 => {
            let f = o[2];
            let ok = roles.table.contains(&f) || (roles.loads.contains(&f) && !writes_mem);
            if !ok && writes_mem && roles.loads.contains(&f) && roles.is_smem(o[1]) {
                // Tagged: an SMEM read is numbered only against another SMEM read.
                let mut key: Vec<u32> = o[2..].iter().map(map).collect();
                key.push(u32::MAX);
                return Some((i.op, o[0], key));
            }
            ok.then(|| (i.op, o[0], o[2..].iter().map(map).collect()))
        }
        _ => None,
    }
}

impl Roles {
    /// The roles of the helper functions an emitter reserved ids for.
    pub(crate) fn of(h: &super::memory_guard::HelperFns) -> Self {
        let ids = |v: &[Option<victory_spirv::Id>]| v.iter().flatten().map(|i| i.0).collect::<Vec<_>>();
        let mut loads = ids(&h.guarded_load);
        loads.extend(ids(&[h.guarded_load_8, h.guarded_load_16]));
        // `VICTORY_TYPED_OUTLINE`: `typed_ld` is a guarded load, `typed_st` a guarded store (not unknown calls,
        // which would count as a write of the root block and stop every hoist around them).
        let outline = super::typed_format_outline::enabled();
        // `VICTORY_TYPED_HOIST=0`: the format word is read at every access again (no register held across a loop for it).
        let hoist = std::env::var_os("VICTORY_TYPED_HOIST").is_none_or(|v| v != "0");
        if outline {
            loads.extend(ids(&h.typed_ld));
            loads.extend(ids(&h.typed_ld_once));
        }
        let mut table = ids(&[
                h.resolve_table,
                h.resolve_stride,
                h.resolve_load_stride,
                h.resolve_write,
                h.resolve_bounds,
                h.resolve_bounds_root,
                h.resolve_view,
                h.resolve_view_root,
                h.reach,
                h.root_reach,
        ]);
        let mut neutral = ids(&[h.admits, h.refused]);
        if format_enabled() && hoist {
            table.extend(ids(&[h.format_word]));
        }
        if format_enabled() || outline {
            // Pure arithmetic over their arguments: no memory access, so no write for the loads around them to fear.
            neutral.extend(ids(&[h.typed_dec, h.typed_enc, h.typed_fmt_once]));
        }
        let mut format_extracts = Vec::new();
        for id in ids(&[h.resolve_bounds, h.resolve_bounds_root]) {
            format_extracts.push((id, super::load_bounds::FIELD_FORMAT));
        }
        for id in ids(&[h.resolve_view, h.resolve_view_root]) {
            format_extracts.push((id, super::view_direct::FIELD_FORMAT));
        }
        Roles {
            table,
            loads,
            neutral,
            stores: ids(&h.guarded_store).into_iter().chain(if outline { ids(&h.typed_st) } else { Vec::new() }).collect(),
            smem: Vec::new(),
            format_word: ids(&[h.format_word]),
            format_extracts,
            typed_once: super::typed_once::Helpers::of(h),
            speculable: ids(&[h.resolve_bounds_root, h.resolve_view_root]),
        }
    }
}

/// `VICTORY_GVN_ROOT` (on by default since 2026-12-13, `=0` the old numbering): a store never invalidates the
/// numbering of the root-parameter block's loads. The block is the host's ring
/// slice, no admitted range contains it, and a guarded store to its address is
/// refused, so a dispatch cannot change what its root parameters read.
pub(crate) fn root_block_read_only() -> bool {
    std::env::var_os("VICTORY_GVN_ROOT").is_none_or(|v| v != "0")
}

impl Roles {
    /// Whether call result `id` is an SMEM load's guarded read.
    pub(crate) fn is_smem(&self, id: u32) -> bool {
        self.smem.iter().any(|&(lo, hi)| (lo..hi).contains(&id))
    }
}

/// `VICTORY_GVN_SMEM` (on by default, `=0` off): a repeated SMEM load (`s_load_*`,
/// `s_buffer_load_*`: same helper, same address operands) is numbered even in a
/// function that stores. The console reads SMEM through the scalar cache, which
/// the program's own vector stores do not update (only `s_dcache_inv` does), so a
/// repeat that returns the earlier value is what a cache hit does there; and the
/// compiler only makes a load scalar when no store of the program reaches it.
/// A program with `s_dcache_inv`, or with an SMEM load marked `glc` (past the scalar cache), keeps every call. Keyed in both shader caches.
pub(crate) fn smem_enabled(program: &victory_shader::ir::Program) -> bool {
    std::env::var_os("VICTORY_GVN_SMEM").is_none_or(|v| v != "0")
        && !program.blocks.iter().any(|b| b.insts.iter().any(|i| {
            i.name() == "s_dcache_inv" || matches!(&i.fields, victory_shader::gfx10::Fields::Smem { cache, .. } if cache.glc)
        }))
}

/// `VICTORY_GVN_FORMAT` (on by default, `=0` the old numbering): `resolve_table_format` (the typed MUBUF access's format code, a read of
/// the view slot like `resolve_table`) is a table call, so GVN numbers repeats and `VICTORY_RESOLVE_LICM` hoists it out of a loop.
/// `CS_lightAtlas_Sprite` called it once per light-mask chunk of its hot loop (a `DontInline` call NVIDIA cannot hoist).
pub(crate) fn format_enabled() -> bool {
    std::env::var_os("VICTORY_GVN_FORMAT").is_none_or(|v| v != "0")
}

/// `VICTORY_GVN_LATE=1` (off by default: it saved only ~100 of 152,635 words on the one program measured and would
/// change every program's SPIR-V; keyed in both shader caches): value numbering runs once
/// more at the end of the finished-module passes, after `reg_opt` and `mem2reg` made the arguments of repeated
/// calls the same constants. The first run numbers calls whose arguments are still separate instructions per site,
/// and the loop hoist (`licm`, speculative) then lands the calls of sibling arms in one preheader as identical
/// calls. `compute_graph_ops:CS_FormulaOperation` (`2b1c348041e3c771`) kept 23 calls of
/// `resolve_table_view_root(0, 96, ..)` in two blocks (12 + 11): each is now an `OpCopyObject` of the first.
/// `VICTORY_COMPUTE_OPT=1` does this as `compute_opt_calls` (opt-in, with other passes).
pub(crate) fn late_enabled() -> bool {
    std::env::var_os("VICTORY_GVN_LATE").is_some_and(|v| v == "1")
}
