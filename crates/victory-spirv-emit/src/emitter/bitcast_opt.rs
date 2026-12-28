//! Exact, zero-`OpPhi` `OpBitcast` elimination and 32-bit scalar type propagation.
//!
//! Runs after `fn_mem_opt::apply_post_flag_pack` under `VICTORY_GUARD_COALESCE`.
//! The emitter models every register dword as an `i32` `Function` `OpVariable`, which
//! introduces thousands of `f32 <-> i32` and `u32 <-> i32` `OpBitcast`s around loads,
//! stores, `OpSelect`, `OpPhi`, and two's-complement integer arithmetic.
//!
//! Every rule is strictly bit-exact on 32-bit scalars (`i32`, `u32`, `f32`), never
//! creates `OpConstant %float` for NaN payloads, skips decorated result IDs and
//! escaped/volatile `Function` variables, never introduces `OpPhi`, and only retypes
//! when the net `OpBitcast` count strictly decreases:
//! 1. Identity (`T -> T`), chained (`U -> T`), and constant `OpBitcast` folding.
//! 2. Type-homogeneous `Function` `OpVariable` retyping (`i32 <-> u32 <-> f32`).
//! 3. Signedness-neutral 32-bit integer op retyping (`IAdd`, `ISub`, `IMul`,
//!    `BitwiseAnd`/`Or`/`Xor`, `Not`, and `IEqual`/`INotEqual` operands).
//! 4. `OpSelect` retyping (`i32 <-> u32 <-> f32`).
//! 5. `OpPhi` retyping (`i32 <-> u32 <-> f32`), keeping all `OpPhi`s contiguous.
//! 6. Stripping `i32 <-> u32` `OpBitcast`s consumed solely by SPIR-V sign-ignoring
//!    arithmetic, bitwise, shift, bit-count, and relational integer ops.
//! 7. Dead `OpBitcast` sweep and dead `OpName` cleanup.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_spv::{
    Inst, OP_BITCAST, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_FUNCTION,
    OP_LABEL, OP_LOOP_MERGE, OP_SELECT, OP_SELECTION_MERGE, OP_TYPE_INT, def_id, encode,
    find_functions, ops_of, rewrite_values as rewrite_uses_sw, to_bytes, to_words,
};

const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_ISUB: u32 = Op::ISub as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_SNEGATE: u32 = Op::SNegate as u32;
const OP_SHIFT_LEFT_LOGICAL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHIFT_RIGHT_LOGICAL: u32 = Op::ShiftRightLogical as u32;
const OP_SHIFT_RIGHT_ARITHMETIC: u32 = Op::ShiftRightArithmetic as u32;
const OP_BIT_COUNT: u32 = Op::BitCount as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_INOT_EQUAL: u32 = Op::INotEqual as u32;
const OP_UGREATER_THAN: u32 = Op::UGreaterThan as u32;
const OP_SGREATER_THAN: u32 = Op::SGreaterThan as u32;
const OP_UGREATER_THAN_EQUAL: u32 = Op::UGreaterThanEqual as u32;
const OP_SGREATER_THAN_EQUAL: u32 = Op::SGreaterThanEqual as u32;
const OP_ULESS_THAN: u32 = Op::ULessThan as u32;
const OP_SLESS_THAN: u32 = Op::SLessThan as u32;
const OP_ULESS_THAN_EQUAL: u32 = Op::ULessThanEqual as u32;
const OP_SLESS_THAN_EQUAL: u32 = Op::SLessThanEqual as u32;
const SC_FUNCTION: u32 = StorageClass::Function as u32;

const MAX_ROUNDS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    I32 = 0,
    U32 = 1,
    F32 = 2,
}

impl Kind {
    #[inline]
    fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    fn is_int(self) -> bool {
        matches!(self, Kind::I32 | Kind::U32)
    }

    #[inline]
    fn flip_int(self) -> Kind {
        match self {
            Kind::I32 => Kind::U32,
            Kind::U32 => Kind::I32,
            Kind::F32 => Kind::F32,
        }
    }
}

#[inline]
fn is_nan_bits(bits: u32) -> bool {
    (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0
}

#[inline]
fn can_const_cast(target: Kind, bits: u32) -> bool {
    target != Kind::F32 || !is_nan_bits(bits)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) folded_bc: usize,
    pub(super) retyped_vars: usize,
    pub(super) retyped_int_ops: usize,
    pub(super) retyped_selects: usize,
    pub(super) retyped_phis: usize,
    pub(super) stripped_sign_bc: usize,
    pub(super) dropped_dead_bc: usize,
}

impl Stats {
    fn any(&self) -> bool {
        self.folded_bc != 0
            || self.retyped_vars != 0
            || self.retyped_int_ops != 0
            || self.retyped_selects != 0
            || self.retyped_phis != 0
            || self.stripped_sign_bc != 0
            || self.dropped_dead_bc != 0
    }
}

struct ModInfo {
    ty_kind: HashMap<u32, Kind>,
    kind_ty: [u32; 3],
    ptr_fn_ty: [u32; 3],
    ptr_to_kind: HashMap<u32, Kind>,
    consts: HashMap<u32, (Kind, u32)>,
    const_id: HashMap<(Kind, u32), u32>,
    global_res_ty: HashMap<u32, u32>,
    decorated: HashSet<u32>,
    first_fn_inst: usize,
    bound: u32,
    new_globals: Vec<Vec<u32>>,
}

impl ModInfo {
    fn alloc_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    fn get_or_make_const(&mut self, target: Kind, bits: u32) -> Option<u32> {
        if !can_const_cast(target, bits) {
            return None;
        }
        let ty = self.kind_ty[target.idx()];
        if ty == 0 {
            return None;
        }
        if let Some(&id) = self.const_id.get(&(target, bits)) {
            return Some(id);
        }
        let id = self.alloc_id();
        self.new_globals.push(encode(OP_CONSTANT, &[ty, id, bits]));
        self.const_id.insert((target, bits), id);
        self.consts.insert(id, (target, bits));
        self.global_res_ty.insert(id, ty);
        Some(id)
    }

    fn get_or_make_fn_ptr(&mut self, target: Kind) -> Option<u32> {
        let existing = self.ptr_fn_ty[target.idx()];
        if existing != 0 {
            return Some(existing);
        }
        let ty = self.kind_ty[target.idx()];
        if ty == 0 {
            return None;
        }
        let id = self.alloc_id();
        self.new_globals.push(encode(OP_TYPE_POINTER, &[id, SC_FUNCTION, ty]));
        self.ptr_fn_ty[target.idx()] = id;
        self.ptr_to_kind.insert(id, target);
        Some(id)
    }
}

fn scan_mod(w: &[u32], insts: &[Inst], bound: u32) -> ModInfo {
    let mut ty_kind = HashMap::new();
    let mut kind_ty = [0u32; 3];
    let mut ptr_fn_ty = [0u32; 3];
    let mut ptr_to_kind = HashMap::new();
    let mut consts = HashMap::new();
    let mut const_id = HashMap::new();
    let mut global_res_ty = HashMap::new();
    let mut decorated = HashSet::new();
    let mut first_fn_inst = insts.len();

    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(w, i);
        match i.op {
            OP_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE
            | OP_MEMBER_DECORATE_STRING
                if !o.is_empty() =>
            {
                decorated.insert(o[0]);
            }
            OP_FUNCTION if first_fn_inst == insts.len() => first_fn_inst = idx,
            _ => {}
        }
    }

    for &i in &insts[..first_fn_inst] {
        let o = ops_of(w, i);
        match i.op {
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => {
                ty_kind.insert(o[0], Kind::I32);
                kind_ty[Kind::I32.idx()] = o[0];
            }
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => {
                ty_kind.insert(o[0], Kind::U32);
                kind_ty[Kind::U32.idx()] = o[0];
            }
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => {
                ty_kind.insert(o[0], Kind::F32);
                kind_ty[Kind::F32.idx()] = o[0];
            }
            OP_TYPE_POINTER if o.len() == 3 && o[1] == SC_FUNCTION && !decorated.contains(&o[0]) => {
                if let Some(&k) = ty_kind.get(&o[2]) {
                    ptr_fn_ty[k.idx()] = o[0];
                    ptr_to_kind.insert(o[0], k);
                }
            }
            OP_CONSTANT if o.len() == 3 => {
                global_res_ty.insert(o[1], o[0]);
                if let Some(&k) = ty_kind.get(&o[0]) {
                    consts.insert(o[1], (k, o[2]));
                    const_id.entry((k, o[2])).or_insert(o[1]);
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                global_res_ty.insert(o[1], o[0]);
                if let Some(&k) = ty_kind.get(&o[0]) {
                    consts.insert(o[1], (k, 0));
                    const_id.entry((k, 0)).or_insert(o[1]);
                }
            }
            _ => {
                if let Some(Some(1)) = defined_id_index(i.op as u16)
                    && o.len() >= 2
                {
                    global_res_ty.insert(o[1], o[0]);
                }
            }
        }
    }

    ModInfo {
        ty_kind,
        kind_ty,
        ptr_fn_ty,
        ptr_to_kind,
        consts,
        const_id,
        global_res_ty,
        decorated,
        first_fn_inst,
        bound,
        new_globals: Vec::new(),
    }
}

#[derive(Clone)]
struct FInst {
    op: u32,
    ops: Vec<u32>,
}

struct SlowIndex {
    def_idx: HashMap<u32, usize>,
    res_ty: HashMap<u32, u32>,
    use_count: HashMap<u32, usize>,
    uses: HashMap<u32, Vec<usize>>,
    inst_blk: Vec<usize>,
    blocks: Vec<(usize, usize)>,
    label_to_blk: HashMap<u32, usize>,
}

enum FnIndex<'a> {
    Blood(&'a super::bitcast_opt_blood::BcWorkspace),
    Slow(&'a SlowIndex),
}

impl<'a> FnIndex<'a> {
    #[inline]
    fn def_idx(&self, id: u32) -> Option<usize> {
        match self {
            FnIndex::Blood(ws) => ws.def_idx(id),
            FnIndex::Slow(s) => s.def_idx.get(&id).copied(),
        }
    }
    #[inline]
    fn res_ty(&self, id: u32) -> Option<u32> {
        match self {
            FnIndex::Blood(ws) => ws.res_ty(id),
            FnIndex::Slow(s) => s.res_ty.get(&id).copied(),
        }
    }
    #[inline]
    fn use_count(&self, id: u32) -> usize {
        match self {
            FnIndex::Blood(ws) => ws.use_count(id),
            FnIndex::Slow(s) => s.use_count.get(&id).copied().unwrap_or(0),
        }
    }
    #[inline]
    fn for_each_use(&self, id: u32, mut f: impl FnMut(usize)) -> bool {
        match self {
            FnIndex::Blood(ws) => match ws.uses(id) {
                Some(list) => {
                    for &ui in list {
                        f(ui as usize);
                    }
                    true
                }
                None => false,
            },
            FnIndex::Slow(s) => match s.uses.get(&id) {
                Some(list) => {
                    for &ui in list {
                        f(ui);
                    }
                    true
                }
                None => false,
            },
        }
    }
    #[inline]
    fn any_use(&self, id: u32, mut f: impl FnMut(usize) -> bool) -> bool {
        match self {
            FnIndex::Blood(ws) => ws.uses(id).is_some_and(|l| l.iter().any(|&ui| f(ui as usize))),
            FnIndex::Slow(s) => s.uses.get(&id).is_some_and(|l| l.iter().any(|&ui| f(ui))),
        }
    }
    #[inline]
    fn inst_blk(&self, idx: usize) -> usize {
        match self {
            FnIndex::Blood(ws) => ws.inst_blk(idx),
            FnIndex::Slow(s) => s.inst_blk[idx],
        }
    }
    #[inline]
    fn first_block(&self) -> Option<(usize, usize)> {
        match self {
            FnIndex::Blood(ws) => ws.first_block(),
            FnIndex::Slow(s) => s.blocks.first().copied(),
        }
    }
    #[inline]
    fn block(&self, bi: usize) -> (usize, usize) {
        match self {
            FnIndex::Blood(ws) => ws.block(bi),
            FnIndex::Slow(s) => s.blocks[bi],
        }
    }
    #[inline]
    fn label_to_blk(&self, lbl: u32) -> Option<usize> {
        match self {
            FnIndex::Blood(ws) => ws.label_to_blk(lbl),
            FnIndex::Slow(s) => s.label_to_blk.get(&lbl).copied(),
        }
    }
}

fn index_fn(body: &[FInst], dead: &[bool], info: &ModInfo) -> Option<SlowIndex> {
    let mut def_idx = HashMap::new();
    let mut res_ty = HashMap::new();
    let mut use_count: HashMap<u32, usize> = HashMap::new();
    let mut uses: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut inst_blk = vec![usize::MAX; body.len()];
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut label_to_blk = HashMap::new();

    for (idx, fi) in body.iter().enumerate() {
        if dead[idx] {
            continue;
        }
        if fi.op == OP_LABEL && !fi.ops.is_empty() {
            if let Some(last) = blocks.last_mut() {
                last.1 = idx;
            }
            label_to_blk.insert(fi.ops[0], blocks.len());
            blocks.push((idx, body.len()));
        }
        if !blocks.is_empty() {
            inst_blk[idx] = blocks.len() - 1;
        }
        if let Some(Some(di)) = defined_id_index(fi.op as u16)
            && let Some(&id) = fi.ops.get(di)
        {
            def_idx.insert(id, idx);
            if di == 1 && !fi.ops.is_empty() {
                res_ty.insert(id, fi.ops[0]);
            }
        }
        let ok = super::bitcast_opt_blood::visit_uses_fast(fi.op, &fi.ops, |id| {
            *use_count.entry(id).or_insert(0) += 1;
            let list = uses.entry(id).or_default();
            if list.last().copied() != Some(idx) {
                list.push(idx);
            }
        });
        if !ok {
            return None;
        }
    }
    let _ = info;
    Some(SlowIndex { def_idx, res_ty, use_count, uses, inst_blk, blocks, label_to_blk })
}

#[inline]
fn res_ty_of(id: u32, ix: &FnIndex<'_>, info: &ModInfo) -> u32 {
    ix.res_ty(id)
        .or_else(|| info.global_res_ty.get(&id).copied())
        .unwrap_or(0)
}

#[inline]
fn kind_of(id: u32, ix: &FnIndex<'_>, info: &ModInfo) -> Option<Kind> {
    let ty = res_ty_of(id, ix, info);
    info.ty_kind.get(&ty).copied()
}

/// If `id` is defined by an undecorated `OpBitcast` in this function, returns `(bc_idx, src_id, dst_kind, src_kind)`.
fn as_bitcast(
    id: u32,
    body: &[FInst],
    dead: &[bool],
    ix: &FnIndex<'_>,
    info: &ModInfo,
) -> Option<(usize, u32, Kind, Kind)> {
    let bi = ix.def_idx(id)?;
    if dead[bi] || body[bi].op != OP_BITCAST || body[bi].ops.len() != 3 {
        return None;
    }
    if info.decorated.contains(&id) {
        return None;
    }
    let dst_k = *info.ty_kind.get(&body[bi].ops[0])?;
    let src = body[bi].ops[2];
    let src_k = kind_of(src, ix, info)?;
    Some((bi, src, dst_k, src_k))
}

fn is_int_sign_neutral_op(op: u32, len: usize) -> bool {
    match op {
        OP_IADD | OP_ISUB | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR => len == 4,
        OP_NOT | OP_SNEGATE => len == 3,
        _ => false,
    }
}

fn is_int_shift_op(op: u32, len: usize) -> bool {
    matches!(op, OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC)
        && len == 4
}

fn is_int_eq_op(op: u32, len: usize) -> bool {
    matches!(op, OP_IEQUAL | OP_INOT_EQUAL) && len == 4
}

pub(super) fn is_int_sign_ignoring_consumer(op: u32) -> bool {
    matches!(
        op,
        OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_NOT
            | OP_SNEGATE
            | OP_SHIFT_LEFT_LOGICAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_BIT_COUNT
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_UGREATER_THAN
            | OP_SGREATER_THAN
            | OP_UGREATER_THAN_EQUAL
            | OP_SGREATER_THAN_EQUAL
            | OP_ULESS_THAN
            | OP_SLESS_THAN
            | OP_ULESS_THAN_EQUAL
            | OP_SLESS_THAN_EQUAL
    )
}

/// Eliminates `i32 <-> u32` `OpBitcast` instructions whose live consumers are all
/// SPIR-V arithmetic, bitwise, shift, bit-count, or relational ops where integer
/// operand signedness is ignored by the specification (SPIR-V 1.0-1.6 / Vulkan 1.3).
fn strip_int_sign_casts(
    body: &[FInst],
    dead: &mut [bool],
    ix: &FnIndex<'_>,
    info: &ModInfo,
    alias: &mut HashMap<u32, u32>,
    stats: &mut Stats,
    round_chg: &mut bool,
) {
    let mut dropped_res: HashSet<u32> = HashSet::new();
    for idx in 0..body.len() {
        if dead[idx] || body[idx].op != OP_BITCAST || body[idx].ops.len() != 3 {
            continue;
        }
        let (ty, res, src) = (body[idx].ops[0], body[idx].ops[1], body[idx].ops[2]);
        if info.decorated.contains(&res) || dropped_res.contains(&src) {
            continue;
        }
        let Some(&dst_k) = info.ty_kind.get(&ty) else {
            continue;
        };
        let Some(src_k) = kind_of(src, ix, info) else {
            continue;
        };
        if !dst_k.is_int() || !src_k.is_int() || dst_k == src_k {
            continue;
        }
        let mut live_uses = 0usize;
        let mut all_ok = true;
        if !ix.for_each_use(res, |ui| {
            if !all_ok || dead[ui] {
                return;
            }
            live_uses += 1;
            if !is_int_sign_ignoring_consumer(body[ui].op) {
                all_ok = false;
            }
        }) {
            continue;
        }
        if !all_ok || live_uses == 0 {
            continue;
        }
        let target = resolve_alias(alias, src);
        alias.insert(res, target);
        dead[idx] = true;
        dropped_res.insert(res);
        stats.stripped_sign_bc += 1;
        *round_chg = true;
    }
}

fn resolve_alias(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..alias.len() {
        let Some(&next) = alias.get(&id) else { break };
        if next == id {
            break;
        }
        id = next;
    }
    id
}

fn opt_fn(body: &mut Vec<FInst>, info: &mut ModInfo, stats: &mut Stats) -> bool {
    if body.iter().any(|fi| {
        defined_id_index(fi.op as u16).is_none()
            || !super::bitcast_opt_blood::visit_uses_fast(fi.op, &fi.ops, |_| {})
    }) {
        return false;
    }
    let mut any_fn = false;
    let mut bc_ws = super::bitcast_opt_blood::BcWorkspace::new(info.bound, &info.decorated);

    for _round in 0..MAX_ROUNDS {
        let mut dead = vec![false; body.len()];
        let slow_ix;
        let using_blood = if let Some(ws) = bc_ws.as_mut() {
            if ws.rebuild(info.bound, body.iter().map(|fi| (fi.op, fi.ops.as_slice())), &dead) {
                slow_ix = None;
                true
            } else {
                bc_ws = None;
                let Some(s) = index_fn(body, &dead, info) else { break };
                slow_ix = Some(s);
                false
            }
        } else {
            let Some(s) = index_fn(body, &dead, info) else { break };
            slow_ix = Some(s);
            false
        };
        let ix = if using_blood {
            FnIndex::Blood(bc_ws.as_ref().unwrap())
        } else {
            FnIndex::Slow(slow_ix.as_ref().unwrap())
        };
        let mut alias: HashMap<u32, u32> = HashMap::new();
        let mut touched: HashSet<u32> = HashSet::new();
        let mut before: HashMap<usize, Vec<FInst>> = HashMap::new();
        let mut after: HashMap<usize, Vec<FInst>> = HashMap::new();
        let mut round_chg = false;

        // A. Direct OpBitcast folding: identity, constant, and chained bitcasts.
        for idx in 0..body.len() {
            if dead[idx] || body[idx].op != OP_BITCAST || body[idx].ops.len() != 3 {
                continue;
            }
            let (ty, res, src) = (body[idx].ops[0], body[idx].ops[1], body[idx].ops[2]);
            if info.decorated.contains(&res) {
                continue;
            }
            if res_ty_of(src, &ix, info) == ty {
                let target = resolve_alias(&alias, src);
                alias.insert(res, target);
                dead[idx] = true;
                touched.insert(res);
                touched.insert(src);
                stats.folded_bc += 1;
                round_chg = true;
                continue;
            }
            if let Some(&target_k) = info.ty_kind.get(&ty)
                && let Some(&(_sk, bits)) = info.consts.get(&src)
                && let Some(cid) = info.get_or_make_const(target_k, bits)
            {
                alias.insert(res, cid);
                dead[idx] = true;
                touched.insert(res);
                touched.insert(src);
                stats.folded_bc += 1;
                round_chg = true;
                continue;
            }
            if let Some(si) = ix.def_idx(src)
                && !dead[si]
                && body[si].op == OP_BITCAST
                && body[si].ops.len() == 3
                && !touched.contains(&src)
            {
                let inner = body[si].ops[2];
                let inner_ty = res_ty_of(inner, &ix, info);
                if inner_ty == ty {
                    let target = resolve_alias(&alias, inner);
                    alias.insert(res, target);
                    dead[idx] = true;
                    touched.insert(res);
                    touched.insert(src);
                    stats.folded_bc += 1;
                    round_chg = true;
                } else if inner_ty != 0
                    && info.ty_kind.contains_key(&inner_ty)
                    && info.ty_kind.contains_key(&ty)
                {
                    body[idx].ops[2] = inner;
                    touched.insert(res);
                    touched.insert(src);
                    stats.folded_bc += 1;
                    round_chg = true;
                }
            }
        }
        // Apply alias folding from A before analyzing retyping candidates.
        if round_chg {
            apply_edits(body, &dead, &alias, &before, &after);
            any_fn = true;
            continue;
        }

        // Dead OpBitcast sweep (safe here because `before`/`after` are empty).
        let swept = if let Some(ws) = bc_ws.as_mut() {
            ws.sweep_dead(&mut dead).unwrap_or_else(|| sweep_dead_bitcasts(body, &mut dead, info))
        } else {
            sweep_dead_bitcasts(body, &mut dead, info)
        };
        if swept > 0 {
            stats.dropped_dead_bc += swept;
            apply_edits(body, &dead, &alias, &before, &after);
            any_fn = true;
            continue;
        }
        let ix = if using_blood {
            FnIndex::Blood(bc_ws.as_ref().unwrap())
        } else {
            FnIndex::Slow(slow_ix.as_ref().unwrap())
        };

        // Cross-block duplicate scalar OpBitcast hoisting/deduplication.
        if dedup_bitcasts(body, &mut dead, &ix, info, &mut alias, &mut before, &mut after, stats) {
            apply_edits(body, &dead, &alias, &before, &after);
            any_fn = true;
            continue;
        }

        // B. Type-homogeneous Function OpVariable retyping.
        retype_fn_vars(body, &mut dead, &ix, info, &mut alias, &mut touched, &mut before, &mut after, stats, &mut round_chg);

        // C. Signedness-neutral 32-bit integer op retyping (i32 <-> u32).
        retype_int_ops(body, &mut dead, &ix, info, &mut alias, &mut touched, &mut before, &mut after, stats, &mut round_chg);

        // D. OpSelect retyping (i32 <-> u32 <-> f32).
        retype_selects(body, &mut dead, &ix, info, &mut alias, &mut touched, &mut before, &mut after, stats, &mut round_chg);

        // E. OpPhi retyping (i32 <-> u32 <-> f32).
        retype_phis(body, &mut dead, &ix, info, &mut alias, &mut touched, &mut before, &mut after, stats, &mut round_chg);

        if !round_chg {
            break;
        }
        apply_edits(body, &dead, &alias, &before, &after);
        any_fn = true;
    }

    // F. Strip remaining i32 <-> u32 OpBitcasts consumed solely by sign-ignoring ops,
    // then fold any newly exposed identity/chained/dead OpBitcasts.
    for _ in 0..16 {
        let mut dead = vec![false; body.len()];
        let slow_ix;
        let using_blood = if let Some(ws) = bc_ws.as_mut() {
            if ws.rebuild(info.bound, body.iter().map(|fi| (fi.op, fi.ops.as_slice())), &dead) {
                slow_ix = None;
                true
            } else {
                bc_ws = None;
                let Some(s) = index_fn(body, &dead, info) else { break };
                slow_ix = Some(s);
                false
            }
        } else {
            let Some(s) = index_fn(body, &dead, info) else { break };
            slow_ix = Some(s);
            false
        };
        let ix = if using_blood {
            FnIndex::Blood(bc_ws.as_ref().unwrap())
        } else {
            FnIndex::Slow(slow_ix.as_ref().unwrap())
        };
        let mut alias: HashMap<u32, u32> = HashMap::new();
        let before: HashMap<usize, Vec<FInst>> = HashMap::new();
        let after: HashMap<usize, Vec<FInst>> = HashMap::new();
        let mut round_chg = false;
        strip_int_sign_casts(body, &mut dead, &ix, info, &mut alias, stats, &mut round_chg);
        if !round_chg {
            break;
        }
        apply_edits(body, &dead, &alias, &before, &after);
        any_fn = true;
        let mut dead2 = vec![false; body.len()];
        let swept = if let Some(ws) = bc_ws.as_mut() {
            if ws.rebuild(info.bound, body.iter().map(|fi| (fi.op, fi.ops.as_slice())), &dead2) {
                ws.sweep_dead(&mut dead2).unwrap_or_else(|| sweep_dead_bitcasts(body, &mut dead2, info))
            } else {
                bc_ws = None;
                sweep_dead_bitcasts(body, &mut dead2, info)
            }
        } else {
            sweep_dead_bitcasts(body, &mut dead2, info)
        };
        if swept > 0 {
            stats.dropped_dead_bc += swept;
            apply_edits(body, &dead2, &HashMap::new(), &before, &after);
        }
    }

    any_fn
}

#[allow(clippy::too_many_arguments)]
fn dedup_bitcasts(
    body: &[FInst],
    dead: &mut [bool],
    ix: &FnIndex,
    info: &mut ModInfo,
    alias: &mut HashMap<u32, u32>,
    before: &mut HashMap<usize, Vec<FInst>>,
    after: &mut HashMap<usize, Vec<FInst>>,
    stats: &mut Stats,
) -> bool {
    let mut groups: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::new();
    for (idx, fi) in body.iter().enumerate() {
        if dead[idx] || fi.op != OP_BITCAST || fi.ops.len() != 3 {
            continue;
        }
        let (ty, res, src) = (fi.ops[0], fi.ops[1], fi.ops[2]);
        if info.decorated.contains(&res) || !info.ty_kind.contains_key(&ty) {
            continue;
        }
        groups.entry((src, ty)).or_default().push((idx, res));
    }
    #[allow(clippy::type_complexity)] let mut dup_groups: Vec<((u32, u32), Vec<(usize, u32)>)> =
        groups.into_iter().filter(|(_, v)| v.len() >= 2).collect();
    if dup_groups.is_empty() {
        return false;
    }
    dup_groups.sort_by_key(|(_, v)| v[0].0);

    let entry_pos = ix.first_block().and_then(|(bs, be)| {
        let mut p = bs + 1;
        while p < be && (dead[p] || body[p].op == OP_VARIABLE) {
            p += 1;
        }
        (p < be && p < body.len()).then_some(p)
    });

    let mut any = false;
    for ((src, ty), list) in dup_groups {
        if info.consts.contains_key(&src) {
            continue;
        }
        let Some(di) = ix.def_idx(src) else {
            continue;
        };
        if dead[di] || body[di].op == OP_VARIABLE || body[di].op == OP_BITCAST {
            continue;
        }
        let canon = if let Some(pos) = hoist_cast_after_idx(src, body, dead, ix) {
            let cid = info.alloc_id();
            after.entry(pos).or_default().push(FInst { op: OP_BITCAST, ops: vec![ty, cid, src] });
            cid
        } else if body[di].op == (Op::FunctionParameter as u32)
            && let Some(pos) = entry_pos
        {
            let cid = info.alloc_id();
            before.entry(pos).or_default().push(FInst { op: OP_BITCAST, ops: vec![ty, cid, src] });
            cid
        } else {
            continue;
        };
        let saved = list.len() - 1;
        for (idx, res) in list {
            dead[idx] = true;
            alias.insert(res, canon);
        }
        stats.folded_bc += saved;
        any = true;
    }
    any
}

struct ConsumerInfo {
    /// Consumers that are `OpBitcast(target_ty, res)` (eliminated completely).
    bc_drops: Vec<(usize, u32)>,
    /// Consumers that are `OpBitcast(other_ty, res)` for a 32-bit scalar `other_ty` (re-sourced in place, net 0),
    /// or sign-ignoring integer consumers when flipping `i32 <-> u32` (directly accept new signedness, net 0).
    bc_retarget: HashSet<usize>,
    /// Count of all remaining non-bitcast uses requiring a `back_id = OpBitcast(old_ty, res)`.
    n_other: usize,
}

#[allow(clippy::too_many_arguments)]
fn collect_consumer_bitcasts(
    res: u32,
    cur_k: Kind,
    target_k: Kind,
    body: &[FInst],
    dead: &[bool],
    ix: &FnIndex,
    info: &ModInfo,
    touched: &HashSet<u32>,
) -> ConsumerInfo {
    collect_consumer_bitcasts_ex(res, cur_k, target_k, body, dead, ix, info, touched, None)
}

#[allow(clippy::too_many_arguments)]
fn collect_consumer_bitcasts_ex(
    res: u32,
    cur_k: Kind,
    target_k: Kind,
    body: &[FInst],
    dead: &[bool],
    ix: &FnIndex,
    info: &ModInfo,
    touched: &HashSet<u32>,
    skip_self_store_var: Option<u32>,
) -> ConsumerInfo {
    let mut n_other = 0usize;
    let mut bc_drops = Vec::new();
    let mut bc_retarget = HashSet::new();
    let target_ty = info.kind_ty[target_k.idx()];
    let int_flip = cur_k.is_int() && target_k.is_int();
    if !ix.for_each_use(res, |ui| {
        if dead[ui] {
            return;
        }
        let u = &body[ui];
        if let Some(vid) = skip_self_store_var
            && u.op == OP_STORE
            && u.ops.len() == 2
            && u.ops[0] == vid
            && u.ops[1] == res
        {
            return;
        }
        if u.op == OP_BITCAST
            && u.ops.len() == 3
            && u.ops[2] == res
            && !info.decorated.contains(&u.ops[1])
            && !touched.contains(&u.ops[1])
        {
            if u.ops[0] == target_ty {
                bc_drops.push((ui, u.ops[1]));
            } else if info.ty_kind.contains_key(&u.ops[0]) {
                bc_retarget.insert(ui);
            } else {
                n_other += 1;
            }
        } else if int_flip && is_int_sign_ignoring_consumer(u.op) {
            bc_retarget.insert(ui);
        } else {
            super::bitcast_opt_blood::visit_uses_fast(u.op, &u.ops, |x| {
                if x == res {
                    n_other += 1;
                }
            });
        }
    }) {
        return ConsumerInfo { bc_drops, bc_retarget, n_other: 0 };
    }
    ConsumerInfo { bc_drops, bc_retarget, n_other }
}

fn phi_block_last_idx(idx: usize, body: &[FInst], dead: &[bool], ix: &FnIndex) -> usize {
    let bi = ix.inst_blk(idx);
    if bi == usize::MAX {
        return idx;
    }
    let (bs, be) = ix.block(bi);
    let mut last_phi = idx;
    for k in (bs + 1)..be {
        if !dead[k] {
            if body[k].op == OP_PHI {
                last_phi = k;
            } else {
                break;
            }
        }
    }
    last_phi
}

fn hoist_cast_after_idx(rhs: u32, body: &[FInst], dead: &[bool], ix: &FnIndex) -> Option<usize> {
    let di = ix.def_idx(rhs)?;
    if dead[di] || ix.inst_blk(di) == usize::MAX || body[di].op == OP_VARIABLE {
        return None;
    }
    if body[di].op == OP_PHI {
        Some(phi_block_last_idx(di, body, dead, ix))
    } else {
        Some(di)
    }
}

#[allow(clippy::too_many_arguments)]
fn retype_fn_vars(
    body: &mut [FInst],
    dead: &mut [bool],
    ix: &FnIndex,
    info: &mut ModInfo,
    alias: &mut HashMap<u32, u32>,
    touched: &mut HashSet<u32>,
    before: &mut HashMap<usize, Vec<FInst>>,
    after: &mut HashMap<usize, Vec<FInst>>,
    stats: &mut Stats,
    round_chg: &mut bool,
) {
    for vidx in 0..body.len() {
        if dead[vidx] || body[vidx].op != OP_VARIABLE {
            continue;
        }
        let vops = &body[vidx].ops;
        if (vops.len() != 3 && vops.len() != 4) || vops[2] != SC_FUNCTION {
            continue;
        }
        let (pty, vid) = (vops[0], vops[1]);
        if info.decorated.contains(&vid) || touched.contains(&vid) {
            continue;
        }
        let Some(&cur_k) = info.ptr_to_kind.get(&pty) else {
            continue;
        };
        let init = vops.get(3).copied();
        if let Some(init_id) = init
            && !info.consts.contains_key(&init_id)
        {
            continue;
        }
        let mut stores: Vec<(usize, u32)> = Vec::new();
        let mut loads: Vec<(usize, u32)> = Vec::new();
        let mut ok = true;
        let mut cands = [false; 3];
        if !ix.for_each_use(vid, |ui| {
            if !ok || dead[ui] {
                return;
            }
            let u = &body[ui];
            if u.op == OP_STORE && u.ops.len() == 2 && u.ops[0] == vid && u.ops[1] != vid {
                let rhs = u.ops[1];
                if !info.consts.contains_key(&rhs) && touched.contains(&rhs) {
                    ok = false;
                    return;
                }
                stores.push((ui, rhs));
                if let Some((_, _, dst_k, src_k)) = as_bitcast(rhs, body, dead, ix, info)
                    && dst_k == cur_k
                    && src_k != cur_k
                {
                    cands[src_k.idx()] = true;
                }
            } else if u.op == OP_LOAD
                && u.ops.len() == 3
                && u.ops[2] == vid
                && info.ty_kind.get(&u.ops[0]).copied() == Some(cur_k)
                && !info.decorated.contains(&u.ops[1])
                && !touched.contains(&u.ops[1])
            {
                let ld = u.ops[1];
                loads.push((ui, ld));
                ix.for_each_use(ld, |lui| {
                    if dead[lui] {
                        return;
                    }
                    let lu = &body[lui];
                    if lu.op == OP_BITCAST
                        && lu.ops.len() == 3
                        && lu.ops[2] == ld
                        && !info.decorated.contains(&lu.ops[1])
                        && !touched.contains(&lu.ops[1])
                        && let Some(&dk) = info.ty_kind.get(&lu.ops[0])
                        && dk != cur_k
                    {
                        cands[dk.idx()] = true;
                    }
                });
            } else {
                ok = false;
            }
        }) {
            continue;
        }
        if !ok || (stores.is_empty() && loads.is_empty()) {
            continue;
        }
        let load_ids: HashSet<u32> = loads.iter().map(|&(_, id)| id).collect();

        // Count how many times each RHS ID is stored into this variable.
        let mut rhs_in_var: HashMap<u32, usize> = HashMap::new();
        for &(_, rhs) in &stores {
            *rhs_in_var.entry(rhs).or_insert(0) += 1;
        }

        let mut best: Option<(Kind, i64)> = None;
        for cand_k in [Kind::I32, Kind::U32, Kind::F32] {
            if !cands[cand_k.idx()] || info.kind_ty[cand_k.idx()] == 0 {
                continue;
            }
            if let Some(init_id) = init
                && let Some(&(_, bits)) = info.consts.get(&init_id)
                && !can_const_cast(cand_k, bits)
            {
                continue;
            }
            let mut gain: i64 = 0;
            for (&rhs, &cnt) in &rhs_in_var {
                if load_ids.contains(&rhs) {
                    continue;
                }
                if let Some(&(_, bits)) = info.consts.get(&rhs) {
                    if !can_const_cast(cand_k, bits) {
                        gain -= 1;
                    }
                } else if let Some((_, src, dst_k, src_k)) = as_bitcast(rhs, body, dead, ix, info)
                    && dst_k == cur_k
                {
                    let sole = ix.use_count(rhs) == cnt;
                    if src_k == cand_k {
                        if sole {
                            gain += 1;
                        }
                    } else if let Some(&(_, bits)) = info.consts.get(&src)
                        && can_const_cast(cand_k, bits)
                        && sole
                    {
                        gain += 1;
                    } else if !sole {
                        gain -= 1;
                    }
                } else if cnt > 1 && hoist_cast_after_idx(rhs, body, dead, ix).is_some() {
                    gain -= 1;
                } else {
                    gain -= cnt as i64;
                }
            }
            for &(_, ld) in &loads {
                let ci = collect_consumer_bitcasts_ex(
                    ld,
                    cur_k,
                    cand_k,
                    body,
                    dead,
                    ix,
                    info,
                    touched,
                    Some(vid),
                );
                gain += ci.bc_drops.len() as i64 - i64::from(ci.n_other > 0);
            }
            if gain > 0 && best.is_none_or(|(_, bg)| gain > bg) {
                best = Some((cand_k, gain));
            }
        }

        let Some((target_k, _)) = best else {
            continue;
        };
        let Some(new_pty) = info.get_or_make_fn_ptr(target_k) else {
            continue;
        };
        let new_ty = info.kind_ty[target_k.idx()];
        let old_ty = info.kind_ty[cur_k.idx()];

        // Commit variable retype.
        body[vidx].ops[0] = new_pty;
        if let Some(init_id) = init {
            let bits = info.consts[&init_id].1;
            if let Some(new_init) = info.get_or_make_const(target_k, bits) {
                body[vidx].ops[3] = new_init;
            }
        }
        touched.insert(vid);

        // Rewrite stores. Cache constants, unwrapped bitcasts, and hoisted fallback casts.
        let mut store_mapped: HashMap<u32, u32> = HashMap::new();
        for (si, rhs) in stores {
            if load_ids.contains(&rhs) {
                // Self-copy: the load of `vid` is retyped to `target_k` in the load loop below.
                continue;
            }
            if let Some(&rep) = store_mapped.get(&rhs) {
                body[si].ops[1] = rep;
                continue;
            }
            let is_const = info.consts.contains_key(&rhs);
            if !is_const {
                touched.insert(rhs);
            }
            if let Some(&(_, bits)) = info.consts.get(&rhs) {
                if let Some(cid) = info.get_or_make_const(target_k, bits) {
                    store_mapped.insert(rhs, cid);
                    body[si].ops[1] = cid;
                } else {
                    let cast_id = info.alloc_id();
                    before
                        .entry(si)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, rhs] });
                    body[si].ops[1] = cast_id;
                }
            } else if let Some((bci, src, dst_k, src_k)) = as_bitcast(rhs, body, dead, ix, info)
                && dst_k == cur_k
            {
                let sole = ix.use_count(rhs) == rhs_in_var[&rhs];
                if src_k == target_k {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    if sole {
                        dead[bci] = true;
                    }
                    store_mapped.insert(rhs, src);
                    body[si].ops[1] = src;
                } else if sole
                    && let Some(&(_, bits)) = info.consts.get(&src)
                    && let Some(cid) = info.get_or_make_const(target_k, bits)
                {
                    dead[bci] = true;
                    store_mapped.insert(rhs, cid);
                    body[si].ops[1] = cid;
                } else if sole {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    dead[bci] = true;
                    let cast_id = info.alloc_id();
                    after
                        .entry(bci)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, src] });
                    store_mapped.insert(rhs, cast_id);
                    body[si].ops[1] = cast_id;
                } else if rhs_in_var[&rhs] > 1
                    && let Some(pos) = hoist_cast_after_idx(src, body, dead, ix)
                {
                    let cast_id = info.alloc_id();
                    after
                        .entry(pos)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, src] });
                    store_mapped.insert(rhs, cast_id);
                    body[si].ops[1] = cast_id;
                } else {
                    let cast_id = info.alloc_id();
                    before
                        .entry(si)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, src] });
                    body[si].ops[1] = cast_id;
                }
            } else if rhs_in_var[&rhs] > 1
                && let Some(pos) = hoist_cast_after_idx(rhs, body, dead, ix)
            {
                let cast_id = info.alloc_id();
                after
                    .entry(pos)
                    .or_default()
                    .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, rhs] });
                store_mapped.insert(rhs, cast_id);
                body[si].ops[1] = cast_id;
            } else {
                let cast_id = info.alloc_id();
                before
                    .entry(si)
                    .or_default()
                    .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, rhs] });
                body[si].ops[1] = cast_id;
            }
        }

        // Rewrite loads.
        for (li, ld) in loads {
            touched.insert(ld);
            body[li].ops[0] = new_ty;
            let ci = collect_consumer_bitcasts_ex(
                ld,
                cur_k,
                target_k,
                body,
                dead,
                ix,
                info,
                touched,
                Some(vid),
            );
            for (bci, bc_res) in ci.bc_drops {
                alias.insert(bc_res, ld);
                dead[bci] = true;
                touched.insert(bc_res);
            }
            for &bci in &ci.bc_retarget {
                touched.insert(body[bci].ops[1]);
            }
            if ci.n_other > 0 {
                let back_id = info.alloc_id();
                after
                    .entry(li)
                    .or_default()
                    .push(FInst { op: OP_BITCAST, ops: vec![old_ty, back_id, ld] });
                rewrite_remaining_uses_ex(ld, back_id, li, body, dead, ix, Some(vid), &ci.bc_retarget);
            }
        }

        stats.retyped_vars += 1;
        *round_chg = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn retype_int_ops(
    body: &mut [FInst],
    dead: &mut [bool],
    ix: &FnIndex,
    info: &mut ModInfo,
    alias: &mut HashMap<u32, u32>,
    touched: &mut HashSet<u32>,
    before: &mut HashMap<usize, Vec<FInst>>,
    after: &mut HashMap<usize, Vec<FInst>>,
    stats: &mut Stats,
    round_chg: &mut bool,
) {
    for idx in 0..body.len() {
        if dead[idx] {
            continue;
        }
        let op = body[idx].op;
        let len = body[idx].ops.len();
        let is_eq = is_int_eq_op(op, len);
        let is_arith = is_int_sign_neutral_op(op, len);
        let is_shift = is_int_shift_op(op, len);
        if !is_eq && !is_arith && !is_shift {
            continue;
        }
        let op_end = if is_shift { 3 } else { len };
        let res = body[idx].ops[1];
        if touched.contains(&res) || info.decorated.contains(&res) {
            continue;
        }
        let Some(cur_k) = kind_of(body[idx].ops[2], ix, info) else {
            continue;
        };
        if !cur_k.is_int() {
            continue;
        }
        if (is_arith || is_shift) && info.ty_kind.get(&body[idx].ops[0]).copied() != Some(cur_k) {
            continue;
        }
        if !is_shift && len == 4 && kind_of(body[idx].ops[3], ix, info) != Some(cur_k) {
            continue;
        }
        let target_k = cur_k.flip_int();
        let new_ty = info.kind_ty[target_k.idx()];
        let old_ty = info.kind_ty[cur_k.idx()];
        if new_ty == 0 {
            continue;
        }
        // Skip if any non-constant retyped operand is already touched.
        if body[idx].ops[2..op_end]
            .iter()
            .any(|id| !info.consts.contains_key(id) && touched.contains(id))
        {
            continue;
        }

        let mut op_cnt: HashMap<u32, usize> = HashMap::new();
        for &a in &body[idx].ops[2..op_end] {
            *op_cnt.entry(a).or_insert(0) += 1;
        }
        let mut gain: i64 = 0;
        for (&a, &cnt) in &op_cnt {
            if info.consts.contains_key(&a) {
                continue;
            }
            if let Some((_, src, dk, sk)) = as_bitcast(a, body, dead, ix, info)
                && dk == cur_k
            {
                let sole = ix.use_count(a) == cnt;
                if sk == target_k {
                    if sole {
                        gain += 1;
                    }
                } else if let Some(&(_, bits)) = info.consts.get(&src)
                    && can_const_cast(target_k, bits)
                    && sole
                {
                    gain += 1;
                } else if !sole {
                    gain -= 1;
                }
            } else {
                gain -= 1;
            }
        }
        let ci = if is_arith || is_shift {
            collect_consumer_bitcasts(res, cur_k, target_k, body, dead, ix, info, touched)
        } else {
            ConsumerInfo { bc_drops: Vec::new(), bc_retarget: HashSet::new(), n_other: 0 }
        };
        gain += ci.bc_drops.len() as i64 - i64::from(ci.n_other > 0);
        if gain <= 0 {
            continue;
        }

        // Commit retype.
        if is_arith || is_shift {
            body[idx].ops[0] = new_ty;
        }
        touched.insert(res);
        let mut mapped: HashMap<u32, u32> = HashMap::new();
        for k in 2..op_end {
            let a = body[idx].ops[k];
            if let Some(&rep) = mapped.get(&a) {
                body[idx].ops[k] = rep;
                continue;
            }
            if !info.consts.contains_key(&a) {
                touched.insert(a);
            }
            let rep = if let Some(&(_, bits)) = info.consts.get(&a) {
                info.get_or_make_const(target_k, bits).unwrap_or(a)
            } else if let Some((bci, src, dk, sk)) = as_bitcast(a, body, dead, ix, info)
                && dk == cur_k
            {
                let sole = ix.use_count(a) == op_cnt[&a];
                if sk == target_k {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    if sole {
                        dead[bci] = true;
                    }
                    src
                } else if sole
                    && let Some(&(_, bits)) = info.consts.get(&src)
                    && let Some(cid) = info.get_or_make_const(target_k, bits)
                {
                    dead[bci] = true;
                    cid
                } else if sole {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    dead[bci] = true;
                    let cast_id = info.alloc_id();
                    after
                        .entry(bci)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, src] });
                    cast_id
                } else {
                    let cast_id = info.alloc_id();
                    before
                        .entry(idx)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, a] });
                    cast_id
                }
            } else {
                let cast_id = info.alloc_id();
                before
                    .entry(idx)
                    .or_default()
                    .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, a] });
                cast_id
            };
            mapped.insert(a, rep);
            body[idx].ops[k] = rep;
        }
        if is_arith || is_shift {
            for (bci, bc_res) in ci.bc_drops {
                alias.insert(bc_res, res);
                dead[bci] = true;
                touched.insert(bc_res);
            }
            for &bci in &ci.bc_retarget {
                touched.insert(body[bci].ops[1]);
            }
            if ci.n_other > 0 {
                let back_id = info.alloc_id();
                after
                    .entry(idx)
                    .or_default()
                    .push(FInst { op: OP_BITCAST, ops: vec![old_ty, back_id, res] });
                rewrite_remaining_uses(res, back_id, idx, body, dead, ix, &ci.bc_retarget);
            }
        }
        stats.retyped_int_ops += 1;
        *round_chg = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn retype_selects(
    body: &mut [FInst],
    dead: &mut [bool],
    ix: &FnIndex,
    info: &mut ModInfo,
    alias: &mut HashMap<u32, u32>,
    touched: &mut HashSet<u32>,
    before: &mut HashMap<usize, Vec<FInst>>,
    after: &mut HashMap<usize, Vec<FInst>>,
    stats: &mut Stats,
    round_chg: &mut bool,
) {
    for idx in 0..body.len() {
        if dead[idx] || body[idx].op != OP_SELECT || body[idx].ops.len() != 5 {
            continue;
        }
        let (old_ty, res, tv, fv) = (
            body[idx].ops[0],
            body[idx].ops[1],
            body[idx].ops[3],
            body[idx].ops[4],
        );
        if info.decorated.contains(&res)
            || touched.contains(&res)
            || (!info.consts.contains_key(&tv) && touched.contains(&tv))
            || (!info.consts.contains_key(&fv) && touched.contains(&fv))
        {
            continue;
        }
        let Some(&cur_k) = info.ty_kind.get(&old_ty) else {
            continue;
        };
        let mut cands = [false; 3];
        for arm in [tv, fv] {
            if let Some((_, _, dk, sk)) = as_bitcast(arm, body, dead, ix, info)
                && dk == cur_k
                && sk != cur_k
            {
                cands[sk.idx()] = true;
            }
        }
        ix.for_each_use(res, |ui| {
            if dead[ui] {
                return;
            }
            let u = &body[ui];
            if u.op == OP_BITCAST
                && u.ops.len() == 3
                && u.ops[2] == res
                && !info.decorated.contains(&u.ops[1])
                && !touched.contains(&u.ops[1])
                && let Some(&dk) = info.ty_kind.get(&u.ops[0])
                && dk != cur_k
            {
                cands[dk.idx()] = true;
            }
        });

        let mut arm_cnt: HashMap<u32, usize> = HashMap::new();
        *arm_cnt.entry(tv).or_insert(0) += 1;
        *arm_cnt.entry(fv).or_insert(0) += 1;

        let mut best: Option<(Kind, i64)> = None;
        for cand_k in [Kind::I32, Kind::U32, Kind::F32] {
            if !cands[cand_k.idx()] || info.kind_ty[cand_k.idx()] == 0 {
                continue;
            }
            let mut gain: i64 = 0;
            for (&a, &cnt) in &arm_cnt {
                if let Some(&(_, bits)) = info.consts.get(&a) {
                    if !can_const_cast(cand_k, bits) {
                        gain -= 1;
                    }
                } else if let Some((_, src, dk, sk)) = as_bitcast(a, body, dead, ix, info)
                    && dk == cur_k
                {
                    let sole = ix.use_count(a) == cnt;
                    if sk == cand_k {
                        if sole {
                            gain += 1;
                        }
                    } else if let Some(&(_, bits)) = info.consts.get(&src)
                        && can_const_cast(cand_k, bits)
                        && sole
                    {
                        gain += 1;
                    } else if !sole {
                        gain -= 1;
                    }
                } else {
                    gain -= 1;
                }
            }
            let ci = collect_consumer_bitcasts(res, cur_k, cand_k, body, dead, ix, info, touched);
            gain += ci.bc_drops.len() as i64 - i64::from(ci.n_other > 0);
            if gain > 0 && best.is_none_or(|(_, bg)| gain > bg) {
                best = Some((cand_k, gain));
            }
        }
        let Some((target_k, _)) = best else {
            continue;
        };
        let new_ty = info.kind_ty[target_k.idx()];
        body[idx].ops[0] = new_ty;
        touched.insert(res);
        let mut mapped: HashMap<u32, u32> = HashMap::new();
        for k in 3..5 {
            let a = body[idx].ops[k];
            if let Some(&rep) = mapped.get(&a) {
                body[idx].ops[k] = rep;
                continue;
            }
            if !info.consts.contains_key(&a) {
                touched.insert(a);
            }
            let rep = if let Some(&(_, bits)) = info.consts.get(&a) {
                if let Some(cid) = info.get_or_make_const(target_k, bits) {
                    cid
                } else {
                    let cast_id = info.alloc_id();
                    before
                        .entry(idx)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, a] });
                    cast_id
                }
            } else if let Some((bci, src, dk, sk)) = as_bitcast(a, body, dead, ix, info)
                && dk == cur_k
            {
                let sole = ix.use_count(a) == arm_cnt[&a];
                if sk == target_k {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    if sole {
                        dead[bci] = true;
                    }
                    src
                } else if sole
                    && let Some(&(_, bits)) = info.consts.get(&src)
                    && let Some(cid) = info.get_or_make_const(target_k, bits)
                {
                    dead[bci] = true;
                    cid
                } else if sole {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    dead[bci] = true;
                    let cast_id = info.alloc_id();
                    after
                        .entry(bci)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, src] });
                    cast_id
                } else {
                    let cast_id = info.alloc_id();
                    before
                        .entry(idx)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, a] });
                    cast_id
                }
            } else {
                let cast_id = info.alloc_id();
                before
                    .entry(idx)
                    .or_default()
                    .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, a] });
                cast_id
            };
            mapped.insert(a, rep);
            body[idx].ops[k] = rep;
        }
        let ci = collect_consumer_bitcasts(res, cur_k, target_k, body, dead, ix, info, touched);
        for (bci, bc_res) in ci.bc_drops {
            alias.insert(bc_res, res);
            dead[bci] = true;
            touched.insert(bc_res);
        }
        for &bci in &ci.bc_retarget {
            touched.insert(body[bci].ops[1]);
        }
        if ci.n_other > 0 {
            let back_id = info.alloc_id();
            after
                .entry(idx)
                .or_default()
                .push(FInst { op: OP_BITCAST, ops: vec![old_ty, back_id, res] });
            rewrite_remaining_uses(res, back_id, idx, body, dead, ix, &ci.bc_retarget);
        }
        stats.retyped_selects += 1;
        *round_chg = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn retype_phis(
    body: &mut [FInst],
    dead: &mut [bool],
    ix: &FnIndex,
    info: &mut ModInfo,
    alias: &mut HashMap<u32, u32>,
    touched: &mut HashSet<u32>,
    before: &mut HashMap<usize, Vec<FInst>>,
    after: &mut HashMap<usize, Vec<FInst>>,
    stats: &mut Stats,
    round_chg: &mut bool,
) {
    for idx in 0..body.len() {
        if dead[idx] || body[idx].op != OP_PHI {
            continue;
        }
        let len = body[idx].ops.len();
        if len < 4 || !(len - 2).is_multiple_of(2) {
            continue;
        }
        let (old_ty, res) = (body[idx].ops[0], body[idx].ops[1]);
        if info.decorated.contains(&res) || touched.contains(&res) {
            continue;
        }
        let Some(&cur_k) = info.ty_kind.get(&old_ty) else {
            continue;
        };
        let bi = ix.inst_blk(idx);
        if bi == usize::MAX {
            continue;
        }
        let (bs, _be) = ix.block(bi);
        let my_label = body[bs].ops[0];
        let last_phi = phi_block_last_idx(idx, body, dead, ix);
        // Check if any incoming value is touched or any predecessor block is missing.
        let mut ok = true;
        let mut cands = [false; 3];
        let mut inc_cnt: HashMap<u32, usize> = HashMap::new();
        for pair in body[idx].ops[2..].as_chunks::<2>().0.iter() {
            let (val, pred_lbl) = (pair[0], pair[1]);
            if ix.label_to_blk(pred_lbl).is_none() {
                ok = false;
                break;
            }
            if val != res && !info.consts.contains_key(&val) && touched.contains(&val) {
                ok = false;
                break;
            }
            *inc_cnt.entry(val).or_insert(0) += 1;
            if let Some((_, _, dk, sk)) = as_bitcast(val, body, dead, ix, info)
                && dk == cur_k
                && sk != cur_k
            {
                cands[sk.idx()] = true;
            }
        }
        if !ok {
            continue;
        }
        // If another OpPhi in the SAME block reads `res` via a self-edge `my_label -> my_label`,
        // inserting a fallback bitcast after `last_phi` would not dominate that OpPhi. Skip.
        let self_edge_consumer = ix.any_use(res, |ui| {
            ui != idx
                && !dead[ui]
                && ix.inst_blk(ui) == bi
                && body[ui].op == OP_PHI
                && body[ui].ops[2..]
                    .as_chunks::<2>().0.iter()
                    .any(|p| p[0] == res && p[1] == my_label)
        });
        ix.for_each_use(res, |ui| {
            if dead[ui] {
                return;
            }
            let u = &body[ui];
            if u.op == OP_BITCAST
                && u.ops.len() == 3
                && u.ops[2] == res
                && !info.decorated.contains(&u.ops[1])
                && !touched.contains(&u.ops[1])
                && let Some(&dk) = info.ty_kind.get(&u.ops[0])
                && dk != cur_k
            {
                cands[dk.idx()] = true;
            }
        });

        let mut best: Option<(Kind, i64)> = None;
        for cand_k in [Kind::I32, Kind::U32, Kind::F32] {
            if !cands[cand_k.idx()] || info.kind_ty[cand_k.idx()] == 0 {
                continue;
            }
            let ci = collect_consumer_bitcasts(res, cur_k, cand_k, body, dead, ix, info, touched);
            if ci.n_other > 0 && self_edge_consumer {
                continue;
            }
            let mut gain: i64 = 0;
            let mut seen_bc_saved: HashSet<u32> = HashSet::new();
            let mut seen_edge_cast: HashSet<(u32, u32)> = HashSet::new();
            for pair in body[idx].ops[2..].as_chunks::<2>().0.iter() {
                let (val, pred_lbl) = (pair[0], pair[1]);
                if val == res {
                    continue;
                }
                if let Some(&(_, bits)) = info.consts.get(&val) {
                    if !can_const_cast(cand_k, bits) && seen_edge_cast.insert((val, pred_lbl)) {
                        gain -= 1;
                    }
                } else if let Some((_, src, dk, sk)) = as_bitcast(val, body, dead, ix, info)
                    && dk == cur_k
                {
                    let sole = ix.use_count(val) == inc_cnt[&val];
                    if sk == cand_k {
                        if sole && seen_bc_saved.insert(val) {
                            gain += 1;
                        }
                    } else if let Some(&(_, bits)) = info.consts.get(&src)
                        && can_const_cast(cand_k, bits)
                        && sole
                    {
                        if seen_bc_saved.insert(val) {
                            gain += 1;
                        }
                    } else if !sole && seen_edge_cast.insert((val, pred_lbl)) {
                        gain -= 1;
                    }
                } else if seen_edge_cast.insert((val, pred_lbl)) {
                    gain -= 1;
                }
            }
            gain += ci.bc_drops.len() as i64 - i64::from(ci.n_other > 0);
            if gain > 0 && best.is_none_or(|(_, bg)| gain > bg) {
                best = Some((cand_k, gain));
            }
        }
        let Some((target_k, _)) = best else {
            continue;
        };
        let new_ty = info.kind_ty[target_k.idx()];
        body[idx].ops[0] = new_ty;
        touched.insert(res);

        let mut bc_mapped: HashMap<u32, u32> = HashMap::new();
        let mut edge_cast: HashMap<(u32, u32), u32> = HashMap::new();
        for k in (2..len).step_by(2) {
            let (val, pred_lbl) = (body[idx].ops[k], body[idx].ops[k + 1]);
            if val == res {
                continue;
            }
            if let Some(&rep) = bc_mapped.get(&val) {
                body[idx].ops[k] = rep;
                continue;
            }
            if !info.consts.contains_key(&val) {
                touched.insert(val);
            }
            if let Some(&(_, bits)) = info.consts.get(&val) {
                if let Some(cid) = info.get_or_make_const(target_k, bits) {
                    bc_mapped.insert(val, cid);
                    body[idx].ops[k] = cid;
                } else {
                    let cast_id = *edge_cast.entry((val, pred_lbl)).or_insert_with(|| {
                        let cid = info.alloc_id();
                        let pos = merge_insert_idx(body, ix.block(ix.label_to_blk(pred_lbl).unwrap()));
                        before
                            .entry(pos)
                            .or_default()
                            .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cid, val] });
                        cid
                    });
                    body[idx].ops[k] = cast_id;
                }
            } else if let Some((bci, src, dk, sk)) = as_bitcast(val, body, dead, ix, info)
                && dk == cur_k
            {
                let sole = ix.use_count(val) == inc_cnt[&val];
                if sk == target_k {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    if sole {
                        dead[bci] = true;
                    }
                    bc_mapped.insert(val, src);
                    body[idx].ops[k] = src;
                } else if sole
                    && let Some(&(_, bits)) = info.consts.get(&src)
                    && let Some(cid) = info.get_or_make_const(target_k, bits)
                {
                    dead[bci] = true;
                    bc_mapped.insert(val, cid);
                    body[idx].ops[k] = cid;
                } else if sole {
                    if !info.consts.contains_key(&src) {
                        touched.insert(src);
                    }
                    dead[bci] = true;
                    let cast_id = info.alloc_id();
                    after
                        .entry(bci)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cast_id, src] });
                    bc_mapped.insert(val, cast_id);
                    body[idx].ops[k] = cast_id;
                } else {
                    let cast_id = *edge_cast.entry((val, pred_lbl)).or_insert_with(|| {
                        let cid = info.alloc_id();
                        let pos = merge_insert_idx(body, ix.block(ix.label_to_blk(pred_lbl).unwrap()));
                        before
                            .entry(pos)
                            .or_default()
                            .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cid, val] });
                        cid
                    });
                    body[idx].ops[k] = cast_id;
                }
            } else {
                let cast_id = *edge_cast.entry((val, pred_lbl)).or_insert_with(|| {
                    let cid = info.alloc_id();
                    let pos = merge_insert_idx(body, ix.block(ix.label_to_blk(pred_lbl).unwrap()));
                    before
                        .entry(pos)
                        .or_default()
                        .push(FInst { op: OP_BITCAST, ops: vec![new_ty, cid, val] });
                    cid
                });
                body[idx].ops[k] = cast_id;
            }
        }
        let ci = collect_consumer_bitcasts(res, cur_k, target_k, body, dead, ix, info, touched);
        for (bci, bc_res) in ci.bc_drops {
            alias.insert(bc_res, res);
            dead[bci] = true;
            touched.insert(bc_res);
        }
        for &bci in &ci.bc_retarget {
            touched.insert(body[bci].ops[1]);
        }
        if ci.n_other > 0 {
            let back_id = info.alloc_id();
            after
                .entry(last_phi)
                .or_default()
                .push(FInst { op: OP_BITCAST, ops: vec![old_ty, back_id, res] });
            rewrite_remaining_uses(res, back_id, idx, body, dead, ix, &ci.bc_retarget);
        }
        stats.retyped_phis += 1;
        *round_chg = true;
    }
}

fn merge_insert_idx(body: &[FInst], (bs, be): (usize, usize)) -> usize {
    if be >= bs + 2 && matches!(body[be - 2].op, OP_SELECTION_MERGE | OP_LOOP_MERGE) {
        be - 2
    } else {
        be.saturating_sub(1).max(bs + 1)
    }
}

/// Rewrites every still-live use of `old` to `new_id`, skipping `def_idx` itself
/// (so a self-referencing `OpPhi` keeps referencing `old`) and `skip_idxs`.
fn rewrite_remaining_uses(
    old: u32,
    new_id: u32,
    def_idx: usize,
    body: &mut [FInst],
    dead: &[bool],
    ix: &FnIndex,
    skip_idxs: &HashSet<usize>,
) {
    rewrite_remaining_uses_ex(old, new_id, def_idx, body, dead, ix, None, skip_idxs);
}

#[allow(clippy::too_many_arguments)]
fn rewrite_remaining_uses_ex(
    old: u32,
    new_id: u32,
    def_idx: usize,
    body: &mut [FInst],
    dead: &[bool],
    ix: &FnIndex,
    skip_self_store_var: Option<u32>,
    skip_idxs: &HashSet<usize>,
) {
    ix.for_each_use(old, |ui| {
        if dead[ui] || ui == def_idx || skip_idxs.contains(&ui) {
            return;
        }
        let fi = &mut body[ui];
        if let Some(vid) = skip_self_store_var
            && fi.op == OP_STORE
            && fi.ops.len() == 2
            && fi.ops[0] == vid
            && fi.ops[1] == old
        {
            return;
        }
        rewrite_uses_sw(fi.op, &mut fi.ops, |id| if id == old { new_id } else { id });
    });
}

fn sweep_dead_bitcasts(body: &[FInst], dead: &mut [bool], info: &ModInfo) -> usize {
    let mut use_count: HashMap<u32, usize> = HashMap::new();
    for (idx, fi) in body.iter().enumerate() {
        if dead[idx] {
            continue;
        }
        super::bitcast_opt_blood::visit_uses_fast(fi.op, &fi.ops, |id| {
            *use_count.entry(id).or_insert(0) += 1;
        });
    }
    let mut dropped = 0usize;
    loop {
        let mut chg = false;
        for (idx, fi) in body.iter().enumerate() {
            if dead[idx] || fi.op != OP_BITCAST || fi.ops.len() != 3 {
                continue;
            }
            let res = fi.ops[1];
            if info.decorated.contains(&res) {
                continue;
            }
            if use_count.get(&res).copied().unwrap_or(0) == 0 {
                dead[idx] = true;
                dropped += 1;
                chg = true;
                super::bitcast_opt_blood::visit_uses_fast(fi.op, &fi.ops, |id| {
                    if let Some(c) = use_count.get_mut(&id) {
                        *c = c.saturating_sub(1);
                    }
                });
            }
        }
        if !chg {
            break;
        }
    }
    dropped
}

fn apply_edits(
    body: &mut Vec<FInst>,
    dead: &[bool],
    alias: &HashMap<u32, u32>,
    before: &HashMap<usize, Vec<FInst>>,
    after: &HashMap<usize, Vec<FInst>>,
) {
    let mut out = Vec::with_capacity(body.len());
    for (idx, mut fi) in body.drain(..).enumerate() {
        if let Some(ins) = before.get(&idx) {
            for n in ins {
                let mut c = n.clone();
                if !alias.is_empty() {
                    rewrite_uses_sw(c.op, &mut c.ops, |id| resolve_alias(alias, id));
                }
                out.push(c);
            }
        }
        if !dead[idx] {
            if !alias.is_empty() {
                rewrite_uses_sw(fi.op, &mut fi.ops, |id| resolve_alias(alias, id));
            }
            out.push(fi);
        }
        if let Some(ins) = after.get(&idx) {
            for n in ins {
                let mut c = n.clone();
                if !alias.is_empty() {
                    rewrite_uses_sw(c.op, &mut c.ops, |id| resolve_alias(alias, id));
                }
                out.push(c);
            }
        }
    }
    *body = out;
}

/// Applies [`run`] in place under `VICTORY_GUARD_COALESCE`, then runs pure SSA cleanup.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !super::guard_coalesce::enabled() {
        return;
    }
    let Some(mut cur) = run(spirv) else {
        return;
    };
    if let Some(next) = super::bool_select_opt::run(&cur) {
        cur = next;
    }
    if let Some(next) = super::guard_coalesce::pure_dce(&cur) {
        cur = next;
    }
    *spirv = cur;
}

/// Runs exact 32-bit `OpBitcast` elimination and type propagation on raw SPIR-V bytes.
pub(crate) fn run(spirv: &[u8]) -> Option<Vec<u8>> {
    run_stats(spirv).map(|(b, _)| b)
}

#[cfg(test)]
pub(super) fn run_with_stats(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_stats(spirv)
}

fn run_stats(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(spirv)?;
    if w[0] != victory_spirv::MAGIC {
        return None;
    }
    let mut info = scan_mod(&w, &insts, w[3]);
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }

    let mut fn_bodies: Vec<Vec<FInst>> = Vec::with_capacity(fns.len());
    let mut stats = Stats::default();
    let mut any = false;
    for &(fs, fe) in &fns {
        let mut body: Vec<FInst> = insts[fs..=fe]
            .iter()
            .map(|&i| FInst { op: i.op, ops: ops_of(&w, i).to_vec() })
            .collect();
        if opt_fn(&mut body, &mut info, &mut stats) {
            any = true;
        }
        fn_bodies.push(body);
    }
    if !any && !stats.any() {
        return None;
    }

    // Collect deleted result IDs so any `OpName` targeting them is dropped cleanly.
    let mut live_ids: HashSet<u32> = HashSet::new();
    for b in &fn_bodies {
        for fi in b {
            if let Some(Some(di)) = defined_id_index(fi.op as u16)
                && let Some(&id) = fi.ops.get(di)
            {
                live_ids.insert(id);
            }
        }
    }
    let mut orig_fn_ids: HashSet<u32> = HashSet::new();
    for &(fs, fe) in &fns {
        for &i in &insts[fs..=fe] {
            if let Some(id) = def_id(&w, i) {
                orig_fn_ids.insert(id);
            }
        }
    }

    let mut out = Vec::with_capacity(w.len() + info.new_globals.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = info.bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == info.first_fn_inst {
            for g in &info.new_globals {
                out.extend_from_slice(g);
            }
            break;
        }
        if super::guard_spv::is_id_annotation(i.op) {
            let o = ops_of(&w, i);
            if !o.is_empty() && orig_fn_ids.contains(&o[0]) && !live_ids.contains(&o[0]) {
                continue;
            }
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    for body in &fn_bodies {
        for fi in body {
            out.push((((fi.ops.len() + 1) as u32) << 16) | fi.op);
            out.extend_from_slice(&fi.ops);
        }
    }
    Some((to_bytes(&out), stats))
}
