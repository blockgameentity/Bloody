//! Cross-block wave64 ballot / `s_ff1_i32_b64` reuse (`VICTORY_LANE_FF1_REUSE`, default off; `=1` on, `=0` off, `=auto` = `lane_auto.rs`; keyed).
//!
//! `lane_batch.rs` only eliminates duplicate `Ballot(%cond)` exchanges within a single basic block, and never
//! reuses a ballot for `s_ff1_i32_b64 exec` (`wave_first_set` in `lane_rendezvous.rs`). After `mem2reg` and `gvn`
//! (`post_licm.rs`), the exact same SSA `%cond` often feeds a dominating `Ballot(%cond)` exchange and one or more
//! dominated `FF1(Ballot(%cond))` or duplicate `Ballot(%cond)` exchanges (for example `8301c3da` inside its hot
//! scalarization loop, `52ca6a87`, `f154ff53`, and `9c6a0916`).
//!
//! Given a dominating wave64 ballot exchange `B` for `%cond` yielding `(own, peer)`:
//! - `lo32 = is_half0 ? own : peer`, `hi32 = is_half0 ? peer : own`
//! - `FF1(lo32, hi32)`:
//!   `lo_lsb = FindILsb(bitcast<i32>(lo32))`, `hi_lsb = FindILsb(bitcast<i32>(hi32))`,
//!   `ff1 = (lo_lsb == -1) ? ((hi_lsb == -1) ? -1 : hi_lsb + 32) : lo_lsb`
//! - Duplicate `Ballot(%cond)`: `peer` equals `B`'s loaded peer word directly.
//!
//! Whenever at least one exchange is removed in a function, **every** surviving `wg_array` exchange in that
//! function gets fresh `OpAccessChain`s and is re-banked with a fresh `Function` variable `%xphase_new`
//! (initialized to `0` at entry; `p = load; store p + 1; bank = (p & 1) * wave_bank_size`). This prevents bank
//! collisions across loops/branches and avoids stale shared `OpAccessChain` pointers created by `mem2reg`/`gvn`.

use std::collections::BTreeMap;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::dominators_with_idom;
use super::cfg_graph::{bit_is_set, reachable_from_entry, reachable_preds};

const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_BITCAST: u32 = 124;
const OP_IADD: u32 = 128;
const OP_IMUL: u32 = 132;
const OP_LOGICAL_AND: u32 = 167;
const OP_SELECT: u32 = 169;
const OP_IEQUAL: u32 = 170;
const OP_INOT_EQUAL: u32 = 171;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_BIT_FIELD_U_EXTRACT: u32 = 203;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_KILL: u32 = 252;
const OP_RETURN: u32 = 253;
const OP_RETURN_VALUE: u32 = 254;
const OP_UNREACHABLE: u32 = 255;
const OP_GROUP_BALLOT: u32 = 339;

const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const DECORATION_BUILTIN: u32 = 11;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BARRIER_SEM_ACQREL_WG: u32 = 0x108;
const GLSL_FIND_ILSB: u32 = 73;

/// Summary counts from [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) barriers_before: usize,
    pub(crate) barriers_after: usize,
    pub(crate) ff1_reused: usize,
    pub(crate) dup_ballots: usize,
    /// The most removed exchanges one ballot answers on one path, without the repeats inside one block that
    /// `lane_batch` joins by itself (`lane_auto.rs`).
    pub(crate) on_one_path: usize,
}

/// Whether `VICTORY_LANE_FF1_REUSE` is enabled (default off; `1`, `on`, `true` = on, `0` / unset = off,
/// `auto` = only in programs of the shape in `lane_auto.rs`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_LANE_FF1_REUSE")
        .and_then(|v| v.into_string().ok())
        .is_some_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
        })
        || super::lane_auto::on("VICTORY_LANE_FF1_REUSE")
        || super::wave_barrier_opt::enabled()
}

/// Applies `lane_ff1_reuse` in place when [`enabled`].
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some((out, stats)) = run(spirv) {
        tracing::debug!(
            barriers_before = stats.barriers_before,
            barriers_after = stats.barriers_after,
            ff1_reused = stats.ff1_reused,
            dup_ballots = stats.dup_ballots,
            "lane_ff1_reuse finished"
        );
        *spirv = out;
    }
}

#[derive(Clone, Debug)]
struct Inst {
    op: u32,
    ops: Vec<u32>,
}

impl Inst {
    fn def(&self) -> Option<u32> {
        match defined_id_index(self.op as u16) {
            Some(Some(di)) => self.ops.get(di).copied(),
            _ => None,
        }
    }

    fn push_words(&self, out: &mut Vec<u32>) {
        let wc = (self.ops.len() + 1) as u32;
        out.push((wc << 16) | self.op);
        out.extend_from_slice(&self.ops);
    }
}

fn parse_module(bytes: &[u8]) -> Option<([u32; 5], Vec<Inst>)> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words[0] != victory_spirv::MAGIC {
        return None;
    }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if wc == 0 || at + wc > words.len() {
            return None;
        }
        insts.push(Inst { op, ops: words[at + 1..at + wc].to_vec() });
        at += wc;
    }
    Some((header, insts))
}

fn encode_module(mut header: [u32; 5], insts: &[Inst], bound: u32) -> Vec<u8> {
    header[3] = bound;
    let mut words = Vec::with_capacity(insts.len() * 4 + 5);
    words.extend_from_slice(&header);
    for inst in insts {
        inst.push_words(&mut words);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn decode_spirv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

struct ModuleCtx {
    bound: u32,
    bool_ty: u32,
    u32_ty: u32,
    i32_ty: u32,
    glsl_ext: u32,
    ptr_wg_u32: u32,
    ptr_fn_u32: u32,
    u32_consts: HashMap<u32, u32>,
    i32_consts: HashMap<u32, u32>,
    const_val_u32: HashMap<u32, u32>,
    const_val_i32: HashMap<u32, u32>,
    new_consts: Vec<Inst>,
    local_idx_var: u32,
    wg_array: u32,
    wave_bank_size: u32,
    int_32_types: HashSet<u32>,
    int_64_types: HashSet<u32>,
}

impl ModuleCtx {
    fn next_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.next_id();
        self.new_consts.push(Inst { op: OP_CONSTANT, ops: vec![self.u32_ty, id, val] });
        self.u32_consts.insert(val, id);
        self.const_val_u32.insert(id, val);
        id
    }

    fn const_i32(&mut self, val: i32) -> Option<u32> {
        if self.i32_ty == 0 {
            return None;
        }
        let bits = val as u32;
        if let Some(&id) = self.i32_consts.get(&bits) {
            return Some(id);
        }
        let id = self.next_id();
        self.new_consts.push(Inst { op: OP_CONSTANT, ops: vec![self.i32_ty, id, bits] });
        self.i32_consts.insert(bits, id);
        self.const_val_i32.insert(id, bits);
        Some(id)
    }

    fn is_u32_const(&self, id: u32, val: u32) -> bool {
        self.const_val_u32.get(&id) == Some(&val)
    }

    fn is_i32_const(&self, id: u32, val: i32) -> bool {
        self.const_val_i32.get(&id) == Some(&(val as u32))
    }

    fn emit(&mut self, op: u32, ty: u32, args: &[u32]) -> (u32, Inst) {
        let id = self.next_id();
        let mut ops = Vec::with_capacity(args.len() + 2);
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(args);
        (id, Inst { op, ops })
    }
}

fn is_wg_barrier(inst: &Inst, ctx: &ModuleCtx) -> bool {
    inst.op == OP_CONTROL_BARRIER
        && inst.ops.len() == 3
        && ctx.is_u32_const(inst.ops[0], 2)
        && ctx.is_u32_const(inst.ops[1], 2)
        && ctx.is_u32_const(inst.ops[2], BARRIER_SEM_ACQREL_WG)
}

fn is_bank_expr(id: u32, half: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> bool {
    if ctx.is_u32_const(id, 0) || ctx.is_u32_const(id, half) {
        return true;
    }
    let Some(i) = defs.get(&id) else { return false };
    let parity = if i.op == OP_IMUL && i.ops.len() == 4 {
        if ctx.is_u32_const(i.ops[3], half) {
            Some(i.ops[2])
        } else if ctx.is_u32_const(i.ops[2], half) {
            Some(i.ops[3])
        } else {
            None
        }
    } else if i.op == OP_SHIFT_LEFT_LOGICAL && i.ops.len() == 4 && half.is_power_of_two() {
        ctx.is_u32_const(i.ops[3], half.trailing_zeros()).then_some(i.ops[2])
    } else {
        None
    };
    let Some(p) = parity else { return false };
    let Some(pi) = defs.get(&p) else { return false };
    pi.op == OP_BITWISE_AND
        && pi.ops.len() == 4
        && (ctx.is_u32_const(pi.ops[3], 1) || ctx.is_u32_const(pi.ops[2], 1))
}

fn detect_context(header: &[u32; 5], insts: &[Inst]) -> Option<ModuleCtx> {
    let mut bool_ty = 0;
    let mut u32_ty = 0;
    let mut i32_ty = 0;
    let mut glsl_ext = 0;
    let mut u32_consts: HashMap<u32, u32> = HashMap::default();
    let mut i32_consts: HashMap<u32, u32> = HashMap::default();
    let mut const_val_u32: HashMap<u32, u32> = HashMap::default();
    let mut const_val_i32: HashMap<u32, u32> = HashMap::default();
    let mut ptr_ty_info: HashMap<u32, (u32, u32)> = HashMap::default();
    let mut arr_info: HashMap<u32, (u32, u32)> = HashMap::default();
    let mut wg_vars: Vec<(u32, u32)> = Vec::new();
    let mut local_idx_var = 0;
    let mut int_32_types: HashSet<u32> = HashSet::default();
    let mut int_64_types: HashSet<u32> = HashSet::default();

    for i in insts {
        match i.op {
            OP_EXT_INST_IMPORT if i.ops.len() >= 2 => {
                if decode_spirv_string(&i.ops[1..]) == "GLSL.std.450" {
                    glsl_ext = i.ops[0];
                }
            }
            OP_TYPE_BOOL if i.ops.len() == 1 => bool_ty = i.ops[0],
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 => {
                int_32_types.insert(i.ops[0]);
                if i.ops[2] == 0 {
                    u32_ty = i.ops[0];
                } else if i.ops[2] == 1 {
                    i32_ty = i.ops[0];
                }
            }
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 64 => {
                int_64_types.insert(i.ops[0]);
            }
            OP_TYPE_ARRAY if i.ops.len() == 3 => {
                arr_info.insert(i.ops[0], (i.ops[1], i.ops[2]));
            }
            OP_TYPE_POINTER if i.ops.len() == 3 => {
                ptr_ty_info.insert(i.ops[0], (i.ops[1], i.ops[2]));
            }
            OP_CONSTANT if i.ops.len() == 3 => {
                if i.ops[0] == u32_ty {
                    u32_consts.entry(i.ops[2]).or_insert(i.ops[1]);
                    const_val_u32.insert(i.ops[1], i.ops[2]);
                } else if i.ops[0] == i32_ty {
                    i32_consts.entry(i.ops[2]).or_insert(i.ops[1]);
                    const_val_i32.insert(i.ops[1], i.ops[2]);
                }
            }
            OP_DECORATE
                if i.ops.len() >= 3
                    && i.ops[1] == DECORATION_BUILTIN
                    && i.ops[2] == BUILTIN_LOCAL_INVOCATION_INDEX =>
            {
                local_idx_var = i.ops[0];
            }
            OP_VARIABLE if i.ops.len() >= 3 && i.ops[2] == SC_WORKGROUP => {
                wg_vars.push((i.ops[1], i.ops[0]));
            }
            _ => {}
        }
    }
    if bool_ty == 0 || u32_ty == 0 || local_idx_var == 0 {
        return None;
    }
    let ptr_wg_u32 = ptr_ty_info
        .iter()
        .find(|&(_, &(sc, pt))| sc == SC_WORKGROUP && pt == u32_ty)
        .map(|(&id, _)| id)?;
    let ptr_fn_u32 = ptr_ty_info
        .iter()
        .find(|&(_, &(sc, pt))| sc == SC_FUNCTION && pt == u32_ty)
        .map(|(&id, _)| id)?;

    let mut defs: HashMap<u32, &Inst> = HashMap::default();
    for i in insts {
        if let Some(id) = i.def() {
            defs.insert(id, i);
        }
    }

    let tmp_ctx = ModuleCtx {
        bound: header[3],
        bool_ty,
        u32_ty,
        i32_ty,
        glsl_ext,
        ptr_wg_u32,
        ptr_fn_u32,
        u32_consts,
        i32_consts,
        const_val_u32,
        const_val_i32,
        new_consts: Vec::new(),
        local_idx_var,
        wg_array: 0,
        wave_bank_size: 0,
        int_32_types,
        int_64_types,
    };

    let mut candidate: Option<(u32, u32)> = None;
    for &(var_id, ptr_ty) in &wg_vars {
        let Some(&(_, arr_ty)) = ptr_ty_info.get(&ptr_ty) else { continue };
        let Some(&(elem, len_id)) = arr_info.get(&arr_ty) else { continue };
        if elem != u32_ty {
            continue;
        }
        let Some(&words) = tmp_ctx.const_val_u32.get(&len_id) else { continue };
        if words < 128 || words % 128 != 0 {
            continue;
        }
        let half = words / 2;
        let matched = insts.iter().enumerate().any(|(k, i)| {
            if i.op != OP_STORE || i.ops.len() < 2 {
                return false;
            }
            let Some(ac) = defs.get(&i.ops[0]) else { return false };
            if ac.op != OP_ACCESS_CHAIN || ac.ops.len() != 4 || ac.ops[2] != var_id {
                return false;
            }
            let slot_ok = match defs.get(&ac.ops[3]) {
                Some(s) if s.op == OP_IADD && s.ops.len() == 4 => {
                    is_bank_expr(s.ops[2], half, &defs, &tmp_ctx)
                        || is_bank_expr(s.ops[3], half, &defs, &tmp_ctx)
                }
                Some(s) => s.op == OP_LOAD && s.ops.len() >= 3 && s.ops[2] == local_idx_var,
                None => false,
            };
            if !slot_ok {
                return false;
            }
            insts[k + 1..insts.len().min(k + 8)].iter().any(|b| is_wg_barrier(b, &tmp_ctx))
        });
        if matched {
            if candidate.is_some() {
                return None;
            }
            candidate = Some((var_id, half));
        }
    }
    let (wg_array, wave_bank_size) = candidate?;
    Some(ModuleCtx { wg_array, wave_bank_size, ..tmp_ctx })
}

#[derive(Clone, Copy, Debug)]
enum OffsetKind {
    LocalIdx,
    Partner,
    Expr(u32),
    AddConst { base: u32, add: u32 },
}

fn is_local_idx_load(id: u32, defs: &HashMap<u32, &Inst>, local_idx_var: u32) -> bool {
    defs.get(&id).is_some_and(|i| i.op == OP_LOAD && i.ops.len() >= 3 && i.ops[2] == local_idx_var)
}

fn is_partner_expr(id: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> bool {
    let Some(i) = defs.get(&id) else { return false };
    i.op == OP_BITWISE_XOR
        && i.ops.len() == 4
        && ((is_local_idx_load(i.ops[2], defs, ctx.local_idx_var) && ctx.is_u32_const(i.ops[3], 32))
            || (is_local_idx_load(i.ops[3], defs, ctx.local_idx_var) && ctx.is_u32_const(i.ops[2], 32)))
}

fn classify_offset(id: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> OffsetKind {
    if is_local_idx_load(id, defs, ctx.local_idx_var) {
        OffsetKind::LocalIdx
    } else if is_partner_expr(id, defs, ctx) {
        OffsetKind::Partner
    } else {
        OffsetKind::Expr(id)
    }
}

fn is_wave_base(id: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> bool {
    defs.get(&id).is_some_and(|b| {
        b.op == OP_BITWISE_AND
            && b.ops.len() == 4
            && is_local_idx_load(b.ops[2], defs, ctx.local_idx_var)
            && ctx.is_u32_const(b.ops[3], !63u32)
    })
}

fn is_wave_rel(id: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> bool {
    if is_wave_base(id, defs, ctx)
        || is_local_idx_load(id, defs, ctx.local_idx_var)
        || is_partner_expr(id, defs, ctx)
    {
        return true;
    }
    let Some(i) = defs.get(&id) else { return false };
    match i.op {
        OP_IADD if i.ops.len() == 4 => {
            (is_wave_rel(i.ops[2], defs, ctx)
                && ctx.const_val_u32.get(&i.ops[3]).is_some_and(|&v| v < ctx.wave_bank_size))
                || (is_wave_rel(i.ops[3], defs, ctx)
                    && ctx.const_val_u32.get(&i.ops[2]).is_some_and(|&v| v < ctx.wave_bank_size))
        }
        OP_SELECT if i.ops.len() == 5 => {
            is_wave_rel(i.ops[3], defs, ctx) && is_wave_rel(i.ops[4], defs, ctx)
        }
        _ => false,
    }
}

/// Checks if `slot` is either `bank + off` (returning `off`), a constant-folded `half + k + wave_rel`,
/// or an unbanked bank-0 wave-relative offset expression.
fn strip_bank(slot: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> Option<OffsetKind> {
    if is_local_idx_load(slot, defs, ctx.local_idx_var) {
        return Some(OffsetKind::LocalIdx);
    }
    if is_partner_expr(slot, defs, ctx) {
        return Some(OffsetKind::Partner);
    }
    let s = defs.get(&slot)?;
    if s.op == OP_IADD && s.ops.len() == 4 {
        if is_bank_expr(s.ops[2], ctx.wave_bank_size, defs, ctx) {
            return Some(classify_offset(s.ops[3], defs, ctx));
        }
        if is_bank_expr(s.ops[3], ctx.wave_bank_size, defs, ctx) {
            return Some(classify_offset(s.ops[2], defs, ctx));
        }
        let half = ctx.wave_bank_size;
        if let Some(&c) = ctx.const_val_u32.get(&s.ops[3])
            && c >= half
            && c < 2 * half
            && is_wave_rel(s.ops[2], defs, ctx)
        {
            return Some(OffsetKind::AddConst { base: s.ops[2], add: c - half });
        }
        if let Some(&c) = ctx.const_val_u32.get(&s.ops[2])
            && c >= half
            && c < 2 * half
            && is_wave_rel(s.ops[3], defs, ctx)
        {
            return Some(OffsetKind::AddConst { base: s.ops[3], add: c - half });
        }
    }
    if is_wave_rel(slot, defs, ctx) {
        return Some(OffsetKind::Expr(slot));
    }
    None
}

fn is_is_half0(id: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> bool {
    let Some(i) = defs.get(&id) else { return false };
    if i.op != OP_IEQUAL || i.ops.len() != 4 {
        return false;
    }
    let lhs = if ctx.is_u32_const(i.ops[3], 0) {
        i.ops[2]
    } else if ctx.is_u32_const(i.ops[2], 0) {
        i.ops[3]
    } else {
        return false;
    };
    let Some(li) = defs.get(&lhs) else { return false };
    match li.op {
        OP_BITWISE_AND if li.ops.len() == 4 => {
            if is_local_idx_load(li.ops[2], defs, ctx.local_idx_var) && ctx.is_u32_const(li.ops[3], 32)
                || is_local_idx_load(li.ops[3], defs, ctx.local_idx_var) && ctx.is_u32_const(li.ops[2], 32)
            {
                return true;
            }
            let inner = if ctx.is_u32_const(li.ops[3], 1) {
                li.ops[2]
            } else if ctx.is_u32_const(li.ops[2], 1) {
                li.ops[3]
            } else {
                return false;
            };
            defs.get(&inner).is_some_and(|sh| {
                sh.op == OP_SHIFT_RIGHT_LOGICAL
                    && sh.ops.len() == 4
                    && is_local_idx_load(sh.ops[2], defs, ctx.local_idx_var)
                    && ctx.is_u32_const(sh.ops[3], 5)
            })
        }
        OP_BIT_FIELD_U_EXTRACT if li.ops.len() == 5 => {
            is_local_idx_load(li.ops[2], defs, ctx.local_idx_var)
                && ctx.is_u32_const(li.ops[3], 5)
                && ctx.is_u32_const(li.ops[4], 1)
        }
        _ => false,
    }
}

fn is_half_offset(id: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> bool {
    let Some(i) = defs.get(&id) else { return false };
    i.op == OP_BITWISE_AND
        && i.ops.len() == 4
        && ((is_local_idx_load(i.ops[2], defs, ctx.local_idx_var) && ctx.is_u32_const(i.ops[3], 32))
            || (is_local_idx_load(i.ops[3], defs, ctx.local_idx_var) && ctx.is_u32_const(i.ops[2], 32)))
}

fn ballot_cond_of(val: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> Option<u32> {
    let ext = defs.get(&val)?;
    if ext.op != OP_COMPOSITE_EXTRACT || ext.ops.len() != 4 || ext.ops[3] != 0 {
        return None;
    }
    let bal = defs.get(&ext.ops[2])?;
    if bal.op == OP_GROUP_BALLOT && bal.ops.len() == 4 && ctx.is_u32_const(bal.ops[2], 3) {
        Some(bal.ops[3])
    } else {
        None
    }
}

/// Matches the stored `u32` word of `wave_first_set` (`lane_rendezvous.rs:281`) produced from
/// `OpGroupNonUniformBallot %v4uint %3 %cond` and returns `%cond`.
fn ff1_cond_of(st_val: u32, defs: &HashMap<u32, &Inst>, ctx: &ModuleCtx) -> Option<u32> {
    if ctx.glsl_ext == 0 || ctx.i32_ty == 0 {
        return None;
    }
    let bc = defs.get(&st_val)?;
    let own = if bc.op == OP_BITCAST && bc.ops.len() == 3 {
        bc.ops[2]
    } else {
        return None;
    };
    let sel_own = defs.get(&own)?;
    if sel_own.op != OP_SELECT || sel_own.ops.len() != 5 || !ctx.is_i32_const(sel_own.ops[3], -1) {
        return None;
    }
    let all_none = sel_own.ops[2];
    let add_half = defs.get(&sel_own.ops[4])?;
    if add_half.op != OP_IADD || add_half.ops.len() != 4 {
        return None;
    }
    let ff_half = if is_half_offset(add_half.ops[3], defs, ctx) {
        add_half.ops[2]
    } else if is_half_offset(add_half.ops[2], defs, ctx) {
        add_half.ops[3]
    } else {
        return None;
    };
    let sel_half = defs.get(&ff_half)?;
    if sel_half.op != OP_SELECT
        || sel_half.ops.len() != 5
        || sel_half.ops[2] != all_none
        || !ctx.is_i32_const(sel_half.ops[3], -1)
    {
        return None;
    }
    let sel_mid = defs.get(&sel_half.ops[4])?;
    if sel_mid.op != OP_SELECT || sel_mid.ops.len() != 5 {
        return None;
    }
    let lo_none = sel_mid.ops[2];
    let hi_plus = defs.get(&sel_mid.ops[3])?;
    let lo_lsb = sel_mid.ops[4];
    if hi_plus.op != OP_IADD || hi_plus.ops.len() != 4 {
        return None;
    }
    let hi_lsb = if ctx.is_i32_const(hi_plus.ops[3], 32) {
        hi_plus.ops[2]
    } else if ctx.is_i32_const(hi_plus.ops[2], 32) {
        hi_plus.ops[3]
    } else {
        return None;
    };
    let and_i = defs.get(&all_none)?;
    if and_i.op != OP_LOGICAL_AND || and_i.ops.len() != 4 {
        return None;
    }
    let hi_none = if and_i.ops[2] == lo_none {
        and_i.ops[3]
    } else if and_i.ops[3] == lo_none {
        and_i.ops[2]
    } else {
        return None;
    };
    let eq_is = |id: u32, x: u32| -> bool {
        defs.get(&id).is_some_and(|e| {
            e.op == OP_IEQUAL
                && e.ops.len() == 4
                && ((e.ops[2] == x && ctx.is_i32_const(e.ops[3], -1))
                    || (e.ops[3] == x && ctx.is_i32_const(e.ops[2], -1)))
        })
    };
    if !eq_is(lo_none, lo_lsb) || !eq_is(hi_none, hi_lsb) {
        return None;
    }
    let find_lsb_arg = |id: u32| -> Option<u32> {
        let fi = defs.get(&id)?;
        if fi.op == OP_EXT_INST
            && fi.ops.len() == 5
            && fi.ops[2] == ctx.glsl_ext
            && fi.ops[3] == GLSL_FIND_ILSB
        {
            Some(fi.ops[4])
        } else {
            None
        }
    };
    let b0_i = find_lsb_arg(lo_lsb)?;
    let b1_i = find_lsb_arg(hi_lsb)?;
    let uncast = |id: u32| -> Option<u32> {
        let ci = defs.get(&id)?;
        (ci.op == OP_BITCAST && ci.ops.len() == 3).then_some(ci.ops[2])
    };
    let b0 = uncast(b0_i)?;
    let b1 = uncast(b1_i)?;
    let e0 = defs.get(&b0)?;
    let e1 = defs.get(&b1)?;
    if e0.op != OP_COMPOSITE_EXTRACT
        || e0.ops.len() != 4
        || e0.ops[3] != 0
        || e1.op != OP_COMPOSITE_EXTRACT
        || e1.ops.len() != 4
        || e1.ops[3] != 1
        || e0.ops[2] != e1.ops[2]
    {
        return None;
    }
    let bal = defs.get(&e0.ops[2])?;
    if bal.op == OP_GROUP_BALLOT && bal.ops.len() == 4 && ctx.is_u32_const(bal.ops[2], 3) {
        Some(bal.ops[3])
    } else {
        None
    }
}

/// Matches the 4-instruction `wave_first_set` combine consuming `(st_val, ld_res)`.
/// Returns `(picked_id, [lower_word_idx, upper_word_idx, lower_has_idx, picked_idx])`.
fn match_ff1_combine(
    st_val: u32,
    ld_res: u32,
    blk_insts: &[Inst],
    ld_pos: usize,
    defs: &HashMap<u32, &Inst>,
    use_counts: &HashMap<u32, usize>,
    ctx: &ModuleCtx,
) -> Option<(u32, [usize; 4])> {
    if use_counts.get(&ld_res).copied().unwrap_or(0) != 2 {
        return None;
    }
    let mut lower_word = None;
    let mut upper_word = None;
    for (off, inst) in blk_insts[ld_pos + 1..].iter().enumerate() {
        let pos = ld_pos + 1 + off;
        if inst.op == OP_SELECT && inst.ops.len() == 5 && is_is_half0(inst.ops[2], defs, ctx) {
            if inst.ops[3] == st_val && inst.ops[4] == ld_res {
                lower_word = Some((pos, inst.ops[1]));
            } else if inst.ops[3] == ld_res && inst.ops[4] == st_val {
                upper_word = Some((pos, inst.ops[1]));
            }
        }
    }
    let (lw_pos, lw_id) = lower_word?;
    let (uw_pos, uw_id) = upper_word?;
    if use_counts.get(&lw_id).copied().unwrap_or(0) != 2
        || use_counts.get(&uw_id).copied().unwrap_or(0) != 1
    {
        return None;
    }
    let start = lw_pos.max(uw_pos) + 1;
    let (lh_pos, lh_id) = blk_insts[start..].iter().enumerate().find_map(|(off, inst)| {
        if inst.op == OP_INOT_EQUAL
            && inst.ops.len() == 4
            && ((inst.ops[2] == lw_id && ctx.is_u32_const(inst.ops[3], u32::MAX))
                || (inst.ops[3] == lw_id && ctx.is_u32_const(inst.ops[2], u32::MAX)))
        {
            Some((start + off, inst.ops[1]))
        } else {
            None
        }
    })?;
    if use_counts.get(&lh_id).copied().unwrap_or(0) != 1 {
        return None;
    }
    let (pk_pos, pk_id) = blk_insts[lh_pos + 1..].iter().enumerate().find_map(|(off, inst)| {
        if inst.op == OP_SELECT
            && inst.ops.len() == 5
            && inst.ops[2] == lh_id
            && inst.ops[3] == lw_id
            && inst.ops[4] == uw_id
        {
            Some((lh_pos + 1 + off, inst.ops[1]))
        } else {
            None
        }
    })?;
    Some((pk_id, [lw_pos, uw_pos, lh_pos, pk_pos]))
}

#[derive(Clone, Debug)]
enum ExKind {
    Ballot { cond: u32 },
    Ff1 { cond: u32, picked: u32, combine_pos: [usize; 4] },
    Other,
}

#[derive(Clone, Copy, Debug)]
struct ExLoad {
    pos: usize,
    res: u32,
    off: OffsetKind,
}

#[derive(Clone, Debug)]
struct Exchange {
    blk: usize,
    st_at: usize,
    barrier_at: usize,
    loads: Vec<ExLoad>,
    st_val: u32,
    st_off: OffsetKind,
    kind: ExKind,
}

impl Exchange {
    fn first_ld(&self) -> ExLoad {
        self.loads[0]
    }

    fn last_ld_pos(&self) -> usize {
        self.loads.last().unwrap().pos
    }
}

#[derive(Clone, Copy, Debug)]
enum Decision {
    Keep,
    ReuseBallot { src: usize },
    ReuseFf1 { src: usize },
}

fn split_blocks(body: &[Inst]) -> Option<Vec<(u32, std::ops::Range<usize>)>> {
    let mut blocks = Vec::new();
    let mut start = None;
    let mut label = 0;
    for (k, inst) in body.iter().enumerate() {
        if inst.op == OP_LABEL {
            if let Some(s) = start {
                blocks.push((label, s..k));
            }
            label = *inst.ops.first()?;
            start = Some(k);
        }
    }
    if let Some(s) = start {
        blocks.push((label, s..body.len()));
    }
    (!blocks.is_empty()).then_some(blocks)
}

fn block_succs(
    term: &Inst,
    label_to_blk: &HashMap<u32, usize>,
    defs: &HashMap<u32, &Inst>,
    ctx: &ModuleCtx,
) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    match term.op {
        OP_BRANCH if term.ops.len() == 1 => {
            out.push(*label_to_blk.get(&term.ops[0])?);
        }
        OP_BRANCH_CONDITIONAL if term.ops.len() >= 3 => {
            out.push(*label_to_blk.get(&term.ops[1])?);
            let f = *label_to_blk.get(&term.ops[2])?;
            if f != out[0] {
                out.push(f);
            }
        }
        OP_SWITCH if term.ops.len() >= 2 => {
            let sel = defs.get(&term.ops[0])?;
            let ty = *sel.ops.first()?;
            let stride = if ctx.int_32_types.contains(&ty) {
                2
            } else if ctx.int_64_types.contains(&ty) {
                3
            } else {
                return None;
            };
            let def = *label_to_blk.get(&term.ops[1])?;
            out.push(def);
            let mut k = 2;
            while k + stride <= term.ops.len() {
                let target = *label_to_blk.get(&term.ops[k + stride - 1])?;
                if !out.contains(&target) {
                    out.push(target);
                }
                k += stride;
            }
        }
        OP_RETURN | OP_RETURN_VALUE | OP_KILL | OP_UNREACHABLE => {}
        _ => return None,
    }
    Some(out)
}

fn count_uses(body: &[Inst]) -> HashMap<u32, usize> {
    let mut uses: HashMap<u32, usize> = HashMap::default();
    for inst in body {
        let mut add = |id: u32| {
            *uses.entry(id).or_default() += 1;
        };
        match inst.op {
            OP_STORE | OP_CONTROL_BARRIER | OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH => {
                for &id in &inst.ops {
                    add(id);
                }
            }
            OP_COMPOSITE_EXTRACT if inst.ops.len() >= 3 => add(inst.ops[2]),
            OP_EXT_INST if inst.ops.len() >= 4 => {
                for &id in &inst.ops[4..] {
                    add(id);
                }
            }
            _ => match defined_id_index(inst.op as u16) {
                Some(Some(1)) if inst.ops.len() >= 2 => {
                    for &id in &inst.ops[2..] {
                        add(id);
                    }
                }
                _ => {
                    for &id in &inst.ops {
                        add(id);
                    }
                }
            },
        }
    }
    uses
}

fn emit_offset(ctx: &mut ModuleCtx, kind: OffsetKind) -> (u32, Vec<Inst>) {
    match kind {
        OffsetKind::LocalIdx => {
            let (idx, i_idx) = ctx.emit(OP_LOAD, ctx.u32_ty, &[ctx.local_idx_var]);
            (idx, vec![i_idx])
        }
        OffsetKind::Partner => {
            let c32 = ctx.const_u32(32);
            let (idx, i_idx) = ctx.emit(OP_LOAD, ctx.u32_ty, &[ctx.local_idx_var]);
            let (par, i_par) = ctx.emit(OP_BITWISE_XOR, ctx.u32_ty, &[idx, c32]);
            (par, vec![i_idx, i_par])
        }
        OffsetKind::Expr(id) => (id, Vec::new()),
        OffsetKind::AddConst { base, add } => {
            let c = ctx.const_u32(add);
            let (id, i_add) = ctx.emit(OP_IADD, ctx.u32_ty, &[base, c]);
            (id, vec![i_add])
        }
    }
}

fn optimize_function(
    body: &[Inst],
    global_defs: &HashMap<u32, &Inst>,
    ctx: &mut ModuleCtx,
    stats: &mut Stats,
) -> Option<(Vec<Inst>, HashMap<u32, u32>)> {
    if !body.iter().any(|i| i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&ctx.wg_array)) {
        return None;
    }
    let blocks = split_blocks(body)?;
    let n = blocks.len();
    let mut label_to_blk: HashMap<u32, usize> = HashMap::default();
    let mut defs: HashMap<u32, &Inst> = global_defs.clone();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    for (b, &(label, ref range)) in blocks.iter().enumerate() {
        label_to_blk.insert(label, b);
        for (pos, inst) in body[range.clone()].iter().enumerate() {
            if let Some(id) = inst.def() {
                defs.insert(id, inst);
                def_loc.insert(id, (b, pos));
            }
        }
    }

    // Verify all uses of `ctx.wg_array` in this function are strictly `OpAccessChain` -> `OpStore`/`OpLoad`.
    let mut wg_acs: HashMap<u32, u32> = HashMap::default(); // ac_id -> slot_id
    for inst in body {
        if inst.op == OP_ACCESS_CHAIN && inst.ops.get(2) == Some(&ctx.wg_array) {
            if inst.ops.len() != 4 {
                return None;
            }
            wg_acs.insert(inst.ops[1], inst.ops[3]);
            continue;
        }
        if inst.ops.contains(&ctx.wg_array) {
            return None;
        }
    }
    for inst in body {
        if inst.op == OP_ACCESS_CHAIN && inst.ops.get(2) == Some(&ctx.wg_array) {
            continue;
        }
        if inst.op == OP_STORE && inst.ops.len() >= 2 && wg_acs.contains_key(&inst.ops[0]) {
            continue;
        }
        if inst.op == OP_LOAD && inst.ops.len() >= 3 && wg_acs.contains_key(&inst.ops[2]) {
            continue;
        }
        if inst.ops.iter().any(|id| wg_acs.contains_key(id)) {
            return None;
        }
    }

    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(n);
    for (_, range) in &blocks {
        let term = body[range.clone()].last()?;
        succs.push(block_succs(term, &label_to_blk, &defs, ctx)?);
    }
    let reach = reachable_from_entry(&succs);
    let preds = reachable_preds(&succs, &reach);
    let (dom, _idom) = dominators_with_idom(&reach, &preds);
    let use_counts = count_uses(body);

    let dominates_blk = |b_from: usize, b_to: usize| -> bool {
        reach[b_from] && reach[b_to] && bit_is_set(&dom[b_to], b_from)
    };
    let expr_dominates = |kind: OffsetKind, blk: usize, pos: usize| -> bool {
        match kind {
            OffsetKind::LocalIdx | OffsetKind::Partner => true,
            OffsetKind::Expr(id) | OffsetKind::AddConst { base: id, .. } => match def_loc.get(&id) {
                Some(&(db, dp)) => (db == blk && dp < pos) || (db != blk && dominates_blk(db, blk)),
                None => global_defs.contains_key(&id),
            },
        }
    };

    // Match every `wg_array` store -> barrier -> load exchange across all blocks.
    let mut exchanges: Vec<Exchange> = Vec::new();
    let mut matched_stores: HashSet<(usize, usize)> = HashSet::default();
    let mut matched_loads: HashSet<(usize, usize)> = HashSet::default();
    for (b, (_, range)) in blocks.iter().enumerate() {
        let bi = &body[range.clone()];
        let mut st_pos = 0;
        while st_pos < bi.len() {
            let inst = &bi[st_pos];
            if inst.op == OP_STORE && inst.ops.len() >= 2 && let Some(&st_slot) = wg_acs.get(&inst.ops[0]) {
                let st_val = inst.ops[1];
                let st_off = strip_bank(st_slot, &defs, ctx)?;
                // Find the matching barrier (no intervening wg_array access, barrier, or call).
                let mut bar_pos = None;
                for (k, mid) in bi.iter().enumerate().skip(st_pos + 1) {
                    if is_wg_barrier(mid, ctx) {
                        bar_pos = Some(k);
                        break;
                    }
                    if mid.op == OP_CONTROL_BARRIER
                        || mid.op == OP_FUNCTION_CALL
                        || (mid.op == OP_STORE && mid.ops.first().is_some_and(|p| wg_acs.contains_key(p)))
                        || (mid.op == OP_LOAD && mid.ops.get(2).is_some_and(|p| wg_acs.contains_key(p)))
                    {
                        return None;
                    }
                }
                let bar_pos = bar_pos?;
                // Collect all matching loads after the barrier up to the next wg_array store, barrier, or call.
                let mut loads: Vec<ExLoad> = Vec::new();
                for (k, mid) in bi.iter().enumerate().skip(bar_pos + 1) {
                    if mid.op == OP_LOAD && mid.ops.len() >= 3 && wg_acs.contains_key(&mid.ops[2]) {
                        let ld_slot = *wg_acs.get(&mid.ops[2])?;
                        let ld_res = mid.ops[1];
                        let ld_off = strip_bank(ld_slot, &defs, ctx)?;
                        if !expr_dominates(ld_off, b, k) {
                            return None;
                        }
                        loads.push(ExLoad { pos: k, res: ld_res, off: ld_off });
                        continue;
                    }
                    if mid.op == OP_CONTROL_BARRIER
                        || mid.op == OP_FUNCTION_CALL
                        || (mid.op == OP_STORE && mid.ops.first().is_some_and(|p| wg_acs.contains_key(p)))
                    {
                        break;
                    }
                }
                if loads.is_empty() || !expr_dominates(st_off, b, st_pos) {
                    return None;
                }
                let kind = if loads.len() == 1 && matches!(loads[0].off, OffsetKind::Partner) {
                    let ld = loads[0];
                    if let Some(cond) = ballot_cond_of(st_val, &defs, ctx) {
                        ExKind::Ballot { cond }
                    } else if let Some(cond) = ff1_cond_of(st_val, &defs, ctx) {
                        if let Some((picked, combine_pos)) =
                            match_ff1_combine(st_val, ld.res, bi, ld.pos, &defs, &use_counts, ctx)
                        {
                            ExKind::Ff1 { cond, picked, combine_pos }
                        } else {
                            ExKind::Other
                        }
                    } else {
                        ExKind::Other
                    }
                } else {
                    ExKind::Other
                };
                matched_stores.insert((b, st_pos));
                for ld in &loads {
                    matched_loads.insert((b, ld.pos));
                }
                let next_st_pos = loads.last().unwrap().pos + 1;
                exchanges.push(Exchange {
                    blk: b,
                    st_at: st_pos,
                    barrier_at: bar_pos,
                    loads,
                    st_val,
                    st_off,
                    kind,
                });
                st_pos = next_st_pos;
                continue;
            }
            st_pos += 1;
        }
    }

    // Ensure zero unmatched `wg_array` stores/loads exist in this function.
    for (b, (_, range)) in blocks.iter().enumerate() {
        for (pos, inst) in body[range.clone()].iter().enumerate() {
            if inst.op == OP_STORE && inst.ops.first().is_some_and(|p| wg_acs.contains_key(p))
                && !matched_stores.contains(&(b, pos)) {
                    return None;
                }
            if inst.op == OP_LOAD && inst.ops.get(2).is_some_and(|p| wg_acs.contains_key(p))
                && !matched_loads.contains(&(b, pos)) {
                    return None;
                }
        }
    }
    if exchanges.len() < 2 {
        return None;
    }

    // Decide eliminations: process in order; only reuse a kept dominating `Ballot(%cond)`.
    let mut order: Vec<usize> = (0..exchanges.len()).collect();
    order.sort_by_key(|&idx| (exchanges[idx].blk, exchanges[idx].st_at));
    let mut decisions = vec![Decision::Keep; exchanges.len()];
    let mut sources_needing_ff1: HashSet<usize> = HashSet::default();
    let mut eliminated = 0usize;

    let find_dom_ballot = |target: usize, cond: u32, decisions: &[Decision]| -> Option<usize> {
        let te = &exchanges[target];
        exchanges.iter().enumerate().find_map(|(si, se)| {
            if si == target || !matches!(decisions[si], Decision::Keep) {
                return None;
            }
            let ExKind::Ballot { cond: sc } = se.kind else { return None };
            if sc != cond {
                return None;
            }
            let dom_ok = (se.blk == te.blk && se.last_ld_pos() < te.st_at)
                || (se.blk != te.blk && dominates_blk(se.blk, te.blk));
            dom_ok.then_some(si)
        })
    };

    for &idx in &order {
        match exchanges[idx].kind {
            ExKind::Ff1 { cond, .. } => {
                if let Some(src) = find_dom_ballot(idx, cond, &decisions) {
                    decisions[idx] = Decision::ReuseFf1 { src };
                    sources_needing_ff1.insert(src);
                    stats.ff1_reused += 1;
                    eliminated += 1;
                }
            }
            ExKind::Ballot { cond } => {
                if let Some(src) = find_dom_ballot(idx, cond, &decisions) {
                    decisions[idx] = Decision::ReuseBallot { src };
                    stats.dup_ballots += 1;
                    eliminated += 1;
                }
            }
            ExKind::Other => {}
        }
    }
    if eliminated == 0 {
        return None;
    }
    let mut answered: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &idx in &order {
        let (src, repeat) = match decisions[idx] {
            Decision::Keep => continue,
            Decision::ReuseFf1 { src } => (src, false),
            Decision::ReuseBallot { src } => (src, true),
        };
        let blk = exchanges[idx].blk;
        let joined = repeat
            && (blk == exchanges[src].blk
                || order.iter().take_while(|&&e| e != idx).any(|&e| {
                    exchanges[e].blk == blk && matches!(decisions[e], Decision::ReuseBallot { src: s } if s == src)
                }));
        if !joined {
            answered.entry(src).or_insert_with(|| vec![0; n])[blk] += 1;
        }
    }
    for (src, weight) in &answered {
        let path = super::lane_auto::heaviest_path(&succs, exchanges[*src].blk, weight);
        stats.on_one_path = stats.on_one_path.max(path);
    }

    // Prepare constants needed for re-banking and any FF1 recomputation.
    let c0_u = ctx.const_u32(0);
    let c1_u = ctx.const_u32(1);
    let c32_u = ctx.const_u32(32);
    let c_half = ctx.const_u32(ctx.wave_bank_size);
    let (c_n1_i, c32_i) = if !sources_needing_ff1.is_empty() {
        if ctx.glsl_ext == 0 {
            return None;
        }
        (ctx.const_i32(-1)?, ctx.const_i32(32)?)
    } else {
        (0, 0)
    };

    let xphase_new = ctx.next_id();
    let mut ff1_ids: HashMap<usize, u32> = HashMap::default();
    let mut replacements: HashMap<u32, u32> = HashMap::default();

    // Organize per-block actions.
    let mut by_blk: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, ex) in exchanges.iter().enumerate() {
        by_blk[ex.blk].push(idx);
    }

    // Pre-allocate FF1 result IDs on source ballots so replacements are ready in one pass.
    let mut source_extra_after_ld: HashMap<usize, Vec<Inst>> = HashMap::default();
    for &src in &sources_needing_ff1 {
        let se = &exchanges[src];
        let ld_res = se.first_ld().res;
        let u = ctx.u32_ty;
        let i = ctx.i32_ty;
        let b_ty = ctx.bool_ty;
        let (idx_v, i_idx) = ctx.emit(OP_LOAD, u, &[ctx.local_idx_var]);
        let (hbit, i_hb) = ctx.emit(OP_BITWISE_AND, u, &[idx_v, c32_u]);
        let (is_h0, i_h0) = ctx.emit(OP_IEQUAL, b_ty, &[hbit, c0_u]);
        let (lo32, i_lo) = ctx.emit(OP_SELECT, u, &[is_h0, se.st_val, ld_res]);
        let (hi32, i_hi) = ctx.emit(OP_SELECT, u, &[is_h0, ld_res, se.st_val]);
        let (lo_i, i_loi) = ctx.emit(OP_BITCAST, i, &[lo32]);
        let (hi_i, i_hii) = ctx.emit(OP_BITCAST, i, &[hi32]);
        let (lo_lsb, i_ll) = ctx.emit(OP_EXT_INST, i, &[ctx.glsl_ext, GLSL_FIND_ILSB, lo_i]);
        let (hi_lsb, i_hl) = ctx.emit(OP_EXT_INST, i, &[ctx.glsl_ext, GLSL_FIND_ILSB, hi_i]);
        let (lo_none, i_ln) = ctx.emit(OP_IEQUAL, b_ty, &[lo_lsb, c_n1_i]);
        let (hi_none, i_hn) = ctx.emit(OP_IEQUAL, b_ty, &[hi_lsb, c_n1_i]);
        let (hi_plus, i_hp) = ctx.emit(OP_IADD, i, &[hi_lsb, c32_i]);
        let (mid, i_mid) = ctx.emit(OP_SELECT, i, &[lo_none, hi_plus, lo_lsb]);
        let (all_none, i_an) = ctx.emit(OP_LOGICAL_AND, b_ty, &[lo_none, hi_none]);
        let (ff1_i, i_fi) = ctx.emit(OP_SELECT, i, &[all_none, c_n1_i, mid]);
        let (ff1_u, i_fu) = ctx.emit(OP_BITCAST, u, &[ff1_i]);
        ff1_ids.insert(src, ff1_u);
        source_extra_after_ld.insert(
            src,
            vec![
                i_idx, i_hb, i_h0, i_lo, i_hi, i_loi, i_hii, i_ll, i_hl, i_ln, i_hn, i_hp, i_mid,
                i_an, i_fi, i_fu,
            ],
        );
    }

    for (idx, dec) in decisions.iter().enumerate() {
        match *dec {
            Decision::Keep => {}
            Decision::ReuseBallot { src } => {
                replacements.insert(exchanges[idx].first_ld().res, exchanges[src].first_ld().res);
            }
            Decision::ReuseFf1 { src } => {
                if let ExKind::Ff1 { picked, .. } = exchanges[idx].kind {
                    replacements.insert(picked, ff1_ids[&src]);
                }
            }
        }
    }

    // Rewrite the function body block by block.
    let mut new_body = Vec::with_capacity(body.len() + exchanges.len() * 12);
    for (b, (_, range)) in blocks.iter().enumerate() {
        let bi = &body[range.clone()];
        let mut skip: HashSet<usize> = HashSet::default();
        let mut replace_at: BTreeMap<usize, Vec<Inst>> = BTreeMap::default();
        let mut after_at: BTreeMap<usize, Vec<Inst>> = BTreeMap::default();

        for &ex_idx in &by_blk[b] {
            let ex = &exchanges[ex_idx];
            match decisions[ex_idx] {
                Decision::Keep => {
                    // Fresh dynamic re-banking with `xphase_new` and fresh `OpAccessChain`s.
                    let u = ctx.u32_ty;
                    let (p, i_p) = ctx.emit(OP_LOAD, u, &[xphase_new]);
                    let (p_next, i_pn) = ctx.emit(OP_IADD, u, &[p, c1_u]);
                    let i_pst = Inst { op: OP_STORE, ops: vec![xphase_new, p_next] };
                    let (parity, i_par) = ctx.emit(OP_BITWISE_AND, u, &[p, c1_u]);
                    let (bank, i_bk) = ctx.emit(OP_IMUL, u, &[parity, c_half]);
                    let (st_off_id, mut st_seq) = emit_offset(ctx, ex.st_off);
                    let (st_slot, i_ssl) = ctx.emit(OP_IADD, u, &[bank, st_off_id]);
                    let (st_ac, i_sac) =
                        ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[ctx.wg_array, st_slot]);
                    let i_st = Inst { op: OP_STORE, ops: vec![st_ac, ex.st_val] };
                    let mut pre_st = vec![i_p, i_pn, i_pst, i_par, i_bk];
                    pre_st.append(&mut st_seq);
                    pre_st.extend([i_ssl, i_sac, i_st]);
                    replace_at.insert(ex.st_at, pre_st);

                    for ld in &ex.loads {
                        let (ld_off_id, mut ld_seq) = emit_offset(ctx, ld.off);
                        let (ld_slot, i_lsl) = ctx.emit(OP_IADD, u, &[bank, ld_off_id]);
                        let (ld_ac, i_lac) =
                            ctx.emit(OP_ACCESS_CHAIN, ctx.ptr_wg_u32, &[ctx.wg_array, ld_slot]);
                        let i_ld = Inst { op: OP_LOAD, ops: vec![u, ld.res, ld_ac] };
                        ld_seq.extend([i_lsl, i_lac, i_ld]);
                        replace_at.insert(ld.pos, ld_seq);
                    }

                    if let Some(extra) = source_extra_after_ld.remove(&ex_idx) {
                        after_at.insert(ex.first_ld().pos, extra);
                    }
                }
                Decision::ReuseBallot { .. } => {
                    skip.insert(ex.st_at);
                    skip.insert(ex.barrier_at);
                    for ld in &ex.loads {
                        skip.insert(ld.pos);
                    }
                }
                Decision::ReuseFf1 { .. } => {
                    skip.insert(ex.st_at);
                    skip.insert(ex.barrier_at);
                    for ld in &ex.loads {
                        skip.insert(ld.pos);
                    }
                    if let ExKind::Ff1 { combine_pos, .. } = ex.kind {
                        for p in combine_pos {
                            skip.insert(p);
                        }
                    }
                }
            }
        }

        if b == 0 {
            // Entry block: OpLabel, OpVariable %xphase_new, all existing OpVariables, then init OpStore.
            let mut k = 0;
            if k < bi.len() && bi[k].op == OP_LABEL {
                new_body.push(bi[k].clone());
                k += 1;
            }
            new_body.push(Inst { op: OP_VARIABLE, ops: vec![ctx.ptr_fn_u32, xphase_new, SC_FUNCTION] });
            while k < bi.len() && bi[k].op == OP_VARIABLE {
                new_body.push(bi[k].clone());
                k += 1;
            }
            new_body.push(Inst { op: OP_STORE, ops: vec![xphase_new, c0_u] });
            #[allow(clippy::needless_range_loop)] for pos in k..bi.len() {
                if let Some(rep) = replace_at.remove(&pos) {
                    new_body.extend(rep);
                } else if !skip.contains(&pos) {
                    new_body.push(bi[pos].clone());
                }
                if let Some(extra) = after_at.remove(&pos) {
                    new_body.extend(extra);
                }
            }
        } else {
            #[allow(clippy::needless_range_loop)] for pos in 0..bi.len() {
                if let Some(rep) = replace_at.remove(&pos) {
                    new_body.extend(rep);
                } else if !skip.contains(&pos) {
                    new_body.push(bi[pos].clone());
                }
                if let Some(extra) = after_at.remove(&pos) {
                    new_body.extend(extra);
                }
            }
        }
    }

    Some((new_body, replacements))
}

/// Optimizes `spirv` when any cross-block wave64 ballot or `FF1` exchange is eliminated.
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (header, mut insts) = parse_module(spirv)?;
    let mut ctx = detect_context(&header, &insts)?;
    let mut stats = Stats::default();
    for i in &insts {
        if i.op == OP_CONTROL_BARRIER {
            stats.barriers_before += 1;
        }
    }
    if stats.barriers_before < 2 {
        return None;
    }

    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut global_defs: HashMap<u32, &Inst> = HashMap::default();
    for i in &insts[..first_fn] {
        if let Some(id) = i.def() {
            global_defs.insert(id, i);
        }
    }
    let mut funcs: Vec<(usize, usize)> = Vec::new();
    let mut open = None;
    for (k, i) in insts.iter().enumerate() {
        if i.op == OP_FUNCTION {
            open = Some(k);
        } else if i.op == OP_FUNCTION_END
            && let Some(s) = open.take()
        {
            funcs.push((s, k));
        }
    }

    let mut replacements: HashMap<u32, u32> = HashMap::default();
    let mut patches: Vec<(usize, usize, Vec<Inst>)> = Vec::new();
    for &(fs, fe) in funcs.iter().rev() {
        if let Some((new_body, fn_reps)) = optimize_function(&insts[fs + 1..fe], &global_defs, &mut ctx, &mut stats) {
            replacements.extend(fn_reps);
            patches.push((fs + 1, fe, new_body));
        }
    }
    if patches.is_empty() {
        return None;
    }
    for (s, e, new_body) in patches {
        insts.splice(s..e, new_body);
    }

    let resolve_rep = |mut id: u32, map: &HashMap<u32, u32>| -> u32 {
        while let Some(&next) = map.get(&id) {
            if next == id {
                break;
            }
            id = next;
        }
        id
    };
    if !replacements.is_empty() {
        let mut live_defs: HashSet<u32> = HashSet::default();
        for i in &insts {
            if let Some(d) = i.def() {
                live_defs.insert(d);
            }
        }
        insts.retain(|i| {
            !(super::guard_spv::is_id_annotation(i.op)
                && i.ops
                    .first()
                    .is_some_and(|id| replacements.contains_key(id) && !live_defs.contains(id)))
        });
        let start = insts.iter().position(|i| i.op == OP_FUNCTION)?;
        for i in &mut insts[start..] {
            if !super::guard_spv::rewrite_values(i.op, &mut i.ops, |id| resolve_rep(id, &replacements)) {
                return None;
            }
        }
    }

    if !ctx.new_consts.is_empty() {
        let pos = insts.iter().position(|i| i.op == OP_FUNCTION).unwrap_or(insts.len());
        let extra = std::mem::take(&mut ctx.new_consts);
        insts.splice(pos..pos, extra);
    }

    for i in &insts {
        if i.op == OP_CONTROL_BARRIER {
            stats.barriers_after += 1;
        }
    }
    if stats.barriers_after >= stats.barriers_before {
        return None;
    }
    Some((encode_module(header, &insts, ctx.bound), stats))
}

#[cfg(test)]
#[path = "lane_auto_tests.rs"]
mod lane_auto_tests;

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn i(op: u32, ops: Vec<u32>) -> Inst {
        Inst { op, ops }
    }

    pub(super) fn base_module() -> Vec<Inst> {
        // IDs:
        // 1=void, 2=bool, 3=uint, 4=int, 5=v4uint, 6=fn_ty, 7=arr[128]u32,
        // 8=ptr_wg_arr, 9=ptr_wg_u32, 10=ptr_in_u32, 11=ptr_fn_u32, 12=GLSL.std.450
        // 20=u0, 21=u1, 22=u2, 23=u3, 24=u32, 25=u64, 26=u128, 27=u_sem(264), 28=u_max,
        // 29=i_n1, 30=i_32, 31=u5
        // 35=gl_LocalInvocationIndex, 36=wg_xchg
        // 40=main, 41=entry, 42=old_xphase
        let mut glsl_words = b"GLSL.std.450\0\0\0\0"
            .as_chunks::<4>().0.iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect::<Vec<_>>();
        let mut ext = vec![12];
        ext.append(&mut glsl_words);
        vec![
            i(17, vec![1]),  // Shader
            i(17, vec![61]), // GroupNonUniform
            i(17, vec![64]), // GroupNonUniformBallot
            i(OP_EXT_INST_IMPORT, ext),
            i(OP_DECORATE, vec![35, DECORATION_BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX]),
            i(19, vec![1]),
            i(OP_TYPE_BOOL, vec![2]),
            i(OP_TYPE_INT, vec![3, 32, 0]),
            i(OP_TYPE_INT, vec![4, 32, 1]),
            i(23, vec![5, 3, 4]),
            i(33, vec![6, 1]),
            i(OP_CONSTANT, vec![3, 20, 0]),
            i(OP_CONSTANT, vec![3, 21, 1]),
            i(OP_CONSTANT, vec![3, 22, 2]),
            i(OP_CONSTANT, vec![3, 23, 3]),
            i(OP_CONSTANT, vec![3, 24, 32]),
            i(OP_CONSTANT, vec![3, 25, 64]),
            i(OP_CONSTANT, vec![3, 26, 128]),
            i(OP_CONSTANT, vec![3, 27, BARRIER_SEM_ACQREL_WG]),
            i(OP_CONSTANT, vec![3, 28, u32::MAX]),
            i(OP_CONSTANT, vec![4, 29, u32::MAX]),
            i(OP_CONSTANT, vec![4, 30, 32]),
            i(OP_CONSTANT, vec![3, 31, 5]),
            i(OP_TYPE_ARRAY, vec![7, 3, 26]),
            i(OP_TYPE_POINTER, vec![8, SC_WORKGROUP, 7]),
            i(OP_TYPE_POINTER, vec![9, SC_WORKGROUP, 3]),
            i(OP_TYPE_POINTER, vec![10, 1, 3]),
            i(OP_TYPE_POINTER, vec![11, SC_FUNCTION, 3]),
            i(OP_VARIABLE, vec![8, 36, SC_WORKGROUP]),
            i(OP_VARIABLE, vec![10, 35, 1]),
        ]
    }

    pub(super) fn emit_ex(out: &mut Vec<Inst>, ld: u32, st_ac: u32, ld_ac: u32, st_val: u32) -> u32 {
        out.push(i(OP_STORE, vec![st_ac, st_val]));
        out.push(i(OP_CONTROL_BARRIER, vec![22, 22, 27]));
        out.push(i(OP_LOAD, vec![3, ld, ld_ac]));
        ld
    }

    #[test]
    fn reuses_dominating_ballot_for_ff1_and_dup_ballot_with_shared_ac() {
        let mut insts = base_module();
        let mut id = 100u32;
        let mut next = || {
            let v = id;
            id += 1;
            v
        };
        insts.push(i(OP_FUNCTION, vec![1, 40, 0, 6]));
        insts.push(i(OP_LABEL, vec![41]));
        insts.push(i(OP_VARIABLE, vec![11, 42, SC_FUNCTION]));
        insts.push(i(OP_STORE, vec![42, 20]));
        let idx = next();
        let par = next();
        let cond = next();
        let p0 = next();
        let par0 = next();
        let bk0 = next();
        let s0 = next();
        let st_ac = next();
        let l0 = next();
        let ld_ac = next();
        insts.push(i(OP_LOAD, vec![3, idx, 35]));
        insts.push(i(OP_BITWISE_XOR, vec![3, par, idx, 24]));
        insts.push(i(OP_IEQUAL, vec![2, cond, idx, 20]));
        // Shared hoisted OpAccessChain (banked with phase & 1)
        insts.push(i(OP_LOAD, vec![3, p0, 42]));
        insts.push(i(OP_BITWISE_AND, vec![3, par0, p0, 21]));
        insts.push(i(OP_IMUL, vec![3, bk0, par0, 25]));
        insts.push(i(OP_IADD, vec![3, s0, bk0, idx]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, st_ac, 36, s0]));
        insts.push(i(OP_IADD, vec![3, l0, bk0, par]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, ld_ac, 36, l0]));

        // Block 1: dominating Ballot(cond)
        let bal = next();
        let b0 = next();
        insts.push(i(OP_GROUP_BALLOT, vec![5, bal, 23, cond]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, b0, bal, 0]));
        let _peer0 = emit_ex(&mut insts, next(), st_ac, ld_ac, b0);

        let b2 = next();
        let b3 = next();
        let b_merge = next();
        insts.push(i(OP_BRANCH_CONDITIONAL, vec![cond, b2, b3]));

        // Block 2 (dominated by entry): duplicate Ballot(cond) reusing shared st_ac/ld_ac
        insts.push(i(OP_LABEL, vec![b2]));
        let bal_dup = next();
        let b0_dup = next();
        insts.push(i(OP_GROUP_BALLOT, vec![5, bal_dup, 23, cond]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, b0_dup, bal_dup, 0]));
        let _peer_dup = emit_ex(&mut insts, next(), st_ac, ld_ac, b0_dup);
        insts.push(i(OP_BRANCH, vec![b_merge]));

        // Block 3: unrelated exchange that MUST survive and be re-banked
        insts.push(i(OP_LABEL, vec![b3]));
        let _other = emit_ex(&mut insts, next(), st_ac, ld_ac, 21);
        insts.push(i(OP_BRANCH, vec![b_merge]));

        // Merge block (dominated by entry): FF1(cond) reusing shared st_ac/ld_ac
        insts.push(i(OP_LABEL, vec![b_merge]));
        let bal_f = next();
        let f0 = next();
        let f1 = next();
        let f0i = next();
        let f1i = next();
        let l0f = next();
        let l1f = next();
        let c0f = next();
        let lp = next();
        let mid = next();
        let c1f = next();
        let all0 = next();
        let ffh = next();
        let h_off = next();
        let ffs = next();
        let own = next();
        let st_f = next();
        insts.push(i(OP_GROUP_BALLOT, vec![5, bal_f, 23, cond]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, f0, bal_f, 0]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, f1, bal_f, 1]));
        insts.push(i(OP_BITCAST, vec![4, f0i, f0]));
        insts.push(i(OP_BITCAST, vec![4, f1i, f1]));
        insts.push(i(OP_EXT_INST, vec![4, l0f, 12, GLSL_FIND_ILSB, f0i]));
        insts.push(i(OP_EXT_INST, vec![4, l1f, 12, GLSL_FIND_ILSB, f1i]));
        insts.push(i(OP_IEQUAL, vec![2, c0f, l0f, 29]));
        insts.push(i(OP_IADD, vec![4, lp, l1f, 30]));
        insts.push(i(OP_SELECT, vec![4, mid, c0f, lp, l0f]));
        insts.push(i(OP_IEQUAL, vec![2, c1f, l1f, 29]));
        insts.push(i(OP_LOGICAL_AND, vec![2, all0, c0f, c1f]));
        insts.push(i(OP_SELECT, vec![4, ffh, all0, 29, mid]));
        insts.push(i(OP_BITWISE_AND, vec![3, h_off, idx, 24]));
        insts.push(i(OP_IADD, vec![4, ffs, ffh, h_off]));
        insts.push(i(OP_SELECT, vec![4, own, all0, 29, ffs]));
        insts.push(i(OP_BITCAST, vec![3, st_f, own]));
        let ld_f = emit_ex(&mut insts, next(), st_ac, ld_ac, st_f);
        let h_bit = next();
        let is_h0 = next();
        let lw = next();
        let uw = next();
        let lh = next();
        let pk = next();
        insts.push(i(OP_BIT_FIELD_U_EXTRACT, vec![3, h_bit, idx, 31, 21]));
        insts.push(i(OP_IEQUAL, vec![2, is_h0, h_bit, 20]));
        insts.push(i(OP_SELECT, vec![3, lw, is_h0, st_f, ld_f]));
        insts.push(i(OP_SELECT, vec![3, uw, is_h0, ld_f, st_f]));
        insts.push(i(OP_INOT_EQUAL, vec![2, lh, lw, 28]));
        insts.push(i(OP_SELECT, vec![3, pk, lh, lw, uw]));
        insts.push(i(OP_STORE, vec![42, pk]));
        insts.push(i(OP_RETURN, vec![]));
        insts.push(i(OP_FUNCTION_END, vec![]));

        let spv = encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, id, 0], &insts, id);
        let (out, stats) = run(&spv).expect("should eliminate 1 dup ballot + 1 ff1");
        assert_eq!(stats.barriers_before, 4);
        assert_eq!(stats.barriers_after, 2);
        assert_eq!(stats.dup_ballots, 1);
        assert_eq!(stats.ff1_reused, 1);

        // Verify the surviving barriers no longer reuse the old hoisted OpAccessChain IDs.
        let (_, out_insts) = parse_module(&out).unwrap();
        let store_ptrs: Vec<u32> = out_insts
            .iter()
            .filter(|x| x.op == OP_STORE)
            .map(|x| x.ops[0])
            .collect();
        let load_ptrs: Vec<u32> = out_insts
            .iter()
            .filter(|x| x.op == OP_LOAD)
            .map(|x| x.ops[2])
            .collect();
        assert!(!store_ptrs.contains(&st_ac), "old shared st_ac must not be used");
        assert!(!load_ptrs.contains(&ld_ac), "old shared ld_ac must not be used");
    }

    #[test]
    fn non_dominating_ballot_in_sibling_branch_is_not_reused() {
        let mut insts = base_module();
        let mut id = 100u32;
        let mut next = || {
            let v = id;
            id += 1;
            v
        };
        insts.push(i(OP_FUNCTION, vec![1, 40, 0, 6]));
        insts.push(i(OP_LABEL, vec![41]));
        insts.push(i(OP_VARIABLE, vec![11, 42, SC_FUNCTION]));
        insts.push(i(OP_STORE, vec![42, 20]));
        let idx = next();
        let par = next();
        let cond = next();
        let p0 = next();
        let par0 = next();
        let bk0 = next();
        let s0 = next();
        let st_ac = next();
        let l0 = next();
        let ld_ac = next();
        insts.push(i(OP_LOAD, vec![3, idx, 35]));
        insts.push(i(OP_BITWISE_XOR, vec![3, par, idx, 24]));
        insts.push(i(OP_IEQUAL, vec![2, cond, idx, 20]));
        insts.push(i(OP_LOAD, vec![3, p0, 42]));
        insts.push(i(OP_BITWISE_AND, vec![3, par0, p0, 21]));
        insts.push(i(OP_IMUL, vec![3, bk0, par0, 25]));
        insts.push(i(OP_IADD, vec![3, s0, bk0, idx]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, st_ac, 36, s0]));
        insts.push(i(OP_IADD, vec![3, l0, bk0, par]));
        insts.push(i(OP_ACCESS_CHAIN, vec![9, ld_ac, 36, l0]));

        let b_left = next();
        let b_right = next();
        let b_merge = next();
        insts.push(i(OP_BRANCH_CONDITIONAL, vec![cond, b_left, b_right]));

        // Left branch: Ballot(cond) (does NOT dominate right branch!)
        insts.push(i(OP_LABEL, vec![b_left]));
        let bal1 = next();
        let b0_1 = next();
        insts.push(i(OP_GROUP_BALLOT, vec![5, bal1, 23, cond]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, b0_1, bal1, 0]));
        let _r1 = emit_ex(&mut insts, next(), st_ac, ld_ac, b0_1);
        insts.push(i(OP_BRANCH, vec![b_merge]));

        // Right branch: dup Ballot(cond) (must NOT reuse left branch's ballot!)
        insts.push(i(OP_LABEL, vec![b_right]));
        let bal2 = next();
        let b0_2 = next();
        insts.push(i(OP_GROUP_BALLOT, vec![5, bal2, 23, cond]));
        insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, b0_2, bal2, 0]));
        let _r2 = emit_ex(&mut insts, next(), st_ac, ld_ac, b0_2);
        insts.push(i(OP_BRANCH, vec![b_merge]));

        insts.push(i(OP_LABEL, vec![b_merge]));
        insts.push(i(OP_RETURN, vec![]));
        insts.push(i(OP_FUNCTION_END, vec![]));

        let spv = encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, id, 0], &insts, id);
        assert!(run(&spv).is_none(), "sibling branch ballot must not be reused");
    }

    #[test]
    fn ff1_math_matches_64bit_trailing_zeros_for_edge_pairs() {
        let eval = |lo: u32, hi: u32| -> i32 {
            let find_ilsb = |x: u32| -> i32 {
                if x == 0 { -1 } else { x.trailing_zeros() as i32 }
            };
            let lo_lsb = find_ilsb(lo);
            let hi_lsb = find_ilsb(hi);
            let lo_none = lo_lsb == -1;
            let hi_none = hi_lsb == -1;
            let mid = if lo_none { hi_lsb + 32 } else { lo_lsb };
            if lo_none && hi_none { -1 } else { mid }
        };
        let vals = [0u32, 1, 2, 0x8000_0000, 0x0001_0000, 0xffff_ffff, 0x1234_5678];
        for &lo in &vals {
            for &hi in &vals {
                let w = (lo as u64) | ((hi as u64) << 32);
                let expected = if w == 0 { -1 } else { w.trailing_zeros() as i32 };
                assert_eq!(eval(lo, hi), expected, "lo={lo:#x} hi={hi:#x}");
            }
        }
    }

    #[test]
    fn switch_defaults_off_and_toggles() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::remove_var("VICTORY_LANE_FF1_REUSE") };
        assert!(!enabled());
        unsafe { std::env::set_var("VICTORY_LANE_FF1_REUSE", "0") };
        assert!(!enabled());
        unsafe { std::env::set_var("VICTORY_LANE_FF1_REUSE", "1") };
        assert!(enabled());
        unsafe { std::env::set_var("VICTORY_LANE_FF1_REUSE", "0") };
        assert!(!enabled());
    }

    #[test]
    #[ignore]
    fn check_spv_dir() {
        let dir = std::env::var("VICTORY_CHECK_SPV_DIR").expect("set VICTORY_CHECK_SPV_DIR");
        let out_dir = format!("{dir}/ff1_out");
        let _ = std::fs::create_dir_all(&out_dir);
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "spv"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            let bytes = std::fs::read(entry.path()).unwrap();
            match run(&bytes) {
                Some((out, stats)) => {
                    println!("{name}: {stats:?}");
                    std::fs::write(format!("{out_dir}/{name}"), &out).unwrap();
                }
                None => println!("{name}: unchanged"),
            }
        }
    }
}
