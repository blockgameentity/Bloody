//! `VICTORY_TYPED_ZERO_ST=1` (off by default; keyed): specializes `typed_st`
//! call sites where every raw channel register is exact constant `+0`
//! (`0x0000_0000`, never `-0.0`).
//!
//! All 6 format kinds in `typed_format_conv.rs` (UNORM, SNORM, UINT, SINT, f16,
//! R11G11B10_FLOAT) encode `0x0000_0000` to `0`, so the `typed_enc` call chain
//! is replaced by computing only the `(m0, m1)` field masks from `(cnt, cls)`.
//! In `CS_ClearShaderBins` (`40c2f6963109560f`), all 4 `typed_st` calls pass
//! `(0, 0, 0, 0)`, removing both `typed_st` and `typed_enc` completely.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_spv::{
    Inst, OP_BITCAST, OP_CONSTANT, OP_COPY_OBJECT, OP_FUNCTION, OP_FUNCTION_END, OP_NAME, OP_TYPE_BOOL, OP_TYPE_INT,
    def_id, encode, find_functions, is_id_annotation, ops_of, rewrite_values, scan_meta, to_bytes, to_words,
};
use super::typed_zero_st_masks::ZeroBuild;
#[cfg(test)]
use super::typed_zero_st_masks::channel_mask;
#[cfg(test)]
use super::guard_spv::{OP_SELECT, OP_ULT};

const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_FUNCTION: u32 = Op::TypeFunction as u32;
const OP_TYPE_VOID: u32 = Op::TypeVoid as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_FUNCTION_PARAM: u32 = Op::FunctionParameter as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR: u32 = Op::ShiftRightLogical as u32;
#[cfg(test)]
const OP_IADD: u32 = Op::IAdd as u32;
#[cfg(test)]
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

pub(crate) fn enabled() -> bool {
    FORCE
        .with(Cell::get)
        .unwrap_or_else(|| std::env::var_os("VICTORY_TYPED_ZERO_ST").is_some_and(|v| v == "1"))
}

pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
}

struct EncCall {
    idx: usize,
    res: u32,
    k: u32,
    prev_acc: u32,
}

struct TypedStInfo {
    start: usize,
    end: usize,
    keep_params: usize,
    total_params: usize,
    enc_calls: Vec<EncCall>,
    v4uint_ty: u32,
    code_param: u32,
    raw_params: BTreeSet<u32>,
    keep_param_tys: Vec<u32>,
}

fn is_pure_taint_op(op: u32) -> bool {
    op == OP_COPY_OBJECT
        || op == OP_BITCAST
        || op == OP_BITWISE_AND
        || op == OP_BITWISE_OR
        || op == OP_SHL
        || op == OP_SHR
        || op == OP_COMPOSITE_CONSTRUCT
        || op == OP_COMPOSITE_EXTRACT
        || op == Op::BitFieldUExtract as u32
        || op == Op::BitFieldSExtract as u32
        || op == Op::ShiftRightArithmetic as u32
        || op == Op::ExtInst as u32
}

fn read_name(ops: &[u32]) -> Option<String> {
    let mut bytes = Vec::new();
    for &w in ops.get(1..)? {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8(bytes).ok();
            }
            bytes.push(b);
        }
    }
    None
}

fn push_name(out: &mut Vec<u32>, id: u32, name: &[u8]) {
    let mut ops = vec![id];
    for chunk in name.chunks(4) {
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        ops.push(u32::from_le_bytes(b));
    }
    out.extend(encode(OP_NAME, &ops));
}

#[allow(clippy::too_many_arguments)] fn find_typed_st(
    w: &[u32],
    insts: &[Inst],
    start: usize,
    end: usize,
    void_ty: u32,
    names: &BTreeMap<u32, String>,
    enc_fns: &BTreeSet<u32>,
    v4uint_tys: &BTreeSet<u32>,
    u32_const_vals: &BTreeMap<u32, u32>,
    zero_ids: &BTreeSet<u32>,
) -> Option<(u32, TypedStInfo)> {
    let fo = ops_of(w, insts[start]);
    let (ret, fn_id) = (fo[0], fo[1]);
    if ret != void_ty || names.get(&fn_id).map(String::as_str) != Some("typed_st") {
        return None;
    }
    let (mut params, mut enc_calls) = (Vec::new(), Vec::new());
    for (idx, &inst) in insts[start + 1..end].iter().enumerate() {
        let abs = start + 1 + idx;
        let o = ops_of(w, inst);
        if inst.op == OP_FUNCTION_PARAM {
            params.push((o[0], o[1]));
        } else if inst.op == OP_FUNCTION_CALL && enc_fns.contains(&o[2]) {
            if o.len() != 8 || !v4uint_tys.contains(&o[0]) {
                return None;
            }
            let k = *u32_const_vals.get(&o[6])?;
            enc_calls.push(EncCall { idx: abs, res: o[1], k, prev_acc: o[7] });
        }
    }
    if enc_calls.is_empty() || params.len() < 4 {
        return None;
    }
    // `(base: u64, off: u32, [len: u32,] code: u32, raw_0..raw_{m-1}: u32)`.
    let code_param = ops_of(w, insts[enc_calls[0].idx])[3];
    let code_pos = params.iter().position(|&(_, id)| id == code_param)?;
    if !matches!(code_pos, 2 | 3) || code_pos + 1 >= params.len() {
        return None;
    }
    if !enc_calls.iter().all(|c| ops_of(w, insts[c.idx])[3] == code_param) {
        return None;
    }
    if !enc_calls.windows(2).all(|p| p[1].prev_acc == p[0].res) {
        return None;
    }
    let chain_ok = enc_calls[..enc_calls.len() - 1].iter().enumerate().all(|(ci, c)| {
        let next_idx = enc_calls[ci + 1].idx;
        (start + 1..end).all(|i| i == c.idx || i == next_idx || !ops_of(w, insts[i]).contains(&c.res))
    });
    if !chain_ok {
        return None;
    }
    let seed_id = enc_calls[0].prev_acc;
    let seed_zero = (start + 1..end).any(|i| {
        let o = ops_of(w, insts[i]);
        insts[i].op == OP_COMPOSITE_CONSTRUCT
            && o.len() == 6
            && o[1] == seed_id
            && o[2..6].iter().all(|id| zero_ids.contains(id))
    });
    if !seed_zero {
        return None;
    }
    let keep_params = code_pos + 1;
    let raw_params = params[keep_params..].iter().map(|&(_, id)| id).collect();
    let keep_param_tys = params[..keep_params].iter().map(|&(ty, _)| ty).collect();
    let v4uint_ty = ops_of(w, insts[enc_calls[0].idx])[0];
    Some((
        fn_id,
        TypedStInfo {
            start,
            end,
            keep_params,
            total_params: params.len(),
            enc_calls,
            v4uint_ty,
            code_param,
            raw_params,
            keep_param_tys,
        },
    ))
}

/// Specializes all-zero `typed_st` calls in `bytes`. Returns `None` if nothing changed.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    let mut names = BTreeMap::new();
    let (mut u32_ty, mut bool_ty, mut void_ty) = (None, None, None);
    let mut u32_consts = BTreeMap::new();
    let mut u32_const_vals = BTreeMap::new();
    let mut zero_ids = BTreeSet::new();
    let mut fn_types = BTreeMap::new();
    let mut scalar32_tys = BTreeSet::new();
    let mut v4uint_tys = BTreeSet::new();

    for &i in &insts[..meta.first_fn_inst] {
        let o = ops_of(&w, i);
        match i.op {
            OP_NAME => {
                if let Some(s) = read_name(o) {
                    names.insert(o[0], s);
                }
            }
            OP_TYPE_VOID => void_ty = Some(o[0]),
            OP_TYPE_BOOL => bool_ty = Some(o[0]),
            OP_TYPE_INT if o.len() >= 3 && o[1] == 32 => {
                scalar32_tys.insert(o[0]);
                if o[2] == 0 {
                    u32_ty = Some(o[0]);
                }
            }
            OP_TYPE_FLOAT if o.len() >= 2 && o[1] == 32 => {
                scalar32_tys.insert(o[0]);
            }
            OP_TYPE_VECTOR if o.len() == 3 && Some(o[1]) == u32_ty && o[2] == 4 => {
                v4uint_tys.insert(o[0]);
            }
            OP_TYPE_FUNCTION if o.len() >= 2 && Some(o[1]) == void_ty => {
                fn_types.insert(o[2..].to_vec(), o[0]);
            }
            OP_CONSTANT if o.len() == 3 => {
                if Some(o[0]) == u32_ty {
                    u32_consts.entry(o[2]).or_insert(o[1]);
                    u32_const_vals.insert(o[1], o[2]);
                }
                if scalar32_tys.contains(&o[0]) && o[2] == 0 {
                    zero_ids.insert(o[1]);
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 && scalar32_tys.contains(&o[0]) => {
                zero_ids.insert(o[1]);
            }
            _ => {}
        }
    }
    let (u32_ty, bool_ty, void_ty) = (u32_ty?, bool_ty?, void_ty?);
    let enc_fns: BTreeSet<u32> = names.iter().filter(|(_, n)| *n == "typed_enc").map(|(&id, _)| id).collect();
    if enc_fns.is_empty() {
        return None;
    }

    let funcs = find_functions(&insts);
    let mut infos = BTreeMap::new();
    for &(start, end) in &funcs {
        if let Some((fn_id, info)) =
            find_typed_st(&w, &insts, start, end, void_ty, &names, &enc_fns, &v4uint_tys, &u32_const_vals, &zero_ids)
        {
            infos.insert(fn_id, info);
        }
    }
    if infos.is_empty() {
        return None;
    }

    let mut rewrite_calls = BTreeMap::new();
    let mut st_callers: BTreeMap<u32, usize> = infos.keys().map(|&id| (id, 0)).collect();
    for (idx, &inst) in insts.iter().enumerate() {
        if inst.op != OP_FUNCTION_CALL {
            continue;
        }
        let o = ops_of(&w, inst);
        if let Some(info) = infos.get(&o[2]) {
            let args = &o[3..];
            if args.len() == info.total_params && args[info.keep_params..].iter().all(|a| zero_ids.contains(a)) {
                rewrite_calls.insert(idx, o[2]);
            } else {
                *st_callers.entry(o[2]).or_default() += 1;
            }
        }
    }
    if rewrite_calls.is_empty() {
        return None;
    }

    let mut zb = ZeroBuild {
        bound: w[3],
        u32_ty,
        bool_ty,
        void_ty,
        u32_consts,
        fn_types,
        new_globals: Vec::new(),
        new_names: Vec::new(),
        new_fns: Vec::new(),
    };
    let mut zero_fns = BTreeMap::new();
    for &callee in rewrite_calls.values() {
        if zero_fns.contains_key(&callee) {
            continue;
        }
        let info = &infos[&callee];
        let (new_id, fn_ty) = (zb.fresh(), zb.fn_type(&info.keep_param_tys));
        clone_zero_fn(&w, &insts, info, new_id, fn_ty, &mut zb)?;
        zero_fns.insert(callee, new_id);
        push_name(&mut zb.new_names, new_id, b"typed_st_zero\0");
    }

    let dead_st: BTreeSet<u32> = st_callers.iter().filter(|&(_, &c)| c == 0).map(|(&id, _)| id).collect();
    let mut drop_fns = dead_st.clone();
    let enc_live = funcs.iter().any(|&(s, e)| {
        !dead_st.contains(&ops_of(&w, insts[s])[1])
            && insts[s + 1..e].iter().any(|i| i.op == OP_FUNCTION_CALL && enc_fns.contains(&ops_of(&w, *i)[2]))
    });
    if !enc_live {
        drop_fns.extend(enc_fns.iter().copied());
    }
    let drop_ranges: Vec<(usize, usize)> =
        funcs.iter().copied().filter(|&(s, _)| drop_fns.contains(&ops_of(&w, insts[s])[1])).collect();
    let mut drop_ids = drop_fns;
    for &(s, e) in &drop_ranges {
        for &i in &insts[s..=e] {
            if let Some(id) = def_id(&w, i) {
                drop_ids.insert(id);
            }
        }
    }
    let in_dropped = |idx: usize| drop_ranges.iter().any(|&(s, e)| idx >= s && idx <= e);

    let mut out = w[..5].to_vec();
    let first_annot =
        insts[..meta.first_fn_inst].iter().position(|i| is_id_annotation(i.op)).unwrap_or(meta.first_fn_inst);
    for (idx, &inst) in insts.iter().enumerate() {
        if idx == first_annot {
            out.extend_from_slice(&zb.new_names);
        }
        if idx == meta.first_fn_inst {
            out.extend_from_slice(&zb.new_globals);
        }
        if in_dropped(idx) || (is_id_annotation(inst.op) && drop_ids.contains(&ops_of(&w, inst)[0])) {
            continue;
        }
        if let Some(&old_callee) = rewrite_calls.get(&idx) {
            let o = ops_of(&w, inst);
            let mut nops = Vec::with_capacity(3 + infos[&old_callee].keep_params);
            nops.extend([o[0], o[1], zero_fns[&old_callee]]);
            nops.extend_from_slice(&o[3..3 + infos[&old_callee].keep_params]);
            out.extend(encode(OP_FUNCTION_CALL, &nops));
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
    }
    out.extend_from_slice(&zb.new_fns);
    out[3] = zb.bound;
    Some(to_bytes(&out))
}

fn clone_zero_fn(
    w: &[u32],
    insts: &[Inst],
    info: &TypedStInfo,
    new_id: u32,
    fn_ty: u32,
    zb: &mut ZeroBuild,
) -> Option<()> {
    let mut id_map = BTreeMap::new();
    let enc_idxs: BTreeSet<usize> = info.enc_calls.iter().map(|c| c.idx).collect();
    let (first_acc, last_enc) = (info.enc_calls[0].prev_acc, info.enc_calls.last()?);
    let ks: Vec<u32> = info.enc_calls.iter().map(|c| c.k).collect();

    let mut tainted = info.raw_params.clone();
    let mut skip = BTreeSet::new();
    #[allow(clippy::needless_range_loop)] for abs in info.start + 1..info.end {
        if enc_idxs.contains(&abs) {
            continue;
        }
        let inst = insts[abs];
        let o = ops_of(w, inst);
        if inst.op == OP_FUNCTION_PARAM {
            if info.raw_params.contains(&o[1]) {
                skip.insert(abs);
            }
            continue;
        }
        let def_pos = defined_id_index(inst.op as u16).flatten();
        if o.iter().enumerate().any(|(pos, id)| Some(pos) != def_pos && tainted.contains(id)) {
            if !is_pure_taint_op(inst.op) {
                return None;
            }
            let d = *o.get(def_pos?)?;
            tainted.insert(d);
            skip.insert(abs);
        }
    }
    if let Some(seed_idx) = (info.start + 1..info.end).find(|&i| def_id(w, insts[i]) == Some(first_acc))
        && insts[seed_idx].op == OP_COMPOSITE_CONSTRUCT
        && !(info.start + 1..info.end).any(|i| {
            i != seed_idx && !enc_idxs.contains(&i) && !skip.contains(&i) && ops_of(w, insts[i]).contains(&first_acc)
        })
    {
        skip.insert(seed_idx);
    }

    #[allow(clippy::needless_range_loop)] for abs in info.start + 1..info.end {
        if skip.contains(&abs) || (enc_idxs.contains(&abs) && abs != last_enc.idx) {
            continue;
        }
        if let Some(old) = def_id(w, insts[abs]) {
            id_map.insert(old, zb.fresh());
        }
    }
    let (code_new, last_new) = (*id_map.get(&info.code_param)?, *id_map.get(&last_enc.res)?);
    let fo = ops_of(w, insts[info.start]);
    zb.new_fns.extend(encode(OP_FUNCTION, &[fo[0], new_id, fo[2], fn_ty]));
    #[allow(clippy::needless_range_loop)] for abs in info.start + 1..info.end {
        if skip.contains(&abs) {
            continue;
        }
        if abs == last_enc.idx {
            zb.emit_zero_masks(code_new, info.v4uint_ty, &ks, last_new);
            continue;
        }
        if enc_idxs.contains(&abs) {
            continue;
        }
        let inst = insts[abs];
        let mut words = w[inst.at..inst.at + inst.len].to_vec();
        rewrite_values(inst.op, &mut words[1..], |id| id_map.get(&id).copied().unwrap_or(id)).then_some(())?;
        if let Some(p) = defined_id_index(inst.op as u16).flatten()
            && let Some(slot) = words.get_mut(1 + p)
        {
            *slot = id_map.get(slot).copied().unwrap_or(*slot);
        }
        zb.new_fns.extend_from_slice(&words);
    }
    zb.new_fns.extend(encode(OP_FUNCTION_END, &[]));
    Some(())
}

#[cfg(test)]
#[path = "tests_typed_zero_st.rs"]
mod tests;
