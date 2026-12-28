//! Bit-packing for structured-CFG constant-only `Function` flag variables (`VICTORY_FLAG_PACK`, default on, `=0` off; keyed).
//!
//! `structure.rs` emits one `OpVariable %_ptr_Function_int Function` per deferred jump/exit flag.
//! On large multi-exit compute shaders like `CS_ScreenProbes_ActivateRays` (`19f092b5`), ~400 such
//! variables only ever store small non-negative integer constants (634 bits total = 19–20 `uint32` words),
//! yet each occupies a full 32-bit slot and inflates register pressure and local memory spills.
//!
//! To keep SPIR-V and SASS compact:
//! 1. Forward dirty-word CFG analysis drops redundant zero-inits in clean blocks (including all 395
//!    in `19f092b5` `%231`) and turns the first store to a clean word into a single constant store.
//! 2. Within each basic block (and across calls/barriers, which cannot touch non-escaping `Function`
//!    locals, plus single-predecessor unconditional fallthroughs), consecutive stores to the same word
//!    coalesce into one `Load + (And) + (Or) + Store` (omitting `Or` for `0` and `And` for all-ones),
//!    redundant stores drop, known-constant loads forward, and loads share one cached word load.
//! 3. Loads consumed solely by `OpIEqual`/`OpINotEqual` against in-range `OpConstant %int` values
//!    use `OpBitwiseAnd %word %mask` + direct compare against `c << offset` (or `0` for `0` and
//!    1-bit `1`), eliminating both `OpBitFieldUExtract` and `OpBitcast`.
//! 4. Ultra-hot flags written more than `MAX_FLAG_STORES` times remain unpacked so a handful of
//!    deferred-return flags do not turn hundreds of plain stores into read-modify-write sequences.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

#[path = "flag_pack_cfg.rs"]
mod cfg;

#[cfg(test)]
pub(in crate::emitter) use cfg::{Inst, encode_module, parse_module};
#[cfg(not(test))]
use cfg::{Inst, encode_module, parse_module};
use cfg::{
    Ctx, OP_BITCAST, OP_BITFIELD_UEXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH,
    OP_CONSTANT, OP_FUNCTION, OP_FUNCTION_END, OP_IEQUAL,
    OP_INOT_EQUAL, OP_LABEL, OP_LOAD, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_STORE,
    OP_TYPE_INT, OP_TYPE_POINTER, OP_VARIABLE, SC_FUNCTION, Slot, assign_affinity, assign_ffd,
    compute_dirty_words, find_mask_cmp_loads, is_barrier_or_call,
    is_terminator_or_merge, rewrite_aliases,
};

const MAX_FLAG_BITS: u32 = 16;
/// Skip packing individual flags written more than this many times (e.g. `19f092b5`'s 7 hottest
/// flags account for 26% of all stores; keeping them unpacked drops ~1.7k RMW instructions while
/// still packing 396/403 flags into 19 words).
const MAX_FLAG_STORES: u32 = 48;

/// Summary counts from [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) vars_packed: usize,
    pub(crate) pack_words: usize,
    pub(crate) total_bits: usize,
    pub(crate) forwarded_loads: usize,
    pub(crate) coalesced_stores: usize,
    pub(crate) dropped_stores: usize,
    pub(crate) mask_cmp_loads: usize,
}

/// Whether `VICTORY_FLAG_PACK` is on (the default; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_FLAG_PACK")
}

/// Applies `flag_pack` in place to `spirv` unless `VICTORY_FLAG_PACK=0`.
/// Variables in `protected` (e.g. guest register variables tracked by `Emitter::vars`) are never packed.
pub(crate) fn apply(spirv: &mut Vec<u8>, protected: &HashSet<u32>) {
    if !enabled() {
        return;
    }
    if let Some((out, stats)) = run_excluding(spirv, protected) {
        tracing::debug!(
            vars_packed = stats.vars_packed,
            pack_words = stats.pack_words,
            total_bits = stats.total_bits,
            forwarded_loads = stats.forwarded_loads,
            coalesced_stores = stats.coalesced_stores,
            dropped_stores = stats.dropped_stores,
            mask_cmp_loads = stats.mask_cmp_loads,
            "flag_pack finished"
        );
        *spirv = out;
    }
}

#[derive(Default, Clone, Copy)]
struct WordState {
    cached_val: Option<u32>,
    known_const: Option<u32>,
    pending_clear: u32,
    pending_set: u32,
}

#[derive(Clone, Copy)]
struct MaskCmpState {
    masked_id: u32,
    offset: u32,
    width: u32,
}

/// Bit-packs eligible constant-only `Function` `int` flag variables. Returns `None` if nothing shrinks.
#[cfg(test)]
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_excluding(spirv, &HashSet::default())
}

/// Bit-packs eligible constant-only `Function` `int` flag variables, skipping IDs in `protected`.
pub(crate) fn run_excluding(spirv: &[u8], protected: &HashSet<u32>) -> Option<(Vec<u8>, Stats)> {
    let (header, mut insts) = parse_module(spirv)?;
    let excluded = cfg::excluded_flags(&insts, protected)?;
    let mut bool_ty = 0;
    let mut i32_ty = 0;
    let mut u32_ty = 0;
    let mut ptr_fn_i32 = 0;
    let mut ptr_fn_u32 = 0;
    let mut u32_consts: HashMap<u32, u32> = HashMap::default();
    let mut i32_const_val: HashMap<u32, i32> = HashMap::default();
    let mut i32_const_id: HashMap<u32, u32> = HashMap::default();

    for i in &insts {
        match i.op {
            op if op == Op::TypeBool as u32 && i.ops.len() == 1 => bool_ty = i.ops[0],
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 && i.ops[2] == 1 => i32_ty = i.ops[0],
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 && i.ops[2] == 0 => u32_ty = i.ops[0],
            OP_TYPE_POINTER if i.ops.len() == 3 && i.ops[1] == SC_FUNCTION => {
                if i.ops[2] == i32_ty && i32_ty != 0 {
                    ptr_fn_i32 = i.ops[0];
                } else if i.ops[2] == u32_ty && u32_ty != 0 {
                    ptr_fn_u32 = i.ops[0];
                }
            }
            OP_CONSTANT if i.ops.len() == 3 && u32_ty != 0 && i.ops[0] == u32_ty => {
                u32_consts.entry(i.ops[2]).or_insert(i.ops[1]);
            }
            OP_CONSTANT if i.ops.len() == 3 && i32_ty != 0 && i.ops[0] == i32_ty => {
                let v = i.ops[2] as i32;
                i32_const_val.insert(i.ops[1], v);
                if v >= 0 {
                    i32_const_id.entry(v as u32).or_insert(i.ops[1]);
                }
            }
            _ => {}
        }
    }
    if i32_ty == 0 || u32_ty == 0 || ptr_fn_i32 == 0 {
        return None;
    }

    let mut ctx = Ctx {
        bound: header[3],
        bool_ty,
        i32_ty,
        u32_ty,
        ptr_fn_i32,
        ptr_fn_u32,
        need_ptr_fn_u32: false,
        u32_consts,
        new_consts: Vec::new(),
        i32_const_val,
        i32_const_id,
    };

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

    let mut stats = Stats::default();
    let mut removed_vars: HashSet<u32> = HashSet::default();
    for &(fs, fe) in funcs.iter().rev() {
        if let Some((new_body, fn_removed)) = pack_function(&insts[fs + 1..fe], &mut ctx, &excluded, &mut stats) {
            removed_vars.extend(fn_removed);
            insts.splice(fs + 1..fe, new_body);
        }
    }

    if removed_vars.is_empty() {
        return None;
    }

    // Drop any OpName / OpMemberName / OpDecorate* targeting removed variable/forwarded-load IDs.
    insts.retain(|i| {
        !(super::guard_spv::is_id_annotation(i.op)
            && i.ops.first().is_some_and(|id| removed_vars.contains(id)))
    });

    // Emit `_ptr_Function_uint` if the module didn't already have one.
    if ctx.need_ptr_fn_u32 {
        let pos = insts
            .iter()
            .rposition(|i| i.op == OP_TYPE_POINTER)
            .map(|p| p + 1)
            .or_else(|| insts.iter().position(|i| i.op == OP_FUNCTION))
            .unwrap_or(insts.len());
        insts.insert(pos, Inst { op: OP_TYPE_POINTER, ops: vec![ctx.ptr_fn_u32, SC_FUNCTION, ctx.u32_ty] });
    }
    if !ctx.new_consts.is_empty() {
        let pos = insts
            .iter()
            .position(|i| i.op == OP_FUNCTION)
            .unwrap_or(insts.len());
        let extra = std::mem::take(&mut ctx.new_consts);
        insts.splice(pos..pos, extra);
    }

    Some((encode_module(header, &insts, ctx.bound), stats))
}

fn flush_word(
    bv: u32,
    ws: &mut WordState,
    ctx: &mut Ctx,
    out: &mut Vec<Inst>,
    stats: &mut Stats,
    pending_stores_in_word: &mut u32,
) {
    if ws.pending_clear == 0 {
        *pending_stores_in_word = 0;
        return;
    }
    let clear = ws.pending_clear;
    let set = ws.pending_set;
    ws.pending_clear = 0;
    ws.pending_set = 0;
    if *pending_stores_in_word > 1 {
        stats.coalesced_stores += (*pending_stores_in_word - 1) as usize;
    }
    *pending_stores_in_word = 0;

    if let Some(prev) = ws.known_const {
        let next = (prev & !clear) | set;
        if next == prev {
            stats.dropped_stores += 1;
            return;
        }
        let c_next = ctx.const_u32(next);
        out.push(Inst { op: OP_STORE, ops: vec![bv, c_next] });
        ws.cached_val = Some(c_next);
        ws.known_const = Some(next);
        return;
    }

    let cur = match ws.cached_val {
        Some(v) => v,
        None => {
            let (id, i_ld) = ctx.emit(OP_LOAD, ctx.u32_ty, &[bv]);
            out.push(i_ld);
            id
        }
    };
    let nxt = if clear == set {
        let bits = ctx.const_u32(set);
        let (id, i_or) = ctx.emit(OP_BITWISE_OR, ctx.u32_ty, &[cur, bits]);
        out.push(i_or);
        id
    } else if set == 0 {
        let mask = ctx.const_u32(!clear);
        let (id, i_and) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[cur, mask]);
        out.push(i_and);
        id
    } else {
        let mask = ctx.const_u32(!clear);
        let bits = ctx.const_u32(set);
        let (cleared, i_and) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[cur, mask]);
        let (id, i_or) = ctx.emit(OP_BITWISE_OR, ctx.u32_ty, &[cleared, bits]);
        out.push(i_and);
        out.push(i_or);
        id
    };
    out.push(Inst { op: OP_STORE, ops: vec![bv, nxt] });
    ws.cached_val = Some(nxt);
}

fn pack_function(body: &[Inst], ctx: &mut Ctx, protected: &HashSet<u32>, stats: &mut Stats) -> Option<(Vec<Inst>, Vec<u32>)> {
    let entry_label = body.iter().position(|i| i.op == OP_LABEL)?;
    let mut cands: HashMap<u32, (u32, bool, u32)> = HashMap::default(); // var -> (max_val, ok, store_cnt)
    let mut last_var_at = entry_label;
    for (k, i) in body.iter().enumerate().skip(entry_label + 1) {
        if i.op == OP_VARIABLE {
            last_var_at = k;
            if i.ops.len() == 3 && i.ops[0] == ctx.ptr_fn_i32 && i.ops[2] == SC_FUNCTION && !protected.contains(&i.ops[1]) {
                cands.insert(i.ops[1], (0, true, 0));
            }
        } else {
            break;
        }
    }
    if cands.len() < 2 {
        return None;
    }

    for i in body.iter().skip(entry_label + 1) {
        if i.op == OP_VARIABLE {
            continue;
        }
        if i.op == OP_STORE && i.ops.len() == 2 && cands.contains_key(&i.ops[0]) {
            let entry = cands.get_mut(&i.ops[0]).unwrap();
            match ctx.i32_const_val.get(&i.ops[1]).copied() {
                Some(v) if v >= 0 => {
                    let uv = v as u32;
                    let width = if uv <= 1 { 1 } else { 32 - uv.leading_zeros() };
                    if width > MAX_FLAG_BITS {
                        entry.1 = false;
                    } else {
                        entry.0 = entry.0.max(uv);
                        entry.2 += 1;
                    }
                }
                _ => entry.1 = false,
            }
            continue;
        }
        if i.op == OP_LOAD && i.ops.len() == 3 && i.ops[0] == ctx.i32_ty && cands.contains_key(&i.ops[2]) {
            continue;
        }
        let ops_start = match defined_id_index(i.op as u16) {
            Some(Some(1)) if i.ops.len() >= 2 => 2,
            Some(Some(0)) if !i.ops.is_empty() => 1,
            _ => 0,
        };
        for &id in &i.ops[ops_start..] {
            if let Some(entry) = cands.get_mut(&id) {
                entry.1 = false;
            }
        }
    }

    let eligible: Vec<(u32, u32)> = cands
        .into_iter()
        .filter_map(|(var, (max_val, ok, store_cnt))| {
            if !ok || store_cnt == 0 || store_cnt > MAX_FLAG_STORES {
                return None;
            }
            let width = if max_val <= 1 { 1 } else { 32 - max_val.leading_zeros() };
            Some((var, width))
        })
        .collect();
    if eligible.len() < 2 {
        return None;
    }

    let var_width: HashMap<u32, u32> = eligible.iter().copied().collect();

    // Build co-store affinity across blocks with 2..=16 eligible flag stores (skips the giant init block).
    let mut affinity: HashMap<(u32, u32), u32> = HashMap::default();
    let mut blk_stores: Vec<u32> = Vec::new();
    let record_blk = |blk_stores: &mut Vec<u32>, affinity: &mut HashMap<(u32, u32), u32>| {
        blk_stores.sort_unstable();
        blk_stores.dedup();
        if (2..=16).contains(&blk_stores.len()) {
            for a_i in 0..blk_stores.len() {
                for b_i in a_i + 1..blk_stores.len() {
                    *affinity.entry((blk_stores[a_i], blk_stores[b_i])).or_default() += 1;
                }
            }
        }
        blk_stores.clear();
    };
    for i in body.iter().skip(entry_label + 1) {
        if i.op == OP_STORE && i.ops.len() == 2 && var_width.contains_key(&i.ops[0]) {
            blk_stores.push(i.ops[0]);
        } else if i.op == OP_LABEL || is_terminator_or_merge(i.op) || is_barrier_or_call(i.op) {
            record_blk(&mut blk_stores, &mut affinity);
        }
    }
    record_blk(&mut blk_stores, &mut affinity);

    let (ffd_bins, ffd_assign) = assign_ffd(&eligible);
    let (bins, assign) = if !affinity.is_empty() {
        let (aff_bins, aff_assign) = assign_affinity(&eligible, &affinity);
        if aff_bins.len() <= ffd_bins.len() + 2 && aff_bins.len() < eligible.len() {
            (aff_bins, aff_assign)
        } else {
            (ffd_bins, ffd_assign)
        }
    } else {
        (ffd_bins, ffd_assign)
    };
    if bins.len() >= eligible.len() {
        return None;
    }

    let total_bits: usize = eligible.iter().map(|&(_, w)| w as usize).sum();
    let mask_cmp_loads = find_mask_cmp_loads(body, entry_label, ctx, &var_width);

    if ctx.ptr_fn_u32 == 0 {
        ctx.ptr_fn_u32 = ctx.next_id();
        ctx.need_ptr_fn_u32 = true;
    }
    let ptr_fn_u32 = ctx.ptr_fn_u32;
    let bin_vars: Vec<u32> = (0..bins.len()).map(|_| ctx.next_id()).collect();
    let mut slots: HashMap<u32, Slot> = HashMap::default();
    let mut bin_flags: HashMap<u32, Vec<u32>> = HashMap::default();
    for (var, bi, off, width) in assign {
        slots.insert(var, Slot { word_var: bin_vars[bi], offset: off, width });
        bin_flags.entry(bin_vars[bi]).or_default().push(var);
    }
    let (preds, loop_headers, dirty_by_label) =
        compute_dirty_words(body, entry_label, &slots, &ctx.i32_const_val);

    let c0 = ctx.const_u32(0);
    let mut out = Vec::with_capacity(body.len() + bins.len() * 2 + 64);
    let mut new_vars_inserted = false;
    let mut word_state: HashMap<u32, WordState> = HashMap::default();
    let mut word_pending_cnt: HashMap<u32, u32> = HashMap::default();
    let mut known_flag_const: HashMap<u32, u32> = HashMap::default();
    let mut mask_cmp_state: HashMap<u32, MaskCmpState> = HashMap::default();
    let mut copy_alias: HashMap<u32, u32> = HashMap::default();
    let mut keep_next_label: Option<u32> = None;

    let flush_all = |word_state: &mut HashMap<u32, WordState>,
                     word_pending_cnt: &mut HashMap<u32, u32>,
                     ctx: &mut Ctx,
                     out: &mut Vec<Inst>,
                     stats: &mut Stats| {
        for &bv in &bin_vars {
            if let Some(ws) = word_state.get_mut(&bv) {
                let cnt = word_pending_cnt.entry(bv).or_default();
                flush_word(bv, ws, ctx, out, stats, cnt);
            }
        }
    };

    for (k, i) in body.iter().enumerate() {
        if i.op == OP_LABEL {
            flush_all(&mut word_state, &mut word_pending_cnt, ctx, &mut out, stats);
            let lbl = i.ops.first().copied().unwrap_or(0);
            if k != entry_label && keep_next_label != Some(lbl) {
                word_state.clear();
                known_flag_const.clear();
                if new_vars_inserted {
                    let dirty = dirty_by_label.get(&lbl);
                    for &bv in &bin_vars {
                        if dirty.is_none_or(|d| !d.contains(&bv)) {
                            word_state.insert(
                                bv,
                                WordState { cached_val: Some(c0), known_const: Some(0), pending_clear: 0, pending_set: 0 },
                            );
                            if let Some(flags) = bin_flags.get(&bv) {
                                for &f in flags {
                                    known_flag_const.insert(f, 0);
                                }
                            }
                        }
                    }
                }
            }
            keep_next_label = None;
            out.push(i.clone());
            continue;
        }
        if i.op == OP_VARIABLE && i.ops.len() == 3 && slots.contains_key(&i.ops[1]) {
            if k == last_var_at && !new_vars_inserted {
                insert_bin_vars(&bin_vars, ptr_fn_u32, c0, &slots, &mut out, &mut word_state, &mut known_flag_const);
                new_vars_inserted = true;
            }
            continue;
        }
        if k == last_var_at && !new_vars_inserted {
            out.push(i.clone());
            insert_bin_vars(&bin_vars, ptr_fn_u32, c0, &slots, &mut out, &mut word_state, &mut known_flag_const);
            new_vars_inserted = true;
            continue;
        }
        if i.op == OP_STORE && i.ops.len() == 2 && let Some(&slot) = slots.get(&i.ops[0]) {
            let val = ctx.i32_const_val[&i.ops[1]] as u32;
            if known_flag_const.get(&i.ops[0]) == Some(&val) {
                stats.dropped_stores += 1;
                continue;
            }
            known_flag_const.insert(i.ops[0], val);
            let mask = ((1u32 << slot.width) - 1) << slot.offset;
            let ws = word_state.entry(slot.word_var).or_default();
            ws.pending_clear |= mask;
            ws.pending_set = (ws.pending_set & !mask) | (val << slot.offset);
            *word_pending_cnt.entry(slot.word_var).or_default() += 1;
            continue;
        }
        if i.op == OP_LOAD && i.ops.len() == 3 && let Some(&slot) = slots.get(&i.ops[2]) {
            if let Some(&known) = known_flag_const.get(&i.ops[2])
                && let Some(&c_id) = ctx.i32_const_id.get(&known)
            {
                copy_alias.insert(i.ops[1], c_id);
                stats.forwarded_loads += 1;
                continue;
            }
            let ws = word_state.entry(slot.word_var).or_default();
            let cnt = word_pending_cnt.entry(slot.word_var).or_default();
            flush_word(slot.word_var, ws, ctx, &mut out, stats, cnt);
            let cur = match ws.cached_val {
                Some(v) => v,
                None => {
                    let (id, i_ld) = ctx.emit(OP_LOAD, ctx.u32_ty, &[slot.word_var]);
                    out.push(i_ld);
                    ws.cached_val = Some(id);
                    id
                }
            };
            if mask_cmp_loads.contains(&i.ops[1]) {
                let field_mask = ((1u32 << slot.width) - 1) << slot.offset;
                let c_mask = ctx.const_u32(field_mask);
                let (masked_id, i_and) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[cur, c_mask]);
                out.push(i_and);
                mask_cmp_state.insert(i.ops[1], MaskCmpState { masked_id, offset: slot.offset, width: slot.width });
                stats.mask_cmp_loads += 1;
                continue;
            }
            let c_off = ctx.const_u32(slot.offset);
            let c_w = ctx.const_u32(slot.width);
            let (ext, i_ext) = ctx.emit(OP_BITFIELD_UEXTRACT, ctx.u32_ty, &[cur, c_off, c_w]);
            out.push(i_ext);
            out.push(Inst { op: OP_BITCAST, ops: vec![ctx.i32_ty, i.ops[1], ext] });
            continue;
        }
        if matches!(i.op, OP_IEQUAL | OP_INOT_EQUAL) && i.ops.len() == 4 && i.ops[0] == ctx.bool_ty {
            let rewritten = if let Some(&ms) = mask_cmp_state.get(&i.ops[2]) {
                Some((ms, ctx.i32_const_val[&i.ops[3]] as u32))
            } else if let Some(&ms) = mask_cmp_state.get(&i.ops[3]) {
                Some((ms, ctx.i32_const_val[&i.ops[2]] as u32))
            } else {
                None
            };
            if let Some((ms, cv)) = rewritten {
                let (new_op, rhs) = if ms.width == 1 && cv == 1 {
                    let flipped = if i.op == OP_IEQUAL { OP_INOT_EQUAL } else { OP_IEQUAL };
                    (flipped, c0)
                } else {
                    (i.op, ctx.const_u32(cv << ms.offset))
                };
                out.push(Inst { op: new_op, ops: vec![ctx.bool_ty, i.ops[1], ms.masked_id, rhs] });
                continue;
            }
        }
        // Note: OpFunctionCall / barriers cannot touch non-escaping Function-scope bin_vars.
        if is_terminator_or_merge(i.op) {
            flush_all(&mut word_state, &mut word_pending_cnt, ctx, &mut out, stats);
            if !matches!(i.op, OP_LOOP_MERGE | OP_SELECTION_MERGE) {
                if i.op == OP_BRANCH
                    && i.ops.len() == 1
                    && preds.get(&i.ops[0]).copied() == Some(1)
                    && !loop_headers.contains(&i.ops[0])
                {
                    keep_next_label = Some(i.ops[0]);
                } else {
                    keep_next_label = None;
                    word_state.clear();
                    known_flag_const.clear();
                }
            }
            out.push(i.clone());
            continue;
        }
        out.push(i.clone());
    }
    flush_all(&mut word_state, &mut word_pending_cnt, ctx, &mut out, stats);
    rewrite_aliases(&mut out, &copy_alias)?;

    stats.vars_packed += slots.len();
    stats.pack_words += bins.len();
    stats.total_bits += total_bits;
    let mut removed: Vec<u32> = slots.into_keys().collect();
    removed.extend(copy_alias.into_keys());
    removed.extend(mask_cmp_state.into_keys());
    Some((out, removed))
}

fn insert_bin_vars(
    bin_vars: &[u32],
    ptr_fn_u32: u32,
    c0: u32,
    slots: &HashMap<u32, Slot>,
    out: &mut Vec<Inst>,
    word_state: &mut HashMap<u32, WordState>,
    known_flag_const: &mut HashMap<u32, u32>,
) {
    for &bv in bin_vars {
        out.push(Inst { op: OP_VARIABLE, ops: vec![ptr_fn_u32, bv, SC_FUNCTION] });
    }
    for &bv in bin_vars {
        out.push(Inst { op: OP_STORE, ops: vec![bv, c0] });
        word_state.insert(bv, WordState { cached_val: Some(c0), known_const: Some(0), pending_clear: 0, pending_set: 0 });
    }
    for &f in slots.keys() {
        known_flag_const.insert(f, 0);
    }
}
