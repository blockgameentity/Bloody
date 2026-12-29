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
use cfg::{
    Ctx, OP_BITCAST, OP_BITFIELD_UEXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH,
    OP_CONSTANT, OP_FUNCTION, OP_IEQUAL, OP_INOT_EQUAL, OP_LABEL, OP_LOAD,
    OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_STORE, OP_TYPE_INT, OP_TYPE_POINTER, OP_VARIABLE,
    PackScratch, SC_FUNCTION, Slot, assign_affinity, assign_ffd, compute_dirty_words,
    excluded_flags, find_mask_cmp_loads, is_barrier_or_call, is_terminator_or_merge, push_words,
    rewrite_aliases_words,
};
use super::guard_spv::{Inst as WInst, find_functions, is_id_annotation, ops_of, to_bytes, to_words};

const MAX_FLAG_BITS: u32 = 16;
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

#[cfg(test)]
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_excluding(spirv, &HashSet::default())
}

/// Bit-packs eligible constant-only `Function` `int` flag variables, skipping IDs in `protected`.
pub(crate) fn run_excluding(spirv: &[u8], protected: &HashSet<u32>) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(spirv)?;
    if w[0] != victory_spirv::MAGIC { return None; }
    let init_bound = (w[3] as usize).max(1) + 1;
    let excluded = excluded_flags(&w, &insts, init_bound, protected)?;
    let (mut bool_ty, mut i32_ty, mut u32_ty, mut ptr_fn_i32, mut ptr_fn_u32) = (0, 0, 0, 0, 0);
    let mut u32_consts: HashMap<u32, u32> = HashMap::default();
    let mut i32_const_val = vec![0i32; init_bound];
    let mut i32_has_val = vec![false; init_bound];
    let mut i32_const_id: HashMap<u32, u32> = HashMap::default();
    let type_bool_op = Op::TypeBool as u32;

    for &i in &insts {
        if i.op == OP_FUNCTION { break; }
        let o = ops_of(&w, i);
        match i.op {
            op if op == type_bool_op && o.len() == 1 => bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => i32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_TYPE_POINTER if o.len() == 3 && o[1] == SC_FUNCTION => {
                if o[2] == i32_ty && i32_ty != 0 { ptr_fn_i32 = o[0]; }
                else if o[2] == u32_ty && u32_ty != 0 { ptr_fn_u32 = o[0]; }
            }
            OP_CONSTANT if o.len() == 3 && u32_ty != 0 && o[0] == u32_ty => {
                u32_consts.entry(o[2]).or_insert(o[1]);
            }
            OP_CONSTANT if o.len() == 3 && i32_ty != 0 && o[0] == i32_ty => {
                let v = o[2] as i32;
                if (o[1] as usize) < init_bound {
                    i32_const_val[o[1] as usize] = v;
                    i32_has_val[o[1] as usize] = true;
                }
                if v >= 0 { i32_const_id.entry(v as u32).or_insert(o[1]); }
            }
            _ => {}
        }
    }
    if i32_ty == 0 || u32_ty == 0 || ptr_fn_i32 == 0 { return None; }

    let mut ctx = Ctx {
        init_bound, bound: w[3], bool_ty, i32_ty, u32_ty, ptr_fn_i32, ptr_fn_u32,
        need_ptr_fn_u32: false, u32_consts, new_consts: Vec::new(), i32_const_val, i32_has_val, i32_const_id,
    };
    let funcs = find_functions(&insts);
    let mut stats = Stats::default();
    let mut removed_vars = vec![false; init_bound];
    let mut any_removed = false;
    let mut patches: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut sc = PackScratch::new(init_bound);
    let mut mc_touched: Vec<u32> = Vec::new();
    let mut lbl_touched: Vec<u32> = Vec::new();
    for &(fs, fe) in funcs.iter().rev() {
        if let Some((new_words, fn_removed)) = pack_function(&w, &insts[fs + 1..fe], &mut ctx, &excluded, &mut sc, &mut mc_touched, &mut lbl_touched, &mut stats) {
            for id in fn_removed {
                if (id as usize) < init_bound { removed_vars[id as usize] = true; }
            }
            any_removed = true;
            patches.push((fs, fe, new_words));
        }
    }
    if !any_removed { return None; }
    patches.reverse();

    let ptr_insert_idx = insts.iter().rposition(|i| i.op == OP_TYPE_POINTER).map(|p| p + 1)
        .or_else(|| insts.iter().position(|i| i.op == OP_FUNCTION)).unwrap_or(insts.len());
    let first_fn_idx = insts.iter().position(|i| i.op == OP_FUNCTION).unwrap_or(insts.len());
    let mut out = Vec::with_capacity(w.len() + ctx.new_consts.len() + 64);
    out.extend_from_slice(&w[..5]);
    out[3] = ctx.bound;
    let (mut pi, mut idx) = (0usize, 0usize);
    while idx < insts.len() {
        if ctx.need_ptr_fn_u32 && idx == ptr_insert_idx {
            push_words(&mut out, OP_TYPE_POINTER, &[ctx.ptr_fn_u32, SC_FUNCTION, ctx.u32_ty]);
            ctx.need_ptr_fn_u32 = false;
        }
        if idx == first_fn_idx && !ctx.new_consts.is_empty() {
            out.extend_from_slice(&ctx.new_consts);
            ctx.new_consts.clear();
        }
        if pi < patches.len() && idx == patches[pi].0 {
            let fi = insts[idx];
            out.extend_from_slice(&w[fi.at..fi.at + fi.len]);
            out.extend_from_slice(&patches[pi].2);
            let fei = insts[patches[pi].1];
            out.extend_from_slice(&w[fei.at..fei.at + fei.len]);
            idx = patches[pi].1 + 1;
            pi += 1;
            continue;
        }
        let i = insts[idx];
        let drop_ann = is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|&id| (id as usize) < init_bound && removed_vars[id as usize]);
        if !drop_ann { out.extend_from_slice(&w[i.at..i.at + i.len]); }
        idx += 1;
    }
    if ctx.need_ptr_fn_u32 { push_words(&mut out, OP_TYPE_POINTER, &[ctx.ptr_fn_u32, SC_FUNCTION, ctx.u32_ty]); }
    if !ctx.new_consts.is_empty() { out.extend_from_slice(&ctx.new_consts); }
    Some((to_bytes(&out), stats))
}

fn flush_word(
    bv: u32,
    ws: &mut WordState,
    ctx: &mut Ctx,
    out: &mut Vec<u32>,
    stats: &mut Stats,
    pending_cnt: &mut u32,
) {
    if ws.pending_clear == 0 {
        *pending_cnt = 0;
        return;
    }
    let (clear, set) = (ws.pending_clear, ws.pending_set);
    ws.pending_clear = 0;
    ws.pending_set = 0;
    if *pending_cnt > 1 { stats.coalesced_stores += (*pending_cnt - 1) as usize; }
    *pending_cnt = 0;
    if let Some(prev) = ws.known_const {
        let next = (prev & !clear) | set;
        if next == prev { stats.dropped_stores += 1; return; }
        let c_next = ctx.const_u32(next);
        push_words(out, OP_STORE, &[bv, c_next]);
        ws.cached_val = Some(c_next);
        ws.known_const = Some(next);
        return;
    }
    let cur = match ws.cached_val {
        Some(v) => v,
        None => ctx.emit_to(out, OP_LOAD, ctx.u32_ty, &[bv]),
    };
    let nxt = if clear == set {
        let bits = ctx.const_u32(set);
        ctx.emit_to(out, OP_BITWISE_OR, ctx.u32_ty, &[cur, bits])
    } else if set == 0 {
        let mask = ctx.const_u32(!clear);
        ctx.emit_to(out, OP_BITWISE_AND, ctx.u32_ty, &[cur, mask])
    } else {
        let mask = ctx.const_u32(!clear);
        let bits = ctx.const_u32(set);
        let cleared = ctx.emit_to(out, OP_BITWISE_AND, ctx.u32_ty, &[cur, mask]);
        ctx.emit_to(out, OP_BITWISE_OR, ctx.u32_ty, &[cleared, bits])
    };
    push_words(out, OP_STORE, &[bv, nxt]);
    ws.cached_val = Some(nxt);
}

#[allow(clippy::too_many_arguments)]
fn pack_function(
    w: &[u32],
    body: &[WInst],
    ctx: &mut Ctx,
    protected: &[bool],
    sc: &mut PackScratch,
    mc_touched: &mut Vec<u32>,
    lbl_touched: &mut Vec<u32>,
    stats: &mut Stats,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let bound = ctx.init_bound;
    let entry_label = body.iter().position(|i| i.op == OP_LABEL)?;
    let mut cand_ids: Vec<u32> = Vec::new();
    let mut last_var_at = entry_label;
    for (k, &i) in body.iter().enumerate().skip(entry_label + 1) {
        if i.op == OP_VARIABLE {
            last_var_at = k;
            let o = ops_of(w, i);
            if o.len() == 3 && o[0] == ctx.ptr_fn_i32 && o[2] == SC_FUNCTION
                && (o[1] as usize) < bound && !protected[o[1] as usize] && !sc.is_cand[o[1] as usize]
            {
                let vu = o[1] as usize;
                sc.is_cand[vu] = true; sc.max_val[vu] = 0; sc.store_cnt[vu] = 0;
                cand_ids.push(o[1]);
            }
        } else {
            break;
        }
    }
    if cand_ids.len() < 2 {
        for &id in &cand_ids { sc.is_cand[id as usize] = false; }
        return None;
    }

    for &i in &body[entry_label + 1..] {
        if i.op == OP_VARIABLE { continue; }
        let o = ops_of(w, i);
        if i.op == OP_STORE && o.len() == 2 && (o[0] as usize) < bound && sc.is_cand[o[0] as usize] {
            let v = o[0] as usize;
            match ctx.i32_val(o[1]) {
                Some(cv) if cv >= 0 => {
                    let uv = cv as u32;
                    let width = if uv <= 1 { 1 } else { 32 - uv.leading_zeros() };
                    if width > MAX_FLAG_BITS { sc.is_cand[v] = false; }
                    else { sc.max_val[v] = sc.max_val[v].max(uv); sc.store_cnt[v] += 1; }
                }
                _ => sc.is_cand[v] = false,
            }
            continue;
        }
        if i.op == OP_LOAD && o.len() == 3 && o[0] == ctx.i32_ty && (o[2] as usize) < bound && sc.is_cand[o[2] as usize] {
            continue;
        }
        let ops_start = match defined_id_index(i.op as u16) {
            Some(Some(1)) if o.len() >= 2 => 2,
            Some(Some(0)) if !o.is_empty() => 1,
            _ => 0,
        };
        for &id in &o[ops_start..] {
            if (id as usize) < bound { sc.is_cand[id as usize] = false; }
        }
    }

    let mut eligible: Vec<(u32, u32)> = Vec::new();
    for &var in &cand_ids {
        let vu = var as usize;
        if sc.is_cand[vu] && sc.store_cnt[vu] > 0 && sc.store_cnt[vu] <= MAX_FLAG_STORES {
            let width = if sc.max_val[vu] <= 1 { 1 } else { 32 - sc.max_val[vu].leading_zeros() };
            sc.var_to_ei[vu] = eligible.len() as u32;
            sc.var_width[vu] = width;
            eligible.push((var, width));
        }
        sc.is_cand[vu] = false; sc.max_val[vu] = 0; sc.store_cnt[vu] = 0;
    }
    if eligible.len() < 2 {
        for &(var, _) in &eligible { sc.var_width[var as usize] = 0; sc.var_to_ei[var as usize] = u32::MAX; }
        return None;
    }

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
    for &i in &body[entry_label + 1..] {
        let o = ops_of(w, i);
        if i.op == OP_STORE && o.len() == 2 && (o[0] as usize) < bound && sc.var_width[o[0] as usize] != 0 {
            blk_stores.push(o[0]);
        } else if i.op == OP_LABEL || is_terminator_or_merge(i.op) || is_barrier_or_call(i.op) {
            record_blk(&mut blk_stores, &mut affinity);
        }
    }
    record_blk(&mut blk_stores, &mut affinity);

    let (ffd_bins, ffd_assign) = assign_ffd(&eligible);
    let (bins, assign) = if !affinity.is_empty() {
        let (aff_bins, aff_assign) = assign_affinity(&eligible, &sc.var_to_ei, &affinity);
        if aff_bins.len() <= ffd_bins.len() + 2 && aff_bins.len() < eligible.len() {
            (aff_bins, aff_assign)
        } else {
            (ffd_bins, ffd_assign)
        }
    } else {
        (ffd_bins, ffd_assign)
    };
    if bins.len() >= eligible.len() {
        for &(var, _) in &eligible { sc.var_width[var as usize] = 0; sc.var_to_ei[var as usize] = u32::MAX; }
        return None;
    }

    let total_bits: usize = eligible.iter().map(|&(_, wd)| wd as usize).sum();
    find_mask_cmp_loads(w, body, entry_label, ctx, sc, mc_touched);
    for &(var, _) in &eligible { sc.var_width[var as usize] = 0; sc.var_to_ei[var as usize] = u32::MAX; }
    if ctx.ptr_fn_u32 == 0 {
        ctx.ptr_fn_u32 = ctx.next_id();
        ctx.need_ptr_fn_u32 = true;
    }
    let ptr_fn_u32 = ctx.ptr_fn_u32;
    let bin_vars: Vec<u32> = (0..bins.len()).map(|_| ctx.next_id()).collect();
    let mut bin_flags: Vec<Vec<u32>> = vec![Vec::new(); bins.len()];
    let mut slot_vars: Vec<u32> = Vec::with_capacity(assign.len());
    for (fi, (var, bi, off, width)) in assign.into_iter().enumerate() {
        sc.slots[var as usize] = Some(Slot { flag_idx: fi as u32, bin_idx: bi as u32, word_var: bin_vars[bi], offset: off, width });
        bin_flags[bi].push(fi as u32);
        slot_vars.push(var);
    }
    let dirty_cfg = compute_dirty_words(w, body, entry_label, bins.len(), sc, lbl_touched, ctx);

    let c0 = ctx.const_u32(0);
    let est_words = body.iter().map(|i| i.len).sum::<usize>() + bins.len() * 8 + 64;
    let mut out = Vec::with_capacity(est_words);
    let mut new_vars_inserted = false;
    let mut word_state = vec![WordState::default(); bins.len()];
    let mut word_pending_cnt = vec![0u32; bins.len()];
    let mut known_flag_const = vec![u32::MAX; slot_vars.len()];
    let mut any_alias = false;
    let mut removed_ids = slot_vars.clone();
    let mut mc_state_touched: Vec<u32> = Vec::new();
    let mut alias_touched: Vec<u32> = Vec::new();
    let mut keep_next_label: Option<u32> = None;

    let flush_all = |ws: &mut [WordState], cnt: &mut [u32], ctx: &mut Ctx, out: &mut Vec<u32>, stats: &mut Stats| {
        for (bi, &bv) in bin_vars.iter().enumerate() {
            flush_word(bv, &mut ws[bi], ctx, out, stats, &mut cnt[bi]);
        }
    };
    let insert_bins = |out: &mut Vec<u32>, ws: &mut [WordState], kfc: &mut [u32]| {
        for &bv in &bin_vars { push_words(out, OP_VARIABLE, &[ptr_fn_u32, bv, SC_FUNCTION]); }
        for (bi, &bv) in bin_vars.iter().enumerate() {
            push_words(out, OP_STORE, &[bv, c0]);
            ws[bi] = WordState { cached_val: Some(c0), known_const: Some(0), pending_clear: 0, pending_set: 0 };
        }
        kfc.fill(0);
    };

    for (k, &i) in body.iter().enumerate() {
        let o = ops_of(w, i);
        if i.op == OP_LABEL {
            flush_all(&mut word_state, &mut word_pending_cnt, ctx, &mut out, stats);
            let lbl = o.first().copied().unwrap_or(0);
            if k != entry_label && keep_next_label != Some(lbl) {
                word_state.fill(WordState::default());
                known_flag_const.fill(u32::MAX);
                if new_vars_inserted {
                    for bi in 0..bins.len() {
                        if !dirty_cfg.is_dirty(&sc.blk_of_lbl, lbl, bi) {
                            word_state[bi] = WordState { cached_val: Some(c0), known_const: Some(0), pending_clear: 0, pending_set: 0 };
                            for &fi in &bin_flags[bi] { known_flag_const[fi as usize] = 0; }
                        }
                    }
                }
            }
            keep_next_label = None;
            out.extend_from_slice(&w[i.at..i.at + i.len]);
            continue;
        }
        if i.op == OP_VARIABLE && o.len() == 3 && (o[1] as usize) < bound && sc.slots[o[1] as usize].is_some() {
            if k == last_var_at && !new_vars_inserted {
                insert_bins(&mut out, &mut word_state, &mut known_flag_const);
                new_vars_inserted = true;
            }
            continue;
        }
        if k == last_var_at && !new_vars_inserted {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
            insert_bins(&mut out, &mut word_state, &mut known_flag_const);
            new_vars_inserted = true;
            continue;
        }
        if i.op == OP_STORE && o.len() == 2 && (o[0] as usize) < bound
            && let Some(slot) = sc.slots[o[0] as usize]
        {
            let val = ctx.i32_const_val[o[1] as usize] as u32;
            let fi = slot.flag_idx as usize;
            if known_flag_const[fi] == val { stats.dropped_stores += 1; continue; }
            known_flag_const[fi] = val;
            let mask = ((1u32 << slot.width) - 1) << slot.offset;
            let bi = slot.bin_idx as usize;
            word_state[bi].pending_clear |= mask;
            word_state[bi].pending_set = (word_state[bi].pending_set & !mask) | (val << slot.offset);
            word_pending_cnt[bi] += 1;
            continue;
        }
        if i.op == OP_LOAD && o.len() == 3 && (o[2] as usize) < bound
            && let Some(slot) = sc.slots[o[2] as usize]
        {
            let known = known_flag_const[slot.flag_idx as usize];
            if known != u32::MAX && let Some(&c_id) = ctx.i32_const_id.get(&known) {
                sc.copy_alias[o[1] as usize] = c_id;
                alias_touched.push(o[1]);
                any_alias = true;
                removed_ids.push(o[1]);
                stats.forwarded_loads += 1;
                continue;
            }
            let bi = slot.bin_idx as usize;
            flush_word(slot.word_var, &mut word_state[bi], ctx, &mut out, stats, &mut word_pending_cnt[bi]);
            let cur = match word_state[bi].cached_val {
                Some(v) => v,
                None => {
                    let id = ctx.emit_to(&mut out, OP_LOAD, ctx.u32_ty, &[slot.word_var]);
                    word_state[bi].cached_val = Some(id);
                    id
                }
            };
            if sc.mc_out[o[1] as usize] {
                let c_mask = ctx.const_u32(((1u32 << slot.width) - 1) << slot.offset);
                let masked_id = ctx.emit_to(&mut out, OP_BITWISE_AND, ctx.u32_ty, &[cur, c_mask]);
                sc.mask_cmp_state[o[1] as usize] = Some((masked_id, slot.offset, slot.width));
                mc_state_touched.push(o[1]);
                removed_ids.push(o[1]);
                stats.mask_cmp_loads += 1;
                continue;
            }
            let c_off = ctx.const_u32(slot.offset);
            let c_w = ctx.const_u32(slot.width);
            let ext = ctx.emit_to(&mut out, OP_BITFIELD_UEXTRACT, ctx.u32_ty, &[cur, c_off, c_w]);
            push_words(&mut out, OP_BITCAST, &[ctx.i32_ty, o[1], ext]);
            continue;
        }
        if matches!(i.op, OP_IEQUAL | OP_INOT_EQUAL) && o.len() == 4 && o[0] == ctx.bool_ty {
            let rewritten = if (o[2] as usize) < bound && let Some(ms) = sc.mask_cmp_state[o[2] as usize] {
                Some((ms, ctx.i32_const_val[o[3] as usize] as u32))
            } else if (o[3] as usize) < bound && let Some(ms) = sc.mask_cmp_state[o[3] as usize] {
                Some((ms, ctx.i32_const_val[o[2] as usize] as u32))
            } else {
                None
            };
            if let Some(((masked_id, offset, width), cv)) = rewritten {
                let (new_op, rhs) = if width == 1 && cv == 1 {
                    (if i.op == OP_IEQUAL { OP_INOT_EQUAL } else { OP_IEQUAL }, c0)
                } else {
                    (i.op, ctx.const_u32(cv << offset))
                };
                push_words(&mut out, new_op, &[ctx.bool_ty, o[1], masked_id, rhs]);
                continue;
            }
        }
        if is_terminator_or_merge(i.op) {
            flush_all(&mut word_state, &mut word_pending_cnt, ctx, &mut out, stats);
            if !matches!(i.op, OP_LOOP_MERGE | OP_SELECTION_MERGE) {
                if i.op == OP_BRANCH && o.len() == 1 && (o[0] as usize) < bound
                    && sc.preds[o[0] as usize] == 1 && !sc.loop_headers[o[0] as usize]
                {
                    keep_next_label = Some(o[0]);
                } else {
                    keep_next_label = None;
                    word_state.fill(WordState::default());
                    known_flag_const.fill(u32::MAX);
                }
            }
            out.extend_from_slice(&w[i.at..i.at + i.len]);
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    flush_all(&mut word_state, &mut word_pending_cnt, ctx, &mut out, stats);
    if any_alias { rewrite_aliases_words(&mut out, &sc.copy_alias)?; }
    for &id in &slot_vars { sc.slots[id as usize] = None; }
    for &id in &mc_state_touched { sc.mask_cmp_state[id as usize] = None; }
    for &id in &alias_touched { sc.copy_alias[id as usize] = 0; }
    stats.vars_packed += slot_vars.len();
    stats.pack_words += bins.len();
    stats.total_bits += total_bits;
    Some((out, removed_ids))
}
