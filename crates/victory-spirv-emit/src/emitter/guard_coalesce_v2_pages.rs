//! Flat-guard page-table lookup coalescing, same-granule (64 KiB / 4 KiB) base-page proofs,
//! 64-bit page-index narrowing, and provably-safe `SMax(SMax(x, 0) - c, 0)` folding for
//! `VICTORY_GUARD_COALESCE_V2`.
//!
//! Safety invariants:
//! - Same-granule coalescing proves `(addr2 >> 16) == (base >> 16)` with zero 64-bit wraparound
//!   (via low zero bits, alignment masks, or explicit constant bounds). It NEVER coalesces
//!   across a potential 64 KiB page crossing (e.g., `base & ~15` + `16`).
//! - The trailing per-access offset subtraction `len - (addr2 & 0xffff)` is untouched, so every
//!   computed `reach` is 100% bit-exact to a fresh page lookup at `addr2`.
//! - Dominating flat-table `OpLoad %uint` reuse requires `guard1 => guard0`, so a `0` loaded
//!   under a false guard is NEVER substituted into a true guard.
//! - Page-index narrowing uses existing `OpSelect(cond, lo, 0)` and `OpSelect(cond, hi, 0)`
//!   values, so both `cond == true` and `cond == false` remain bit-exact over all 2^64 inputs.
//! - `SMax(SMax(x, 0) - c, 0)` -> `SMax(x - c, 0)` fires ONLY when `x >= i32::MIN + c` (signed)
//!   is provable from SPIR-V itself.

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::guard_spv::{
    GLSL_SMAX, GLSL_UMIN, Inst, ModMeta, OP_BITCAST, OP_CONSTANT, OP_CONSTANT_FALSE, OP_COPY_OBJECT,
    OP_EXT_INST, OP_FUNCTION, OP_ISUB, OP_LABEL, OP_LOGICAL_AND, OP_SELECT, OP_UGT_EQ, OP_ULT,
    build_cfg, def_id, encode, find_functions, ops_of, rewrite_values, scan_meta, to_bytes,
    to_words,
};

const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_OR: u32 = Op::BitwiseOr as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR: u32 = Op::ShiftRightLogical as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;

const DEPTH: u32 = 16;
const PAGE_BITS: u32 = 16;
const PAGE_SIZE: u64 = 1 << PAGE_BITS;
const HI32_BITS: u32 = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PageStats {
    pub(super) page_loads_coalesced: usize,
    pub(super) hi_checks_coalesced: usize,
    pub(super) idx_narrowed: usize,
    pub(super) smax_folded: usize,
}

impl PageStats {
    pub(super) fn total(self) -> usize {
        self.page_loads_coalesced + self.hi_checks_coalesced + self.idx_narrowed + self.smax_folded
    }
}

/// Canonical 64-bit address page identity: `(root_base, offset_within_granule)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PageKey {
    /// Any address whose `(addr >> 16)` equals `(base >> 16)`.
    Base(u32),
    /// `(lo_sel, hi_sel)` from `OpSelect(cond, lo, 0)` and `OpSelect(cond, hi, 0)`.
    HiLo(u32, u32),
}

struct PageCtx<'a> {
    w: &'a [u32],
    meta: &'a ModMeta,
    defs: HashMap<u32, Inst>,
    u64_consts: HashMap<u64, u32>,
    true_id: u32,
    alias: HashMap<u32, u32>,
}

impl<'a> PageCtx<'a> {
    fn def(&self, id: u32) -> Option<(u32, &'a [u32])> {
        let r = self.resolve(id);
        let ins = *self.defs.get(&r)?;
        Some((ins.op, ops_of(self.w, ins)))
    }

    fn resolve(&self, mut id: u32) -> u32 {
        let mut steps = 0;
        while let Some(&n) = self.alias.get(&id) {
            if n == id || steps >= 1024 {
                break;
            }
            id = n;
            steps += 1;
        }
        id
    }

    fn c32(&self, id: u32) -> Option<u32> {
        let r = self.resolve(id);
        self.meta.const_u32.get(&r).or_else(|| self.meta.const_i32_bits.get(&r)).copied()
    }

    fn c64(&self, id: u32) -> Option<u64> {
        let r = self.resolve(id);
        let (OP_CONSTANT, &[ty, _, lo, hi]) = self.def(r)? else { return None };
        (ty == self.meta.u64_ty).then_some(u64::from(lo) | (u64::from(hi) << 32))
    }

    /// Lower bound on trailing zero bits of a 64-bit integer value.
    fn zero_bits64(&self, id: u32, depth: u32) -> u32 {
        if depth >= DEPTH {
            return 0;
        }
        let r = self.resolve(id);
        if let Some(v) = self.c64(r) {
            return v.trailing_zeros().min(64);
        }
        let Some((op, o)) = self.def(r) else { return 0 };
        let rec = |x: u32| self.zero_bits64(x, depth + 1);
        match (op, o) {
            (OP_AND, &[ty, _, a, b]) if ty == self.meta.u64_ty => rec(a).max(rec(b)),
            (OP_OR | OP_IADD | OP_ISUB, &[ty, _, a, b]) if ty == self.meta.u64_ty => rec(a).min(rec(b)),
            (OP_SHL, &[ty, _, a, sh]) if ty == self.meta.u64_ty => {
                let s = self.c32(sh).or_else(|| self.c64(sh).and_then(|v| u32::try_from(v).ok()));
                match s {
                    Some(k @ 0..=63) => (rec(a) + k).min(64),
                    _ => 0,
                }
            }
            (OP_IMUL, &[ty, _, a, b]) if ty == self.meta.u64_ty => (rec(a) + rec(b)).min(64),
            (OP_SELECT, &[ty, _, _, a, b]) if ty == self.meta.u64_ty => rec(a).min(rec(b)),
            (OP_COPY_OBJECT | OP_BITCAST, &[ty, _, a]) if ty == self.meta.u64_ty => rec(a),
            (OP_PHI, _) if o[0] == self.meta.u64_ty => {
                o[2..].as_chunks::<2>().0.iter().map(|e| rec(e[0])).min().unwrap_or(0)
            }
            _ => 0,
        }
    }

    /// Decomposes `id` into `(base, k)` such that `(id >> shift) == (base >> shift)` is
    /// **provably** guaranteed for all inputs (zero granule crossing, zero 64-bit wraparound).
    fn same_granule_base(&self, id: u32, shift: u32, depth: u32) -> u32 {
        let cur = self.resolve(id);
        if depth >= DEPTH {
            return cur;
        }
        let Some((op, o)) = self.def(cur) else { return cur };
        match (op, o) {
            (OP_COPY_OBJECT | OP_BITCAST, &[ty, _, inner]) if ty == self.meta.u64_ty => {
                self.same_granule_base(inner, shift, depth + 1)
            }
            // `(x & ~mask)` where `mask = (1 << m) - 1` and `m <= shift`: low-bit clear cannot alter bits >= shift.
            (OP_AND, &[ty, _, a, b]) if ty == self.meta.u64_ty => {
                let split = self.c64(b).map(|m| (a, m)).or_else(|| self.c64(a).map(|m| (b, m)));
                if let Some((x, mask)) = split {
                    let cleared = (!mask).trailing_zeros();
                    if mask == u64::MAX << cleared && cleared <= shift {
                        return self.same_granule_base(x, shift, depth + 1);
                    }
                }
                cur
            }
            // `base + k` when `k` strictly fits inside `base`'s provably-zero low bits (capped at `shift`).
            (OP_IADD, &[ty, _, a, b]) if ty == self.meta.u64_ty => {
                let split = self.c64(b).map(|k| (a, k)).or_else(|| self.c64(a).map(|k| (b, k)));
                if let Some((inner, k)) = split {
                    if k == 0 {
                        return self.same_granule_base(inner, shift, depth + 1);
                    }
                    let z = self.zero_bits64(inner, 0).min(shift);
                    let gran = 1u64 << z;
                    if k < gran {
                        return self.same_granule_base(inner, shift, depth + 1);
                    }
                    // Also handle `(aligned + c0) + k` where `(c0 & (gran - 1)) + k < gran`.
                    if let Some((OP_IADD, &[ty2, _, x, y])) = self.def(inner)
                        && ty2 == self.meta.u64_ty
                        && let Some((root, c0)) = self.c64(y).map(|c| (x, c)).or_else(|| self.c64(x).map(|c| (y, c)))
                    {
                        let zr = self.zero_bits64(root, 0).min(shift);
                        if zr > 0 {
                            let gr = 1u64 << zr;
                            let rem = c0 & (gr - 1);
                            if c0.checked_add(k).is_some() && rem.checked_add(k).is_some_and(|s| s < gr) {
                                return self.same_granule_base(inner, shift, depth + 1);
                            }
                        }
                    }
                }
                cur
            }
            _ => cur,
        }
    }

    /// True if `g1` provably implies `g0` (i.e., whenever `g1` is true, `g0` is true).
    fn implies(&self, g1: u32, g0: u32, depth: u32) -> bool {
        let (r1, r0) = (self.resolve(g1), self.resolve(g0));
        if r1 == r0 || (self.true_id != 0 && r0 == self.true_id) {
            return true;
        }
        if depth >= 6 {
            return false;
        }
        if let Some((OP_LOGICAL_AND, &[_, _, a, b])) = self.def(r1) {
            return self.implies(a, r0, depth + 1) || self.implies(b, r0, depth + 1);
        }
        false
    }

    /// Recognizes `OpSelect(cond, (u64(lo) | (u64(hi) << 32)), 0)` and checks if `(lo_s, hi_s)`
    /// are defined as `OpSelect(cond, lo, 0)` and `OpSelect(cond, hi, 0)`.
    fn match_packed_select(&self, addr: u32) -> Option<(u32, u32, u32)> {
        let (OP_SELECT, &[ty, _, cond, real, zero]) = self.def(addr)? else { return None };
        if ty != self.meta.u64_ty || self.c64(zero) != Some(0) {
            return None;
        }
        let (OP_OR, &[_, _, x, y]) = self.def(real)? else { return None };
        let unpack = |lo_u: u32, hi_sh: u32| -> Option<(u32, u32)> {
            let (OP_UCONVERT, &[_, _, lo]) = self.def(lo_u)? else { return None };
            let (OP_SHL, &[_, _, hi_u, sh]) = self.def(hi_sh)? else { return None };
            if self.c64(sh) != Some(32) && self.c32(sh) != Some(32) {
                return None;
            }
            let (OP_UCONVERT, &[_, _, hi]) = self.def(hi_u)? else { return None };
            Some((self.resolve(lo), self.resolve(hi)))
        };
        let (lo, hi) = unpack(x, y).or_else(|| unpack(y, x))?;
        Some((self.resolve(cond), lo, hi))
    }

    /// Matches `idx64 = u64(u32(addr >> 16) << 2)` returning `(addr, shr16_id, uconv32_id, shl2_id)`.
    fn match_page_idx64(&self, idx64: u32) -> Option<(u32, u32, u32, u32)> {
        let (OP_UCONVERT, &[ty64, _, shl_id]) = self.def(idx64)? else { return None };
        if ty64 != self.meta.u64_ty {
            return None;
        }
        let (OP_SHL, &[ty32, _, mid32, sh2]) = self.def(shl_id)? else { return None };
        if ty32 != self.meta.u32_ty || self.c32(sh2) != Some(2) {
            return None;
        }
        let (OP_UCONVERT, &[ty32b, _, shr_id]) = self.def(mid32)? else { return None };
        if ty32b != self.meta.u32_ty {
            return None;
        }
        let (OP_SHR, &[ty64b, _, addr, sh16]) = self.def(shr_id)? else { return None };
        if ty64b != self.meta.u64_ty || self.c32(sh16) != Some(PAGE_BITS) && self.c64(sh16) != Some(PAGE_BITS as u64) {
            return None;
        }
        Some((self.resolve(addr), shr_id, mid32, shl_id))
    }

    /// Proves that `id` (interpreted as signed `i32`) is `>= i32::MIN + margin` (`margin >= 0`).
    fn provably_above_min(&self, id: u32, margin: i64, depth: u32) -> bool {
        if depth >= 6 || margin <= 0 {
            return margin <= 0;
        }
        let r = self.resolve(id);
        if let Some(v) = self.c32(r) {
            return i64::from(v as i32) >= i64::from(i32::MIN) + margin;
        }
        let Some((op, o)) = self.def(r) else { return false };
        match (op, o) {
            (OP_EXT_INST, &[_, _, set, GLSL_SMAX, a, b]) if set == self.meta.glsl_id => {
                self.c32(b) == Some(0) || self.c32(a) == Some(0)
            }
            (OP_EXT_INST, &[_, _, set, GLSL_UMIN, a, b]) if set == self.meta.glsl_id => {
                self.c32(a).is_some_and(|v| v <= i32::MAX as u32)
                    || self.c32(b).is_some_and(|v| v <= i32::MAX as u32)
            }
            (OP_SELECT, &[_, _, _, a, b]) => {
                self.provably_above_min(a, margin, depth + 1) && self.provably_above_min(b, margin, depth + 1)
            }
            (OP_AND, &[_, _, a, b]) => {
                let m = self.c32(b).or_else(|| self.c32(a));
                m.is_some_and(|mask| mask <= i32::MAX as u32)
            }
            (OP_ISUB, &[_, _, a, b]) => {
                // `a >= 0` (in [0, i32::MAX]) and `b <= max_b` => `a - b >= -max_b`.
                let max_b = if let Some(v) = self.c32(b) {
                    i64::from(v)
                } else if let Some((OP_AND, &[_, _, x, y])) = self.def(b) {
                    if let Some(mask) = self.c32(y).or_else(|| self.c32(x)) {
                        i64::from(mask)
                    } else {
                        return false;
                    }
                } else {
                    return false;
                };
                if max_b > i64::from(i32::MAX) || -max_b < i64::from(i32::MIN) + margin {
                    return false;
                }
                self.provably_nonneg(a, depth + 1)
            }
            _ => false,
        }
    }

    fn provably_nonneg(&self, id: u32, depth: u32) -> bool {
        if depth >= 6 {
            return false;
        }
        let r = self.resolve(id);
        if let Some(v) = self.c32(r) {
            return v <= i32::MAX as u32;
        }
        let Some((op, o)) = self.def(r) else { return false };
        match (op, o) {
            (OP_EXT_INST, &[_, _, set, GLSL_SMAX, a, b]) if set == self.meta.glsl_id => {
                self.c32(b) == Some(0) || self.c32(a) == Some(0)
            }
            (OP_EXT_INST, &[_, _, set, GLSL_UMIN, a, b]) if set == self.meta.glsl_id => {
                self.c32(a).is_some_and(|v| v <= i32::MAX as u32)
                    || self.c32(b).is_some_and(|v| v <= i32::MAX as u32)
            }
            (OP_AND, &[_, _, a, b]) => self.c32(b).or_else(|| self.c32(a)).is_some_and(|m| m <= i32::MAX as u32),
            (OP_SELECT, &[_, _, _, a, b]) => {
                self.provably_nonneg(a, depth + 1) && self.provably_nonneg(b, depth + 1)
            }
            _ => false,
        }
    }

    #[allow(dead_code)]
    fn page_size_unused(&self) -> u64 {
        PAGE_SIZE
    }
}

/// Runs flat-guard page-table lookup coalescing, `hi32` bounds reuse, 64-bit page-index
/// narrowing, and provably-safe `SMax(SMax(x, 0) - c, 0)` folding.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, PageStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.u32_ty == 0 || meta.u64_ty == 0 || meta.bool_ty == 0 {
        return None;
    }
    let fns = find_functions(&insts);
    let mut defs: HashMap<u32, Inst> = HashMap::new();
    let mut u64_consts = HashMap::new();
    let mut true_id = 0u32;
    for &i in &insts[..meta.first_fn_inst] {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 4 && o[0] == meta.u64_ty => {
                let v = u64::from(o[2]) | (u64::from(o[3]) << 32);
                u64_consts.entry(v).or_insert(o[1]);
                defs.insert(o[1], i);
            }
            OP_CONSTANT | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE if o.len() >= 2 => {
                if i.op == OP_CONSTANT_TRUE && o[0] == meta.bool_ty {
                    true_id = o[1];
                }
                defs.insert(o[1], i);
            }
            _ => {}
        }
    }
    for &i in &insts[meta.first_fn_inst..] {
        if let Some(id) = def_id(&w, i) {
            defs.insert(id, i);
        }
    }

    let mut ctx = PageCtx { w: &w, meta: &meta, defs, u64_consts, true_id, alias: HashMap::new() };
    let mut repl: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut bound = w[3];
    let mut stats = PageStats::default();
    let mut const_u32_cache = meta.u32_const_id.clone();
    let mut ensure_u32 = |val: u32, bound: &mut u32, new_consts: &mut Vec<Vec<u32>>| -> u32 {
        if let Some(&id) = const_u32_cache.get(&val) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        new_consts.push(encode(OP_CONSTANT, &[meta.u32_ty, id, val]));
        const_u32_cache.insert(val, id);
        id
    };
    let _ = &mut meta;

    for &(fs, fe) in &fns {
        let Some(cfg) = build_cfg(&w, &insts, fs, fe) else { continue };
        // Track dominating `(dir_base, PageKey) -> Vec<(guard_id, load_res_id)>`.
        let mut tbl_seen: HashMap<(u32, PageKey), Vec<(u32, u32)>> = HashMap::new();
        // Track dominating `hi32` from `u32(addr >> 32)` by canonical 4 GiB base.
        let mut hi_seen: HashMap<u32, Vec<u32>> = HashMap::new();
        // Track dominating `OpSelect(cond, val, 0)` for `(cond, val) -> (block, pos, sel_id)`.
        let mut sel_zero_seen: HashMap<(u32, u32), Vec<(usize, usize, u32)>> = HashMap::new();

        let mut stack: Vec<(usize, Option<(Vec<(u32, PageKey)>, Vec<u32>, Vec<(u32, u32)>)>)> =
            vec![(0, None)];
        while let Some((bi, exit)) = stack.pop() {
            if let Some((ut, uh, us)) = exit {
                for k in ut.into_iter().rev() {
                    if let Some(v) = tbl_seen.get_mut(&k) {
                        v.pop();
                    }
                }
                for k in uh.into_iter().rev() {
                    if let Some(v) = hi_seen.get_mut(&k) {
                        v.pop();
                    }
                }
                for k in us.into_iter().rev() {
                    if let Some(v) = sel_zero_seen.get_mut(&k) {
                        v.pop();
                    }
                }
                continue;
            }
            let (mut ut, mut uh, mut us) = (Vec::new(), Vec::new(), Vec::new());
            let (_, bs, be) = cfg.blocks[bi];
            for at in bs + 1..be {
                let ins = insts[at];
                let o = ops_of(&w, ins);
                let Some(res) = def_id(&w, ins) else { continue };
                if ctx.meta.decorated.contains(&res) {
                    continue;
                }
                // Record `OpSelect(cond, val, 0)` for 32-bit page-index narrowing.
                if ins.op == OP_SELECT
                    && o.len() == 5
                    && o[0] == ctx.meta.u32_ty
                    && ctx.c32(o[4]) == Some(0)
                {
                    let key = (ctx.resolve(o[2]), ctx.resolve(o[3]));
                    sel_zero_seen.entry(key).or_default().push((bi, at, res));
                    us.push(key);
                }

                // Rule D: `SMax(SMax(x, 0) - c, 0)` -> `SMax(x - c, 0)` when `x >= i32::MIN + c`.
                if ins.op == OP_EXT_INST
                    && o.len() == 6
                    && o[2] == ctx.meta.glsl_id
                    && o[3] == GLSL_SMAX
                    && ctx.c32(o[5]) == Some(0)
                    && let Some((OP_ISUB, &[_, _, lhs, rhs])) = ctx.def(o[4])
                    && let Some(c) = ctx.c32(rhs).filter(|&v| v > 0 && v < i32::MAX as u32)
                    && let Some((OP_EXT_INST, &[_, _, set2, GLSL_SMAX, x, z])) = ctx.def(lhs)
                    && set2 == ctx.meta.glsl_id
                    && ctx.c32(z) == Some(0)
                    && ctx.provably_above_min(x, i64::from(c), 0)
                {
                    let rx = ctx.resolve(x);
                    let id_sub = bound;
                    bound += 1;
                    let mut seq = encode(OP_ISUB, &[ctx.meta.u32_ty, id_sub, rx, ctx.resolve(rhs)]);
                    seq.extend(encode(OP_EXT_INST, &[ctx.meta.u32_ty, res, ctx.meta.glsl_id, GLSL_SMAX, id_sub, ctx.resolve(o[5])]));
                    repl.insert(at, seq);
                    stats.smax_folded += 1;
                    continue;
                }

                // Rule A2: reuse `hi32 = u32(addr >> 32)` when `addr` is in the same 4 GiB granule.
                if ins.op == OP_UCONVERT
                    && o.len() == 3
                    && o[0] == ctx.meta.u32_ty
                    && let Some((OP_SHR, &[ty64, _, addr, sh])) = ctx.def(o[2])
                    && ty64 == ctx.meta.u64_ty
                    && (ctx.c32(sh) == Some(HI32_BITS) || ctx.c64(sh) == Some(HI32_BITS as u64))
                {
                    let base4g = ctx.same_granule_base(addr, HI32_BITS, 0);
                    if let Some(&prev) = hi_seen.get(&base4g).and_then(|v| v.last()) {
                        ctx.alias.insert(res, prev);
                        repl.insert(at, encode(OP_COPY_OBJECT, &[o[0], res, prev]));
                        stats.hi_checks_coalesced += 1;
                        continue;
                    }
                    hi_seen.entry(base4g).or_default().push(res);
                    uh.push(base4g);
                }

                // Rule B: dominating flat-guard page-table load reuse (exact or same 64 KiB granule).
                if ins.op == OP_LOAD
                    && o.len() >= 3
                    && o[0] == ctx.meta.u32_ty
                    && let Some((OP_CONVERT_U_TO_PTR, &[_, _, sel_ptr])) = ctx.def(o[2])
                    && let Some((OP_SELECT, &[_, _, guard, ptr_u64, _zeros])) = ctx.def(sel_ptr)
                    && let Some((OP_IADD, &[_, _, a, b])) = ctx.def(ptr_u64)
                {
                    let pair = ctx
                        .match_page_idx64(b)
                        .map(|p| (ctx.resolve(a), p))
                        .or_else(|| ctx.match_page_idx64(a).map(|p| (ctx.resolve(b), p)));
                    if let Some((dir_base, (addr, _shr, _mid32, shl_id))) = pair {
                        let base_page = ctx.same_granule_base(addr, PAGE_BITS, 0);
                        let key_base = (dir_base, PageKey::Base(base_page));
                        let key_hilo = ctx.match_packed_select(addr).and_then(|(cond, lo, hi)| {
                            let lo_e = *sel_zero_seen.get(&(cond, lo))?.last()?;
                            let hi_e = *sel_zero_seen.get(&(cond, hi))?.last()?;
                            Some(((dir_base, PageKey::HiLo(lo_e.2, hi_e.2)), lo_e, hi_e))
                        });
                        let hit_base = tbl_seen.get(&key_base).and_then(|v| {
                            v.iter().rev().find(|&&(g0, _)| ctx.implies(guard, g0, 0)).map(|&(_, id)| id)
                        });
                        let hit_hilo = key_hilo.as_ref().and_then(|(k, _, _)| {
                            tbl_seen.get(k).and_then(|v| {
                                v.iter().rev().find(|&&(g0, _)| ctx.implies(guard, g0, 0)).map(|&(_, id)| id)
                            })
                        });
                        if let Some(prev) = hit_base.or(hit_hilo) {
                            ctx.alias.insert(res, prev);
                            repl.insert(at, encode(OP_COPY_OBJECT, &[o[0], res, prev]));
                            stats.page_loads_coalesced += 1;
                            continue;
                        }
                        tbl_seen.entry(key_base).or_default().push((ctx.resolve(guard), res));
                        ut.push(key_base);
                        if let Some((kh, (lo_b, lo_p, lo_s), (hi_b, hi_p, hi_s))) = key_hilo {
                            tbl_seen.entry(kh).or_default().push((ctx.resolve(guard), res));
                            ut.push(kh);
                            // Rule C: narrow `u32(addr >> 16) << 2` to pure 32-bit `((lo_s >> 14) & 0x3fffc) | (hi_s << 18)`.
                            // Only rewrite in-place when both `lo_s` and `hi_s` are strictly defined before `shl_pos`.
                            if let Some(shl_pos) = insts[bs + 1..be]
                                .iter()
                                .position(|x| def_id(&w, *x) == Some(shl_id))
                                .map(|p| bs + 1 + p)
                                && !repl.contains_key(&shl_pos)
                                && (lo_b != bi || lo_p < shl_pos)
                                && (hi_b != bi || hi_p < shl_pos)
                            {
                                let c14 = ensure_u32(14, &mut bound, &mut new_consts);
                                let c18 = ensure_u32(18, &mut bound, &mut new_consts);
                                let cmask = ensure_u32(0x0003_fffc, &mut bound, &mut new_consts);
                                let t_shr = bound;
                                let t_and = bound + 1;
                                let t_shl = bound + 2;
                                bound += 3;
                                let mut seq = encode(OP_SHR, &[ctx.meta.u32_ty, t_shr, lo_s, c14]);
                                seq.extend(encode(OP_AND, &[ctx.meta.u32_ty, t_and, t_shr, cmask]));
                                seq.extend(encode(OP_SHL, &[ctx.meta.u32_ty, t_shl, hi_s, c18]));
                                seq.extend(encode(OP_OR, &[ctx.meta.u32_ty, shl_id, t_and, t_shl]));
                                repl.insert(shl_pos, seq);
                                stats.idx_narrowed += 1;
                            }
                        }
                    }
                }
            }
            stack.push((bi, Some((ut, uh, us))));
            for &ch in &cfg.children[bi] {
                stack.push((ch, None));
            }
        }
    }

    if stats.total() == 0 {
        return None;
    }
    let first = insts[ctx.meta.first_fn_inst].at;
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4 + repl.len() * 12);
    out.extend_from_slice(&w[..first]);
    for c in &new_consts {
        out.extend_from_slice(c);
    }
    out[3] = bound;
    let alias = ctx.alias;
    for (at, &ins) in insts.iter().enumerate().skip(ctx.meta.first_fn_inst) {
        if let Some(new) = repl.get(&at) {
            out.extend_from_slice(new);
        } else {
            out.extend_from_slice(&w[ins.at..ins.at + ins.len]);
        }
    }
    let (_, new_insts) = to_words(&to_bytes(&out))?;
    let mut in_fn = false;
    for ins in new_insts {
        if ins.op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if !in_fn || ins.op == OP_LABEL {
            continue;
        }
        rewrite_values(ins.op, &mut out[ins.at + 1..ins.at + ins.len], |mut id| {
            let mut steps = 0;
            while let Some(&n) = alias.get(&id) {
                if n == id || steps >= 1024 {
                    break;
                }
                id = n;
                steps += 1;
            }
            id
        })
        .then_some(())?;
    }
    Some((to_bytes(&out), stats))
}
