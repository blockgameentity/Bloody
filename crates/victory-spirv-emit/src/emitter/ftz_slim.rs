//! `VICTORY_FTZ_SLIM=1` (default off; keyed in both shader caches,
//! `Stage::Compute | Stage::Pixel`): host-FTZ `FLT_MIN` & denorm-guard
//! elimination pass.
//!
//! Targets real RDNA2 shaders (`smh_sim` hair physics, `scattering`,
//! `screenprobes`, `shadowmask`, and heavy pixel shaders) after all earlier
//! optimization passes have settled. Every transformation is `NoContraction`-safe
//! (never fuses `FMul + FAdd` or emits bare `FMul` in place of `Fma`), fast
//! O(N) over flat word slices, and gated so a function's peak live SSA count
//! never increases (`after_peak <= initial_peak`).
//!
//! Sub-rules ([`rewrites`]):
//! 1. **Lower `FOrdLt(FAbs(x), FLT_MIN) -> FOrdEqual(x, +0.0)`** and
//!    **`FOrdGe(FAbs(x), FLT_MIN) -> FOrdNotEqual(x, +0.0)`** (including commuted
//!    operands), dropping `FAbs` and the `FLT_MIN` constant:
//!    - Always when `x` is strictly IEEE-754 `no_subnorm` (`Convert*ToF`,
//!      `UnpackHalf2x16`, `Floor/Ceil/Trunc/RoundEven/Sqrt/InverseSqrt`, non-subnorm
//!      constants, and closures over `Select`/`Phi`/`NMin`/`NMax`/`FMin`/`FMax`).
//!    - Always for every `x` when the module declares `OpExecutionMode
//!      DenormFlushToZero 32` (RADV/Intel/Steam Deck).
//!    - For host-FTZ ALU outputs (`FAdd`, `FSub`, `FDiv`, `Fma`, `Exp2`, `Log2`,
//!      `Sin`, `Cos`, `Fract`, and closures over them; excluding bare `OpFMul`
//!      per `legacy_facts.rs` and raw `Load`/`Bitcast`).
//! 2. **Dominating-branch & domain guard folding** (`|x| < FLT_MIN`, `x == 0`,
//!    `x > 0`, `x < 0` on dominating edges and non-zero domains).
//! 3. **Canonical zero/`FLT_MIN` compare & `FAbs` dominator-tree CSE**.
//! 4. **Redundant `FAbs` & `BitwiseAnd(Bitcast(x), 0x7fffffff)` elimination**
//!    (strict non-negative and compare-only users).
//! 5. **`NMin` / `NMax` / `FMin` / `FMax` idempotence, nesting collapse, constant
//!    fold, and domain-proven bound drop**.
//! 6. **Safe algebraic identities** (`Fma(x, 1/-1/0, c)`, `FSub(-0, x)`,
//!    `FSub(+0, x)`, `FAdd(x, ±0)`, `FMul(x, 1)`, `FDiv(x, 1)`, `FNeg(FNeg)`,
//!    `Select` & `Logical*` simplifications).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::Decoration;
use victory_spirv::ops::{ExecutionMode, Op};
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use crate::module::Stage;

use super::compute_opt::visit_value_uses;
use super::finite_flow_spv::drop_dead_fabs;
use super::guard_spv::{
    OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST, OP_SWITCH, def_id,
    encode, find_functions, ops_of, scan_meta, to_bytes, to_words,
};

#[path = "ftz_slim_alg.rs"]
mod alg;
#[path = "ftz_slim_dom.rs"]
mod dom;
#[path = "ftz_slim_live.rs"]
mod live;
#[path = "ftz_slim_rewrites.rs"]
mod rewrites;

use self::dom::{GLSL_UNPACK_HALF2X16, ModInfo};
pub(crate) use self::rewrites::RewriteStats as Stats;

const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const EXEC_MODE_DENORM_FTZ: u32 = ExecutionMode::DenormFlushToZero as u32;

/// Allocator for newly synthesized scalar constants in the module header.
pub(super) struct ConstPool<'a> {
    pub(super) f32_ty: u32,
    pub(super) bool_ty: u32,
    pub(super) bound: &'a mut u32,
    pub(super) new_consts: &'a mut Vec<Vec<u32>>,
    pub(super) f32_by_bits: &'a mut HashMap<u32, u32>,
    pub(super) zero_f32_id: &'a mut u32,
    pub(super) true_id: &'a mut u32,
    pub(super) false_id: &'a mut u32,
}

impl ConstPool<'_> {
    pub(super) fn f32_bits(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.f32_by_bits.get(&bits) {
            return id;
        }
        let id = *self.bound;
        *self.bound += 1;
        self.new_consts.push(encode(OP_CONSTANT, &[self.f32_ty, id, bits]));
        self.f32_by_bits.insert(bits, id);
        if bits == 0 && *self.zero_f32_id == 0 {
            *self.zero_f32_id = id;
        }
        id
    }

    pub(super) fn zero_f32(&mut self) -> u32 {
        if *self.zero_f32_id != 0 {
            return *self.zero_f32_id;
        }
        self.f32_bits(0)
    }

    pub(super) fn bool_const(&mut self, val: bool) -> u32 {
        let slot = if val { &mut *self.true_id } else { &mut *self.false_id };
        if *slot != 0 {
            return *slot;
        }
        let id = *self.bound;
        *self.bound += 1;
        let op = if val { OP_CONSTANT_TRUE } else { super::guard_spv::OP_CONSTANT_FALSE };
        self.new_consts.push(encode(op, &[self.bool_ty, id]));
        *slot = id;
        id
    }
}

/// Summary returned by [`run`] with before/after peak live counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RunReport {
    pub(crate) stats: Stats,
    pub(crate) peak_before: usize,
    pub(crate) peak_after: usize,
    pub(crate) pressure_rejected: usize,
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_mode<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_FORCE.with(|c| c.set(self.0));
        }
    }
    let _r = Restore(TEST_FORCE.with(|c| c.replace(Some(on))));
    f()
}

/// Whether `VICTORY_FTZ_SLIM` is enabled (default OFF; `1|on|true` enables).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_FORCE.with(|c| c.get()) {
        return forced;
    }
    std::env::var_os("VICTORY_FTZ_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place on `Stage::Compute` and `Stage::Pixel` when [`enabled`].
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if !matches!(stage, Stage::Compute | Stage::Pixel) || !enabled() {
        return;
    }
    if let Some((out, report)) = run(spirv) {
        tracing::debug!(?report, "ftz_slim applied");
        *spirv = out;
    }
}

/// Runs `ftz_slim` on raw SPIR-V bytes. Returns `Some((new_bytes, report))` if changed.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, RunReport)> {
    let (mut w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.glsl_id == 0 || meta.first_fn_inst >= insts.len() {
        return None;
    }

    let mut f32_ty = 0u32;
    let mut true_id = 0u32;
    let mut zero_f32_id = 0u32;
    let mut ftz32 = false;
    let mut const_f32: HashMap<u32, u32> = HashMap::default();
    let mut const_int: HashMap<u32, u32> = HashMap::default();
    let mut f32_const_by_bits: HashMap<u32, u32> = HashMap::default();
    let mut type_of: HashMap<u32, u32> = HashMap::default();
    let mut unpack_half: HashSet<u32> = HashSet::default();
    let mut other_dec: HashSet<u32> = HashSet::default();
    let mut nc_ids: HashSet<u32> = HashSet::default();

    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_EXECUTION_MODE if o.len() >= 3 && o[1] == EXEC_MODE_DENORM_FTZ && o[2] == 32 => {
                ftz32 = true;
            }
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => f32_ty = o[0],
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == meta.bool_ty => true_id = o[1],
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::NoContraction as u32 {
                    nc_ids.insert(o[0]);
                } else {
                    other_dec.insert(o[0]);
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                other_dec.insert(o[0]);
            }
            _ => {}
        }
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
            type_of.insert(o[1], o[0]);
        }
    }
    if f32_ty == 0 {
        return None;
    }

    for (&k, &v) in &meta.const_u32 {
        const_int.insert(k, v);
    }
    for (&k, &v) in &meta.const_i32_bits {
        const_int.insert(k, v);
    }
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 3 && o[0] == f32_ty => {
                const_f32.insert(o[1], o[2]);
                f32_const_by_bits.entry(o[2]).or_insert(o[1]);
                if o[2] == 0 && zero_f32_id == 0 {
                    zero_f32_id = o[1];
                }
            }
            OP_CONSTANT_NULL if o.len() == 2 && o[0] == f32_ty => {
                const_f32.insert(o[1], 0);
                f32_const_by_bits.entry(0).or_insert(o[1]);
                if zero_f32_id == 0 {
                    zero_f32_id = o[1];
                }
            }
            OP_CONSTANT_NULL
                if o.len() == 2
                    && ((meta.u32_ty != 0 && o[0] == meta.u32_ty)
                        || (meta.i32_ty != 0 && o[0] == meta.i32_ty)) =>
            {
                const_int.insert(o[1], 0);
            }
            OP_EXT_INST if o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_UNPACK_HALF2X16 => {
                unpack_half.insert(o[1]);
            }
            _ => {}
        }
    }

    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut drop_inst: HashSet<usize> = HashSet::default();
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::default();
    let mut strip_nc: HashSet<u32> = HashSet::default();
    let mut report = RunReport::default();
    let mut any_change = false;

    for (fstart, fend) in fns {
        if !insts[fstart..=fend]
            .iter()
            .all(|i| i.op == OP_SWITCH || defined_id_index(i.op as u16).is_some())
        {
            continue;
        }
        let mut def_map: HashMap<u32, usize> = HashMap::default();
        let mut users: HashMap<u32, Vec<usize>> = HashMap::default();
        let mut ok_uses = true;
        for (k, &i) in insts.iter().enumerate().take(fend).skip(fstart) {
            let o = ops_of(&w, i);
            if !visit_value_uses(i.op as u16, o, |x| users.entry(x).or_default().push(k)) {
                ok_uses = false;
                break;
            }
            if let Some(id) = def_id(&w, i) {
                def_map.insert(id, k);
            }
        }
        if !ok_uses {
            continue;
        }
        let cfg = rewrites::build_cfg(&w, &insts, (fstart, fend));
        if cfg.blocks.is_empty() {
            continue;
        }
        let info = ModInfo {
            f32_ty,
            bool_ty: meta.bool_ty,
            glsl_id: meta.glsl_id,
            true_id,
            false_id: meta.false_id,
            ftz32,
            const_f32: &const_f32,
            const_int: &const_int,
            type_of: &type_of,
            unpack_half: &unpack_half,
        };
        let analysis = dom::analyze(&w, &insts, (fstart, fend), &info);

        let mut pool = ConstPool {
            f32_ty,
            bool_ty: meta.bool_ty,
            bound: &mut bound,
            new_consts: &mut new_consts,
            f32_by_bits: &mut f32_const_by_bits,
            zero_f32_id: &mut zero_f32_id,
            true_id: &mut true_id,
            false_id: &mut meta.false_id,
        };

        // Try full dominator-tree rewrite first; if register pressure rises, retry
        // without cross-block CSE / `strip_neg_abs` so `peak_after <= peak_before`.
        let empty = HashSet::default();
        let peak_before = live::peak_live_ssa(&w, &insts, &cfg.blocks, &cfg.succs, &empty);
        let mut accepted = None;
        for allow_xblock in [true, false] {
            let rw = rewrites::rewrite_func(
                &w,
                &insts,
                &cfg,
                &def_map,
                &users,
                &other_dec,
                &nc_ids,
                &analysis,
                &info,
                &mut pool,
                allow_xblock,
            );
            if !rw.stats.any() {
                break;
            }
            let mut saved_words: Vec<(usize, u32)> = Vec::new();
            let mut flat: HashMap<u32, u32> = HashMap::default();
            if !rw.remap.is_empty() {
                for &k in rw.remap.keys() {
                    let mut cur = k;
                    for _ in 0..rw.remap.len() {
                        match rw.remap.get(&cur) {
                            Some(&n) => cur = n,
                            None => break,
                        }
                    }
                    flat.insert(k, cur);
                }
                for &i in &insts[fstart..=fend] {
                    let range = i.at + 1..i.at + i.len;
                    if i.op == OP_SWITCH && !range.is_empty() {
                        let pos = range.start;
                        if let Some(&c) = flat.get(&w[pos]) {
                            saved_words.push((pos, w[pos]));
                            w[pos] = c;
                        }
                    } else {
                        let before_slice: Vec<u32> = w[range.clone()].to_vec();
                        let ops = &mut w[range.clone()];
                        let _ = rewrite_uses(i.op as u16, ops, |id| flat.get(&id).copied().unwrap_or(id));
                        for (off, &old) in before_slice.iter().enumerate() {
                            if w[range.start + off] != old {
                                saved_words.push((range.start + off, old));
                            }
                        }
                    }
                }
            }

            let mut rejected = false;
            if let Some(pb) = peak_before {
                let mut tmp_words = Vec::with_capacity((fend - fstart + 1).saturating_mul(4));
                let mut tmp_insts = Vec::with_capacity(fend - fstart + 1);
                let mut tmp_blocks = Vec::with_capacity(cfg.blocks.len());
                for &(bs, be) in &cfg.blocks {
                    let tbs = tmp_insts.len();
                    for (k, &inst) in insts.iter().enumerate().take(be).skip(bs) {
                        if rw.dropped.contains(&k) {
                            continue;
                        }
                        let at = tmp_words.len();
                        let src = rw.replaced.get(&k).map_or(&w[inst.at..inst.at + inst.len], Vec::as_slice);
                        tmp_words.extend_from_slice(src);
                        tmp_insts.push(super::guard_spv::Inst {
                            op: src[0] & 0xffff,
                            at,
                            len: src.len(),
                        });
                    }
                    tmp_blocks.push((tbs, tmp_insts.len()));
                }
                let pa = live::peak_live_ssa(&tmp_words, &tmp_insts, &tmp_blocks, &cfg.succs, &empty);
                report.peak_before = report.peak_before.max(pb);
                if let Some(pa) = pa {
                    if pa > pb {
                        for (pos, old) in saved_words.into_iter().rev() {
                            w[pos] = old;
                        }
                        report.pressure_rejected += 1;
                        rejected = true;
                    } else {
                        report.peak_after = report.peak_after.max(pa);
                    }
                }
            }
            if !rejected {
                accepted = Some(rw);
                break;
            }
        }
        let Some(rw) = accepted else {
            continue;
        };

        drop_inst.extend(rw.dropped);
        replaced.extend(rw.replaced);
        strip_nc.extend(rw.strip_nc);
        report.stats.flt_min_to_eq0 += rw.stats.flt_min_to_eq0;
        report.stats.guard_cse += rw.stats.guard_cse;
        report.stats.guard_branch_fold += rw.stats.guard_branch_fold;
        report.stats.fabs_elim += rw.stats.fabs_elim;
        report.stats.nmm_fold += rw.stats.nmm_fold;
        report.stats.alg_fold += rw.stats.alg_fold;
        report.stats.bitand_drop += rw.stats.bitand_drop;
        any_change = true;
    }

    if !any_change {
        return None;
    }

    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == meta.first_fn_inst {
            for c in &new_consts {
                out.extend_from_slice(c);
            }
        }
        let o = ops_of(&w, i);
        if i.op == OP_DECORATE
            && o.len() >= 2
            && o[1] == Decoration::NoContraction as u32
            && strip_nc.contains(&o[0])
        {
            continue;
        }
        if let Some(words) = replaced.get(&idx) {
            out.extend_from_slice(words);
        } else if !drop_inst.contains(&idx) {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    let mut cur = to_bytes(&out);
    if let Some(cleaned) = drop_dead_fabs(&cur) {
        cur = cleaned;
    }
    if let Some(cleaned) = super::guard_coalesce::pure_dce(&cur) {
        cur = cleaned;
    }
    Some((cur, report))
}

#[cfg(test)]
#[path = "tests_ftz_slim.rs"]
mod tests;
