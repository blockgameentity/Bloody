//! `VICTORY_TYPED_OUTLINE` (default on, `=0` = the per-site form; needs `VICTORY_TYPED_FORMAT`): a typed access's
//! converting branch as ONE call.
//!
//! The per-site form of [`super::typed_format`] put the element's address arithmetic, the one or two
//! bounded dword loads, a decode call per channel (loads) or an encode call per channel plus the
//! two-round store loop with its full-dword / AND-OR split (stores) at every access: ~1.3 KB per
//! load, ~3 KB per store. Here the whole converting body lives in a per-module helper taking
//! `(base, offset, [len], code [, raw registers])`; an access site is the call plus the register
//! writes. Helpers are keyed by `(bounded, d16, named channels)`: `typed_ld` returns the converted
//! channels as `v4u32` (d16: the packed half pairs, the high half of an odd last register zero),
//! `typed_st` takes the raw registers. `bounded` = the access sits under a `VICTORY_LOAD_BOUNDS` /
//! `VICTORY_VIEW_DIRECT` bound: the helper gets its `len` and rebinds it on its own base parameter, so
//! the loads and stores inside keep the inline bound check instead of the guard's calls.

use victory_shader::ir::Reg;
use victory_spirv::builder::{Builder, Function};
use victory_spirv::module::Id;

use super::trans::Glsl;
use super::typed_format::Access;
use super::typed_format_conv::{Parts, SINT, UINT};
use super::view_direct::ViewBound;
use super::Emitter;
use crate::Error;

thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests turn the switch without touching the process environment.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

/// Whether the outlined form is on (`VICTORY_TYPED_OUTLINE`, default on; `=0` off).
pub(crate) fn enabled() -> bool {
    FORCE.with(std::cell::Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_TYPED_OUTLINE").is_none_or(|v| v != "0"))
}

/// `VICTORY_TYPED_ALIGN_CALLEE` (default on, `=0` = old; keyed): the outlined helper aligns the view itself
/// ([`Emitter::align_typed_view`]) instead of every access site doing it before the call. The same
/// instructions, once per helper rather than ~11 per site (443 sites in `19f092b5c239b260`).
pub(super) fn align_in_callee() -> bool {
    enabled() && std::env::var_os("VICTORY_TYPED_ALIGN_CALLEE").is_none_or(|v| v != "0")
}

/// Index into `HelperFns::typed_ld` / `typed_st`.
fn slot(bounded: bool, d16: bool, n: usize) -> usize {
    (usize::from(bounded) * 2 + usize::from(d16)) * 4 + n - 1
}

impl Emitter<'_> {
    /// The converting branch of the access `a` as a call to the module's helper.
    pub(super) fn typed_outlined(&mut self, b: &mut Builder, a: &Access, code: Id) -> Result<(), Error> {
        let u32_ = self.types.u32_;
        let n = usize::from(a.named.clamp(1, 4));
        let len = self.bound_for(a.base_u64);
        let k = slot(len.is_some(), a.d16, n);
        let mut args = vec![a.base_u64, a.offset];
        args.extend(len);
        args.push(code);
        if a.storing {
            let m = if a.d16 { n.div_ceil(2) } else { n };
            for j in 0..m {
                let raw = self.load_reg_i32(b, Reg::V(a.reg.wrapping_add(j as u8)));
                args.push(b.bitcast(u32_, raw));
            }
            let fn_id = *self.helpers.typed_st[k].get_or_insert_with(|| b.id());
            let void = b.void();
            let _ = b.call(void, fn_id, &args);
            return Ok(());
        }
        let fn_id = *self.helpers.typed_ld[k].get_or_insert_with(|| b.id());
        self.want_typed_once(b, k);
        let out = b.call(self.types.u32_4, fn_id, &args);
        let dest_regs = if a.d16 { n.div_ceil(2) } else { n };
        for j in 0..dest_regs {
            let mut word = b.composite_extract(u32_, out, j as u32);
            if a.d16 && n % 2 == 1 && j == dest_regs - 1 {
                // An odd last register keeps its high half.
                let old = self.load_reg_i32(b, Reg::V(a.reg.wrapping_add(j as u8)));
                let old = b.bitcast(u32_, old);
                let (top, low) = (b.constant_u32(0xFFFF_0000), b.constant_u32(0xFFFF));
                let kept = b.bitwise_and(u32_, old, top);
                let word_low = b.bitwise_and(u32_, word, low);
                word = b.bitwise_or(u32_, word_low, kept);
            }
            let word = b.bitcast(self.types.i32_, word);
            self.store_i32(b, Reg::V(a.reg.wrapping_add(j as u8)), word);
        }
        Ok(())
    }

    // Only 16x4 has a second word. The low nibble encodes class and count.
    pub(super) fn element_is8(&self, b: &mut Builder, code: Id) -> Id {
        let mask = b.constant_u32(15);
        let layout = b.bitwise_and(self.types.u32_, code, mask);
        let half4 = b.constant_u32(7);
        b.iequal(self.types.bool_, layout, half4)
    }

    pub(super) fn typed_words(&mut self, b: &mut Builder, base: Id, aligned: Id, shift: Id, code: Id, n: usize) -> [Id; 2] {
        let u32_ = self.types.u32_;
        let w0 = self.load_dwords(b, base, aligned, 1);
        let w0 = b.bitcast(u32_, w0);
        let zero = b.constant_u32(0);
        let w0 = b.shift_right_logical(u32_, w0, shift);
        // Even in a 16x4 view, X and Y only need the first word.
        if n <= 2 {
            return [w0, zero];
        }
        let is8 = self.element_is8(b, code);
        self.flush_and_clear_ssa(b);
        let pred = b.at(b.current_label().expect("typed_words pred"));
        let (go, skip) = (b.reserve_label().label, b.reserve_label().label);
        let (go_at, skip_at) = (b.at(go), b.at(skip));
        b.selection_merge(skip_at, 0);
        b.branch_conditional(is8, go_at, skip_at);
        b.label(go);
        self.block = go;
        let four = b.constant_u32(4);
        let next = b.iadd(u32_, aligned, four);
        let w = self.load_dwords(b, base, next, 1);
        let w = b.bitcast(u32_, w);
        self.flush_and_clear_ssa(b);
        let go_end = b.at(b.current_label().expect("typed_words go_end"));
        b.branch(skip_at);
        b.label(skip);
        self.block = skip;
        let w1 = b.phi(u32_, &[(w, go_end), (zero, pred)]);
        [w0, w1]
    }

    /// Opens a helper `name(base, offset, [len], code, extra...) -> ret` and sets the bound.
    pub(super) fn open_typed_fn(&mut self, b: &mut Builder, fn_id: Id, name: &str, ret: Id, bounded: bool, extra: usize) -> (Function, Vec<Id>) {
        let (u32_, u64_) = (self.types.u32_, b.int(64, false));
        let mut tys = vec![u64_, u32_];
        if bounded {
            tys.push(u32_);
        }
        tys.extend(std::iter::repeat_n(u32_, 1 + extra));
        let (function, params) = b.function_with_params_at(fn_id, name, ret, &tys, self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        self.view_bound = bounded.then(|| ViewBound { base: params[0], len: params[2], row: None });
        (function, params)
    }

    /// Emits the helpers a site called. Runs before the guarded load / store helpers are emitted
    /// (the bodies call them) and before `typed_dec` / `typed_enc` (same reason).
    pub(super) fn emit_typed_outlined_fns(&mut self, b: &mut Builder) {
        for k in 0..16 {
            let (bounded, d16, n) = (k >= 8, k % 8 >= 4, k % 4 + 1);
            if let Some(id) = self.helpers.typed_ld[k] {
                self.emit_typed_ld_fn(b, id, bounded, d16, n);
            }
            if let Some(id) = self.helpers.typed_st[k] {
                self.emit_typed_st_fn(b, id, bounded, d16, n);
            }
        }
        self.emit_typed_once_fns(b);
        self.view_bound = None;
    }

    /// The helper's view: aligned here when the sites leave it to the callee.
    pub(super) fn helper_view(&mut self, b: &mut Builder, base_u64: Id, offset: Id) -> (Id, Id) {
        if !align_in_callee() {
            return (base_u64, offset);
        }
        let a = Access { base_u64, offset, reg: 0, storing: false, named: 0, d16: false };
        let a = self.align_typed_view(b, &a);
        (a.base_u64, a.offset)
    }

    fn emit_typed_ld_fn(&mut self, b: &mut Builder, fn_id: Id, bounded: bool, d16: bool, n: usize) {
        let u32_4 = self.types.u32_4;
        let (function, params) = self.open_typed_fn(b, fn_id, "typed_ld", u32_4, bounded, 0);
        let code = params[params.len() - 1];
        let (base, off) = self.helper_view(b, params[0], params[1]);
        let p = self.format_parts(b, code);
        let (aligned, shift) = self.dword_field(b, off);
        let w = self.typed_words(b, base, aligned, shift, code, n);
        let vec = self.typed_ld_vec(b, p, w, n, d16);
        b.return_value(vec);
        b.end_function(function);
        self.view_bound = None;
    }

    /// The generic converting body of `typed_ld`: all `n` channels decoded with shared class/kind
    /// predicates, bitfield extracts, and packed f16/R11G11B10 float unpacks
    /// ([`Emitter::typed_decode_channels`]).
    pub(super) fn typed_ld_generic(&mut self, b: &mut Builder, p: Parts, w: [Id; 2], n: usize, d16: bool) -> Id {
        if super::typed_format_branch::enabled() {
            return self.typed_ld_channels(b, p, w, n, d16);
        }
        let (u32_, u32_4) = (self.types.u32_, self.types.u32_4);
        let zero = b.constant_u32(0);
        let vals = self.typed_decode_channels(b, p, w, n);
        let mut out = vec![zero; 4];
        if !d16 {
            out[..n].copy_from_slice(&vals);
        } else {
            let is_int = match p.once {
                Some(o) => self.once_flag(b, o.word, super::typed_once::INT),
                None => {
                    let is_u = self.kind_is(b, p.kind, UINT);
                    let is_s = self.kind_is(b, p.kind, SINT);
                    b.logical_or(self.types.bool_, is_u, is_s)
                }
            };
            let (ffff, sixteen) = (b.constant_u32(0xFFFF), b.constant_u32(16));
            for j in 0..n.div_ceil(2) {
                let lo = vals[2 * j];
                let hi = vals.get(2 * j + 1).copied().unwrap_or(zero);
                let (lo_f, hi_f) = (b.bitcast(self.types.f32_, lo), b.bitcast(self.types.f32_, hi));
                let pair = b.composite_construct(self.types.f32_2, &[lo_f, hi_f]);
                let halves = self.glsl(b, u32_, Glsl::PackHalf2x16, &[pair]);
                let lo_i = b.bitwise_and(u32_, lo, ffff);
                let hi_i = b.shift_left(u32_, hi, sixteen);
                let ints = b.bitwise_or(u32_, lo_i, hi_i);
                out[j] = b.select(u32_, is_int, ints, halves);
            }
        }
        b.composite_construct(u32_4, &out)
    }

    fn emit_typed_st_fn(&mut self, b: &mut Builder, fn_id: Id, bounded: bool, d16: bool, n: usize) {
        let m = if d16 { n.div_ceil(2) } else { n };
        let void = b.void();
        let (function, params) = self.open_typed_fn(b, fn_id, "typed_st", void, bounded, m);
        let (base, off) = self.helper_view(b, params[0], params[1]);
        let code = params[params.len() - 1 - m];
        let raws = params[params.len() - m..].to_vec();
        let p = self.format_parts(b, code);
        let (aligned, shift) = self.dword_field(b, off);
        let is8 = (n > 2).then(|| self.element_is8(b, code));
        let (v, mk) = self.typed_store_fields(b, p, &raws, n, d16, shift);
        let _ = self.typed_store_rounds(b, base, (aligned, is8), v, mk);
        b.return_void();
        b.end_function(function);
        self.view_bound = None;
    }
}
