//! `VICTORY_TYPED_FORMAT` (default on, `=0` = the old 32-bit element access): MUBUF `buffer_{load,store}_format_*` (and the `d16` forms) through a
//! table view convert by the view's own data format.
//!
//! A MUBUF typed access names no format: the V# does, and the translator used to take every
//! `Buffer<T>` as one 32-bit element per channel. `victory-gpu` now stamps a 7-bit format code
//! beside the element stride of word `+24` of a typed buffer view (`list/typed_format.rs`, layout
//! of `victory_vulkan::pipeline::TYPED_FORMAT_*`): code bits 0..=3 at bit 28, bits 4..=6 at bit 24
//! (bit 27 is [`super::texbuf::TEXBUF_BIT`] and stays clear), the stride in bits 0..24.
//! Code 0 (32-bit channels, structured/raw views, unknown) keeps today's access untouched.
//!
//! The module reads the code once per access (`resolve_table_format`, uniform), then branches:
//! code 0 -> the plain tail, else the element is loaded as up to two dwords and each named
//! channel converted ([`super::typed_format_conv`]), or packed and stored with the unnamed
//! channels' bits left alone (plain stores for whole dwords and supported bytes/halves, atomic AND/OR otherwise).
//!
//! Composition: this runs after the address, the `VICTORY_LOAD_BOUNDS` range check and the
//! `VICTORY_VIEW_DIRECT` bound have produced the access's `base_u64` and `offset`; it only
//! replaces the final value conversion. With the switch on, the stride readers of those modules
//! mask the word with [`strip`] so the code never scales an index.

mod narrow;
pub(super) mod r8_load;
pub(super) mod r8_store;

use std::cell::Cell;

use victory_shader::ir::Reg;
use victory_shader::ir::Inst;
use victory_shader::resource::Address;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::buffer_atomic::Rmw;
use super::memory_guard::{MIN_DEVICE_ADDRESS, SLOT_STRIDE_OFFSET, VIEW_TAG};
use super::trans::Glsl;
use super::typed_format_conv::{SINT, UINT};
use super::{Emitter, unsupported};
use crate::Error;

/// Must match `victory_vulkan::pipeline::TYPED_FORMAT_LOW_SHIFT` / `_HIGH_SHIFT` / `TYPED_STRIDE_MASK`.
pub(crate) const FORMAT_LOW_SHIFT: u32 = 28;
pub(crate) const FORMAT_HIGH_SHIFT: u32 = 24;
pub(crate) const STRIDE_MASK: u32 = 0x00FF_FFFF;

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Tests turn the switch without touching the process environment.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

/// Whether the switch is on (`VICTORY_TYPED_FORMAT`, default on; `=0` off. The title's typed views include
/// R8, R16 and R16G16 ones.)
pub(crate) fn enabled() -> bool {
    FORCE.with(Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_TYPED_FORMAT").is_none_or(|v| v != "0"))
}

/// What one typed access does with its register(s).
pub(super) struct Access {
    pub base_u64: Id,
    pub offset: Id,
    pub reg: u8,
    pub storing: bool,
    /// Channels the mnemonic names (`x`..`xyzw`).
    pub named: u8,
    pub d16: bool,
}

impl Emitter<'_> {
    /// A stride word with the format code removed (a no-op without the switch).
    pub(super) fn strip(&mut self, b: &mut Builder, word: Id) -> Id {
        if !enabled() {
            return word;
        }
        let mask = b.constant_u32(STRIDE_MASK);
        b.bitwise_and(self.types.u32_, word, mask)
    }

    /// Decodes the 7-bit format code from word `+24` (`is_view ? ((w >> 28 & 15) | ((w >> 24 & 7) << 4)) : 0`),
    /// returning `0` when `VICTORY_TYPED_FORMAT` is off.
    pub(super) fn format_code_from_word(&mut self, b: &mut Builder, is_view: Id, word: Id) -> Id {
        let zero = b.constant_u32(0);
        if !enabled() {
            return zero;
        }
        let u32_ = self.types.u32_;
        if super::typed_format_branch::enabled() {
            // `(w >> 28) | ((w >> 20) & 0x70)`: the low nibble needs no mask (it is the top nibble of the word).
            let (lo_sh, hi_sh, hi_mask) = (
                b.constant_u32(FORMAT_LOW_SHIFT),
                b.constant_u32(FORMAT_HIGH_SHIFT - 4),
                b.constant_u32(0x70),
            );
            let lo = b.shift_right_logical(u32_, word, lo_sh);
            let hi = b.shift_right_logical(u32_, word, hi_sh);
            let hi = b.bitwise_and(u32_, hi, hi_mask);
            let code = b.bitwise_or(u32_, lo, hi);
            return b.select(u32_, is_view, code, zero);
        }
        let (lo_sh, hi_sh, m15, m7) =
            (b.constant_u32(FORMAT_LOW_SHIFT), b.constant_u32(FORMAT_HIGH_SHIFT), b.constant_u32(15), b.constant_u32(7));
        let lo = b.shift_right_logical(u32_, word, lo_sh);
        let lo = b.bitwise_and(u32_, lo, m15);
        let hi = b.shift_right_logical(u32_, word, hi_sh);
        let hi = b.bitwise_and(u32_, hi, m7);
        let four = b.constant_u32(4);
        let hi = b.shift_left(u32_, hi, four);
        let code = b.bitwise_or(u32_, lo, hi);
        b.select(u32_, is_view, code, zero)
    }

    /// The tail of a MUBUF format access through a table view: code 0 runs `plain`, else the
    /// converting access. When `pre_format` is `Some`, the resolve helper already returned the
    /// 7-bit format code from word `+24`.
    pub(super) fn buffer_tail_typed(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        a: &Access,
        pre_format: Option<Id>,
        plain: &mut dyn FnMut(&mut Self, &mut Builder) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let code = match pre_format {
            Some(code) => code,
            None => {
                let table_u64 = self.base_address(b, inst, table_addr)?;
                let table_off = self.byte_offset(b, table_addr)?;
                let fn_id = *self.helpers.format_word.get_or_insert_with(|| b.id());
                b.call(u32_, fn_id, &[table_u64, table_off])
            }
        };
        let zero = b.constant_u32(0);
        let typed = b.inotequal(bool_, code, zero);
        self.flush_and_clear_ssa(b);
        let (t_lbl, p_lbl, m_lbl) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (t_at, p_at, m_at) = (b.at(t_lbl), b.at(p_lbl), b.at(m_lbl));
        b.selection_merge(m_at, 0);
        b.branch_conditional(typed, t_at, p_at);
        b.label(t_lbl);
        self.block = t_lbl;
        // A byte or halfword view may start inside a dword. Physical loads
        // and atomic updates promise Aligned 4. Move the prefix into the
        // field offset after indexing, preserving the view's exclusive end.
        let saved = self.view_bound;
        let aligned = if super::typed_format_outline::align_in_callee() { Access { ..*a } } else { self.align_typed_view(b, a) };
        let result = self.typed_access(b, inst, &aligned, code);
        self.view_bound = saved;
        result?;
        self.flush_and_clear_ssa(b);
        b.branch(m_at);
        b.label(p_lbl);
        self.block = p_lbl;
        plain(self, b)?;
        self.flush_and_clear_ssa(b);
        b.branch(m_at);
        b.label(m_lbl);
        self.block = m_lbl;
        Ok(())
    }

    pub(super) fn align_typed_view(&mut self, b: &mut Builder, a: &Access) -> Access {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let u64_ = b.int(64, false);
        let lo = b.uconvert(u32_, a.base_u64);
        let three = b.constant_u32(3);
        let prefix = b.bitwise_and(u32_, lo, three);
        // `ARCHDIFF_HALF4`: the harness's bases are 2 bytes off a dword (the stamp's magic is their low
        // dword); an 8-byte element starts on a dword, on the console and in the title.
        #[cfg(test)]
        let prefix = if std::env::var_os("ARCHDIFF_HALF4").is_some() { b.constant_u32(0) } else { prefix };
        let mask = b.constant_u64(!3);
        let aligned = b.bitwise_and(u64_, a.base_u64, mask);
        let offset = b.iadd(u32_, a.offset, prefix);
        // A wrapped offset must never alias the beginning of the view.
        let fits = b.uge(bool_, offset, a.offset);
        let null = b.constant_u64(0);
        let base_u64 = b.select(u64_, fits, aligned, null);
        if let Some(len) = self.bound_for(a.base_u64) {
            let extended = b.iadd(u32_, len, prefix);
            // A flat guard's reach, at most `i32::MAX`, or 0: the sum never wraps (`VICTORY_SAT_FORMS`).
            let end = if super::tsharp::sat_forms() && self.guard_flat() && !self.sparse_direct() {
                extended
            } else {
                let overflow = b.ult(bool_, extended, len);
                let max = b.constant_u32(u32::MAX);
                b.select(u32_, overflow, max, extended)
            };
            let zero = b.constant_u32(0);
            let len = b.select(u32_, fits, end, zero);
            self.view_bound = Some(super::view_direct::ViewBound { base: base_u64, len, row: None });
        }
        Access { base_u64, offset, ..*a }
    }

    fn typed_access(&mut self, b: &mut Builder, inst: &Inst, a: &Access, code: Id) -> Result<(), Error> {
        if super::typed_format_outline::enabled() {
            let _ = inst;
            return self.typed_outlined(b, a, code);
        }
        let p = self.format_parts(b, code);
        let (aligned, shift) = self.dword_field(b, a.offset);
        if a.storing {
            self.typed_store(b, a, p, (aligned, shift))
        } else {
            self.typed_load(b, a, p, (aligned, shift))
        }
    }

    fn typed_load(
        &mut self,
        b: &mut Builder,
        a: &Access,
        p: super::typed_format_conv::Parts,
        at: (Id, Id),
    ) -> Result<(), Error> {
        let (aligned, shift) = at;
        let u32_ = self.types.u32_;
        let reg = a.reg;
        let n = usize::from(a.named.min(4));
        let dest_regs = if a.d16 { n.div_ceil(2) } else { n };
        let [w0, w1] = self.typed_words(b, a.base_u64, aligned, shift, p.code, n);
        let vals: Vec<Id> = (0..n).map(|k| self.call_typed_dec(b, k, p.code, [w0, w1])).collect();
        if !a.d16 {
            for (k, &v) in vals.iter().enumerate() {
                self.store_i32(b, Reg::V(reg.wrapping_add(k as u8)), v);
            }
        } else {
            let is_u = self.kind_is(b, p.kind, UINT);
            let is_s = self.kind_is(b, p.kind, SINT);
            let is_int = b.logical_or(self.types.bool_, is_u, is_s);
            let ffff = b.constant_u32(0xFFFF);
            let sixteen = b.constant_u32(16);
            for j in 0..dest_regs {
                let lo = vals[2 * j];
                let (hi, keep) = match vals.get(2 * j + 1) {
                    Some(&h) => (h, None),
                    None => (b.constant_u32(0), Some(self.load_reg_i32(b, Reg::V(reg.wrapping_add(j as u8))))),
                };
                let (lo_f, hi_f) = (b.bitcast(self.types.f32_, lo), b.bitcast(self.types.f32_, hi));
                let pair = b.composite_construct(self.types.f32_2, &[lo_f, hi_f]);
                let halves = self.glsl(b, u32_, Glsl::PackHalf2x16, &[pair]);
                let lo_i = b.bitwise_and(u32_, lo, ffff);
                let hi_i = b.shift_left(u32_, hi, sixteen);
                let ints = b.bitwise_or(u32_, lo_i, hi_i);
                let mut word = b.select(u32_, is_int, ints, halves);
                if let Some(old) = keep {
                    let old = b.bitcast(u32_, old);
                    let top = b.constant_u32(0xFFFF_0000);
                    let kept = b.bitwise_and(u32_, old, top);
                    let low = b.constant_u32(0xFFFF);
                    let word_low = b.bitwise_and(u32_, word, low);
                    word = b.bitwise_or(u32_, word_low, kept);
                }
                self.store_i32(b, Reg::V(reg.wrapping_add(j as u8)), word);
            }
        }
        Ok(())
    }

    pub(super) fn kind_is(&mut self, b: &mut Builder, kind: Id, want: u32) -> Id {
        let w = b.constant_u32(want);
        b.iequal(self.types.bool_, kind, w)
    }

    fn typed_store(
        &mut self,
        b: &mut Builder,
        a: &Access,
        p: super::typed_format_conv::Parts,
        at: (Id, Id),
    ) -> Result<(), Error> {
        let (aligned, shift) = at;
        let n = usize::from(a.named.min(4));
        let m = if a.d16 { n.div_ceil(2) } else { n };
        let raws: Vec<Id> = (0..m)
            .map(|k| {
                let raw = self.load_reg_i32(b, Reg::V(a.reg.wrapping_add(k as u8)));
                b.bitcast(self.types.u32_, raw)
            })
            .collect();
        let (v, mk) = self.typed_store_fields(b, p, &raws, n, a.d16, shift);
        let is8 = (n > 2).then(|| self.element_is8(b, p.code));
        self.typed_store_rounds(b, a.base_u64, (aligned, is8), v, mk)
    }

    /// The element's two dwords' field values and masks (shifted to the element's place) for the
    /// `n` named channels of `raws` (one register per channel, or per two with `d16`).
    pub(super) fn typed_store_fields(
        &mut self,
        b: &mut Builder,
        p: super::typed_format_conv::Parts,
        raws: &[Id],
        n: usize,
        d16: bool,
        shift: Id,
    ) -> ([Id; 2], [Id; 2]) {
        let u32_ = self.types.u32_;
        let is_sint = self.kind_is(b, p.kind, SINT);
        let acc = self.encode_store_channels(b, p, raws, n, d16, is_sint);
        let [v0, m0, v1, m1] = [0, 1, 2, 3].map(|i| b.composite_extract(u32_, acc, i));
        let v0 = b.shift_left(u32_, v0, shift);
        let m0 = b.shift_left(u32_, m0, shift);
        ([v0, v1], [m0, m1])
    }

    /// `(v0, m0, v1, m1)` of the first `n` channels of `raws`, before the element's shift.
    /// With `VICTORY_TYPED_BRANCH` one dispatch on the kind ([`super::typed_format_branch`]), else one
    /// `typed_enc` call per channel.
    pub(super) fn encode_channels(&mut self, b: &mut Builder, p: super::typed_format_conv::Parts, raws: &[Id], n: usize, d16: bool, is_sint: Id) -> Id {
        if super::typed_format_branch::enabled() {
            return self.typed_st_acc(b, p, raws, n, d16);
        }
        let u32_ = self.types.u32_;
        let zero = b.constant_u32(0);
        let mut acc = b.composite_construct(self.types.u32_4, &[zero; 4]);
        for k in 0..n {
            let raw = raws[if d16 { k / 2 } else { k }];
            let fu = if d16 {
                let sh = b.constant_u32(16 * (k as u32 % 2));
                let part = b.shift_right_logical(u32_, raw, sh);
                let ffff = b.constant_u32(0xFFFF);
                let half = b.bitwise_and(u32_, part, ffff);
                let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[half]);
                let f = b.composite_extract(self.types.f32_, pair, 0);
                let f = b.bitcast(u32_, f);
                let sixteen = b.constant_u32(16);
                let up = b.shift_left(u32_, half, sixteen);
                let up = b.bitcast(self.types.i32_, up);
                let s = b.shift_right_arithmetic(self.types.i32_, up, sixteen);
                let s = b.bitcast(u32_, s);
                let int = b.select(u32_, is_sint, s, half);
                [f, int]
            } else {
                [raw, raw]
            };
            acc = self.call_typed_enc(b, k, p.code, fu, acc);
        }
        acc
    }

    /// One store body for both element dwords (a loop of at most two rounds keeps one copy of
    /// the guarded store / atomic code); dword 1 only for an 8-byte element a named channel reaches.
    pub(super) fn typed_store_rounds(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        at: (Id, Option<Id>),
        v: [Id; 2],
        m: [Id; 2],
    ) -> Result<(), Error> {
        if super::typed_format_branch::enabled() {
            return self.typed_store_rounds_unrolled(b, base_u64, at, v, m);
        }
        let (aligned, is8) = at;
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let zero = b.constant_u32(0);
        // Every supported format has X. X and XY cannot touch word one.
        let Some(is8) = is8 else {
            return self.typed_store_dword(b, base_u64, aligned, m[0], v[0]);
        };
        let index = self.new_variable(b, u32_);
        b.store(index, zero);
        self.flush_and_clear_ssa(b);
        let (header, body, cont, done) =
            (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (header_at, body_at, cont_at, done_at) = (b.at(header), b.at(body), b.at(cont), b.at(done));
        b.branch(header_at);
        b.label(header);
        self.block = header;
        let i = b.load(u32_, index);
        let two = b.constant_u32(2);
        let more = b.ult(bool_, i, two);
        b.loop_merge(done_at, cont_at, 0);
        b.branch_conditional(more, body_at, done_at);
        b.label(body);
        self.block = body;
        let one = b.constant_u32(1);
        let second = b.iequal(bool_, i, one);
        let mask = b.select(u32_, second, m[1], m[0]);
        let val = b.select(u32_, second, v[1], v[0]);
        let step = b.shift_left(u32_, i, two);
        let at = b.iadd(u32_, aligned, step);
        let has = b.inotequal(bool_, mask, zero);
        let first = b.logical_not(bool_, second);
        let reach = b.logical_or(bool_, first, is8);
        let active = b.logical_and(bool_, has, reach);
        self.flush_and_clear_ssa(b);
        let (go, skip) = (b.reserve_label().label, b.reserve_label().label);
        let (go_at, skip_at) = (b.at(go), b.at(skip));
        b.selection_merge(skip_at, 0);
        b.branch_conditional(active, go_at, skip_at);
        b.label(go);
        self.block = go;
        self.typed_store_dword(b, base_u64, at, mask, val)?;
        self.flush_and_clear_ssa(b);
        b.branch(skip_at);
        b.label(skip);
        self.block = skip;
        b.branch(cont_at);
        b.label(cont);
        self.block = cont;
        let next = b.iadd(u32_, i, one);
        b.store(index, next);
        b.branch(header_at);
        b.label(done);
        self.block = done;
        Ok(())
    }

    /// Writes the `mask` bits of the dword at `base + off` with `val`: a plain store when the
    /// mask is the whole dword, else a narrow store or masked atomic fallback.
    pub(super) fn typed_store_dword(&mut self, b: &mut Builder, base: Id, off: Id, mask: Id, val: Id) -> Result<(), Error> {
        let bool_ = self.types.bool_;
        let _u32_ = self.types.u32_;
        let all = b.constant_u32(!0);
        let full = b.iequal(bool_, mask, all);
        self.flush_and_clear_ssa(b);
        let (f_lbl, p_lbl, m_lbl) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (f_at, p_at, m_at) = (b.at(f_lbl), b.at(p_lbl), b.at(m_lbl));
        b.selection_merge(m_at, 0);
        b.branch_conditional(full, f_at, p_at);
        b.label(f_lbl);
        self.block = f_lbl;
        self.guarded_store_u64(b, base, off, &[val])?;
        self.flush_and_clear_ssa(b);
        b.branch(m_at);
        b.label(p_lbl);
        self.block = p_lbl;
        if narrow::enabled() {
            self.store_partial(b, base, off, mask, val)?;
        } else {
            self.store_masked_atomic(b, base, off, mask, val)?;
        }
        self.flush_and_clear_ssa(b);
        b.branch(m_at);
        b.label(m_lbl);
        self.block = m_lbl;
        Ok(())
    }

    fn store_masked_atomic(&mut self, b: &mut Builder, base: Id, off: Id, mask: Id, val: Id) -> Result<(), Error> {
        let keep = b.bitwise_not(self.types.u32_, mask);
        self.atomic_values(b, Rmw::And, (base, off), &[keep], None)?;
        self.atomic_values(b, Rmw::Or, (base, off), &[val], None)
    }

    /// Emits `resolve_table_format(table_u64, table_off) -> code`: the slot's format code when it
    /// carries the view tag, else 0.
    pub(super) fn emit_format_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let (function, params) =
            b.function_with_params_at(fn_id, "resolve_table_format", u32_, &[u64_, u32_], self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off] = [params[0], params[1]];
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let zero = b.constant_u32(0);
        let out = self.new_variable(b, u32_);
        b.store(out, zero);
        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 28);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        let (then_label, merge_label) = (b.reserve_label().label, b.reserve_label().label);
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(u32_, tag_ptr, 4);
        let want = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want);
        let off24 = b.constant_u32(SLOT_STRIDE_OFFSET);
        let at24 = b.iadd(u32_, table_off, off24);
        let w_ptr = self.dword_pointer(b, base, at24, 0);
        let word = b.load_aligned(u32_, w_ptr, 4);
        let code = self.format_code_from_word(b, is_view, word);
        b.store(out, code);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(u32_, out);
        b.return_value(result);
        b.end_function(function);
    }
}

/// The refusal for an access shape this module does not take.
#[allow(dead_code)]
pub(super) fn refuse(inst: &Inst) -> Error {
    unsupported(inst)
}
