//! `VICTORY_TYPED_BRANCH` (opt-in, `=1`; a translation key; needs `VICTORY_TYPED_FORMAT` and the outlined form
//! for the loads): the converting bodies of the outlined `typed_ld` / `typed_st` helpers dispatch ONCE on the
//! uniform format kind with structured branches, instead of evaluating all five conversions per channel and
//! selecting (`typed_dec` / `typed_enc`, one call per channel).
//!
//! * Loads ([`Emitter::typed_ld_channels`]): the field offsets and masks come from a few class selects, every
//!   channel of the element is converted by the one kind's arm. FLOAT unpacks two f16 per dword with one
//!   `UnpackHalf2x16`; `R11G11B10` uses helpers specialised on the constant mantissa width.
//! * Stores ([`Emitter::typed_st_acc`], `typed_format_branch_st.rs`): the same dispatch, then the unrolled two-dword
//!   store (`typed_store_rounds_unrolled`) instead of a two-iteration loop.
//!
//! The arms join through `OpPhi`, not a Function-scope `OpVariable` (an earlier structured-branch change in
//! `r8_store` raised `CS_Primary_GatherCopy` from 61 to 67 registers). Output of the old forms is untouched
//! with the switch off. The R8 fast arms (`VICTORY_TYPED_LOAD_R8`, `VICTORY_TYPED_STORE_R8`) still pick between
//! "R8_UINT" and "everything else" first; "everything else" then takes this body.

use std::cell::Cell;

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::trans::Glsl;
use super::typed_format_conv::{FLOAT, Parts, SNORM, UINT, UNORM};
use super::Emitter;

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Tests turn the switch without touching the process environment.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

/// Whether the kind-dispatched bodies are on (`VICTORY_TYPED_BRANCH=1`).
pub(crate) fn enabled() -> bool {
    FORCE.with(Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_TYPED_BRANCH").is_some_and(|v| v == "1"))
}

impl Emitter<'_> {
    /// A structured `if cond { on_then } else { on_else }` whose arms each produce a value of type `ty`,
    /// joined by `OpPhi` (no `OpSwitch`, no Function variable).
    pub(super) fn branch_phi(
        &mut self,
        b: &mut Builder,
        cond: Id,
        ty: Id,
        on_then: impl FnOnce(&mut Self, &mut Builder) -> Id,
        on_else: impl FnOnce(&mut Self, &mut Builder) -> Id,
    ) -> Id {
        self.flush_and_clear_ssa(b);
        let (t_lbl, e_lbl, m_lbl) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let m_at = b.at(m_lbl);
        let (t_at, e_at) = (b.at(t_lbl), b.at(e_lbl));
        b.selection_merge(m_at, 0);
        b.branch_conditional(cond, t_at, e_at);
        b.label(t_lbl);
        self.block = t_lbl;
        let tv = on_then(self, b);
        self.flush_and_clear_ssa(b);
        let t_end = b.at(b.current_label().expect("typed branch then arm"));
        b.branch(m_at);
        b.label(e_lbl);
        self.block = e_lbl;
        let ev = on_else(self, b);
        self.flush_and_clear_ssa(b);
        let e_end = b.at(b.current_label().expect("typed branch else arm"));
        b.branch(m_at);
        b.label(m_lbl);
        self.block = m_lbl;
        b.phi(ty, &[(tv, t_end), (ev, e_end)])
    }

    /// `UINT` -> `FLOAT` -> `{UNORM, SNORM, SINT}` via structured branches, each arm a value of type `ty`.
    pub(super) fn branch_kind_phi(
        &mut self,
        b: &mut Builder,
        kind: Id,
        ty: Id,
        on_uint: impl FnOnce(&mut Self, &mut Builder) -> Id,
        on_float: impl FnOnce(&mut Self, &mut Builder) -> Id,
        on_other: impl FnOnce(&mut Self, &mut Builder) -> Id,
    ) -> Id {
        let is_u = self.kind_is(b, kind, UINT);
        self.branch_phi(b, is_u, ty, on_uint, |s, b| {
            let is_f = s.kind_is(b, kind, FLOAT);
            s.branch_phi(b, is_f, ty, on_float, on_other)
        })
    }

    /// The `typed_ld` result for a non-R8 element: `n` converted channels (d16: the packed half pairs, an odd last
    /// register's high half zero) of the element whose two dwords, shifted to the element, are `w`.
    pub(super) fn typed_ld_channels(&mut self, b: &mut Builder, p: Parts, w: [Id; 2], n: usize, d16: bool) -> Id {
        let (u32_, bool_, u32_4) = (self.types.u32_, self.types.bool_, self.types.u32_4);
        let present: Vec<Option<Id>> = (0..n)
            .map(|k| (k > 0).then(|| {
                    let kc = b.constant_u32(k as u32);
                    b.ult(bool_, kc, p.cnt)
                }))
            .collect();
        self.branch_kind_phi(
            b,
            p.kind,
            u32_4,
            |s, b| {
                let f = s.ld_fields(b, p, w, n);
                let vals: Vec<Id> = f.raws.clone();
                s.pack_ld_out(b, &vals, &present, true, d16)
            },
            |s, b| {
                let three = b.constant_u32(3);
                let is_small = b.iequal(bool_, p.cls, three);
                s.branch_phi(
                    b,
                    is_small,
                    u32_4,
                    |s, b| {
                        let f32_ = s.types.f32_;
                        let (m11, sh4) = (b.constant_u32(0x7FF), b.constant_u32(4));
                        let r0 = b.bitwise_and(u32_, w[0], m11);
                        let r0_h = b.shift_left(u32_, r0, sh4);
                        let mut vals = Vec::with_capacity(n);
                        if n >= 2 {
                            let (sh11, sh20) = (b.constant_u32(11), b.constant_u32(20));
                            let s1 = b.shift_right_logical(u32_, w[0], sh11);
                            let raw1 = b.bitwise_and(u32_, s1, m11);
                            let r1_h = b.shift_left(u32_, raw1, sh20);
                            let rg = b.bitwise_or(u32_, r0_h, r1_h);
                            let p0 = s.glsl(b, s.types.f32_2, Glsl::UnpackHalf2x16, &[rg]);
                            let f0 = b.composite_extract(f32_, p0, 0);
                            let f1 = b.composite_extract(f32_, p0, 1);
                            vals.push(b.bitcast(u32_, f0));
                            vals.push(b.bitcast(u32_, f1));
                        } else {
                            let p0 = s.glsl(b, s.types.f32_2, Glsl::UnpackHalf2x16, &[r0_h]);
                            let f0 = b.composite_extract(f32_, p0, 0);
                            vals.push(b.bitcast(u32_, f0));
                        }
                        if n >= 3 {
                            let (sh22, m10) = (b.constant_u32(22), b.constant_u32(0x3FF));
                            let s2 = b.shift_right_logical(u32_, w[0], sh22);
                            let raw2 = b.bitwise_and(u32_, s2, m10);
                            vals.push(s.uf_decode_c(b, raw2, 5));
                        }
                        if n >= 4 {
                            vals.push(b.constant_u32(0));
                        }
                        s.pack_ld_out(b, &vals, &present, false, d16)
                    },
                    |s, b| {
                        let f32_ = s.types.f32_;
                        let p0 = s.glsl(b, s.types.f32_2, Glsl::UnpackHalf2x16, &[w[0]]);
                        let x0 = b.composite_extract(f32_, p0, 0);
                        let mut vals = vec![b.bitcast(u32_, x0)];
                        if n >= 2 {
                            let x = b.composite_extract(f32_, p0, 1);
                            vals.push(b.bitcast(u32_, x));
                        }
                        if n >= 3 {
                            let p1 = s.glsl(b, s.types.f32_2, Glsl::UnpackHalf2x16, &[w[1]]);
                            let x = b.composite_extract(f32_, p1, 0);
                            vals.push(b.bitcast(u32_, x));
                            if n >= 4 {
                                let x = b.composite_extract(f32_, p1, 1);
                                vals.push(b.bitcast(u32_, x));
                            }
                        }
                        s.pack_ld_out(b, &vals, &present, false, d16)
                    },
                )
            },
            |s, b| {
                let f = s.ld_fields(b, p, w, n);
                let is_unorm = s.is_kind(b, p.kind, UNORM);
                s.branch_phi(
                    b,
                    is_unorm,
                    u32_4,
                    |s, b| {
                        let f32_ = s.types.f32_;
                        let mf0 = b.convert_u_to_f(f32_, f.masks[0]);
                        let vals: Vec<Id> = (0..n)
                            .map(|k| {
                                let mf = if k <= 1 { mf0 } else { b.convert_u_to_f(f32_, f.masks[k]) };
                                s.decode_unorm(b, f.raws[k], mf)
                            })
                            .collect();
                        s.pack_ld_out(b, &vals, &present, false, d16)
                    },
                    |s, b| {
                        let signed: Vec<Id> = (0..n).map(|k| s.sext(b, f.raws[k], f.bits[k])).collect();
                        let is_snorm = s.is_kind(b, p.kind, SNORM);
                        s.branch_phi(
                            b,
                            is_snorm,
                            u32_4,
                            |s, b| {
                                let f32_ = s.types.f32_;
                                let one = b.constant_u32(1);
                                let hm0 = b.shift_right_logical(u32_, f.masks[0], one);
                                let hmf0 = b.convert_u_to_f(f32_, hm0);
                                let vals: Vec<Id> = (0..n)
                                    .map(|k| {
                                        let hmf = if k <= 1 {
                                            hmf0
                                        } else {
                                            {
                                                let hm = b.shift_right_logical(u32_, f.masks[k], one);
                                                b.convert_u_to_f(f32_, hm)
                                            }
                                        };
                                        s.decode_snorm(b, signed[k], hmf)
                                    })
                                    .collect();
                                s.pack_ld_out(b, &vals, &present, false, d16)
                            },
                            |s, b| {
                                let vals: Vec<Id> = signed.iter().map(|&v| b.bitcast(u32_, v)).collect();
                                s.pack_ld_out(b, &vals, &present, true, d16)
                            },
                        )
                    },
                )
            },
        )
    }

    /// The `n` raw (unconverted) channel fields of an integer-class element, with their bit counts and masks.
    fn ld_fields(&mut self, b: &mut Builder, p: Parts, w: [Id; 2], n: usize) -> LdFields {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let bits0 = self.by_class(b, p.cls, [8, 16, 10, 11]);
        let mask0 = self.mask_of(b, bits0);
        let mut f = LdFields {
            bits: vec![bits0],
            masks: vec![mask0],
            raws: vec![b.bitwise_and(u32_, w[0], mask0)],
        };
        if n >= 2 {
            f.bits.push(bits0);
            f.masks.push(mask0);
            let sh = b.shift_right_logical(u32_, w[0], bits0);
            f.raws.push(b.bitwise_and(u32_, sh, mask0));
        }
        if n >= 3 {
            let one = b.constant_u32(1);
            let is16 = b.iequal(bool_, p.cls, one);
            let src = b.select(u32_, is16, w[1], w[0]);
            let off2 = self.by_class(b, p.cls, [16, 0, 20, 22]);
            let bits2 = self.by_class(b, p.cls, [8, 16, 10, 10]);
            let mask2 = self.mask_of(b, bits2);
            f.bits.push(bits2);
            f.masks.push(mask2);
            let sh = b.shift_right_logical(u32_, src, off2);
            f.raws.push(b.bitwise_and(u32_, sh, mask2));
            if n >= 4 {
                let off3 = self.by_class(b, p.cls, [24, 16, 30, 0]);
                let bits3 = self.by_class(b, p.cls, [8, 16, 2, 8]);
                let mask3 = self.mask_of(b, bits3);
                f.bits.push(bits3);
                f.masks.push(mask3);
                let sh = b.shift_right_logical(u32_, src, off3);
            f.raws.push(b.bitwise_and(u32_, sh, mask3));
            }
        }
        f
    }

    /// Registers of a load result: a channel the format lacks reads 0 (w: 1 / 1.0), d16 packs pairs.
    fn pack_ld_out(&mut self, b: &mut Builder, vals: &[Id], present: &[Option<Id>], is_int: bool, d16: bool) -> Id {
        let (u32_, f32_) = (self.types.u32_, self.types.f32_);
        let zero = b.constant_u32(0);
        let w_miss = b.constant_u32(if is_int { 1 } else { 0x3F80_0000 });
        let ch: Vec<Id> = (0..vals.len())
            .map(|k| match present[k] {
                None => vals[0],
                Some(p) => b.select(u32_, p, vals[k], if k == 3 { w_miss } else { zero }),
            })
            .collect();
        let mut out = [zero; 4];
        if !d16 {
            out[..ch.len()].copy_from_slice(&ch);
        } else if is_int {
            let (ffff, sixteen) = (b.constant_u32(0xFFFF), b.constant_u32(16));
            for j in 0..ch.len().div_ceil(2) {
                let lo = b.bitwise_and(u32_, ch[2 * j], ffff);
                out[j] = match ch.get(2 * j + 1) {
                    Some(&hi) => {
                        let h = b.shift_left(u32_, hi, sixteen);
                        b.bitwise_or(u32_, lo, h)
                    }
                    None => lo,
                };
            }
        } else {
            for j in 0..ch.len().div_ceil(2) {
                let lo = b.bitcast(f32_, ch[2 * j]);
                let hi = b.bitcast(f32_, ch.get(2 * j + 1).copied().unwrap_or(zero));
                let pair = b.composite_construct(self.types.f32_2, &[lo, hi]);
                out[j] = self.glsl(b, u32_, Glsl::PackHalf2x16, &[pair]);
            }
        }
        b.composite_construct(self.types.u32_4, &out)
    }
}

/// Raw channel fields of an element, with each channel's bit count and mask.
pub(super) struct LdFields {
    pub bits: Vec<Id>,
    pub masks: Vec<Id>,
    pub raws: Vec<Id>,
}
