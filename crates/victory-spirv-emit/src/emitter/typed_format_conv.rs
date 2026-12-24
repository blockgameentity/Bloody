//! The channel conversions of `VICTORY_TYPED_FORMAT` ([`super::typed_format`]): the format class
//! is a run-time (uniform) value, the channel index a constant, so each channel is a handful of
//! selects over constants plus a convert per kind.
//!
//! Rules used (RDNA2 ISA manual, "Data format table"; D3D conversion rules): UNORM `v / max`,
//! SNORM `max(v / (2^(b-1) - 1), -1)`, UINT/SINT the integer unchanged (the register holds the
//! integer, not a float), FLOAT widened exactly (f16, and the unsigned 11- and 10-bit floats of
//! `R11G11B10`). A channel the format lacks reads 0 for x/y/z and 1 for w (integer 1 for UINT/SINT,
//! 1.0 otherwise). A store converts the other way: UNORM/SNORM clamp then round to nearest
//! (ties away from zero), UINT/SINT clamp to the field, f16 rounds to nearest even, the 11/10-bit
//! floats clamp negatives to 0 and round to nearest even.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::trans::Glsl;

/// Kinds of the format code (bits 4..=6).
pub(crate) const UNORM: u32 = 1;
pub(crate) const SNORM: u32 = 2;
pub(crate) const UINT: u32 = 3;
pub(crate) const SINT: u32 = 4;
pub(crate) const FLOAT: u32 = 5;

/// The parts of a format code, as ids.
#[derive(Clone, Copy)]
pub(super) struct Parts {
    pub code: Id,
    /// Channels in the format (1..=4).
    pub cnt: Id,
    /// 0 = 8-bit, 1 = 16-bit, 2 = 10/10/10/2, 3 = 11/11/10 float.
    pub cls: Id,
    pub kind: Id,
}

/// Static `(offset, bits)` of channel `k` for each class (index = class); `(0, 0)` = no such channel.
const FIELDS: [[(u32, u32); 4]; 4] = [
    [(0, 8), (8, 8), (16, 8), (24, 8)],
    [(0, 16), (16, 16), (0, 16), (16, 16)],
    [(0, 10), (10, 10), (20, 10), (30, 2)],
    [(0, 11), (11, 11), (22, 10), (0, 0)],
];

impl Emitter<'_> {
    pub(super) fn format_parts(&mut self, b: &mut Builder, code: Id) -> Parts {
        let u32_ = self.types.u32_;
        let (three, two, four, seven) = (b.constant_u32(3), b.constant_u32(2), b.constant_u32(4), b.constant_u32(7));
        let low = b.bitwise_and(u32_, code, three);
        let one = b.constant_u32(1);
        let cnt = b.iadd(u32_, low, one);
        let shifted = b.shift_right_logical(u32_, code, two);
        let cls = b.bitwise_and(u32_, shifted, three);
        let k = b.shift_right_logical(u32_, code, four);
        let kind = b.bitwise_and(u32_, k, seven);
        Parts { code, cnt, cls, kind }
    }

    /// The constant of `vals[cls]`.
    pub(super) fn by_class(&mut self, b: &mut Builder, cls: Id, vals: [u32; 4]) -> Id {
        let mut r = b.constant_u32(vals[3]);
        for c in (0..3u32).rev() {
            let cc = b.constant_u32(c);
            let is = b.iequal(self.types.bool_, cls, cc);
            let v = b.constant_u32(vals[c as usize]);
            r = b.select(self.types.u32_, is, v, r);
        }
        r
    }

    pub(super) fn is_kind(&mut self, b: &mut Builder, kind: Id, want: u32) -> Id {
        let w = b.constant_u32(want);
        b.iequal(self.types.bool_, kind, w)
    }

    /// `(source dword is the second one, bit offset, bit count)` of channel `k` (a run-time index):
    /// the per-class table is one packed word per class, a byte per channel.
    pub(super) fn field_of(&mut self, b: &mut Builder, p: Parts, k: Id) -> (Id, Id, Id) {
        let u32_ = self.types.u32_;
        let pack = |f: fn(&(u32, u32)) -> u32, c: usize| (0..4).fold(0u32, |w, k| w | f(&FIELDS[c][k]) << (8 * k));
        let off_w = self.by_class(b, p.cls, [0, 1, 2, 3].map(|c| pack(|f| f.0, c)));
        let bits_w = self.by_class(b, p.cls, [0, 1, 2, 3].map(|c| pack(|f| f.1, c)));
        let three = b.constant_u32(3);
        let sh = b.shift_left(u32_, k, three);
        let ff = b.constant_u32(255);
        let off = b.shift_right_logical(u32_, off_w, sh);
        let off = b.bitwise_and(u32_, off, ff);
        let bits = b.shift_right_logical(u32_, bits_w, sh);
        let bits = b.bitwise_and(u32_, bits, ff);
        let one = b.constant_u32(1);
        let two = b.constant_u32(2);
        let is16 = b.iequal(self.types.bool_, p.cls, one);
        let high = b.uge(self.types.bool_, k, two);
        let second = b.logical_and(self.types.bool_, is16, high);
        (second, off, bits)
    }

    pub(super) fn mask_of(&mut self, b: &mut Builder, bits: Id) -> Id {
        let u32_ = self.types.u32_;
        let one = b.constant_u32(1);
        let top = b.shift_left(u32_, one, bits);
        b.isub(u32_, top, one)
    }

    pub(super) fn sext(&mut self, b: &mut Builder, raw: Id, bits: Id) -> Id {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let thirty_two = b.constant_u32(32);
        let sh = b.isub(u32_, thirty_two, bits);
        let left = b.shift_left(u32_, raw, sh);
        let left = b.bitcast(i32_, left);
        b.shift_right_arithmetic(i32_, left, sh)
    }

    /// Channel `k` of the element (`w0`, `w1` already shifted to the element), as register bits.
    pub(super) fn typed_decode(&mut self, b: &mut Builder, p: Parts, w: [Id; 2], k: Id) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let (second, off, bits) = self.field_of(b, p, k);
        let src = b.select(u32_, second, w[1], w[0]);
        let shifted = b.shift_right_logical(u32_, src, off);
        let mask = self.mask_of(b, bits);
        let raw = b.bitwise_and(u32_, shifted, mask);
        // The four conversions that need no class knowledge beyond `bits`.
        let as_f = |s: &mut Self, b: &mut Builder, v: Id| {
            let _ = s;
            b.bitcast(u32_, v)
        };
        let rf = b.convert_u_to_f(f32_, raw);
        let mf = b.convert_u_to_f(f32_, mask);
        let unorm = b.fdiv(f32_, rf, mf);
        let unorm = as_f(self, b, unorm);
        let signed = self.sext(b, raw, bits);
        let sf = b.convert_s_to_f(f32_, signed);
        let one = b.constant_u32(1);
        let half_mask = b.shift_right_logical(u32_, mask, one);
        let hm = b.convert_u_to_f(f32_, half_mask);
        let scaled = b.fdiv(f32_, sf, hm);
        let minus_one = b.constant_f32(-1.0);
        let below = b.ford_less_than(bool_, scaled, minus_one);
        let snorm = b.select(f32_, below, minus_one, scaled);
        let snorm = as_f(self, b, snorm);
        let sint = b.bitcast(u32_, signed);
        // FLOAT: f16 (class 1) or the 11/10-bit float of class 3.
        let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[raw]);
        let half = b.composite_extract(f32_, pair, 0);
        let half = as_f(self, b, half);
        let mb = self.small_mbits(b, k);
        let small = self.uf_decode(b, raw, mb);
        let three = b.constant_u32(3);
        let is_small = b.iequal(bool_, p.cls, three);
        let float = b.select(u32_, is_small, small, half);
        let mut v = float;
        for (kind, val) in [(SINT, sint), (UINT, raw), (SNORM, snorm), (UNORM, unorm)] {
            let is = self.is_kind(b, p.kind, kind);
            v = b.select(u32_, is, val, v);
        }
        // A channel the format lacks: 0, and 1 for w.
        let present = b.ult(bool_, k, p.cnt);
        let missing = {
            let is_int_a = self.is_kind(b, p.kind, UINT);
            let is_int_b = self.is_kind(b, p.kind, SINT);
            let is_int = b.logical_or(bool_, is_int_a, is_int_b);
            let (i1, f1) = (b.constant_u32(1), b.constant_u32(0x3F80_0000));
            let one_ch = b.select(u32_, is_int, i1, f1);
            let three = b.constant_u32(3);
            let is_w = b.iequal(bool_, k, three);
            let zero = b.constant_u32(0);
            b.select(u32_, is_w, one_ch, zero)
        };
        b.select(u32_, present, v, missing)
    }

    /// [`Self::typed_decode`] with the channel known at emit time: the same value for every class, kind and
    /// count, without the per-channel tables a run-time index needs. Offsets, masks and shift counts that do
    /// not depend on the class are constants, x is always present, and only one `R11G11B10` mantissa width
    /// is emitted.
    pub(super) fn typed_decode_at(&mut self, b: &mut Builder, p: Parts, w: [Id; 2], k: usize) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let field = |c: usize| FIELDS[c][k];
        let off = [0, 1, 2, 3].map(|c| field(c).0);
        let bits = [0, 1, 2, 3].map(|c| field(c).1);
        // Only the 16-bit class has channels (z, w) in the element's second dword.
        let src = if k >= 2 {
            let one = b.constant_u32(1);
            let is16 = b.iequal(bool_, p.cls, one);
            b.select(u32_, is16, w[1], w[0])
        } else {
            w[0]
        };
        let shifted = if off == [0; 4] {
            src
        } else {
            let off = self.by_class_folded(b, p.cls, off);
            b.shift_right_logical(u32_, src, off)
        };
        let bits = self.by_class_folded(b, p.cls, bits);
        let mask = self.mask_of(b, bits);
        let raw = b.bitwise_and(u32_, shifted, mask);
        let rf = b.convert_u_to_f(f32_, raw);
        let mf = b.convert_u_to_f(f32_, mask);
        let unorm = b.fdiv(f32_, rf, mf);
        let unorm = b.bitcast(u32_, unorm);
        let signed = self.sext(b, raw, bits);
        let sf = b.convert_s_to_f(f32_, signed);
        let one = b.constant_u32(1);
        let half_mask = b.shift_right_logical(u32_, mask, one);
        let hm = b.convert_u_to_f(f32_, half_mask);
        let scaled = b.fdiv(f32_, sf, hm);
        let minus_one = b.constant_f32(-1.0);
        let below = b.ford_less_than(bool_, scaled, minus_one);
        let snorm = b.select(f32_, below, minus_one, scaled);
        let snorm = b.bitcast(u32_, snorm);
        let sint = b.bitcast(u32_, signed);
        let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[raw]);
        let half = b.composite_extract(f32_, pair, 0);
        let half = b.bitcast(u32_, half);
        // `R11G11B10` has no w: its mask is 0, so `raw` is 0 and both float decodes give +0.0.
        let mut v = if k == 3 {
            half
        } else {
            let small = self.uf_decode_c(b, raw, if k == 2 { 5 } else { 6 });
            let three = b.constant_u32(3);
            let is_small = b.iequal(bool_, p.cls, three);
            b.select(u32_, is_small, small, half)
        };
        let is = [SINT, UINT, SNORM, UNORM].map(|kind| self.is_kind(b, p.kind, kind));
        for (is, val) in is.into_iter().zip([sint, raw, snorm, unorm]) {
            v = b.select(u32_, is, val, v);
        }
        // Every format has an x channel.
        if k == 0 {
            return v;
        }
        let kc = b.constant_u32(k as u32);
        let present = b.ult(bool_, kc, p.cnt);
        let missing = if k == 3 {
            let is_int = b.logical_or(bool_, is[0], is[1]);
            let (i1, f1) = (b.constant_u32(1), b.constant_u32(0x3F80_0000));
            b.select(u32_, is_int, i1, f1)
        } else {
            b.constant_u32(0)
        };
        b.select(u32_, present, v, missing)
    }

    /// [`Self::by_class`], or the constant itself when every class has the same value.
    fn by_class_folded(&mut self, b: &mut Builder, cls: Id, vals: [u32; 4]) -> Id {
        if vals == [vals[0]; 4] {
            return b.constant_u32(vals[0]);
        }
        self.by_class(b, cls, vals)
    }

    /// Mantissa bits of the 11/10-bit float of channel `k`: 5 for z (10-bit), else 6.
    fn small_mbits(&mut self, b: &mut Builder, k: Id) -> Id {
        let two = b.constant_u32(2);
        let is_z = b.iequal(self.types.bool_, k, two);
        let (five, six) = (b.constant_u32(5), b.constant_u32(6));
        b.select(self.types.u32_, is_z, five, six)
    }

    /// An unsigned 11- or 10-bit float (`mbits` mantissa bits, 5 exponent bits) as f32 bits.
    fn uf_decode(&mut self, b: &mut Builder, raw: Id, mbits: Id) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let c = |b: &mut Builder, v: u32| b.constant_u32(v);
        let one = c(b, 1);
        let e_raw = b.shift_right_logical(u32_, raw, mbits);
        let m_top = b.shift_left(u32_, one, mbits);
        let m_mask = b.isub(u32_, m_top, one);
        let m = b.bitwise_and(u32_, raw, m_mask);
        let c23 = c(b, 23);
        let m_up = b.isub(u32_, c23, mbits);
        let mant = b.shift_left(u32_, m, m_up);
        let bias = c(b, 112);
        let e_f = b.iadd(u32_, e_raw, bias);
        let e_sh23 = c(b, 23);
        let e_bits = b.shift_left(u32_, e_f, e_sh23);
        let normal = b.bitwise_or(u32_, e_bits, mant);
        let inf = c(b, 0x7F80_0000);
        let special = b.bitwise_or(u32_, inf, mant);
        let c141 = c(b, 127 - 14);
        let sc_e = b.isub(u32_, c141, mbits);
        let sc_e = b.shift_left(u32_, sc_e, c23);
        let denorm_scale = b.bitcast(f32_, sc_e);
        let mf = b.convert_u_to_f(f32_, m);
        let dn = b.fmul(f32_, mf, denorm_scale);
        let dn = b.bitcast(u32_, dn);
        let (zero, thirty_one) = (c(b, 0), c(b, 31));
        let e_zero = b.iequal(bool_, e_raw, zero);
        let e_max = b.iequal(bool_, e_raw, thirty_one);
        let r = b.select(u32_, e_zero, dn, normal);
        b.select(u32_, e_max, special, r)
    }

    /// Channel `k`'s field for a store: `(value in place already masked to its bits)`. `f` is the
    /// register as f32 bits, `u` as the integer the UINT/SINT kinds take.
    pub(super) fn typed_encode(&mut self, b: &mut Builder, p: Parts, fu: [Id; 2], k: Id) -> Id {
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
        let (_, _, bits) = self.field_of(b, p, k);
        let mask = self.mask_of(b, bits);
        let f = b.bitcast(f32_, fu[0]);
        let (zero_f, one_f, half_f) = (b.constant_f32(0.0), b.constant_f32(1.0), b.constant_f32(0.5));
        let mf = b.convert_u_to_f(f32_, mask);
        // UNORM: NaN and negatives to 0, above 1 to 1, round to nearest.
        let pos = b.ford_greater_than(bool_, f, zero_f);
        let t = b.select(f32_, pos, f, zero_f);
        let big = b.ford_greater_than(bool_, t, one_f);
        let t = b.select(f32_, big, one_f, t);
        let t = b.fmul(f32_, t, mf);
        let t = b.fadd(f32_, t, half_f);
        let unorm = b.convert_f_to_u(u32_, t);
        let unorm = b.bitwise_and(u32_, unorm, mask);
        // SNORM: clamp to [-1, 1], NaN to 0, round half away from zero.
        let one = b.constant_u32(1);
        let hm = b.shift_right_logical(u32_, mask, one);
        let hmf = b.convert_u_to_f(f32_, hm);
        let minus_one = b.constant_f32(-1.0);
        let lo = b.ford_less_than(bool_, f, minus_one);
        let s = b.select(f32_, lo, minus_one, f);
        let hi = b.ford_greater_than(bool_, s, one_f);
        let s = b.select(f32_, hi, one_f, s);
        let ord = b.ford_equal(bool_, f, f);
        let s = b.select(f32_, ord, s, zero_f);
        let s = b.fmul(f32_, s, hmf);
        let neg = b.ford_less_than(bool_, s, zero_f);
        let up = b.fadd(f32_, s, half_f);
        let down = b.fsub(f32_, s, half_f);
        let s = b.select(f32_, neg, down, up);
        let si = b.convert_f_to_s(i32_, s);
        let si = b.bitcast(u32_, si);
        let snorm = b.bitwise_and(u32_, si, mask);
        // UINT: saturate to the field. SINT: clamp to the signed range.
        let u = fu[1];
        let over = b.ugt(bool_, u, mask);
        let uint = b.select(u32_, over, mask, u);
        let ui = b.bitcast(i32_, u);
        let hmi = b.bitcast(i32_, hm);
        let zero_i = b.constant_i32(0);
        let neg_lim = b.isub(i32_, zero_i, hmi);
        let one_i = b.constant_i32(1);
        let neg_lim = b.isub(i32_, neg_lim, one_i);
        let too_hi = b.sgt(bool_, ui, hmi);
        let c = b.select(i32_, too_hi, hmi, ui);
        let too_lo = b.slt(bool_, c, neg_lim);
        let c = b.select(i32_, too_lo, neg_lim, c);
        let c = b.bitcast(u32_, c);
        let sint = b.bitwise_and(u32_, c, mask);
        // FLOAT: f16 round-to-nearest-even, or the 11/10-bit floats.
        let both = b.composite_construct(self.types.f32_2, &[f, zero_f]);
        let h = self.glsl(b, u32_, Glsl::PackHalf2x16, &[both]);
        let ffff = b.constant_u32(0xFFFF);
        let h = b.bitwise_and(u32_, h, ffff);
        let mb = self.small_mbits(b, k);
        let small = self.uf_encode(b, fu[0], mb);
        let three = b.constant_u32(3);
        let is_small = b.iequal(bool_, p.cls, three);
        let float = b.select(u32_, is_small, small, h);
        let mut v = float;
        for (kind, val) in [(SINT, sint), (UINT, uint), (SNORM, snorm), (UNORM, unorm)] {
            let is = self.is_kind(b, p.kind, kind);
            v = b.select(u32_, is, val, v);
        }
        v
    }

    /// f32 bits to an unsigned 11/10-bit float field (negatives to 0, NaN to a NaN code).
    fn uf_encode(&mut self, b: &mut Builder, bits: Id, mbits: Id) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let c = |b: &mut Builder, v: u32| b.constant_u32(v);
        let abs_m = c(b, 0x7FFF_FFFF);
        let c31 = c(b, 31);
        let thirty_one = b.shift_left(u32_, c31, mbits);
        let abs = b.bitwise_and(u32_, bits, abs_m);
        let sign_sh = c(b, 31);
        let sign = b.shift_right_logical(u32_, bits, sign_sh);
        let zero = c(b, 0);
        let is_neg = b.inotequal(bool_, sign, zero);
        let nan_lim = c(b, 0x7F80_0000);
        let is_nan = b.ugt(bool_, abs, nan_lim);
        let norm_lim = c(b, 0x3880_0000);
        let is_norm = b.uge(bool_, abs, norm_lim);
        let c23 = c(b, 23);
        let sh = b.isub(u32_, c23, mbits);
        let lsb_s = b.shift_right_logical(u32_, abs, sh);
        let one = c(b, 1);
        let lsb = b.bitwise_and(u32_, lsb_s, one);
        let c22 = c(b, 22);
        let h_sh = b.isub(u32_, c22, mbits);
        let h_top = b.shift_left(u32_, one, h_sh);
        let half = b.isub(u32_, h_top, one);
        let r = b.iadd(u32_, abs, half);
        let r = b.iadd(u32_, r, lsb);
        let r = b.shift_right_logical(u32_, r, sh);
        let c112 = c(b, 112);
        let bias = b.shift_left(u32_, c112, mbits);
        let normal = b.isub(u32_, r, bias);
        let af = b.bitcast(f32_, abs);
        let c141 = c(b, 127 + 14);
        let sc_e = b.iadd(u32_, c141, mbits);
        let sc_e = b.shift_left(u32_, sc_e, c23);
        let scale = b.bitcast(f32_, sc_e);
        let sc = b.fmul(f32_, af, scale);
        let half_f = b.constant_f32(0.5);
        let sc = b.fadd(f32_, sc, half_f);
        let dn = b.convert_f_to_u(u32_, sc);
        let v = b.select(u32_, is_norm, normal, dn);
        let limit = thirty_one;
        let over = b.ugt(bool_, v, limit);
        let v = b.select(u32_, over, limit, v);
        let nan_code = b.bitwise_or(u32_, thirty_one, one);
        let v = b.select(u32_, is_nan, nan_code, v);
        b.select(u32_, is_neg, zero, v)
    }
}
