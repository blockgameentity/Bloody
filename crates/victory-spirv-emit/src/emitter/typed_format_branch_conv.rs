//! Constant-specialised channel conversions of `VICTORY_TYPED_BRANCH` ([`super::typed_format_branch`]): each takes
//! the field mask / half-range as ids computed once per channel, and the `R11G11B10` float codecs take their
//! mantissa width as a constant.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

impl Emitter<'_> {
    pub(super) fn decode_unorm(&mut self, b: &mut Builder, raw: Id, mf: Id) -> Id {
        let rf = b.convert_u_to_f(self.types.f32_, raw);
        let u = b.fdiv(self.types.f32_, rf, mf);
        b.bitcast(self.types.u32_, u)
    }

    pub(super) fn decode_snorm(&mut self, b: &mut Builder, signed: Id, hmf: Id) -> Id {
        let f32_ = self.types.f32_;
        let sf = b.convert_s_to_f(f32_, signed);
        let scaled = b.fdiv(f32_, sf, hmf);
        let minus_one = b.constant_f32(-1.0);
        let below = b.ford_less_than(self.types.bool_, scaled, minus_one);
        let snorm = b.select(f32_, below, minus_one, scaled);
        b.bitcast(self.types.u32_, snorm)
    }

    pub(super) fn encode_uint(&mut self, b: &mut Builder, u: Id, mask: Id) -> Id {
        let over = b.ugt(self.types.bool_, u, mask);
        b.select(self.types.u32_, over, mask, u)
    }

    pub(super) fn encode_unorm(&mut self, b: &mut Builder, f: Id, mask: Id, mf: Id) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let (zero_f, one_f, half_f) = (b.constant_f32(0.0), b.constant_f32(1.0), b.constant_f32(0.5));
        let pos = b.ford_greater_than(bool_, f, zero_f);
        let t = b.select(f32_, pos, f, zero_f);
        let big = b.ford_greater_than(bool_, t, one_f);
        let t = b.select(f32_, big, one_f, t);
        let t = b.fmul(f32_, t, mf);
        let t = b.fadd(f32_, t, half_f);
        let unorm = b.convert_f_to_u(u32_, t);
        b.bitwise_and(u32_, unorm, mask)
    }

    pub(super) fn encode_snorm(&mut self, b: &mut Builder, f: Id, mask: Id, hmf: Id) -> Id {
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
        let (zero_f, one_f, half_f, minus_one) =
            (b.constant_f32(0.0), b.constant_f32(1.0), b.constant_f32(0.5), b.constant_f32(-1.0));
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
        b.bitwise_and(u32_, si, mask)
    }

    pub(super) fn encode_sint(&mut self, b: &mut Builder, u: Id, mask: Id, hmi: Id, neg_lim: Id) -> Id {
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        let ui = b.bitcast(i32_, u);
        let too_hi = b.sgt(bool_, ui, hmi);
        let c = b.select(i32_, too_hi, hmi, ui);
        let too_lo = b.slt(bool_, c, neg_lim);
        let c = b.select(i32_, too_lo, neg_lim, c);
        let c = b.bitcast(u32_, c);
        b.bitwise_and(u32_, c, mask)
    }

    pub(super) fn sint_bounds(&mut self, b: &mut Builder, mask: Id) -> (Id, Id) {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let one = b.constant_u32(1);
        let hm = b.shift_right_logical(u32_, mask, one);
        let hmi = b.bitcast(i32_, hm);
        let zero_i = b.constant_i32(0);
        let neg = b.isub(i32_, zero_i, hmi);
        let one_i = b.constant_i32(1);
        let neg_lim = b.isub(i32_, neg, one_i);
        (hmi, neg_lim)
    }


    /// An unsigned 11- or 10-bit float (`mbits` mantissa bits, 5 exponent bits) as f32 bits (constant `mbits`).
    pub(super) fn uf_decode_c(&mut self, b: &mut Builder, raw: Id, mbits: u32) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let mb = b.constant_u32(mbits);
        let e_raw = b.shift_right_logical(u32_, raw, mb);
        let m_mask = b.constant_u32((1 << mbits) - 1);
        let m = b.bitwise_and(u32_, raw, m_mask);
        let m_up = b.constant_u32(23 - mbits);
        let mant = b.shift_left(u32_, m, m_up);
        let bias = b.constant_u32(112);
        let e_f = b.iadd(u32_, e_raw, bias);
        let c23 = b.constant_u32(23);
        let e_bits = b.shift_left(u32_, e_f, c23);
        let normal = b.bitwise_or(u32_, e_bits, mant);
        let inf = b.constant_u32(0x7F80_0000);
        let special = b.bitwise_or(u32_, inf, mant);
        let denorm_scale = b.constant_f32(f32::from_bits((113 - mbits) << 23));
        let mf = b.convert_u_to_f(f32_, m);
        let dn = b.fmul(f32_, mf, denorm_scale);
        let dn = b.bitcast(u32_, dn);
        let (zero, thirty_one) = (b.constant_u32(0), b.constant_u32(31));
        let e_zero = b.iequal(bool_, e_raw, zero);
        let e_max = b.iequal(bool_, e_raw, thirty_one);
        let r = b.select(u32_, e_zero, dn, normal);
        b.select(u32_, e_max, special, r)
    }


    /// f32 bits to an unsigned 11/10-bit float field (constant `mbits`).
    pub(super) fn uf_encode_c(&mut self, b: &mut Builder, bits: Id, mbits: u32) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let abs_m = b.constant_u32(0x7FFF_FFFF);
        let thirty_one = b.constant_u32(31 << mbits);
        let abs = b.bitwise_and(u32_, bits, abs_m);
        let sign_sh = b.constant_u32(31);
        let sign = b.shift_right_logical(u32_, bits, sign_sh);
        let zero = b.constant_u32(0);
        let is_neg = b.inotequal(bool_, sign, zero);
        let nan_lim = b.constant_u32(0x7F80_0000);
        let is_nan = b.ugt(bool_, abs, nan_lim);
        let norm_lim = b.constant_u32(0x3880_0000);
        let is_norm = b.uge(bool_, abs, norm_lim);
        let sh = b.constant_u32(23 - mbits);
        let lsb_s = b.shift_right_logical(u32_, abs, sh);
        let one = b.constant_u32(1);
        let lsb = b.bitwise_and(u32_, lsb_s, one);
        let half = b.constant_u32((1 << (22 - mbits)) - 1);
        let r = b.iadd(u32_, abs, half);
        let r = b.iadd(u32_, r, lsb);
        let r = b.shift_right_logical(u32_, r, sh);
        let bias = b.constant_u32(112 << mbits);
        let normal = b.isub(u32_, r, bias);
        let af = b.bitcast(f32_, abs);
        let scale = b.constant_f32(f32::from_bits((141 + mbits) << 23));
        let sc = b.fmul(f32_, af, scale);
        let half_f = b.constant_f32(0.5);
        let sc = b.fadd(f32_, sc, half_f);
        let dn = b.convert_f_to_u(u32_, sc);
        let v = b.select(u32_, is_norm, normal, dn);
        let over = b.ugt(bool_, v, thirty_one);
        let v = b.select(u32_, over, thirty_one, v);
        let nan_code = b.constant_u32((31 << mbits) | 1);
        let v = b.select(u32_, is_nan, nan_code, v);
        b.select(u32_, is_neg, zero, v)
    }

}
