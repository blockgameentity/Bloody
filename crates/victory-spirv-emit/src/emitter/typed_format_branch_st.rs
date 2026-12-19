//! The store half of `VICTORY_TYPED_BRANCH` ([`super::typed_format_branch`]): the kind-dispatched encode of the
//! named channels and the unrolled two-dword store.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::trans::Glsl;
use super::typed_format_conv::{Parts, SNORM, UNORM};
use super::Emitter;
use crate::Error;

impl Emitter<'_> {
    fn unpack_d16_uint(&self, b: &mut Builder, raws: &[Id], n: usize) -> Vec<Id> {
        let u32_ = self.types.u32_;
        let (ffff, sixteen) = (b.constant_u32(0xFFFF), b.constant_u32(16));
        (0..n)
            .map(|k| {
                let raw = raws[k / 2];
                if k % 2 == 0 {
                    b.bitwise_and(u32_, raw, ffff)
                } else {
                    b.shift_right_logical(u32_, raw, sixteen)
                }
            })
            .collect()
    }

    fn unpack_d16_sint(&self, b: &mut Builder, raws: &[Id], n: usize) -> Vec<Id> {
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let sixteen = b.constant_u32(16);
        (0..n)
            .map(|k| {
                let raw = raws[k / 2];
                let shifted = if k % 2 == 0 { b.shift_left(u32_, raw, sixteen) } else { raw };
                let si = b.bitcast(i32_, shifted);
                let s = b.shift_right_arithmetic(i32_, si, sixteen);
                b.bitcast(u32_, s)
            })
            .collect()
    }

    fn unpack_d16_f32(&mut self, b: &mut Builder, raws: &[Id], n: usize) -> Vec<Id> {
        let mut out = Vec::with_capacity(n);
        for (j, &raw) in raws.iter().enumerate() {
            let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[raw]);
            out.push(b.composite_extract(self.types.f32_, pair, 0));
            if 2 * j + 1 < n {
                out.push(b.composite_extract(self.types.f32_, pair, 1));
            }
        }
        out
    }

    /// The `n` named channels of `raws` (one register per channel, or per two with `d16`) as f32 values.
    fn st_floats(&mut self, b: &mut Builder, raws: &[Id], n: usize, d16: bool) -> Vec<Id> {
        if d16 {
            self.unpack_d16_f32(b, raws, n)
        } else {
            raws.iter().map(|&r| b.bitcast(self.types.f32_, r)).collect()
        }
    }

    /// `(v0, m0, v1, m1)` of the first `n` channels of `raws`, before the element's shift: the encoded fields
    /// placed in element dword 0 / 1 and the masks of the bits they cover. One dispatch on the kind.
    pub(super) fn typed_st_acc(&mut self, b: &mut Builder, p: Parts, raws: &[Id], n: usize, d16: bool) -> Id {
        let (u32_, u32_4, f32_, bool_) = (self.types.u32_, self.types.u32_4, self.types.f32_, self.types.bool_);
        let zero = b.constant_u32(0);
        let bits0 = self.by_class(b, p.cls, [8, 16, 10, 11]);
        let mask0 = self.mask_of(b, bits0);
        let mut offs = vec![zero, bits0];
        let mut masks = vec![mask0, mask0];
        if n >= 3 {
            offs.push(self.by_class(b, p.cls, [16, 0, 20, 22]));
            let bits2 = self.by_class(b, p.cls, [8, 16, 10, 10]);
            masks.push(self.mask_of(b, bits2));
        }
        if n >= 4 {
            offs.push(self.by_class(b, p.cls, [24, 16, 30, 0]));
            let bits3 = self.by_class(b, p.cls, [8, 16, 2, 0]);
            masks.push(self.mask_of(b, bits3));
        }
        let fields = |b: &mut Builder, vals: &[Id]| {
            let mut arr = [zero; 4];
            arr[..vals.len()].copy_from_slice(vals);
            b.composite_construct(u32_4, &arr)
        };
        let enc = self.branch_kind_phi(
            b,
            p.kind,
            u32_4,
            |s, b| {
                let vals = if d16 { s.unpack_d16_uint(b, raws, n) } else { raws.to_vec() };
                let enc: Vec<Id> = (0..n).map(|k| s.encode_uint(b, vals[k], masks[k])).collect();
                fields(b, &enc)
            },
            |s, b| {
                let fvals = s.st_floats(b, raws, n, d16);
                let three = b.constant_u32(3);
                let is_small = b.iequal(bool_, p.cls, three);
                s.branch_phi(
                    b,
                    is_small,
                    u32_4,
                    |s, b| {
                        let enc: Vec<Id> = (0..n)
                            .map(|k| match k {
                                0 | 1 => {
                                    let bits = b.bitcast(u32_, fvals[k]);
                                    s.uf_encode_c(b, bits, 6)
                                }
                                2 => {
                                    let bits = b.bitcast(u32_, fvals[2]);
                                    s.uf_encode_c(b, bits, 5)
                                }
                                _ => zero,
                            })
                            .collect();
                        fields(b, &enc)
                    },
                    |s, b| {
                        let zero_f = b.constant_f32(0.0);
                        let (ffff, sixteen) = (b.constant_u32(0xFFFF), b.constant_u32(16));
                        let mut enc = Vec::with_capacity(n);
                        for j in 0..n.div_ceil(2) {
                            let lo = fvals[2 * j];
                            let hi = fvals.get(2 * j + 1).copied().unwrap_or(zero_f);
                            let pair = b.composite_construct(s.types.f32_2, &[lo, hi]);
                            let packed = s.glsl(b, u32_, Glsl::PackHalf2x16, &[pair]);
                            enc.push(b.bitwise_and(u32_, packed, ffff));
                            if 2 * j + 1 < n {
                                enc.push(b.shift_right_logical(u32_, packed, sixteen));
                            }
                        }
                        fields(b, &enc)
                    },
                )
            },
            |s, b| {
                let is_unorm = s.is_kind(b, p.kind, UNORM);
                s.branch_phi(
                    b,
                    is_unorm,
                    u32_4,
                    |s, b| {
                        let fvals = s.st_floats(b, raws, n, d16);
                        let mf0 = b.convert_u_to_f(f32_, masks[0]);
                        let enc: Vec<Id> = (0..n)
                            .map(|k| {
                                let mf = if k <= 1 { mf0 } else { b.convert_u_to_f(f32_, masks[k]) };
                                s.encode_unorm(b, fvals[k], masks[k], mf)
                            })
                            .collect();
                        fields(b, &enc)
                    },
                    |s, b| {
                        let is_snorm = s.is_kind(b, p.kind, SNORM);
                        s.branch_phi(
                            b,
                            is_snorm,
                            u32_4,
                            |s, b| {
                                let fvals = s.st_floats(b, raws, n, d16);
                                let one = b.constant_u32(1);
                                let hm0 = b.shift_right_logical(u32_, masks[0], one);
                                let hmf0 = b.convert_u_to_f(f32_, hm0);
                                let enc: Vec<Id> = (0..n)
                                    .map(|k| {
                                        let hmf = if k <= 1 {
                                            hmf0
                                        } else {
                                            {
                                                let hm = b.shift_right_logical(u32_, masks[k], one);
                                                b.convert_u_to_f(f32_, hm)
                                            }
                                        };
                                        s.encode_snorm(b, fvals[k], masks[k], hmf)
                                    })
                                    .collect();
                                fields(b, &enc)
                            },
                            |s, b| {
                                let ivals = if d16 { s.unpack_d16_sint(b, raws, n) } else { raws.to_vec() };
                                let (hmi0, neg0) = s.sint_bounds(b, masks[0]);
                                let enc: Vec<Id> = (0..n)
                                    .map(|k| {
                                        let (hmi, neg) = if k <= 1 { (hmi0, neg0) } else { s.sint_bounds(b, masks[k]) };
                                        s.encode_sint(b, ivals[k], masks[k], hmi, neg)
                                    })
                                    .collect();
                                fields(b, &enc)
                            },
                        )
                    },
                )
            },
        );
        let f = |b: &mut Builder, i: u32| b.composite_extract(u32_, enc, i);
        let mut v0 = f(b, 0);
        let mut m0 = mask0;
        let (mut v1, mut m1) = (zero, zero);
        if n >= 2 {
            let f1 = f(b, 1);
            let c1 = b.constant_u32(1);
            let present1 = b.ult(bool_, c1, p.cnt);
            let p1 = b.shift_left(u32_, f1, bits0);
            let mp1 = b.shift_left(u32_, mask0, bits0);
            let sel = b.select(u32_, present1, p1, zero);
            v0 = b.bitwise_or(u32_, v0, sel);
            let sel = b.select(u32_, present1, mp1, zero);
            m0 = b.bitwise_or(u32_, m0, sel);
        }
        if n >= 3 {
            let one = b.constant_u32(1);
            let is16 = b.iequal(bool_, p.cls, one);
            let not16 = b.logical_not(bool_, is16);
            for k in 2..n {
                let fk = f(b, k as u32);
                let pk = b.shift_left(u32_, fk, offs[k]);
                let mpk = b.shift_left(u32_, masks[k], offs[k]);
                let ck = b.constant_u32(k as u32);
                let presentk = b.ult(bool_, ck, p.cnt);
                let first = b.logical_and(bool_, presentk, not16);
                let sec = b.logical_and(bool_, presentk, is16);
                let sel = b.select(u32_, first, pk, zero);
            v0 = b.bitwise_or(u32_, v0, sel);
                let sel = b.select(u32_, first, mpk, zero);
            m0 = b.bitwise_or(u32_, m0, sel);
                let sel = b.select(u32_, sec, pk, zero);
            v1 = b.bitwise_or(u32_, v1, sel);
                let sel = b.select(u32_, sec, mpk, zero);
            m1 = b.bitwise_or(u32_, m1, sel);
            }
        }
        b.composite_construct(u32_4, &[v0, m0, v1, m1])
    }

    /// Writes element dword 0, and dword 1 only for an 8-byte element a named channel reaches.
    pub(super) fn typed_store_rounds_unrolled(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        at: (Id, Option<Id>),
        v: [Id; 2],
        m: [Id; 2],
    ) -> Result<(), Error> {
        let (aligned, is8) = at;
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        self.typed_store_dword(b, base_u64, aligned, m[0], v[0])?;
        // Every supported format has X. X and XY cannot touch word one.
        let Some(is8) = is8 else {
            return Ok(());
        };
        let zero = b.constant_u32(0);
        let has = b.inotequal(bool_, m[1], zero);
        let active = b.logical_and(bool_, is8, has);
        self.flush_and_clear_ssa(b);
        let (go, skip) = (b.reserve_label().label, b.reserve_label().label);
        let (go_at, skip_at) = (b.at(go), b.at(skip));
        b.selection_merge(skip_at, 0);
        b.branch_conditional(active, go_at, skip_at);
        b.label(go);
        self.block = go;
        let four = b.constant_u32(4);
        let next = b.iadd(u32_, aligned, four);
        self.typed_store_dword(b, base_u64, next, m[1], v[1])?;
        self.flush_and_clear_ssa(b);
        b.branch(skip_at);
        b.label(skip);
        self.block = skip;
        Ok(())
    }
}
