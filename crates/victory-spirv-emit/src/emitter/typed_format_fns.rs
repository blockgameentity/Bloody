//! Outlined channel conversions of `VICTORY_TYPED_FORMAT`: one `typed_dec(code, w0, w1, k)` and one
//! `typed_enc(code, f, u, k)` (`k` = the channel), emitted once per module and only when an access
//! calls them (the conversion is ~150 instructions; inlined per channel it made each
//! typed access ~7 KB of SPIR-V). Mesh programs get `Inline` helpers (`helper_control`).

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

impl Emitter<'_> {
    /// The channel `k` decode of `code` over the element's two dwords, as a call.
    pub(super) fn call_typed_dec(&mut self, b: &mut Builder, k: usize, code: Id, w: [Id; 2]) -> Id {
        let id = *self.helpers.typed_dec.get_or_insert_with(|| b.id());
        let k = b.constant_u32(k as u32);
        b.call(self.types.u32_, id, &[code, w[0], w[1], k])
    }

    /// The channel `k` encode of the register (`fu` = f32 bits, integer) OR-ed into `acc` = `(v0, m0,
    /// v1, m1)`: the fields placed in element dword 0 / 1 and the masks of the bits they cover.
    pub(super) fn call_typed_enc(&mut self, b: &mut Builder, k: usize, code: Id, fu: [Id; 2], acc: Id) -> Id {
        let id = *self.helpers.typed_enc.get_or_insert_with(|| b.id());
        let k = b.constant_u32(k as u32);
        b.call(self.types.u32_4, id, &[code, fu[0], fu[1], k, acc])
    }

    pub(super) fn emit_typed_dec_fn(&mut self, b: &mut Builder, id: Id) {
        let u32_ = self.types.u32_;
        let (function, params) =
            b.function_with_params_at(id, "typed_dec", u32_, &[u32_, u32_, u32_, u32_], self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let p = self.format_parts(b, params[0]);
        let v = self.typed_decode(b, p, [params[1], params[2]], params[3]);
        b.return_value(v);
        b.end_function(function);
    }

    pub(super) fn emit_typed_enc_fn(&mut self, b: &mut Builder, id: Id) {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let (function, params) = b.function_with_params_at(
            id,
            "typed_enc",
            self.types.u32_4,
            &[u32_, u32_, u32_, u32_, self.types.u32_4],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let p = self.format_parts(b, params[0]);
        let zero = b.constant_u32(0);
        let field = self.typed_encode(b, p, [params[1], params[2]], params[3]);
        let (second, off, bits) = self.field_of(b, p, params[3]);
        let present = b.ult(bool_, params[3], p.cnt);
        let mask = self.mask_of(b, bits);
        let (placed, mplaced) = (b.shift_left(u32_, field, off), b.shift_left(u32_, mask, off));
        let not_second = b.logical_not(bool_, second);
        let first = b.logical_and(bool_, present, not_second);
        let sec = b.logical_and(bool_, present, second);
        let sel = |b: &mut Builder, c: Id, v: Id| b.select(u32_, c, v, zero);
        let parts = [sel(b, first, placed), sel(b, first, mplaced), sel(b, sec, placed), sel(b, sec, mplaced)];
        let merged: Vec<Id> = (0..4u32)
            .map(|i| {
                let old = b.composite_extract(u32_, params[4], i);
                b.bitwise_or(u32_, old, parts[i as usize])
            })
            .collect();
        let out = b.composite_construct(self.types.u32_4, &merged);
        b.return_value(out);
        b.end_function(function);
    }
}
