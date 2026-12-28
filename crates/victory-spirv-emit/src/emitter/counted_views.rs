//! A buffer view's dword 2 is its record count (`VICTORY_COUNTED_VIEWS`, on unless `0`).
//!
//! Console semantics: a V# (buffer resource descriptor) holds `num_records` in
//! dword 2 -- the element count of a structured or typed view, the byte count of
//! a raw view or a constant buffer, 0 for a null view. Programs read it as a
//! number: `GetDimensions()` on a buffer, and early exits such as
//! `ShallowWaterSim:CS_MinTimestepReduce` (`s_load_dwordx4 s[0:3]` from table
//! `+0`, `s_cmp_eq_u32 s2, 0`, `s_cbranch_scc1` to the end).
//!
//! Our heap slot is not a V#: `victory_gpu::descriptor::record` writes
//! `[VIEW_TAG, i, generation]` and the stamp adds the view's byte size at `+12`,
//! its device address at `+16` and its element stride (or a texture slot with
//! flag bits) at `+24`. Read as dwords, dword 2 was the generation, never 0, so
//! no empty-view exit was ever taken and every buffer `GetDimensions` returned a
//! generation. With this switch a 4-dword scalar load from the start of a table
//! slot (the only shape a V# load has) puts the record count in dword 2 when the
//! slot carries the tag. Removing the typed-buffer format bits gives the byte
//! stride. For strides in `1..=2048` the count is `size / stride`. A zero
//! stride or a tagged texture keeps `size` (already in texels for the latter).
//! An untagged slot keeps what memory holds.
//!
//! Ported from vodka/larp (GPL-3.0): `crates/larp-shader/src/emit/by_hash/counted_views.rs`
//! and `Lowering::counted_view` in `crates/larp-shader/src/emit/lower.rs`, where it
//! is one hash; here it applies to every program, since the rule is the V#'s own.

use victory_shader::ir::{Inst, Reg};
use victory_shader::native::RootType;
use victory_shader::resource::{Address, CODE, REGISTER};
use victory_spirv::builder::Builder;

use super::memory_guard::VIEW_TAG;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;

/// The largest structure stride D3D12 allows (`D3D12_REQ_..._STRUCTURE_BYTE_STRIDE` 2048).
const MAX_STRIDE: u32 = 2048;
/// A table slot (one CBV/SRV/UAV descriptor) is 32 bytes.
const SLOT_BYTES: u32 = 32;

/// `VICTORY_COUNTED_VIEWS` (on unless `0`).
pub(crate) fn counted_views() -> bool {
    std::env::var_os("VICTORY_COUNTED_VIEWS").is_none_or(|v| v != "0")
}

impl Emitter<'_> {
    /// Whether the 4-dword scalar load `inst` through `address` reads a whole V#
    /// from the start of a descriptor-table slot.
    pub(super) fn reads_counted_view(&self, n: u8, address: Address) -> bool {
        n == 4
            && counted_views()
            && address.param != CODE
            && address.param != REGISTER
            && address.dynamic.is_none()
            && address.register.is_none()
            && address.offset.is_multiple_of(SLOT_BYTES)
            && self.program.layout.get(address.param).is_some_and(|p| p.root == RootType::Table)
    }

    /// Loads the slot at `base_u64 + offset` (all 32 bytes) and writes the V#
    /// `s[code..code + 4]` with dword 2 as the record count (module docs).
    pub(super) fn load_counted_view(
        &mut self,
        b: &mut Builder,
        _inst: &Inst,
        base_u64: Id,
        offset: Id,
        code: u8,
    ) -> Result<(), Error> {
        // Two 4-dword reads (`+0`, `+16`) as every V# load makes them (the helper, or inline
        // under `VICTORY_VIEW_DIRECT`'s bound).
        let u32_ = self.types.u32_;
        let sixteen = b.constant_u32(16);
        let upper = b.iadd(u32_, offset, sixteen);
        let halves = [self.load_dwords(b, base_u64, offset, 4), self.load_dwords(b, base_u64, upper, 4)];
        let i32_ = self.types.i32_;
        let bool_ = self.types.bool_;
        let word = |b: &mut Builder, k: u32| {
            let w = b.composite_extract(i32_, halves[(k / 4) as usize], k % 4);
            b.bitcast(u32_, w)
        };
        let [tag, raw2, size, w6] = [0, 2, 3, 6].map(|k| word(b, k));
        for k in [0u8, 1, 3] {
            let w = word(b, u32::from(k));
            self.store_i32(b, Reg::S(code.wrapping_add(k)), w);
        }
        let want = b.constant_u32(VIEW_TAG);
        let tagged = b.iequal(bool_, tag, want);
        let zero = b.constant_u32(0);
        let one = b.constant_u32(1);
        let most = b.constant_u32(MAX_STRIDE);
        // Typed views have a nonzero kind in bits 24..26. Image dimension
        // and UINT flags alone are not a format. Preserve TEXBUF_BIT so
        // a tagged texture's slot index never divides its texel count.
        let kinds = b.constant_u32(7 << super::typed_format::FORMAT_HIGH_SHIFT);
        let kind = b.bitwise_and(u32_, w6, kinds);
        let typed = b.inotequal(bool_, kind, zero);
        let mask = b.constant_u32(super::typed_format::STRIDE_MASK | super::texbuf::TEXBUF_BIT);
        let bytes = b.bitwise_and(u32_, w6, mask);
        let w6 = b.select(u32_, typed, bytes, w6);
        let nonzero = b.inotequal(bool_, w6, zero);
        let small = b.ule(bool_, w6, most);
        let stride = b.logical_and(bool_, nonzero, small);
        let divisor = b.select(u32_, stride, w6, one);
        let count = b.udiv(u32_, size, divisor);
        let dword2 = b.select(u32_, tagged, count, raw2);
        self.store_i32(b, Reg::S(code.wrapping_add(2)), dword2);
        Ok(())
    }
}
