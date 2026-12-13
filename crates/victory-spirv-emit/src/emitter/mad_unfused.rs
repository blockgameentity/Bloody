//! RDNA's `v_mad_f32`, `v_madak_f32`, `v_madmk_f32` and `v_mad_legacy_f32` are not fused
//! (`VICTORY_MAD_UNFUSED`, on unless `0`).
//!
//! Console semantics: `v_fma_f32` / `v_fmac_f32` / `v_fmaak_f32` / `v_fmamk_f32` multiply and add with
//! one rounding; the `v_mad_*` family rounds the product on its own and then adds (the project's own
//! reference says so: `victory_isa_ref::Op::VMadF32` is `x * y + z` in two roundings, `VFmaF32` is
//! `mul_add`). `v_mac_f32` was already emitted that way; the other MADs were emitted as
//! `GLSL.std.450 Fma`, one rounding, so they differed by up to an ulp wherever the product is not exact.
//! That is not a harmless last bit: a vertex position made by `v_mad` in one pass and by `v_mul` +
//! `v_add` in another (a depth prepass and the G-buffer pass, which the title draws with
//! `DepthFunc = EQUAL`) must come out bit-identical, or the surface z-fights with itself.
//!
//! The finding is vodka's (skuza-oss/vodka, GPL-3.0): CHANGELOG.md, the release table's "Release Polish" row ("`DepthFunc =
//! EQUAL` Z-fighting black spots on character skin/clothing below the neck ... keeping RDNA2 unfused
//! `v_mad_*` / `v_mac_*` as separate `fmul + fadd`") and `crates/larp-shader/src/emit/lower.rs`, the
//! `v_mad_f32 | v_madak_f32 | v_madmk_f32 | v_mad_legacy_f32` arm. `fmul` and `fadd` are decorated
//! `NoContraction` by the builder (`victory-spirv/src/builder/arith.rs`), so no driver fuses them.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

/// `VICTORY_MAD_UNFUSED` (on unless `0`).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_MAD_UNFUSED").is_none_or(|v| v != "0")
}

/// Whether `name` is a MAD of the unfused family.
pub(crate) fn is_unfused_mad(name: &str) -> bool {
    matches!(name, "v_mad_f32" | "v_madak_f32" | "v_madmk_f32") && enabled()
}

impl Emitter<'_> {
    /// `a * c + d` with the product rounded on its own.
    pub(crate) fn mad_separate(&mut self, b: &mut Builder, a: Id, c: Id, d: Id) -> Id {
        let f32_ = self.types.f32_;
        let product = b.fmul(f32_, a, c);
        b.fadd(f32_, product, d)
    }
}
