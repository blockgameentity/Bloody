//! `VICTORY_MESH_CULL`: a mesh program's clip-space position that is not a number is exported as
//! NaN in all four components, so every primitive using that vertex is dropped.
//!
//! The console's primitive assembler discards a primitive with a NaN/Inf vertex position (the
//! title's `VS_TiledLighting` kills a tile with `v_mov_b32 v, -1` and relies on exactly that:
//! vodka's `tiled_light_rect.hlsli` header). Vulkan leaves the rasterisation of such a primitive
//! undefined, and a driver is free to clip it into a sliver or a fan that reaches the screen
//! edge (the skinned-mesh wedges). Dropping it ourselves is what the console does and costs
//! 4 `FAbs`, 4 compares, 3 ands and 4 selects per exported vertex.
//!
//! - unset / `1` / `finite`: a position with a non-finite component is exported as NaN (default);
//! - `w`: also `|w| < EPS` (a vertex on the eye plane, or the `(0, 0, 0, 0)` of an unwritten
//!   output slot: a fan converging on the screen centre). Not the console's rule (its clipper
//!   cuts such a triangle at the near plane), so opt-in;
//! - `0`: off (the position is exported as the title computed it).
//!
//! Part of the shader cache key. The diagnostic `VICTORY_MESH_PROBE=wcull*` implies its own,
//! larger test; this one then does not run twice.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::mesh_probe::EPS;
use super::trans::Glsl;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cull {
    Off,
    NonFinite,
    NonFiniteAndW,
}

pub fn parse(v: Option<&str>) -> Cull {
    match v {
        Some("0" | "off") => Cull::Off,
        Some("w") => Cull::NonFiniteAndW,
        _ => Cull::NonFinite,
    }
}

pub fn mode() -> Cull {
    parse(std::env::var("VICTORY_MESH_CULL").ok().as_deref())
}

impl Emitter<'_> {
    /// `value` (the `vec4` of `parts`) with every component NaN when the position is not a
    /// finite number (and, under `w`, when `|w|` is below [`EPS`]); `value` when culling is off.
    pub(super) fn mesh_cull_position(&mut self, b: &mut Builder, value: Id, parts: &[Id]) -> Id {
        let mode = mode();
        if mode == Cull::Off || parts.len() != 4 {
            return value;
        }
        let bool_ = self.types.bool_;
        let f32_ = self.types.f32_;
        let inf = b.constant_f32(f32::INFINITY);
        // |c| < +inf is false for NaN as well (ordered compare).
        let mut finite = b.constant_bool(true);
        let mut aw = None;
        for (k, &c) in parts.iter().enumerate() {
            let a = self.glsl(b, f32_, Glsl::FAbs, &[c]);
            if k == 3 {
                aw = Some(a);
            }
            let ok = b.ford_less_than(bool_, a, inf);
            finite = b.logical_and(bool_, finite, ok);
        }
        let mut cull = b.logical_not(bool_, finite);
        if let (Cull::NonFiniteAndW, Some(aw)) = (mode, aw) {
            let eps = b.constant_f32(EPS);
            let small = b.ford_less_than(bool_, aw, eps);
            cull = b.logical_or(bool_, cull, small);
        }
        let nan = b.constant_f32(f32::NAN);
        let out: Vec<Id> = parts.iter().map(|&c| b.select(f32_, cull, nan, c)).collect();
        b.composite_construct(self.types.f32_4, &out)
    }
}
