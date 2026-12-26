//! `VICTORY_HW_PCF` (default on, `=0` off): the base-level shadow lookups (`image_sample_c_lz`) of a
//! program that makes many of them, under `VICTORY_SAMPLER_STATE`: one software filter per site, not one
//! per image alias, beside the hardware's own comparison.
//!
//! Such a lookup has two things to find out at run time: whether the view is a 2D array or a plain
//! 2D image (`image_ext::with_sample_alias`), and whether its image is a depth one, which alone a
//! comparison sampler may read (`DEPTH_IMAGE_BIT`; `sampler_pick::DrefGuard`). The general path
//! nests the second question in both arms of the first, so each site holds two hardware lookups and
//! two whole software filters (gather, size query, weights, four compares, blend). `pcf_share`
//! merges the filters only without comparison samplers. Here the depth question comes first and the
//! whole software filter is in its own arm, cold for a depth view:
//!
//! ```text
//! if (depth) { array ? OpImageSampleDref : OpImageSampleDref }   // hardware
//! else {
//!     if (array) { gather, size }                                 // the array alias
//!     if (plain) { gather, size }                                 // the 2D alias
//!     weights, four compares, blend                               // once
//! }
//! ```
//!
//! Nothing of the filter runs or is live on the hardware path. The results are those of the general
//! path: the same samplers, the same arithmetic (`pcf`), 0 for a view that is neither alias
//! (`tests_sampler_state.rs` runs both and compares the bits).
//!
//! **Not an outlined function.** A finished compute module is call-free (`call_free`: every
//! `DontInline` becomes `Inline`, because one real call puts the NVIDIA driver's whole program in a
//! mode that keeps the active mask in local memory), so a helper would be copied back into each site.
//!
//! **What `=1` meant until 2026-12-24** (opt-in then): the software filter of a view that is not a depth
//! one became *one filtered depth and one compare*. That is no percentage-closer filter (a hard, displaced
//! edge), and an `R16_UNORM` view of a `D16_UNORM` image, as the title's sun shadow maps have, is not
//! flagged by the host. That form is gone; depth views always took the hardware comparison, and still do.
//!
//! **[`MIN_SITES`]**: on an RTX 4090 (synthetic fixture, 16,200 groups) the 34 sites of the shadow mask
//! `b2c93c42` ran 4-6 % faster and the 18 of `0c9f3d9e` 0-3 %, but the two gathers `30c0886e` and `390928c0`,
//! 6 sites each, 2-3 % slower. (Measured on the earlier shape, whose gathers ran ahead of the depth branch.)
//!
//! `VICTORY_PCF_SHARED_TAIL=0` turns this off too. Both translation-keyed.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Inst;
use victory_spirv::Id;
use victory_spirv::builder::{Block, Builder, ImageOperands};
use victory_spirv::enums::StorageClass;

use super::image_ext::DIM_2D;
use super::image_sample::{SampleLod, parse_sample_mods};
use super::{Emitter, ImageDim};
use crate::Error;

/// GFX10 `dim` of a 2D-array image instruction.
const DIM_2D_ARRAY: u8 = 5;

/// `VICTORY_HW_PCF=0`: the general path for every lookup. On by default.
fn on() -> bool {
    super::switch::default_on("VICTORY_HW_PCF")
}

/// The fewest base-level lookups a program must hold.
const MIN_SITES: usize = 8;

/// Whether `inst` is a comparison sample of level 0 with nothing else: what has a gathered footprint.
fn is_base_level(inst: &Inst) -> bool {
    if !matches!(inst.fields, Fields::Image { .. }) || !inst.name().starts_with("image_sample") {
        return false;
    }
    let m = parse_sample_mods(inst.name());
    m.compare && m.lod_zero && !(m.gather || m.derivs || m.lod || m.offset || m.bias || m.clamp)
}

/// What the software filter reads of an image: the four texels and the base level's width and height.
#[derive(Clone, Copy)]
struct Footprint {
    texels: Id,
    size: [Id; 2],
}

/// The inputs of one lookup, made ahead of its branches.
struct Lookup {
    index: Id,
    /// `(alias, whether the view is it, its coordinate)`.
    aliases: Vec<(ImageDim, Id, Id)>,
    /// The comparison and the plain sampler.
    compare: Id,
    plain: Id,
}

impl Emitter<'_> {
    /// Emits `inst` as a shared-filter shadow lookup and answers `true`, or `false` when it is not one: a 2D or
    /// 2D-array `image_sample_c_lz` with no offset, through a sampler in SGPRs, in a program with enough of them.
    pub(super) fn dref_shared(&mut self, b: &mut Builder, inst: &Inst, dim: ImageDim) -> Result<bool, Error> {
        let Fields::Image { data: Operand::Vector { .. }, addr, rsrc, sampler: Some(sampler), dim: raw_dim, a16, .. } = &inst.fields else {
            return Ok(false);
        };
        let plain_2d = (*raw_dim & 7) == DIM_2D && dim == ImageDim::TwoD && super::image_ext::array_as_2d();
        if !is_base_level(inst)
            || !(plain_2d || dim == ImageDim::TwoDArray)
            || !on()
            || !super::pcf_share::on()
            || !super::pcf::on()
            || !super::sampler_pick::sampler_state_on()
            || !self.many_dref_sites()
        {
            return Ok(false);
        }
        let Operand::Scalar { code: 0..100, .. } = *sampler else { return Ok(false) };
        // The compare variant first: its S#s are handed to the host in the general path's order.
        let Some(compare) = self.sampler_index(b, inst, Some(*sampler), true) else { return Ok(false) };
        let Some(guard) = self.dref_guard(b, inst, *rsrc, Some(*sampler)) else { return Ok(false) };
        let Some(point) = self.sampler_is_point(b, inst, *sampler) else { return Ok(false) };

        let (bool_, f32_, f4) = (self.types.bool_, self.types.f32_, self.types.f32_4);
        let dref = self.image_addr_f32(b, inst, addr, 0);
        let array_at = self.sample_coordinate(b, inst, addr, 1, ImageDim::TwoDArray, *raw_dim, *a16);
        let plain_at = self.sample_coordinate(b, inst, addr, 1, ImageDim::TwoD, *raw_dim, *a16);

        // Which alias the view is, if any (slot 0 is the stand-in, never read here).
        let (index, _, is_array) = self.image_slot_info(b, inst, *rsrc, ImageDim::TwoDArray);
        let (_, _, is_plain) = self.image_slot_info(b, inst, *rsrc, ImageDim::TwoD);
        let zero_i = b.constant_i32(0);
        let bound = b.inotequal(bool_, index, zero_i);
        let is_array = b.logical_and(bool_, bound, is_array);
        let is_plain = b.logical_and(bool_, bound, is_plain);
        let any = b.logical_or(bool_, is_array, is_plain);
        self.tex_mark(b, index, any);
        // `VICTORY_SAMPLED_ARRAYS`: a plain view is an array view too, and a 2D instruction's coordinates
        // for the two are the same.
        let (twin, twin_at) = self.sampled_alias(b, ImageDim::TwoD, plain_at, false);
        let aliases = if plain_2d && twin == ImageDim::TwoDArray {
            vec![(twin, any, array_at)]
        } else {
            vec![(ImageDim::TwoDArray, is_array, array_at), (twin, is_plain, twin_at)]
        };
        let look = Lookup {
            index,
            aliases,
            compare,
            plain: guard.plain,
        };

        let hardware = b.logical_and(bool_, guard.depth, any);
        let zero_f = b.constant_f32(0.0);
        let (hw, sw, merge) = (self.fresh(b), self.fresh(b), self.fresh(b));
        b.selection_merge(merge, 0);
        b.branch_conditional(hardware, hw, sw);
        self.enter(b, hw);
        let compared = self.hardware_compare(b, &look, dref);
        let hw_end = Self::here(b);
        b.branch(merge);

        self.enter(b, sw);
        let nothing = b.constant_composite(f4, &[zero_f, zero_f, zero_f, zero_f]);
        let mut found = Footprint { texels: nothing, size: [zero_i, zero_i] };
        for alias in 0..look.aliases.len() {
            found = self.gather_when(b, &look, alias, found);
        }
        // Both aliases of a 2D or 2D-array instruction read u and v from the same address words; a cube's
        // array alias has its face coordinates moved (`sample_coordinate`).
        let same_uv = matches!(*raw_dim & 7, DIM_2D | DIM_2D_ARRAY);
        let weights = [0u32, 1].map(|c| {
            let extent = found.size[c as usize];
            let at = |b: &mut Builder| {
                let array = b.composite_extract(f32_, array_at, c);
                if same_uv {
                    return array;
                }
                let plain = b.composite_extract(f32_, plain_at, c);
                b.select(f32_, is_array, array, plain)
            };
            self.pcf_weight(b, extent, at, point)
        });
        let passes = self.gather_compared(b, found.texels, Some((dref, guard.func)));
        let r = self.pcf_lerp_value(b, passes, weights);
        // A view that is neither alias reads 0, whatever the comparison says of depth 0.
        let r = b.select(f32_, any, r, zero_f);
        let filtered = b.composite_construct(f4, &[r, r, r, r]);
        let sw_end = Self::here(b);
        b.branch(merge);

        self.enter(b, merge);
        let texel = b.phi(f4, &[(compared, hw_end), (filtered, sw_end)]);
        self.store_sample_result(b, inst, texel)?;
        Ok(true)
    }

    /// Whether the program holds [`MIN_SITES`] base-level comparison samples.
    fn many_dref_sites(&mut self) -> bool {
        let blocks = &self.ir.blocks;
        let count = || blocks.iter().flat_map(|b| &b.insts).filter(|i| is_base_level(i)).take(MIN_SITES).count();
        *self.dref_sites.get_or_insert_with(count) >= MIN_SITES
    }

    /// `before`, or the footprint in alias `alias` where the view is it.
    fn gather_when(&mut self, b: &mut Builder, look: &Lookup, alias: usize, before: Footprint) -> Footprint {
        let (dim, when, at) = look.aliases[alias];
        let (i32_, f4) = (self.types.i32_, self.types.f32_4);
        let head = Self::here(b);
        let (then, merge) = (self.fresh(b), self.fresh(b));
        b.selection_merge(merge, 0);
        b.branch_conditional(when, then, merge);
        self.enter(b, then);
        let binding = self.types.sampled_binding(dim, false);
        let ptr = b.pointer(StorageClass::UniformConstant, binding.sampled);
        let slot = b.access_chain(ptr, binding.block, &[look.index]);
        let sampled = b.load(binding.sampled, slot);
        let sampled = self.with_sampler(b, binding.image, binding.sampled, sampled, look.plain);
        let red = b.constant_u32(0);
        let texels = b.image_gather(f4, sampled, at, red, ImageOperands::None);
        let size = self.pcf_size(b, binding.image, sampled, dim);
        let size = [0u32, 1].map(|c| b.composite_extract(i32_, size, c));
        let end = Self::here(b);
        b.branch(merge);
        self.enter(b, merge);
        Footprint {
            texels: b.phi(f4, &[(before.texels, head), (texels, end)]),
            size: [0, 1].map(|c| b.phi(i32_, &[(before.size[c], head), (size[c], end)])),
        }
    }

    /// The comparison sampler's own filtered comparison, through the alias the view is.
    fn hardware_compare(&mut self, b: &mut Builder, look: &Lookup, dref: Id) -> Id {
        let level = b.constant_f32(0.0);
        let lod = SampleLod::at(level);
        if let &[(dim, _, at)] = look.aliases.as_slice() {
            return self.emit_sample_call(b, look.index, dim, at, lod, Some(look.compare), Some(dref), None);
        }
        let blocks = [self.fresh(b), self.fresh(b)];
        let merge = self.fresh(b);
        b.selection_merge(merge, 0);
        b.branch_conditional(look.aliases[0].1, blocks[0], blocks[1]);
        let arms = [0, 1].map(|k| {
            let (dim, _, at) = look.aliases[k];
            self.enter(b, blocks[k]);
            let r = self.emit_sample_call(b, look.index, dim, at, lod, Some(look.compare), Some(dref), None);
            let end = Self::here(b);
            b.branch(merge);
            (r, end)
        });
        self.enter(b, merge);
        b.phi(self.types.f32_4, &arms)
    }

    fn fresh(&self, b: &mut Builder) -> Block {
        let label = b.reserve_label().label;
        b.at(label)
    }

    fn enter(&mut self, b: &mut Builder, at: Block) {
        b.label(at.label);
        self.block = at.label;
    }

    fn here(b: &mut Builder) -> Block {
        let label = b.current_label().expect("an open block");
        b.at(label)
    }
}
