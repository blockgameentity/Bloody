//! MIMG `image_sample*` / `image_gather4*`: texture sampling through Set 1's
//! combined image samplers with full RDNA2 MIMG address modifier parsing.
//!
//! RDNA2 MIMG address operand layout (matching `victory-shader`'s
//! `image_addr_dwords`):
//! 1. `[optional]` `_o` offset: 1 full 32-bit dword (never `a16`-packed).
//! 2. `[optional]` `_b` bias: 1 full 32-bit `f32` dword (never `a16`-packed).
//! 3. `[optional]` `_c` z_compare: 1 full 32-bit `f32` dword (never `a16`-packed).
//! 4. `[optional]` `_d` / `_cd` derivatives: `ddx` then `ddy`, each `grads`
//!    floats (`f16`-packed per direction if `a16` or `_g16`, padded to a dword
//!    boundary between `ddx`, `ddy`, and coordinates).
//! 5. Coordinates `(s, [t, [r/slice/face]])`: `coords` floats (`f16`-packed if
//!    `a16`).
//! 6. `[optional]` `_l` explicit LOD / `_cl` min-LOD clamp: trailing float
//!    continuously `f16`-packed with coordinates when `a16` is set.
//!
//! Output channels filtered by `dmask` are stored as 32-bit `f32` words or
//! packed `f16x2` words (`PackHalf2x16`) when `d16` is set.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::Id;
use victory_spirv::builder::{Builder, ImageOperands};
use victory_spirv::enums::StorageClass;

use super::body::unsupported;
use super::trans::Glsl;
use super::image_ext::DIM_2D;
use super::{Emitter, ImageDim, ImageOp};
use crate::Error;

/// `(coords, grads)` per GFX10 `dim & 7`:
/// 1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY, 2D_MSAA, 2D_MSAA_ARRAY.
const DIM_LAYOUT: [(usize, usize); 8] = [
    (1, 1),
    (2, 2),
    (3, 3),
    (3, 2),
    (2, 1),
    (3, 2),
    (3, 2),
    (4, 2),
];

/// SPIR-V `ImageOperands` bitmask values.
const IMG_OP_BIAS: u32 = 0x1;
const IMG_OP_LOD: u32 = 0x2;
const IMG_OP_GRAD: u32 = 0x4;

/// Parsed MIMG modifier flags for `image_sample*` / `image_gather4*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SampleMods {
    offset: bool,
    bias: bool,
    compare: bool,
    derivs: bool,
    grad16: bool,
    lod: bool,
    lod_zero: bool,
    clamp: bool,
    gather: bool,
}

fn parse_sample_mods(name: &str) -> SampleMods {
    let mut mods = SampleMods {
        gather: name.starts_with("image_gather4"),
        ..SampleMods::default()
    };
    let rest = name
        .strip_prefix("image_sample")
        .or_else(|| name.strip_prefix("image_gather4"));
    if let Some(rest) = rest {
        for token in rest.split('_') {
            match token {
                "o" => mods.offset = true,
                "b" => mods.bias = true,
                "c" => mods.compare = true,
                "d" | "cd" => mods.derivs = true,
                "g16" => mods.grad16 = true,
                "l" => mods.lod = true,
                "lz" => mods.lod_zero = true,
                "cl" => mods.clamp = true,
                _ => {}
            }
        }
    }
    mods
}

impl<'a> Emitter<'a> {
    /// MIMG: `image_sample*` / `image_gather4*`, through Set 1's combined
    /// image samplers.
    ///
    /// When `rsrc` is a scalar T# loaded from a stamped descriptor table
    /// (`s[code] == VIEW_TAG`), `s[code + 6]` holds the bound Set 1 texture
    /// slot (`1..SAMPLED_COUNT`, or `0` for the stand-in).
    pub(crate) fn image_sample(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image { dim, rsrc, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (dim, rsrc) = (*dim, *rsrc);
        if self.heap_sample().is_some() {
            // `VICTORY_DESC_HEAP`: the descriptor is the heap's, of the instruction's own
            // dimension; no tag to read, no alias to pick.
            return self.image_sample_as(b, inst, ImageDim::for_op(dim, ImageOp::Sample));
        }
        self.with_sample_alias(b, inst, rsrc, ImageDim::for_op(dim, ImageOp::Sample), |s, b, d| {
            s.image_sample_as(b, inst, d)
        })
    }

    /// [`Self::image_sample`] through the alias `img_dim`.
    fn image_sample_as(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        img_dim: ImageDim,
    ) -> Result<(), Error> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            dmask,
            dim,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err(unsupported(inst));
        };
        let mods = parse_sample_mods(inst.name());
        let (coords, grads) = DIM_LAYOUT[usize::from(*dim & 7)];
        let heap = self.heap_sample().is_some();
        let (raw_index, _, dim_ok) = if heap {
            let zero = b.constant_i32(0);
            (zero, zero, zero)
        } else {
            self.image_slot_info(b, inst, *rsrc, img_dim)
        };
        if !heap {
            self.tex_mark(b, raw_index, dim_ok);
        }

        // Walk RDNA2 MIMG address dwords in hardware order:
        // [offset] -> [bias] -> [z_compare] -> [ddx, ddy] -> [coords, lod/cl].
        let mut cursor: usize = 0;
        // A gather is four texels of one component (`gather`), not a sample.
        let gather = mods.gather && !heap && super::gather::on() && super::gather::fits(img_dim);
        let mut gather_offset = None;
        let mut gather_dref = None;

        // 1. `_o`: 1 dword packed signed 6-bit offsets (never `a16`-packed).
        //    Advance past it so `(u, v[, w])` are read from the right VGPRs.
        if mods.offset {
            if gather {
                gather_offset = self.image_addr_word(b, inst, addr, cursor);
            }
            cursor += 1;
        }

        // 2. `_b`: 1 float `bias` (never `a16`-packed).
        let bias = if mods.bias {
            let v = self.image_bias(b, inst, addr, cursor, *a16);
            cursor += 1;
            Some(v)
        } else {
            None
        };

        // 3. `_c`: 1 float `z_compare` (never `a16`-packed).
        //    Advance past `z_compare` so `(u, v[, w])` are read from the right VGPRs.
        //    Set 1's `VkSampler`s are created with `compare_enable = false`
        //    (`victory-vulkan/src/image/view.rs`), so without `VICTORY_SAMPLER_STATE`
        //    the value is skipped and the depth is returned as a plain sample. With
        //    it, the S# picks a comparison sampler and `OpImageSampleDref*` runs.
        let want_dref = mods.compare && !mods.gather && super::sampler_pick::sampler_state_on();
        // No comparison sampler: the comparison and the filter are made here (`pcf`), over a
        // gather of the footprint, for the base-level `_c` forms.
        let pcf = mods.compare
            && !mods.gather
            && !want_dref
            && !heap
            && !mods.derivs
            && !mods.lod
            && super::pcf::on()
            && super::gather::fits(img_dim)
            && matches!(*sampler, Some(Operand::Scalar { .. }));
        let dref = if want_dref {
            let v = self.image_addr_f32(b, inst, addr, cursor);
            cursor += 1;
            Some(v)
        } else {
            if mods.compare {
                if gather || pcf {
                    gather_dref = Some(self.image_addr_f32(b, inst, addr, cursor));
                }
                cursor += 1;
            }
            None
        };

        // 4. `_d` / `_cd`: explicit derivatives `(ddx, ddy)` matching `img_dim`
        //    (scalar `f32` for 1D, `vec2` for 2D, `vec3` for 3D).
        let grad = if mods.derivs {
            let grad_f16 = *a16 || mods.grad16;
            let per_dir_dwords = if grad_f16 { grads.div_ceil(2) } else { grads };
            let ddx_base = cursor;
            let ddy_base = cursor + per_dir_dwords;
            cursor += 2 * per_dir_dwords;
            let ddx = self.image_addr_for_dim(b, inst, addr, ddx_base, grads, img_dim, grad_f16);
            let ddy = self.image_addr_for_dim(b, inst, addr, ddy_base, grads, img_dim, grad_f16);
            Some((ddx, ddy))
        } else {
            None
        };

        // 5. Coordinates matching `img_dim`: `u` (1D), `(u, v)` (2D), `(u, v, w)` (3D).
        let coord_base = cursor;
        let coordinate = self.image_addr_for_dim(b, inst, addr, coord_base, coords, img_dim, *a16);
        let coordinate = if img_dim == ImageDim::TwoDArray && (*dim & 7) == super::image_ext::DIM_CUBE
        {
            let faced = self.cube_face_coords(b, coordinate);
            self.cube_layer(b, faced)
        } else if img_dim == ImageDim::TwoDArray && (*dim & 7) == DIM_2D {
            // A 2D instruction on a 2D-array view (`with_sample_alias`): its first layer.
            let x = b.composite_extract(self.types.f32_, coordinate, 0);
            let y = b.composite_extract(self.types.f32_, coordinate, 1);
            let layer = b.constant_f32(0.0);
            b.composite_construct(self.types.f32_3, &[x, y, layer])
        } else {
            coordinate
        };

        // 6. Trailing `_l` (explicit LOD) or `_lz` (LOD 0.0).
        //    `_cl` (min_lod) is trailing after coords; `shaderResourceMinLod`
        //    is not enabled on the Vulkan device so we do not emit `MinLod`.
        let explicit_lod = if mods.lod {
            Some(self.image_addr_float(b, inst, addr, coord_base, coords, *a16))
        } else if mods.lod_zero {
            Some(b.constant_f32(0.0))
        } else {
            None
        };

        // A compute program's implicit sample: the console takes the level from the quad's lanes
        // (`image_cs_grad`); explicit gradients stand in for the derivatives SPIR-V compute lacks.
        let grad = if grad.is_none()
            && !mods.lod
            && !mods.lod_zero
            && !mods.gather
            && !pcf
            && self.stage() == crate::module::Stage::Compute
            && !self.compute_derivs // the derivative group does it for real (`spv_features`); the quad gradients are the fallback
            && super::image_cs_grad::on()
        {
            self.quad_gradients(b, coordinate, img_dim, bias)
        } else {
            grad
        };

        let pick = if heap { None } else { self.sampler_index(b, inst, *sampler, dref.is_some()) };
        // Heap form under `VICTORY_SAMPLER_STATE`: this access's sampler is a sampler heap slot.
        let hslot = if self.heap_sampler_state() { self.heap_sampler_slot(b, inst, *sampler) } else { None };
        self.heap_leftover_sampler = if heap { None } else { hslot };
        let dref = dref.filter(|_| pick.is_some());
        // A comparison sampler may only read a depth image: anything else
        // (the stand-in, a colour format) takes the plain sampler and a
        // comparison made here.
        let guard = match dref {
            Some(_) => self.dref_guard(b, inst, *rsrc, *sampler),
            None => None,
        };
        if pcf && let (Some(dref), Some(sampler)) = (gather_dref, *sampler) {
            let func = self.gather_compare_func(b, inst, Some(sampler));
            let point = self.sampler_is_point(b, inst, sampler);
            self.pending_gather =
                Some(super::gather::Gather { component: 0, offset: None, compare: Some((dref, func)), level: None, pcf: point });
        }
        if gather {
            let compare = match gather_dref {
                Some(dref) => Some((dref, self.gather_compare_func(b, inst, *sampler))),
                None => None,
            };
            let component = super::gather::component(*dmask);
            // `_l` (not `_lz`): the named level (`gather_level`).
            let level = if mods.lod && super::gather_level::on() { explicit_lod } else { None };
            self.pending_gather = Some(super::gather::Gather { component, offset: gather_offset, compare, level, pcf: None });
        }
        let zero_i = b.constant_i32(0);
        let texel = if heap {
            let sampled = self.heap_sampled(b, img_dim, hslot)?;
            self.emit_sample_with(b, sampled, coordinate, grad, explicit_lod, bias)
        } else if img_dim == ImageDim::TwoD && dref.is_none() {
            let index = b.select(self.types.i32_, dim_ok, raw_index, zero_i);
            self.emit_sample_call(b, index, img_dim, coordinate, grad, explicit_lod, bias, pick, dref, guard)
        } else {
            // 1D/3D descriptors must never sample the 2D StandIn (slot 0) or a
            // mismatched-dimension view (`VUID-vkCmdDispatch-viewType-07752`).
            let nonzero = b.inotequal(self.types.bool_, raw_index, zero_i);
            let can_access = b.logical_and(self.types.bool_, nonzero, dim_ok);
            let zero_f = b.constant_f32(0.0);
            let zero_v4 = b.constant_composite(self.types.f32_4, &[zero_f, zero_f, zero_f, zero_f]);
            let texel_var = self.new_variable(b, self.types.f32_4);
            b.store(texel_var, zero_v4);
            let then_lbl = b.reserve_label().label;
            let merge_lbl = b.reserve_label().label;
            let (then_at, merge_at) = (b.at(then_lbl), b.at(merge_lbl));
            b.selection_merge(merge_at, 0);
            b.branch_conditional(can_access, then_at, merge_at);

            b.label(then_lbl);
            self.block = then_lbl;
            let sampled_texel =
                self.emit_sample_call(b, raw_index, img_dim, coordinate, grad, explicit_lod, bias, pick, dref, guard);
            b.store(texel_var, sampled_texel);
            b.branch(merge_at);

            b.label(merge_lbl);
            self.block = merge_lbl;
            b.load(self.types.f32_4, texel_var)
        };

        self.heap_leftover_sampler = None;
        self.pending_gather = None;

        // `dmask` picks the components, and they land in consecutive registers
        // from `data` (packed 2x `f16` per register when `d16` is set). A
        // gather returns four texels of the one component `dmask` names.
        let dmask = if mods.gather || *dmask == 0 {
            0xF
        } else {
            *dmask
        };
        let mut channels = Vec::with_capacity(4);
        for k in 0..4u8 {
            if (dmask >> k) & 1 != 0 {
                channels.push(b.composite_extract(self.types.f32_, texel, u32::from(k)));
            }
        }
        let mut to = 0u8;
        if *d16 {
            let zero_f = b.constant_f32(0.0);
            for pair in channels.chunks(2) {
                let c0 = pair[0];
                let c1 = pair.get(1).copied().unwrap_or(zero_f);
                let vec2 = b.composite_construct(self.types.f32_2, &[c0, c1]);
                let packed = self.glsl(b, self.types.u32_, Glsl::PackHalf2x16, &[vec2]);
                let bits = b.bitcast(self.types.i32_, packed);
                self.store_i32(b, Reg::V(reg.wrapping_add(to)), bits);
                to += 1;
            }
        } else {
            for ch in channels {
                let bits = b.bitcast(self.types.i32_, ch);
                self.store_i32(b, Reg::V(reg.wrapping_add(to)), bits);
                to += 1;
            }
        }
        if *tfe || *lwe {
            let zero = b.constant_i32(0);
            self.store_i32(b, Reg::V(reg.wrapping_add(to)), zero);
        }
        Ok(())
    }

    /// Loads the Set 1 `OpTypeSampledImage` at `index` and emits the SPIR-V
    /// sample op (`ExplicitLod` in non-pixel stages or when `grad`/`lod` is set).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_sample_call(
        &mut self,
        b: &mut Builder,
        index: Id,
        img_dim: ImageDim,
        coordinate: Id,
        grad: Option<(Id, Id)>,
        explicit_lod: Option<Id>,
        bias: Option<Id>,
        pick: Option<Id>,
        dref: Option<Id>,
        guard: Option<super::sampler_pick::DrefGuard>,
    ) -> Id {
        if let (Some(dref), Some(guard)) = (dref, guard) {
            let args = (index, img_dim, coordinate, grad, explicit_lod, bias);
            return self.dref_guarded(b, args, pick, dref, guard);
        }
        let binding = self.types.sampled_binding(img_dim, false);
        let ptr = b.pointer(StorageClass::UniformConstant, binding.sampled);
        let at = b.access_chain(ptr, binding.block, &[index]);
        let sampled = b.load(binding.sampled, at);
        let sampled = if let Some(slot) = self.heap_leftover_sampler {
            self.heap_with_sampler(b, binding.image, binding.sampled, sampled, slot)
        } else {
            sampled
        };
        // `VICTORY_SAMPLER_STATE`: the S#'s sampler in place of the combined one.
        let sampled = match pick {
            Some(si) => self.with_sampler(b, binding.image, binding.sampled, sampled, si),
            None => sampled,
        };
        if let Some(g) = self.pending_gather.take() {
            return self.gather_with(b, binding.image, sampled, img_dim, coordinate, g);
        }
        if let Some(dref) = dref {
            return self.sample_dref(b, sampled, coordinate, dref, grad, explicit_lod, bias);
        }
        self.emit_sample_with(b, sampled, coordinate, grad, explicit_lod, bias)
    }

    /// The sample op of an already loaded `sampled` image (Set 1 or the heap's).
    fn emit_sample_with(
        &mut self,
        b: &mut Builder,
        sampled: Id,
        coordinate: Id,
        grad: Option<(Id, Id)>,
        explicit_lod: Option<Id>,
        bias: Option<Id>,
    ) -> Id {
        if let Some((ddx, ddy)) = grad {
            b.image_sample_explicit_lod(
                self.types.f32_4,
                sampled,
                coordinate,
                ImageOperands::Some(IMG_OP_GRAD, &[ddx, ddy]),
            )
        } else if let Some(lod) = explicit_lod {
            b.image_sample_explicit_lod(
                self.types.f32_4,
                sampled,
                coordinate,
                ImageOperands::Some(IMG_OP_LOD, &[lod]),
            )
        } else if self.stage() == crate::module::Stage::Pixel || self.compute_derivs {
            if let Some(bias_val) = bias {
                b.image_sample_implicit_lod(
                    self.types.f32_4,
                    sampled,
                    coordinate,
                    ImageOperands::Some(IMG_OP_BIAS, &[bias_val]),
                )
            } else {
                b.image_sample_implicit_lod(
                    self.types.f32_4,
                    sampled,
                    coordinate,
                    ImageOperands::None,
                )
            }
        } else {
            let lod = b.constant_f32(0.0);
            b.image_sample_explicit_lod(
                self.types.f32_4,
                sampled,
                coordinate,
                ImageOperands::Some(IMG_OP_LOD, &[lod]),
            )
        }
    }

    /// Reads the `dword_idx`-th raw `i32` word from an MIMG `addr` list
    /// (supporting both contiguous register ranges and NSA operand lists).
    pub(super) fn image_addr_word(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        dword_idx: usize,
    ) -> Option<Id> {
        if addr.len() > 1 {
            addr.get(dword_idx).map(|&op| self.bits_of(b, inst, op))
        } else {
            match addr.first() {
                Some(&Operand::Vector { reg, dwords }) if dword_idx < usize::from(dwords) => {
                    Some(self.bits_of(
                        b,
                        inst,
                        Operand::Vector {
                            reg: reg.wrapping_add(dword_idx as u8),
                            dwords: 1,
                        },
                    ))
                }
                _ => None,
            }
        }
    }

    /// Reads one 32-bit `f32` operand at `dword_idx`, defaulting to `0.0`.
    pub(super) fn image_addr_f32(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        dword_idx: usize,
    ) -> Id {
        match self.image_addr_word(b, inst, addr, dword_idx) {
            Some(word) => b.bitcast(self.types.f32_, word),
            None => b.constant_f32(0.0),
        }
    }

    /// Reads the `elem`-th float starting at `base_dword`, unpacking `f16`
    /// pairs via `UnpackHalf2x16` when `packed_f16` is set.
    fn image_addr_float(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        base_dword: usize,
        elem: usize,
        packed_f16: bool,
    ) -> Id {
        if !packed_f16 {
            return self.image_addr_f32(b, inst, addr, base_dword + elem);
        }
        let Some(word) = self.image_addr_word(b, inst, addr, base_dword + elem / 2) else {
            return b.constant_f32(0.0);
        };
        let uword = b.bitcast(self.types.u32_, word);
        let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[uword]);
        b.composite_extract(self.types.f32_, pair, (elem % 2) as u32)
    }

    /// Reads coordinates or derivatives shaped for `img_dim`: scalar `f32` (1D),
    /// `vec2<f32>` (2D), or `vec3<f32>` (3D).
    pub(super) fn image_addr_for_dim(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        base_dword: usize,
        count: usize,
        img_dim: ImageDim,
        packed_f16: bool,
    ) -> Id {
        match img_dim {
            ImageDim::OneDArray if count >= 2 => {
                self.image_addr_vec2(b, inst, addr, base_dword, 2, packed_f16)
            }
            ImageDim::OneDArray | ImageDim::OneD => {
                self.image_addr_float(b, inst, addr, base_dword, 0, packed_f16)
            }
            ImageDim::TwoDArray if count >= 3 => {
                self.image_addr_vec3(b, inst, addr, base_dword, packed_f16)
            }
            ImageDim::TwoD | ImageDim::TwoDArray | ImageDim::Ms | ImageDim::MsArray => {
                self.image_addr_vec2(b, inst, addr, base_dword, count, packed_f16)
            }
            ImageDim::ThreeD => self.image_addr_vec3(b, inst, addr, base_dword, packed_f16),
        }
    }

    /// Reads a 2D `f32_2` pair `(x, y)` starting at `base_dword`, using a
    /// single `UnpackHalf2x16` when `packed_f16 && count >= 2`.
    fn image_addr_vec2(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        base_dword: usize,
        count: usize,
        packed_f16: bool,
    ) -> Id {
        if packed_f16 && count >= 2 {
            return match self.image_addr_word(b, inst, addr, base_dword) {
                Some(word) => {
                    let uword = b.bitcast(self.types.u32_, word);
                    self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[uword])
                }
                None => {
                    let zero = b.constant_f32(0.0);
                    b.composite_construct(self.types.f32_2, &[zero, zero])
                }
            };
        }
        let x = self.image_addr_float(b, inst, addr, base_dword, 0, packed_f16);
        let y = if count >= 2 {
            self.image_addr_float(b, inst, addr, base_dword, 1, packed_f16)
        } else {
            b.constant_f32(0.0)
        };
        b.composite_construct(self.types.f32_2, &[x, y])
    }

    /// Reads a 3D `f32_3` triple `(x, y, z)` starting at `base_dword`, unpacking
    /// `(x, y)` from `base_dword` and `z` from `base_dword + 1` when `packed_f16`.
    fn image_addr_vec3(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        base_dword: usize,
        packed_f16: bool,
    ) -> Id {
        let (x, y) = if packed_f16 {
            match self.image_addr_word(b, inst, addr, base_dword) {
                Some(word) => {
                    let uword = b.bitcast(self.types.u32_, word);
                    let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[uword]);
                    (
                        b.composite_extract(self.types.f32_, pair, 0),
                        b.composite_extract(self.types.f32_, pair, 1),
                    )
                }
                None => {
                    let zero = b.constant_f32(0.0);
                    (zero, zero)
                }
            }
        } else {
            (
                self.image_addr_f32(b, inst, addr, base_dword),
                self.image_addr_f32(b, inst, addr, base_dword + 1),
            )
        };
        let z = self.image_addr_float(b, inst, addr, base_dword, 2, packed_f16);
        b.composite_construct(self.types.f32_3, &[x, y, z])
    }
}
