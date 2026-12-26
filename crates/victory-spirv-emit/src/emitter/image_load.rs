//! MIMG `image_load*`: integer-coordinate texel fetch (`OpImageFetch`) from
//! Set 1's combined image samplers.
//!
//! Unlike `image_sample*` (normalized `f32` UVs), `image_load*` passes integer
//! pixel coordinates (32-bit or `a16` packed 16-bit) and an optional integer
//! mip level (`image_load_mip*`). Extracting the underlying `OpTypeImage` via
//! `OpImage` and emitting `OpImageFetch` avoids bitcasting integer pixel
//! coordinates into denormalized `f32` UVs (~0.0).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::{Builder, ImageOperands};
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::memory_guard::VIEW_TAG;
use super::{Emitter, IMAGE_DIM_MASK, ImageDim, ImageOp, SAMPLED_COUNT, UINT_IMAGE_BIT, unsupported};
use crate::Error;

/// Number of spatial/array coordinate components before an optional mip level,
/// indexed by GFX10 `dim & 7` (1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY, 2D_MSAA,
/// 2D_MSAA_ARRAY).
const DIM_COORDS: [usize; 8] = [1, 2, 3, 3, 2, 3, 3, 4];

impl<'a> Emitter<'a> {
    /// Resolves `(slot_index, is_uint, dim_matches)` from a descriptor resource
    /// operand for `img_dim`.
    ///
    /// When `rsrc` is a stamped descriptor table slot (`s[code] == VIEW_TAG`),
    /// `s[code + 6]` carries the Set 1 / Set 2 slot in bits `0..18`, the 2-bit
    /// image dimension tag (`IMAGE_DIM_*`) in bits `29..=30`, and
    /// [`UINT_IMAGE_BIT`] in bit 31 when the bound `VkImageView` has an
    /// unsigned integer format (`*_UINT`).
    pub(super) fn image_slot_info(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        rsrc: Operand,
        img_dim: ImageDim,
    ) -> (Id, Id, Id) {
        let raw_tag = self.bits_of(b, inst, rsrc);
        let zero = b.constant_i32(0);
        let mask = b.constant_i32(SAMPLED_COUNT as i32 - 1);
        let uint_bit = b.constant_i32(UINT_IMAGE_BIT as i32);
        let dim_mask = b.constant_i32(IMAGE_DIM_MASK as i32);
        let expected_dim = b.constant_i32(img_dim.encoded_bits() as i32);
        let raw_slot = match rsrc {
            Operand::Scalar { code, .. } if code < 100 => {
                let slot_word = self.bits_of(
                    b,
                    inst,
                    Operand::Scalar {
                        code: code.wrapping_add(6),
                        dwords: 1,
                    },
                );
                let magic = b.constant_i32(VIEW_TAG as i32);
                let is_table = b.iequal(self.types.bool_, raw_tag, magic);
                b.select(self.types.i32_, is_table, slot_word, zero)
            }
            _ => raw_tag,
        };
        let index = b.bitwise_and(self.types.i32_, raw_slot, mask);
        let nonzero = b.inotequal(self.types.bool_, index, zero);
        let flagged = b.bitwise_and(self.types.i32_, raw_slot, uint_bit);
        let has_flag = b.inotequal(self.types.bool_, flagged, zero);
        let is_uint = b.logical_and(self.types.bool_, nonzero, has_flag);
        let slot_dim = b.bitwise_and(self.types.i32_, raw_slot, dim_mask);
        let dim_matches = b.iequal(self.types.bool_, slot_dim, expected_dim);
        (index, is_uint, dim_matches)
    }

    /// Loads the Set 1 float `OpTypeImage` handle at `index` for `img_dim`.
    fn sampled_image_at(&mut self, b: &mut Builder, index: Id, img_dim: ImageDim) -> Id {
        let binding = self.types.sampled_binding(img_dim, false);
        let ptr = b.pointer(StorageClass::UniformConstant, binding.sampled);
        let at = b.access_chain(ptr, binding.block, &[index]);
        let sampled = b.load(binding.sampled, at);
        b.image_from_sampled(binding.image, sampled)
    }

    /// Emits `OpImageQuerySizeLod` + `OpImageQueryLevels` for
    /// `image_get_resinfo`, returning `(width, height, depth, mip_count)`
    /// filtered by `dmask` for 1D, 2D, and 3D images.
    pub(crate) fn image_get_resinfo(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image { dim, rsrc, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (dim, rsrc) = (*dim, *rsrc);
        self.with_image_alias(b, inst, rsrc, ImageDim::for_op(dim, ImageOp::Query), |s, b, d, slot| {
            s.image_get_resinfo_as(b, inst, d, slot)
        })
    }

    fn image_get_resinfo_as(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        img_dim: ImageDim,
        slot: Option<super::image_ext::CheckedSlot>,
    ) -> Result<(), Error> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            dim: _,
            a16,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err(unsupported(inst));
        };
        let lod = if img_dim.is_ms() {
            b.constant_i32(0)
        } else {
            self.image_addr_i32(b, inst, addr, 0, *a16)
        };
        let dmask = if *dmask == 0 { 0xF } else { *dmask };
        let want_levels = (dmask & 0x8) != 0;
        let parts = if let Some(slot) = slot {
            self.query_image_shape(b, slot.index, img_dim, lod, want_levels)
        } else {
            let (raw_index, _, dim_ok) = self.image_slot_info(b, inst, *rsrc, img_dim);
            self.query_shape(b, raw_index, dim_ok, img_dim, lod, want_levels)
        };
        let mut to = 0u8;
        for (k, &part) in parts.iter().enumerate() {
            if (dmask >> k) & 1 == 0 {
                continue;
            }
            let bits = b.bitcast(self.types.i32_, part);
            self.store_i32(b, Reg::V(reg.wrapping_add(to)), bits);
            to += 1;
        }
        Ok(())
    }

    /// Emits `OpImageQuerySize*` + optional `OpImageQueryLevels` for a
    /// verified non-2D `img_dim` image handle at `index`.
    fn query_image_shape(
        &mut self,
        b: &mut Builder,
        index: Id,
        img_dim: ImageDim,
        lod: Id,
        want_levels: bool,
    ) -> [Id; 4] {
        if !self.image_query_cap {
            self.image_query_cap = true;
            b.capability(victory_spirv::ops::Capability::ImageQuery);
        }
        let u32_ = self.types.u32_;
        let one = b.constant_u32(1);
        let image = self.sampled_image_at(b, index, img_dim);
        let (width, height, depth) = match img_dim {
            ImageDim::OneD => (b.image_query_size_lod(u32_, image, lod), one, one),
            ImageDim::OneDArray => {
                let u32_2 = b.vector(u32_, 2);
                let size = b.image_query_size_lod(u32_2, image, lod);
                (
                    b.composite_extract(u32_, size, 0),
                    one,
                    b.composite_extract(u32_, size, 1),
                )
            }
            ImageDim::Ms => {
                let u32_2 = b.vector(u32_, 2);
                let size = b.image_query_size(u32_2, image);
                (
                    b.composite_extract(u32_, size, 0),
                    b.composite_extract(u32_, size, 1),
                    one,
                )
            }
            ImageDim::ThreeD | ImageDim::TwoDArray | ImageDim::MsArray => {
                let u32_3 = b.vector(u32_, 3);
                let size = if img_dim == ImageDim::MsArray {
                    b.image_query_size(u32_3, image)
                } else {
                    b.image_query_size_lod(u32_3, image, lod)
                };
                (
                    b.composite_extract(u32_, size, 0),
                    b.composite_extract(u32_, size, 1),
                    b.composite_extract(u32_, size, 2),
                )
            }
            ImageDim::TwoD => unreachable!(),
        };
        // A multisampled image has one level and cannot be asked.
        let levels = if want_levels && !img_dim.is_ms() {
            b.image_query_levels(u32_, image)
        } else {
            one
        };
        [width, height, depth, levels]
    }

    /// `(width, height, depth or layers, levels)` of the Set 1 image at `raw_index` seen as
    /// `img_dim`, at `lod`: the 2D alias falls back to the stand-in (slot 0) when the tag
    /// does not match (`dim_ok`), any other alias answers zeros then; one level when
    /// `want_levels` is false. Shared by `image_get_resinfo` and the T# fields (`tsharp.rs`).
    pub(super) fn query_shape(
        &mut self,
        b: &mut Builder,
        raw_index: Id,
        dim_ok: Id,
        img_dim: ImageDim,
        lod: Id,
        want_levels: bool,
    ) -> [Id; 4] {
        let u32_ = self.types.u32_;
        let zero_i = b.constant_i32(0);
        let zero_u = b.constant_u32(0);
        let one = b.constant_u32(1);
        if img_dim == ImageDim::TwoD {
            if !self.image_query_cap {
                self.image_query_cap = true;
                b.capability(victory_spirv::ops::Capability::ImageQuery);
            }
            let index = b.select(self.types.i32_, dim_ok, raw_index, zero_i);
            let alias = super::sampled_array::alias(img_dim);
            let image = self.sampled_image_at(b, index, alias);
            let size_ty = b.vector(u32_, if alias == ImageDim::TwoDArray { 3 } else { 2 });
            let size = b.image_query_size_lod(size_ty, image, lod);
            let width = b.composite_extract(u32_, size, 0);
            let height = b.composite_extract(u32_, size, 1);
            let levels = if want_levels {
                b.image_query_levels(u32_, image)
            } else {
                one
            };
            [width, height, one, levels]
        } else {
            // 1D/3D descriptors must never query the 2D StandIn (slot 0) or a
            // mismatched-dimension view (`VUID-vkCmdDispatch-viewType-07752`).
            let nonzero = b.inotequal(self.types.bool_, raw_index, zero_i);
            let can_access = b.logical_and(self.types.bool_, nonzero, dim_ok);
            let w_var = self.new_variable(b, u32_);
            let h_var = self.new_variable(b, u32_);
            let d_var = self.new_variable(b, u32_);
            let l_var = self.new_variable(b, u32_);
            b.store(w_var, zero_u);
            b.store(h_var, zero_u);
            b.store(d_var, zero_u);
            b.store(l_var, zero_u);
            let then_lbl = b.reserve_label().label;
            let merge_lbl = b.reserve_label().label;
            let (then_at, merge_at) = (b.at(then_lbl), b.at(merge_lbl));
            b.selection_merge(merge_at, 0);
            b.branch_conditional(can_access, then_at, merge_at);

            b.label(then_lbl);
            self.block = then_lbl;
            let [width, height, depth, levels] =
                self.query_image_shape(b, raw_index, img_dim, lod, want_levels);
            b.store(w_var, width);
            b.store(h_var, height);
            b.store(d_var, depth);
            b.store(l_var, levels);
            b.branch(merge_at);

            b.label(merge_lbl);
            self.block = merge_lbl;
            [
                b.load(u32_, w_var),
                b.load(u32_, h_var),
                b.load(u32_, d_var),
                b.load(u32_, l_var),
            ]
        }
    }

    /// Emits `OpImage` + `OpImageFetch` for `image_load`, `image_load_mip`,
    /// `image_load_pck*`, and `image_load_mip_pck*` (1D, 2D, and 3D).
    pub(crate) fn image_load(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image { dim, rsrc, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (dim, rsrc) = (*dim, *rsrc);
        self.with_image_alias(b, inst, rsrc, ImageDim::for_op(dim, ImageOp::Load), |s, b, d, slot| {
            s.image_load_as(b, inst, d, slot)
        })
    }

    fn image_load_as(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        img_dim: ImageDim,
        slot: Option<super::image_ext::CheckedSlot>,
    ) -> Result<(), Error> {
        let Fields::Image {
            data,
            addr,
            rsrc,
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
        let (raw_index, raw_is_uint, dim_ok) = if let Some(slot) = slot {
            self.tex_mark(b, slot.index, slot.tag_ok);
            (slot.index, slot.is_uint, None)
        } else {
            let (idx, is_uint, dim_ok) = self.image_slot_info(b, inst, *rsrc, img_dim);
            self.tex_mark(b, idx, dim_ok);
            (idx, is_uint, Some(dim_ok))
        };

        let zero = b.constant_i32(0);
        let coordinate = self.image_int_coord(b, inst, addr, img_dim, *a16);
        let (alias, coordinate) = self.fetched_alias(b, img_dim, coordinate);
        // A multisampled fetch names its sample (the last address component)
        // instead of a level.
        let operand_val = if img_dim.is_ms() {
            self.image_addr_i32(b, inst, addr, img_dim.int_coords(), *a16)
        } else if inst.name().contains("_mip") {
            let mip_index = DIM_COORDS[usize::from(*dim & 7)];
            self.image_addr_i32(b, inst, addr, mip_index, *a16)
        } else {
            zero
        };
        let operand_arr = [operand_val];
        let fetch_ops = ImageOperands::Some(if img_dim.is_ms() { 0x40 } else { 0x2 }, &operand_arr);
        let dmask = if *dmask == 0 { 0xF } else { *dmask };
        let selected: Vec<u32> = (0..4).filter(|k| (dmask >> k) & 1 != 0).collect();
        let active_count = selected.len() as u8;
        let written_regs = if *d16 {
            active_count.div_ceil(2)
        } else {
            active_count
        };

        let (index, is_uint, outer_merge) = match dim_ok {
            None => (raw_index, raw_is_uint, None),
            Some(dim_ok) if img_dim == ImageDim::TwoD => {
                let safe_idx = b.select(self.types.i32_, dim_ok, raw_index, zero);
                let safe_uint = b.logical_and(self.types.bool_, raw_is_uint, dim_ok);
                (safe_idx, safe_uint, None)
            }
            Some(dim_ok) => {
                // The outer phi supplies zero for a missing or mismatched view.
                let before = b.at(b.current_label().expect("image load block"));
                let nonzero = b.inotequal(self.types.bool_, raw_index, zero);
                let can_access = b.logical_and(self.types.bool_, nonzero, dim_ok);
                let fetch_lbl = b.reserve_label().label;
                let outer_lbl = b.reserve_label().label;
                let (fetch_at, outer_at) = (b.at(fetch_lbl), b.at(outer_lbl));
                b.selection_merge(outer_at, 0);
                b.branch_conditional(can_access, fetch_at, outer_at);
                b.label(fetch_lbl);
                self.block = fetch_lbl;
                (raw_index, raw_is_uint, Some((outer_lbl, outer_at, before)))
            }
        };

        let uint_lbl = b.reserve_label().label;
        let float_lbl = b.reserve_label().label;
        let merge_lbl = b.reserve_label().label;
        let (uint_at, float_at, merge_at) = (b.at(uint_lbl), b.at(float_lbl), b.at(merge_lbl));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(is_uint, uint_at, float_at);

        // Unsigned integer path (`VK_FORMAT_*_UINT`): fetch via `OpTypeImage(%uint)`
        // so bitmasks are never flushed by FTZ or rejected by VUID 07753.
        b.label(uint_lbl);
        self.block = uint_lbl;
        let uint_b = self.types.sampled_binding(alias, true);
        let ptr_u = b.pointer(StorageClass::UniformConstant, uint_b.sampled);
        let at_u = b.access_chain(ptr_u, uint_b.block, &[index]);
        let sampled_u = b.load(uint_b.sampled, at_u);
        let image_u = b.image_from_sampled(uint_b.image, sampled_u);
        let texel_u = b.image_fetch(
            self.types.u32_4,
            image_u,
            coordinate,
            fetch_ops,
        );
        let u_words = if *d16 {
            let channels = selected.iter().map(|&k| b.composite_extract(self.types.u32_, texel_u, k)).collect::<Vec<_>>();
            let mut words = Vec::with_capacity(2);
            let zero_u = b.constant_u32(0);
            let mask16 = b.constant_u32(0xFFFF);
            let sixteen = b.constant_u32(16);
            for pair in channels.chunks(2) {
                let lo = b.bitwise_and(self.types.u32_, pair[0], mask16);
                let hi = pair.get(1).copied().unwrap_or(zero_u);
                let hi = b.shift_left(self.types.u32_, hi, sixteen);
                let packed = b.bitwise_or(self.types.u32_, lo, hi);
                let bits = b.bitcast(self.types.i32_, packed);
                words.push(bits);
            }
            words
        } else {
            vec![texel_u]
        };
        b.branch(merge_at);

        // Floating-point / normalized path (`UNORM`, `SFLOAT`, `SRGB`, depth).
        b.label(float_lbl);
        self.block = float_lbl;
        let float_b = self.types.sampled_binding(alias, false);
        let ptr_f = b.pointer(StorageClass::UniformConstant, float_b.sampled);
        let at_f = b.access_chain(ptr_f, float_b.block, &[index]);
        let sampled_f = b.load(float_b.sampled, at_f);
        let image_f = b.image_from_sampled(float_b.image, sampled_f);
        let texel_f = b.image_fetch(
            self.types.f32_4,
            image_f,
            coordinate,
            fetch_ops,
        );
        let f_words = if *d16 {
            let channels = selected.iter().map(|&k| b.composite_extract(self.types.f32_, texel_f, k)).collect::<Vec<_>>();
            let mut words = Vec::with_capacity(2);
            let zero_f = b.constant_f32(0.0);
            for pair in channels.chunks(2) {
                let c0 = pair[0];
                let c1 = pair.get(1).copied().unwrap_or(zero_f);
                let vec2 = b.composite_construct(self.types.f32_2, &[c0, c1]);
                let packed = self.glsl(
                    b,
                    self.types.u32_,
                    super::trans::Glsl::PackHalf2x16,
                    &[vec2],
                );
                let bits = b.bitcast(self.types.i32_, packed);
                words.push(bits);
            }
            words
        } else {
            vec![b.bitcast(self.types.u32_4, texel_f)]
        };
        b.branch(merge_at);
        b.label(merge_lbl);
        self.block = merge_lbl;
        // Only the texel type varies. Merge raw bits before extracting
        // components so the next instruction can reuse register SSA values.
        let ty = if *d16 { self.types.i32_ } else { self.types.u32_4 };
        let mut words: Vec<_> = u_words.into_iter().zip(f_words)
            .map(|(u, f)| b.phi(ty, &[(u, uint_at), (f, float_at)])).collect();
        if let Some((outer_lbl, outer_at, before)) = outer_merge {
            b.branch(outer_at);
            b.label(outer_lbl);
            self.block = outer_lbl;
            let empty = if *d16 { zero } else {
                let z = b.constant_u32(0);
                b.constant_composite(ty, &[z; 4])
            };
            for word in &mut words {
                *word = b.phi(ty, &[(*word, merge_at), (empty, before)]);
            }
        }
        if !*d16 {
            let texel = words[0];
            words = selected.iter().map(|&k| b.composite_extract(self.types.u32_, texel, k)).collect();
        }
        for (k, word) in words.into_iter().enumerate() {
            self.store_i32(b, Reg::V(reg.wrapping_add(k as u8)), word);
        }
        if *tfe || *lwe {
            self.store_i32(b, Reg::V(reg.wrapping_add(written_regs)), zero);
        }
        Ok(())
    }

    /// Builds the integer coordinate (`i32` for 1D, `ivec2` for 2D, `ivec3`
    /// for 3D) for `OpImageFetch` and `OpImageWrite`.
    pub(super) fn image_int_coord(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        img_dim: ImageDim,
        a16: bool,
    ) -> Id {
        let x = self.image_addr_i32(b, inst, addr, 0, a16);
        match img_dim.int_coords() {
            1 => x,
            2 => {
                let y = self.image_addr_i32(b, inst, addr, 1, a16);
                let coord_ty = b.vector(self.types.i32_, 2);
                b.composite_construct(coord_ty, &[x, y])
            }
            _ => {
                let y = self.image_addr_i32(b, inst, addr, 1, a16);
                let z = self.image_addr_i32(b, inst, addr, 2, a16);
                let coord_ty = b.vector(self.types.i32_, 3);
                b.composite_construct(coord_ty, &[x, y, z])
            }
        }
    }

    /// Reads the `elem`-th integer coordinate from an MIMG `addr` list,
    /// supporting both contiguous register ranges, NSA per-coordinate VGPRs,
    /// and `a16` packed 16-bit unsigned integer coordinates.
    pub(super) fn image_addr_i32(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        elem: usize,
        a16: bool,
    ) -> Id {
        let dword_idx = if a16 { elem / 2 } else { elem };
        let word = if addr.len() > 1 {
            match addr.get(dword_idx) {
                Some(&op) => self.bits_of(b, inst, op),
                None => return b.constant_i32(0),
            }
        } else {
            match addr.first() {
                Some(&Operand::Vector { reg, dwords }) if dword_idx < usize::from(dwords) => self
                    .bits_of(
                        b,
                        inst,
                        Operand::Vector {
                            reg: reg.wrapping_add(dword_idx as u8),
                            dwords: 1,
                        },
                    ),
                _ => return b.constant_i32(0),
            }
        };
        if !a16 {
            return word;
        }
        let uword = b.bitcast(self.types.u32_, word);
        let half = if elem % 2 == 0 {
            let mask = b.constant_u32(0xFFFF);
            b.bitwise_and(self.types.u32_, uword, mask)
        } else {
            let shift = b.constant_u32(16);
            b.shift_right_logical(self.types.u32_, uword, shift)
        };
        b.bitcast(self.types.i32_, half)
    }
}
