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
use super::{Emitter, SAMPLED_COUNT, unsupported};
use crate::Error;

/// Number of spatial/array coordinate components before an optional mip level,
/// indexed by GFX10 `dim & 7` (1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY, 2D_MSAA,
/// 2D_MSAA_ARRAY).
const DIM_COORDS: [usize; 8] = [1, 2, 3, 3, 2, 3, 3, 4];

impl<'a> Emitter<'a> {
    /// Resolves a Set 1 `OpTypeSampledImage` handle and extracts its
    /// underlying `OpTypeImage` via `OpImage`.
    fn sampled_image_handle(&mut self, b: &mut Builder, inst: &Inst, rsrc: Operand) -> Id {
        let raw_tag = self.bits_of(b, inst, rsrc);
        let index = match rsrc {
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
                let mask = b.constant_i32(SAMPLED_COUNT as i32 - 1);
                let masked = b.bitwise_and(self.types.i32_, slot_word, mask);
                let zero = b.constant_i32(0);
                b.select(self.types.i32_, is_table, masked, zero)
            }
            _ => {
                let mask = b.constant_i32(SAMPLED_COUNT as i32 - 1);
                b.bitwise_and(self.types.i32_, raw_tag, mask)
            }
        };
        let ptr = b.pointer(StorageClass::UniformConstant, self.types.sampled);
        let at = b.access_chain(ptr, self.types.sampled_block, &[index]);
        let sampled = b.load(self.types.sampled, at);
        b.image_from_sampled(self.types.sampled_image, sampled)
    }

    /// Emits `OpImageQuerySizeLod` + `OpImageQueryLevels` for
    /// `image_get_resinfo`, returning `(width, height, 1, mip_count)` filtered
    /// by `dmask`.
    pub(crate) fn image_get_resinfo(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err(unsupported(inst));
        };
        if !self.image_query_cap {
            self.image_query_cap = true;
            b.capability(victory_spirv::ops::Capability::ImageQuery);
        }
        let image = self.sampled_image_handle(b, inst, *rsrc);
        let lod = self.image_addr_i32(b, inst, addr, 0, *a16);
        let u32_ = self.types.u32_;
        let u32_2 = b.vector(u32_, 2);
        let size = b.image_query_size_lod(u32_2, image, lod);
        let width = b.composite_extract(u32_, size, 0);
        let height = b.composite_extract(u32_, size, 1);
        let depth = b.constant_u32(1);
        let dmask = if *dmask == 0 { 0xF } else { *dmask };
        let levels = if (dmask & 0x8) != 0 {
            b.image_query_levels(u32_, image)
        } else {
            depth
        };
        let parts = [width, height, depth, levels];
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

    /// Emits `OpImage` + `OpImageFetch` for `image_load`, `image_load_mip`,
    /// `image_load_pck*`, and `image_load_mip_pck*`.
    pub(crate) fn image_load(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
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
        let image = self.sampled_image_handle(b, inst, *rsrc);

        let zero = b.constant_i32(0);
        let x = self.image_addr_i32(b, inst, addr, 0, *a16);
        let y = if (*dim & 7) == 0 {
            zero
        } else {
            self.image_addr_i32(b, inst, addr, 1, *a16)
        };
        let coord_ty = b.vector(self.types.i32_, 2);
        let coordinate = b.composite_construct(coord_ty, &[x, y]);
        let lod = if inst.name().contains("_mip") {
            let mip_index = DIM_COORDS[usize::from(*dim & 7)];
            self.image_addr_i32(b, inst, addr, mip_index, *a16)
        } else {
            zero
        };
        let texel = b.image_fetch(
            self.types.f32_4,
            image,
            coordinate,
            ImageOperands::Some(0x2, &[lod]),
        );

        let dmask = if *dmask == 0 { 0xF } else { *dmask };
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
                let packed = self.glsl(
                    b,
                    self.types.u32_,
                    super::trans::Glsl::PackHalf2x16,
                    &[vec2],
                );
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
            self.store_i32(b, Reg::V(reg.wrapping_add(to)), zero);
        }
        Ok(())
    }

    /// Reads the `elem`-th integer coordinate from an MIMG `addr` list,
    /// supporting both contiguous register ranges, NSA per-coordinate VGPRs,
    /// and `a16` packed 16-bit unsigned integer coordinates.
    fn image_addr_i32(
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
