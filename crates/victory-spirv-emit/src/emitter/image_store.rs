//! A 2D `image_store` through the UAV slot stamped in its descriptor.
//!
//! Branches on [`super::UINT_IMAGE_BIT`] in `s[rsrc + 6]` to write either a
//! `uvec4` to Set 2's aliased `OpTypeImage(%uint)` array (`VK_FORMAT_*_UINT`)
//! or a `vec4` to Set 2's `OpTypeImage(%float)` array (`UNORM`/`SFLOAT`).
//! A zero slot (unsupported or not yet bound) skips the access, never indexes
//! the array.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    pub(crate) fn image_store(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        if !matches!(self.stage(), super::Stage::Compute | super::Stage::Pixel) {
            return Err(unsupported(inst));
        }
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            dim,
            a16,
            d16,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let Operand::Vector {
            reg: data_reg,
            dwords: data_words,
        } = *data
        else {
            return Err(unsupported(inst));
        };
        if *dmask == 0 || data_words == 0 || addr.is_empty() {
            return Err(unsupported(inst));
        }
        let (index, is_uint) = self.image_slot_and_uint(b, inst, *rsrc);
        let zero = b.constant_i32(0);
        let bound = b.inotequal(self.types.bool_, index, zero);
        let write = b.reserve_label().label;
        let merge = b.reserve_label().label;
        let (write_at, merge_at) = (b.at(write), b.at(merge));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(bound, write_at, merge_at);

        b.label(write);
        self.block = write;
        let x = self.image_addr_i32(b, inst, addr, 0, *a16);
        let y = if (*dim & 7) == 0 {
            zero
        } else {
            self.image_addr_i32(b, inst, addr, 1, *a16)
        };
        let coordinate_ty = b.vector(self.types.i32_, 2);
        let coordinate = b.composite_construct(coordinate_ty, &[x, y]);
        let mut raw_data = Vec::with_capacity(usize::from(data_words));
        for k in 0..data_words {
            raw_data.push(self.bits_of(
                b,
                inst,
                Operand::Vector {
                    reg: data_reg.wrapping_add(k),
                    dwords: 1,
                },
            ));
        }

        let uint_lbl = b.reserve_label().label;
        let float_lbl = b.reserve_label().label;
        let inner_merge = b.reserve_label().label;
        let (uint_at, float_at, inner_merge_at) = (
            b.at(uint_lbl),
            b.at(float_lbl),
            b.at(inner_merge),
        );
        b.selection_merge(inner_merge_at, 0);
        b.branch_conditional(is_uint, uint_at, float_at);

        // Unsigned integer UAV (`VK_FORMAT_*_UINT`): write `uvec4` via `OpTypeImage(%uint)`.
        b.label(uint_lbl);
        self.block = uint_lbl;
        let ptr_u = b.pointer(StorageClass::UniformConstant, self.types.storage_uint);
        let at_u = b.access_chain(ptr_u, self.types.storage_uint_block, &[index]);
        let image_u = b.load(self.types.storage_uint, at_u);
        let u32_ = self.types.u32_;
        let zero_u = b.constant_u32(0);
        let mask16 = b.constant_u32(0xFFFF);
        let sixteen = b.constant_u32(16);
        let mut u_words = [zero_u; 4];
        let mut lane_u = 0u8;
        for (ch, slot) in u_words.iter_mut().enumerate() {
            if (*dmask & (1 << ch)) == 0 {
                continue;
            }
            if *d16 {
                let reg_off = usize::from(lane_u / 2);
                if let Some(&raw) = raw_data.get(reg_off) {
                    let bits = b.bitcast(u32_, raw);
                    *slot = if (lane_u & 1) == 0 {
                        b.bitwise_and(u32_, bits, mask16)
                    } else {
                        b.shift_right_logical(u32_, bits, sixteen)
                    };
                }
            } else if let Some(&raw) = raw_data.get(usize::from(lane_u)) {
                *slot = b.bitcast(u32_, raw);
            }
            lane_u += 1;
        }
        let texel_u = b.composite_construct(self.types.u32_4, &u_words);
        b.image_write(image_u, coordinate, texel_u);
        b.branch(inner_merge_at);

        // Floating-point / normalized UAV (`UNORM`, `SFLOAT`): write `vec4` via `OpTypeImage(%float)`.
        b.label(float_lbl);
        self.block = float_lbl;
        let ptr_f = b.pointer(StorageClass::UniformConstant, self.types.storage);
        let at_f = b.access_chain(ptr_f, self.types.storage_block, &[index]);
        let image_f = b.load(self.types.storage, at_f);
        let f32_ = self.types.f32_;
        let zero_f = b.constant_f32(0.0);
        let mut f_words = [zero_f; 4];
        let mut lane_f = 0u8;
        for (ch, slot) in f_words.iter_mut().enumerate() {
            if (*dmask & (1 << ch)) == 0 {
                continue;
            }
            if *d16 {
                let reg_off = usize::from(lane_f / 2);
                if let Some(&raw) = raw_data.get(reg_off) {
                    let bits = b.bitcast(u32_, raw);
                    let pair = self.glsl(
                        b,
                        self.types.f32_2,
                        super::trans::Glsl::UnpackHalf2x16,
                        &[bits],
                    );
                    *slot = b.composite_extract(f32_, pair, u32::from(lane_f & 1));
                }
            } else if let Some(&raw) = raw_data.get(usize::from(lane_f)) {
                *slot = b.bitcast(f32_, raw);
            }
            lane_f += 1;
        }
        let texel_f = b.composite_construct(self.types.f32_4, &f_words);
        b.image_write(image_f, coordinate, texel_f);
        b.branch(inner_merge_at);

        b.label(inner_merge);
        self.block = inner_merge;
        b.branch(merge_at);

        b.label(merge);
        self.block = merge;
        Ok(())
    }
}
