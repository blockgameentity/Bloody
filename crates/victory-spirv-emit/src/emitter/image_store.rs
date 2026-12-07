//! A plain 2D `image_store` through the UAV slot stamped in its descriptor.
//!
//! The console writes a `u32[4]` texel; SPIR-V writes that same vector to an
//! unknown-format unsigned storage image. A zero slot (unsupported or not yet
//! bound) skips the access, never indexes the array. Packed, mip, partial-mask
//! and non-2D stores need different semantics and are refused, not widened.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::{Emitter, SAMPLED_COUNT, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    pub(crate) fn image_store(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        if !matches!(self.stage(), super::Stage::Compute | super::Stage::Pixel) {
            return Err(unsupported(inst));
        }
        let Fields::Image { data, addr, rsrc, dmask, d16, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (Operand::Vector { reg: first, dwords }, Operand::Vector { reg: data_reg, dwords: data_words }) = (addr[0], *data) else {
            return Err(unsupported(inst));
        };
        if *dmask == 0 || data_words == 0 || dwords == 0 {
            return Err(unsupported(inst));
        }
        let raw_tag = self.bits_of(b, inst, *rsrc);
        let index = match *rsrc {
            Operand::Scalar { code, .. } if code < 100 => {
                let slot_word = self.bits_of(b, inst, Operand::Scalar {
                    code: code.wrapping_add(6),
                    dwords: 1,
                });
                let magic = b.constant_i32(super::memory_guard::VIEW_TAG as i32);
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
        let zero = b.constant_i32(0);
        let bound = b.inotequal(self.types.bool_, index, zero);
        let write = b.reserve_label().label;
        let merge = b.reserve_label().label;
        let (write_at, merge_at) = (b.at(write), b.at(merge));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(bound, write_at, merge_at);
        b.label(write);
        self.block = write;
        let pointer = b.pointer(StorageClass::UniformConstant, self.types.storage);
        let at = b.access_chain(pointer, self.types.storage_block, &[index]);
        let image = b.load(self.types.storage, at);
        let x = self.bits_of(b, inst, Operand::Vector { reg: first, dwords: 1 });
        let y = if dwords >= 2 {
            self.bits_of(b, inst, Operand::Vector {
                reg: first.wrapping_add(1),
                dwords: 1,
            })
        } else {
            zero
        };
        let coordinate_ty = b.vector(self.types.i32_, 2);
        let coordinate = b.composite_construct(coordinate_ty, &[x, y]);
        let f32_ = self.types.f32_;
        let u32_ = self.types.u32_;
        let zero_f = b.constant_f32(0.0);
        let mut words = [zero_f; 4];
        let mut lane = 0u8;
        for (ch, slot) in words.iter_mut().enumerate() {
            if (*dmask & (1 << ch)) == 0 {
                continue;
            }
            if *d16 {
                let reg_off = lane / 2;
                if reg_off < data_words {
                    let raw = self.bits_of(b, inst, Operand::Vector {
                        reg: data_reg.wrapping_add(reg_off),
                        dwords: 1,
                    });
                    let bits = b.bitcast(u32_, raw);
                    let pair = self.glsl(
                        b,
                        self.types.f32_2,
                        super::trans::Glsl::UnpackHalf2x16,
                        &[bits],
                    );
                    *slot = b.composite_extract(f32_, pair, u32::from(lane & 1));
                }
            } else if lane < data_words {
                let raw = self.bits_of(b, inst, Operand::Vector {
                    reg: data_reg.wrapping_add(lane),
                    dwords: 1,
                });
                *slot = b.bitcast(f32_, raw);
            }
            lane += 1;
        }
        let texel = b.composite_construct(self.types.f32_4, &words);
        b.image_write(image, coordinate, texel);
        b.branch(merge_at);
        b.label(merge);
        self.block = merge;
        Ok(())
    }
}
