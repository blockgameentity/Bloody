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
        let Fields::Image { data, addr, rsrc, dim, dmask, d16, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (Operand::Vector { reg: first, dwords }, Operand::Vector { dwords: data_words, .. }) = (addr[0], *data) else {
            return Err(unsupported(inst));
        };
        if *dim != 1 || *dmask != 0xf || *d16 || data_words != 4 || dwords != 2 {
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
        let y = self.bits_of(b, inst, Operand::Vector {
            reg: first.wrapping_add(1),
            dwords: 1,
        });
        let coordinate_ty = b.vector(self.types.i32_, 2);
        let coordinate = b.composite_construct(coordinate_ty, &[x, y]);
        let mut words = [Id(0); 4];
        let Operand::Vector { reg, .. } = *data else { return Err(unsupported(inst)) };
        for (n, word) in words.iter_mut().enumerate() {
            let raw = self.bits_of(b, inst, Operand::Vector {
                reg: reg.wrapping_add(n as u8),
                dwords: 1,
            });
            // `bits_of` yields an `i32` register word, while the storage image
            // texel vector is `u32[4]`.
            *word = b.bitcast(self.types.u32_, raw);
        }
        let texel_ty = b.vector(self.types.u32_, 4);
        let texel = b.composite_construct(texel_ty, &words);
        b.image_write(image, coordinate, texel);
        b.branch(merge_at);
        b.label(merge);
        self.block = merge;
        Ok(())
    }
}
