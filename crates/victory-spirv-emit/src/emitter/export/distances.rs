//! `exp pos1..`: the clip and cull distances of a vertex.

use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, StorageClass};
use victory_spirv::module::Id;

use super::super::Emitter;

impl<'a> Emitter<'a> {
    /// Writes the distances `exp pos<n>` carries. `vertex` is a mesh program's own vertex.
    ///
    /// These are *not* the position: they were once stored there, and every program that exports them after
    /// `pos0` (609 of the title's, the road surface among them) drew nothing.
    pub(super) fn export_distances(
        &mut self,
        b: &mut Builder,
        export: &victory_shader::io::Export,
        n: u8,
        vertex: Option<Id>,
    ) {
        let distances = self.interface.distances;
        let f32_ = self.types.f32_;
        let ptr_ty = b.pointer(StorageClass::Output, f32_);
        for k in 0..4u32 {
            for slot in distances.slots(n, k) {
                let index = b.constant_u32(slot.index);
                let at = if let Some(vertex) = vertex {
                    let Some(block) = self.interface.position else { return };
                    let member = b.constant_u32(distances.member(slot.builtin));
                    b.access_chain(ptr_ty, block.variable.id, &[vertex, member, index])
                } else {
                    let array = if slot.builtin == BuiltIn::CullDistance { distances.cull } else { distances.clip };
                    let Some(array) = array else { continue };
                    b.access_chain(ptr_ty, array.id, &[index])
                };
                let value = match self.export_value(b, export, k as usize) {
                    Some(bits) => b.bitcast(f32_, bits),
                    None => b.constant_f32(0.0),
                };
                b.store(at, value);
            }
        }
    }
}
