//! Mesh-shader fallback for GPUs with no mesh stage (Pascal): the vertex-pull
//! half and the memory layout. Off by default and not wired to a pipeline yet;
//! see `docs/design/pascal.md` (`VICTORY_MESH_FALLBACK=compute`).
//!
//! The scheme: the translated mesh program runs as a compute workgroup (the
//! same program, same thread group) and stores what it would have exported
//! into a slot of a device buffer instead (slot = workgroup id, fixed size so
//! the draw order of meshlets is kept); a second pass draws the slots with one
//! `vkCmdDrawIndexedIndirectCount`, one command per meshlet
//! (`firstIndex = slot * max_prims * 3`, `vertexOffset = slot * max_verts`,
//! `indexCount = 3 * allocated prims`), and this vertex shader, which has no
//! vertex input, reads its vertex record from the buffer by `gl_VertexIndex`
//! (which includes `vertexOffset`), so the pixel shader is unchanged.
//!
//! Vertex record: `1 + params` `vec4<f32>` -- position first, then one vec4
//! per `Location` in ascending order (what `Interface::declare_outputs`
//! declares for a mesh stage). The buffer's device address is the first
//! 8 bytes of the parameter block (set 0 binding 0) at `MESH_VERTEX_SLOT`; the
//! same slice the compute form reads.

/// Set in an entry of [`crate::driver::Translation::mesh_pull`] (and of [`pull_vertex_shader`]'s
/// `locations`) when the output is flat-shaded.
pub const FLAT: u32 = 1 << 31;

/// Sizes of one meshlet's slot, and what a frame of them costs in bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotLayout {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// `vec4` per vertex, position included.
    pub vec4_per_vertex: u32,
}

impl SlotLayout {
    /// The layout of a `Translation::mesh_pull` (`[max_v, max_p, outputs...]`).
    pub fn of(pull: &[u32]) -> Option<SlotLayout> {
        let (&v, rest) = pull.split_first()?;
        let (&p, outputs) = rest.split_first()?;
        Some(SlotLayout::new(v, p, outputs.len() as u32))
    }

    pub fn new(max_vertices: u32, max_primitives: u32, params: u32) -> SlotLayout {
        SlotLayout {
            max_vertices: max_vertices.clamp(1, 256),
            max_primitives: max_primitives.clamp(1, 256),
            vec4_per_vertex: 1 + params,
        }
    }

    pub fn vertex_stride(&self) -> u64 {
        u64::from(self.vec4_per_vertex) * 16
    }

    /// Bytes of vertex records reserved per slot.
    pub fn vertex_bytes(&self) -> u64 {
        u64::from(self.max_vertices) * self.vertex_stride()
    }

    /// Bytes of `u32` indices reserved per slot (3 per primitive).
    pub fn index_bytes(&self) -> u64 {
        u64::from(self.max_primitives) * 12
    }

    pub fn slot_bytes(&self) -> u64 {
        self.vertex_bytes() + self.index_bytes()
    }

    /// DRAM bytes moved for `meshlets` meshlets of `verts` vertices and `prims`
    /// primitives actually used: written once by the compute pass, read once
    /// by the vertex pull and the index fetch (no L2 reuse assumed; the
    /// GTX 1060's L2 is 1.5 MB, a few hundred meshlets).
    pub fn traffic_bytes(&self, meshlets: u64, verts: u32, prims: u32) -> u64 {
        let one = u64::from(verts) * self.vertex_stride() + u64::from(prims) * 12;
        2 * meshlets * one
    }
}

/// The vertex-pull vertex shader (SPIR-V 1.0 words, `PhysicalStorageBuffer64`)
/// for records of `1 + locations.len()` vec4s: `Position`, then one `Output`
/// per location, read from the address in block slot `MESH_VERTEX_SLOT` at
/// `address + gl_VertexIndex * stride`.
pub fn pull_vertex_shader(locations: &[u32]) -> Vec<u8> {
    let mut m = Words::default();
    let void = m.id();
    let fn_ty = m.id();
    let f32_ = m.id();
    let v4 = m.id();
    let u32_ = m.id();
    let u64_ = m.id();
    let arr = m.id();
    let blk = m.id();
    let blk_ptr = m.id();
    let blk_var = m.id();
    let sb_u64 = m.id();
    let c_slot = m.id();
    let psb_v4 = m.id();
    let in_u32_ptr = m.id();
    let vertex_index = m.id();
    let out_v4_ptr = m.id();
    let c0_u32 = m.id();
    let stride = m.id();
    let main = m.id();
    let outs: Vec<(u32, Option<u32>)> = std::iter::once(None)
        .chain(locations.iter().copied().map(Some))
        .map(|l| (m.id(), l))
        .collect();
    let offsets: Vec<u32> = (0..outs.len()).map(|_| m.id()).collect();
    let stride_bytes = (1 + locations.len() as u64) * 16;

    m.op(17, &[1]); // Shader
    m.op(17, &[11]); // Int64
    m.op(17, &[5347]); // PhysicalStorageBufferAddresses
    m.op(10, &string("SPV_KHR_physical_storage_buffer"));
    m.op(10, &string("SPV_KHR_storage_buffer_storage_class"));
    m.op(14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
    let mut entry = vec![0, main]; // Vertex
    entry.extend(string("main"));
    entry.push(vertex_index);
    entry.extend(outs.iter().map(|o| o.0));
    m.op(15, &entry);
    m.op(71, &[vertex_index, 11, 42]); // BuiltIn VertexIndex
    m.op(71, &[arr, 6, 8]); // ArrayStride 8
    m.op(71, &[blk, 2]); // Block
    m.op(72, &[blk, 0, 35, 0]); // member 0 Offset 0
    m.op(72, &[blk, 0, 24]); // NonWritable
    m.op(71, &[blk_var, 34, 0]); // DescriptorSet 0
    m.op(71, &[blk_var, 33, 0]); // Binding 0
    for &(id, loc) in &outs {
        match loc {
            None => m.op(71, &[id, 11, 0]), // BuiltIn Position
            Some(at) => {
                m.op(71, &[id, 30, at & !FLAT]);
                if at & FLAT != 0 {
                    m.op(71, &[id, 14]); // Flat
                }
            }
        }
    }
    m.op(19, &[void]);
    m.op(33, &[fn_ty, void]);
    m.op(22, &[f32_, 32]);
    m.op(23, &[v4, f32_, 4]);
    m.op(21, &[u32_, 32, 0]);
    m.op(21, &[u64_, 64, 0]);
    m.op(29, &[arr, u64_]);
    m.op(30, &[blk, arr]);
    m.op(32, &[blk_ptr, 12, blk]); // StorageBuffer
    m.op(59, &[blk_ptr, blk_var, 12]);
    m.op(32, &[sb_u64, 12, u64_]);
    m.op(32, &[psb_v4, 5349, v4]); // PhysicalStorageBuffer
    m.op(32, &[in_u32_ptr, 1, u32_]);
    m.op(59, &[in_u32_ptr, vertex_index, 1]);
    m.op(32, &[out_v4_ptr, 3, v4]);
    for &(id, _) in &outs {
        m.op(59, &[out_v4_ptr, id, 3]);
    }
    m.op(43, &[u32_, c0_u32, 0]);
    m.op(43, &[u32_, c_slot, crate::emitter::mesh_compute::MESH_VERTEX_SLOT]);
    // 64-bit stride constant (low, high).
    m.op(43, &[u64_, stride, stride_bytes as u32, (stride_bytes >> 32) as u32]);

    for (k, &c) in offsets.iter().enumerate() {
        m.op(43, &[u64_, c, 16 * k as u32, 0]);
    }

    m.op(54, &[void, main, 0, fn_ty]);
    let label = m.id();
    m.op(248, &[label]);
    let base_ptr = m.id();
    m.op(65, &[sb_u64, base_ptr, blk_var, c0_u32, c_slot]);
    let base = m.id();
    m.op(61, &[u64_, base, base_ptr]);
    let vi = m.id();
    m.op(61, &[u32_, vi, vertex_index]);
    let vi64 = m.id();
    m.op(113, &[u64_, vi64, vi]); // OpUConvert
    let off = m.id();
    m.op(132, &[u64_, off, vi64, stride]); // OpIMul
    let rec = m.id();
    m.op(128, &[u64_, rec, base, off]); // OpIAdd
    for (k, &(out, _)) in outs.iter().enumerate() {
        let at = if k == 0 {
            rec
        } else {
            let a = m.id();
            m.op(128, &[u64_, a, rec, offsets[k]]);
            a
        };
        let p = m.id();
        m.op(120, &[psb_v4, p, at]); // OpConvertUToPtr
        let v = m.id();
        m.op(61, &[v4, v, p, 2, 16]); // Aligned 16
        m.op(62, &[out, v]);
    }
    m.op(253, &[]);
    m.op(56, &[]);
    m.finish()
}

#[derive(Default)]
struct Words {
    body: Vec<u32>,
    bound: u32,
}

impl Words {
    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound
    }

    fn op(&mut self, opcode: u32, operands: &[u32]) {
        self.body.push(((operands.len() as u32 + 1) << 16) | opcode);
        self.body.extend_from_slice(operands);
    }

    fn finish(self) -> Vec<u8> {
        let header = [0x0723_0203, 0x0001_0000, 0, self.bound + 1, 0];
        header
            .iter()
            .chain(&self.body)
            .flat_map(|w| w.to_le_bytes())
            .collect()
    }
}

fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::{Validity, validate};

    #[test]
    fn the_pull_vertex_shader_validates_for_any_row_count() {
        for locations in [&[][..], &[0][..], &[1, 2, 3, 7, 8, 9][..]] {
            let spirv = pull_vertex_shader(locations);
            assert_eq!(spirv.len() % 4, 0);
            match validate(&spirv) {
                Validity::Invalid(why) => panic!("{locations:?}: {why}"),
                Validity::Valid | Validity::Unavailable => {}
            }
        }
    }

    #[test]
    fn slot_layout_and_traffic() {
        // 128 vertices / 128 primitives, position + 3 params.
        let l = SlotLayout::new(128, 128, 3);
        assert_eq!(l.vertex_stride(), 64);
        assert_eq!(l.slot_bytes(), 128 * 64 + 128 * 12);
        // 100-vertex, 100-primitive meshlets: 6.4 KB + 1.2 KB, twice.
        assert_eq!(l.traffic_bytes(1, 100, 100), 2 * (6400 + 1200));
        // 55k meshlets = 0.84 GB/frame = ~100 GB/s at 120 fps.
        let per_frame = l.traffic_bytes(55_000, 100, 100);
        assert!((0.8e9..0.9e9).contains(&(per_frame as f64)));
    }
}
