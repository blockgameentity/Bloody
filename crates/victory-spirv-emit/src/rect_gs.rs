//! The geometry stage that completes a console rectangle list.
//!
//! A rectangle list (`DI_PT_RECTLIST`, the title's topology 17) gives three
//! corners per rectangle and the hardware synthesizes the fourth opposite the
//! right-angle corner (`va + vb - vc`, where `vc` is the right-angle corner) --
//! from the vertex shader's *outputs*, so a vertex shader that fetches its own
//! vertices by index is completed the same as one fed by a vertex input.
//! Titles use both `(TL, BL, BR)` (right angle at `v1`) and `(TL, BL, TR)`
//! (right angle at `v0`, e.g. `VS_TiledLighting`), so this stage identifies
//! the right-angle corner dynamically as the vertex opposite the longest XY
//! edge (the hypotenuse) and emits two consistently-wound triangles:
//! `(v0, v1, v2)` and `(diag_a, diag_b, v3)`.
//!
//! The module is fixed in shape, so it is written as words rather than
//! through the emitter's builder: a `Position` and one `vec4` per location
//! the vertex shader writes (`Interface::declare_outputs` declares every
//! output that way), passed through and completed.

/// SPIR-V for the rectangle stage of a vertex shader that writes `Position`
/// and the `vec4` outputs at `locations`.
pub fn rect_list_gs(locations: &[u32]) -> Vec<u8> {
    const BUILTIN_DECORATION: u32 = 11;
    const BUILTIN_PRIMITIVE_ID: u32 = 7;

    let mut m = Words::default();
    // Ids, fixed first.
    let void = m.id();
    let fn_ty = m.id();
    let bool_ = m.id();
    let v4bool = m.id();
    let f32_ = m.id();
    let v4 = m.id();
    let u32_ = m.id();
    let three = m.id();
    let arr = m.id();
    let ptr_in_arr = m.id();
    let ptr_in_v4 = m.id();
    let ptr_out_v4 = m.id();
    let ptr_in_u32 = m.id();
    let ptr_out_u32 = m.id();
    let in_prim = m.id();
    let out_prim = m.id();
    let idx: [u32; 3] = [m.id(), m.id(), m.id()];
    let main = m.id();
    // One (input array, output) pair per row: the position first.
    let rows: Vec<(u32, u32, Option<u32>)> = std::iter::once(None)
        .chain(locations.iter().copied().map(Some))
        .map(|location| (m.id(), m.id(), location))
        .collect();

    m.op(17, &[2]); // OpCapability Geometry
    m.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut entry = vec![3, main]; // Geometry
    entry.extend(string("main"));
    for &(input, output, _) in &rows {
        entry.extend([input, output]);
    }
    entry.extend([in_prim, out_prim]);
    m.op(15, &entry); // OpEntryPoint
    m.op(16, &[main, 22]); // Triangles
    m.op(16, &[main, 0, 1]); // Invocations 1
    m.op(16, &[main, 29]); // OutputTriangleStrip
    m.op(16, &[main, 26, 6]); // OutputVertices 6
    for &(input, output, location) in &rows {
        match location {
            None => {
                m.op(71, &[input, BUILTIN_DECORATION, 0]); // BuiltIn Position
                m.op(71, &[output, BUILTIN_DECORATION, 0]);
            }
            Some(at) => {
                m.op(71, &[input, 30, at]); // Location
                m.op(71, &[output, 30, at]);
            }
        }
    }
    m.op(71, &[in_prim, BUILTIN_DECORATION, BUILTIN_PRIMITIVE_ID]); // BuiltIn PrimitiveId
    m.op(71, &[out_prim, BUILTIN_DECORATION, BUILTIN_PRIMITIVE_ID]);
    m.op(19, &[void]);
    m.op(33, &[fn_ty, void]);
    m.op(20, &[bool_]); // OpTypeBool
    m.op(23, &[v4bool, bool_, 4]); // OpTypeVector %bool 4
    m.op(22, &[f32_, 32]);
    m.op(23, &[v4, f32_, 4]);
    m.op(21, &[u32_, 32, 0]);
    m.op(43, &[u32_, three, 3]);
    m.op(28, &[arr, v4, three]);
    m.op(32, &[ptr_in_arr, 1, arr]); // Input
    m.op(32, &[ptr_in_v4, 1, v4]);
    m.op(32, &[ptr_out_v4, 3, v4]); // Output
    m.op(32, &[ptr_in_u32, 1, u32_]); // Input u32 (PrimitiveId)
    m.op(32, &[ptr_out_u32, 3, u32_]); // Output u32 (PrimitiveId)
    for (k, &id) in idx.iter().enumerate() {
        m.op(43, &[u32_, id, k as u32]);
    }
    for &(input, output, _) in &rows {
        m.op(59, &[ptr_in_arr, input, 1]); // OpVariable Input
        m.op(59, &[ptr_out_v4, output, 3]); // OpVariable Output
    }
    m.op(59, &[ptr_in_u32, in_prim, 1]); // OpVariable Input PrimitiveId
    m.op(59, &[ptr_out_u32, out_prim, 3]); // OpVariable Output PrimitiveId

    m.op(54, &[void, main, 0, fn_ty]); // OpFunction
    let label = m.id();
    m.op(248, &[label]);

    let prim_id = m.id();
    m.op(61, &[u32_, prim_id, in_prim]); // OpLoad PrimitiveId

    // Load the three input vertices for every row (row 0 is BuiltIn Position).
    let mut loaded: Vec<[u32; 3]> = Vec::with_capacity(rows.len());
    for &(input, _, _) in &rows {
        let mut v = [0u32; 3];
        for k in 0..3 {
            let at = m.id();
            m.op(65, &[ptr_in_v4, at, input, idx[k]]); // OpAccessChain
            v[k] = m.id();
            m.op(61, &[v4, v[k], at]); // OpLoad
        }
        loaded.push(v);
    }

    // Identify the right-angle corner from row 0 (Position) XY edge lengths:
    // the longest edge is the diagonal (hypotenuse), and its opposite vertex
    // is the right-angle corner.
    let [p0, p1, p2] = loaded[0];
    let d01 = xy_dist2(&mut m, f32_, p0, p1);
    let d12 = xy_dist2(&mut m, f32_, p1, p2);
    let d20 = xy_dist2(&mut m, f32_, p2, p0);

    // r0: right angle at v0 (d12 is longest)
    let d12_ge_d20 = m.id();
    m.op(190, &[bool_, d12_ge_d20, d12, d20]); // OpFOrdGreaterThanEqual (190; 188 is ...LessThanEqual)
    let d12_ge_d01 = m.id();
    m.op(190, &[bool_, d12_ge_d01, d12, d01]);
    let r0 = m.id();
    m.op(167, &[bool_, r0, d12_ge_d20, d12_ge_d01]); // OpLogicalAnd

    // r2: right angle at v2 (!r0 && d01 >= d20); otherwise right angle at v1.
    let not_r0 = m.id();
    m.op(168, &[bool_, not_r0, r0]); // OpLogicalNot
    let d01_ge_d20 = m.id();
    m.op(190, &[bool_, d01_ge_d20, d01, d20]);
    let r2 = m.id();
    m.op(167, &[bool_, r2, not_r0, d01_ge_d20]); // OpLogicalAnd

    // SPIR-V 1.0 requires a vector boolean condition when selecting vec4s.
    let r0_v4 = m.id();
    m.op(80, &[v4bool, r0_v4, r0, r0, r0, r0]); // OpCompositeConstruct
    let r2_v4 = m.id();
    m.op(80, &[v4bool, r2_v4, r2, r2, r2, r2]);

    // Build all 6 emitted vertices per row:
    //   tri1 = (v0, v1, v2)
    //   tri2 = (v2, v1, v1+v2-v0) if r0
    //        | (v1, v0, v0+v1-v2) if r2
    //        | (v0, v2, v0+v2-v1) otherwise (right angle at v1)
    let mut emitted: Vec<[u32; 6]> = Vec::with_capacity(rows.len());
    for &[v0, v1, v2] in &loaded {
        let s12 = m.id();
        m.op(129, &[v4, s12, v1, v2]);
        let c0 = m.id();
        m.op(131, &[v4, c0, s12, v0]); // v1 + v2 - v0

        let s01 = m.id();
        m.op(129, &[v4, s01, v0, v1]);
        let c2 = m.id();
        m.op(131, &[v4, c2, s01, v2]); // v0 + v1 - v2

        let s02 = m.id();
        m.op(129, &[v4, s02, v0, v2]);
        let c1 = m.id();
        m.op(131, &[v4, c1, s02, v1]); // v0 + v2 - v1

        let c12 = m.id();
        m.op(169, &[v4, c12, r2_v4, c2, c1]); // OpSelect
        let v3 = m.id();
        m.op(169, &[v4, v3, r0_v4, c0, c12]);

        let t2_0_12 = m.id();
        m.op(169, &[v4, t2_0_12, r2_v4, v1, v0]);
        let t2_0 = m.id();
        m.op(169, &[v4, t2_0, r0_v4, v2, t2_0_12]);

        let t2_1_12 = m.id();
        m.op(169, &[v4, t2_1_12, r2_v4, v0, v2]);
        let t2_1 = m.id();
        m.op(169, &[v4, t2_1, r0_v4, v1, t2_1_12]);

        emitted.push([v0, v1, v2, t2_0, t2_1, v3]);
    }

    for triangle in [[0usize, 1, 2], [3, 4, 5]] {
        for corner in triangle {
            for (row, &(_, output, _)) in rows.iter().enumerate() {
                m.op(62, &[output, emitted[row][corner]]); // OpStore
            }
            m.op(62, &[out_prim, prim_id]); // OpStore PrimitiveId
            m.op(218, &[]); // OpEmitVertex
        }
        m.op(219, &[]); // OpEndPrimitive
    }
    m.op(253, &[]); // OpReturn
    m.op(56, &[]); // OpFunctionEnd
    m.finish()
}

/// Squared XY distance between two `vec4` positions.
fn xy_dist2(m: &mut Words, f32_: u32, a: u32, b: u32) -> u32 {
    let ax = m.id();
    m.op(81, &[f32_, ax, a, 0]); // OpCompositeExtract
    let ay = m.id();
    m.op(81, &[f32_, ay, a, 1]);
    let bx = m.id();
    m.op(81, &[f32_, bx, b, 0]);
    let by = m.id();
    m.op(81, &[f32_, by, b, 1]);
    let dx = m.id();
    m.op(131, &[f32_, dx, bx, ax]); // OpFSub
    let dy = m.id();
    m.op(131, &[f32_, dy, by, ay]);
    let dx2 = m.id();
    m.op(133, &[f32_, dx2, dx, dx]); // OpFMul
    let dy2 = m.id();
    m.op(133, &[f32_, dy2, dy, dy]);
    let sum = m.id();
    m.op(129, &[f32_, sum, dx2, dy2]); // OpFAdd
    sum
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
        // SPIR-V 1.0, which every Vulkan takes; generator 0, schema 0.
        let header = [0x0723_0203, 0x0001_0000, 0, self.bound + 1, 0];
        header
            .iter()
            .chain(&self.body)
            .flat_map(|w| w.to_le_bytes())
            .collect()
    }
}

/// A literal string: UTF-8, nul-terminated, padded to whole words.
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
    use victory_spirv::enums::{BuiltIn, Decoration, StorageClass};
    use victory_spirv::ops::Op;
    use victory_spirv::parse::parse;

    #[test]
    fn the_stage_validates_with_and_without_rows() {
        for locations in [&[][..], &[1][..], &[0, 1, 2, 5][..]] {
            let spirv = rect_list_gs(locations);
            assert_eq!(spirv.len() % 4, 0);
            match validate(&spirv) {
                Validity::Invalid(why) => panic!("{locations:?}: {why}"),
                Validity::Valid | Validity::Unavailable => {}
            }
        }
    }

    #[test]
    fn forwards_primitive_id_to_every_emitted_vertex() {
        let spirv = rect_list_gs(&[8]);
        assert_eq!(validate(&spirv), Validity::Valid);
        let ops = parse(&spirv).expect("parses");
        let prim_decorated: Vec<u32> = ops
            .iter()
            .filter(|i| {
                i.op == Op::Decorate as u32
                    && i.operands().get(1) == Some(&(Decoration::BuiltIn as u32))
                    && i.operands().get(2) == Some(&(BuiltIn::PrimitiveId as u32))
            })
            .map(|i| i.operands()[0])
            .collect();
        assert_eq!(prim_decorated.len(), 2, "expected input and output PrimitiveId variables");
        let ptr_classes: std::collections::HashMap<u32, u32> = ops
            .iter()
            .filter(|i| i.op == Op::TypePointer as u32)
            .map(|i| (i.operands()[0], i.operands()[1]))
            .collect();
        let vars: std::collections::HashMap<u32, u32> = ops
            .iter()
            .filter(|i| i.op == Op::Variable as u32)
            .map(|i| (i.operands()[1], i.operands()[2]))
            .collect();
        let in_prim = prim_decorated
            .iter()
            .copied()
            .find(|id| vars.get(id) == Some(&(StorageClass::Input as u32)))
            .expect("Input PrimitiveId variable");
        let out_prim = prim_decorated
            .iter()
            .copied()
            .find(|id| vars.get(id) == Some(&(StorageClass::Output as u32)))
            .expect("Output PrimitiveId variable");
        assert_ne!(ptr_classes.len(), 0);
        let loaded = ops
            .iter()
            .find(|i| i.op == Op::Load as u32 && i.operands()[2] == in_prim)
            .map(|i| i.operands()[1])
            .expect("OpLoad from Input PrimitiveId");
        let stores = ops
            .iter()
            .filter(|i| {
                i.op == Op::Store as u32
                    && i.operands()[0] == out_prim
                    && i.operands()[1] == loaded
            })
            .count();
        assert_eq!(stores, 6, "expected PrimitiveId stored for all 6 vertices");
    }
}
