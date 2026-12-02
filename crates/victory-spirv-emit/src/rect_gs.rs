//! The geometry stage that completes a console rectangle list.
//!
//! A rectangle list (`DI_PT_RECTLIST`, the title's topology 17) gives three
//! corners per rectangle, the second the one between the other two, and the
//! hardware adds the fourth at `v0 + v2 - v1` -- from the vertex shader's
//! *outputs*, so a vertex shader that fetches its own vertices by index is
//! completed the same as one fed by a vertex input. Vulkan has no such
//! primitive; this stage takes each rectangle as a triangle and emits two:
//! `(v0, v1, v2)` and `(v0, v2, v3)`, both turning the same way, the same
//! split `victory-gpu`'s CPU expansion (`primitive::expand_rects`) makes.
//!
//! The module is fixed in shape, so it is written as words rather than
//! through the emitter's builder: a `Position` and one `vec4` per location
//! the vertex shader writes (`Interface::declare_outputs` declares every
//! output that way), passed through and completed.

/// SPIR-V for the rectangle stage of a vertex shader that writes `Position`
/// and the `vec4` outputs at `locations`.
pub fn rect_list_gs(locations: &[u32]) -> Vec<u8> {
    let mut m = Words::default();
    // Ids, fixed first.
    let void = m.id();
    let fn_ty = m.id();
    let f32_ = m.id();
    let v4 = m.id();
    let u32_ = m.id();
    let three = m.id();
    let arr = m.id();
    let ptr_in_arr = m.id();
    let ptr_in_v4 = m.id();
    let ptr_out_v4 = m.id();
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
    m.op(15, &entry); // OpEntryPoint
    m.op(16, &[main, 22]); // Triangles
    m.op(16, &[main, 0, 1]); // Invocations 1
    m.op(16, &[main, 29]); // OutputTriangleStrip
    m.op(16, &[main, 26, 6]); // OutputVertices 6
    for &(input, output, location) in &rows {
        match location {
            None => {
                m.op(71, &[input, 11, 0]); // BuiltIn Position
                m.op(71, &[output, 11, 0]);
            }
            Some(at) => {
                m.op(71, &[input, 30, at]); // Location
                m.op(71, &[output, 30, at]);
            }
        }
    }
    m.op(19, &[void]);
    m.op(33, &[fn_ty, void]);
    m.op(22, &[f32_, 32]);
    m.op(23, &[v4, f32_, 4]);
    m.op(21, &[u32_, 32, 0]);
    m.op(43, &[u32_, three, 3]);
    m.op(28, &[arr, v4, three]);
    m.op(32, &[ptr_in_arr, 1, arr]); // Input
    m.op(32, &[ptr_in_v4, 1, v4]);
    m.op(32, &[ptr_out_v4, 3, v4]); // Output
    for (k, &id) in idx.iter().enumerate() {
        m.op(43, &[u32_, id, k as u32]);
    }
    for &(input, output, _) in &rows {
        m.op(59, &[ptr_in_arr, input, 1]); // OpVariable Input
        m.op(59, &[ptr_out_v4, output, 3]); // OpVariable Output
    }

    m.op(54, &[void, main, 0, fn_ty]); // OpFunction
    let label = m.id();
    m.op(248, &[label]);
    // Each row's three corners and its fourth.
    let mut corners: Vec<[u32; 4]> = Vec::with_capacity(rows.len());
    for &(input, _, _) in &rows {
        let mut v = [0u32; 4];
        for k in 0..3 {
            let at = m.id();
            m.op(65, &[ptr_in_v4, at, input, idx[k]]); // OpAccessChain
            v[k] = m.id();
            m.op(61, &[v4, v[k], at]); // OpLoad
        }
        let sum = m.id();
        m.op(129, &[v4, sum, v[0], v[2]]); // OpFAdd
        v[3] = m.id();
        m.op(131, &[v4, v[3], sum, v[1]]); // OpFSub
        corners.push(v);
    }
    for triangle in [[0usize, 1, 2], [0, 2, 3]] {
        for corner in triangle {
            for (row, &(_, output, _)) in rows.iter().enumerate() {
                m.op(62, &[output, corners[row][corner]]); // OpStore
            }
            m.op(218, &[]); // OpEmitVertex
        }
        m.op(219, &[]); // OpEndPrimitive
    }
    m.op(253, &[]); // OpReturn
    m.op(56, &[]); // OpFunctionEnd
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
}
