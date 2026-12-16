//! The NGG primitive export word (`exp prim`): GFX10/11 pack vertex index i
//! in bits [10i, 10i+9), its edge flag at bit 10i+9 and the null-primitive
//! flag at bit 31 (Mesa `ac_nir_pack_ngg_prim_exp_arg`). The index must not
//! take the edge flag as its tenth bit, and a null primitive must come out
//! degenerate rather than as a triangle over whatever indices it carries.

use victory_shader::native::{HwStage, MeshIo, NativeProgram, StageIo};

use super::sim::{self, Val};

const ENDPGM: u32 = 0xBF81_0000;
const SENDMSG_ALLOC: u32 = 0xBF90_0009;
/// `exp prim v0, off, off, off done` (target 20, en = 1).
const EXP_PRIM_V0: [u32; 2] = [0xF800_0941, 0x0000_0000];
/// `BuiltIn LocalInvocationIndex`.
const LOCAL_INVOCATION_INDEX: u32 = 29;

/// Translates a mesh program that allocates 4 vertices and 1 primitive and
/// exports `word` as lane 0's primitive, runs it as invocation 0 and returns
/// every `uvec3` the module left in a variable (the primitive index row).
fn exported(word: u32) -> Vec<[u32; 3]> {
    exported_with_limits(word, 4, 64)
}

fn exported_with_limits(word: u32, vertices: u32, threads: u32) -> Vec<[u32; 3]> {
    let code = [
        0xBEFC_03FF, // s_mov_b32 m0, literal
        (1 << 12) | vertices,
        SENDMSG_ALLOC,
        0x7E00_02FF, // v_mov_b32 v0, literal
        word,
        EXP_PRIM_V0[0],
        EXP_PRIM_V0[1],
        ENDPGM,
    ];
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let tr = crate::driver::translate_program(&program).expect("translates");
    assert!(
        crate::validate::validate(&tr.spirv).reason().is_none(),
        "invalid SPIR-V"
    );
    let outcome = sim::run_with(&tr.spirv, &[(LOCAL_INVOCATION_INDEX, Val::Int(0))]);
    let mut found = Vec::new();
    for val in outcome.vars.values() {
        let Val::Comp(rows) = val else { continue };
        if let Some(Val::Comp(first)) = rows.first()
            && let [Val::Int(a), Val::Int(b), Val::Int(c)] = first.as_slice()
        {
            found.push([*a, *b, *c]);
        }
    }
    found
}

fn pack(i: [u32; 3], edges: u32, null: bool) -> u32 {
    let mut w = i[0] | (i[1] << 10) | (i[2] << 20);
    for k in 0..3 {
        if edges & (1 << k) != 0 {
            w |= 1 << (10 * k + 9);
        }
    }
    if null {
        w |= 1 << 31;
    }
    w
}

#[test]
fn prim_export_indices_are_nine_bits_and_edge_flags_are_ignored() {
    assert_eq!(exported(pack([0, 1, 2], 0, false)), vec![[0, 1, 2]]);
    // Edge flags set on every vertex: read as index bit 9, each index would
    // be >= 512 and clamp to the last vertex (a spike toward vertex 3).
    assert_eq!(exported(pack([0, 1, 2], 0b111, false)), vec![[0, 1, 2]]);
    assert_eq!(exported(pack([3, 2, 1], 0b101, false)), vec![[3, 2, 1]]);
}

#[test]
fn a_null_primitive_is_degenerate() {
    let rows = exported(pack([0, 1, 2], 0, true));
    assert_eq!(rows.len(), 1);
    let [a, b, c] = rows[0];
    assert!(a == b && b == c, "null primitive drawn as {:?}", rows[0]);
}

#[test]
fn one_invalid_corner_discards_the_whole_primitive() {
    for invalid in [4, 511] {
        for corner in 0..3 {
            let mut indices = [0, 1, 2];
            indices[corner] = invalid;
            assert_eq!(exported(pack(indices, 0b101, false)), vec![[0; 3]]);
        }
    }
}

#[test]
fn a_vertex_without_a_writer_cannot_form_a_triangle() {
    let draw = |i| exported_with_limits(pack([0, 1, i], 0, false), 64, 32);
    assert_eq!(draw(31), vec![[0, 1, 31]]);
    assert_eq!(draw(32), vec![[0; 3]]);
}
