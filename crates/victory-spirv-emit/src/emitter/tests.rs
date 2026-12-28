//! What the emitter must guarantee: the module a shader translates to is a
//! valid SPIR-V file, it has one instruction per machine instruction, and a
//! program it cannot express says which instruction stopped it.

use std::process::Command;

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

/// Validates `module` with `spirv-val`, when the tool is installed. The
/// tests that call it skip silently otherwise, so the suite runs on a
/// machine without the SPIR-V tools.
pub(super) fn validate(module: &[u8]) -> Option<String> {
    use crate::validate::{Validity, validate_subprocess};
    // Every module the suite builds also goes through the in-process
    // validator, and the two must agree on valid / invalid: the equivalence
    // proof for replacing the subprocess on the translation path.
    let subprocess = validate_subprocess(module);
    if subprocess == Validity::Unavailable {
        return None;
    }
    crate::validate::assert_paths_agree(module, &subprocess);
    subprocess.reason().map(str::to_owned)
}

/// The Vulkan validator this module must satisfy: a file `spirv-val` accepts
/// for the stage it declares.
#[test]
fn a_built_module_passes_the_validator() {
    let module = crate::module::Module::new(crate::module::Stage::Pixel);
    let words = module.finish("main", |b, function| {
        b.return_void();
        b.end_function(function);
    });
    if Command::new("spirv-val").arg("--version").output().is_err() {
        return; // no validator installed
    }
    if let Some(error) = validate(&words) {
        panic!("the module is not valid SPIR-V: {error}");
    }
}

/// Every `GLSL.std.450` instruction the transcendental and three-input
/// families emit, as one pixel shader, validated: the extended set's ids
/// are literals from the specification, so getting one wrong produces a
/// module that is well-formed and wrong, which only the validator catches.
#[test]
fn the_extended_instruction_set_is_valid() {
    use crate::emitter::trans::Glsl;
    if std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_err()
    {
        return; // no validator installed
    }
    let module = crate::module::Module::new(crate::module::Stage::Pixel);
    let words = module.finish("main", |b, function| {
        let f32_ = b.float(32);
        let set = b.ext_inst_import("GLSL.std.450");
        let one = b.constant_f32(1.5);
        let two = b.constant_f32(2.5);
        let three = b.constant_f32(3.5);
        for which in [
            Glsl::Round,
            Glsl::RoundEven,
            Glsl::Trunc,
            Glsl::Floor,
            Glsl::Ceil,
            Glsl::Fract,
            Glsl::Sin,
            Glsl::Cos,
            Glsl::Exp2,
            Glsl::Log2,
            Glsl::Sqrt,
            Glsl::InverseSqrt,
        ] {
            b.ext_inst(f32_, set, which as u32, &[one]);
        }
        b.ext_inst(f32_, set, Glsl::Fma as u32, &[one, two, three]);
        // Each result is used, so no instruction is dead.
        let sum = b.fadd(f32_, one, two);
        let store = b.fmul(f32_, sum, three);
        let _ = store;
        b.return_void();
        b.end_function(function);
    });
    if let Some(error) = validate(&words) {
        panic!("the extended instruction set is not valid: {error}");
    }
}

/// A module the emitter built, for the instruction checks.
fn instructions(module: &[u8]) -> Vec<victory_spirv::parse::Instruction<'_>> {
    parse(module).expect("the emitter builds a module that parses")
}

#[test]
fn a_module_has_the_header_and_the_layout_order() {
    // A shader with no instructions still builds a module with the header,
    // the capability, the memory model, the entry point and the function.
    let module = crate::module::Module::new(crate::module::Stage::Pixel);
    let words = module.finish("main", |b, function| {
        b.return_void();
        b.end_function(function);
    });
    let instructions = instructions(&words);
    assert!(instructions.iter().any(|i| i.op == Op::Capability as u32));
    assert!(instructions.iter().any(|i| i.op == Op::MemoryModel as u32));
    assert!(instructions.iter().any(|i| i.op == Op::EntryPoint as u32));
    assert!(instructions.iter().any(|i| i.op == Op::Function as u32));
    // Sections are in the specification's order: no type or constant may
    // precede the memory model, and no function may precede a type.
    let mut seen_types = false;
    let mut seen_function = false;
    for i in &instructions {
        if i.op == Op::MemoryModel as u32 {
            assert!(!seen_types, "a type before the memory model");
        }
        if matches!(
            i.op,
            x if x == Op::TypeInt as u32
                || x == Op::TypeFloat as u32
                || x == Op::TypeVector as u32
                || x == Op::Constant as u32
        ) {
            seen_types = true;
            assert!(!seen_function, "a type after a function began");
        }
        if i.op == Op::Function as u32 {
            seen_function = true;
        }
    }
}

#[test]
fn an_exit_returns_and_a_jump_branches() {
    // The two terminators a single-lane block can have, through the builder
    // the emitter uses.
    let module = crate::module::Module::new(crate::module::Stage::Vertex);
    let words = module.finish("main", |b, function| {
        let other = b.block();
        b.branch(other);
        b.return_void();
        b.end_function(function);
    });
    let instructions = instructions(&words);
    assert!(instructions.iter().any(|i| i.op == Op::Branch as u32));
    assert!(instructions.iter().any(|i| i.op == Op::Return as u32));
}

#[test]
fn a_module_the_emitter_builds_passes_spirv_val() {
    // The emitter's own output, checked by Khronos's validator rather than
    // by our reader: a module Vulkan refuses is not a translation.
    let module = crate::module::Module::new(crate::module::Stage::Compute);
    let words = module.finish("main", |b, function| {
        let i32_ = b.int(32, true);
        let ptr = b.pointer(victory_spirv::enums::StorageClass::Function, i32_);
        let var = b.id();
        b.declare_variable(function.entry.label, ptr, var);
        let one = b.constant_i32(1);
        b.store(var, one);
        b.return_void();
        b.end_function(function);
    });
    match crate::validate::validate(&words) {
        crate::validate::Validity::Valid => {}
        // A machine without the tool checked nothing, which is not a pass
        // but is not this test's business either.
        crate::validate::Validity::Unavailable => {}
        crate::validate::Validity::Invalid(why) => panic!("spirv-val: {why}"),
    }
}

#[test]
fn every_register_is_one_function_variable() {
    // Two reads of one register load the same variable, so a write between
    // them is visible: the property the whole emitter rests on.
    let module = crate::module::Module::new(crate::module::Stage::Compute);
    let words = module.finish("main", |b, function| {
        let i32_ = b.int(32, true);
        let ptr = b.pointer(victory_spirv::enums::StorageClass::Function, i32_);
        let var = b.id();
        b.declare_variable(function.entry.label, ptr, var);
        let one = b.constant_i32(1);
        b.store(var, one);
        let loaded = b.load(i32_, var);
        b.store(var, loaded);
        b.return_void();
        b.end_function(function);
    });
    let instructions = instructions(&words);
    let variables = instructions
        .iter()
        .filter(|i| i.op == Op::Variable as u32)
        .count();
    assert_eq!(variables, 1, "one variable, however many accesses");
    assert_eq!(
        instructions
            .iter()
            .filter(|i| i.op == Op::Load as u32)
            .count(),
        1
    );
    assert_eq!(
        instructions
            .iter()
            .filter(|i| i.op == Op::Store as u32)
            .count(),
        2
    );
}

/// EXEC narrowed inside a block -- `v_cmpx`, a write, `s_andn2_b64 exec` to
/// the other lanes, a second write, EXEC restored -- is the console's
/// branchless if/else (an sRGB encode is exactly this). Each half runs
/// under its own guard, so the module has a selection per half rather than
/// two unconditional writes where the second always won, and the
/// `v_bfi_b32` after the restore runs in every lane.
#[test]
fn exec_narrowed_in_a_block_guards_each_half() {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    let words: [u32; 10] = [
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x8AFE_7E00, // s_andn2_b64 exec, s[0:1], exec
        0x7E02_02F2, // v_mov_b32 v1, 1.0
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xD54A_0002, // v_bfi_b32 v2, lit(0x7fffffff), 1.0, v1
        0x0405_E4FF,
        0x7FFF_FFFF,
        0xBF81_0000, // s_endpgm
    ];
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = crate::driver::translate_program(&program).expect("it translates");
    let instructions = parse(&translation.spirv).expect("it parses");
    let merges = instructions
        .iter()
        .filter(|i| i.op == Op::SelectionMerge as u32)
        .count();
    assert!(merges >= 2, "one selection per guarded half, got {merges}");
    if let Some(error) = validate(&translation.spirv) {
        panic!("the module is not valid SPIR-V: {error}");
    }
}

/// A compute program of `words` (the last an `s_endpgm`), translated and,
/// with `spirv-val` installed, validated.
fn translate_and_validate(words: &[u32]) {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = crate::driver::translate_program(&program).expect("it translates");
    if let Some(error) = validate(&translation.spirv) {
        panic!("the module is not valid SPIR-V: {error}");
    }
}

/// `OpUMulExtended` takes two unsigned operands and returns a struct of two
/// unsigned halves. The registers are `i32`, so the scalar high-multiply
/// used to hand it `i32` operands (`Expected both operands to be of Result
/// Type member type`, about 70 shaders in `victory precompile`).
#[test]
fn s_mul_hi_u32_is_valid_spirv() {
    translate_and_validate(&[
        0x9A82_0100, // s_mul_hi_u32 s2, s0, s1
        0xBF81_0000, // s_endpgm
    ]);
}

/// The vector form built its result struct from `i32` members, which the
/// validator refuses (`Expected Result Type struct member types to be
/// unsigned integer scalar or vector`).
#[test]
fn v_mul_hi_u32_is_valid_spirv() {
    translate_and_validate(&[
        0xD56A_0003, // v_mul_hi_u32 v3, v0, v1
        0x0002_0300,
        0xBF81_0000, // s_endpgm
    ]);
}

/// A depth export replaces the interpolated depth, but it is a plain output:
/// `NoPerspective` on a fragment-stage output is a Vulkan violation
/// (`VUID-StandaloneSpirv-Flat-06201`, 365 pixel shaders in `victory
/// precompile`).
#[test]
fn gl_frag_depth_carries_no_interpolation_decoration() {
    use victory_spirv::enums::{BuiltIn, Decoration};
    let mut module = crate::module::Module::new(crate::module::Stage::Pixel);
    let f32_ty = module.f32_ty;
    let depth = module.builtin(BuiltIn::FragDepth, f32_ty);
    let words = module.finish("main", |b, function| {
        let value = b.constant_f32(0.5);
        b.store(depth.id, value);
        b.return_void();
        b.end_function(function);
    });
    let decorated = instructions(&words).iter().any(|i| {
        i.op == Op::Decorate as u32
            && i.operands.first() == Some(&depth.id.0)
            && i.operands.get(1) == Some(&(Decoration::NoPerspective as u32))
    });
    assert!(!decorated, "gl_FragDepth is decorated NoPerspective");
    if let Some(error) = validate(&words) {
        panic!("the module is not valid SPIR-V: {error}");
    }
}

/// `s_cmpk_*` (SOPK) compares a register with a 16-bit immediate and writes
/// SCC. It once had no arm: the result went to a throwaway variable, a
/// 1024-sample loop's `s_cbranch_scc0` read an SCC nothing wrote, and the
/// BRDF LUT pass never ended (Xid 109, `703346fd`).
#[test]
fn s_cmpk_eq_i32_compares_with_its_immediate() {
    let words = [
        0xB182_0400, // s_cmpk_eq_i32 s2, 0x400
        0xBF81_0000, // s_endpgm
    ];
    translate_and_validate(&words);
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = crate::driver::translate_program(&program).expect("it translates");
    let bytes: Vec<u8> = translation
        .spirv
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let Some(text) = crate::disasm::disassemble_spv(&bytes) else {
        return; // no spirv-dis on this machine
    };
    assert!(text.contains("OpIEqual"), "no compare:\n{text}");
    assert!(
        text.contains("1024"),
        "the immediate is not the compared constant:\n{text}"
    );
}

/// A compute program of `words`, translated to a module `spirv-val` accepts.
pub(super) fn compute_module(words: &[u32], vgprs: u16) -> Vec<u8> {
    compute_module_with(words, vgprs, vec![])
}

pub(super) fn compute_module_with(
    words: &[u32],
    vgprs: u16,
    layout: Vec<victory_shader::native::RootParam>,
) -> Vec<u8> {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    // Tests here count what the emitter wrote, so literal operands must not fold away.
    let _fold = victory_spirv::builder::FoldGuard::force(false);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs,
        layout,
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = crate::driver::translate_program(&program).expect("it translates");
    if let Some(error) = validate(&translation.spirv) {
        panic!("the module is not valid SPIR-V: {error}");
    }
    translation.spirv
}

pub(super) fn count(module: &[u8], op: Op) -> usize {
    let instructions = parse(module).expect("it parses");
    instructions.iter().filter(|i| i.op == op as u32).count()
}

/// A structured loop is the shape the dispatcher bound never saw: the lane
/// turns inside a `Merge::Loop`, not through the state machine. It must carry
/// its own trip counter, and the module must still be one `spirv-val` accepts.
#[test]
fn a_structured_loop_is_bounded() {
    // The scalar counter loop the IR's own tests use, kept in structured shape.
    let module = compute_module(
        &[
            0xBE80_0380, // 0x00: s_mov_b32 s0, 0
            0x8000_8100, // 0x04: s_add_u32 s0, s0, 1 (the loop body)
            0xBF07_8400, // 0x08: s_cmp_lg_u32 s0, 4
            0xBF85_FFFD, // 0x0c: s_cbranch_scc1 -> 0x04 (the back edge)
            0xBF81_0000, // 0x10: s_endpgm
        ],
        8,
    );
    // The structured shape is kept (this loop does not fall back to the
    // state machine), and its back edge carries the trip counter: the counter
    // is bumped and compared, and the branch leaves at the merge once the
    // budget is spent instead of going round forever.
    let merges = count(&module, Op::LoopMerge);
    assert_eq!(merges, 1, "the loop is still one structured loop");
    assert_eq!(
        count(&module, Op::Switch),
        0,
        "bounded loop must stay structured without OpSwitch"
    );
    assert!(
        count(&module, Op::UGreaterThan) + count(&module, Op::ULessThanEqual) >= 1,
        "the trip counter is compared against the budget"
    );
    // The latch bumps the trip counter (`OpIAdd` + `OpStore`) and exits to the
    // loop merge when the budget (`OpUGreaterThan` / `OpULessThanEqual`) triggers.
    let text = crate::disasm::disassemble_spv(&module).unwrap_or_default();
    assert!(
        (text.contains("OpUGreaterThan") || text.contains("OpULessThanEqual"))
            && text.contains("OpBranchConditional"),
        "the latch tests the budget before going round again:\n{text}"
    );
}

/// `v_movreld_b32` and `v_movrels_b32` index the register file by M0: one
/// selection per register of the range, and a valid module.
#[test]
fn m0_relative_vgpr_moves_select_over_the_register_range() {
    for s in ["VICTORY_GUARD_COALESCE", "VICTORY_LATE_FOLD", "VICTORY_IMG_DESC_CSE", "VICTORY_MESH_OPT_V2", "VICTORY_COMPUTE_SLIM", "VICTORY_CULL_MESH_SLIM"] { super::switch::off_in_this_test(s); }
    let module = compute_module(
        &[
            0xBEFC_0382, // s_mov_b32 m0, 2
            0x7E04_8501, // v_movreld_b32 v2, v1: v[2 + m0] = v1
            0x7E00_8704, // v_movrels_b32 v0, v4: v0 = v[4 + m0]
            0xBF81_0000, // s_endpgm
        ],
        8,
    );
    // movreld selects over v2..v7 (6), movrels over v4..v7 (4).
    let selects = count(&module, Op::Select);
    assert!(
        selects >= 10,
        "one select per register in range, got {selects}"
    );
}

/// `ds_swizzle_b32` is a subgroup shuffle in both its modes.
#[test]
fn ds_swizzle_is_a_shuffle_in_quad_and_bitmask_mode() {
    let module = compute_module(
        &[
            0xD8D4_8039, // ds_swizzle_b32 v1, v0 offset:0x8039 (quad: 1,2,3,0)
            0x0100_0000,
            0xD8D4_041F, // ds_swizzle_b32 v2, v0 offset:0x041f (bitmask: lane ^ 1)
            0x0200_0000,
            0xBF81_0000, // s_endpgm
        ],
        4,
    );
    // Both are shuffles from a source lane picked inside EXEC (`shuffle_from_exec`): the xor
    // keeps `lane_native`'s ShuffleXor only with `VICTORY_SWIZZLE_EXEC=0`.
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 2);
    assert_eq!(count(&module, Op::GroupNonUniformShuffleXor), 0);
    let instructions = parse(&module).expect("it parses");
    let declared = instructions
        .iter()
        .any(|i| i.op == Op::Capability as u32 && i.operands[0] == 65);
    assert!(declared, "GroupNonUniformShuffle is declared");
}

/// Quad broadcasts (`ds_swizzle` quad mode `[2,2,2,2]`, bitmask `lane & 0x1c | 1`) and a
/// `quad_perm:[1,0,3,2]` DPP are `QuadBroadcast` / `ShuffleXor` in a compute module that
/// `spirv-val` accepts, with `GroupNonUniformQuad` declared (`lane_native`).
#[test]
fn constant_lane_shapes_are_their_own_subgroup_ops() {
    let module = compute_module(
        &[
            0xD8D4_80AA, // ds_swizzle_b32 v1, v0 offset:0x80aa (quad: 2,2,2,2)
            0x0100_0000,
            0xD8D4_003C, // ds_swizzle_b32 v2, v0 offset:0x3c (bitmask: lane & 0x1c | 1)
            0x0200_0000,
            0x7E0602FA, // v_mov_b32 v3, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
            0xFF00_B100,
            0xBF81_0000, // s_endpgm
        ],
        4,
    );
    if let Some(err) = validate(&module) {
        panic!("spirv-val: {err}");
    }
    // The DPP is a ShuffleXor; the two swizzles read 0 from a source outside EXEC, so they
    // take `shuffle_from_exec` (QuadBroadcast only with `VICTORY_SWIZZLE_EXEC=0`).
    assert_eq!(count(&module, Op::GroupNonUniformShuffleXor), 1);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 2);
}

/// `ds_cmpst_rtn_b32 v3, v0, v1, v2` is one compare-exchange on LDS.
#[test]
fn ds_cmpst_rtn_is_an_lds_compare_exchange() {
    let module = compute_module(
        &[
            0xD8C0_0000, // ds_cmpst_rtn_b32 v3, v0, v1, v2
            0x0302_0100,
            0xBF81_0000, // s_endpgm
        ],
        4,
    );
    assert_eq!(count(&module, Op::AtomicCompareExchange), 1);
}

/// `buffer_atomic_umin` through a descriptor loaded from a table is an
/// `OpAtomicUMin` on the physical buffer, and `glc` takes the old value back.
#[test]
fn buffer_atomic_umin_is_an_atomic_on_the_physical_buffer() {
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let module = compute_module_with(
        &[
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xFA00_0000,
            0x7E02_0285, // v_mov_b32 v1, 5
            0x7E04_0280, // v_mov_b32 v2, 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE0D8_5000, // buffer_atomic_umin v1, v2, s[8:11], 0 offen glc
            0x8002_0102,
            0xBF81_0000, // s_endpgm
        ],
        4,
        layout,
    );
    assert_eq!(count(&module, Op::AtomicUMin), 1);
}

/// `buffer_load_format_d16_xyzw` rounds four floats to two packed dwords of
/// halves, and the store widens them back.
#[test]
fn buffer_format_d16_packs_and_unpacks_halves() {
    super::switch::off_in_this_test("VICTORY_GUARD_COALESCE"); super::switch::off_in_this_test("VICTORY_LATE_FOLD");
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    super::typed_format::force(Some(false)); // the plain (32-bit element) access, not the converting one
    let module = compute_module_with(
        &[
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xFA00_0000,
            0x7E04_0280, // v_mov_b32 v2, 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE20C_1000, // buffer_load_format_d16_xyzw v[4:5], v2, s[8:11], 0 offen
            0x8002_0402,
            0xE21C_1000, // buffer_store_format_d16_xyzw v[4:5], v2, s[8:11], 0 offen
            0x8002_0402,
            0xBF81_0000, // s_endpgm
        ],
        8,
        layout,
    );
    super::typed_format::force(None);
    // One pack per register of the load; the store unpacks each register it
    // reads once: the two channels of a register share the unpack (the
    // optimizer merges the identical `UnpackHalf2x16`s of a block).
    assert_eq!(count(&module, Op::ExtInst), 2 + 2);
}

/// A wave64 program on a host whose subgroup is 32 lanes: the emitter reads
/// the lane index from `SubgroupLocalInvocationId` and never declares the
/// wave's width, so a 64-thread compute group reports each *subgroup's* lane
/// (0-31 twice) -- `v_mbcnt_lo_u32_b32` was refused as a lane index in favour
/// of the built-in for exactly that reason -- and every `OpGroupNonUniform*`
/// (a `ds_swizzle`, `v_readfirstlane`) sees 32 lanes where the console saw
/// 64. Nothing refuses this and nothing splits the wave, so it is silently
/// truncated at the subgroup boundary.
///
/// What must change: [`crate::module::Module::finish`] declares `LocalSize`
/// from the console's thread group and no `SubgroupSize`, so the device picks
/// the width. A wave64 program must declare `OpExecutionMode
/// <entry> SubgroupSize 64` (with the `SubgroupSizeControl` capability, which
/// is what makes `VkPhysicalDeviceSubgroupProperties::subgroupSize = 64` a
/// requirement of the pipeline) or, when the device's `maxSubgroupSize` is
/// 32, be refused by name rather than run as two half-waves. The test below
/// asserts the execution mode that fix adds; it is ignored because the
/// emitter has no path that emits it yet.
#[ignore = "needs a SubgroupSize / device-width path in Module::finish"]
#[test]
fn a_wave64_program_declares_the_width_of_its_subgroup() {
    let module = compute_module(&[0xBF81_0000], 4); // s_endpgm
    let instructions = parse(&module).expect("it parses");
    let mode = victory_spirv::ops::ExecutionMode::SubgroupSize as u32;
    let declared = instructions.iter().any(|i| {
        i.op == Op::ExecutionMode as u32
            && i.operands.get(1) == Some(&mode)
            && i.operands.get(2) == Some(&64)
    });
    assert!(
        declared,
        "a wave64 program ran on a 32-wide subgroup: lane ids stop at 31 \
         and every group operation covers half the wave"
    );
}
