//! The two `VICTORY_PTR_CHECK` sites that were code without a refusal count:
//! the atomic and the half-width load. Both had the admission test and wrote no
//! tally, so a run's `pointer_refused` under-reported by every one of them.
//!
//! Kept out of `tests.rs` for the line cap, like `tests_ptr`, `tests_heap` and
//! the rest of this module's files.

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::{compute_module_with, count, validate};

/// Counts `OpFunctionCall`s targeting the `ptr_check_refused` helper (the
/// single function whose body holds `OpAtomicIAdd`).
fn refusal_calls(module: &[u8]) -> usize {
    let insts = parse(module).expect("valid module");
    let mut current_fn = None;
    let mut refused_fn = None;
    for i in &insts {
        if i.op == Op::Function as u32 {
            current_fn = i.operands.get(1).copied();
        } else if i.op == Op::FunctionEnd as u32 {
            current_fn = None;
        } else if i.op == Op::AtomicIAdd as u32 {
            refused_fn = current_fn;
        }
    }
    let Some(refused_fn) = refused_fn else {
        return 0;
    };
    insts
        .iter()
        .filter(|i| i.op == Op::FunctionCall as u32 && i.operands.get(2) == Some(&refused_fn))
        .count()
}

/// The atomic's refusal is counted: with `VICTORY_PTR_CHECK` on, an address
/// outside every imported range reaches no memory *and* bumps the table's
/// counter, so a report can name the count. Off, the module is the words it
/// always was.
#[test]
fn a_guarded_atomic_counts_its_refusal() {
    use super::tests_ptr::with_ptr_check;
    use victory_shader::native::{RootParam, RootType};
    let layout = || {
        vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }]
    };
    let emit = || {
        compute_module_with(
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
            layout(),
        )
    };
    let off = with_ptr_check(false, emit);
    let on = with_ptr_check(true, emit);
    assert_ne!(off, on, "the guard reaches the atomic path");
    // One `OpAtomicIAdd` in the `ptr_check_refused` helper, called twice:
    // the table read and the atomic itself both count refusals via
    // `OpFunctionCall`. `buffer_atomic_umin` stays one `OpAtomicUMin`.
    assert_eq!(count(&off, Op::AtomicIAdd), 0);
    assert_eq!(count(&on, Op::AtomicIAdd), 1);
    assert_eq!(refusal_calls(&on), 2);
    assert_eq!(count(&on, Op::AtomicUMin), 1);
}

/// The same for the half-width load: a `buffer_load_format_d16_*` outside
/// every imported range writes zero and counts the refusal, which the site did
/// not do before -- it had the admission test and no tally, so a run's
/// counter under-reported by every half-width read of a bad address.
#[test]
fn a_guarded_d16_load_counts_its_refusal() {
    use super::tests_ptr::with_ptr_check;
    use victory_shader::native::{RootParam, RootType};
    let layout = || {
        vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }]
    };
    let emit = || {
        super::typed_format::force(Some(false)); // the plain access under test, not the converting one
        let m = compute_module_with(
            &[
                0xBE84_0300, // s_mov_b32 s4, s0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
                0xFA00_0000,
                0x7E04_0280, // v_mov_b32 v2, 0
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xE20C_1000, // buffer_load_format_d16_xyzw v[4:5], v2, s[8:11], 0 offen
                0x8002_0402,
                0xBF81_0000, // s_endpgm
            ],
            8,
            layout(),
        );
        super::typed_format::force(None);
        m
    };
    let off = with_ptr_check(false, emit);
    let on = with_ptr_check(true, emit);
    assert_ne!(off, on, "the guard reaches the d16 load");
    // The table read and the half-width read both call the single
    // `ptr_check_refused` helper function.
    assert_eq!(count(&off, Op::AtomicIAdd), 0);
    assert_eq!(count(&on, Op::AtomicIAdd), 1);
    assert_eq!(refusal_calls(&on), 2);
    // The default: guarded, not counted. A count is an atomic on one word per
    // refused access, which serialized whole compute passes (`world-rel-69`).
    let uncounted = super::tests_ptr::with_guard(true, false, emit);
    assert_ne!(uncounted, off, "still guarded");
    assert_eq!(count(&uncounted, Op::AtomicIAdd), 0);
    assert_eq!(refusal_calls(&uncounted), 0);
}

/// Multiple guarded memory accesses share one `ptr_check_admits` loop helper
/// and one `ptr_check_refused` counter helper via `OpFunctionCall`.
#[test]
fn multiple_guarded_accesses_share_one_ptr_check_loop() {
    use super::tests_ptr::with_ptr_check;
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let on = with_ptr_check(true, || {
        compute_module_with(
            &[
                0xBE84_0300, // s_mov_b32 s4, s0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
                0xFA00_0000,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xF408_0302, // s_load_dwordx4 s[12:15], s[4:5], 0x10
                0xFA00_0010,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xBF81_0000, // s_endpgm
            ],
            4,
            layout,
        )
    });
    // Both `s_load_dwordx4` calls share one `guarded_load_4` helper, which
    // itself calls `ptr_check_admits` and `ptr_check_refused` once each.
    assert_eq!(count(&on, Op::LoopMerge), 1);
    assert_eq!(count(&on, Op::AtomicIAdd), 1);
    assert_eq!(refusal_calls(&on), 1);
    assert!(count(&on, Op::FunctionCall) >= 4);
}

/// A compute shader's 2D `image_store` bitcasts `i32` register words to `u32`
/// before `OpCompositeConstruct %v4uint` so `spirv-val` accepts it.
#[test]
fn an_image_store_compute_shader_validates() {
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
            0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E04_0280, // v_mov_b32 v2, 0
            0x7E06_0280, // v_mov_b32 v3, 0
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xF020_1F08, // image_store v[0:3], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
            0x0002_0004,
            0xBF81_0000, // s_endpgm
        ],
        8,
        layout,
    );
    if let Some(error) = validate(&module) {
        panic!("image_store module failed spirv-val: {error}");
    }
    // Both `%uint` (`VK_FORMAT_*_UINT`) and `%float` (`UNORM`/`SFLOAT`) branches
    // are emitted, selected by `UINT_IMAGE_BIT` in `s[rsrc + 6]`.
    assert_eq!(count(&module, Op::ImageWrite), 2);
}

/// `image_load`, `image_load_mip` (NSA), `image_load` with `a16`/`d16`, and
/// `image_get_resinfo` must emit `OpImage` + `OpImageFetch` (both `%uint` and
/// `%float` aliased Set 1 paths) / `OpImageQuerySizeLod` / `OpImageQueryLevels`
/// (never `OpImageSample*`).
#[test]
fn image_load_mip_a16_d16_and_resinfo_emit_fetch_and_query() { super::switch::off_in_this_test("VICTORY_BRANCH_FUSE");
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
            0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0281, // v_mov_b32 v1, 1
            0x7E04_0282, // v_mov_b32 v2, 2
            // image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
            0xF000_1F08,
            0x0002_0400,
            // image_load v[8:9], v0, s[8:15] dmask:0x7 dim:SQ_RSRC_IMG_2D unorm a16 d16
            0xF000_1708,
            0xC002_0800,
            // image_load_mip v10, [v0,v1,v2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
            0xF004_110A,
            0x0002_0A00,
            0x0000_0201,
            // image_get_resinfo v[12:15], v2, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
            0xF038_1F08,
            0x0002_0C02,
            0xBF81_0000, // s_endpgm
        ],
        16,
        layout,
    );
    if let Some(error) = validate(&module) {
        panic!("image_load/resinfo module failed spirv-val: {error}");
    }
    // 3 image_load* x 2 (%uint + %float branches) + 1 image_get_resinfo = 7 OpImage, 6 OpImageFetch.
    assert_eq!(count(&module, Op::Image), 7);
    assert_eq!(count(&module, Op::ImageFetch), 6);
    assert_eq!(count(&module, Op::ImageQuerySizeLod), 1);
    assert_eq!(count(&module, Op::ImageQueryLevels), 1);
    assert_eq!(count(&module, Op::ImageSampleExplicitLod), 0);
    assert_eq!(count(&module, Op::ImageSampleImplicitLod), 0);
}

/// Combined `image_load` + `image_store` (including NSA 2D coordinates) emits
/// aliased `%uint` and `%float` `OpTypeImage` declarations on Set 1 and Set 2
/// and validates cleanly with `spirv-val`.
#[test]
fn uint_and_float_image_load_store_with_nsa_validates() {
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
            0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0281, // v_mov_b32 v1, 1
            // image_load v2, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
            0xF000_1108,
            0x0002_0200,
            // image_store v[2:5], [v0,v1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm (NSA)
            0xF020_1F0A,
            0x0002_0200,
            0x0000_0001,
            0xBF81_0000, // s_endpgm
        ],
        8,
        layout,
    );
    if let Some(error) = validate(&module) {
        panic!("uint/float image_load + NSA image_store failed spirv-val: {error}");
    }
    // 4 distinct OpTypeImage declarations: Set 1 float/uint + Set 2 float/uint.
    assert_eq!(count(&module, Op::TypeImage), 4);
    assert_eq!(count(&module, Op::ImageFetch), 2);
    assert_eq!(count(&module, Op::ImageWrite), 2);
}

/// 3D and 1D `image_load`, `image_load_mip`, `image_get_resinfo`, and
/// `image_store` emit aliased `Dim::ThreeD` / `Dim::OneD` arrays on Set 1 and
/// Set 2 with matching `ivec3` / `i32` coords and `Sampled1D` / `Image1D`,
/// validating cleanly with `spirv-val`.
#[test]
fn image_load_store_and_resinfo_3d_and_1d_validate() {
    // The synthetic program never reads the resinfo result registers; with
    // pure_dce_op sweeping dead OpImageQuerySizeLod, turn it off to assert emission.
    super::switch::off_in_this_test("VICTORY_GUARD_COALESCE"); for s in ["VICTORY_LATE_FOLD", "VICTORY_MESH_OPT_V2", "VICTORY_COMPUTE_SLIM", "VICTORY_CULL_MESH_SLIM"] { super::switch::off_in_this_test(s); }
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
            0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0281, // v_mov_b32 v1, 1
            0x7E04_0282, // v_mov_b32 v2, 2
            0x7E06_0283, // v_mov_b32 v3, 3
            // image_load v[4:7], v[0:2], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D unorm
            0xF000_1F10,
            0x0002_0400,
            // image_load_mip v8, v[0:3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_3D unorm
            0xF004_1110,
            0x0002_0800,
            // image_store v[4:7], v[0:2], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D unorm
            0xF020_1F10,
            0x0002_0400,
            // image_get_resinfo v[12:15], v3, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D unorm
            0xF038_1F10,
            0x0002_0C03,
            // image_load v9, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm
            0xF000_1100,
            0x0002_0900,
            // image_store v[4:7], v0, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D unorm
            0xF020_1F00,
            0x0002_0400,
            // image_get_resinfo v[16:19], v3, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D unorm
            0xF038_1F00,
            0x0002_1003,
            0xBF81_0000, // s_endpgm
        ],
        20,
        layout,
    );
    if let Some(error) = validate(&module) {
        panic!("3D/1D image_load/store/resinfo failed spirv-val: {error}");
    }
    // 3 image_load* x 2 + 2 resinfo = 8 OpImage, 6 OpImageFetch, 4 OpImageWrite, 2 resinfo queries.
    assert_eq!(count(&module, Op::ImageFetch), 6);
    assert_eq!(count(&module, Op::ImageWrite), 4);
    assert_eq!(count(&module, Op::ImageQuerySizeLod), 2);
}

/// `s_ff1_i32_b64 s50, exec` and `s_bcnt1_i32_b64 s51, exec` must ballot the
/// per-lane `EXEC` mask across the host subgroup so Wave 0 and Wave 1 both
/// elect their real first active lane and count active lanes accurately.
#[test]
fn s_ff1_and_s_bcnt1_on_exec_use_subgroup_ballot() {
    let module = compute_module_with(
        &[
            0xBEB2_147E, // s_ff1_i32_b64 s50, exec
            0xBEB3_107E, // s_bcnt1_i32_b64 s51, exec
            0xBF81_0000, // s_endpgm
        ],
        4,
        Vec::new(),
    );
    if let Some(error) = validate(&module) {
        panic!("s_ff1/s_bcnt1 on exec failed spirv-val: {error}");
    }
    assert_eq!(count(&module, Op::GroupNonUniformBallot), 2);
    assert_eq!(count(&module, Op::GroupNonUniformBallotBitCount), 1);
}

/// Regression (#140): when `s_load_dwordx4 s[0:3], s[heap], s0` overwrites `s0`
/// in place after `s_lshl_b32 s0, s0, 5`, a subsequent `buffer_load_dword`
/// using `s[0:3]` must resolve the table offset from the un-clobbered SSA
/// snapshot variable rather than reloading the overwritten `s0` register.
#[test]
fn table_dynamic_offset_survives_in_place_s_load_clobber() {
    super::switch::off_in_this_test("VICTORY_SPIRV_MEM2REG");
    use victory_shader::ir::Reg;
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    let words: [u32; 11] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE80_0383, // s_mov_b32 s0, 3
        0x8F00_8500, // s_lshl_b32 s0, s0, 5
        0xF408_0002, // s_load_dwordx4 s[0:3], s[4:5], s0
        0x0000_0000,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0280, // v_mov_b32 v1, 0
        0xE030_1000, // buffer_load_dword v2, v1, s[0:3], 0 offen
        0x8000_0201,
        0xBF81_0000, // s_endpgm
    ];
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, regs) = crate::driver::translate_with_registers(&program).expect("translates");
    if let Some(error) = validate(&module) {
        panic!("clobbered-offset module failed spirv-val: {error}");
    }
    let s0_var = regs
        .iter()
        .find(|(r, _)| *r == Reg::S(0))
        .map(|(_, id)| *id)
        .expect("s0 variable exists");
    let insts = parse(&module).expect("valid module");
    // The dynamic offset from `s_lshl_b32 s0, s0, 5` is captured into a
    // dedicated snapshot variable distinct from `s0_var` (`stores == 2`:
    // zero-init + snapshot store). `s0_var` itself is overwritten by
    // `s_load_dwordx4` and must NOT be loaded after its final (clobber) store.
    // Either the snapshot variable is loaded >= 2 times (`reg_opt=0`) or
    // `reg_opt` forwards the captured shift SSA value directly to both
    // `s_load_dwordx4` and `buffer_load_dword`'s table resolve.
    let mut load_counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut store_counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut last_s0_store: Option<usize> = None;
    let mut last_s0_load: Option<usize> = None;
    let lshl_defs: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == Op::ShiftLeftLogical as u32)
        .map(|i| i.operands[1])
        .collect();
    for (idx, i) in insts.iter().enumerate() {
        if i.op == Op::Load as u32 {
            let var = i.operands[2];
            *load_counts.entry(var).or_default() += 1;
            if var == s0_var {
                last_s0_load = Some(idx);
            }
        } else if i.op == Op::Store as u32 {
            let var = i.operands[0];
            *store_counts.entry(var).or_default() += 1;
            if var == s0_var {
                last_s0_store = Some(idx);
            }
        }
    }
    if let (Some(clobber_idx), Some(reload_idx)) = (last_s0_store, last_s0_load) {
        assert!(
            reload_idx < clobber_idx,
            "s0 ({s0_var}) was reloaded at inst {reload_idx} after clobber store at {clobber_idx}"
        );
    }
    let has_unforwarded_snapshot = load_counts
        .iter()
        .any(|(&var, &loads)| var != s0_var && loads >= 2 && store_counts.get(&var) == Some(&2));
    let has_forwarded_snapshot = insts.iter().any(|i| {
        i.op == Op::Store as u32
            && i.operands[0] != s0_var
            && store_counts.get(&i.operands[0]) == Some(&2)
            && lshl_defs.contains(&i.operands[1])
            && insts
                .iter()
                .filter(|u| {
                    u.op != Op::ShiftLeftLogical as u32
                        && u.op != Op::Store as u32
                        && u.operands.contains(&i.operands[1])
                })
                .count()
                >= 2
    });
    assert!(
        has_unforwarded_snapshot || has_forwarded_snapshot,
        "expected a dedicated snapshot variable/SSA shift distinct from s0 ({s0_var}), loads={load_counts:?}, stores={store_counts:?}"
    );
}

/// DXC's `WaveActiveCountBits(true)` inside `if (WaveIsFirstLane())` saves
/// `EXEC` via `s_mov_b64 s[48:49], exec` before narrowing `EXEC`, then runs
/// `s_bcnt1_i32_b64 s48, s[48:49]` inside the 1-lane branch. The ballot count
/// must be captured at the `s_mov_b64` write site rather than popcounting the
/// per-lane `0`/`1` boolean.
#[test]
fn s_bcnt1_on_saved_exec_uses_pre_narrowed_ballot() {
    let module = compute_module_with(
        &[
            0xBEB0_047E, // s_mov_b64 s[48:49], exec
            0xBEB0_1030, // s_bcnt1_i32_b64 s48, s[48:49]
            0xBF81_0000, // s_endpgm
        ],
        4,
        Vec::new(),
    );
    if let Some(error) = validate(&module) {
        panic!("s_bcnt1 on saved exec failed spirv-val: {error}");
    }
    // The wave's word is balloted once where the mask is written (`mask_words.rs`) and
    // counted by its two dwords.
    assert_eq!(count(&module, Op::GroupNonUniformBallot), 1);
    assert_eq!(count(&module, Op::BitCount), 2);
}

/// `v_cmp_ne_u32 vcc, 0, v0` followed by `s_bcnt1_i32_b64 s46, vcc` (used by
/// culling/classification shaders such as `CS_ProjDecalClassify`) must count
/// active matching lanes via subgroup ballot rather than popcounting `0`/`1`.
#[test]
fn s_bcnt1_on_v_cmp_vcc_uses_subgroup_ballot() {
    let module = compute_module_with(
        &[
            0x7D94_0080, // v_cmp_ne_u32 vcc, 0, v0
            0xBEAE_106A, // s_bcnt1_i32_b64 s46, vcc
            0xBF81_0000, // s_endpgm
        ],
        4,
        Vec::new(),
    );
    if let Some(error) = validate(&module) {
        panic!("s_bcnt1 on v_cmp vcc failed spirv-val: {error}");
    }
    // The wave's word is balloted once where the mask is written (`mask_words.rs`) and
    // counted by its two dwords.
    assert_eq!(count(&module, Op::GroupNonUniformBallot), 1);
    assert_eq!(count(&module, Op::BitCount), 2);
}

/// An `s_load_dwordx8` emits a single `guarded_load_8` helper call (one
/// `ptr_check_admits` check for all 32 bytes) rather than two `guarded_load_4`
/// calls, and validates cleanly with `spirv-val`.
#[test]
fn s_load_dwordx8_uses_single_guarded_load_8_call() {
    use super::tests_ptr::with_ptr_check;
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let on = with_ptr_check(true, || {
        compute_module_with(
            &[
                0xBE84_0300, // s_mov_b32 s4, s0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
                0xFA00_0000,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xBF81_0000, // s_endpgm
            ],
            4,
            layout,
        )
    });
    if let Some(error) = validate(&on) {
        panic!("guarded_load_8 module failed spirv-val: {error}");
    }
    // 1 call to `guarded_load_8` in main + 1 call to `ptr_check_admits` + 1 call to `ptr_check_refused` = 3.
    assert_eq!(count(&on, Op::FunctionCall), 3);
}

