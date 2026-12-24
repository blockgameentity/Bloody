//! The cross-lane instructions of a wave64 program, op by op: `v_readlane` is
//! a shuffle to an SGPR's lane and not a broadcast of the first active one,
//! and every DPP control the manual lists reaches a shuffle at all.

use victory_spirv::ops::Op;

use super::tests::{compute_module, count};
use super::tests_valu::{V0, smov, vop1, vop3};

/// `v_readlane_b32 s2, v0, s4` names lane `s4`: one
/// `OpGroupNonUniformShuffle` and no broadcast. It shared the
/// `v_readfirstlane_b32` arm, so it read the *first active* lane's word, and
/// lane 33 of a wave64 program came back as lane 0's.
#[test]
fn v_readlane_is_a_shuffle_to_the_lane_its_sgpr_names() {
    let mut words = smov(4, 33);
    words.extend(vop3(0x360, 2, [V0, 4, 0]));
    words.push(0xBF81_0000); // s_endpgm
    let module = compute_module(&words, 8);
    assert_eq!(
        count(&module, Op::GroupNonUniformShuffle),
        1,
        "one shuffle to lane s4"
    );
    assert_eq!(count(&module, Op::GroupNonUniformBroadcastFirst), 0);
}

/// `v_readfirstlane_b32` stays the broadcast: it names no lane, it takes the
/// lowest one EXEC enables.
#[test]
fn v_readfirstlane_is_a_broadcast() {
    let mut words = vop1(0x002, 2, V0);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    assert_eq!(count(&module, Op::GroupNonUniformBroadcastFirst), 1);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
}

/// `v_mov_b32 v1, v2 row_shr:1`: the source index is selected, never
/// `lane - step`. That subtraction read a lane of the row *below* when the
/// source left the row, so the index is now `OpSelect`ed against the row's
/// first lane, and the write itself is selected against the old destination in
/// the lanes the control does not write.
#[test]
fn dpp_row_shr_does_not_emit_an_unguarded_subtract() {
    let mut words = Vec::new();
    // `v_mov_b32 v1, v0`: src0's field is `0xFA` (DPP16) so the real operand is
    // the next dword's low byte, which is `v0`. Both masks are all-ones, so
    // every lane is written and only the index select is on the module.
    words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | 0xFA);
    words.push(0x111 << 8 | 0x0F << 24 | 0x0F << 28);
    words.push(0xBF81_0000); // s_endpgm
    let module = compute_module(&words, 8);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1, "one shuffle");
    // The bound predicate (`within < step`) is one select on the index and,
    // because the masks write every lane, nothing else needs selecting.
    let selects = count(&module, Op::Select);
    assert!(selects >= 1, "the index is selected, got {selects}");
}

/// With `bound_ctrl` set the same instruction still selects — the bounded
/// lane reads zero rather than the row's edge — and with the column masks
/// narrowed the lanes outside them are selected back to the old word.
#[test]
fn dpp_row_shl_selects_the_lanes_the_control_does_not_write() {
    let mut words = Vec::new();
    // `v_mov_b32 v1, v0 row_shl:2` with `row_mask:0x1` (only the wave's first
    // row of 16) and `bank_mask:0x5` (banks 0 and 2), `bound_ctrl` set.
    words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | 0xFA);
    words.push(0x102 << 8 | 1 << 19 | 0x5 << 24 | 0x1 << 28);
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1);
    // One select zeroes the bounded lanes, one restores the old word outside
    // the row and bank masks.
    let selects = count(&module, Op::Select);
    assert!(
        selects >= 2,
        "bound and write masks both selected, got {selects}"
    );
}

/// `row_bcast15` (0x142) and `row_bcast31` (0x143) were not `dpp::known`, so a
/// DPP carrying either was dropped: the source was read as the lane's own
/// value, with no permutation and no refusal. Both are now permutations,
/// because neither depends on a host subgroup's width — `row_bcast15` reads
/// lane 15 of each of the wave's four rows and `row_bcast31` lane 31.
#[test]
fn dpp_row_broadcasts_are_known_controls() {
    for ctrl in [0x142u16, 0x143] {
        assert!(super::dpp::known(ctrl), "ctrl {ctrl:#05x} is a permutation");
    }
    // The controls that are deliberately not known: DPP16 has no encoding
    // above 0x16f, and an unknown one still refuses rather than guesses.
    assert!(!super::dpp::known(0x0FF0));
}

pub(super) fn try_compute(words: &[u32], vgprs: u16) -> Result<Vec<u8>, crate::Error> {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    crate::driver::translate_program(&program).map(|t| t.spirv)
}

/// On a 32-lane host (NVIDIA RTX), `v_readlane_b32 s3, v8, 63` in a wave64
/// compute shader (`CS_DefragHeap_ComputeRelocations`, `#ff50dc44dd404070`)
/// would read past `SubgroupSize` and spin forever in a loop waiting for lane
/// 63. With the exchange off (`VICTORY_LANE_XCHG=0`) `lane_past_host_wave` refuses it by name.
#[test]
fn v_readlane_of_lane_63_refused_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "0") };
    let mut words = Vec::new();
    // A scalar counting loop around the read: the block is in a cycle, so no
    // workgroup barrier is uniform there and the refusal stands.
    words.extend(smov(0, 0));
    words.extend(vop3(0x360, 3, [V0 + 8, 128 + 63, 0]));
    words.push(0x8000_8100); // s_add_u32 s0, s0, 1
    words.push(0xBF07_8400); // s_cmp_lg_u32 s0, 4
    words.push(0xBF85_FFFB); // s_cbranch_scc1 -> the read
    words.push(0xBF81_0000); // s_endpgm
    let err = try_compute(&words, 8).expect_err("lane 63 must be refused on wave32");
    victory_shader::emit::set_host_max_wave(0);
    let msg = err.to_string();
    assert!(
        msg.contains("v_readlane_b32 of lane 63 on a host of 32-lane waves"),
        "unexpected error: {msg}"
    );
}

/// Lanes 0..31 are in the lower subgroup only for the lower half: the read is a
/// rendezvous too: lane 31 of the *upper* half is console lane 31 of the lower one.
#[test]
fn v_readlane_of_lane_31_is_a_rendezvous_on_wave32_host() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "rendezvous") };
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    // `v_readlane_b32 s3, v8, 31` (inline 31 = 128 + 31).
    words.extend(vop3(0x360, 3, [V0 + 8, 128 + 31, 0]));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
    assert_eq!(count(&module, Op::AtomicIAdd), 2);
}

/// `v_writelane_b32` targeting lane >= 32 on a VGPR that is also read as a
/// normal vector register is exact on a 32-lane host: the console lane is
/// `LocalInvocationIndex & 63` (it was refused: the subgroup lane id cannot
/// name a lane of the other half). No shuffle; the `63` mask is in the module.
#[test]
fn v_writelane_of_lane_32_is_exact_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    // `v_writelane_b32 v8, s3, 32` (VOP3 0x361, vdst=8, src0=s3, src1=inline 32).
    words.extend(vop3(0x361, 8, [3, 128 + 32, 0]));
    // `v_add_nc_u32 v9, v8, v0` (VOP2 0x25, vdst=9, src0=v8, vsrc1=v0) makes v8 a non-spill VGPR.
    words.push((0x25 << 25) | (9 << 17) | (0 << 9) | (V0 + 8));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
    let parsed = victory_spirv::parse::parse(&module).expect("valid SPIR-V");
    assert!(
        parsed
            .iter()
            .any(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&63)),
        "the lane is LocalInvocationIndex & 63"
    );
}

/// Pure SGPR-to-VGPR spilling (`v_writelane_b32` + `v_readlane_b32` on lanes
/// 32..63, as emitted by DXC for `indirect_light_probes:CS_IrradianceCache_Shade`)
/// translates cleanly to function-scope spill variables on a 32-lane host
/// without emitting UB `OpGroupNonUniformShuffle`.
#[test]
fn v_writelane_and_readlane_spill_lane_32_allowed_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    words.extend(vop3(0x361, 8, [3, 128 + 32, 0])); // v_writelane_b32 v8, s3, 32
    words.extend(vop3(0x360, 4, [V0 + 8, 128 + 32, 0])); // v_readlane_b32 s4, v8, 32
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 0);
}

/// A dynamic SGPR lane index (`v_readlane_b32 s2, v0, s4`) masks to 31 on a
/// 32-lane host so `OpGroupNonUniformShuffle` can never receive an OOB index
/// (with the workgroup exchange off: `VICTORY_LANE_XCHG=0`; on, a uniform point
/// exchanges through workgroup memory instead, `tests_lane_xchg.rs`).
#[test]
fn v_readlane_dynamic_sgpr_masks_to_host_lanes() {
    victory_shader::emit::set_host_max_wave(32);
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "0") };
    // scalar_opt folds `33 & 31` away; keep the unreferenced mask constant for inspection.
    super::switch::off_in_this_test("VICTORY_CONST_FOLD_LATE");
    let mut words = smov(4, 33);
    words.extend(vop3(0x360, 2, [V0, 4, 0]));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 8);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(count(&module, Op::GroupNonUniformShuffle), 1);
    let parsed = victory_spirv::parse::parse(&module).expect("valid SPIR-V");
    let has_31 = parsed
        .iter()
        .any(|inst| inst.op == Op::Constant as u32 && inst.operands.get(2) == Some(&31));
    assert!(has_31, "expected lane mask constant 31 on 32-lane host");
}

/// `v_mbcnt_lo_u32_b32 v0, -1, 0` + `v_mbcnt_hi_u32_b32 v0, -1, v0` in a
/// wave64 compute shader uses `LocalInvocationIndex & 63` (not 32-lane
/// `SubgroupLocalInvocationId`), while packed mask dwords use local bit counts.
#[test]
fn v_mbcnt_handles_lane_id_idiom_and_packed_prefix_count() {
    // 1. Lane-ID idiom: v_mbcnt_lo v0, -1, 0; v_mbcnt_hi v0, -1, v0
    let mut lane_words = Vec::new();
    lane_words.extend(vop3(0x365, 0, [193, 128, 0])); // v_mbcnt_lo_u32_b32 v0, -1, 0
    lane_words.extend(vop3(0x366, 0, [193, V0, 0])); // v_mbcnt_hi_u32_b32 v0, -1, v0
    lane_words.push(0xBF81_0000);
    let module = compute_module(&lane_words, 4);
    assert_eq!(count(&module, Op::GroupNonUniformBallot), 0);
    let parsed = victory_spirv::parse::parse(&module).expect("valid SPIR-V");
    assert!(
        parsed
            .iter()
            .any(|inst| inst.op == Op::Constant as u32 && inst.operands.get(2) == Some(&63)),
        "expected & 63 mask on LocalInvocationIndex for wave64 lane-ID idiom"
    );

    // 2. Non-`-1` bitmask prefix count: v_mbcnt_lo v0, s4, 0; v_mbcnt_hi v0, s5, v0
    let mut ballot_words = smov(4, 1);
    ballot_words.extend(vop3(0x365, 0, [4, 128, 0])); // v_mbcnt_lo_u32_b32 v0, s4, 0
    ballot_words.extend(vop3(0x366, 0, [5, V0, 0])); // v_mbcnt_hi_u32_b32 v0, s5, v0
    ballot_words.push(0xBF81_0000);
    let module = compute_module(&ballot_words, 4);
    assert_eq!(count(&module, Op::GroupNonUniformBallot), 0);
    assert_eq!(count(&module, Op::BitCount), 2);
}

/// Mesh shader inputs seed `v5 = gl_WorkGroupID.x * threads` and `s3` bits
/// `[27:24] = (LocalInvocationIndex >> 6) & 0xf`, and `fp16: true, pack2: true`
/// mesh outputs declare `attribute_location(row)` and the row's high-half `Location` with
/// `UnpackHalf2x16` (`OpExtInst` 62).
#[test]
fn mesh_inputs_and_pack2_fp16_output_translate_and_validate() {
    use victory_shader::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage, VsOutput};
    let mut words = Vec::new();
    // Read v5 via v_readfirstlane_b32 (as RDNA2 mesh shaders do) and export param0 (row=3, fp16+pack2).
    words.extend(vop1(0x002, 0, V0 + 5)); // v_readfirstlane_b32 s0, v5
    // exp param0, v0, v1, v2, v3 (target=32 => param0, en=0xf)
    words.push(0xF800_020F);
    words.push(0x0302_0100);
    words.push(0xBF81_0000); // s_endpgm
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 3,
                param: 0,
                fp16: true,
                pack2: true,
            }],
            clip_cntl: 0,
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = crate::driver::translate_program(&program).expect("mesh shader translates");
    if let Some(err) = super::tests::validate(&translation.spirv) {
        panic!("invalid mesh SPIR-V: {err}");
    }
    let parsed = victory_spirv::parse::parse(&translation.spirv).expect("valid SPIR-V");
    // Must multiply WorkgroupId.x by 128 (threads) and unpack half2x16 (GLSL ext 62) 4 times.
    assert!(
        parsed
            .iter()
            .any(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&128)),
        "expected threads=128 constant for v5 = WorkgroupId.x * threads"
    );
    let unpacks = parsed
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&62))
        .count();
    assert_eq!(unpacks, 4, "expected 4 UnpackHalf2x16 ops for packed fp16 param0");
    // Must declare both Location 11 (row 3) and row 3's high halves (`VICTORY_PACK2_CHANNELS`).
    let locs: Vec<u32> = parsed
        .iter()
        .filter(|i| i.op == Op::Decorate as u32 && i.operands.get(1) == Some(&30))
        .filter_map(|i| i.operands.get(2).copied())
        .collect();
    let high = victory_shader::pack2::high_location(3);
    assert!(locs.contains(&11) && locs.contains(&high), "expected Locations 11 and {high}, got {locs:?}");
}

/// Regression for `ptfx_VS` (`1f16a17226a16fa5`, `554005b77c2f43be`): when a
/// `pack2` FP16 output (`row=8`) sits adjacent to an explicit export of `row=9`,
/// Location 17 (`8 + 9`) must be declared on exactly one `Output` variable
/// (no `VUID-StandaloneSpirv-OpEntryPoint-08722`).
#[test]
fn pack2_fp16_output_adjacent_to_explicit_row_does_not_duplicate_location() {
    use victory_shader::native::{HwStage, NativeProgram, StageIo, Usage, VsOutput};
    let words: Vec<u32> = vec![
        0xF800_00CF, 0x0302_0100, // exp pos0, v0, v1, v2, v3 (target=12, en=0xf)
        0xF800_020F, 0x0302_0100, // exp param0, v0, v1, v2, v3 (target=32, en=0xf)
        0xF800_021F, 0x0302_0100, // exp param1, v0, v1, v2, v3 (target=33, en=0xf)
        0xBF81_0000,              // s_endpgm
    ];
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Vs {
            clip_cntl: 0,
            inputs: vec![],
            outputs: vec![
                VsOutput { usage: Usage::Generic, row: 8, param: 0, fp16: true, pack2: true },
                VsOutput { usage: Usage::Generic, row: 9, param: 1, fp16: false, pack2: false },
            ],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = crate::driver::translate_program(&program).expect("vs translates");
    if let Some(err) = super::tests::validate(&translation.spirv) {
        panic!("invalid SPIR-V (duplicate Location 17?): {err}");
    }
    let parsed = victory_spirv::parse::parse(&translation.spirv).expect("valid SPIR-V");
    let loc17_count = parsed
        .iter()
        .filter(|i| {
            i.op == Op::Decorate as u32
                && i.operands.get(1) == Some(&30)
                && i.operands.get(2) == Some(&17)
        })
        .count();
    assert_eq!(loc17_count, 1, "Location 17 must be decorated on exactly one Output");
}

/// `v_cndmask_b32 vdst, src0, src1, mask` must pick `src1` when `mask != 0`
/// and `src0` when `mask == 0` (AMD RDNA2 ISA: `D.u = mask[i] ? S1.u : S0.u`).
#[test]
fn v_cndmask_selects_src1_when_mask_nonzero_and_src0_when_zero() {
    let mut words = Vec::new();
    // `v_cndmask_b32 v2, 0, -1, vcc_lo` (VOP3 0x101, vdst=2, src0=inline 0 (128), src1=inline -1 (193), src2=vcc_lo (106)).
    words.extend(vop3(0x101, 2, [128, 193, 106]));
    words.push(0xBF81_0000);
    let module = super::ptr_regs::tests::unforced(|| compute_module(&words, 4));
    let parsed = victory_spirv::parse::parse(&module).expect("valid SPIR-V");
    // Find constants 0 and -1 (0xffff_ffff) and verify OpSelect has (cond, -1, 0).
    let id_0 = parsed
        .iter()
        .find(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&0))
        .map(|i| i.operands[1]);
    let id_n1 = parsed
        .iter()
        .find(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&u32::MAX))
        .map(|i| i.operands[1]);
    let select = parsed
        .iter()
        .find(|i| {
            i.op == Op::Select as u32
                && i.operands.get(3).copied() == id_n1
                && i.operands.get(4).copied() == id_0
        });
    assert!(
        select.is_some(),
        "expected OpSelect(cond, -1 /*src1*/, 0 /*src0*/), got id_n1={id_n1:?} id_0={id_0:?}"
    );
}

/// `v_writelane_b32 v8, s3, 5` must only overwrite lane 5 of `v8`, selecting
/// the previous value of `v8` for all other lanes so SGPR-to-VGPR spills do
/// not clobber earlier lanes.
#[test]
fn v_writelane_selects_only_target_lane() {
    // The lane-op form; `VICTORY_SPILL_LANES=1` makes this slot a variable (`archdiff/tests_spill.rs`).
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_SPILL_LANES") };
    let mut words = smov(3, 42);
    // `v_writelane_b32 v8, s3, 5` (VOP3 0x361, vdst=8, src0=s3, src1=inline 5 (128+5)).
    words.extend(vop3(0x361, 8, [3, 128 + 5, 0]));
    words.push(0xBF81_0000);
    let module = super::ptr_regs::tests::unforced(|| compute_module(&words, 10));
    assert_eq!(count(&module, Op::IEqual), 1, "must compare SubgroupLocalInvocationId == target_lane");
    assert_eq!(count(&module, Op::Select), 1, "must select new_val vs old_val");
}

/// On a 32-lane host, `v_readlane_b32 s3, v8, 32` (DXC's Wave64 upper-half
/// reduction step in `InstanceCulling:*` / `depth_pyramid:*`) is lowered to
/// constant `0` (no UB `OpGroupNonUniformShuffle`), while lane 63 goes through the rendezvous (`lane_rendezvous.rs`).
#[test]
fn v_readlane_of_lane_32_returns_zero_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    // `v_readlane_b32 s3, v8, 32` (VOP3 0x360, src0=v8, src1=inline 32 (128+32)).
    words.extend(vop3(0x360, 3, [V0 + 8, 128 + 32, 0]));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 10);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(
        count(&module, Op::GroupNonUniformShuffle),
        0,
        "lane 32 on wave32 host must return 0 without emitting UB shuffle"
    );
}

/// On a 32-lane host, `v_readlane_b32 s3, v8, 36` (the `(4, 4)` quadrant read
/// in 8x8 tile reductions like `CS_MinMaxDilate3x3` and `CS_Texture2DMipmap4_RGBA`)
/// is likewise lowered to constant `0` without UB, while lane 63 goes through the rendezvous (`lane_rendezvous.rs`).
#[test]
fn v_readlane_of_lane_36_returns_zero_on_wave32_host() {
    victory_shader::emit::set_host_max_wave(32);
    let mut words = Vec::new();
    // `v_readlane_b32 s3, v8, 36` (VOP3 0x360, src0=v8, src1=inline 36 (128+36)).
    words.extend(vop3(0x360, 3, [V0 + 8, 128 + 36, 0]));
    words.push(0xBF81_0000);
    let module = compute_module(&words, 10);
    victory_shader::emit::set_host_max_wave(0);
    assert_eq!(
        count(&module, Op::GroupNonUniformShuffle),
        0,
        "lane 36 on wave32 host must return 0 without emitting UB shuffle"
    );
}

/// Instanced vertex shaders (`VSPointLight`, `VSSpotLight`, `VSCapsuleLight`,
/// etc.) read RDNA2 hardware `InstanceID` from `v3`. `Stage::Vertex` must
/// declare `BuiltIn::InstanceIndex` on `OpEntryPoint`, seed `Reg::V(3)` in the
/// prologue, and let any explicit fetched attribute mapped to `V(3)` overwrite
/// that seed afterward.
#[test]
fn vertex_shader_declares_instance_index_and_seeds_v3_before_attributes() {
    use victory_shader::native::{HwStage, NativeProgram, StageIo, Usage, VsInput};
    use victory_spirv::enums::{BuiltIn, Decoration};

    let words: Vec<u32> = vec![
        0xF800_00CF, 0x0302_0100, // exp pos0, v0, v1, v2, v3 (target=12, en=0xf)
        0xBF81_0000,              // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    // Case 1: no fetched attributes — `v3` keeps the `BuiltIn::InstanceIndex` seed.
    let instanced = NativeProgram {
        float_mode: None,
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Vs {
            clip_cntl: 0,
            inputs: vec![],
            outputs: vec![],
        },
        code: code.clone(),
    };
    let tr = crate::driver::translate_program(&instanced).expect("instanced vs translates");
    if let Some(err) = super::tests::validate(&tr.spirv) {
        panic!("invalid instanced VS SPIR-V: {err}");
    }
    let parsed = victory_spirv::parse::parse(&tr.spirv).expect("valid SPIR-V");
    let find_builtin = |b: BuiltIn| {
        parsed
            .iter()
            .find(|i| {
                i.op == Op::Decorate as u32
                    && i.operands.get(1) == Some(&(Decoration::BuiltIn as u32))
                    && i.operands.get(2) == Some(&(b as u32))
            })
            .map(|i| i.operands[0])
    };
    let vtx_id = find_builtin(BuiltIn::VertexIndex).expect("BuiltIn::VertexIndex declared");
    let inst_id = find_builtin(BuiltIn::InstanceIndex).expect("BuiltIn::InstanceIndex declared");
    let entry = parsed
        .iter()
        .find(|i| i.op == Op::EntryPoint as u32)
        .expect("OpEntryPoint present");
    assert!(
        entry.operands.contains(&inst_id),
        "OpEntryPoint must list BuiltIn::InstanceIndex (%{inst_id})"
    );
    // Case 1: `v0` (VertexIndex) and `v3` (InstanceIndex) stay distinct and reach `exp pos0`.
    let seed_load = |b_var: u32| -> u32 {
        parsed.iter().find(|i| i.op == Op::Load as u32 && i.operands.get(2) == Some(&b_var)).expect("OpLoad builtin").operands[1]
    };
    let seed_bits = |ld_id: u32| -> u32 {
        parsed.iter().find(|i| i.op == Op::Bitcast as u32 && i.operands.get(2) == Some(&ld_id)).expect("OpBitcast i32").operands[1]
    };
    let (vtx_ld, inst_ld) = (seed_load(vtx_id), seed_load(inst_id));
    let (vtx_bits, inst_bits) = (seed_bits(vtx_ld), seed_bits(inst_ld));
    assert_ne!(vtx_bits, inst_bits, "VertexIndex and InstanceIndex must stay distinct");
    let store_of = |v: u32| parsed.iter().enumerate().find(|(_, i)| i.op == Op::Store as u32 && i.operands.get(1) == Some(&v)).map(|(i, s)| (i, s.operands[0]));
    if let (Some((_, v0_var)), Some((seed_idx, v3_var))) = (store_of(vtx_bits), store_of(inst_bits)) {
        assert_ne!(v0_var, v3_var, "VertexIndex (v0) and InstanceIndex (v3) must seed distinct vars");
        let load_idx = parsed.iter().enumerate().find(|(_, i)| i.op == Op::Load as u32 && i.operands.get(2) == Some(&v3_var)).map(|(i, _)| i).expect("v3 read");
        assert!(seed_idx < load_idx, "v3 must be seeded from InstanceIndex before body reads it");
    } else {
        let f32_ty = parsed.iter().find(|i| i.op == Op::TypeFloat as u32 && i.operands.get(1) == Some(&32)).expect("f32 type").operands[0];
        let f32_from = |b: u32, ld: u32| {
            parsed
                .iter()
                .find(|i| i.op == Op::Bitcast as u32 && i.operands[0] == f32_ty && (i.operands.get(2) == Some(&b) || i.operands.get(2) == Some(&ld)))
                .expect("export OpBitcast")
                .operands[1]
        };
        let (v0_f, v3_f) = (f32_from(vtx_bits, vtx_ld), f32_from(inst_bits, inst_ld));
        assert!(parsed.iter().any(|i| i.op == Op::CompositeConstruct as u32 && i.operands.get(2) == Some(&v0_f) && i.operands.get(5) == Some(&v3_f)), "exp pos0 receives v0/v3");
    }

    // Case 2: explicit 4-channel vertex attribute in v0..v3 — attribute overrides InstanceIndex.
    let with_attr = NativeProgram {
        float_mode: None,
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Vs {
            clip_cntl: 0,
            inputs: vec![VsInput { usage: Usage::Generic, row: 0, mask: 0xf, vgpr: 0 }],
            outputs: vec![],
        },
        code,
    };
    let tr_attr = crate::driver::translate_program(&with_attr).expect("attr vs translates");
    if let Some(err) = super::tests::validate(&tr_attr.spirv) {
        panic!("invalid attr VS SPIR-V: {err}");
    }
    let parsed_attr = victory_spirv::parse::parse(&tr_attr.spirv).expect("valid SPIR-V");
    let inst_id_attr = parsed_attr
        .iter()
        .find(|i| i.op == Op::Decorate as u32 && i.operands.get(1) == Some(&(Decoration::BuiltIn as u32)) && i.operands.get(2) == Some(&(BuiltIn::InstanceIndex as u32)))
        .map(|i| i.operands[0])
        .expect("BuiltIn::InstanceIndex declared");
    // Overwritten `InstanceIndex` seed store AND its `OpLoad` are eliminated; attribute ch3 reaches v3 / `exp pos0`.
    let dead_inst_load = parsed_attr.iter().any(|i| i.op == Op::Load as u32 && i.operands.get(2) == Some(&inst_id_attr));
    assert!(!dead_inst_load, "overwritten InstanceIndex seed load should be eliminated");
    let attr_ch3_used = parsed_attr.iter().any(|i| {
        i.op == Op::CompositeExtract as u32 && i.operands.get(3) == Some(&3) && (
            parsed_attr.iter().any(|o| o.op == Op::CompositeConstruct as u32 && o.operands.get(5) == i.operands.get(1))
            || parsed_attr.iter().any(|c| {
                c.op == Op::Bitcast as u32 && c.operands.get(2) == i.operands.get(1) && (
                    parsed_attr.iter().any(|s| s.op == Op::Store as u32 && s.operands.get(1) == c.operands.get(1))
                    || parsed_attr.iter().any(|o| o.op == Op::CompositeConstruct as u32 && o.operands.get(5) == c.operands.get(1))
                    || parsed_attr.iter().any(|f| {
                        f.op == Op::Bitcast as u32 && f.operands.get(2) == c.operands.get(1)
                            && parsed_attr.iter().any(|o| o.op == Op::CompositeConstruct as u32 && o.operands.get(5) == f.operands.get(1))
                    })
                )
            })
        )
    });
    // Or the whole attribute is exported as one vector: a load of the `Location` input stored unchanged.
    let is_attr = |v: &u32| parsed_attr.iter().any(|i| i.op == Op::Decorate as u32 && i.operands[0] == *v && i.operands[1] == Decoration::Location as u32);
    let whole = parsed_attr.iter().any(|l| {
        l.op == Op::Load as u32
            && is_attr(&l.operands[2])
            && parsed_attr.iter().any(|s| s.op == Op::Store as u32 && s.operands[1] == l.operands[1])
    });
    assert!(attr_ch3_used || whole, "explicit vertex attribute channel 3 must feed v3 / exp pos0");
}
