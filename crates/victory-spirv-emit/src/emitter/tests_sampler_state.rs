//! `VICTORY_SAMPLER_STATE=1`: an `image_sample*` samples through the sampler
//! its S# names (`sampler_pick`), and `image_sample_c*` compares.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::validate;
use super::tests_image_sample::mimg_dim;

const S_ENDPGM: u32 = 0xBF81_0000;

/// Words of `s_mov_b32 s<sdst>, <value>` (an inline 0 or a literal).
fn mov(sdst: u32, value: u32) -> Vec<u32> {
    if value == 0 {
        vec![0xBE80_0380 | sdst << 16]
    } else {
        vec![0xBE80_03FF | sdst << 16, value]
    }
}

fn translate(body: &[u32], sharp: Option<[u32; 4]>) -> crate::driver::Translation {
    let t = crate::driver::translate_program(&program(body, sharp)).expect("shader translates");
    if let Some(error) = validate(&t.spirv) {
        panic!("shader failed spirv-val:\n{error}");
    }
    t
}

fn program(body: &[u32], sharp: Option<[u32; 4]>) -> NativeProgram {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
        0xFA00_0000,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    for k in 0..6u32 {
        words.push(0x7E00_0280 + (k << 17) + k); // v_mov_b32 v<k>, <k>
    }
    if let Some(w) = sharp {
        for (k, w) in w.iter().enumerate() {
            words.extend(mov(16 + k as u32, *w));
        }
    }
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let _ = ComputeIo { threads: [1, 1, 1], rsrc2: 0 };
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 24,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn ops(module: &[u8]) -> Vec<u32> {
    parse(module).expect("valid module").iter().map(|i| i.op).collect()
}

/// One test body: the switch is process-wide, so the cases share a process.
#[test]
fn the_sampler_comes_from_the_s_sharp() {
    // Off: nothing changes (no sampler array, no OpSampledImage, no Dref).
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "0") };
    let lz = mimg_dim(1, 0x27, 10, 0, 0xF, false, false);
    let c_lz = mimg_dim(1, 0x2f, 10, 0, 0x1, false, false);
    let off = ops(&translate(&lz, None).spirv);
    assert!(!off.contains(&(Op::TypeSampler as u32)));
    assert!(!off.contains(&(Op::SampledImage as u32)));
    assert!(!off.contains(&(Op::SpecConstant as u32)), "no specialization when off");
    assert!(!translate(&lz, None).spirv.windows(15).any(|w| w == b"victory.sampler"), "no sampler names when off");
    let off_c = ops(&translate(&c_lz, None).spirv);
    assert!(!off_c.contains(&(Op::ImageSampleDrefExplicitLod as u32)), "the compare is skipped when off");

    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let sharp = [0x92, 0x00c0_0000, 0x1450_0000, 0];
    let on = translate(&lz, Some(sharp));
    let o = ops(&on.spirv);
    assert!(o.contains(&(Op::TypeSampler as u32)));
    assert!(o.contains(&(Op::SampledImage as u32)));
    assert!(o.contains(&(Op::ImageSampleExplicitLod as u32)));
    assert!(!o.contains(&(Op::IMul as u32)), "a literal S# has a constant dense index, no hash");
    // The constant is specialized by the host: one entry naming the canonical words.
    assert!(o.contains(&(Op::SpecConstant as u32)));
    let words: Vec<u32> = on.spirv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let entries = victory_shader::sampler_spec::entries(&words);
    assert_eq!(entries.len(), 1);
    assert!(!entries[0].compare);
    assert_eq!(entries[0].canonical, victory_shader::sampler_state::canonical(sharp, false));
    let at = victory_shader::sampler_spec::values(&entries)[0].1;
    assert!((victory_shader::sampler_state::DENSE_BASE..victory_shader::sampler_state::COMPARE_HALF).contains(&at));
    assert_eq!(on.samplers, vec![sharp], "a literal S# is handed to the host");
    // Set 1, binding 1 carries the array.
    let insts = parse(&on.spirv).unwrap();
    assert!(insts.iter().any(|i| i.op == Op::Decorate as u32
        && i.operands.get(1) == Some(&(victory_spirv::enums::Decoration::Binding as u32))
        && i.operands.get(2) == Some(&1)));

    // A comparison sample compares, with the S#'s function in the key.
    let sharp_c = [0x92 | 3 << 12, 0x00c0_0000, 0x1450_0000, 0];
    let cmp = translate(&c_lz, Some(sharp_c));
    let o = ops(&cmp.spirv);
    assert!(o.contains(&(Op::ImageSampleDrefExplicitLod as u32)));
    // A non-depth image (the stand-in, a colour format) takes the plain
    // sampler and a comparison made in the shader: no Dref on it.
    // Each texel is compared and the results filtered, as the console does: a gather, not one
    // filtered sample.
    assert!(o.contains(&(Op::ImageGather as u32)), "the non-depth fallback gathers the footprint");
    assert!(!o.contains(&(Op::ImageSampleExplicitLod as u32)), "and takes no filtered texel");
    let words_c: Vec<u32> = cmp.spirv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let ec = victory_shader::sampler_spec::entries(&words_c);
    // The comparison sample and the guard's plain fallback.
    assert_eq!(ec.len(), 2);
    let ci = ec.iter().position(|e| e.compare).expect("a comparison entry");
    assert!(victory_shader::sampler_spec::values(&ec)[ci].1 >= victory_shader::sampler_state::COMPARE_HALF);
    assert_eq!(cmp.samplers, vec![sharp_c]);

    // A sampler that is not a literal (the words come from memory) has no
    // entry for the host, but still picks at run time.
    let unknown = translate(&lz, None);
    assert!(unknown.samplers.is_empty());
    assert!(ops(&unknown.spirv).contains(&(Op::SampledImage as u32)));
    assert!(ops(&unknown.spirv).contains(&(Op::IMul as u32)), "the bucket of a runtime S# is hashed in the shader");
}

/// vodka's CHOSEN_SAMPLERS shape (PS_TexturedDeferred 006267451f43e7de at 0x23c):
/// a scalar branch sets the S#'s first word to 0x92 (clamp) in one arm and 0
/// (wrap) in the other, the sample after the join reads it. Both literals are
/// handed to the host and the index is the one whose words the SGPRs hold.
#[test]
fn a_sampler_the_branch_chose_among_literals_hands_both_to_the_host() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let mut body = vec![
        0xBF06_8008, // s_cmp_eq_u32 s8, 0
        0xBF85_0003, // s_cbranch_scc1 -> the wrap arm
        0xBE90_03FF, // s_mov_b32 s16, 0x92 (clamp on x, y, z)
        0x92,
        0xBF82_0001, // s_branch -> the join
        0xBE90_0380, // s_mov_b32 s16, 0 (wrap)
    ];
    body.extend(mov(17, 0x00c0_0000));
    body.extend(mov(18, 0x1450_0000));
    body.extend(mov(19, 0));
    body.extend(mimg_dim(1, 0x27, 10, 0, 0xF, false, false));
    let t = translate(&body, None);
    let clamp = [0x92, 0x00c0_0000, 0x1450_0000, 0];
    let wrap = [0, 0x00c0_0000, 0x1450_0000, 0];
    assert!(t.samplers.contains(&clamp) && t.samplers.contains(&wrap), "{:x?}", t.samplers);
    let words: Vec<u32> = t.spirv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(victory_shader::sampler_spec::entries(&words).len(), 2, "one dense index per literal");
    let o = ops(&t.spirv);
    assert!(o.contains(&(Op::Select as u32)), "the index is picked by the words held");
    assert!(o.contains(&(Op::IMul as u32)), "with the run-time hash as the fallback");
}

/// The min/max shadow pyramid's S# (`CS_MinMaxGenerateMipMaps`): word 2 is `s_brev_b32 s18, 40`
/// (0x14000000: point, point mips) and word 1's `s_mov_b32`, word 0 `s_movk_i32`. All four words
/// are constants, so the host is handed the sampler.
#[test]
fn a_sharp_word_built_by_bit_reverse_is_a_literal() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let mut body = vec![
        0xB010_0092, // s_movk_i32 s16, 0x92
        0xBE91_03FF, 0x00C0_0000, // s_mov_b32 s17, 0x00c00000
        0xBE92_0BA8, // s_brev_b32 s18, 40
        0xBE93_0380, // s_mov_b32 s19, 0
    ];
    body.extend(mimg_dim(1, 0x27, 10, 0, 0xF, false, false));
    let t = translate(&body, None);
    assert_eq!(t.samplers, vec![[0x92, 0x00c0_0000, 0x1400_0000, 0]]);
    assert!(!ops(&t.spirv).contains(&(Op::IMul as u32)), "no run-time hash");
}

/// Without the sampler switch, the pyramid's point S# still reads one texel: the coordinate is
/// moved to the texel centre from the image's size. A bilinear S# is left alone, and so is
/// everything with `VICTORY_POINT_SNAP=0`.
#[test]
fn a_point_sharp_samples_the_texel_centre_under_the_stand_in() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "0") };
    let lz = mimg_dim(1, 0x27, 10, 0, 0xF, false, false);
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    let snapped = translate(&lz, Some(point));
    let o = ops(&snapped.spirv);
    assert!(o.contains(&(Op::ImageQuerySizeLod as u32)));
    assert!(o.contains(&(Op::ImageSampleExplicitLod as u32)));
    assert!(snapped.samplers.is_empty(), "no sampler array without the switch");
    let linear = translate(&lz, Some([0x92, 0x00c0_0000, 0x1450_0000, 0]));
    assert!(!ops(&linear.spirv).contains(&(Op::ImageQuerySizeLod as u32)));
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_POINT_SNAP", "0") };
    assert!(!ops(&translate(&lz, Some(point)).spirv).contains(&(Op::ImageQuerySizeLod as u32)));
}

/// A program with many shadow lookups under the S#'s own samplers: hardware comparison on depth views, and one
/// software filter for every other view, whichever alias it is (`dref_share`).
#[test]
fn many_shadow_lookups_compare_in_hardware_and_keep_one_exact_software_filter_each() {
    let set = |k: &str, v: &str| {
        // SAFETY: this test owns its process (nextest).
        unsafe { std::env::set_var(k, v) }
    };
    set("VICTORY_SAMPLER_STATE", "1");
    let sharp_c = [0x92 | 3 << 12, 0x00c0_0000, 0x1450_0000, 0];
    // Each lookup compares with the one before it, so none is folded into another. Per lookup: hardware comparisons, footprints, compared texels, plain samples.
    let per_site = |words: &[u32], sites: usize| {
        let o = ops(&translate(&words.repeat(sites), Some(sharp_c)).spirv);
        let count = |op: Op| o.iter().filter(|&&x| x == op as u32).count();
        let compares = count(Op::FOrdLessThan) + count(Op::FOrdLessThanEqual);
        [count(Op::ImageSampleDrefExplicitLod), count(Op::ImageGather), compares, count(Op::ImageSampleExplicitLod)].map(|n| {
            assert_eq!(n % sites, 0, "{n} of {sites}");
            n / sites
        })
    };
    // 2D and 2D-array instructions, with and without packed results: the four texels are compared once, and
    // never one filtered depth.
    for (dim, d16) in [(1, false), (5, false), (1, true)] {
        let c_lz = mimg_dim(dim, 0x2f, 0, 0, 0x1, false, d16);
        assert_eq!(per_site(&c_lz, 8), [2, 2, 4, 0], "dim {dim}");
        assert_eq!(per_site(&c_lz, 7), [2, 2, 8, 0], "dim {dim}: too few of them, a filter per arm");
    }
    let c_lz = mimg_dim(1, 0x2f, 0, 0, 0x1, false, false);
    for switch in ["VICTORY_HW_PCF", "VICTORY_PCF_SHARED_TAIL"] {
        set(switch, "0");
        assert_eq!(per_site(&c_lz, 8), [2, 2, 8, 0], "{switch}=0: a filter per arm");
        set(switch, "1");
    }
}

/// What the interpreter's host holds: a table with one view T#, and a texel that differs at every read.
struct Views {
    slot_word: u32,
    reads: u32,
}

const TABLE: u64 = 0x1_0000_0000;

impl super::sim::mem::Hooks for Views {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| {
            let at = address.wrapping_add(k).wrapping_sub(TABLE);
            let word = match at / 4 {
                0 => super::memory_guard::VIEW_TAG,
                6 => self.slot_word,
                _ => 0,
            };
            v | u64::from((word >> (8 * (at % 4))) & 0xFF) << (8 * k)
        })
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
    fn texel_at(&mut self, op: u32, _: u32, _: &[u32]) -> Option<f32> {
        // `OpImageGather` only: a different depth at every texel read, on both sides of the reference.
        (op == Op::ImageGather as u32).then(|| {
            self.reads += 1;
            (self.reads * 37 % 101) as f32 / 101.0
        })
    }
    fn image_query(&mut self, _: u32) -> Option<[u32; 3]> {
        Some([7, 5, 3])
    }
}

/// The shared software filter against the general path's (`VICTORY_HW_PCF=0`), run on the same texels: the
/// same bits in every result register, for both aliases, a view that is neither, linear and point filters,
/// and a cube instruction (whose array alias moves u and v).
#[test]
fn the_shared_software_filter_gives_the_bits_of_the_general_path() {
    let set = |k: &str, v: &str| {
        // SAFETY: this test owns its process (nextest).
        unsafe { std::env::set_var(k, v) }
    };
    set("VICTORY_SAMPLER_STATE", "1");
    set("VICTORY_PTR_CHECK", "0");
    // v0 = dref, v1..=v3 = the coordinate.
    let coords: [[f32; 4]; 3] = [[0.5, 0.3, 0.7, 1.0], [0.25, 1.4375, 1.0625, 4.0], [0.75, -0.21, 0.999, 2.0]];
    // Slot 5 as a plain 2D view, as a 2D array, as neither, and no view.
    let views = [5u32, 0x3000_0005, 0x1000_0005, 0];
    let mut blended = 0;
    for (dim, w2) in [(1u8, 0x1450_0000u32), (5, 0x1450_0000), (1, 0x1400_0000), (3, 0x1450_0000)] {
        let sharp = [0x92 | 3 << 12, 0x00c0_0000, w2, 0];
        for at in coords {
            let mut body = Vec::new();
            for (k, x) in at.iter().enumerate() {
                body.extend([0x7E00_02FF | (k as u32) << 17, x.to_bits()]); // v_mov_b32 v<k>, x
            }
            for site in 0..8u8 {
                body.extend(mimg_dim(dim, 0x2f, 8 + site, 0, 0x1, false, false));
            }
            for slot_word in views {
                let results = |hw_pcf: &str| {
                    set("VICTORY_HW_PCF", hw_pcf);
                    let (spirv, registers) =
                        crate::driver::translate_with_registers(&program(&body, Some(sharp))).expect("translates");
                    assert_eq!(validate(&spirv), None);
                    let mut host = Views { slot_word, reads: 0 };
                    let out = super::sim::run_hooked(&spirv, &[], &mut host);
                    let regs: Vec<u32> = (8..16u8)
                        .map(|r| {
                            let var = registers.iter().find(|(reg, _)| *reg == victory_shader::ir::Reg::V(r));
                            out.vars[&var.expect("a result register").1].bits().expect("a word")
                        })
                        .collect();
                    (regs, host.reads)
                };
                let (general, shared) = (results("0"), results("1"));
                assert_eq!(shared, general, "dim {dim} w2 {w2:#x} at {at:?} view {slot_word:#x}");
                // Four texels a site through either alias, none for the other two views.
                let through_an_alias = slot_word == 5 || slot_word == 0x3000_0005;
                assert_eq!(shared.1, if through_an_alias { 32 } else { 0 }, "dim {dim} view {slot_word:#x}");
                blended += general.0.iter().filter(|&&r| r != 0 && r != 1.0f32.to_bits()).count();
            }
        }
    }
    assert!(blended > 50, "the blend weights must show in the results, {blended}");
}

/// The other forms keep the general path: an offset or a named level has no gathered footprint of level 0.
#[test]
fn a_shadow_lookup_with_a_level_keeps_the_general_path() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let c_l = mimg_dim(1, 0x2c, 10, 0, 0x1, false, false);
    let o = ops(&translate(&c_l, Some([0x92 | 3 << 12, 0x00c0_0000, 0x1450_0000, 0])).spirv);
    assert!(!o.contains(&(Op::ImageGather as u32)));
    assert!(o.contains(&(Op::ImageSampleDrefExplicitLod as u32)));
}

/// The S#'s own nearest sampler takes the floor: a rounding S# keeps the 1/512 texel, one that truncates is
/// sampled as it is, and one the program does not name in constants never snaps.
#[test]
fn an_own_point_sampler_keeps_only_the_rounding() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let lz = mimg_dim(1, 0x27, 10, 0, 0xF, false, false);
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    // GLSL.std.450 Floor = 8.
    let floors = |t: &crate::driver::Translation| {
        parse(&t.spirv).unwrap().iter().filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&8)).count()
    };
    let rounds = translate(&lz, Some(point));
    assert!(ops(&rounds.spirv).contains(&(Op::ImageQuerySizeLod as u32)), "the step is a fraction of the texel");
    assert_eq!(floors(&rounds), 0, "the sampler takes the floor");
    let truncates = translate(&lz, Some([0x92 | 1 << 27, 0x00c0_0000, 0x1400_0000, 0]));
    assert!(!ops(&truncates.spirv).contains(&(Op::ImageQuerySizeLod as u32)), "TRUNC_COORD: the bare coordinate");
    let runtime = translate(&lz, None);
    assert!(!ops(&runtime.spirv).contains(&(Op::ImageQuerySizeLod as u32)), "an S# from memory is not known to be point");
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_POINT_SNAP_SKIP_OWN", "0") };
    assert!(floors(&translate(&lz, Some(point))) > 0, "=0: the full snap");
}

#[test]
fn image_query_cse_skips_levels_for_lz_and_cse_repeats() {
    // SAFETY: this test owns its process (nextest).
    unsafe {
        std::env::set_var("VICTORY_SAMPLER_STATE", "0");
        std::env::set_var("VICTORY_IMAGE_QUERY_CSE", "1");
    }
    let mut body = mimg_dim(1, 0x27, 10, 0, 0xF, false, false).to_vec();
    body.extend(mimg_dim(1, 0x27, 10, 0, 0xF, false, false));
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    let t = translate(&body, Some(point));
    let o = ops(&t.spirv);
    assert!(!o.contains(&(Op::ImageQueryLevels as u32)), "image_sample_lz skips OpImageQueryLevels");
    // Two alias arms (2DArray + 2D) each query once across BOTH repeated samples.
    let size_queries = o.iter().filter(|&&op| op == Op::ImageQuerySizeLod as u32).count();
    assert!(size_queries <= 2, "expected <= 2 OpImageQuerySizeLod (one per alias arm), got {size_queries}");
    let fdivs = o.iter().filter(|&&op| op == Op::FDiv as u32).count();
    assert!(fdivs <= 4, "expected <= 4 OpFDiv (2 axes x 2 alias arms), got {fdivs}");
}

#[test]
fn point_snap_explicit_lod_clamps_before_convert_f_to_s() {
    // SAFETY: this test owns its process (nextest).
    unsafe {
        std::env::set_var("VICTORY_SAMPLER_STATE", "0");
        std::env::remove_var("VICTORY_POINT_SNAP");
    }
    let sample_l = mimg_dim(1, 0x24, 10, 0, 0xF, false, false);
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    let t = translate(&sample_l, Some(point));
    let insts = parse(&t.spirv).expect("parses");
    let first_f_to_s = insts.iter().position(|i| i.op == Op::ConvertFToS as u32).expect("ConvertFToS");
    // GLSL.std.450 NMin = opcode 79.
    let nmin = insts[..first_f_to_s].iter().any(|i| {
        i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&79)
    });
    assert!(nmin, "LOD must be clamped with NMin before OpConvertFToS");
}
