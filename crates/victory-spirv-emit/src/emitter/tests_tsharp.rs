//! `VICTORY_TSHARP_FIELDS`: a program that reads its T#'s size from the descriptor words
//! (`CS_MinTimestepReduce`'s inlined `GetDimensions()`) gets the shape of the image the slot
//! names, not the stamp's record words. Run on the interpreter over a fake table slot whose
//! image query answers a chosen shape.
use std::collections::BTreeMap;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::sim::{self, Val, mem::Hooks};

const TABLE: u64 = 0x7100_0000;
pub(super) const TAG: u32 = 0x4549_5676;

fn layout() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
}

/// `CS_MinTimestepReduce` f85a2c1918c69d74 at 0x3c..0xb0 (its load at table `+0` here), then
/// an `image_load` of MIMG `dim` taking `s[8:15]`: `s0 = width >> base`, `s1 = height >> base`,
/// `s2 = base`.
fn program(dim: u32) -> NativeProgram {
    let words = [
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF40C_0202, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0x9000_9E09,              // s_lshr_b32 s0, s9, 30
        0x8F01_820A,              // s_lshl_b32 s1, s10, 2
        0x9382_FF0B, 0x0004_000C, // s_bfe_u32 s2, s11, 0x4000c
        0x8800_0100,              // s_or_b32 s0, s0, s1
        0x9381_FF0A, 0x0010_000E, // s_bfe_u32 s1, s10, 0x10000e
        0x8700_FF00, 0x0000_FFFF, // s_and_b32 s0, s0, 0xffff
        0x8101_8101,              // s_add_i32 s1, s1, 1
        0x8100_8100,              // s_add_i32 s0, s0, 1
        0x9001_0201,              // s_lshr_b32 s1, s1, s2
        0x9000_0200,              // s_lshr_b32 s0, s0, s2
        0xF000_1100 | dim << 3, 0x0002_0B00, // image_load v11, v[0:..], s[8:15] dim
        0xBF81_0000,              // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: layout(),
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

pub(super) struct Slot {
    bytes: BTreeMap<u64, u8>,
    /// `(width, height, depth or layers, levels)` the image query answers.
    shape: [u32; 4],
}

impl Slot {
    /// `[tag, i, generation, size, addr lo, addr hi, slot word, seal]` as the stamp leaves it.
    fn stamped(tag: u32, slot_word: u32, shape: [u32; 4]) -> Slot {
        let words = [tag, 3, 0x55, 0x777, 0x5201_9000, 0x5, slot_word, 0x1234];
        let mut bytes = BTreeMap::new();
        for (k, v) in words.iter().enumerate() {
            for b in 0..4 {
                bytes.insert(TABLE + 4 * k as u64 + b, (v >> (8 * b)) as u8);
            }
        }
        Slot { bytes, shape }
    }
}

impl Hooks for Slot {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.bytes.get(&(address + k)).copied().unwrap_or(0)) << (8 * k))
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
    fn image_query(&mut self, op: u32) -> Option<[u32; 3]> {
        let [w, h, d, levels] = self.shape;
        Some(if op == 106 { [levels; 3] } else { [w, h, d] })
    }
}

fn with_switch<T>(on: bool, body: impl FnOnce() -> T) -> T {
    let before = std::env::var_os("VICTORY_TSHARP_FIELDS");
    // SAFETY: the emitter reads the variable; tests that set it emit through here.
    unsafe { std::env::set_var("VICTORY_TSHARP_FIELDS", if on { "1" } else { "0" }) };
    let out = super::tests_ptr::with_ptr_check(false, body);
    // SAFETY: as above.
    unsafe {
        match before {
            Some(v) => std::env::set_var("VICTORY_TSHARP_FIELDS", v),
            None => std::env::remove_var("VICTORY_TSHARP_FIELDS"),
        }
    }
    out
}

/// SGPRs `s0..s15` after the program over `slot`.
fn run(on: bool, dim: u32, mut slot: Slot) -> [u32; 16] {
    let (module, regs) = with_switch(on, || crate::driver::translate_with_registers(&program(dim)).expect("it translates"));
    if let Some(error) = super::tests::validate(&module) {
        panic!("the module is not valid SPIR-V: {error}");
    }
    let out = sim::run_hooked(&module, &[], &mut slot);
    let mut s = [0u32; 16];
    for (reg, id) in regs {
        if let (Reg::S(k @ 0..=15), Some(Val::Int(v))) = (reg, out.vars.get(&id)) {
            s[k as usize] = *v;
        }
    }
    s
}

/// The GFX10 T# fields of `w[1..=5]` (`archdiff::capture_ps::describe_t`'s reading):
/// `(width, height, depth, base level, last level, type, max mip)`.
fn decode(w: &[u32]) -> [u32; 7] {
    [
        ((w[1] >> 30) | (w[2] & 0x3fff) << 2) + 1,
        ((w[2] >> 14) & 0xffff) + 1,
        (w[4] & 0x1fff) + 1,
        (w[3] >> 12) & 0xf,
        (w[3] >> 16) & 0xf,
        w[3] >> 28,
        (w[5] >> 8) & 0xf,
    ]
}

#[test]
fn the_size_read_from_the_tsharp_is_the_images() {
    // 2D, slot 9, a 1000x600 image with 10 levels.
    let s = run(true, 1, Slot::stamped(TAG, 9, [1000, 600, 1, 10]));
    assert_eq!([s[0], s[1], s[2]], [1000, 600, 0], "{s:x?}");
    assert_eq!(decode(&s[8..]), [1000, 600, 1, 0, 9, 9, 9], "{s:x?}");
    assert_eq!(s[9] & 0x0fff_ffff, 0, "no format, min LOD or address high bits: {s:x?}");
    assert_eq!(s[11] & 0xfff, 0xfac, "DST_SEL xyzw: {s:x?}");
    assert_eq!(s[10] >> 31, 1, "RESOURCE_LEVEL: {s:x?}");
    // Words 0, 6 and 7 stay the stamp's (the image instructions read 0 and 6).
    assert_eq!([s[8], s[14], s[15]], [TAG, 9, 0x1234], "{s:x?}");
    // The largest a T# holds: 16384 x 16384.
    let s = run(true, 1, Slot::stamped(TAG, 9, [16384, 16384, 1, 15]));
    assert_eq!([s[0], s[1]], [16384, 16384], "{s:x?}");
}

#[test]
fn arrays_cubes_and_volumes_fill_the_depth_field() {
    // 3D (dim 2, tag 2 << 28): depth 32. 2D array (dim 5, tag 3 << 28): 7 layers.
    // Cube (dim 3, the 2D-array alias): 12 layers = 2 cubes.
    for (dim, tag, shape, depth, kind) in [
        (2u32, 2u32 << 28, [64, 32, 32, 7], 32, 10),
        (5, 3 << 28, [256, 128, 7, 1], 7, 13),
        (3, 3 << 28, [128, 128, 12, 8], 2, 11),
    ] {
        let s = run(true, dim, Slot::stamped(TAG, 4 | tag, shape));
        let d = decode(&s[8..]);
        assert_eq!([d[0], d[1], d[2], d[5]], [shape[0], shape[1], depth, kind], "dim {dim}: {s:x?}");
        assert_eq!(d[4], shape[3] - 1, "dim {dim}: last level");
    }
}

#[test]
fn an_untagged_slot_or_the_switch_off_keeps_memory() {
    let s = run(true, 1, Slot::stamped(0x1234_5678, 9, [1000, 600, 1, 10]));
    assert_eq!(&s[9..14], &[3, 0x55, 0x777, 0x5201_9000, 5], "{s:x?}");
    let s = run(false, 1, Slot::stamped(TAG, 9, [1000, 600, 1, 10]));
    assert_eq!(&s[9..14], &[3, 0x55, 0x777, 0x5201_9000, 5], "{s:x?}");
    // The old reading: width from the record index and the generation, base from the size.
    assert_ne!(s[0], 1000, "{s:x?}");
}

#[test]
fn a_program_that_only_hands_the_tsharp_to_images_is_unchanged() {
    // No numeric read: the load is not in the plan, the module is the same with the switch off.
    let words: Vec<u32> = vec![
        0xBE84_0300, 0xBE85_0380, 0xF40C_0202, 0xFA00_0000, 0xBF8C_C07F, 0xF000_1108, 0x0002_0B00, 0xBF81_0000,
    ];
    let p = NativeProgram { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..program(1) };
    let on = with_switch(true, || crate::driver::translate_with_registers(&p).expect("translates").0);
    let off = with_switch(false, || crate::driver::translate_with_registers(&p).expect("translates").0);
    assert_eq!(on, off);
}

#[test]
fn the_census_reads_the_fields_of_min_timestep_reduce() {
    let p = victory_shader::spill::build(&program(1)).expect("builds");
    let loads = super::tsharp_reads::analyse(&p);
    let load = loads.iter().find(|l| l.dwords == 8).expect("the T# load");
    assert!(load.as_image && load.is_tsharp() && load.image_dim == Some(1), "{load:?}");
    assert_eq!(load.numeric_words(), 0b1110, "{load:?}");
    let fields: Vec<String> = load.reads.iter().flat_map(|r| super::tsharp_reads::fields_of(r.word, r.bits)).collect();
    for f in ["WIDTH", "HEIGHT", "BASE_LEVEL"] {
        assert!(fields.iter().any(|x| x == f), "{f}: {fields:?}");
    }
    assert!(!fields.iter().any(|x| x == "FORMAT" || x == "TYPE"), "{fields:?}");
}

/// `sky_scattering:CS_AerialPerspectiveVolumes` e484f336e784b54e and `3e525c776ba457c8` read a
/// T#'s size and then only `image_store` to 3D images: the size query needs the *sampled* 3D
/// alias, which nothing else in the program declares. Before, its binding was all zeros
/// ("Id is 0", then the state machine). Every taker dimension must give a valid module.
#[test]
fn a_t_sharp_taken_only_by_stores_still_declares_the_queried_alias() {
    // The synthetic program never reads the resinfo result registers; with
    // pure_dce_op sweeping dead OpImageQuerySize*, turn it off to assert emission.
    super::switch::off_in_this_test("VICTORY_GUARD_COALESCE");
    for s in ["VICTORY_LATE_FOLD", "VICTORY_LCA_LOAD_HOIST", "VICTORY_MESH_OPT", "VICTORY_GUARD_RANGE_COALESCE", "VICTORY_PTR_GUARD_HOIST", "VICTORY_MESH_OPT_V2", "VICTORY_COMPUTE_SLIM", "VICTORY_CULL_MESH_SLIM"] { super::switch::off_in_this_test(s); }
    for dim in [0u32, 1, 2, 4, 5, 6, 7] {
        let mut p = program(dim);
        // image_load (opcode 0) -> image_store (opcode 8) of the same descriptor.
        let at = p.code.len() - 12;
        let w = u32::from_le_bytes(p.code[at..at + 4].try_into().unwrap()) | 0x0020_0000;
        p.code[at..at + 4].copy_from_slice(&w.to_le_bytes());
        let (module, _) = with_switch(true, || crate::driver::translate_with_registers(&p)).expect("it translates");
        if let Some(error) = super::tests::validate(&module) {
            panic!("dim {dim}: the module is not valid SPIR-V: {error}");
        }
        let q = |op| super::tests::count(&module, op);
        assert!(q(victory_spirv::ops::Op::ImageQuerySizeLod) + q(victory_spirv::ops::Op::ImageQuerySize) >= 1, "dim {dim}");
    }
}

const DATA: u64 = 0x7300_0000;

pub(super) fn sbuf_program(tail: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF42C_0404, 0xFA00_0000, // s_buffer_load_dwordx8 s[16:23], s[8:11], 0x0
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
    ];
    words.extend_from_slice(tail);
    words.push(0xBF81_0000); // s_endpgm
    NativeProgram { vgprs: 24, code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..program(1) }
}

pub(super) fn sbuf_load(tail: &[u32]) -> super::tsharp_reads::DescLoad {
    let p = victory_shader::spill::build(&sbuf_program(tail)).expect("builds");
    super::tsharp_reads::analyse_with(&p, true)
        .into_iter()
        .find(|l| l.name == "s_buffer_load_dwordx8")
        .expect("the s_buffer_load_dwordx8 load")
}

pub(super) fn with_constants_switch<T>(fields_on: bool, const_on: bool, body: impl FnOnce() -> T) -> T {
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _guard = LOCK.lock();
    let before = std::env::var_os("VICTORY_TSHARP_CONSTANTS");
    // SAFETY: serialized by LOCK; emitter reads the variable during translation.
    unsafe { std::env::set_var("VICTORY_TSHARP_CONSTANTS", if const_on { "1" } else { "0" }) };
    let out = with_switch(fields_on, body);
    // SAFETY: as above.
    unsafe {
        match before {
            Some(v) => std::env::set_var("VICTORY_TSHARP_CONSTANTS", v),
            None => std::env::remove_var("VICTORY_TSHARP_CONSTANTS"),
        }
    }
    out
}

pub(super) fn stamped_const_slot(words: &[u32; 8]) -> Slot {
    let vsharp = [TAG, 0, 0, 32, DATA as u32, (DATA >> 32) as u32, 0, 0];
    let mut bytes = BTreeMap::new();
    for (base, src) in [(TABLE, &vsharp), (DATA, words)] {
        for (k, v) in src.iter().enumerate() {
            for b in 0..4 {
                bytes.insert(base + 4 * k as u64 + b, (v >> (8 * b)) as u8);
            }
        }
    }
    Slot { bytes, shape: [1000, 600, 1, 10] }
}

pub(super) fn fma_s16_s17() -> Vec<u32> {
    let mut t = super::tests_valu::vop3(0x14b, 0, [16, 242, 244]); // v_fma_f32 v0, s16, 1.0, 2.0
    t.extend(super::tests_valu::vop3(0x14b, 1, [17, 242, 244])); // v_fma_f32 v1, s17, 1.0, 2.0
    t
}

#[test]
fn proven_numeric_s_buffer_load_deflates_only_when_opted_in() {
    let load = sbuf_load(&fma_s16_s17());
    assert!(load.proven_numeric_const, "{load:?}");
    assert!(load.is_tsharp_with(false), "default off keeps old rule");
    assert!(!load.is_tsharp_with(true), "opt-in excludes proven numeric load");

    // Raw words with word 0 equal to VIEW_TAG (0x45495676).
    let raw = [
        TAG,
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        3.0f32.to_bits(),
        4.0f32.to_bits(),
        5.0f32.to_bits(),
        6.0f32.to_bits(),
        7.0f32.to_bits(),
    ];
    let prog = sbuf_program(&fma_s16_s17());
    let (m_on, regs_on) = with_constants_switch(true, true, || {
        crate::driver::translate_with_registers(&prog).expect("translates")
    });
    assert_eq!(super::tests::validate(&m_on), None);
    let queries = |m: &[u8]| {
        super::tests::count(m, victory_spirv::ops::Op::ImageQuerySizeLod)
            + super::tests::count(m, victory_spirv::ops::Op::ImageQuerySize)
            + super::tests::count(m, victory_spirv::ops::Op::ImageQueryLevels)
    };
    assert_eq!(queries(&m_on), 0, "opt-in must emit no image queries for proven numeric constants");
    let mut slot = stamped_const_slot(&raw);
    let out = sim::run_hooked(&m_on, &[], &mut slot);
    let mut got = [0u32; 8];
    for (reg, id) in regs_on {
        if let (Reg::S(k @ 16..=23), Some(Val::Int(v))) = (reg, out.vars.get(&id)) {
            got[(k - 16) as usize] = *v;
        }
    }
    assert_eq!(got, raw, "raw words must stay untouched even when word 0 equals VIEW_TAG");

    let (m_off, _) = with_constants_switch(true, false, || {
        crate::driver::translate_with_registers(&prog).expect("translates")
    });
    assert_eq!(super::tests::validate(&m_off), None);
    assert!(queries(&m_off) >= 1, "default off must preserve existing T# query emission");
}

#[test]
fn plain_copies_to_f32_are_proven_while_image_use_keeps_rebuild() {
    let mut copy_tail = vec![
        0xBE82_0311, // s_mov_b32 s2, s17
        0x7E08_0202, // v_mov_b32 v4, s2
    ];
    copy_tail.extend(super::tests_valu::vop3(0x14b, 0, [256 + 4, 242, 244])); // v_fma_f32 v0, v4, 1.0, 2.0
    assert!(sbuf_load(&copy_tail).proven_numeric_const);

    let mut img_tail = fma_s16_s17();
    img_tail.extend([0xF000_1108, 0x0004_0B00]); // image_load v11, v[0:1], s[16:23] dmask:0x1 dim:1
    let load = sbuf_load(&img_tail);
    assert!(load.as_image && !load.proven_numeric_const && load.is_tsharp_with(true), "{load:?}");
    let (m, _) = with_constants_switch(true, true, || {
        crate::driver::translate_with_registers(&sbuf_program(&img_tail)).expect("translates")
    });
    assert_eq!(super::tests::validate(&m), None);
    assert!(
        super::tests::count(&m, victory_spirv::ops::Op::ImageQuerySizeLod)
            + super::tests::count(&m, victory_spirv::ops::Op::ImageQuerySize)
            >= 1,
        "an image consumer must keep the T# query rebuild"
    );
}

#[test]
fn numeric_const_proof_bails_conservatively() {
    // True descriptor tag comparison (s_cmp_eq_u32 s16, VIEW_TAG).
    let mut tag_cmp = fma_s16_s17();
    tag_cmp.extend([0xBF06_FF10, TAG]);
    assert!(!sbuf_load(&tag_cmp).proven_numeric_const, "tag compare must bail");

    // Non-numeric bit extraction consumer (s_bfe_u32 s2, s17, 0x10000e).
    let mut bfe = fma_s16_s17();
    bfe.extend([0x9382_FF11, 0x0010_000E]);
    assert!(!sbuf_load(&bfe).proven_numeric_const, "bitfield consumer must bail");

    // Spill via v_writelane_b32 v8, s16, 0.
    let mut spill = fma_s16_s17();
    spill.extend(super::tests_valu::vop3(0x361, 8, [16, 128, 0]));
    assert!(!sbuf_load(&spill).proven_numeric_const, "writelane spill must bail");

    // Cross-lane readback via v_readfirstlane_b32 s2, v4.
    let mut lane = vec![0x7E08_0211, 0x7E04_0504]; // v_mov_b32 v4, s17; v_readfirstlane_b32 s2, v4
    lane.extend(super::tests_valu::vop3(0x14b, 0, [2, 242, 244]));
    assert!(!sbuf_load(&lane).proven_numeric_const, "readfirstlane must bail");

    // M0-relative indirect register access (v_movrels_b32 v0, v4).
    let mut movrel = fma_s16_s17();
    movrel.push(0x7E00_8704);
    assert!(!sbuf_load(&movrel).proven_numeric_const, "v_movrels must bail");

    // Indirect control flow (s_setpc_b64 s[2:3]).
    let mut indirect = fma_s16_s17();
    indirect.push(0xBE80_2002);
    assert!(!sbuf_load(&indirect).proven_numeric_const, "s_setpc_b64 must bail");

    // Dead copy only (zero positive f32 consumers).
    assert!(!sbuf_load(&[0x7E08_0211]).proven_numeric_const, "dead copy must bail");

    // Implicit old-dst VGPR preserve leak (v_mov_b32 v4, s17; v_add_f32 v4, 1.0, v5).
    let mut preserve = fma_s16_s17();
    preserve.extend([0x7E08_0211, 0x0608_0AF2]);
    assert!(!sbuf_load(&preserve).proven_numeric_const, "implicit dst preserve must bail");

    // Agreeing phi (both arms assign s2 = s17).
    let mut phi_agree = vec![0xBF06_8000, 0xBF85_0002, 0xBE82_0311, 0xBF82_0001, 0xBE82_0311];
    phi_agree.extend(super::tests_valu::vop3(0x14b, 0, [2, 242, 244]));
    assert!(!sbuf_load(&phi_agree).proven_numeric_const, "agreeing phi must bail");

    // Disagreeing phi (one arm overwrites s17 = 0).
    let mut phi_disagree = vec![0xBF06_8000, 0xBF85_0001, 0xBE91_0380];
    phi_disagree.extend(super::tests_valu::vop3(0x14b, 0, [17, 242, 244]));
    assert!(!sbuf_load(&phi_disagree).proven_numeric_const, "disagreeing phi must bail");

    // Plain s_load_dwordx8 is never excluded by the constant rule.
    let mut sload_words = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF40C_0402, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[4:5], 0x0
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
    ];
    sload_words.extend(fma_s16_s17());
    sload_words.push(0xBF81_0000);
    let sload_prog = NativeProgram { code: sload_words.iter().flat_map(|w| w.to_le_bytes()).collect(), ..sbuf_program(&[]) };
    let p = victory_shader::spill::build(&sload_prog).expect("builds");
    let sload = super::tsharp_reads::analyse(&p).into_iter().find(|l| l.name == "s_load_dwordx8").expect("s_load_dwordx8");
    assert!(!sload.proven_numeric_const && sload.is_tsharp_with(true), "s_load_dwordx8 must stay untouched");
}

/// `VICTORY_SAT_FORMS`: size minus one, 0 for 0, without the saturating shape: the same fields.
#[test]
fn the_fields_are_the_same_without_the_saturating_shape() {
    let sat = |on: bool, dim, tag, shape| {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe { std::env::set_var("VICTORY_SAT_FORMS", if on { "1" } else { "0" }) };
        run(true, dim, Slot::stamped(TAG, 9 | tag, shape))
    };
    for (dim, tag) in [(1u32, 0u32), (2, 2 << 28), (5, 3 << 28), (3, 3 << 28)] {
        for shape in [[0; 4], [1; 4], [2, 1, 6, 1], [1000, 600, 5, 10], [16384, 16384, 2048, 15], [i32::MAX as u32; 4]] {
            assert_eq!(sat(true, dim, tag, shape), sat(false, dim, tag, shape), "dim {dim} {shape:?}");
        }
    }
}
