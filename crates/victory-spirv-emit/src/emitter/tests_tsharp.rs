//! `VICTORY_TSHARP_FIELDS`: a program that reads its T#'s size from the descriptor words
//! (`CS_MinTimestepReduce`'s inlined `GetDimensions()`) gets the shape of the image the slot
//! names, not the stamp's record words. Run on the interpreter over a fake table slot whose
//! image query answers a chosen shape.
use std::collections::BTreeMap;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

use super::sim::{self, Val, mem::Hooks};

const TABLE: u64 = 0x7100_0000;
const TAG: u32 = 0x4549_5676;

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

struct Slot {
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
