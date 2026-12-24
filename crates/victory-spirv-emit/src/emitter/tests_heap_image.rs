//! `VICTORY_DESC_HEAP=1`: a table T# + S# sample reads the descriptor heap by
//! index and the guarded descriptor loads disappear (`heap_image`).

use victory_shader::emit::{IMMEDIATE_SAMPLER_BASE, TABLE_INDEX_BASE};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::heap_image::module_uses_descriptor_heap;
use super::tests::{count, validate};
use super::tests_image_sample::mimg_dim;

/// `s_mov s4,s0; s_mov s5,0; s_load_dwordx8 s[8:15],[s4:5],0x20;
/// s_load_dwordx4 s[16:19],[s4:5],0x40; waitcnt; <image_sample dim>; endpgm`.
fn program(dim: u8) -> NativeProgram {
    program_with(dim, false)
}

/// `literal`: the S# is four `s_mov_b32` constants, not a table load.
fn program_with(dim: u8, literal: bool) -> NativeProgram {
    let mut words: Vec<u32> = vec![
        0xBE84_0300,
        0xBE85_0380,
        0xF40C_0202, // s_load_dwordx8 s8
        0xFA00_0020,
    ];
    if literal {
        words.extend([0xBE90_03FF, 0x92, 0xBE91_03FF, 0xC0_0000, 0xBE92_03FF, 0x1450_0000, 0xBE93_0380]);
    } else {
        words.extend([0xF408_0402, 0xFA00_0040]); // s_load_dwordx4 s16
    }
    words.extend([
        0xBF8C_C07F,
        0x7E00_0280, // v0..v2 distinct
        0x7E02_0281,
        0x7E04_0282,
    ]);
    words.extend(mimg_dim(dim, 0x20, 10, 0, 0xF, false, false));
    words.push(0xBF81_0000);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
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
        io: StageIo::Cs(ComputeIo { threads: [64, 1, 1], rsrc2: 0 }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate(dim: u8, heap: bool) -> Vec<u8> {
    translate_with(program(dim), heap, false)
}

fn translate_with(p: NativeProgram, heap: bool, sampler_state: bool) -> Vec<u8> {
    let before = std::env::var_os("VICTORY_DESC_HEAP");
    // SAFETY: the emitter only reads the variable; nextest runs one test per process.
    unsafe { std::env::set_var("VICTORY_DESC_HEAP", if heap { "1" } else { "0" }) };
    let before_s = std::env::var_os("VICTORY_SAMPLER_STATE");
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", if sampler_state { "1" } else { "0" }) };
    let t = crate::driver::translate_program(&p).expect("it translates");
    // SAFETY: as above.
    unsafe {
        match before {
            Some(v) => std::env::set_var("VICTORY_DESC_HEAP", v),
            None => std::env::remove_var("VICTORY_DESC_HEAP"),
        }
        match before_s {
            Some(v) => std::env::set_var("VICTORY_SAMPLER_STATE", v),
            None => std::env::remove_var("VICTORY_SAMPLER_STATE"),
        }
    }
    if let Some(e) = validate(&t.spirv) {
        panic!("not valid SPIR-V: {e}");
    }
    t.spirv
}

#[test]
fn a_table_sample_reads_the_heap_by_index() {
    for dim in [0u8, 1, 2] {
        let off = translate(dim, false);
        let on = translate(dim, true);
        assert!(!module_uses_descriptor_heap(&off));
        assert!(module_uses_descriptor_heap(&on), "dim {dim}");
        // The image and the sampler: two heap chains, two loads from them.
        assert_eq!(count(&on, Op::UntypedAccessChainKHR), 2, "dim {dim}");
        // No guarded descriptor load, no resolve: no helper is called at all.
        assert_eq!(count(&on, Op::FunctionCall), 0, "dim {dim}");
        assert!(count(&off, Op::FunctionCall) > 0, "the guarded form calls helpers");
        assert!(on.len() < off.len(), "dim {dim}: {} < {}", on.len(), off.len());
        // The sample is the same op; the guarded 2D form has a second arm for a
        // 2D-array view (`image_ext::with_sample_alias`), the heap form has its own type.
        let arms = if dim == 1 { 2 } else { 1 };
        assert_eq!(arms * count(&on, Op::ImageSampleExplicitLod), count(&off, Op::ImageSampleExplicitLod));
    }
}

/// The index is `block[TABLE_INDEX_BASE + slot]` plus the constant offsets
/// (0x20 / 32 = 1 descriptor for the T#, 0x40 / 16 = 4 for the S#).
#[test]
fn the_index_is_the_published_table_index_plus_the_offset() {
    let on = translate(1, true);
    let ops = parse(&on).expect("parses");
    let has_const = |value: u32| {
        ops.iter().any(|i| i.op == Op::Constant as u32 && i.operands.get(2) == Some(&value))
    };
    assert!(has_const(TABLE_INDEX_BASE), "block slot {TABLE_INDEX_BASE}");
    assert!(has_const(1), "T# one descriptor in");
    // The S# is ignored (the legacy path bakes one sampler per view): sampler slot 0,
    // and the index is held to the heap's user range.
    assert!(has_const(victory_shader::emit::HEAP_USER_SLOTS - 1), "index clamp");
    let _ = IMMEDIATE_SAMPLER_BASE;
}

/// `s_buffer_load_dwordx4 s[20:23], s[8:11], 0x10` where `s[8:11]` is a CBV
/// loaded from a table at 0x20: a buffer descriptor of the heap, one block
/// pointer, four dword loads, and none of the guarded helpers.
#[test]
fn a_table_cbv_is_read_through_a_heap_buffer() {
    let mut words: Vec<u32> = vec![
        0xBE84_0300,
        0xBE85_0380,
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x20
        0xFA00_0020,
        0xBF8C_C07F,
        0xF42C_0504, // s_buffer_load_dwordx4 s[20:23], s[8:11], 0x10
        0xFA00_0010,
        0xBF8C_C07F,
        0x7E00_0214, // v_mov_b32 v0, s20 (a use)
        0xBF81_0000,
    ];
    let _ = &mut words;
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let make = |heap: bool| {
        let mut p = program(1);
        p.code = code.clone();
        let before = std::env::var_os("VICTORY_DESC_HEAP");
        // SAFETY: one test per process under nextest.
        unsafe { std::env::set_var("VICTORY_DESC_HEAP", if heap { "1" } else { "0" }) };
        let t = crate::driver::translate_program(&p).expect("translates");
        // SAFETY: as above.
        unsafe {
            match before {
                Some(v) => std::env::set_var("VICTORY_DESC_HEAP", v),
                None => std::env::remove_var("VICTORY_DESC_HEAP"),
            }
        }
        if let Some(e) = validate(&t.spirv) {
            panic!("not valid SPIR-V: {e}");
        }
        t.spirv
    };
    let (off, on) = (make(false), make(true));
    assert!(module_uses_descriptor_heap(&on));
    assert_eq!(count(&on, Op::BufferPointerEXT), 1);
    assert_eq!(count(&on, Op::FunctionCall), 0, "no guarded helper");
    assert!(count(&off, Op::FunctionCall) > 0);
}

/// Both switches no longer exclude each other: heap form carries the S#.
#[test]
fn heap_form_carries_sampler_state() {
    use super::heap_image::{SAMPLER_STATE_IN_HEAP_FORM, form_allowed};
    assert!(SAMPLER_STATE_IN_HEAP_FORM);
    assert!(form_allowed(true, true));
    assert!(!form_allowed(false, true));
}

/// A literal S# is a named specialization constant (the host sets it to the
/// sampler heap slot) and the module is heap form.
#[test]
fn a_literal_sharp_is_a_named_heap_slot_constant() {
    let spv = translate_with(program_with(1, true), true, true);
    assert!(module_uses_descriptor_heap(&spv));
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let e = victory_shader::sampler_spec::entries(&words);
    assert_eq!(e.len(), 1, "one literal S#");
    assert_eq!(e[0].spec_id, 0);
    assert!(!e[0].compare);
    let w = [0x92, 0xc0_0000, 0x1450_0000, 0];
    assert_eq!(e[0].canonical, victory_shader::sampler_state::canonical(w, false));
}

/// A table S# (words known only at run time) is hashed in the shader to a hashed-range
/// sampler heap slot: heap form, no spec constants, one `OpUMod`.
#[test]
fn a_table_sharp_is_hashed_to_a_sampler_heap_slot() {
    let spv = translate_with(program(1), true, true);
    assert!(module_uses_descriptor_heap(&spv));
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert!(victory_shader::sampler_spec::entries(&words).is_empty());
    assert!(count(&spv, Op::UMod) >= 1, "bucket % hashed slots");
}

/// A device without `VK_EXT_descriptor_heap` (Pascal) never builds a heap-form module.
#[test]
fn heap_form_needs_the_device_extension() {
    use super::heap_image::device_can_run_heap_form as ok;
    assert!(!ok(false, true), "Pascal: heap-form module refused");
    assert!(ok(false, false), "legacy module runs anywhere");
    assert!(ok(true, true));
    assert!(ok(true, false));
}

const TABLE: u64 = 0x1_0000_0000;
/// Never, less, ... the S#'s compare function, word 0 bits 12-14: less-equal.
const LEQUAL: u32 = 3 << 12;

/// `v0` = dref, `v1`, `v2` = u, v; then each MIMG opcode of `ops`, the `k`th into `v<8+k>`.
/// The S# is table words (at 0x40) or, with `literal`, constants.
fn compare_program(literal: bool, at: [f32; 3], ops: &[u8]) -> NativeProgram {
    let mut words: Vec<u32> = vec![0xBE84_0300, 0xBE85_0380, 0xF40C_0202, 0xFA00_0020];
    if literal {
        words.extend([0xBE90_03FF, 0x92 | LEQUAL, 0xBE91_03FF, 0xC0_0000, 0xBE92_03FF, 0x1450_0000, 0xBE93_0380]);
    } else {
        words.extend([0xF408_0402, 0xFA00_0040]);
    }
    words.push(0xBF8C_C07F);
    for (k, x) in at.iter().enumerate() {
        words.extend([0x7E00_02FF | (k as u32) << 17, x.to_bits()]);
    }
    for (k, op) in ops.iter().enumerate() {
        words.extend(mimg_dim(1, *op, 8 + k as u8, 0, 0x1, false, false));
    }
    words.push(0xBF81_0000);
    let mut p = program(1);
    p.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    p
}

/// A table holding the S# at 0x40, a 7x5 image whose gathers answer `texels`.
struct Footprint {
    texels: [f32; 4],
    reads: usize,
}

impl super::sim::mem::Hooks for Footprint {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| {
            let at = address.wrapping_add(k).wrapping_sub(TABLE);
            let word: u32 = match at / 4 {
                16 => 0x92 | LEQUAL,
                17 => 0xC0_0000,
                18 => 0x1450_0000,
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
        (op == Op::ImageGather as u32).then(|| {
            self.reads += 1;
            self.texels[(self.reads - 1) % 4]
        })
    }
    fn image_query(&mut self, _: u32) -> Option<[u32; 3]> {
        Some([7, 5, 1])
    }
}

/// The module without its heap handle loads: the interpreter has no untyped chains,
/// and no image instruction it runs reads a handle.
fn without_heap_handles(spirv: &[u8]) -> Vec<u8> {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut out = words[..5].to_vec();
    let mut chains = std::collections::HashSet::new();
    let mut at = 5;
    while at < words.len() {
        let inst = &words[at..at + (words[at] >> 16) as usize];
        at += inst.len();
        let op = inst[0] & 0xffff;
        if op == Op::UntypedAccessChainKHR as u32 {
            chains.insert(inst[2]);
        } else if !(op == Op::Load as u32 && chains.contains(&inst[3])) {
            out.extend_from_slice(inst);
        }
    }
    out.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Translates under the switches (validated) and runs one lookup over `texels`.
fn compared(literal: bool, sampler_state: bool, dref: f32, uv: [f32; 2], texels: [f32; 4]) -> f32 {
    // SAFETY: nextest runs one test per process.
    unsafe {
        std::env::set_var("VICTORY_DESC_HEAP", "1");
        std::env::set_var("VICTORY_SAMPLER_STATE", if sampler_state { "1" } else { "0" });
        std::env::set_var("VICTORY_PTR_CHECK", "0");
    }
    let p = compare_program(literal, [dref, uv[0], uv[1]], &[0x2f]);
    let (spirv, registers) = crate::driver::translate_with_registers(&p).expect("translates");
    assert_eq!(validate(&spirv), None);
    assert!(module_uses_descriptor_heap(&spirv), "a level-0 comparison is converted");
    assert_eq!(count(&spirv, Op::ImageGather), 1);
    assert_eq!(count(&spirv, Op::ImageSampleExplicitLod), 0, "no filtered depth");
    let mut host = Footprint { texels, reads: 0 };
    let out = super::sim::run_hooked(&without_heap_handles(&spirv), &[], &mut host);
    assert_eq!(host.reads % 4, 0);
    let var = registers.iter().find(|(reg, _)| *reg == victory_shader::ir::Reg::V(8)).expect("result").1;
    f32::from_bits(out.vars[&var].bits().expect("a word"))
}

/// A heap-image comparison answers the filtered comparison, never the depth: all pass 1,
/// all fail 0, and between them the bilinear blend of the four results.
#[test]
fn a_heap_comparison_filters_the_four_results() {
    let uv = [0.3f32, 0.7];
    let (fx, fy) = ((uv[0] * 7.0 - 0.5).fract(), (uv[1] * 5.0 - 0.5).fract());
    for (literal, sampler_state) in [(true, false), (false, false), (true, true), (false, true)] {
        let run = |texels| compared(literal, sampler_state, 0.5, uv, texels);
        let case = format!("literal {literal} sampler state {sampler_state}");
        assert_eq!(run([0.9, 0.8, 0.7, 0.6]), 1.0, "{case}");
        assert_eq!(run([0.1, 0.2, 0.3, 0.4]), 0.0, "{case}");
        // Gather order (u0,v1) (u1,v1) (u1,v0) (u0,v0): the results are 1, 0, 1, 0.
        let p = [1.0f32, 0.0, 1.0, 0.0];
        let top = p[3] + (p[2] - p[3]) * fx;
        let bottom = p[0] + (p[1] - p[0]) * fx;
        let want = top + (bottom - top) * fy;
        let got = run([0.9, 0.1, 0.9, 0.1]);
        assert!((got - want).abs() < 1e-5 && want > 0.0 && want < 1.0, "{case}: {got} != {want}");
    }
}

/// Under `VICTORY_SAMPLER_STATE` a sample left on Set 1 has no sampler array and would
/// compare nothing: a comparison with a named level keeps the whole module legacy.
#[test]
fn a_comparison_with_no_footprint_keeps_the_module_legacy() {
    // SAFETY: nextest runs one test per process.
    unsafe { std::env::set_var("VICTORY_DESC_HEAP", "1") };
    // image_sample_lz, then image_sample_c_l.
    let mixed = compare_program(true, [0.5, 0.3, 0.7], &[0x27, 0x2c]);
    for (sampler_state, heap) in [("1", false), ("0", true)] {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", sampler_state) };
        let t = crate::driver::translate_program(&mixed).expect("translates");
        assert_eq!(validate(&t.spirv), None);
        assert_eq!(module_uses_descriptor_heap(&t.spirv), heap, "VICTORY_SAMPLER_STATE={sampler_state}");
        if !heap {
            assert!(count(&t.spirv, Op::ImageSampleDrefExplicitLod) > 0, "compared on Set 1");
        }
    }
}
