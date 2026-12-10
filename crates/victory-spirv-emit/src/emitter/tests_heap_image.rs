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
    let mut words: Vec<u32> = vec![
        0xBE84_0300,
        0xBE85_0380,
        0xF40C_0202, // s_load_dwordx8 s8
        0xFA00_0020,
        0xF408_0402, // s_load_dwordx4 s16
        0xFA00_0040,
        0xBF8C_C07F,
        0x7E00_0280, // v0..v2 distinct
        0x7E02_0281,
        0x7E04_0282,
    ];
    words.extend(mimg_dim(dim, 0x20, 10, 0, 0xF, false, false));
    words.push(0xBF81_0000);
    NativeProgram {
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
    let before = std::env::var_os("VICTORY_DESC_HEAP");
    // SAFETY: the emitter only reads the variable; nextest runs one test per process.
    unsafe { std::env::set_var("VICTORY_DESC_HEAP", if heap { "1" } else { "0" }) };
    let t = crate::driver::translate_program(&program(dim)).expect("it translates");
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
        // The sample is the same op.
        assert_eq!(count(&on, Op::ImageSampleExplicitLod), count(&off, Op::ImageSampleExplicitLod));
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

/// The S# must win until heap form can carry it: both switches = legacy form.
#[test]
fn heap_form_yields_to_sampler_state() {
    use super::heap_image::{form_allowed, SAMPLER_STATE_IN_HEAP_FORM};
    assert!(form_allowed(true, false));
    assert!(!form_allowed(false, false));
    assert!(!form_allowed(false, true));
    assert_eq!(form_allowed(true, true), SAMPLER_STATE_IN_HEAP_FORM);
    assert!(!SAMPLER_STATE_IN_HEAP_FORM, "flip only with the sampler branch's index");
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
