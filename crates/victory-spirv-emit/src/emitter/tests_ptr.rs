//! The program the `VICTORY_PTR_CHECK` tests emit, and the switch's helper:
//! both are shared by this module's tests and `sanitize`'s, so they live in
//! one place.
//!
//! Every emission here validates its module with `spirv-val` on the way out
//! (`driver::emit`), so a guard the validator refuses fails the test that
//! emits it rather than a frame.

/// A program whose guarded `s_load_dwordx4` is one of the physical reads the
/// `VICTORY_PTR_CHECK` guard covers: the descriptor table `s[0:1]` names, read
/// through the address `s[4:5]` holds.
#[allow(dead_code)] pub(crate) fn guarded_load_program() -> Vec<u8> {
    let words: [u32; 6] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xFA00_0000,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF81_0000, // s_endpgm
    ];
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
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
    crate::driver::translate_program(&program)
        .expect("it translates")
        .spirv
}

/// A program whose guarded `buffer_store_dword` is the write the
/// `VICTORY_PTR_CHECK` guard covers.
///
/// The store's descriptor must be one the tracer accepts — `resource.rs` wants
/// it *loaded* or *built* — so the program loads `s[40:43]` from the table
/// `s[0:1]` names and then stores through it. The load's destination SGPR is
/// the `data` field, bits 6..12 of the SMEM opcode (`gfx10/fields/decode.rs`):
/// for `s_load_dwordx4` the value is the first SGPR, so `s[40:43]` is 40,
/// which is `0xF4080A02` — `0xF4080202` is the same instruction writing
/// `s[8:11]`.
#[allow(dead_code)] pub(crate) fn guarded_store_program() -> Vec<u8> {
    let words: [u32; 8] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02, // s_load_dwordx4 s[40:43], s[4:5], 0x0
        0xFA00_0000,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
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
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    crate::driver::translate_program(&program)
        .expect("it translates")
        .spirv
}

/// Emits with `VICTORY_PTR_CHECK` set to `1` or `0` (and `VICTORY_PTR_COUNT`
/// with it: these tests check the refusal count too), then puts the
/// environment back however the emission ends.
///
/// The emission validates its module on the way out, so a guard the validator
/// refuses fails here rather than in a frame.
#[allow(dead_code)] pub(crate) fn with_ptr_check<T>(on: bool, body: impl FnOnce() -> T) -> T {
    with_guard(on, on, body)
}

/// Emits with the guard set to `check` and the refusal count to `count`.
#[allow(dead_code)] pub(crate) fn with_guard<T>(check: bool, count: bool, body: impl FnOnce() -> T) -> T {
    let vars = ["VICTORY_PTR_CHECK", "VICTORY_PTR_COUNT"];
    let before = vars.map(std::env::var_os);
    // SAFETY: the emitter only reads the variables, and the tests that set
    // them emit through here.
    unsafe {
        std::env::set_var(vars[0], if check { "1" } else { "0" });
        std::env::set_var(vars[1], if count { "1" } else { "0" });
    }
    let out = body();
    for (var, value) in vars.into_iter().zip(before) {
        // SAFETY: as above.
        unsafe {
            match value {
                Some(value) => std::env::set_var(var, value),
                None => std::env::remove_var(var),
            }
        }
    }
    out
}

/// The guard reads the range table *through* the header parameter slot 62 names:
/// the header (fixed address) holds the address of the current immutable table
/// (`victory_vulkan::sanitize_publish`), so the scan never reads a table the
/// host is half way through rewriting. The helper holding the scan therefore
/// converts two addresses to pointers (header, then table), where it used to
/// convert one, and the second is a loaded word, not the slot's value.
#[test]
fn the_guard_scans_the_table_the_header_names() {
    use super::tests::compute_module_with;
    use victory_spirv::ops::Op;
    use victory_spirv::parse::parse;
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let on = super::ptr_regs::tests::unforced(|| with_ptr_check(true, || {
        compute_module_with(
            &[
                0xBE84_0300, // s_mov_b32 s4, s0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
                0xFA00_0000,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xBF81_0000, // s_endpgm
            ],
            4,
            layout,
        )
    }));
    let insts = parse(&on).expect("valid module");
    let mut converts = Vec::new();
    let mut in_scan_fn = false;
    let mut scan_converts = Vec::new();
    for i in &insts {
        if i.op == Op::Function as u32 {
            converts.clear();
        } else if i.op == Op::ConvertUToPtr as u32 {
            // operands: result type, result id, operand
            converts.push(i.operands[2]);
        } else if i.op == Op::LoopMerge as u32 {
            in_scan_fn = true;
        } else if i.op == Op::FunctionEnd as u32 {
            if in_scan_fn {
                scan_converts = converts.clone();
            }
            in_scan_fn = false;
        }
    }
    assert_eq!(scan_converts.len(), 2, "header, then the table it names");
    assert_ne!(scan_converts[0], scan_converts[1], "the second pointer is a loaded word");
}

/// The snapshot form (`ptr_regs`): the table is read once in `main`'s entry
/// block (header, table, count and the two hot ranges: `Private` stores), the
/// per-access check compares against the hot ranges inline and calls the scan
/// only on a double miss, and the module still validates (`emit` runs
/// `spirv-val`). A refusal still stores the zero result and raises the flag.
#[test]
fn the_snapshot_form_reads_the_table_once_and_still_scans() {
    use super::ptr_regs::tests::forced;
    use victory_spirv::enums::StorageClass;
    use victory_spirv::ops::Op;
    let old = super::ptr_regs::tests::unforced(|| with_ptr_check(true, guarded_load_program));
    let new = forced(|| with_ptr_check(true, guarded_load_program));
    assert_ne!(old, new);
    let insts = victory_spirv::parse::parse(&new).expect("it parses");
    let privates = insts
        .iter()
        .filter(|i| {
            i.op == Op::Variable as u32 && i.operands.get(2) == Some(&(StorageClass::Private as u32))
        })
        .count();
    assert_eq!(privates, 7, "seven snapshot variables");
    let loops = insts.iter().filter(|i| i.op == Op::LoopMerge as u32).count();
    assert_eq!(loops, 1, "the scan stays a loop, in its own function");
}

/// `VICTORY_DEVMEM_BITMAP=1`: a guarded store marks its granule with one
/// `OpAtomicOr` (and the module validates); without it there is none.
#[test]
fn the_devmem_bitmap_adds_one_atomic_or_per_guarded_store_when_asked() {
    use victory_spirv::ops::Op;
    let count = |spirv: &[u8]| {
        victory_spirv::parse::parse(spirv).expect("valid").iter().filter(|i| i.op == Op::AtomicOr as u32).count()
    };
    let plain = with_ptr_check(true, guarded_store_program);
    // SAFETY: the emitter only reads the variable; nextest runs this test in its own process.
    unsafe { std::env::set_var("VICTORY_DEVMEM_BITMAP", "1") };
    let marked = with_ptr_check(true, guarded_store_program);
    assert_eq!(count(&plain), 0);
    assert!(count(&marked) >= 1, "the store helper carries the mark");
}
