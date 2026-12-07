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
pub(crate) fn guarded_load_program() -> Vec<u8> {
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
pub(crate) fn guarded_store_program() -> Vec<u8> {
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
pub(crate) fn with_ptr_check<T>(on: bool, body: impl FnOnce() -> T) -> T {
    with_guard(on, on, body)
}

/// Emits with the guard set to `check` and the refusal count to `count`.
pub(crate) fn with_guard<T>(check: bool, count: bool, body: impl FnOnce() -> T) -> T {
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
