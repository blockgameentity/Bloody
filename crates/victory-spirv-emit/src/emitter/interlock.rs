//! The critical section of a primitive-ordered pixel program (`VK_EXT_fragment_shader_interlock`).
//!
//! The console runs such a program (`DB_SHADER_CONTROL` bit 16, `victory_shader::interlock`) with
//! overlapping fragments of one pixel in primitive order, so their read-modify-write of the UAVs
//! (`PS_PedTexturedCutOutTint_Zero`: three glc UAVs) happens one fragment after another. Here the
//! whole program is the section: `OpBeginInvocationInterlockEXT` is the first instruction of the
//! entry function (after its `Function` variables, which must come first) and
//! `OpEndInvocationInterlockEXT` precedes every `OpReturn` of it. That is the simplest placement
//! that holds the rules: both only in the entry function, outside any loop of their own, Begin
//! executed once and dominating every End, and exactly one End on each path that returns or ends in
//! `OpKill` (the pixel's `exp ... vm` kill): the section is left before the invocation is. A tighter section (from the
//! POPS packer wait to `s_sendmsg MSG_ORDERED_PS_DONE`) would let more of the shader run
//! concurrently, but those two points are not at one structured level in general.
//!
//! Detection is the register bit, not a hash list: [`wanted`]. Word level, after every other pass
//! (so none of them sees the pair), keyed by `VICTORY_INTERLOCK` and the device's answer.

use victory_shader::native::{NativeProgram, StageIo};
use victory_shader::HwStage;

const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LABEL: u32 = 248;
const OP_KILL: u32 = 252;
const OP_RETURN: u32 = 253;
const OP_TERMINATE: u32 = 4416;
const OP_BEGIN: u32 = 5364;
const OP_END: u32 = 5365;

/// Whether `program` is made with the interlock: a pixel program whose `DB_SHADER_CONTROL` says
/// primitive ordered, on a device with the feature, with `VICTORY_INTERLOCK` not 0. A POPS
/// program that is not (no feature, switch off) is tallied for `interlock.unsupported`. Or one whose 64-bit
/// image atomics are made with it (`image_atomic64.rs`).
pub(crate) fn wanted(program: &NativeProgram, ir: &victory_shader::ir::Program) -> bool {
    pops(program) || super::image_atomic64::wanted(program, ir)
}

/// Whether the console runs `program` primitive ordered.
pub(crate) fn is_pops(program: &NativeProgram) -> bool {
    matches!(&program.io, StageIo::Ps { db_shader_control, .. }
        if program.stage == HwStage::Ps && victory_shader::interlock::is_pops(*db_shader_control))
}

fn pops(program: &NativeProgram) -> bool {
    let StageIo::Ps { db_shader_control, .. } = &program.io else {
        return false;
    };
    if program.stage != HwStage::Ps || !victory_shader::interlock::is_pops(*db_shader_control) {
        return false;
    }
    if victory_shader::interlock::enabled() {
        victory_shader::interlock::note_ordered();
        true
    } else {
        victory_shader::interlock::note_unordered();
        false
    }
}

/// Whether `program` enables `EarlyFragmentTests`: pixel stage with `VICTORY_EARLY_DEPTH`
/// on, `DB_SHADER_CONTROL` bit 12 (`DEPTH_BEFORE_SHADER`) set, no depth/stencil/mask
/// export bits (`0..=2 | 8`), and no coverage/depth/stencil-ref output.
pub(crate) fn early_depth_wanted(program: &NativeProgram, io: &victory_shader::io::Io) -> bool {
    const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
    const EXPORTS: u32 = 0b111 | (1 << 8);
    if program.stage != HwStage::Ps || !victory_shader::emit::early_depth() {
        return false;
    }
    let StageIo::Ps { db_shader_control, .. } = &program.io else {
        return false;
    };
    (db_shader_control & DEPTH_BEFORE_SHADER) != 0
        && (db_shader_control & EXPORTS) == 0
        && !io.exports.iter().any(|e| matches!(e.target, victory_shader::io::Target::Depth))
        && !io.psv.as_ref().is_some_and(|psv| {
            psv.outputs.iter().any(|o| matches!(o.semantic_kind, 14 | 17 | 18 | 19 | 20))
        })
}

/// `spirv` with Begin at the top of its entry function and End before each of its returns and kills.
/// `None` when the module has no entry function to wrap (the caller keeps the module and the
/// translation is refused by its validator, which sees the capability without the pair).
pub(crate) fn wrap(spirv: &[u8]) -> Option<Vec<u8>> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return None;
    }
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + 8);
    out.extend_from_slice(&words[..5]);
    let entry = entry_function(&words)?;
    let (mut at, mut in_entry, mut begun, mut wrapped) = (5, false, false, false);
    // Between OpLabel and the first non-variable instruction of the entry block.
    let mut after_label = false;
    while at < words.len() {
        let head = words[at];
        let (op, count) = (head & 0xffff, (head >> 16) as usize);
        if count == 0 || at + count > words.len() {
            return None;
        }
        if after_label && op != OP_VARIABLE {
            out.push(1 << 16 | OP_BEGIN);
            after_label = false;
            begun = true;
        }
        match op {
            OP_FUNCTION => in_entry = words[at + 2] == entry,
            OP_FUNCTION_END => in_entry = false,
            OP_LABEL if in_entry && !begun => after_label = true,
            OP_RETURN | OP_KILL | OP_TERMINATE if in_entry => {
                out.push(1 << 16 | OP_END);
                wrapped = true;
            }
            _ => {}
        }
        out.extend_from_slice(&words[at..at + count]);
        at += count;
    }
    let _ = wrapped;
    begun.then(|| out.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// The id of the module's first entry point's function.
fn entry_function(words: &[u32]) -> Option<u32> {
    let mut at = 5;
    while at < words.len() {
        let (op, count) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if count == 0 || at + count > words.len() {
            return None;
        }
        if op == OP_ENTRY_POINT {
            return words.get(at + 2).copied();
        }
        at += count;
    }
    None
}

