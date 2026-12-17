//! `VK_EXT_fragment_shader_interlock` for primitive-ordered pixel programs (`emitter::interlock`).
//!
//! Proved here: a program whose `DB_SHADER_CONTROL` has bit 16 is made with the capability, the
//! extension, `PixelInterlockOrderedEXT`, and Begin/End in its entry function, and `spirv-val`
//! accepts it; without the bit, without the device feature or with `VICTORY_INTERLOCK=0`'s
//! equivalent the module is the old one; and on a hand-built module with several returns and
//! kill paths every path executes Begin exactly once and End at most once, never End without
//! Begin (what the extension requires of the entry function).

use std::collections::HashMap;

use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::tests::validate;

const S_ENDPGM: u32 = 0xBF81_0000;
const OP_BEGIN: u32 = 5364;
const OP_END: u32 = 5365;

fn program(db_shader_control: u32) -> NativeProgram {
    let words = [0x7E08_0300u32, S_ENDPGM]; // v_mov_b32 v4, v0
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control, cb_shader_mask: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn words(spirv: &[u8]) -> Vec<u32> {
    spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// (opcode, operands) of every instruction.
fn insts(w: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let (mut at, mut out) = (5, Vec::new());
    while at < w.len() {
        let (op, n) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        out.push((op, w[at + 1..at + n].to_vec()));
        at += n;
    }
    out
}

fn translate(db: u32, device_has_it: bool) -> Vec<u8> {
    victory_shader::interlock::with_supported(device_has_it, || {
        crate::driver::translate_program(&program(db)).expect("translates").spirv
    })
}

fn count(spirv: &[u8], op: u32) -> usize {
    insts(&words(spirv)).iter().filter(|(o, _)| *o == op).count()
}

#[test]
fn a_pops_program_gets_the_interlock_and_validates() {
    let spirv = translate(0x0001_0240, true);
    if let Some(error) = validate(&spirv) {
        panic!("spirv-val refused the interlock module:\n{error}");
    }
    let all = insts(&words(&spirv));
    assert!(all.iter().any(|(o, a)| *o == 17 && a == &[5378]), "OpCapability FragmentShaderPixelInterlockEXT");
    assert!(
        all.iter().any(|(o, a)| *o == 10 && a.len() >= 2 && a[0] == u32::from_le_bytes(*b"SPV_")),
        "OpExtension SPV_EXT_fragment_shader_interlock"
    );
    assert!(all.iter().any(|(o, a)| *o == 16 && a.get(1) == Some(&5366)), "OpExecutionMode PixelInterlockOrderedEXT");
    assert_eq!((count(&spirv, OP_BEGIN), count(&spirv, OP_END)), (1, 1));
    // Begin first (after the entry block's variables), End right before the return.
    let order: Vec<u32> = all.iter().map(|(o, _)| *o).filter(|o| [OP_BEGIN, OP_END].contains(o)).collect();
    assert_eq!(order, [OP_BEGIN, OP_END]);
}

#[test]
fn without_the_bit_the_feature_or_the_switch_the_module_is_the_old_one() {
    let plain = translate(0x0000_0010, true);
    assert_eq!((count(&plain, OP_BEGIN), count(&plain, OP_END)), (0, 0));
    assert!(!insts(&words(&plain)).iter().any(|(o, a)| *o == 17 && a == &[5378]));
    // POPS bit but the device lacks the feature: the unordered module, counted.
    let before = victory_shader::interlock::unsupported();
    let none = translate(0x0001_0240, false);
    assert_eq!((count(&none, OP_BEGIN), count(&none, OP_END)), (0, 0));
    assert!(victory_shader::interlock::unsupported() > before, "interlock.unsupported counts it");
    assert!(validate(&none).is_none());
    // The device bit is part of the cache folder.
    victory_shader::interlock::with_supported(true, || assert_eq!(victory_shader::interlock::key_suffix(), "-il"));
    victory_shader::interlock::with_supported(false, || assert_eq!(victory_shader::interlock::key_suffix(), ""));
}

/// A tiny emitter-shaped module: `if c { store; return } else if d { kill } else { return }`,
/// the paths the title's exports and `vm` kills make. `wrap` must put one Begin at the top and
/// one End before each `OpReturn`, none before the kill.
fn branching_module() -> Vec<u8> {
    let mut m: Vec<u32> = vec![0x0723_0203, 0x0001_0300, 0, 40, 0];
    let mut op = |code: u32, args: &[u32]| {
        m.push((args.len() as u32 + 1) << 16 | code);
        m.extend_from_slice(args);
    };
    let (void, func, boolean, flt, ptr, out, c, t, f, main) = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    let (entry, a, b, k, r) = (11, 12, 13, 14, 15);
    op(17, &[1]); // Shader
    op(17, &[5378]);
    let name = b"SPV_EXT_fragment_shader_interlock\0\0\0\0";
    let packed: Vec<u32> = name.chunks(4).take(9).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    op(10, &packed);
    op(14, &[0, 1]); // memory model Logical GLSL450
    op(15, &[4, main, u32::from_le_bytes(*b"main"), 0, out]);
    op(16, &[main, 7]);
    op(16, &[main, 5366]);
    op(71, &[out, 30, 0]); // Location 0
    op(19, &[void]);
    op(33, &[func, void]);
    op(20, &[boolean]);
    op(22, &[flt, 32]);
    op(32, &[ptr, 3, flt]);
    op(59, &[ptr, out, 3]);
    op(43, &[flt, c, 0x3f80_0000]);
    op(41, &[boolean, t]);
    op(42, &[boolean, f]);
    op(54, &[void, main, 0, func]);
    op(248, &[entry]);
    op(247, &[r, 0]); // selection merge
    op(250, &[t, a, b]);
    op(248, &[a]);
    op(62, &[out, c]);
    op(253, &[]);
    op(248, &[b]);
    op(247, &[16, 0]);
    op(250, &[f, k, 17]);
    op(248, &[k]);
    op(252, &[]); // OpKill
    op(248, &[17]);
    op(253, &[]);
    op(248, &[16]);
    op(255, &[]);
    op(248, &[r]);
    op(255, &[]);
    op(56, &[]);
    m.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Walks every path of the entry function and tallies Begin/End on it.
fn paths(spirv: &[u8]) -> Vec<(usize, usize, bool)> {
    let all = insts(&words(spirv));
    let mut blocks: HashMap<u32, Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut cur = 0;
    let mut first = None;
    for (o, a) in all {
        match o {
            248 => {
                cur = a[0];
                first.get_or_insert(cur);
                blocks.entry(cur).or_default();
            }
            _ if cur != 0 => blocks.get_mut(&cur).expect("block").push((o, a)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    let mut stack = vec![(first.expect("entry"), 0usize, 0usize)];
    while let Some((label, mut begins, mut ends)) = stack.pop() {
        for (o, a) in &blocks[&label] {
            match *o {
                OP_BEGIN => begins += 1,
                OP_END => ends += 1,
                253 => out.push((begins, ends, false)),
                252 => out.push((begins, ends, true)),
                250 => {
                    stack.push((a[1], begins, ends));
                    stack.push((a[2], begins, ends));
                }
                249 => stack.push((a[0], begins, ends)),
                _ => {}
            }
        }
    }
    out
}

#[test]
fn begin_and_end_execute_once_on_every_path_including_kills() {
    let wrapped = crate::emitter::interlock::wrap(&branching_module()).expect("an entry function");
    assert!(validate(&wrapped).is_none(), "the wrapped module validates");
    let walked = paths(&wrapped);
    // Two returns and one kill.
    assert_eq!(walked.len(), 3, "{walked:?}");
    for (begins, ends, killed) in walked {
        assert_eq!(begins, 1, "Begin once on every path");
        // A returning path ends the section once; a killed invocation ends it by terminating.
        assert_eq!(ends, usize::from(!killed), "End once before a return, none before a kill");
    }
}

fn has_early_fragment_tests(spirv: &[u8]) -> bool {
    insts(&words(spirv))
        .iter()
        .any(|(o, a)| *o == 16 && a.get(1) == Some(&(victory_spirv::ops::ExecutionMode::EarlyFragmentTests as u32)))
}

#[test]
fn depth_before_shader_emits_early_fragment_tests_when_no_exports() {
    let spirv = translate(1 << 12, false);
    assert!(validate(&spirv).is_none(), "EarlyFragmentTests module must validate");
    assert!(has_early_fragment_tests(&spirv));

    for db in [0, (1 << 12) | 1, (1 << 12) | (1 << 8)] {
        assert!(!has_early_fragment_tests(&translate(db, false)), "db={db:#x} must not emit EarlyFragmentTests");
    }

    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_EARLY_DEPTH", "0") };
    assert!(!has_early_fragment_tests(&translate(1 << 12, false)));
}
