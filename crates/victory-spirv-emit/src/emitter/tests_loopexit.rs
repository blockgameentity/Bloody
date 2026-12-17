//! Loops left from inside nested selections, with one or several exits.
//!
//! Every program is assembled from labels, run through the structured path
//! (`run_structured_s`: no `OpSwitch`, `spirv-val`, simulated) and compared
//! with a plain Rust model of the same code.

use super::tests_cfg::{S_ENDPGM, run_structured_s, s_add_imm, s_cmp_lt_imm, s_mov_imm};
use super::structure::Structured;
use victory_spirv::ops::Op as SpvOp;
use victory_spirv::parse::parse;

/// One assembler item.
enum It {
    Op(u32),
    Label(&'static str),
    /// `s_branch`, `s_cbranch_scc1` or `s_cbranch_scc0` to a label.
    Br(u32, &'static str),
}

const BR: u32 = 0xBF82_0000;
const SCC1: u32 = 0xBF85_0000;
const SCC0: u32 = 0xBF84_0000;

fn assemble(items: &[It]) -> Vec<u32> {
    let mut at = std::collections::HashMap::new();
    let mut pc = 0usize;
    for it in items {
        match it {
            It::Label(l) => {
                at.insert(*l, pc);
            }
            _ => pc += 1,
        }
    }
    let mut out = Vec::new();
    for it in items {
        match it {
            It::Op(w) => out.push(*w),
            It::Label(_) => {}
            It::Br(op, l) => {
                let rel = at[l] as i64 - (out.len() as i64 + 1);
                out.push(op | (rel as i16 as u16 as u32));
            }
        }
    }
    out
}

/// `s_cmp_eq_u32 s<a>, s<b>`.
fn cmp_eq(a: u32, b: u32) -> It {
    It::Op(0xBF00_0000 | (b << 8) | a)
}

fn op(w: u32) -> It {
    It::Op(w)
}

/// A loop that leaves from inside an `if` nested in an `if`, to the loop's
/// one exit (`single`) or to a break block of its own.
/// `s1`, `s3`: the iterations on which the outer and inner tests fire.
fn nested_break(s1: u32, s3: u32, single: bool) -> (Vec<u32>, u32) {
    use It::*;
    let mut code = vec![
        op(s_mov_imm(0, 0)),
        op(s_mov_imm(2, 0)),
        op(s_mov_imm(1, s1)),
        op(s_mov_imm(3, s3)),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        cmp_eq(0, 1),
        Br(SCC0, "skip"),
        op(s_add_imm(2, 2, 1)),
        cmp_eq(0, 3),
        Br(SCC1, if single { "done" } else { "brk" }),
        op(s_add_imm(2, 2, 2)),
        Label("skip"),
        op(s_add_imm(2, 2, 4)),
        op(s_cmp_lt_imm(0, 6)),
        Br(SCC1, "h"),
        Label("done"),
        op(s_add_imm(2, 2, 16)),
    ];
    if !single {
        code.push(Br(BR, "end"));
        code.push(Label("brk"));
        code.push(op(s_add_imm(2, 2, 32)));
    }
    code.push(Label("end"));
    code.push(op(S_ENDPGM));
    // The model.
    let (mut i, mut acc) = (0u32, 0u32);
    let exit = loop {
        i += 1;
        if i == s1 {
            acc += 1;
            if i == s3 {
                break if single { 16 } else { 32 };
            }
            acc += 2;
        }
        acc += 4;
        if i >= 6 {
            break 16;
        }
    };
    (assemble(&code), acc + exit)
}

#[test]
fn a_loop_breaks_out_of_a_nested_if_to_its_one_exit() {
    for (a, b) in [(2, 2), (3, 3), (2, 5), (7, 7), (1, 1)] {
        let (code, expected) = nested_break(a, b, true);
        let (_, res) = run_structured_s(&code, 2);
        assert_eq!(res, expected, "s1={a} s3={b}");
    }
}

#[test]
fn a_loop_breaks_out_of_a_nested_if_to_a_second_exit() {
    for (a, b) in [(2, 2), (3, 3), (2, 5), (7, 7), (1, 1), (4, 9)] {
        let (code, expected) = nested_break(a, b, false);
        let (_, res) = run_structured_s(&code, 2);
        assert_eq!(res, expected, "s1={a} s3={b}");
    }
}

/// The break sits three ifs deep; `to_second` sends it to a block of its own
/// instead of the loop's one exit.
fn deep_break(a: u32, b: u32, c: u32, to_second: bool) -> (Vec<u32>, u32) {
    use It::*;
    let mut code = vec![
        op(s_mov_imm(0, 0)),
        op(s_mov_imm(2, 0)),
        op(s_mov_imm(1, a)),
        op(s_mov_imm(3, b)),
        op(s_mov_imm(4, c)),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        cmp_eq(0, 1),
        Br(SCC0, "l1"),
        op(s_add_imm(2, 2, 1)),
        cmp_eq(0, 3),
        Br(SCC0, "l2"),
        op(s_add_imm(2, 2, 2)),
        cmp_eq(0, 4),
        Br(SCC1, if to_second { "brk" } else { "done" }),
        op(s_add_imm(2, 2, 4)),
        Label("l2"),
        op(s_add_imm(2, 2, 8)),
        Label("l1"),
        op(s_add_imm(2, 2, 16)),
        op(s_cmp_lt_imm(0, 9)),
        Br(SCC1, "h"),
        Label("done"),
        op(s_add_imm(2, 2, 64)),
    ];
    if to_second {
        code.push(Br(BR, "end"));
        code.push(Label("brk"));
        code.push(op(s_add_imm(2, 2, 32)));
    }
    code.push(Label("end"));
    code.push(op(S_ENDPGM));
    let (mut i, mut acc) = (0u32, 0u32);
    let tail = loop {
        i += 1;
        if i == a {
            acc += 1;
            if i == b {
                acc += 2;
                if i == c {
                    break if to_second { 32 } else { 64 };
                }
                acc += 4;
            }
            acc += 8;
        }
        acc += 16;
        if i >= 9 {
            break 64;
        }
    };
    (assemble(&code), acc + tail)
}

#[test]
fn a_loop_breaks_out_of_three_nested_ifs() {
    for second in [false, true] {
        for (a, b, c) in [(3, 3, 3), (2, 2, 7), (5, 5, 5), (4, 4, 6), (9, 9, 9), (2, 3, 3)] {
            let (code, expected) = deep_break(a, b, c, second);
            let (_, res) = run_structured_s(&code, 2);
            assert_eq!(res, expected, "a={a} b={b} c={c} second={second}");
        }
    }
}

/// Two loops one after the other, each with two exits, the second one inside
/// an `if` of its own: every loop needs its exits routed, not the first twice.
fn two_loops(x: u32, y: u32, z: u32) -> (Vec<u32>, u32) {
    use It::*;
    let code = vec![
        op(s_mov_imm(0, 0)),
        op(s_mov_imm(2, 0)),
        op(s_mov_imm(1, x)),
        op(s_mov_imm(3, y)),
        op(s_mov_imm(4, z)),
        Label("h1"),
        op(s_add_imm(0, 0, 1)),
        cmp_eq(0, 1),
        Br(SCC1, "e1"),
        cmp_eq(0, 3),
        Br(SCC1, "e2"),
        op(s_cmp_lt_imm(0, 5)),
        Br(SCC1, "h1"),
        op(s_add_imm(2, 2, 1)),
        Br(BR, "m1"),
        Label("e1"),
        op(s_add_imm(2, 2, 2)),
        Br(BR, "m1"),
        Label("e2"),
        op(s_add_imm(2, 2, 4)),
        Label("m1"),
        op(s_mov_imm(0, 0)),
        Label("h2"),
        op(s_add_imm(0, 0, 1)),
        cmp_eq(0, 4),
        Br(SCC1, "f1"),
        cmp_eq(0, 3),
        Br(SCC1, "f2"),
        op(s_cmp_lt_imm(0, 6)),
        Br(SCC1, "h2"),
        op(s_add_imm(2, 2, 8)),
        Br(BR, "m2"),
        Label("f1"),
        op(s_add_imm(2, 2, 16)),
        Br(BR, "m2"),
        Label("f2"),
        op(s_add_imm(2, 2, 32)),
        Label("m2"),
        op(S_ENDPGM),
    ];
    let first = {
        let mut i = 0;
        loop {
            i += 1;
            if i == x {
                break 2;
            }
            if i == y {
                break 4;
            }
            if i >= 5 {
                break 1;
            }
        }
    };
    let second = {
        let mut i = 0;
        loop {
            i += 1;
            if i == z {
                break 16;
            }
            if i == y {
                break 32;
            }
            if i >= 6 {
                break 8;
            }
        }
    };
    (assemble(&code), first + second)
}

#[test]
fn two_multi_exit_loops_in_a_row_are_both_routed() {
    for (x, y, z) in [(2, 9, 9), (9, 3, 9), (9, 9, 4), (9, 9, 9), (9, 2, 5), (4, 4, 3)] {
        let (code, expected) = two_loops(x, y, z);
        let (_, res) = run_structured_s(&code, 2);
        assert_eq!(res, expected, "x={x} y={y} z={z}");
    }
}

fn ops_count(spv: &[u8], op: SpvOp) -> usize {
    parse(spv)
        .expect("valid SPIR-V")
        .iter()
        .filter(|i| i.op == op as u32)
        .count()
}

fn cs_program(words: &[u32]) -> victory_shader::native::NativeProgram {
    victory_shader::native::NativeProgram {
        float_mode: None,
        stage: victory_shader::native::HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: victory_shader::native::StageIo::Cs(victory_shader::native::ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn structured_plan(words: &[u32]) -> Structured {
    let prog = cs_program(words);
    let p = victory_shader::spill::build(&prog).expect("spill::build");
    let io = victory_shader::io::raise(&p, &prog).expect("io::raise");
    let st = crate::emitter::exact_structure(&prog, &p, &io).expect("exact_structure");
    Structured::of(&p.blocks, &st.exits)
}

#[test]
fn folded_latches_drop_selection_merges_for_both_polarities() {
    use It::*;
    // 1. Single-block loop, back-edge on taken (`s_cbranch_scc1 h`) -> `pred == h`, `back_on_true = true`.
    let single_true = assemble(&[
        op(s_mov_imm(0, 0)),
        op(s_mov_imm(2, 0)),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        op(s_add_imm(2, 2, 3)),
        op(s_cmp_lt_imm(0, 5)),
        Br(SCC1, "h"),
        op(S_ENDPGM),
    ]);
    // 2. Multi-block loop (`pred != h`), back-edge on taken -> `pred != h`, `back_on_true = true`.
    let multi_true = assemble(&[
        op(s_mov_imm(0, 0)),
        op(s_mov_imm(2, 0)),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        Br(BR, "latch"),
        Label("latch"),
        op(s_add_imm(2, 2, 3)),
        op(s_cmp_lt_imm(0, 5)),
        Br(SCC1, "h"),
        op(S_ENDPGM),
    ]);
    // 3. Multi-block loop (`pred != h`), exit on taken (`Br(SCC0, "done")` falling through to `h`) -> `back_on_true = false`.
    let multi_false = assemble(&[
        op(s_mov_imm(0, 0)),
        op(s_mov_imm(2, 0)),
        Br(BR, "h"),
        Label("latch"),
        op(s_add_imm(2, 2, 3)),
        op(s_cmp_lt_imm(0, 5)),
        Br(SCC0, "done"),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        Br(BR, "latch"),
        Label("done"),
        op(S_ENDPGM),
    ]);

    for (name, code) in [
        ("single_true", &single_true),
        ("multi_true", &multi_true),
        ("multi_false", &multi_false),
    ] {
        let plan = structured_plan(code);
        assert_eq!(plan.folded_latches.len(), 1, "{name} should fold its latch");
        assert!(plan.edge_shims.is_empty(), "{name} should need zero edge shims");
        let (spv, res) = run_structured_s(code, 2);
        assert_eq!(res, 15, "{name} simulation");
        assert_eq!(ops_count(&spv, SpvOp::LoopMerge), 1, "{name} loop count");
        assert_eq!(ops_count(&spv, SpvOp::SelectionMerge), 0, "{name} zero selection merges");
    }
}

#[test]
fn folded_latch_honors_loop_limit_and_count_for_both_polarities() {
    use It::*;
    if std::env::var_os("VICTORY_MACHINE_BUDGET").is_some()
        || std::env::var_os("VICTORY_LOOP_LIMIT").is_some()
    {
        return;
    }
    // SAFETY: nextest runs each #[test] in an isolated process.
    unsafe {
        std::env::set_var("VICTORY_LOOP_LIMIT", "2");
        std::env::set_var("VICTORY_LOOP_LIMIT_COUNT", "1");
    }

    // `s0 < 10` wants 10 iterations (9 back-edges), but limit=2 allows at most
    // 2 back-edges -> 3 header executions (s0 = 3).
    let back_true = assemble(&[
        op(s_mov_imm(0, 0)),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        op(s_cmp_lt_imm(0, 10)),
        Br(SCC1, "h"),
        op(S_ENDPGM),
    ]);
    // Direct fallthrough to `h` on false (`taken = done`, `not_taken = h`) -> exercises `!back_on_true`.
    let back_false = assemble(&[
        op(s_mov_imm(0, 0)),
        Br(BR, "h"),
        Label("latch"),
        op(s_cmp_lt_imm(0, 10)),
        Br(SCC0, "done"),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        Br(BR, "latch"),
        Label("done"),
        op(S_ENDPGM),
    ]);
    // Natural exit at 2 iterations (1 back-edge <= limit 2) finishes normally with s0 = 2.
    let natural = assemble(&[
        op(s_mov_imm(0, 0)),
        Br(BR, "h"),
        Label("latch"),
        op(s_cmp_lt_imm(0, 2)),
        Br(SCC0, "done"),
        Label("h"),
        op(s_add_imm(0, 0, 1)),
        Br(BR, "latch"),
        Label("done"),
        op(S_ENDPGM),
    ]);

    for (name, code, expected) in [
        ("back_true_capped", &back_true, 3),
        ("back_false_capped", &back_false, 3),
        ("back_false_natural", &natural, 2),
    ] {
        let plan = structured_plan(code);
        assert_eq!(plan.folded_latches.len(), 1, "{name} should use folded latch");
        let mut prog = cs_program(code);
        prog.layout = vec![victory_shader::native::RootParam {
            root: victory_shader::native::RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let tr = crate::driver::translate_program(&prog).expect("translates");
        assert_eq!(ops_count(&tr.spirv, SpvOp::AtomicIAdd), 2, "{name} emits loop_limit_count atomics");
        let (_, res) = run_structured_s(code, 0);
        assert_eq!(res, expected, "{name}");
    }
}

#[test]
fn selection_merging_at_latch_stays_unfolded_and_validates() {
    use It::*;
    // Loop header branches to `body` or directly to `latch`, so `latch` is the
    // selection's merge block (`owners[latch]` non-empty) and cannot become
    // `OpLoopMerge`'s Continue Target under `spirv-val`.
    let code = assemble(&[
        op(s_mov_imm(0, 0)),
        op(s_mov_imm(2, 0)),
        op(s_mov_imm(1, 1)),
        Label("h"),
        cmp_eq(0, 1),
        Br(SCC1, "latch"),
        op(s_add_imm(2, 2, 10)),
        Label("latch"),
        op(s_add_imm(0, 0, 1)),
        op(s_add_imm(2, 2, 1)),
        op(s_cmp_lt_imm(0, 3)),
        Br(SCC1, "h"),
        op(S_ENDPGM),
    ]);
    let plan = structured_plan(&code);
    assert!(plan.folded_latches.is_empty(), "selection merge at latch must not fold");
    let (_, res) = run_structured_s(&code, 2);
    assert_eq!(res, 23);
}
