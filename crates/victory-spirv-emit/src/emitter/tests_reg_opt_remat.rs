use std::io::Write;
use std::process::{Command, Stdio};

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::run;
use crate::emitter::guard_spv::{ops_of, to_words};

fn spirv_val(bytes: &[u8]) {
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirv-val");
    child.stdin.take().expect("stdin").write_all(bytes).expect("write");
    let out = child.wait_with_output().expect("wait");
    assert!(out.status.success(), "spirv-val failed: {}", String::from_utf8_lossy(&out.stderr));
}

/// Block index of every instruction with opcode `op`.
fn blocks_of(bytes: &[u8], op: Op) -> Vec<usize> {
    let (_, insts) = to_words(bytes).expect("spv");
    let mut block = 0;
    let mut out = Vec::new();
    for i in insts {
        if i.op == Op::Label as u32 {
            block += 1;
        } else if i.op == op as u32 {
            out.push(block);
        }
    }
    out
}

fn decorated(bytes: &[u8]) -> Vec<u32> {
    let (w, insts) = to_words(bytes).expect("spv");
    insts.iter().filter(|i| i.op == Op::Decorate as u32).map(|&i| ops_of(&w, i)[0]).collect()
}

/// entry: `x = in0`, `y = in1`, `far = x <op> y` -> block `mid` uses `x` and `y` -> block `end`
/// selects on a condition and uses `far` in one arm. `keep` makes `end` read `x` and `y` after the
/// arm too, so both are alive wherever `far` is used.
fn module(keep: bool) -> Vec<u8> {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let f32_ = b.float(32);
    let bool_ = b.bool();
    let p_in = [(); 2].map(|_| b.variable(f32_, StorageClass::Input, None));
    let out_v = b.variable(f32_, StorageClass::Output, None);
    for (l, v) in p_in.iter().enumerate() {
        b.decorate_location(*v, l as u32);
    }
    b.decorate_location(out_v, 0);
    let f = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[p_in[0], p_in[1], out_v]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    let x = b.load(f32_, p_in[0]);
    let y = b.load(f32_, p_in[1]);
    let far = b.fmul(f32_, x, y);
    let mid = b.reserve_label().label;
    let arm = b.reserve_label().label;
    let end = b.reserve_label().label;
    let mid_b = b.at(mid);
    b.branch(mid_b);

    b.label(mid);
    let sum = b.fadd(f32_, x, y);
    b.store(out_v, sum);
    let cond = b.ford_less_than(bool_, x, y);
    let arm_b = b.at(arm);
    let end_b = b.at(end);
    b.selection_merge(end_b, 0);
    b.branch_conditional(cond, arm_b, end_b);

    b.label(arm);
    let used = b.fadd(f32_, far, far);
    b.store(out_v, used);
    b.branch(end_b);

    b.label(end);
    if keep {
        let tail = b.fsub(f32_, x, y);
        b.store(out_v, tail);
    }
    b.return_void();
    b.end_function(f);
    b.finish()
}

#[test]
fn a_value_whose_operands_stay_alive_is_computed_where_it_is_used() {
    let before = module(true);
    spirv_val(&before);
    assert_eq!(blocks_of(&before, Op::FMul), [1], "defined in the entry block");
    let after = run(&before, 0).expect("moves");
    spirv_val(&after);
    assert_eq!(blocks_of(&after, Op::FMul), [3], "one copy, in the arm that uses it");
    assert_eq!(decorated(&before).len(), decorated(&after).len(), "the builder's NoContraction goes with the copy");
}

#[test]
fn a_value_stays_when_a_copy_would_keep_an_operand_alive_longer() {
    // Without the tail, `x` and `y` die in `mid`: the copy would need both of them in the arm.
    let before = module(false);
    spirv_val(&before);
    assert_eq!(run(&before, 0), None);
}

#[test]
fn a_module_under_the_peak_is_left_alone() {
    assert_eq!(run(&module(true), super::PEAK), None);
}
