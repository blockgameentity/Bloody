//! Tests for cross-block dead-store elimination and block-local CSE.

use std::io::Write;
use std::process::{Command, Stdio};

use crate::builder::Builder;
use crate::enums::{StorageClass, function_control};
use crate::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use crate::parse::parse;

fn validate(bytes: &[u8]) {
    let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return;
    };
    child.stdin.as_mut().unwrap().write_all(bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

fn count(bytes: &[u8], op: Op) -> usize {
    parse(bytes).unwrap().iter().filter(|i| i.op == op as u32).count()
}

/// A fragment shader that stores `v` in its entry block, then (when `both`)
/// overwrites it in both arms of a branch, else only in the `then` arm, and
/// reads it at the join. Returns the module and the number of stores to the
/// variable that survive.
fn diamond(both: bool) -> Vec<u8> {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let i32_ = b.int(32, true);
    let bool_ = b.bool();
    let input = b.variable(i32_, StorageClass::Input, None);
    b.decorate_location(input, 0);
    b.decorate(input, crate::enums::Decoration::Flat, &[]);
    let output = b.variable(i32_, StorageClass::Output, None);
    b.decorate_location(output, 0);
    let f = b.function("main", void, &[], function_control::NONE);
    let var = b.function_variable(f.entry, i32_, StorageClass::Function, None);
    let x = b.load(i32_, input);
    let (one, two, three) = (b.constant_i32(1), b.constant_i32(2), b.constant_i32(3));
    b.store(var, one);
    let zero = b.constant_i32(0);
    let cond = b.slt(bool_, x, zero);
    let (then, other, merge) = (b.reserve_label(), b.reserve_label(), b.reserve_label());
    b.selection_merge(merge, 0);
    b.branch_conditional(cond, then, other);
    b.label(then.label);
    b.store(var, two);
    b.branch(merge);
    b.label(other.label);
    if both {
        b.store(var, three);
    }
    b.branch(merge);
    b.label(merge.label);
    let v = b.load(i32_, var);
    b.store(output, v);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[input, output]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    b.finish()
}

#[test]
fn a_store_overwritten_on_every_path_is_dropped() {
    let bytes = diamond(true);
    validate(&bytes);
    // then, else and the output store; the entry store was never read.
    assert_eq!(count(&bytes, Op::Store), 3);
}

#[test]
fn a_store_that_one_path_still_reads_is_kept() {
    let bytes = diamond(false);
    validate(&bytes);
    // entry, then and the output store: the else path reads the entry's value.
    assert_eq!(count(&bytes, Op::Store), 3);
    assert!(count(&bytes, Op::Load) >= 1);
}

#[test]
fn identical_pure_values_in_one_block_are_merged() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let f32_ = b.float(32);
    let input = b.variable(f32_, StorageClass::Input, None);
    b.decorate_location(input, 0);
    let output = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(output, 0);
    let f = b.function("main", void, &[], function_control::NONE);
    let x = b.load(f32_, input);
    let a = b.fmul(f32_, x, x);
    let c = b.fmul(f32_, x, x);
    // The twins' own users merge in turn (cascade).
    let d = b.fadd(f32_, a, x);
    let e = b.fadd(f32_, c, x);
    let sum = b.fadd(f32_, d, e);
    b.store(output, sum);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[input, output]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    let bytes = b.finish();
    validate(&bytes);
    assert_eq!(count(&bytes, Op::FMul), 1);
    assert_eq!(count(&bytes, Op::FAdd), 2);
}

#[test]
fn a_constant_operand_folds_in_the_builder() {
    let mut b = Builder::new();
    let i32_ = b.int(32, true);
    let f32_ = b.float(32);
    let bool_ = b.bool();
    let c = b.constant_i32(0x3f80_0000);
    let as_f = b.bitcast(f32_, c);
    assert_eq!(as_f, b.constant_f32(1.0));
    let zero = b.constant_f32(0.0);
    let neg_zero = b.constant_f32(-0.0);
    let t = b.ford_equal(bool_, zero, neg_zero);
    assert_eq!(t, b.constant_bool(true));
    let nan = b.constant_f32(f32::NAN);
    let n = b.ford_equal(bool_, nan, nan);
    assert_eq!(n, b.constant_bool(false));
    let unknown = b.id();
    let (yes, no) = (b.constant_bool(true), b.constant_bool(false));
    assert_eq!(b.logical_or(bool_, unknown, no), unknown);
    assert_eq!(b.logical_and(bool_, unknown, yes), unknown);
    assert_eq!(b.select(i32_, yes, c, unknown), c);
    let back = b.bitcast(i32_, as_f);
    assert_eq!(back, c);
}
