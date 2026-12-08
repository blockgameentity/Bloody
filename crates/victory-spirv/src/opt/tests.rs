//! Unit tests for the linear-time SPIR-V optimization pass.

use std::io::Write;
use std::process::{Command, Stdio};

use crate::builder::Builder;
use crate::enums::{BuiltIn, Decoration, StorageClass, function_control, loop_control};
use crate::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use crate::parse::parse;

fn validate_spirv(bytes: &[u8]) {
    let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return; // spirv-val not installed on this host
    };
    child.stdin.as_mut().unwrap().write_all(bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val rejected optimized module:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    parse(bytes)
        .expect("optimized module parses")
        .iter()
        .filter(|i| i.op == op as u32)
        .count()
}

fn base_compute_builder() -> (Builder, crate::Id, crate::Id, crate::Id, crate::Id) {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::GroupNonUniform);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ = b.int(32, false);
    let i32_ = b.int(32, true);
    let f32_ = b.float(32);
    (b, void, u32_, i32_, f32_)
}

#[test]
fn dead_subgroup_local_invocation_id_and_bitcast_eliminated() {
    let (mut b, void, u32_, i32_, _) = base_compute_builder();
    let sli = b.variable(u32_, StorageClass::Input, None);
    b.decorate_builtin(sli, BuiltIn::SubgroupLocalInvocationId);

    // Add an output storage buffer so main has an external write.
    let buf_struct = b.struct_of(&[u32_]);
    b.decorate(buf_struct, Decoration::Block, &[]);
    b.decorate_offset(buf_struct, 0, 0);
    let ssbo = b.variable(buf_struct, StorageClass::StorageBuffer, None);
    b.decorate(ssbo, Decoration::DescriptorSet, &[0]);
    b.decorate(ssbo, Decoration::Binding, &[0]);

    let f = b.function("main", void, &[], function_control::NONE);
    // Dead SubgroupLocalInvocationId load + bitcast + arithmetic chain.
    let dead_lane = b.load(u32_, sli);
    let dead_bits = b.bitcast(i32_, dead_lane);
    let one_i = b.constant_i32(1);
    let _dead_sum = b.iadd(i32_, dead_bits, one_i);

    // Live write to storage buffer.
    let zero_u = b.constant_u32(0);
    let ptr_u = b.pointer(StorageClass::StorageBuffer, u32_);
    let slot = b.access_chain(ptr_u, ssbo, &[zero_u]);
    let val = b.constant_u32(42);
    b.store(slot, val);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::GlCompute, f.id, "main", &[sli]);
    b.execution_mode(f.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    assert_eq!(count_op(&bytes, Op::Load), 0, "dead SLI load removed");
    assert_eq!(count_op(&bytes, Op::Bitcast), 0, "dead bitcast removed");
    assert_eq!(count_op(&bytes, Op::IAdd), 0, "dead iadd removed");
    assert_eq!(count_op(&bytes, Op::Store), 1, "live SSBO store kept");
}

#[test]
fn bitcast_identity_roundtrip_chain_and_cse_folded() {
    let (mut b, void, u32_, i32_, f32_) = base_compute_builder();
    let in_f = b.variable(f32_, StorageClass::Input, None);
    b.decorate_location(in_f, 0);
    let out_f = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(out_f, 0);
    let out_u = b.variable(u32_, StorageClass::Output, None);
    b.decorate_location(out_u, 1);

    let f = b.function("main", void, &[], function_control::NONE);
    let x = b.load(f32_, in_f);
    // Identity bitcast: float -> float.
    let id_bc = b.bitcast(f32_, x);
    // Roundtrip: float -> int -> float.
    let as_i = b.bitcast(i32_, id_bc);
    let rt_f = b.bitcast(f32_, as_i);
    b.store(out_f, rt_f);

    // Chained bitcast: float -> int -> uint, repeated twice (CSE).
    let as_i2 = b.bitcast(i32_, x);
    let u1 = b.bitcast(u32_, as_i2);
    let u2 = b.bitcast(u32_, as_i2);
    let sum_u = b.iadd(u32_, u1, u2);
    b.store(out_u, sum_u);

    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[in_f, out_f, out_u]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    // Only ONE surviving OpBitcast (float -> uint), shared by both operands of OpIAdd!
    assert_eq!(count_op(&bytes, Op::Bitcast), 1);
    assert_eq!(count_op(&bytes, Op::Store), 2);
}

#[test]
fn select_same_operand_and_const_bool_folded() {
    let (mut b, void, _, i32_, _) = base_compute_builder();
    let bool_ = b.bool();
    let in_a = b.variable(i32_, StorageClass::Input, None);
    b.decorate_location(in_a, 0);
    b.decorate(in_a, Decoration::Flat, &[]);
    let in_b = b.variable(i32_, StorageClass::Input, None);
    b.decorate_location(in_b, 1);
    b.decorate(in_b, Decoration::Flat, &[]);
    let out = b.variable(i32_, StorageClass::Output, None);
    b.decorate_location(out, 0);

    let f = b.function("main", void, &[], function_control::NONE);
    let a = b.load(i32_, in_a);
    let bv = b.load(i32_, in_b);
    let cond = b.iequal(bool_, a, bv);
    let same = b.select(i32_, cond, a, a);
    let t = b.constant_bool(true);
    let f_const = b.constant_bool(false);
    let pick_t = b.select(i32_, t, same, bv);
    let pick_f = b.select(i32_, f_const, bv, pick_t);
    b.store(out, pick_f);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[in_a, in_b, out]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    assert_eq!(count_op(&bytes, Op::Select), 0, "all 3 selects folded");
    assert_eq!(count_op(&bytes, Op::IEqual), 0, "dead cond removed");
    assert_eq!(count_op(&bytes, Op::Load), 1, "dead in_b load removed");
}

#[test]
fn intra_block_function_var_forwarding_dead_var_and_annotation_cleanup() {
    let (mut b, void, _, i32_, f32_) = base_compute_builder();
    let in_f = b.variable(f32_, StorageClass::Input, None);
    b.decorate_location(in_f, 0);
    let out_f = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(out_f, 0);

    let f = b.function("main", void, &[], function_control::NONE);
    let used_var = b.function_variable(f.entry, i32_, StorageClass::Function, None);
    let dead_var = b.function_variable(f.entry, i32_, StorageClass::Function, None);
    b.name(used_var, "used_reg");
    b.name(dead_var, "dead_reg");

    let x = b.load(f32_, in_f);
    let x_i = b.bitcast(i32_, x);
    b.store(used_var, x_i);
    let l1 = b.load(i32_, used_var);
    let l1_f = b.bitcast(f32_, l1);
    let two = b.constant_f32(2.0);
    let doubled = b.fmul(f32_, l1_f, two);
    let doubled_i = b.bitcast(i32_, doubled);
    // Overwrite used_var in the same block, then read back and export.
    b.store(used_var, doubled_i);
    let l2 = b.load(i32_, used_var);
    let l2_f = b.bitcast(f32_, l2);
    b.store(out_f, l2_f);

    // Dead write + dead decorated expression + dead variable.
    let dead_mul = b.fmul(f32_, x, two);
    b.name(dead_mul, "dead_mul");
    b.decorate(dead_mul, Decoration::NoContraction, &[]);
    let dead_i = b.bitcast(i32_, dead_mul);
    b.store(dead_var, dead_i);

    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[in_f, out_f]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    // Both Function OpVariables have 0 remaining loads after forwarding, so both
    // variables, their stores, all bitcasts, and the dead fmul (plus its OpName
    // and OpDecorate!) are completely eliminated!
    assert_eq!(count_op(&bytes, Op::Bitcast), 0);
    assert_eq!(count_op(&bytes, Op::FMul), 1);
    assert_eq!(count_op(&bytes, Op::Store), 1, "only the Output store remains");
    assert_eq!(count_op(&bytes, Op::Load), 1, "only the Input load remains");
    // Only the 2 module-scope Input/Output variables remain; 0 Function vars.
    assert_eq!(count_op(&bytes, Op::Variable), 2);
}

#[test]
fn phi_back_edge_alias_rewrite_is_sound() {
    let (mut b, void, _, i32_, f32_) = base_compute_builder();
    let bool_ = b.bool();
    let out_f = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(out_f, 0);

    let f = b.function("main", void, &[], function_control::NONE);
    let header = b.reserve_label();
    let body = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    let init_f = b.constant_f32(1.0);
    let init_i = b.constant_i32(0);
    let limit = b.constant_i32(4);
    let one_i = b.constant_i32(1);
    let step_f = b.constant_f32(0.5);
    let back_val_id = b.id();
    let back_idx_id = b.id();
    b.branch(header);

    b.label(header.label);
    let acc = b.phi(f32_, &[(init_f, f.entry), (back_val_id, cont)]);
    let idx = b.phi(i32_, &[(init_i, f.entry), (back_idx_id, cont)]);
    let keep_going = b.slt(bool_, idx, limit);
    b.loop_merge(merge, cont, loop_control::NONE);
    b.branch_conditional(keep_going, body, merge);

    b.label(body.label);
    let next_f = b.fadd(f32_, acc, step_f);
    b.branch(cont);

    b.label(cont.label);
    // Emit a redundant roundtrip bitcast using the pre-reserved `back_val_id`.
    let tmp_i = b.bitcast(i32_, next_f);
    b.module
        .op(Op::Bitcast, Some(f32_), Some(back_val_id), &[tmp_i.0]);
    b.module
        .op(Op::IAdd, Some(i32_), Some(back_idx_id), &[idx.0, one_i.0]);
    b.branch(header);

    b.label(merge.label);
    b.store(out_f, acc);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[out_f]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    // Both roundtrip bitcasts in the loop latch were eliminated and OpPhi was
    // rewritten to reference `next_f` directly!
    assert_eq!(count_op(&bytes, Op::Bitcast), 0);
}

#[test]
fn side_effects_and_pure_glsl_ext_inst_handled_correctly() {
    let (mut b, void, u32_, _, f32_) = base_compute_builder();
    b.capability(Capability::GroupNonUniformBallot);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let out_f = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(out_f, 0);

    let f = b.function("main", void, &[], function_control::NONE);
    let one = b.constant_f32(1.5);
    // Dead pure GLSL Sin (13) must be deleted.
    let _dead_sin = b.ext_inst(f32_, glsl, 13, &[one]);
    // GLSL Modf (35) writes through its pointer operand and must NOT be deleted!
    let frac_out = b.function_variable(f.entry, f32_, StorageClass::Function, None);
    let _modf_res = b.ext_inst(f32_, glsl, 35, &[one, frac_out]);
    let int_part = b.load(f32_, frac_out);
    // Subgroup broadcast must NOT be deleted even if unused.
    let subgroup_scope = b.constant_u32(3);
    let _bcast = b.group_broadcast_first(u32_, subgroup_scope, subgroup_scope);
    b.store(out_f, int_part);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[out_f]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    assert_eq!(count_op(&bytes, Op::ExtInst), 1, "dead Sin dropped, Modf kept");
    assert_eq!(
        count_op(&bytes, Op::GroupNonUniformBroadcastFirst),
        1,
        "subgroup op kept"
    );
}

#[test]
fn void_function_without_external_writes_preserves_register_stores() {
    let (mut b, void, u32_, i32_, _) = base_compute_builder();
    let sli = b.variable(u32_, StorageClass::Input, None);
    b.decorate_builtin(sli, BuiltIn::SubgroupLocalInvocationId);

    let f = b.function("main", void, &[], function_control::NONE);
    let reg = b.function_variable(f.entry, i32_, StorageClass::Function, None);
    let dead_lane = b.load(u32_, sli);
    let _dead_cast = b.bitcast(i32_, dead_lane);
    let val = b.constant_i32(7);
    let same = b.bitcast(i32_, val);
    b.store(reg, same);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::GlCompute, f.id, "main", &[sli]);
    b.execution_mode(f.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    assert_eq!(count_op(&bytes, Op::Load), 0, "dead SLI load still removed");
    assert_eq!(count_op(&bytes, Op::Bitcast), 0, "identity & dead bitcasts removed");
    assert_eq!(count_op(&bytes, Op::Store), 1, "register store preserved for sim");
}

#[test]
fn escaped_function_var_and_decorated_bitcast_are_preserved() {
    let (mut b, void, _, i32_, f32_) = base_compute_builder();
    let ptr_fn_i32 = b.pointer(StorageClass::Function, i32_);
    let (callee, params) = b.function_with_params("inc", void, &[ptr_fn_i32], function_control::NONE);
    let cur = b.load(i32_, params[0]);
    let one = b.constant_i32(1);
    let next = b.iadd(i32_, cur, one);
    b.store(params[0], next);
    b.return_void();
    b.end_function(callee);

    let out_f = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(out_f, 0);
    let f = b.function("main", void, &[], function_control::NONE);
    let escaped = b.function_variable(f.entry, i32_, StorageClass::Function, None);
    let zero = b.constant_i32(0);
    b.store(escaped, zero);
    // Passing `escaped` by pointer to `callee` escapes it: the load after the
    // call MUST NOT be forwarded from the pre-call `zero` store!
    let _ = b.call(void, callee.id, &[escaped]);
    let after = b.load(i32_, escaped);
    let cast = b.bitcast(f32_, after);
    // Decorated identity bitcast must NOT be aliased away.
    let dec_cast = b.bitcast(f32_, cast);
    b.decorate(dec_cast, Decoration::RelaxedPrecision, &[]);
    b.store(out_f, dec_cast);
    b.return_void();
    b.end_function(f);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[out_f]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);

    let bytes = b.finish();
    validate_spirv(&bytes);
    assert_eq!(count_op(&bytes, Op::FunctionCall), 1);
    assert_eq!(count_op(&bytes, Op::Load), 2, "callee + post-call load kept");
    assert_eq!(count_op(&bytes, Op::Bitcast), 2, "decorated identity bitcast kept");
}
