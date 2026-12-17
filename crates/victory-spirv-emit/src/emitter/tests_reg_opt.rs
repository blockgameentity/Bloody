//! Unit tests for [`super::reg_opt`]: intra-block & CFG store-to-load forwarding,
//! overwritten/dead-store elimination, escaped/volatile exclusions, and void-simulator
//! preservation.

use victory_spirv::enums::{Decoration, StorageClass, function_control, memory_access};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::reg_opt::run;
use super::tests::validate;

fn count_op(spirv: &[u8], op: Op) -> usize {
    parse(spirv).unwrap().iter().filter(|i| i.op == op as u32).count()
}

/// External StorageBuffer write makes DSE active so dead stores and dead Function vars are pruned.
#[test]
fn forwards_across_blocks_and_eliminates_dead_stores_with_external_write() {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let (main, out_var) = (m.id(), m.id());
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);

    let (void, boolean, u32_, st_out, ptr_out, ptr_ssbo_u32, ptr_fn, fn_main) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeStruct, None, Some(st_out), &[u32_.0]);
    m.op(Op::Decorate, None, None, &[st_out.0, Decoration::Block as u32]);
    m.op(Op::MemberDecorate, None, None, &[st_out.0, 0, Decoration::Offset as u32, 0]);
    m.op(Op::TypePointer, None, Some(ptr_out), &[StorageClass::StorageBuffer as u32, st_out.0]);
    m.op(Op::TypePointer, None, Some(ptr_ssbo_u32), &[StorageClass::StorageBuffer as u32, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_fn), &[StorageClass::Function as u32, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);

    m.op(Op::Decorate, None, None, &[out_var.0, Decoration::DescriptorSet as u32, 0]);
    m.op(Op::Decorate, None, None, &[out_var.0, Decoration::Binding as u32, 0]);
    m.op(Op::Variable, Some(ptr_out), Some(out_var), &[StorageClass::StorageBuffer as u32]);

    let (zero, ten, twenty, yes) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(zero), &[0]);
    m.op(Op::Constant, Some(u32_), Some(ten), &[10]);
    m.op(Op::Constant, Some(u32_), Some(twenty), &[20]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, b_then, b_merge) = (m.id(), m.id(), m.id());
    let (v_reg, v_dead, ld1, ld2, cpy, out_ptr) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op_in_function(Op::Variable, Some(ptr_fn), Some(v_reg), &[StorageClass::Function as u32]);
    m.op_in_function(Op::Variable, Some(ptr_fn), Some(v_dead), &[StorageClass::Function as u32]);
    // Same-block store-to-load & overwritten store in entry.
    m.op(Op::Store, None, None, &[v_dead.0, ten.0]);
    m.op(Op::Store, None, None, &[v_reg.0, ten.0]);
    m.op(Op::Load, Some(u32_), Some(ld1), &[v_reg.0]);
    m.op(Op::CopyObject, Some(u32_), Some(cpy), &[ld1.0]);
    m.op(Op::Store, None, None, &[v_reg.0, twenty.0]);
    // Diamond where neither arm writes v_reg -> v_reg must forward across b_merge!
    m.op(Op::SelectionMerge, None, None, &[b_merge.0, 0]);
    m.op(Op::BranchConditional, None, None, &[yes.0, b_then.0, b_merge.0]);
    m.op(Op::Label, None, Some(b_then), &[]);
    m.op(Op::Store, None, None, &[v_dead.0, cpy.0]);
    m.op(Op::Branch, None, None, &[b_merge.0]);
    m.op(Op::Label, None, Some(b_merge), &[]);
    m.op(Op::Load, Some(u32_), Some(ld2), &[v_reg.0]);
    m.op(Op::AccessChain, Some(ptr_ssbo_u32), Some(out_ptr), &[out_var.0, zero.0]);
    m.op(Op::Store, None, None, &[out_ptr.0, ld2.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let spirv = m.finish();

    assert_eq!(validate(&spirv), None);
    let (out, stats) = run(&spirv).expect("reg_opt should optimize");
    assert_eq!(validate(&out), None, "optimized module validates");
    assert_eq!(stats.forwarded_loads, 2, "both same-block and cross-block loads forwarded");
    assert_eq!(count_op(&out, Op::CopyObject), 0);
    // Only the SSBO store remains; all Function-var stores & variables are pruned!
    assert_eq!(count_op(&out, Op::Load), 0);
    assert_eq!(count_op(&out, Op::Store), 1);
}

/// Void functions without external writes (e.g. simulator tests) preserve final register stores
/// while still forwarding loads and deleting overwritten stores inside non-entry blocks.
#[test]
fn preserves_final_stores_in_void_simulator_functions() {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, u32_, ptr_fn, fn_main, one, two) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypePointer, None, Some(ptr_fn), &[StorageClass::Function as u32, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);
    m.op(Op::Constant, Some(u32_), Some(two), &[2]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, v_reg, ld, sum) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op_in_function(Op::Variable, Some(ptr_fn), Some(v_reg), &[StorageClass::Function as u32]);
    m.op(Op::Store, None, None, &[v_reg.0, one.0]);
    m.op(Op::Load, Some(u32_), Some(ld), &[v_reg.0]);
    m.op(Op::IAdd, Some(u32_), Some(sum), &[ld.0, two.0]);
    m.op(Op::Store, None, None, &[v_reg.0, sum.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let spirv = m.finish();

    assert_eq!(validate(&spirv), None);
    let (out, stats) = run(&spirv).expect("forwards load and drops overwritten store");
    assert_eq!(validate(&out), None);
    assert_eq!(stats.forwarded_loads, 1);
    assert_eq!(count_op(&out, Op::Load), 0);
    // Final store `OpStore v_reg sum` stays so register simulator can observe it.
    assert_eq!(count_op(&out, Op::Store), 1);
}

/// Escaped variables (passed to OpFunctionCall / OpAccessChain) and Volatile loads/stores are untouched.
#[test]
fn skips_escaped_call_arg_and_volatile_variables() {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, u32_, ptr_fn, fn_main, fn_callee, one, two) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypePointer, None, Some(ptr_fn), &[StorageClass::Function as u32, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_callee), &[void.0, ptr_fn.0]);
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);
    m.op(Op::Constant, Some(u32_), Some(two), &[2]);

    let callee = m.id();
    m.op(Op::Function, Some(void), Some(callee), &[function_control::DONT_INLINE, fn_callee.0]);
    let (p, cl) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(ptr_fn), Some(p), &[]);
    m.op(Op::Label, None, Some(cl), &[]);
    m.op(Op::Store, None, None, &[p.0, two.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, v_esc, v_vol, call_res, l1, l2) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op_in_function(Op::Variable, Some(ptr_fn), Some(v_esc), &[StorageClass::Function as u32]);
    m.op_in_function(Op::Variable, Some(ptr_fn), Some(v_vol), &[StorageClass::Function as u32]);
    m.op(Op::Store, None, None, &[v_esc.0, one.0]);
    m.op(Op::FunctionCall, Some(void), Some(call_res), &[callee.0, v_esc.0]);
    m.op(Op::Load, Some(u32_), Some(l1), &[v_esc.0]);
    m.op(Op::Store, None, None, &[v_vol.0, l1.0, memory_access::VOLATILE]);
    m.op(Op::Load, Some(u32_), Some(l2), &[v_vol.0, memory_access::VOLATILE]);
    m.op(Op::Store, None, None, &[v_esc.0, l2.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let spirv = m.finish();

    assert_eq!(validate(&spirv), None);
    assert!(run(&spirv).is_none(), "neither escaped nor volatile variables are touched");
}
