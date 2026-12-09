//! `gvn::run` on small hand-built modules: a repeated table-helper call is
//! replaced exactly where the first call's block dominates it.

use victory_spirv::Id;
use victory_spirv::enums::function_control;
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::gvn::{Roles, run};
use super::tests::validate;

/// `main` = entry, an if/else (`then`, `else`) and a join. `calls[k]` says
/// whether block `k` (entry, then, else, join) calls the helper with the same
/// argument. Returns the module and the helper's id.
fn module(calls: [bool; 4]) -> (Vec<u8>, u32) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, u32_, fn_main, fn_helper) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[u32_.0, u32_.0]);
    let (yes, seven) = (m.id(), m.id());
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(seven), &[7]);
    let helper = m.id();
    m.op(Op::Function, Some(u32_), Some(helper), &[function_control::DONT_INLINE, fn_helper.0]);
    let p = m.id();
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    let label = m.id();
    m.op(Op::Label, None, Some(label), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, then, other, join) = (m.id(), m.id(), m.id(), m.id());
    let call = |m: &mut Module, on: bool| {
        if on {
            let r: Id = m.id();
            m.op(Op::FunctionCall, Some(u32_), Some(r), &[helper.0, seven.0]);
        }
    };
    m.op(Op::Label, None, Some(entry), &[]);
    call(&mut m, calls[0]);
    m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
    m.op(Op::BranchConditional, None, None, &[yes.0, then.0, other.0]);
    m.op(Op::Label, None, Some(then), &[]);
    call(&mut m, calls[1]);
    m.op(Op::Branch, None, None, &[join.0]);
    m.op(Op::Label, None, Some(other), &[]);
    call(&mut m, calls[2]);
    m.op(Op::Branch, None, None, &[join.0]);
    m.op(Op::Label, None, Some(join), &[]);
    call(&mut m, calls[3]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), helper.0)
}

fn tally(module: &[u8]) -> (usize, usize) {
    let ops = parse(module).expect("parses");
    let n = |op: Op| ops.iter().filter(|i| i.op == op as u32).count();
    (n(Op::FunctionCall), n(Op::CopyObject))
}

fn numbered(calls: [bool; 4]) -> (usize, usize) {
    let (spirv, helper) = module(calls);
    assert_eq!(validate(&spirv), None, "the fixture is valid");
    let out = run(spirv, &Roles { table: vec![helper], ..Roles::default() });
    assert_eq!(validate(&out), None, "the numbered module is valid");
    tally(&out)
}

#[test]
fn a_call_in_the_entry_covers_every_later_block() {
    // entry, then, else and join all call: one call stays, three copies.
    assert_eq!(numbered([true; 4]), (1, 3));
}

#[test]
fn sibling_arms_do_not_cover_each_other_or_the_join() {
    // Only the two arms and the join call: neither arm dominates the other
    // or the join, so all three stay.
    assert_eq!(numbered([false, true, true, true]), (3, 0));
}

#[test]
fn an_arm_call_covers_nothing_outside_its_arm() {
    assert_eq!(numbered([false, true, false, true]), (2, 0));
}

#[test]
fn an_unknown_callee_is_left_alone() {
    let (spirv, _) = module([true; 4]);
    let out = run(spirv, &Roles::default());
    assert_eq!(tally(&out), (4, 0));
}
