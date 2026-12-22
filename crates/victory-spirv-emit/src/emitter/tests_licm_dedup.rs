//! `VICTORY_LICM_DEDUP`: two invariant resolves of the same value in one loop are one call in the preheader.

use victory_spirv::enums::{StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::gvn::Roles;
use super::licm::run;
use super::tests::validate;

/// entry (vars a, b, acc) -> header (loop) -> body (two loads and calls, summed into acc) -> cont -> header | merge.
/// The second site loads `a` again (`same`) or `b`.
fn module(same: bool) -> (Vec<u8>, u32) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, u32_, ptr_fn, fn_main, fn_helper, yes, seven, nine) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypePointer, None, Some(ptr_fn), &[StorageClass::Function as u32, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[u32_.0, u32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(seven), &[7]);
    m.op(Op::Constant, Some(u32_), Some(nine), &[9]);
    let helper = m.id();
    m.op(Op::Function, Some(u32_), Some(helper), &[function_control::DONT_INLINE, fn_helper.0]);
    let p = m.id();
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    let l = m.id();
    m.op(Op::Label, None, Some(l), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, body, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id());
    let (a, b, acc) = (m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    for v in [a, b, acc] {
        m.op_in_function(Op::Variable, Some(ptr_fn), Some(v), &[StorageClass::Function as u32]);
    }
    m.op(Op::Store, None, None, &[a.0, seven.0]);
    m.op(Op::Store, None, None, &[b.0, nine.0]);
    m.op(Op::Store, None, None, &[acc.0, seven.0]);
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    m.op(Op::Label, None, Some(body), &[]);
    let (l1, r1, l2, r2, sum, cur, next) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::Load, Some(u32_), Some(l1), &[a.0]);
    m.op(Op::FunctionCall, Some(u32_), Some(r1), &[helper.0, l1.0]);
    m.op(Op::Load, Some(u32_), Some(l2), &[if same { a.0 } else { b.0 }]);
    m.op(Op::FunctionCall, Some(u32_), Some(r2), &[helper.0, l2.0]);
    m.op(Op::IAdd, Some(u32_), Some(sum), &[r1.0, r2.0]);
    m.op(Op::Load, Some(u32_), Some(cur), &[acc.0]);
    m.op(Op::IAdd, Some(u32_), Some(next), &[cur.0, sum.0]);
    m.op(Op::Store, None, None, &[acc.0, next.0]);
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), helper.0)
}

/// The module after the hoist with the switch set as asked: calls before the loop, calls in it, whether the sum
/// reads one id twice.
fn hoisted(same: bool, dedup: &str) -> (usize, usize, bool) {
    let (spirv, helper) = module(same);
    hoisted_from(spirv, helper, dedup)
}

fn hoisted_from(spirv: Vec<u8>, helper: u32, dedup: &str) -> (usize, usize, bool) {
    assert_eq!(validate(&spirv), None);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LICM_DEDUP", dedup) };
    let out = run(spirv, &Roles { table: vec![helper], ..Roles::default() });
    assert_eq!(validate(&out), None, "the hoisted module is valid");
    let ops = parse(&out).expect("parses");
    let merge = ops.iter().position(|i| i.op == Op::LoopMerge as u32).expect("loop");
    let calls: Vec<usize> = ops.iter().enumerate().filter(|(_, i)| i.op == Op::FunctionCall as u32).map(|(k, _)| k).collect();
    let before = calls.iter().filter(|&&k| k < merge).count();
    let add = ops.iter().find(|i| i.op == Op::IAdd as u32).expect("sum").operands().to_vec();
    (before, calls.len() - before, add[2] == add[3])
}

#[test]
fn two_sites_of_one_value_are_one_hoisted_call() {
    assert_eq!(hoisted(true, "1"), (1, 0, true));
}

#[test]
fn switched_off_each_site_is_hoisted_on_its_own() {
    assert_eq!(hoisted(true, "0"), (2, 0, false));
}

#[test]
fn sites_of_different_values_stay_two_calls() {
    assert_eq!(hoisted(false, "1"), (2, 0, false));
}

/// `module(true)` with the constant 7 given the literal of the second call's result id.
fn colliding() -> (Vec<u8>, u32) {
    let (mut spirv, helper) = module(true);
    let second = parse(&spirv)
        .expect("parses")
        .iter()
        .filter(|i| i.op == Op::FunctionCall as u32)
        .nth(1)
        .expect("two calls")
        .operands()[1];
    // `OpConstant` of four words whose literal is 7.
    let head = (4u32 << 16 | Op::Constant as u32).to_le_bytes();
    let at = (20..spirv.len() - 12)
        .step_by(4)
        .find(|&k| spirv[k..k + 4] == head && spirv[k + 12..k + 16] == 7u32.to_le_bytes())
        .expect("the constant");
    spirv[at + 12..at + 16].copy_from_slice(&second.to_le_bytes());
    (spirv, helper)
}

#[test]
fn a_literal_equal_to_a_replaced_id_does_not_abandon_the_hoist() {
    let (spirv, helper) = colliding();
    assert_eq!(hoisted_from(spirv, helper, "1"), (1, 0, true));
}

#[test]
fn the_old_rewrite_abandoned_the_round_on_it() {
    let (spirv, helper) = colliding();
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LICM_LITERALS", "0") };
    assert_eq!(hoisted_from(spirv, helper, "1"), (0, 2, false));
}
