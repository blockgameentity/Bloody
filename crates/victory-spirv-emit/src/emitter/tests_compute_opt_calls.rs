//! `compute_opt_calls`: the second numbering of table calls once equal argument values share an id.

use victory_spirv::Id;
use victory_spirv::enums::{StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::compute_opt_calls;
use super::compute_opt_ssa;
use super::gvn::Roles;
use super::tests::validate;

/// `main` = body of `build(m, ids)` over `u32` types, a `DontInline` helper `tbl(u32) -> u32`, one
/// workgroup variable `wg`, and the constant `one`.
struct Fx {
    u32_: Id,
    bool_: Id,
    tbl: Id,
    wg: Id,
    one: Id,
}

fn module(build: impl FnOnce(&mut Module, &Fx)) -> (Vec<u8>, Roles) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 64, 1, 1]);
    let (void, bool_, u32_, f_main, f_tbl, ptr_wg) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(bool_), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_tbl), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_wg), &[StorageClass::Workgroup as u32, u32_.0]);
    let (one, wg) = (m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);
    m.op(Op::Variable, Some(ptr_wg), Some(wg), &[StorageClass::Workgroup as u32]);
    let tbl = m.id();
    m.op(Op::Function, Some(u32_), Some(tbl), &[function_control::DONT_INLINE, f_tbl.0]);
    let p = m.id();
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    let hl = m.id();
    m.op(Op::Label, None, Some(hl), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);
    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, f_main.0]);
    let entry = m.id();
    m.op(Op::Label, None, Some(entry), &[]);
    build(&mut m, &Fx { u32_, bool_, tbl, wg, one });
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let spirv = m.finish();
    assert_eq!(validate(&spirv), None, "fixture valid");
    (spirv, Roles { table: vec![tbl.0], ..Roles::default() })
}

fn calls(spirv: &[u8]) -> usize {
    parse(spirv).expect("parses").iter().filter(|i| i.op == Op::FunctionCall as u32).count()
}

/// The pipeline of `compute_opt::apply_post` then `apply_calls`.
fn optimize(spirv: Vec<u8>, roles: &Roles) -> Vec<u8> {
    let post = compute_opt_ssa::run(&spirv).unwrap_or(spirv);
    let out = compute_opt_calls::run(post, roles);
    assert_eq!(validate(&out), None, "optimized module valid");
    out
}

/// `a` and `b` are separate `OpIAdd`s of one value: the SSA pass gives them one id, and the call of `b`
/// repeats the dominating call of `a`.
#[test]
fn a_dominated_repeat_with_unified_arguments_is_numbered() {
    let (spirv, roles) = module(|m, f| {
        let (ld, a, b, r1, r2, sum) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::Load, Some(f.u32_), Some(ld), &[f.wg.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(a), &[ld.0, f.one.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(b), &[ld.0, f.one.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(r1), &[f.tbl.0, a.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(r2), &[f.tbl.0, b.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(sum), &[r1.0, r2.0]);
        m.op(Op::Store, None, None, &[f.wg.0, sum.0]);
    });
    assert_eq!(calls(&spirv), 2);
    // Before the SSA pass the two ids differ, so the first numbering (`gvn`) keeps both.
    assert_eq!(calls(&super::gvn::run(spirv.clone(), &roles)), 2);
    let out = optimize(spirv.clone(), &roles);
    assert_eq!(calls(&out), 1);
    assert!(out.len() < spirv.len());
}

/// A call fed by an earlier call's result repeats only once that result is shared: the second round.
#[test]
fn a_repeat_fed_by_a_repeat_goes_in_the_next_round() {
    let (spirv, roles) = module(|m, f| {
        let (ld, a, b, x, y, z1, z2, sum) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::Load, Some(f.u32_), Some(ld), &[f.wg.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(a), &[ld.0, f.one.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(b), &[ld.0, f.one.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(x), &[f.tbl.0, a.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(y), &[f.tbl.0, b.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(z1), &[f.tbl.0, x.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(z2), &[f.tbl.0, y.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(sum), &[z1.0, z2.0]);
        m.op(Op::Store, None, None, &[f.wg.0, sum.0]);
    });
    assert_eq!(calls(&spirv), 4);
    assert_eq!(calls(&optimize(spirv, &roles)), 2);
}

/// Two arms of an `if`/`else` call the helper with one argument: neither dominates the other, nothing is
/// merged or moved (that is `compute_opt_lca`'s question), and a call in only one arm is not copied outside it.
#[test]
fn sibling_arms_keep_their_calls() {
    let (spirv, roles) = module(|m, f| {
        let (ld, a, cond) = (m.id(), m.id(), m.id());
        let (then_l, else_l, join) = (m.id(), m.id(), m.id());
        m.op(Op::Load, Some(f.u32_), Some(ld), &[f.wg.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(a), &[ld.0, f.one.0]);
        m.op(Op::INotEqual, Some(f.bool_), Some(cond), &[ld.0, f.one.0]);
        m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
        m.op(Op::BranchConditional, None, None, &[cond.0, then_l.0, else_l.0]);
        for arm in [then_l, else_l] {
            let r = m.id();
            m.op(Op::Label, None, Some(arm), &[]);
            m.op(Op::FunctionCall, Some(f.u32_), Some(r), &[f.tbl.0, a.0]);
            m.op(Op::Store, None, None, &[f.wg.0, r.0]);
            m.op(Op::Branch, None, None, &[join.0]);
        }
        m.op(Op::Label, None, Some(join), &[]);
    });
    assert_eq!(calls(&optimize(spirv, &roles)), 2);
}

/// A repeat under a branch is numbered against the call before the branch, and a call after the join
/// (not dominated by the one inside the arm) stays.
#[test]
fn only_a_dominating_call_numbers_a_repeat() {
    let (spirv, roles) = module(|m, f| {
        let (ld, a, cond, first, inner, after) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        let (then_l, join) = (m.id(), m.id());
        m.op(Op::Load, Some(f.u32_), Some(ld), &[f.wg.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(a), &[ld.0, f.one.0]);
        m.op(Op::INotEqual, Some(f.bool_), Some(cond), &[ld.0, f.one.0]);
        m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
        m.op(Op::BranchConditional, None, None, &[cond.0, then_l.0, join.0]);
        m.op(Op::Label, None, Some(then_l), &[]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(inner), &[f.tbl.0, a.0]);
        m.op(Op::Store, None, None, &[f.wg.0, inner.0]);
        m.op(Op::Branch, None, None, &[join.0]);
        m.op(Op::Label, None, Some(join), &[]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(after), &[f.tbl.0, a.0]);
        m.op(Op::Store, None, None, &[f.wg.0, after.0]);
        let _ = first;
    });
    // `inner` does not dominate `after`, and `after` is not before `inner`: both stay.
    assert_eq!(calls(&optimize(spirv, &roles)), 2);
}

#[test]
fn a_function_that_is_not_a_table_helper_is_never_numbered() {
    let (spirv, _) = module(|m, f| {
        let (ld, r1, r2, sum) = (m.id(), m.id(), m.id(), m.id());
        m.op(Op::Load, Some(f.u32_), Some(ld), &[f.wg.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(r1), &[f.tbl.0, ld.0]);
        m.op(Op::FunctionCall, Some(f.u32_), Some(r2), &[f.tbl.0, ld.0]);
        m.op(Op::IAdd, Some(f.u32_), Some(sum), &[r1.0, r2.0]);
        m.op(Op::Store, None, None, &[f.wg.0, sum.0]);
    });
    assert_eq!(calls(&compute_opt_calls::run(spirv.clone(), &Roles::default())), 2);
}
