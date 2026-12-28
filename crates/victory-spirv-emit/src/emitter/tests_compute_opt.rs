//! Focused CPU tests for [`super::compute_opt`], [`super::compute_opt_lca`],
//! [`super::compute_opt_ssa`], and `ptr_check_search` pinning in
//! [`super::inline_auto::pinned_ids`].

use victory_spirv::Id;
use victory_spirv::enums::{Decoration, StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};
use victory_spirv::parse::parse;

use crate::module::Stage;

use super::compute_opt;
use super::compute_opt_lca;
use super::compute_opt_ssa;
use super::gvn::Roles;
use super::inline_auto;
use super::tests::validate;

mod tests_pixel_opt;

struct ForceGuard;

impl Drop for ForceGuard {
    fn drop(&mut self) {
        compute_opt::force(None);
    }
}

fn with_force<T>(on: bool, f: impl FnOnce() -> T) -> T {
    compute_opt::force(Some(on));
    let _guard = ForceGuard;
    f()
}

fn base_module(model: ExecutionModel) -> (Module, Id) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(
        Op::MemoryModel,
        None,
        None,
        &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32],
    );
    let main = m.id();
    m.op_string(Op::EntryPoint, &[model as u32, main.0], "main");
    if model == ExecutionModel::GlCompute {
        m.op(
            Op::ExecutionMode,
            None,
            None,
            &[main.0, ExecutionMode::LocalSize as u32, 64, 1, 1],
        );
    } else if model == ExecutionModel::Fragment {
        m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::OriginUpperLeft as u32]);
    }
    (m, main)
}

fn count_op(spirv: &[u8], op: Op) -> usize {
    parse(spirv)
        .expect("parses")
        .iter()
        .filter(|i| i.op == op as u32)
        .count()
}

#[test]
fn lca_hoists_switch_duplicates_and_respects_non_dominating_args() {
    let (mut m, main) = base_module(ExecutionModel::GlCompute);
    let (void, u32_, f_main, f_tbl, ptr_wg) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_tbl), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_wg), &[StorageClass::Workgroup as u32, u32_.0]);

    let (c7, c1, wg) = (m.id(), m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(c7), &[7]);
    m.op(Op::Constant, Some(u32_), Some(c1), &[1]);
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
    let (entry, a0, a1, a2, merge) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    let sel = m.id();
    m.op(Op::Load, Some(u32_), Some(sel), &[wg.0]);
    m.op(Op::SelectionMerge, None, None, &[merge.0, 0]);
    m.op(Op::Switch, None, None, &[sel.0, a2.0, 0, a0.0, 1, a1.0]);

    let mut calls = Vec::new();
    for blk in [a0, a1, a2] {
        m.op(Op::Label, None, Some(blk), &[]);
        let r = m.id();
        m.op(Op::FunctionCall, Some(u32_), Some(r), &[tbl.0, c7.0]);
        calls.push(r);
        m.op(Op::Branch, None, None, &[merge.0]);
    }
    m.op(Op::Label, None, Some(merge), &[]);
    let phi = m.id();
    m.op(
        Op::Phi,
        Some(u32_),
        Some(phi),
        &[calls[0].0, a0.0, calls[1].0, a1.0, calls[2].0, a2.0],
    );
    m.op(Op::Store, None, None, &[wg.0, phi.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);

    let spirv = m.finish();
    assert_eq!(validate(&spirv), None, "switch LCA fixture valid");
    assert_eq!(count_op(&spirv, Op::FunctionCall), 3);

    let out = compute_opt_lca::run(
        spirv.clone(),
        &Roles { table: vec![tbl.0], ..Roles::default() },
    );
    assert_eq!(validate(&out), None, "switch LCA output valid");
    assert_eq!(count_op(&out, Op::FunctionCall), 1);
    assert!(out.len() < spirv.len());
}

#[test]
fn lca_skips_arm_call_whose_arg_does_not_dominate_lca() {
    let (mut m, main) = base_module(ExecutionModel::GlCompute);
    let (void, bool_, u32_, f_main, f_tbl, ptr_wg) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(bool_), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_tbl), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_wg), &[StorageClass::Workgroup as u32, u32_.0]);
    let (zero, one, wg) = (m.id(), m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(zero), &[0]);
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
    let (entry, b_then, b_else, b_join) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    let (ld, cond) = (m.id(), m.id());
    m.op(Op::Load, Some(u32_), Some(ld), &[wg.0]);
    m.op(Op::INotEqual, Some(bool_), Some(cond), &[ld.0, zero.0]);
    m.op(Op::SelectionMerge, None, None, &[b_join.0, 0]);
    m.op(Op::BranchConditional, None, None, &[cond.0, b_then.0, b_else.0]);

    m.op(Op::Label, None, Some(b_then), &[]);
    let arg_local = m.id();
    m.op(Op::IAdd, Some(u32_), Some(arg_local), &[ld.0, one.0]);
    let r1 = m.id();
    m.op(Op::FunctionCall, Some(u32_), Some(r1), &[tbl.0, arg_local.0]);
    let r2 = m.id();
    m.op(Op::FunctionCall, Some(u32_), Some(r2), &[tbl.0, arg_local.0]);
    let sum = m.id();
    m.op(Op::IAdd, Some(u32_), Some(sum), &[r1.0, r2.0]);
    m.op(Op::Store, None, None, &[wg.0, sum.0]);
    m.op(Op::Branch, None, None, &[b_join.0]);

    m.op(Op::Label, None, Some(b_else), &[]);
    m.op(Op::Branch, None, None, &[b_join.0]);
    m.op(Op::Label, None, Some(b_join), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);

    let spirv = m.finish();
    assert_eq!(validate(&spirv), None);
    let out = compute_opt_lca::run(spirv, &Roles { table: vec![tbl.0], ..Roles::default() });
    assert_eq!(validate(&out), None);
    // `r1` and `r2` are both inside `b_then`, so `lca = b_then` keeps `r1` after `arg_local`.
    assert_eq!(count_op(&out, Op::FunctionCall), 1);
}

/// A three-way switch whose arm `i` calls the table helper with a constant when `calls[i]`.
fn switch_resolves(calls: [bool; 3]) -> (Vec<u8>, u32) {
    let (mut m, main) = base_module(ExecutionModel::GlCompute);
    let (void, u32_, f_main, f_tbl, ptr_wg) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_tbl), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_wg), &[StorageClass::Workgroup as u32, u32_.0]);
    let (c7, wg) = (m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(c7), &[7]);
    m.op(Op::Variable, Some(ptr_wg), Some(wg), &[StorageClass::Workgroup as u32]);

    let tbl = m.id();
    m.op(Op::Function, Some(u32_), Some(tbl), &[function_control::DONT_INLINE, f_tbl.0]);
    let (p, hl) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    m.op(Op::Label, None, Some(hl), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, f_main.0]);
    let (entry, arms, merge) = (m.id(), [m.id(), m.id(), m.id()], m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    let sel = m.id();
    m.op(Op::Load, Some(u32_), Some(sel), &[wg.0]);
    m.op(Op::SelectionMerge, None, None, &[merge.0, 0]);
    // `arms[2]` is the default.
    m.op(Op::Switch, None, None, &[sel.0, arms[2].0, 0, arms[0].0, 1, arms[1].0]);
    let mut incoming = Vec::new();
    for (arm, call) in arms.into_iter().zip(calls) {
        m.op(Op::Label, None, Some(arm), &[]);
        let mut value = c7;
        if call {
            value = m.id();
            m.op(Op::FunctionCall, Some(u32_), Some(value), &[tbl.0, c7.0]);
        }
        incoming.extend([value.0, arm.0]);
        m.op(Op::Branch, None, None, &[merge.0]);
    }
    m.op(Op::Label, None, Some(merge), &[]);
    let phi = m.id();
    m.op(Op::Phi, Some(u32_), Some(phi), &incoming);
    m.op(Op::Store, None, None, &[wg.0, phi.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), tbl.0)
}

#[test]
fn lca_does_not_speculate_a_resolve_onto_an_arm_without_it() {
    // A missing case arm, then a missing default arm.
    for calls in [[true, false, true], [true, true, false]] {
        let (spirv, tbl) = switch_resolves(calls);
        assert_eq!(validate(&spirv), None);
        let roles = Roles { table: vec![tbl], ..Roles::default() };
        let out = compute_opt_lca::run(spirv.clone(), &roles);
        assert_eq!(out, spirv, "arms {calls:?}");
    }
    let (spirv, tbl) = switch_resolves([true; 3]);
    let out = compute_opt_lca::run(spirv, &Roles { table: vec![tbl], ..Roles::default() });
    assert_eq!(validate(&out), None);
    assert_eq!(count_op(&out, Op::FunctionCall), 1);
}

#[test]
fn ssa_folds_identities_bool_roundtrip_cse_and_constant_branches() {
    let (mut m, main) = base_module(ExecutionModel::GlCompute);
    let (void, bool_, u32_, i32_, f32_, fn_main) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let (ptr_u, ptr_f) = (m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(bool_), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeInt, None, Some(i32_), &[32, 1]);
    m.op(Op::TypeFloat, None, Some(f32_), &[32]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypePointer, None, Some(ptr_u), &[StorageClass::Workgroup as u32, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_f), &[StorageClass::Workgroup as u32, f32_.0]);

    let (yes, c0, c1, c2, c3, wg_u, wg_f) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::ConstantTrue, Some(bool_), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(c0), &[0]);
    m.op(Op::Constant, Some(u32_), Some(c1), &[1]);
    m.op(Op::Constant, Some(u32_), Some(c2), &[2]);
    m.op(Op::Constant, Some(u32_), Some(c3), &[3]);
    m.op(Op::Variable, Some(ptr_u), Some(wg_u), &[StorageClass::Workgroup as u32]);
    m.op(Op::Variable, Some(ptr_f), Some(wg_f), &[StorageClass::Workgroup as u32]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, b_then, b_else, b_join) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    let (x, y, fx) = (m.id(), m.id(), m.id());
    m.op(Op::Load, Some(u32_), Some(x), &[wg_u.0]);
    m.op(Op::IAdd, Some(u32_), Some(y), &[x.0, c1.0]);
    m.op(Op::Load, Some(f32_), Some(fx), &[wg_f.0]);

    // Algebraic + constant fold + commutative CSE: (2+3)=5, x+0->x, add(x,y) == add(y,x)
    let (k5, add0, comm1, comm2, s1) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::IAdd, Some(u32_), Some(k5), &[c2.0, c3.0]);
    m.op(Op::IAdd, Some(u32_), Some(add0), &[x.0, c0.0]);
    m.op(Op::IAdd, Some(u32_), Some(comm1), &[add0.0, y.0]);
    m.op(Op::IAdd, Some(u32_), Some(comm2), &[y.0, add0.0]);
    m.op(Op::IAdd, Some(u32_), Some(s1), &[comm1.0, comm2.0]);
    let s2 = m.id();
    m.op(Op::IAdd, Some(u32_), Some(s2), &[s1.0, k5.0]);

    // Bool -> int -> bitcast -> &1 -> != 0 roundtrip back to `cmp`
    let (cmp, bsel, bcast, masked, rebool, fin_u) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::ULessThan, Some(bool_), Some(cmp), &[x.0, c3.0]);
    m.op(Op::Select, Some(u32_), Some(bsel), &[cmp.0, c1.0, c0.0]);
    m.op(Op::Bitcast, Some(i32_), Some(bcast), &[bsel.0]);
    let c1_i = m.id();
    m.op(Op::Bitcast, Some(i32_), Some(c1_i), &[c1.0]);
    m.op(Op::BitwiseAnd, Some(i32_), Some(masked), &[bcast.0, c1_i.0]);
    let c0_i = m.id();
    m.op(Op::Bitcast, Some(i32_), Some(c0_i), &[c0.0]);
    m.op(Op::INotEqual, Some(bool_), Some(rebool), &[masked.0, c0_i.0]);
    m.op(Op::Select, Some(u32_), Some(fin_u), &[rebool.0, s2.0, x.0]);

    // NoContraction isolation: exact twins merge, plain twin does not merge with exact
    let (fm_e1, fm_e2, fm_p, fs1, fs2) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::Decorate, None, None, &[fm_e1.0, Decoration::NoContraction as u32]);
    m.op(Op::Decorate, None, None, &[fm_e2.0, Decoration::NoContraction as u32]);
    m.op(Op::FMul, Some(f32_), Some(fm_e1), &[fx.0, fx.0]);
    m.op(Op::FMul, Some(f32_), Some(fm_e2), &[fx.0, fx.0]);
    m.op(Op::FMul, Some(f32_), Some(fm_p), &[fx.0, fx.0]);
    m.op(Op::FAdd, Some(f32_), Some(fs1), &[fm_e1.0, fm_e2.0]);
    m.op(Op::FAdd, Some(f32_), Some(fs2), &[fs1.0, fm_p.0]);
    m.op(Op::Store, None, None, &[wg_f.0, fs2.0]);

    // Constant SelectionMerge + BranchConditional -> prune dead arm + collapse OpPhi
    m.op(Op::SelectionMerge, None, None, &[b_join.0, 0]);
    m.op(Op::BranchConditional, None, None, &[yes.0, b_then.0, b_else.0]);
    m.op(Op::Label, None, Some(b_then), &[]);
    m.op(Op::Branch, None, None, &[b_join.0]);
    m.op(Op::Label, None, Some(b_else), &[]);
    let dead_add = m.id();
    m.op(Op::IAdd, Some(u32_), Some(dead_add), &[fin_u.0, c3.0]);
    m.op(Op::Branch, None, None, &[b_join.0]);
    m.op(Op::Label, None, Some(b_join), &[]);
    let out_v = m.id();
    m.op(Op::Phi, Some(u32_), Some(out_v), &[fin_u.0, b_then.0, dead_add.0, b_else.0]);
    m.op(Op::Store, None, None, &[wg_u.0, out_v.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);

    let spirv = m.finish();
    assert_eq!(validate(&spirv), None, "SSA fixture valid");
    let out = compute_opt_ssa::run(&spirv).expect("optimized");
    assert_eq!(validate(&out), None, "SSA optimized output valid");
    assert!(out.len() < spirv.len());
    // Constant selection, Phi, BitwiseAnd, INotEqual, and redundant IAdd/FMul collapsed.
    assert_eq!(count_op(&out, Op::BranchConditional), 0);
    assert_eq!(count_op(&out, Op::Phi), 0);
    assert_eq!(count_op(&out, Op::BitwiseAnd), 0);
    assert_eq!(count_op(&out, Op::INotEqual), 0);
    // Exact FMul twin merged (2->1) while undecorated FMul stayed separate => 2 FMuls total.
    assert_eq!(count_op(&out, Op::FMul), 2);
}

#[test]
fn opt_in_gating_and_ptr_check_search_pinning() {
    let build_with_search = |model: ExecutionModel| -> (Vec<u8>, u32) {
        let (mut m, main) = base_module(model);
        let (void, u32_, f_main, f_srch) = (m.id(), m.id(), m.id(), m.id());
        m.op(Op::TypeVoid, None, Some(void), &[]);
        m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
        m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
        m.op(Op::TypeFunction, None, Some(f_srch), &[u32_.0]);
        let search = m.id();
        m.op_string(Op::Name, &[search.0], "ptr_check_search");
        m.op(Op::Function, Some(u32_), Some(search), &[function_control::DONT_INLINE, f_srch.0]);
        let sl = m.id();
        let c1 = m.id();
        m.op(Op::Constant, Some(u32_), Some(c1), &[1]);
        m.op(Op::Label, None, Some(sl), &[]);
        m.op(Op::ReturnValue, None, None, &[c1.0]);
        m.op(Op::FunctionEnd, None, None, &[]);
        m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, f_main.0]);
        let ml = m.id();
        m.op(Op::Label, None, Some(ml), &[]);
        m.op(Op::Return, None, None, &[]);
        m.op(Op::FunctionEnd, None, None, &[]);
        (m.finish(), search.0)
    };

    let (cs, cs_search) = build_with_search(ExecutionModel::GlCompute);
    let (ps, _) = build_with_search(ExecutionModel::Fragment);

    with_force(false, || {
        assert!(!compute_opt::enabled());
        assert!(inline_auto::pinned_ids(&cs).is_empty());
        let mut buf = cs.clone();
        compute_opt::apply_post(Stage::Compute, &mut buf);
        assert_eq!(buf, cs);
    });

    with_force(true, || {
        assert!(compute_opt::enabled());
        assert!(inline_auto::pinned_ids(&cs).contains(&cs_search));
        assert!(inline_auto::pinned_ids(&ps).is_empty());
        let mut pbuf = ps.clone();
        compute_opt::apply_post(Stage::Pixel, &mut pbuf);
        assert_eq!(pbuf, ps);
    });
}

/// `VICTORY_RESOLVE_SPECULATE`: a resolve repeated in sibling arms of an if/else ladder (the ped skinning
/// kernels pick one of two output views at every store) is hoisted ahead of the branch, but only a helper
/// the roles name as speculable, only with enough sites, and never past a non-dominating argument.
#[test]
fn speculation_hoists_guarded_resolves_of_sibling_arms() {
    // Three arms on a switch, each with the call; the third arm calls twice more in a second diamond.
    let (spirv, tbl) = switch_resolves([true, true, true]);
    let plain = Roles { table: vec![tbl], ..Roles::default() };
    // Without the role, or without the switch, the three-arm fixture is the old one-call result (all arms call: anticipated).
    assert_eq!(count_op(&compute_opt_lca::run_with(spirv.clone(), &plain, true), Op::FunctionCall), 1);

    // Two sites only (below the minimum): left alone even with the role.
    let (two, tbl2) = switch_resolves([true, true, false]);
    let spec2 = Roles { table: vec![tbl2], speculable: vec![tbl2], ..Roles::default() };
    assert_eq!(compute_opt_lca::run_with(two.clone(), &spec2, true), two);
    // The same two sites but without the role are never speculated: the old behaviour.
    assert_eq!(compute_opt_lca::run_with(two.clone(), &Roles { table: vec![tbl2], ..Roles::default() }, true), two);

    // Five conditional sites in a row: a chain, too short to be worth a call ahead of its first condition.
    let (chain, tbl5) = ladder_resolves(5);
    let roles5 = Roles { table: vec![tbl5], speculable: vec![tbl5], ..Roles::default() };
    assert_eq!(compute_opt_lca::run_with(chain.clone(), &roles5, true), chain);

    // Nine of them, none on every path: hoisted only when speculation is on.
    let (many, tbl3) = ladder_resolves(9);
    assert_eq!(validate(&many), None);
    assert_eq!(count_op(&many, Op::FunctionCall), 9);
    let roles3 = Roles { table: vec![tbl3], speculable: vec![tbl3], ..Roles::default() };
    assert_eq!(compute_opt_lca::run_with(many.clone(), &roles3, false), many, "no speculation without the switch");
    assert_eq!(
        compute_opt_lca::run_with(many.clone(), &Roles { table: vec![tbl3], ..Roles::default() }, true),
        many,
        "no speculation of a helper the roles do not name"
    );
    let out = compute_opt_lca::run_with(many, &roles3, true);
    assert_eq!(validate(&out), None, "hoisted module valid");
    assert_eq!(count_op(&out, Op::FunctionCall), 1);
}

/// A repeat every path makes moves up only a few dominator levels (`MAX_GAP`) under
/// `VICTORY_RESOLVE_SPECULATE`: further, its result stays live too long. The opt-in pass has no such limit.
#[test]
fn a_repeat_every_path_makes_is_not_hoisted_far() {
    for (levels, moved) in [(1, true), (3, true), (12, false)] {
        let (spirv, tbl) = deep_arms(levels);
        assert_eq!(validate(&spirv), None);
        let roles = Roles { table: vec![tbl], ..Roles::default() };
        let late = compute_opt_lca::run_with(spirv.clone(), &roles, true);
        assert_eq!(validate(&late), None);
        assert_eq!(count_op(&late, Op::FunctionCall), if moved { 1 } else { 2 }, "{levels} levels");
        assert_eq!(count_op(&compute_opt_lca::run(spirv, &roles), Op::FunctionCall), 1);
    }
}

/// `if (sel == 0) { levels diamonds; call } else { levels diamonds; call }`, the calls equal: both paths make one.
fn deep_arms(levels: usize) -> (Vec<u8>, u32) {
    let (mut m, main) = base_module(ExecutionModel::GlCompute);
    let (void, u32_, bool_ty, f_main, f_tbl, ptr_wg) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeBool, None, Some(bool_ty), &[]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_tbl), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_wg), &[StorageClass::Workgroup as u32, u32_.0]);
    let (c0, wg, tbl) = (m.id(), m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(c0), &[0]);
    m.op(Op::Variable, Some(ptr_wg), Some(wg), &[StorageClass::Workgroup as u32]);
    m.op(Op::Function, Some(u32_), Some(tbl), &[function_control::DONT_INLINE, f_tbl.0]);
    let (p, hl) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    m.op(Op::Label, None, Some(hl), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);
    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, f_main.0]);
    let (entry, sel, c, end) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op(Op::Load, Some(u32_), Some(sel), &[wg.0]);
    m.op(Op::IEqual, Some(bool_ty), Some(c), &[sel.0, c0.0]);
    let arms = [m.id(), m.id()];
    m.op(Op::SelectionMerge, None, None, &[end.0, 0]);
    m.op(Op::BranchConditional, None, None, &[c.0, arms[0].0, arms[1].0]);
    for arm in arms {
        m.op(Op::Label, None, Some(arm), &[]);
        for _ in 0..levels {
            let (then_b, merge) = (m.id(), m.id());
            m.op(Op::SelectionMerge, None, None, &[merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[c.0, then_b.0, merge.0]);
            m.op(Op::Label, None, Some(then_b), &[]);
            m.op(Op::Store, None, None, &[wg.0, c0.0]);
            m.op(Op::Branch, None, None, &[merge.0]);
            m.op(Op::Label, None, Some(merge), &[]);
        }
        let r = m.id();
        m.op(Op::FunctionCall, Some(u32_), Some(r), &[tbl.0, c0.0]);
        m.op(Op::Store, None, None, &[wg.0, r.0]);
        m.op(Op::Branch, None, None, &[end.0]);
    }
    m.op(Op::Label, None, Some(end), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), tbl.0)
}

/// The late hoist runs by default in compute and mesh modules (`VICTORY_RESOLVE_SPECULATE=0` turns it off,
/// `=compute` for mesh), never in pixel and vertex ones.
#[test]
fn the_late_hoist_is_on_by_default_for_compute_and_mesh() {
    compute_opt::force_speculate(None);
    if std::env::var_os("VICTORY_RESOLVE_SPECULATE").is_none() && std::env::var_os("VICTORY_PTR_CHECK").is_none() {
        assert!(compute_opt::speculate());
    }
    let (spirv, tbl) = ladder_resolves(9);
    let roles = Roles { table: vec![tbl], speculable: vec![tbl], ..Roles::default() };
    for (on, stage, calls) in [
        (true, Stage::Compute, 1),
        (false, Stage::Compute, 9),
        (true, Stage::Mesh, 1),
        (false, Stage::Mesh, 9),
        (true, Stage::Pixel, 9),
        (true, Stage::Vertex, 9),
    ] {
        compute_opt::force_speculate(Some(on));
        let mut out = spirv.clone();
        compute_opt::apply_speculate(stage, &mut out, &roles);
        assert_eq!(count_op(&out, Op::FunctionCall), calls, "on {on}, {stage:?}");
    }
    compute_opt::force_speculate(Some(true));
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_RESOLVE_SPECULATE", "compute") };
    let on = [Stage::Compute, Stage::Mesh, Stage::Pixel].map(compute_opt::speculate_in);
    unsafe { std::env::remove_var("VICTORY_RESOLVE_SPECULATE") };
    assert_eq!(on, [true, false, false], "`=compute`");
    compute_opt::force_speculate(None);
}

/// `n` sibling arms of a switch (`n - 1` cases and a default), each calling the helper with one constant
/// but only when its case is taken, and a second diamond calling it on one side only: no call is on every path.
fn ladder_resolves(n: usize) -> (Vec<u8>, u32) {
    let (mut m, main) = base_module(ExecutionModel::GlCompute);
    let (void, u32_, f_main, f_tbl, ptr_wg) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_tbl), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_wg), &[StorageClass::Workgroup as u32, u32_.0]);
    let (c7, wg, bool_ty) = (m.id(), m.id(), m.id());
    m.op(Op::TypeBool, None, Some(bool_ty), &[]);
    m.op(Op::Constant, Some(u32_), Some(c7), &[7]);
    m.op(Op::Variable, Some(ptr_wg), Some(wg), &[StorageClass::Workgroup as u32]);
    let ks: Vec<Id> = (0..n).map(|k| { let c = m.id(); m.op(Op::Constant, Some(u32_), Some(c), &[k as u32]); c }).collect();
    let tbl = m.id();
    m.op(Op::Function, Some(u32_), Some(tbl), &[function_control::DONT_INLINE, f_tbl.0]);
    let (p, hl) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    m.op(Op::Label, None, Some(hl), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);
    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, f_main.0]);
    let entry = m.id();
    m.op(Op::Label, None, Some(entry), &[]);
    let sel = m.id();
    m.op(Op::Load, Some(u32_), Some(sel), &[wg.0]);
    // Each diamond: `if (sel == k) call` with the call in the then-arm only.
    #[allow(clippy::needless_range_loop)] for k in 0..n {
        let (then_b, merge) = (m.id(), m.id());
        let c = m.id();
        m.op(Op::IEqual, Some(bool_ty), Some(c), &[sel.0, ks[k].0]);
        m.op(Op::SelectionMerge, None, None, &[merge.0, 0]);
        m.op(Op::BranchConditional, None, None, &[c.0, then_b.0, merge.0]);
        m.op(Op::Label, None, Some(then_b), &[]);
        let r = m.id();
        m.op(Op::FunctionCall, Some(u32_), Some(r), &[tbl.0, c7.0]);
        m.op(Op::Store, None, None, &[wg.0, r.0]);
        m.op(Op::Branch, None, None, &[merge.0]);
        m.op(Op::Label, None, Some(merge), &[]);
    }
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), tbl.0)
}
