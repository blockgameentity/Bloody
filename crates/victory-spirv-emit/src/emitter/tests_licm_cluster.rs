//! [`super::licm_cluster`]: a group of equal resolves whose common dominator is too far splits by subtree.

use victory_spirv::Id;
use victory_spirv::enums::{StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use crate::module::Stage;

use super::gvn::Roles;
use super::tests::validate;
use super::{compute_opt, compute_opt_lca, licm_cluster};

/// Two arms of one `if`; each: `lead` empty diamonds, then `n` diamonds that call `tbl(7)` in the then-arm.
fn two_chains(lead: usize, n: usize) -> (Vec<u8>, u32) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 64, 1, 1]);
    let (void, u32_, bool_ty, f_main, f_tbl, ptr_wg) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeBool, None, Some(bool_ty), &[]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_tbl), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_wg), &[StorageClass::Workgroup as u32, u32_.0]);
    let (c7, wg, tbl) = (m.id(), m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(c7), &[7]);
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
    m.op(Op::IEqual, Some(bool_ty), Some(c), &[sel.0, c7.0]);
    let arms = [m.id(), m.id()];
    m.op(Op::SelectionMerge, None, None, &[end.0, 0]);
    m.op(Op::BranchConditional, None, None, &[c.0, arms[0].0, arms[1].0]);
    for arm in arms {
        m.op(Op::Label, None, Some(arm), &[]);
        for k in 0..lead + n {
            let (then_b, merge): (Id, Id) = (m.id(), m.id());
            m.op(Op::SelectionMerge, None, None, &[merge.0, 0]);
            m.op(Op::BranchConditional, None, None, &[c.0, then_b.0, merge.0]);
            m.op(Op::Label, None, Some(then_b), &[]);
            let v = if k < lead {
                c7
            } else {
                let r = m.id();
                m.op(Op::FunctionCall, Some(u32_), Some(r), &[tbl.0, c7.0]);
                r
            };
            m.op(Op::Store, None, None, &[wg.0, v.0]);
            m.op(Op::Branch, None, None, &[merge.0]);
            m.op(Op::Label, None, Some(merge), &[]);
        }
        m.op(Op::Branch, None, None, &[end.0]);
    }
    m.op(Op::Label, None, Some(end), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), tbl.0)
}

fn calls(spirv: &[u8]) -> usize {
    parse(spirv).expect("parses").iter().filter(|i| i.op == Op::FunctionCall as u32).count()
}

#[test]
fn a_group_too_far_apart_is_hoisted_chain_by_chain() {
    compute_opt::force_speculate(Some(true));
    let (spirv, tbl) = two_chains(12, 9);
    assert_eq!(validate(&spirv), None);
    let roles = Roles { table: vec![tbl], speculable: vec![tbl], ..Roles::default() };
    assert_eq!(calls(&compute_opt_lca::run_with(spirv.clone(), &roles, true)), 18, "the whole group is too far");
    let mut out = spirv.clone();
    licm_cluster::apply(Stage::Compute, &mut out, &roles);
    assert_eq!(validate(&out), None);
    assert_eq!(calls(&out), 2, "one call per chain");
    // Chains too short to pass the limits, pixel stages and helpers the roles do not name stay.
    let (short, tbl) = two_chains(12, 4);
    let roles4 = Roles { table: vec![tbl], speculable: vec![tbl], ..Roles::default() };
    let mut same = short.clone();
    licm_cluster::apply(Stage::Compute, &mut same, &roles4);
    assert_eq!(same, short);
    for (stage, roles) in [(Stage::Pixel, &roles), (Stage::Compute, &Roles::default())] {
        let mut same = spirv.clone();
        licm_cluster::apply(stage, &mut same, roles);
        assert_eq!(same, spirv);
    }
    compute_opt::force_speculate(None);
}
