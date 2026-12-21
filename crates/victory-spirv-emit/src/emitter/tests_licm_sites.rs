//! `VICTORY_LICM_MIN_SITES`: a resolve class whose in-loop sites weigh too little for the dwords it would keep live
//! stays in the loop (a block every iteration runs weighs four, a conditional one weighs one).

use victory_spirv::enums::{StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::gvn::Roles;
use super::licm::run;
use super::tests::validate;

/// entry (vars a, flag, acc) -> header (loop) -> body (`always` sites of `helper(a)`, then `if flag == 7`)
/// -> then (`sometimes` sites of the same call) -> join -> cont -> header | merge. Every site loads `a`, so
/// all of them are one value class.
fn module(always: usize, sometimes: usize) -> (Vec<u8>, u32) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, u32_, ptr_fn, fn_main, fn_helper, yes, seven) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypePointer, None, Some(ptr_fn), &[StorageClass::Function as u32, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[u32_.0, u32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(seven), &[7]);
    let helper = m.id();
    m.op(Op::Function, Some(u32_), Some(helper), &[function_control::DONT_INLINE, fn_helper.0]);
    let p = m.id();
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    let l = m.id();
    m.op(Op::Label, None, Some(l), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, body, then, join, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let (a, flag, acc) = (m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    for v in [a, flag, acc] {
        m.op_in_function(Op::Variable, Some(ptr_fn), Some(v), &[StorageClass::Function as u32]);
    }
    for v in [a, flag, acc] {
        m.op(Op::Store, None, None, &[v.0, seven.0]);
    }
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    let site = |m: &mut Module| {
        let (l, r, cur, next) = (m.id(), m.id(), m.id(), m.id());
        m.op(Op::Load, Some(u32_), Some(l), &[a.0]);
        m.op(Op::FunctionCall, Some(u32_), Some(r), &[helper.0, l.0]);
        m.op(Op::Load, Some(u32_), Some(cur), &[acc.0]);
        m.op(Op::IAdd, Some(u32_), Some(next), &[cur.0, r.0]);
        m.op(Op::Store, None, None, &[acc.0, next.0]);
    };
    m.op(Op::Label, None, Some(body), &[]);
    for _ in 0..always {
        site(&mut m);
    }
    let (f, test) = (m.id(), m.id());
    m.op(Op::Load, Some(u32_), Some(f), &[flag.0]);
    m.op(Op::IEqual, Some(boolean), Some(test), &[f.0, seven.0]);
    m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
    m.op(Op::BranchConditional, None, None, &[test.0, then.0, join.0]);
    m.op(Op::Label, None, Some(then), &[]);
    for _ in 0..sometimes {
        site(&mut m);
    }
    m.op(Op::Branch, None, None, &[join.0]);
    m.op(Op::Label, None, Some(join), &[]);
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), helper.0)
}

/// `(calls before the loop, calls in it)` after the hoist, with `VICTORY_LICM_MIN_SITES` as asked.
fn hoisted(always: usize, sometimes: usize, min_sites: Option<&str>) -> (usize, usize) {
    let (spirv, helper) = module(always, sometimes);
    assert_eq!(validate(&spirv), None);
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        match min_sites {
            Some(v) => std::env::set_var("VICTORY_LICM_MIN_SITES", v),
            None => std::env::remove_var("VICTORY_LICM_MIN_SITES"),
        }
    }
    let out = run(spirv, &Roles { table: vec![helper], ..Roles::default() });
    assert_eq!(validate(&out), None, "the hoisted module is valid");
    let ops = parse(&out).expect("parses");
    let merge = ops.iter().position(|i| i.op == Op::LoopMerge as u32).expect("loop");
    let calls: Vec<usize> = ops.iter().enumerate().filter(|(_, i)| i.op == Op::FunctionCall as u32).map(|(k, _)| k).collect();
    let before = calls.iter().filter(|&&k| k < merge).count();
    (before, calls.len() - before)
}

#[test]
fn a_lone_conditional_site_is_hoisted_as_before_by_default() {
    assert_eq!(hoisted(0, 1, None), (1, 0));
    assert_eq!(hoisted(0, 1, Some("0")), (1, 0));
    assert_eq!(hoisted(0, 1, Some("1")), (1, 0));
}

#[test]
fn a_lone_conditional_site_stays_in_the_loop_from_two_up() {
    assert_eq!(hoisted(0, 1, Some("2")), (0, 1));
}

#[test]
fn two_conditional_sites_of_one_value_weigh_two() {
    assert_eq!(hoisted(0, 2, Some("2")), (1, 0));
    assert_eq!(hoisted(0, 2, Some("3")), (0, 2), "short of three, both sites stay");
}

#[test]
fn a_site_every_iteration_runs_weighs_four() {
    assert_eq!(hoisted(1, 0, Some("4")), (1, 0));
    assert_eq!(hoisted(0, 3, Some("4")), (0, 3));
    assert_eq!(hoisted(1, 1, Some("5")), (1, 0), "four and one");
}
