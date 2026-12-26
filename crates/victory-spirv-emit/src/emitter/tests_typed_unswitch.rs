//! `typed_unswitch::run` on a hand-built loop: its branch on a loop-invariant format code gets a plain copy with no such
//! branch and no typed block, selected by one `any code != 0` test before the loop; the module stays valid.

use victory_spirv::enums::function_control;
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::tests::validate;
use super::typed_unswitch::run;

/// main: `code = format(1)` (before the loop); loop { if (code != 0) { typed = format(code) } else { } }.
/// `invariant` false makes the code a call inside the loop, which must stay as it is.
fn module(invariant: bool) -> (Vec<u8>, u32) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, u32_, fn_main, fn_helper, yes, zero, one) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let format = m.id();
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[u32_.0, u32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(zero), &[0]);
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);
    m.op(Op::Function, Some(u32_), Some(format), &[function_control::DONT_INLINE, fn_helper.0]);
    let (p, l) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    m.op(Op::Label, None, Some(l), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, body, typed, plain, join, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let (code, code_in, is_typed, got, sum) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op(Op::FunctionCall, Some(u32_), Some(code), &[format.0, one.0]);
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    m.op(Op::Label, None, Some(body), &[]);
    let used = if invariant {
        code
    } else {
        m.op(Op::FunctionCall, Some(u32_), Some(code_in), &[format.0, one.0]);
        code_in
    };
    m.op(Op::INotEqual, Some(boolean), Some(is_typed), &[used.0, zero.0]);
    m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
    m.op(Op::BranchConditional, None, None, &[is_typed.0, typed.0, plain.0]);
    m.op(Op::Label, None, Some(typed), &[]);
    m.op(Op::FunctionCall, Some(u32_), Some(got), &[format.0, used.0]);
    m.op(Op::IAdd, Some(u32_), Some(sum), &[got.0, got.0]);
    m.op(Op::Branch, None, None, &[join.0]);
    m.op(Op::Label, None, Some(plain), &[]);
    m.op(Op::Branch, None, None, &[join.0]);
    m.op(Op::Label, None, Some(join), &[]);
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), format.0)
}

fn count(spirv: &[u8], op: Op) -> usize {
    parse(spirv).unwrap().iter().filter(|i| i.op == op as u32).count()
}

fn set_env(name: &str, value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process; nothing else reads the environment meanwhile.
    unsafe {
        match value {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
    }
}

/// Build a loop with `n_sites` invariant typed branches and `extra_plain` padding `OpIAdd` instructions.
fn module_with_sites(n_sites: usize, extra_plain: usize) -> (Vec<u8>, u32) {
    dense_loop(n_sites, extra_plain, false)
}

fn dense_loop(n_sites: usize, extra_plain: usize, barrier: bool) -> (Vec<u8>, u32) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, u32_, fn_main, fn_helper, yes, zero, one) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let format = m.id();
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[u32_.0, u32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(zero), &[0]);
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);
    let (scope, semantics) = (m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(scope), &[2]);
    m.op(Op::Constant, Some(u32_), Some(semantics), &[0x108]);
    m.op(Op::Function, Some(u32_), Some(format), &[function_control::DONT_INLINE, fn_helper.0]);
    let (p, l) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
    m.op(Op::Label, None, Some(l), &[]);
    m.op(Op::ReturnValue, None, None, &[p.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, cont, merge) = (m.id(), m.id(), m.id(), m.id());
    let code = m.id();
    m.op(Op::Label, None, Some(entry), &[]);
    m.op(Op::FunctionCall, Some(u32_), Some(code), &[format.0, one.0]);
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    let mut cur = m.id();
    m.op(Op::Branch, None, None, &[cur.0]);
    for _ in 0..n_sites {
        let (typed, plain, join) = (m.id(), m.id(), m.id());
        let (is_typed, got, sum) = (m.id(), m.id(), m.id());
        m.op(Op::Label, None, Some(cur), &[]);
        m.op(Op::INotEqual, Some(boolean), Some(is_typed), &[code.0, zero.0]);
        m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
        m.op(Op::BranchConditional, None, None, &[is_typed.0, typed.0, plain.0]);
        m.op(Op::Label, None, Some(typed), &[]);
        m.op(Op::FunctionCall, Some(u32_), Some(got), &[format.0, code.0]);
        m.op(Op::IAdd, Some(u32_), Some(sum), &[got.0, got.0]);
        m.op(Op::Branch, None, None, &[join.0]);
        m.op(Op::Label, None, Some(plain), &[]);
        m.op(Op::Branch, None, None, &[join.0]);
        cur = join;
    }
    m.op(Op::Label, None, Some(cur), &[]);
    if barrier {
        m.op(Op::ControlBarrier, None, None, &[scope.0, scope.0, semantics.0]);
    }
    let mut acc = one;
    for _ in 0..extra_plain {
        let next = m.id();
        m.op(Op::IAdd, Some(u32_), Some(next), &[acc.0, one.0]);
        acc = next;
    }
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), format.0)
}

#[test]
fn a_loop_branching_on_an_invariant_code_gets_a_plain_copy_with_min_1() {
    set_env("VICTORY_TYPED_UNSWITCH_MIN", Some("1"));
    let (spirv, format) = module(true);
    assert_eq!(validate(&spirv), None);
    let (out, report) = run(&spirv, &[format]);
    set_env("VICTORY_TYPED_UNSWITCH_MIN", None);
    assert_eq!((report.loops, report.branches), (1, 1));
    assert_eq!(validate(&out), None, "the unswitched module is valid");
    // Two loops; the general one still branches on the code, the plain one does not.
    assert_eq!(count(&out, Op::LoopMerge), 2);
    assert_eq!(count(&out, Op::SelectionMerge), 2, "the entry test and the general loop's typed branch");
    // main: the entry call and the typed call of the general loop only.
    assert_eq!(count(&out, Op::FunctionCall), 2);
    assert_eq!(count(&out, Op::INotEqual), 3, "the general loop compare, the plain loop dead one, the entry test");
}

#[test]
fn default_min_sites_skips_sparse_loops_and_unswitches_dense_eight_site_loops() {
    let (sparse, format_s) = module_with_sites(7, 0);
    assert_eq!(validate(&sparse), None);
    let (out_s, report_s) = run(&sparse, &[format_s]);
    assert_eq!(report_s.loops, 0);
    assert_eq!(out_s, sparse);

    let (dense, format_d) = module_with_sites(8, 0);
    assert_eq!(validate(&dense), None);
    let (out_d, report_d) = run(&dense, &[format_d]);
    assert_eq!((report_d.loops, report_d.branches), (1, 8));
    assert_eq!(validate(&out_d), None, "8-site unswitched module is valid");
    assert_eq!(count(&out_d, Op::LoopMerge), 2);
}

#[test]
fn density_guard_skips_huge_body_even_with_eight_sites() {
    // 8 sites * 200 insns/site = 1600 max non-typed instructions.
    let (huge, format) = module_with_sites(8, 1600);
    assert_eq!(validate(&huge), None);
    let (out, report) = run(&huge, &[format]);
    assert_eq!(report.loops, 0);
    assert_eq!(out, huge);
}

#[test]
fn a_code_computed_inside_the_loop_leaves_it_alone() {
    let (spirv, format) = module(false);
    let (out, report) = run(&spirv, &[format]);
    assert_eq!(report.loops, 0);
    assert_eq!(out, spirv);
}

#[test]
fn no_format_helper_means_no_change() {
    let (spirv, _) = module(true);
    assert_eq!(run(&spirv, &[1234]).0, spirv);
}

#[test]
fn composite_extract_from_invariant_bounds_call_unswitches() {
    set_env("VICTORY_TYPED_UNSWITCH_MIN", Some("1"));
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, u32_, st_ty, fn_main, fn_bounds_ty, fn_fmt_ty, bounds_fn, fmt_fn, yes, zero, one) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeStruct, None, Some(st_ty), &[u32_.0, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_bounds_ty), &[st_ty.0, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_fmt_ty), &[u32_.0, u32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(zero), &[0]);
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);

    m.op(Op::Function, Some(st_ty), Some(bounds_fn), &[function_control::DONT_INLINE, fn_bounds_ty.0]);
    let (bp, bl, bval) = (m.id(), m.id(), m.id());
    m.op(Op::FunctionParameter, Some(u32_), Some(bp), &[]);
    m.op(Op::Label, None, Some(bl), &[]);
    m.op(Op::CompositeConstruct, Some(st_ty), Some(bval), &[bp.0, bp.0]);
    m.op(Op::ReturnValue, None, None, &[bval.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(u32_), Some(fmt_fn), &[function_control::DONT_INLINE, fn_fmt_ty.0]);
    let (fp, fl) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(u32_), Some(fp), &[]);
    m.op(Op::Label, None, Some(fl), &[]);
    m.op(Op::ReturnValue, None, None, &[fp.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, body, typed, plain, join, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let (bounds, code, is_typed, got, sum) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op(Op::FunctionCall, Some(st_ty), Some(bounds), &[bounds_fn.0, one.0]);
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    m.op(Op::Label, None, Some(body), &[]);
    m.op(Op::CompositeExtract, Some(u32_), Some(code), &[bounds.0, 1]);
    m.op(Op::INotEqual, Some(boolean), Some(is_typed), &[code.0, zero.0]);
    m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
    m.op(Op::BranchConditional, None, None, &[is_typed.0, typed.0, plain.0]);
    m.op(Op::Label, None, Some(typed), &[]);
    m.op(Op::FunctionCall, Some(u32_), Some(got), &[fmt_fn.0, code.0]);
    m.op(Op::IAdd, Some(u32_), Some(sum), &[got.0, got.0]);
    m.op(Op::Branch, None, None, &[join.0]);
    m.op(Op::Label, None, Some(plain), &[]);
    m.op(Op::Branch, None, None, &[join.0]);
    m.op(Op::Label, None, Some(join), &[]);
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let spirv = m.finish();
    assert_eq!(validate(&spirv), None);
    let (out, report) = super::typed_unswitch::run_with_extracts(&spirv, &[], &[(bounds_fn.0, 1)]);
    set_env("VICTORY_TYPED_UNSWITCH_MIN", None);
    assert_eq!((report.loops, report.branches), (1, 1));
    assert_eq!(validate(&out), None, "composite-extract unswitched module must be valid");
    assert_eq!(count(&out, Op::LoopMerge), 2);
}

#[test]
fn a_shared_tile_barrier_must_keep_one_dynamic_instance() {
    let (input, format) = dense_loop(8, 0, true);
    assert_eq!(validate(&input), None);
    assert_eq!(count(&input, Op::ControlBarrier), 1);
    let (out, report) = run(&input, &[format]);
    assert_eq!(report.loops, 0);
    assert_eq!(input, out);
}
