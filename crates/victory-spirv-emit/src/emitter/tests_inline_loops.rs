//! `inline_loops::run` on a hand-built module: a call in a loop (and the helper that call
//! reaches) gets an `Inline` copy with its own ids and decorations; a call outside the loop and
//! the originals stay.

use victory_spirv::enums::{Decoration, StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::inline_loops::run;
use super::tests::validate;

/// main: `r0 = outer(1.0)`; loop { `r = outer(x)` }. `outer` calls `inner`; `inner` adds with `NoContraction`.
fn module(call_in_loop: bool) -> Vec<u8> {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, f32_, fn_main, fn_helper, yes, one) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let (inner, outer) = (m.id(), m.id());
    let sum = m.id();
    m.op_string(Op::Name, &[inner.0], "guarded_inner");
    m.op(Op::Decorate, None, None, &[sum.0, Decoration::NoContraction as u32]);
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeFloat, None, Some(f32_), &[32]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[f32_.0, f32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(f32_), Some(one), &[0x3f80_0000]);
    // inner(a) = a + a, not contracted.
    m.op(Op::Function, Some(f32_), Some(inner), &[function_control::DONT_INLINE, fn_helper.0]);
    let (p, l) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(f32_), Some(p), &[]);
    m.op(Op::Label, None, Some(l), &[]);
    m.op(Op::FAdd, Some(f32_), Some(sum), &[p.0, p.0]);
    m.op(Op::ReturnValue, None, None, &[sum.0]);
    m.op(Op::FunctionEnd, None, None, &[]);
    // outer(a) = inner(a).
    m.op(Op::Function, Some(f32_), Some(outer), &[function_control::DONT_INLINE, fn_helper.0]);
    let (p2, l2, r2) = (m.id(), m.id(), m.id());
    m.op(Op::FunctionParameter, Some(f32_), Some(p2), &[]);
    m.op(Op::Label, None, Some(l2), &[]);
    m.op(Op::FunctionCall, Some(f32_), Some(r2), &[inner.0, p2.0]);
    m.op(Op::ReturnValue, None, None, &[r2.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, body, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id());
    let (r0, r1) = (m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op(Op::FunctionCall, Some(f32_), Some(r0), &[outer.0, one.0]);
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    m.op(Op::Label, None, Some(body), &[]);
    if call_in_loop {
        m.op(Op::FunctionCall, Some(f32_), Some(r1), &[outer.0, r0.0]);
    }
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    m.finish()
}

/// `(function id, control)` of every `OpFunction`, in order.
fn controls(spirv: &[u8]) -> Vec<(u32, u32)> {
    parse(spirv).unwrap().iter().filter(|i| i.op == Op::Function as u32).map(|i| (i.operands()[1], i.operands()[2])).collect()
}

#[test]
fn a_call_in_a_loop_gets_inline_copies_of_the_helpers_it_reaches() {
    let spirv = module(true);
    assert_eq!(validate(&spirv), None);
    let (out, report) = run(&spirv).expect("a call sits in the loop");
    assert_eq!(validate(&out), None, "the rewritten module is valid");
    assert_eq!((report.redirected, report.copies), (1, 2));
    let fns = controls(&out);
    // inner, outer, main, then the copies of inner and outer.
    assert_eq!(fns.len(), 5);
    assert_eq!(fns[0].1, function_control::DONT_INLINE, "the original stays");
    assert_eq!(fns[3].1, function_control::INLINE);
    assert_eq!(fns[4].1, function_control::INLINE);
    let all = parse(&out).unwrap();
    let calls: Vec<(u32, u32)> =
        all.iter().filter(|i| i.op == Op::FunctionCall as u32).map(|i| (i.operands()[1], i.operands()[2])).collect();
    // the original outer calls inner; main calls outer outside the loop (the original), then in the loop (the copy of
    // outer), the original outer's call to inner, the copy of outer's call to the copy of inner.
    let (inner, outer, copy_inner, copy_outer) = (fns[0].0, fns[1].0, fns[3].0, fns[4].0);
    assert_eq!(calls.iter().map(|c| c.1).collect::<Vec<_>>(), vec![inner, outer, copy_outer, copy_inner]);
    // The copy's add is still not contracted, and the copy has the original's name.
    let decorated: Vec<u32> =
        all.iter().filter(|i| i.op == Op::Decorate as u32).map(|i| i.operands()[0]).collect();
    assert_eq!(decorated.len(), 2, "a NoContraction for the copy's add too");
    assert_ne!(decorated[0], decorated[1]);
    let names = all.iter().filter(|i| i.op == Op::Name as u32).count();
    assert_eq!(names, 2);
}

#[test]
fn a_module_with_no_call_in_a_loop_is_left_alone() {
    let spirv = module(false);
    assert!(run(&spirv).is_none());
}

#[test]
fn an_inline_helper_is_not_copied() {
    let mut spirv = module(true);
    // Make both helpers `Inline` in place: nothing outlined is left to copy.
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if words[at] & 0xffff == Op::Function as u32 && words[at + 3] == function_control::DONT_INLINE {
            spirv[(at + 3) * 4..(at + 4) * 4].copy_from_slice(&function_control::INLINE.to_le_bytes());
        }
        at += n;
    }
    assert!(run(&spirv).is_none());
}

#[test]
fn inline_expand_replaces_nested_inline_loop_calls_and_prunes_dead_helpers() {
    let spirv = module(true);
    let (copied, _) = run(&spirv).expect("loop copies");
    let (expanded, count) = super::inline_expand::run(&copied).expect("expands inline calls in loop");
    assert_eq!(count, 2, "both copy_outer and nested copy_inner expanded");
    assert_eq!(validate(&expanded), None, "expanded module validates");
    let fns = controls(&expanded);
    // Only inner, outer (still called outside the loop), and main remain.
    assert_eq!(fns.len(), 3);
    let all = parse(&expanded).unwrap();
    let calls_in_main = all
        .iter()
        .skip_while(|i| !(i.op == Op::Function as u32 && i.operands()[1] == fns[2].0))
        .filter(|i| i.op == Op::FunctionCall as u32)
        .count();
    assert_eq!(calls_in_main, 1, "only the pre-loop call stays in main");
}

#[test]
fn inline_expand_handles_branching_helper_and_local_var_in_loop() {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, f32_, ptr_fn, fn_main, fn_helper, yes, one, two) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeFloat, None, Some(f32_), &[32]);
    m.op(Op::TypePointer, None, Some(ptr_fn), &[StorageClass::Function as u32, f32_.0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[f32_.0, boolean.0, f32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(f32_), Some(one), &[0x3f80_0000]);
    m.op(Op::Constant, Some(f32_), Some(two), &[0x4000_0000]);

    // Multi-block Inline helper with a local Function variable + branch + OpPhi.
    let helper = m.id();
    m.op(Op::Function, Some(f32_), Some(helper), &[function_control::INLINE, fn_helper.0]);
    let (cond, arg) = (m.id(), m.id());
    m.op(Op::FunctionParameter, Some(boolean), Some(cond), &[]);
    m.op(Op::FunctionParameter, Some(f32_), Some(arg), &[]);
    let (h_entry, h_then, h_merge) = (m.id(), m.id(), m.id());
    let (h_var, h_add, h_phi, h_loaded) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(h_entry), &[]);
    m.op_in_function(Op::Variable, Some(ptr_fn), Some(h_var), &[StorageClass::Function as u32]);
    m.op(Op::Store, None, None, &[h_var.0, one.0]);
    m.op(Op::SelectionMerge, None, None, &[h_merge.0, 0]);
    m.op(Op::BranchConditional, None, None, &[cond.0, h_then.0, h_merge.0]);
    m.op(Op::Label, None, Some(h_then), &[]);
    m.op(Op::FAdd, Some(f32_), Some(h_add), &[arg.0, two.0]);
    m.op(Op::Store, None, None, &[h_var.0, h_add.0]);
    m.op(Op::Branch, None, None, &[h_merge.0]);
    m.op(Op::Label, None, Some(h_merge), &[]);
    m.op(Op::Phi, Some(f32_), Some(h_phi), &[two.0, h_then.0, one.0, h_entry.0]);
    m.op(Op::Load, Some(f32_), Some(h_loaded), &[h_var.0]);
    let h_sum = m.id();
    m.op(Op::FAdd, Some(f32_), Some(h_sum), &[h_phi.0, h_loaded.0]);
    m.op(Op::ReturnValue, None, None, &[h_sum.0]);
    m.op(Op::FunctionEnd, None, None, &[]);

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, body, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id());
    let (acc_phi, r1, next_phi) = (m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::Phi, Some(f32_), Some(acc_phi), &[one.0, entry.0, r1.0, cont.0]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    m.op(Op::Label, None, Some(body), &[]);
    m.op(Op::FunctionCall, Some(f32_), Some(r1), &[helper.0, yes.0, acc_phi.0]);
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Phi, Some(f32_), Some(next_phi), &[r1.0, cont.0]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let spirv = m.finish();

    assert_eq!(validate(&spirv), None);
    let (expanded, count) = super::inline_expand::run(&spirv).expect("expands loop-header call");
    assert_eq!(count, 1);
    assert_eq!(validate(&expanded), None, "expanded multi-block loop-header module validates");
    let fns = controls(&expanded);
    assert_eq!(fns.len(), 1, "dead Inline helper pruned");
    let calls = parse(&expanded).unwrap().iter().filter(|i| i.op == Op::FunctionCall as u32).count();
    assert_eq!(calls, 0);
}
