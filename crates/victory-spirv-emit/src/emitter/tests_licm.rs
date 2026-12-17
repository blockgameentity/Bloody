//! `licm::run` on a hand-built loop: a table call whose argument is a load of a
//! variable nobody stores in the loop moves to the preheader; one whose
//! variable is stored in the loop stays.

use victory_spirv::enums::{StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::gvn::Roles;
use super::licm::run;
use super::tests::validate;

/// entry (var, store, branch) -> header (loop) -> body (load var, call) -> cont -> header | merge.
fn module(store_in_loop: bool) -> (Vec<u8>, u32) {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, boolean, u32_, ptr_fn, fn_main, fn_helper, yes, seven) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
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
    let (entry, header, body, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id());
    let var = m.id();
    m.op(Op::Label, None, Some(entry), &[]);
    m.op_in_function(Op::Variable, Some(ptr_fn), Some(var), &[StorageClass::Function as u32]);
    m.op(Op::Store, None, None, &[var.0, seven.0]);
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    m.op(Op::Label, None, Some(body), &[]);
    let (loaded, r) = (m.id(), m.id());
    m.op(Op::Load, Some(u32_), Some(loaded), &[var.0]);
    m.op(Op::FunctionCall, Some(u32_), Some(r), &[helper.0, loaded.0]);
    if store_in_loop {
        m.op(Op::Store, None, None, &[var.0, r.0]);
    }
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), helper.0)
}

/// Whether the call precedes the loop header's `OpLoopMerge` in the output.
fn call_before_loop(spirv: &[u8]) -> bool {
    let ops = parse(spirv).expect("parses");
    let call = ops.iter().position(|i| i.op == Op::FunctionCall as u32 && i.operands()[2] != 0).expect("call");
    let merge = ops.iter().position(|i| i.op == Op::LoopMerge as u32).expect("loop");
    // The helper's own definition has no call; the only call is main's.
    call < merge
}

#[test]
fn an_invariant_call_and_its_load_move_to_the_preheader() {
    let (spirv, helper) = module(false);
    assert_eq!(validate(&spirv), None);
    assert!(!call_before_loop(&spirv));
    let out = run(spirv, &Roles { table: vec![helper], ..Roles::default() });
    assert_eq!(validate(&out), None, "the hoisted module is valid");
    assert!(call_before_loop(&out));
}

#[test]
fn a_call_fed_by_a_variable_stored_in_the_loop_stays() {
    let (spirv, helper) = module(true);
    let out = run(spirv, &Roles { table: vec![helper], ..Roles::default() });
    assert!(!call_before_loop(&out));
}

/// `module(false)`'s call as an SMEM read (`smem`) or a vector load, with `VICTORY_LICM_SMEM` set or not.
fn hoisted_as_load(smem: bool, switch: bool) -> bool {
    let (spirv, helper) = module(false);
    let call = parse(&spirv).expect("parses").iter().find(|i| i.op == Op::FunctionCall as u32).expect("call").operands()[1];
    let roles = Roles { loads: vec![helper], smem: if smem { vec![(call, call + 1)] } else { Vec::new() }, ..Roles::default() };
    // SAFETY: nextest runs each test in its own process; `licm` only reads the variable.
    unsafe { std::env::set_var("VICTORY_LICM_SMEM", if switch { "1" } else { "0" }) };
    let out = run(spirv, &roles);
    assert_eq!(validate(&out), None, "the module stays valid");
    call_before_loop(&out)
}

#[test]
fn an_invariant_smem_read_moves_only_when_asked() {
    assert!(!hoisted_as_load(true, false), "off: an SMEM read stays in the loop");
    assert!(hoisted_as_load(true, true), "on: an invariant SMEM read moves to the preheader");
}

#[test]
fn a_vector_load_never_moves() {
    assert!(!hoisted_as_load(false, true));
}

#[test]
fn the_budget_takes_the_cheapest_reads_first_and_shares_what_they_need() {
    use super::licm_budget::pick;
    let words = |k: usize| [0, 8, 1, 2, 4][k];
    // Read 1 (8 words) alone; read 3 needs read 2; read 4 alone.
    let cands = vec![(1, vec![1]), (3, vec![2, 3]), (4, vec![4])];
    let got = |budget| {
        let mut v: Vec<usize> = pick(cands.clone(), words, budget).into_iter().collect();
        v.sort_unstable();
        v
    };
    assert_eq!(got(3), vec![2, 3], "1 + 2 words fit, then nothing else");
    assert_eq!(got(7), vec![2, 3, 4]);
    assert_eq!(got(15), vec![1, 2, 3, 4]);
    assert_eq!(got(0), Vec::<usize>::new());
}

#[test]
fn smem_budget_defaults_on_and_turns_off_under_zero() {
    use super::licm_budget::{DEFAULT_WORDS, budget};
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_LICM_SMEM") };
    assert_eq!(budget(), Some(DEFAULT_WORDS));
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_LICM_SMEM", "0") };
    assert_eq!(budget(), None);
}
