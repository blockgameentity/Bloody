//! `dead_calls::run` on small hand-built modules: a call of a pure helper whose result
//! nothing reads goes, with the pure chain that fed it; a call of a helper that writes
//! memory stays, read or not; a read call stays.

use victory_spirv::enums::function_control;
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::dead_calls::run_counted;
use super::tests::validate;

/// Which helper a call in `main` goes to.
#[derive(Clone, Copy)]
enum Callee {
    /// Arithmetic only.
    Pure,
    /// Stores into a `Workgroup` variable.
    Writes,
    /// Calls `Pure`.
    Nested,
}

/// `main` makes `calls` (callee, result read?) in order; a read result is stored into the
/// workgroup variable. Each call's argument is `seven + k` (a pure chain of its own).
fn module(calls: &[(Callee, bool)]) -> Vec<u8> {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    let shared = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (void, u32_, fn_main, fn_helper, wg_ptr) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn_helper), &[u32_.0, u32_.0]);
    m.op(Op::TypePointer, None, Some(wg_ptr), &[4, u32_.0]); // Workgroup
    let seven = m.id();
    m.op(Op::Constant, Some(u32_), Some(seven), &[7]);
    m.op(Op::Variable, Some(wg_ptr), Some(shared), &[4]);

    let helper = |m: &mut Module, body: &dyn Fn(&mut Module, victory_spirv::Id) -> victory_spirv::Id| {
        let f = m.id();
        m.op(Op::Function, Some(u32_), Some(f), &[function_control::DONT_INLINE, fn_helper.0]);
        let p = m.id();
        m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
        let label = m.id();
        m.op(Op::Label, None, Some(label), &[]);
        let out = body(m, p);
        m.op(Op::ReturnValue, None, None, &[out.0]);
        m.op(Op::FunctionEnd, None, None, &[]);
        f
    };
    let pure = helper(&mut m, &|m, p| {
        let sum = m.id();
        m.op(Op::IMul, Some(u32_), Some(sum), &[p.0, p.0]);
        sum
    });
    let writes = helper(&mut m, &|m, p| {
        m.op(Op::Store, None, None, &[shared.0, p.0]);
        p
    });
    let nested = helper(&mut m, &|m, p| {
        let r = m.id();
        m.op(Op::FunctionCall, Some(u32_), Some(r), &[pure.0, p.0]);
        r
    });

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let entry = m.id();
    m.op(Op::Label, None, Some(entry), &[]);
    for (k, &(callee, read)) in calls.iter().enumerate() {
        let (k_id, arg, r) = (m.id(), m.id(), m.id());
        m.op(Op::Constant, Some(u32_), Some(k_id), &[k as u32]);
        m.op(Op::IAdd, Some(u32_), Some(arg), &[seven.0, k_id.0]);
        let f = match callee {
            Callee::Pure => pure,
            Callee::Writes => writes,
            Callee::Nested => nested,
        };
        m.op(Op::FunctionCall, Some(u32_), Some(r), &[f.0, arg.0]);
        if read {
            m.op(Op::Store, None, None, &[shared.0, r.0]);
        }
    }
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    m.finish()
}

/// (calls in `main`, `OpIAdd`s in `main`) after the pass.
fn after(calls: &[(Callee, bool)]) -> (usize, usize) {
    let spirv = module(calls);
    assert_eq!(validate(&spirv), None, "the fixture is valid");
    let (out, _) = run_counted(spirv);
    assert_eq!(validate(&out), None, "the pass keeps the module valid");
    let ops = parse(&out).expect("parses");
    let start = ops.iter().rposition(|i| i.op == Op::Function as u32).expect("main is last");
    let n = |op: Op| ops[start..].iter().filter(|i| i.op == op as u32).count();
    (n(Op::FunctionCall), n(Op::IAdd))
}

#[test]
fn an_unread_pure_call_goes_with_its_argument() {
    assert_eq!(after(&[(Callee::Pure, false)]), (0, 0));
    assert_eq!(after(&[(Callee::Nested, false)]), (0, 0), "a helper calling a pure helper is pure");
}

#[test]
fn a_read_call_stays() {
    assert_eq!(after(&[(Callee::Pure, true)]), (1, 1));
}

#[test]
fn a_call_that_writes_memory_stays_unread() {
    assert_eq!(after(&[(Callee::Writes, false)]), (1, 1));
    assert_eq!(after(&[(Callee::Writes, false), (Callee::Pure, false), (Callee::Pure, true)]), (2, 2));
}

#[test]
fn the_switch_turns_the_pass_off() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_DEAD_CALLS", "0") };
    assert!(!super::dead_calls::enabled());
    unsafe { std::env::remove_var("VICTORY_DEAD_CALLS") };
    assert!(super::dead_calls::enabled());
}
