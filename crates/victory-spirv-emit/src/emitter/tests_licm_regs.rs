//! `VICTORY_LICM_REGS`: the hoist stops where the loop's estimated live-in dwords reach the cap.

use victory_spirv::enums::{StorageClass, function_control};
use victory_spirv::module::Module;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::gvn::Roles;
use super::licm::run;
use super::tests::validate;

/// entry (four vars) -> header (loop) -> body (three calls of loaded vars, summed, stored) -> cont -> header | merge.
pub(super) fn module() -> (Vec<u8>, u32) {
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
    let (a, b, c, out) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    for v in [a, b, c, out] {
        m.op_in_function(Op::Variable, Some(ptr_fn), Some(v), &[StorageClass::Function as u32]);
    }
    for v in [a, b, c, out] {
        m.op(Op::Store, None, None, &[v.0, seven.0]);
    }
    m.op(Op::Branch, None, None, &[header.0]);
    m.op(Op::Label, None, Some(header), &[]);
    m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
    m.op(Op::Branch, None, None, &[body.0]);
    m.op(Op::Label, None, Some(body), &[]);
    let mut sum: Option<victory_spirv::Id> = None;
    for v in [a, b, c] {
        let (loaded, r) = (m.id(), m.id());
        m.op(Op::Load, Some(u32_), Some(loaded), &[v.0]);
        m.op(Op::FunctionCall, Some(u32_), Some(r), &[helper.0, loaded.0]);
        sum = Some(match sum {
            None => r,
            Some(s) => {
                let t = m.id();
                m.op(Op::IAdd, Some(u32_), Some(t), &[s.0, r.0]);
                t
            }
        });
    }
    m.op(Op::Store, None, None, &[out.0, sum.expect("three calls").0]);
    m.op(Op::Branch, None, None, &[cont.0]);
    m.op(Op::Label, None, Some(cont), &[]);
    m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
    m.op(Op::Label, None, Some(merge), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    (m.finish(), helper.0)
}

/// How many of main's calls sit before the loop header after the pass under `VICTORY_LICM_REGS=cap`.
fn hoisted(cap: &str) -> usize {
    let (spirv, helper) = module();
    // SAFETY: nextest runs each test in its own process; `licm` only reads the variable.
    unsafe { std::env::set_var("VICTORY_LICM_REGS", cap) };
    let out = run(spirv, &Roles { table: vec![helper], ..Roles::default() });
    assert_eq!(validate(&out), None, "the module stays valid");
    let ops = parse(&out).expect("parses");
    let merge = ops.iter().position(|i| i.op == Op::LoopMerge as u32).expect("loop");
    // The helper's own definition holds no call; every call before the loop is main's.
    ops[..merge].iter().filter(|i| i.op == Op::FunctionCall as u32).count()
}

#[test]
fn the_cap_stops_the_hoist_at_the_dwords_it_allows() {
    assert_eq!(hoisted("off"), 3, "no cap: all three results leave the loop");
    assert_eq!(hoisted("96"), 3, "three dwords fit under the default");
    assert_eq!(hoisted("2"), 2, "two dwords of room: two calls move");
    assert_eq!(hoisted("0"), 0, "no room: every resolve stays in the loop");
}

/// [`hoisted`] under `VICTORY_LICM_VARS=vars`.
fn hoisted_with_vars(cap: &str, vars: &str) -> usize {
    // SAFETY: as in `hoisted`.
    unsafe { std::env::set_var("VICTORY_LICM_VARS", vars) };
    hoisted(cap)
}

#[test]
fn the_cap_counts_the_register_file_variables_live_into_the_loop() {
    // The loop reads three variables set before it: three dwords of register-file state stay live.
    assert_eq!(hoisted_with_vars("3", "0"), 3, "off: the cap sees no variable, three dwords of room");
    assert_eq!(hoisted_with_vars("3", "1"), 0, "on: the state alone reaches the cap, nothing may join it");
    assert_eq!(hoisted_with_vars("5", "1"), 3, "on: a hoist that replaces a variable read costs the state nothing");
}

#[test]
fn auto_takes_the_variable_aware_cap_only_where_the_loop_runs_no_more_calls() {
    // The variable-aware cap of 3 keeps all three calls in the loop (`=1` above): auto refuses it.
    assert_eq!(hoisted_with_vars("3", "auto"), 3, "auto: the loop would run three calls more, plain stays");
    assert_eq!(hoisted_with_vars("3", ""), 3, "unset or empty is auto");
    assert_eq!(hoisted_with_vars("3", "1"), 0, "1 is always");
    assert_eq!(hoisted_with_vars("3", "0"), 3, "0 is off");
    assert_eq!(hoisted_with_vars("off", "auto"), 3, "no cap: one build");
}

#[test]
fn a_loop_past_the_peak_limit_takes_a_small_hoist_or_none() {
    // Three one-dword results; the loop's body keeps a few dwords live at its worst instruction.
    assert_eq!(hoisted("96,peak:1/0"), 0, "past the limit and no spare: nothing joins it");
    assert_eq!(hoisted("96,peak:1/2"), 0, "three dwords do not fit in a spare of two: none of them");
    assert_eq!(hoisted("96,peak:1/3"), 3, "a hoist that fits in the spare moves whole");
    assert_eq!(hoisted("96,peak:100/0"), 3, "far under the limit: the cap alone decides");
    assert_eq!(hoisted("96,peak:off"), 3, "no limit");
    assert_eq!(hoisted("peak:1/0"), 0, "the limit alone keeps the default cap");
    assert_eq!(hoisted("off,peak:1/0"), 3, "no cap: no limit either");
}

#[test]
fn the_mode_names() {
    use super::licm_vars::{Mode, parse};
    assert_eq!(parse(None), Mode::Auto);
    assert_eq!(parse(Some("auto")), Mode::Auto);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("1")), Mode::On);
}
