//! `typed_once::run` on hand-built modules: which `typed_ld` calls it takes, where the decode goes, and that a format read
//! again inside the loop is refused.

use victory_spirv::enums::function_control;
use victory_spirv::module::{Id, Module};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::parse::parse;

use super::gvn::Roles;
use super::tests::validate;
use super::typed_once::{Helpers, run};

/// Where the loads' format code comes from.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Code {
    /// A descriptor read before the loop.
    Before,
    /// The descriptor read again on every trip.
    InLoop,
    /// A phi of the loop: the first descriptor's code, then another one's.
    Phi,
}

struct Built {
    spirv: Vec<u8>,
    roles: Roles,
    read: u32,
    fmt: u32,
    ld: u32,
    once: u32,
}

/// main: `code = read(1)`; [loop {] `sites` times `ld(1, code)` [}].
fn module(code: Code, sites: usize, looped: bool) -> Built {
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::MemoryModel, None, None, &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32]);
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(Op::ExecutionMode, None, None, &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1]);
    let (read, fmt, ld, once) = (m.id(), m.id(), m.id(), m.id());
    // The names must go with a helper that is dropped.
    m.op_string(Op::Name, &[ld.0], "typed_ld");
    m.op_string(Op::Name, &[once.0], "typed_ld_once");
    let (void, boolean, u32_, vec4) = (m.id(), m.id(), m.id(), m.id());
    let (fn_main, fn1, fn1v, fn2v, fn3v) = (m.id(), m.id(), m.id(), m.id(), m.id());
    let (yes, one) = (m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(boolean), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeVector, None, Some(vec4), &[u32_.0, 4]);
    m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(fn1), &[u32_.0, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn1v), &[vec4.0, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn2v), &[vec4.0, u32_.0, u32_.0]);
    m.op(Op::TypeFunction, None, Some(fn3v), &[vec4.0, u32_.0, u32_.0, u32_.0]);
    m.op(Op::ConstantTrue, Some(boolean), Some(yes), &[]);
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);
    for (id, ty, params) in [(read, fn1, 1), (fmt, fn1v, 1), (ld, fn2v, 2), (once, fn3v, 3)] {
        let result = if id == read { u32_ } else { vec4 };
        m.op(Op::Function, Some(result), Some(id), &[function_control::DONT_INLINE, ty.0]);
        let ps: Vec<Id> = (0..params).map(|_| m.id()).collect();
        for &p in &ps {
            m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
        }
        let label = m.id();
        m.op(Op::Label, None, Some(label), &[]);
        let last = ps[ps.len() - 1];
        if id == read {
            m.op(Op::ReturnValue, None, None, &[last.0]);
        } else {
            let v = m.id();
            m.op(Op::CompositeConstruct, Some(vec4), Some(v), &[last.0; 4]);
            m.op(Op::ReturnValue, None, None, &[v.0]);
        }
        m.op(Op::FunctionEnd, None, None, &[]);
    }

    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
    let (entry, header, body, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id());
    let (before, second, inside, phi) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Label, None, Some(entry), &[]);
    m.op(Op::FunctionCall, Some(u32_), Some(before), &[read.0, one.0]);
    m.op(Op::FunctionCall, Some(u32_), Some(second), &[read.0, one.0]);
    if looped {
        m.op(Op::Branch, None, None, &[header.0]);
        m.op(Op::Label, None, Some(header), &[]);
        if code == Code::Phi {
            m.op(Op::Phi, Some(u32_), Some(phi), &[before.0, entry.0, second.0, cont.0]);
        }
        m.op(Op::LoopMerge, None, None, &[merge.0, cont.0, 0]);
        m.op(Op::Branch, None, None, &[body.0]);
        m.op(Op::Label, None, Some(body), &[]);
    }
    let used = match code {
        Code::Before => before,
        Code::Phi => phi,
        Code::InLoop => {
            m.op(Op::FunctionCall, Some(u32_), Some(inside), &[read.0, one.0]);
            inside
        }
    };
    for _ in 0..sites {
        let got = m.id();
        m.op(Op::FunctionCall, Some(vec4), Some(got), &[ld.0, one.0, used.0]);
    }
    if looped {
        m.op(Op::Branch, None, None, &[cont.0]);
        m.op(Op::Label, None, Some(cont), &[]);
        m.op(Op::BranchConditional, None, None, &[yes.0, header.0, merge.0]);
        m.op(Op::Label, None, Some(merge), &[]);
    }
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let typed_once = Helpers { fmt: Some(fmt.0), loads: vec![(ld.0, once.0, 1)] };
    let roles = Roles { format_word: vec![read.0], typed_once, ..Roles::default() };
    Built { spirv: m.finish(), roles, read: read.0, fmt: fmt.0, ld: ld.0, once: once.0 }
}

/// Instruction indices of the calls of `f`.
fn calls(spirv: &[u8], f: u32) -> Vec<usize> {
    let all = parse(spirv).unwrap();
    (0..all.len()).filter(|&i| all[i].op == Op::FunctionCall as u32 && all[i].operands()[2] == f).collect()
}

fn defined(spirv: &[u8], f: u32) -> bool {
    parse(spirv).unwrap().iter().any(|i| i.op == Op::Function as u32 && i.operands()[1] == f)
}

#[test]
fn a_descriptor_read_before_the_loop_is_decoded_once_before_it() {
    let b = module(Code::Before, 3, true);
    assert_eq!(validate(&b.spirv), None);
    let (out, taken) = run(&b.spirv, &b.roles).unwrap();
    assert_eq!(validate(&out), None);
    assert_eq!(taken, 1);
    let decode = calls(&out, b.fmt);
    let merge = parse(&out).unwrap().iter().position(|i| i.op == Op::LoopMerge as u32).unwrap();
    assert_eq!(decode.len(), 1);
    assert!(decode[0] < merge, "the decode is inside the loop");
    assert_eq!(decode[0], calls(&out, b.read)[0] + 1, "right after the read of its own descriptor");
    assert_eq!((calls(&out, b.once).len(), calls(&out, b.ld).len()), (3, 0));
    assert!(!defined(&out, b.ld), "the helper nothing calls is gone");
}

#[test]
fn a_descriptor_that_changes_inside_the_loop_is_refused() {
    for code in [Code::InLoop, Code::Phi] {
        let b = module(code, 3, true);
        assert_eq!(validate(&b.spirv), None, "{code:?}");
        let (out, taken) = run(&b.spirv, &b.roles).unwrap();
        assert_eq!(validate(&out), None, "{code:?}");
        assert_eq!(taken, 0, "{code:?}");
        assert_eq!(calls(&out, b.ld), {
            // Only the two unused helpers in front of the entry function went.
            let gone = parse(&b.spirv).unwrap().len() - parse(&out).unwrap().len();
            calls(&b.spirv, b.ld).into_iter().map(|i| i - gone).collect::<Vec<_>>()
        });
        assert!(!defined(&out, b.fmt) && !defined(&out, b.once), "{code:?}: unused helpers stay");
    }
}

#[test]
fn outside_loops_only_a_shared_decode_is_worth_it() {
    for (sites, want) in [(1, 0), (2, 1)] {
        let b = module(Code::Before, sites, false);
        let (out, taken) = run(&b.spirv, &b.roles).unwrap();
        assert_eq!(validate(&out), None);
        assert_eq!(taken, want, "{sites} loads");
        assert_eq!(calls(&out, b.once).len(), if want == 1 { sites } else { 0 });
    }
}
