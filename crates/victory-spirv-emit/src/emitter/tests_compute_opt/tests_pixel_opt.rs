//! `VICTORY_COMPUTE_OPT=pixel`: repeated table resolves of a pixel program go, no path gains one, and no
//! user-memory load is reused across a store.

use super::*;

struct PixelGuard;

impl Drop for PixelGuard {
    fn drop(&mut self) {
        compute_opt::force_pixel(None);
    }
}

/// `spirv` after the late step of `stage`, with the pixel mode `on`.
fn late(on: bool, stage: Stage, spirv: &[u8], roles: &Roles) -> Vec<u8> {
    compute_opt::force(Some(false));
    let _force = ForceGuard;
    compute_opt::force_pixel(Some(on));
    let _pixel = PixelGuard;
    let mut out = spirv.to_vec();
    compute_opt::apply_calls(stage, &mut out, roles);
    assert_eq!(validate(&out), None, "output valid");
    out
}

fn calls_to(spirv: &[u8], f: u32) -> usize {
    parse(spirv)
        .expect("parses")
        .iter()
        .filter(|i| i.op == Op::FunctionCall as u32 && i.operands()[2] == f)
        .count()
}

/// What a fixture's body is built from: two helpers `u32 -> u32` (`tbl` a table resolve, `ld` a guarded
/// load), a private variable, a storage buffer's first word and two constants.
struct Fx {
    u32_: Id,
    bool_: Id,
    tbl: Id,
    ld: Id,
    private: Id,
    buffer: Id,
    ptr_word: Id,
    zero: Id,
    one: Id,
}

/// A fragment module; `build` writes the body after the entry label, its last terminator included.
fn pixel_module(build: impl FnOnce(&mut Module, &Fx)) -> (Vec<u8>, Fx) {
    let (mut m, main) = base_module(ExecutionModel::Fragment);
    let (void, bool_, u32_, f_main, f_helper) = (m.id(), m.id(), m.id(), m.id(), m.id());
    m.op(Op::TypeVoid, None, Some(void), &[]);
    m.op(Op::TypeBool, None, Some(bool_), &[]);
    m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
    m.op(Op::TypeFunction, None, Some(f_main), &[void.0]);
    m.op(Op::TypeFunction, None, Some(f_helper), &[u32_.0, u32_.0]);
    let (block, ptr_private, ptr_block, ptr_word) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Decorate, None, None, &[block.0, Decoration::Block as u32]);
    m.op(Op::MemberDecorate, None, None, &[block.0, 0, Decoration::Offset as u32, 0]);
    m.op(Op::TypeStruct, None, Some(block), &[u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_private), &[StorageClass::Private as u32, u32_.0]);
    m.op(Op::TypePointer, None, Some(ptr_block), &[StorageClass::StorageBuffer as u32, block.0]);
    m.op(Op::TypePointer, None, Some(ptr_word), &[StorageClass::StorageBuffer as u32, u32_.0]);
    let (zero, one, private, buffer) = (m.id(), m.id(), m.id(), m.id());
    m.op(Op::Constant, Some(u32_), Some(zero), &[0]);
    m.op(Op::Constant, Some(u32_), Some(one), &[1]);
    m.op(Op::Variable, Some(ptr_private), Some(private), &[StorageClass::Private as u32]);
    m.op(Op::Decorate, None, None, &[buffer.0, Decoration::DescriptorSet as u32, 0]);
    m.op(Op::Decorate, None, None, &[buffer.0, Decoration::Binding as u32, 0]);
    m.op(Op::Variable, Some(ptr_block), Some(buffer), &[StorageClass::StorageBuffer as u32]);
    let (tbl, ld) = (m.id(), m.id());
    for helper in [tbl, ld] {
        let (p, l) = (m.id(), m.id());
        m.op(Op::Function, Some(u32_), Some(helper), &[function_control::DONT_INLINE, f_helper.0]);
        m.op(Op::FunctionParameter, Some(u32_), Some(p), &[]);
        m.op(Op::Label, None, Some(l), &[]);
        m.op(Op::ReturnValue, None, None, &[p.0]);
        m.op(Op::FunctionEnd, None, None, &[]);
    }
    m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, f_main.0]);
    let entry = m.id();
    m.op(Op::Label, None, Some(entry), &[]);
    let fx = Fx { u32_, bool_, tbl, ld, private, buffer, ptr_word, zero, one };
    build(&mut m, &fx);
    m.op(Op::FunctionEnd, None, None, &[]);
    let spirv = m.finish();
    assert_eq!(validate(&spirv), None, "fixture valid");
    (spirv, fx)
}

/// A call of `f` whose result is stored to the private variable.
fn call_and_keep(m: &mut Module, x: &Fx, f: Id, arg: Id) {
    let r = m.id();
    m.op(Op::FunctionCall, Some(x.u32_), Some(r), &[f.0, arg.0]);
    m.op(Op::Store, None, None, &[x.private.0, r.0]);
}

/// Both arms resolve one view through arguments built twice: one call is left, in a pixel module only, and
/// only with the switch on.
#[test]
fn a_resolve_every_path_makes_is_made_once() {
    let (spirv, x) = pixel_module(|m, x| {
        let (v, a, b, cond) = (m.id(), m.id(), m.id(), m.id());
        let (then_l, else_l, join) = (m.id(), m.id(), m.id());
        m.op(Op::Load, Some(x.u32_), Some(v), &[x.private.0]);
        m.op(Op::IAdd, Some(x.u32_), Some(a), &[v.0, x.one.0]);
        m.op(Op::IAdd, Some(x.u32_), Some(b), &[v.0, x.one.0]);
        m.op(Op::INotEqual, Some(x.bool_), Some(cond), &[v.0, x.zero.0]);
        m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
        m.op(Op::BranchConditional, None, None, &[cond.0, then_l.0, else_l.0]);
        for (arm, arg) in [(then_l, a), (else_l, b)] {
            m.op(Op::Label, None, Some(arm), &[]);
            call_and_keep(m, x, x.tbl, arg);
            m.op(Op::Branch, None, None, &[join.0]);
        }
        m.op(Op::Label, None, Some(join), &[]);
        call_and_keep(m, x, x.tbl, a);
        m.op(Op::Return, None, None, &[]);
    });
    let roles = Roles { table: vec![x.tbl.0], ..Roles::default() };
    assert_eq!(calls_to(&spirv, x.tbl.0), 3);
    assert_eq!(calls_to(&late(true, Stage::Pixel, &spirv, &roles), x.tbl.0), 1);
    assert_eq!(late(false, Stage::Pixel, &spirv, &roles), spirv, "off by default");
    for stage in [Stage::Compute, Stage::Mesh, Stage::Vertex] {
        assert_eq!(late(true, stage, &spirv, &roles), spirv, "{stage:?}");
    }
}

/// A resolve some path does not make stays in its arms, although the roles name the helper as speculable and
/// there are enough sites for the hoist compute and mesh modules get.
#[test]
fn a_resolve_is_never_moved_onto_a_path_without_it() {
    for ((spirv, tbl), sites) in [(switch_resolves([true, true, false]), 2), (ladder_resolves(9), 9)] {
        let roles = Roles { table: vec![tbl], speculable: vec![tbl], ..Roles::default() };
        assert_eq!(calls_to(&late(true, Stage::Pixel, &spirv, &roles), tbl), sites);
    }
    // The third arm discards the pixel: an exit without the call.
    let (spirv, x) = pixel_module(|m, x| {
        let (v, join) = (m.id(), m.id());
        let arms = [m.id(), m.id(), m.id()];
        m.op(Op::Load, Some(x.u32_), Some(v), &[x.private.0]);
        m.op(Op::SelectionMerge, None, None, &[join.0, 0]);
        m.op(Op::Switch, None, None, &[v.0, arms[2].0, 0, arms[0].0, 1, arms[1].0]);
        for arm in &arms[..2] {
            m.op(Op::Label, None, Some(*arm), &[]);
            call_and_keep(m, x, x.tbl, x.one);
            m.op(Op::Branch, None, None, &[join.0]);
        }
        m.op(Op::Label, None, Some(arms[2]), &[]);
        m.op(Op::Kill, None, None, &[]);
        m.op(Op::Label, None, Some(join), &[]);
        m.op(Op::Return, None, None, &[]);
    });
    let roles = Roles { table: vec![x.tbl.0], speculable: vec![x.tbl.0], ..Roles::default() };
    assert_eq!(calls_to(&late(true, Stage::Pixel, &spirv, &roles), x.tbl.0), 2);
}

/// A call every path makes still moves up only a few dominator levels.
#[test]
fn a_resolve_is_not_moved_far() {
    for (levels, left) in [(3, 1), (12, 2)] {
        let (spirv, tbl) = deep_arms(levels);
        let roles = Roles { table: vec![tbl], ..Roles::default() };
        assert_eq!(calls_to(&late(true, Stage::Pixel, &spirv, &roles), tbl), left, "{levels} levels");
    }
}

/// Reads before and after a buffer store both stay, guarded or plain, SMEM or not; the table resolve around
/// the same store is made once.
#[test]
fn a_load_is_not_reused_across_a_store() {
    let (spirv, x) = pixel_module(|m, x| {
        let word = m.id();
        m.op(Op::AccessChain, Some(x.ptr_word), Some(word), &[x.buffer.0, x.zero.0]);
        for _ in 0..2 {
            let v = m.id();
            m.op(Op::Load, Some(x.u32_), Some(v), &[word.0]);
            m.op(Op::Store, None, None, &[x.private.0, v.0]);
            call_and_keep(m, x, x.ld, x.one);
            call_and_keep(m, x, x.tbl, x.one);
            m.op(Op::Store, None, None, &[word.0, x.one.0]);
        }
        m.op(Op::Return, None, None, &[]);
    });
    let roles = Roles {
        table: vec![x.tbl.0],
        loads: vec![x.ld.0],
        smem: vec![(0, u32::MAX)],
        ..Roles::default()
    };
    // The control: with the full roles `gvn` reuses an SMEM read across the store.
    assert_eq!(calls_to(&super::super::gvn::run(spirv.clone(), &roles), x.ld.0), 1);
    let out = late(true, Stage::Pixel, &spirv, &roles);
    assert_eq!(calls_to(&out, x.tbl.0), 1);
    assert_eq!(calls_to(&out, x.ld.0), 2);
    assert_eq!(count_op(&out, Op::Load), 2);
    assert_eq!(count_op(&out, Op::Store), count_op(&spirv, Op::Store));
}

/// `=pixel` and `=1` are separate modes of one keyed variable.
#[test]
fn the_pixel_mode_is_its_own_value() {
    let read = |v: Option<&str>| {
        // SAFETY: nextest runs each test in its own process.
        match v {
            Some(v) => unsafe { std::env::set_var("VICTORY_COMPUTE_OPT", v) },
            None => unsafe { std::env::remove_var("VICTORY_COMPUTE_OPT") },
        }
        (compute_opt::enabled(), compute_opt::pixel_enabled())
    };
    assert_eq!(read(Some("pixel")), (false, true));
    assert_eq!(read(Some("1")), (true, false));
    assert_eq!(read(Some("0")), (false, false));
    assert_eq!(read(None), (false, false));
}
