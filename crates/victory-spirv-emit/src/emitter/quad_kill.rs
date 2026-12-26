//! Alpha-killed pixels that run on for their quad (`VICTORY_QUAD_KILL`, keyed, off by default).
//!
//! The console leaves a pixel program after an alpha test only when no lane of the wave is live;
//! until then a killed pixel runs on beside its live neighbours, whose implicit derivatives, texture
//! levels and quad reads need it. Taken per lane the branch ended it at once (`OpKill`), and the
//! neighbours at a cutout's edge read an undefined quad. With the switch the branch is the quad's:
//!
//! * `=1`: where a quad's four lanes are together, they vote (`OpGroupNonUniformQuadSwap` twice, a
//!   helper votes "dead") and leave when none is live; where they may be apart (a kill inside an arm
//!   some of them skipped) every lane goes on;
//! * `=all`: every lane goes on to the export at every kill.
//!
//! A killed pixel stays an ordinary invocation, not a demoted one: the program's own EXEC masks keep
//! its stores and atomics silent (proved per program, [`quad_live::plan`]) and it ends at the
//! valid-mask export by the `OpKill` that stood there before, so early tests, `discard`, the depth
//! export and the interlock's section are what they were. No device feature is needed beyond quad
//! operations in the fragment stage (Vulkan 1.1 subgroups), and `=all` not even those.
//!
//! The quad vote and the "together" rule follow vodka (skuza-oss/vodka, GPL-3.0, a fork of larp:
//! `larp-shader/src/emit/lower.rs`, `quad_live`, `quad_blocks`).

use victory_shader::ir::{Program, Value};
use victory_shader::native::{HwStage, NativeProgram};
use victory_shader::structure::quad_live::{self, Exit, Mode, Plan, Refusal};
use victory_shader::structure::{self, Atom, Bool, LaneExit, Structured};
use victory_spirv::builder::Builder;
use victory_spirv::enums::BuiltIn;
use victory_spirv::module::Id;
use victory_spirv::ops::Capability;

use super::{Emitter, cfg_graph};
use crate::interface::{Interface, Row};
use crate::module::{Module, Stage};

/// Why a pixel program is as it was with the switch on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kept {
    /// No kill whose live mask an `s_wqm` widens.
    NoKill,
    Refused(Refusal),
    /// The lane conditions with the quads going on do not build.
    Conditions,
    /// A store, atomic or valid-mask export would run under a condition with no lane value.
    Unguarded(usize),
}

/// `st` with the program's kills taken by the quad, or `st` itself (switch off, not a pixel program,
/// no such kill, no proof).
pub(crate) fn structured(program: &NativeProgram, p: &Program, st: Structured) -> Structured {
    let mode = quad_live::mode();
    if mode == Mode::Off || program.stage != HwStage::Ps {
        return st;
    }
    match with_quads(p, &st, mode) {
        Ok(quads) => quads,
        Err(why) => {
            if why != Kept::NoKill {
                tracing::debug!("quad kill: kept per lane: {why:?}");
            }
            st
        }
    }
}

/// [`structured`] with the reason.
pub fn with_quads(p: &Program, st: &Structured, mode: Mode) -> Result<Structured, Kept> {
    let first = if mode == Mode::GoOn { Exit::GoOn } else { Exit::Ask };
    let plan = quad_live::plan(p, |_| first).map_err(Kept::Refused)?.ok_or(Kept::NoKill)?;
    let (enter, wave) = (super::wave_branches::entered(p, st), super::wave_branches::wave_tests(p, st));
    let build = |plan: Plan| {
        structure::structure_kills(p, enter.clone(), wave.clone(), plan).map_err(|_| Kept::Conditions)
    };
    let mut out = build(plan)?;
    // A kill made "go on" keeps more lanes together, never fewer, so one more pass settles it.
    let apart = apart(&out);
    if out.quad.kills.iter().any(|(&b, k)| k.exit == Exit::Ask && apart[b]) {
        let mut plan = out.quad.clone();
        plan.kills.iter_mut().filter(|(b, _)| apart[**b]).for_each(|(_, k)| k.exit = Exit::GoOn);
        out = build(plan)?;
    }
    // An exit no lane takes is no edge: left in, it hides where the lanes of an arm meet again, and
    // the block after the arm would run for each side by itself, its quads apart.
    for &b in out.quad.kills.keys() {
        out.exits[b] = match out.exits[b] {
            LaneExit::Branch { when: Bool::TRUE, taken, .. } => LaneExit::Jump(taken),
            LaneExit::Branch { when: Bool::FALSE, not_taken, .. } => LaneExit::Jump(not_taken),
            other => other,
        };
    }
    for (b, block) in p.blocks.iter().enumerate() {
        for (inst, guard) in block.insts.iter().zip(&out.guards[b]) {
            let blind = |g: &Bool| out.bools.support(*g).iter().any(|a| matches!(a, Atom::Quad(_)));
            if quad_live::has_effect(inst) && guard.as_ref().is_some_and(blind) {
                return Err(Kept::Unguarded(inst.machine.offset));
            }
        }
    }
    Ok(out)
}

/// Per block: whether some lanes of a quad may be there without the others, i.e. it lies between a
/// branch lanes take apart and the block they meet in again. A kill's own way out is not followed:
/// the whole quad takes it.
pub(super) fn apart(st: &Structured) -> Vec<bool> {
    let n = st.exits.len();
    let mut parts = vec![false; n];
    let succ: Vec<Vec<usize>> = (0..n)
        .map(|b| match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { when: Bool::TRUE, taken, .. } => vec![taken],
            LaneExit::Branch { when: Bool::FALSE, not_taken, .. } => vec![not_taken],
            LaneExit::Branch { when, taken, not_taken } if st.quad.kills.contains_key(&b) => {
                // `when` is the vote or its negation; its variable's high side says which.
                let stays = st.bools.node(when).is_none_or(|(_, _, high)| high == Bool::TRUE);
                vec![if stays { taken } else { not_taken }]
            }
            LaneExit::Branch { when, taken, not_taken } => {
                parts[b] = !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_) | Atom::WaveNone(_)));
                vec![taken, not_taken]
            }
            LaneExit::End | LaneExit::Indirect => vec![],
        })
        .collect();
    let reach = cfg_graph::reachable_from_entry(&succ);
    let post = cfg_graph::post_dominators(&succ, &reach);
    let mut out = vec![false; n];
    for from in (0..n).filter(|&b| parts[b] && reach[b]) {
        let meet = cfg_graph::immediate_postdom(&post, from, None);
        let mut work = succ[from].clone();
        while let Some(b) = work.pop() {
            if Some(b) != meet && !std::mem::replace(&mut out[b], true) {
                work.extend(succ[b].iter().copied());
            }
        }
    }
    out
}

/// Declares `HelperInvocation` for a program whose quads vote.
pub(crate) fn declare(module: &mut Module, interface: &mut Interface, st: &Structured) {
    if st.quad.kills.values().any(|k| k.exit == Exit::Ask) {
        let variable = module.builtin(BuiltIn::HelperInvocation, module.bool_ty);
        let builtin = Some(BuiltIn::HelperInvocation);
        interface.builtins.insert(BuiltIn::HelperInvocation, Row { location: None, builtin, variable, components: 1 });
    }
}

impl Emitter<'_> {
    /// At the exit of block `block`, a kill whose quad votes: `Atom::QuadLive` into its variable,
    /// before the branch reads it.
    pub(crate) fn quad_live_at(&mut self, b: &mut Builder, block: usize) {
        let Some(kill) = self.st.quad.kills.get(&block).copied().filter(|k| k.exit == Exit::Ask) else { return };
        self.close_guard(b);
        // Lanes of the state machine are not together: the variable stays true and all go on.
        if self.machine.is_some() || self.stage() != Stage::Pixel {
            return;
        }
        let own = self.st.masks.get(&kill.live).copied();
        let (Some(own), Some(helper)) =
            (own.and_then(|m| self.lane_bit(b, m)), self.interface.builtin(BuiltIn::HelperInvocation).copied())
        else {
            self.guards.unevaluated += 1;
            return;
        };
        let (bool_, u32_) = (self.types.bool_, self.types.u32_);
        let helper = b.load(bool_, helper.variable.id);
        let real = b.logical_not(bool_, helper);
        let own = b.logical_and(bool_, own, real);
        let (one, zero) = (b.constant_u32(1), b.constant_u32(0));
        let mut any = b.select(u32_, own, one, zero);
        if !self.quad_cap {
            self.quad_cap = true;
            b.capability(Capability::GroupNonUniformQuad);
        }
        let group = b.constant_u32(super::dpp::SUBGROUP);
        for direction in [zero, one] {
            let other = b.group_quad_swap(u32_, group, any, direction);
            any = b.bitwise_or(u32_, any, other);
        }
        let live = b.inotequal(bool_, any, zero);
        let var = self.quad_live_var(b, kill.live);
        b.store(var, live);
        self.bool_loads.remove(&var);
    }

    /// The variable of `Atom::QuadLive(live)`, made on first use: true until its kill votes.
    pub(crate) fn quad_live_var(&mut self, b: &mut Builder, live: Value) -> Id {
        if let Some(&var) = self.quad_live.get(&live) {
            return var;
        }
        let (bool_, yes) = (self.types.bool_, b.constant_bool(true));
        let var = self.new_variable_init(b, bool_, Some(yes));
        self.quad_live.insert(live, var);
        var
    }
}
