//! `VICTORY_LDS_NO_SKIP` (keyed; on by default, `=0` = old): LDS phases behind a mask skip.
//!
//! `if (any lane) { lds = 0; lds += x; y = lds }` in an 8x8x1 wave64 group has no `s_barrier`: the group
//! is one console wave and its instructions are the order. On a 32-lane host the halves race, and
//! `lds_barrier.rs` did not order them, because the body lies behind an `s_cbranch_execz` it called
//! divergent (`RayBudgeting_Cull_RayBinning`, ce0eee49f9f8fd49, and the ray pre-pass,
//! 92747d830615d9a4: `ds_write`, `ds_add`, `ds_read`, no barrier between the last two). Two parts:
//!
//! * [`uniform_blocks`]: a skip that is the *wave's* test (`whole_wave.rs`), exchanged by both halves at a
//!   uniform point, goes one way for the whole workgroup when the wave is the workgroup. In both kernels
//!   the exact plan makes the outer skip such a test already; only `barrier_flow` did not know it.
//! * [`retry`]: a skip over a body with several LDS phases that is still per lane becomes the wave's test.
//!   A wave with no lane in EXEC then skips the body, as on the console, so nothing in the body has to be
//!   shown harmless without EXEC (`barrier_no_skip::quiet_region`, which enters it, has to).
//!
//! A barrier some invocations miss hangs the card (Xid 109), so the switch is stricter than the default in
//! two ways, for every compute program: control dependence is closed over nested branches wherever a barrier
//! is placed or kept in structured flow (`barrier_flow`), and a block that may get a barrier, of the LDS plan
//! or of an exchange between the halves, is never copied by `cfg_norm` ([`held_blocks`]). A program that
//! does not nest with those blocks emitted once loses the new wave tests and exchanges ([`falling_back`]).
//! What only takes barriers away or keeps the halves together stays in that second run too ([`strict`]): the closed
//! control dependence, loads that may alias a store (`scalar_alias`), loop budgets apart (`loop_budget`).
//! Blocks on a cycle or behind a guarded exit are left out by `lds_barrier.rs`.

use std::cell::Cell;
use std::collections::BTreeSet;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Exit, Inst, Program};
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::structure::{self, Structured};

use super::barrier_flow::{Exchanged, workgroup_uniform_closed};
use super::lane_rendezvous::is_collective_kind;
use super::lane_xchg::LaneXchg;
use super::lds_barrier::{LdsAccess, blocks_in_cycles, lds_access};
use super::wave_branches::{entered, wave_tests};
use super::{Emitter, wave};

/// The switch, whichever plan the program ends up with.
pub(super) fn strict() -> bool {
    std::env::var_os("VICTORY_LDS_NO_SKIP").is_none_or(|v| v != "0")
}

/// The switch, and the program keeps the plan that needs its blocks held.
pub(super) fn enabled() -> bool {
    strict() && PLAN.get() != Plan::Old
}

/// Whether the workgroup is exactly one console wave64, run as two 32-lane host subgroups.
fn one_split_wave(program: &NativeProgram, p: &Program) -> bool {
    let StageIo::Cs(cs) = &program.io else { return false };
    program.stage == HwStage::Cs
        && p.wave64
        && wave::host_lanes() == 32
        && cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() == wave::CONSOLE_WAVE
}

/// Whether no LDS access of the program can meet another lane's, so that its phases need no barrier (`lds_stack`).
pub(super) fn own_stacks(program: &NativeProgram, p: &Program, st: &Structured) -> bool {
    strict() && one_split_wave(program, p) && super::lds_stack::own_slots(p, st)
}

/// Per block: the emitter exchanges the halves' words there (`Emitter::guarded`: `site_ok`, in structured
/// flow), and the wave is the workgroup, so every invocation has one answer.
pub(super) fn exact_points(program: &NativeProgram, p: &Program, st: &Structured) -> Vec<bool> {
    exact_plan(program, p, st).0
}

/// [`exact_points`], and the words agreed on there.
fn exact_plan(program: &NativeProgram, p: &Program, st: &Structured) -> (Vec<bool>, super::lane_agree::Agreed) {
    let n = p.blocks.len();
    if !one_split_wave(program, p) {
        return (vec![false; n], Default::default());
    }
    let plan = LaneXchg::analyze(program, p, st, wave::host_lanes());
    ((0..n).map(|b| plan.exact && plan.uniform.get(b).copied().unwrap_or(false)).collect(), plan.agreed)
}

/// Per block: its skip is the wave's test and the emitter exchanges the halves' ballots there
/// (`wave_none_at`: the exact plan, at one of its uniform points), so every invocation has one answer.
fn wave_sites(program: &NativeProgram, p: &Program, st: &Structured) -> Vec<bool> {
    if st.wave_skips.is_empty() {
        return vec![false; p.blocks.len()];
    }
    tests_at(st, &exact_points(program, p, st))
}

fn tests_at(st: &Structured, points: &[bool]) -> Vec<bool> {
    points.iter().enumerate().map(|(b, &at)| at && st.wave_skips.contains_key(&b)).collect()
}

/// Whether instruction `k` of a block at an exact point is a `v_readfirstlane_b32` whose word is the same in
/// every invocation, as `Emitter::first_lane` makes it. Not a lane-free chain's (each invocation returns its
/// own shadow); a read of a `v_mov` copy returns the SGPR, which must be untainted itself.
pub(super) fn exchanged_first(block: &[Inst], k: usize, tainted: &[bool]) -> bool {
    let inst = &block[k];
    let Fields::Valu(v) = &inst.fields else { return false };
    if inst.name() != "v_readfirstlane_b32" || inst.lane_free || !matches!(v.src[0], Operand::Vector { .. }) {
        return false;
    }
    match super::readfirst_mov::copy_of(block, k) {
        Some(copy) => {
            !copy.reads[..copy.src_reads.min(copy.reads.len())].iter().any(|r| tainted[r.1.0 as usize])
        }
        None => true,
    }
}

/// Blocks every invocation of the workgroup reaches or none does. The old plan knows of no exchange: it may
/// copy the block that makes one.
pub(super) fn uniform_blocks(program: &NativeProgram, p: &Program, st: &Structured) -> Vec<bool> {
    if !enabled() {
        return workgroup_uniform_closed(program, p, st, Exchanged::default());
    }
    let (reads, agreed) = exact_plan(program, p, st);
    let waves = tests_at(st, &reads);
    workgroup_uniform_closed(program, p, st, Exchanged { waves: &waves, reads: &reads, reloads: true, agreed: Some(&agreed), shared: false })
}

/// Blocks the structured form must emit once: those that may get a barrier of the LDS plan, and those where
/// the emitter exchanges the halves' words with barriers of its own ([`exchanges`]). `cfg_norm` copies a
/// block shared by several arms, one copy an arm, and lanes that came by different arms would wait at
/// different barriers, or read a word nobody published. Without the switch: only what `barrier_no_skip` holds;
/// `level`: the nesting's.
pub(super) fn held_blocks(e: &Emitter<'_>, level: u8) -> Vec<bool> {
    if !strict() {
        #[cfg(test)]
        if super::lane_agree::COPIED.get().is_some() {
            let copied = parted_blocks(e, level).iter().filter(|&&p| p).count();
            super::lane_agree::COPIED.set(Some(copied));
        }
        return super::barrier_no_skip::held_blocks(e);
    }
    if !enabled() {
        let mut held = parted_blocks(e, level);
        // Empty where that rule holds nothing.
        held.iter_mut().zip(super::barrier_no_skip::held_blocks(e)).for_each(|(h, b)| *h |= b);
        return held;
    }
    let held: Vec<bool> = (0..e.ir.blocks.len())
        .map(|b| e.lds_plan.emits.get(b).copied().unwrap_or(false) || exchanges(e, b))
        .collect();
    // The entry block has no edge into it: nothing copies it.
    if held.iter().skip(1).any(|&h| h) {
        match PLAN.get() {
            Plan::Armed => PLAN.set(Plan::Held),
            Plan::NoLoops => PLAN.set(Plan::NoLoopsHeld),
            _ => {}
        }
    }
    held
}

/// The old plan's share of [`held_blocks`]: the blocks nesting `level` would copy into arms that lanes of one
/// workgroup may take apart. A copy per arm of a branch the workgroup takes together stays allowed; it is what
/// lets such a program nest at all. If none nests with these held, the per-lane state machine takes it, which
/// exchanges in the entry block only.
fn parted_blocks(e: &Emitter<'_>, level: u8) -> Vec<bool> {
    let n = e.ir.blocks.len();
    let sites: Vec<bool> =
        (0..n).map(|b| e.lds_plan.emits.get(b).copied().unwrap_or(false) || exchanges(e, b)).collect();
    let mut held = vec![false; n];
    if !sites.contains(&true) {
        return held;
    }
    let flow = super::lane_flow::Flow::of(e.ir, e.st);
    let mut splits = flow.divergent.clone();
    splits.iter_mut().zip(&e.lane_xchg.split).for_each(|(s, x)| *s |= x);
    loop {
        let cfg = super::cfg_norm::NormCfg::build_with(&e.ir.blocks, &e.st.exits, level, &held);
        let parted = super::lane_reload::parted_copies(&cfg, &flow, &splits, &sites);
        // A held block is in the graph once: each round holds one more.
        if parted.is_empty() {
            return held;
        }
        parted.into_iter().for_each(|b| held[b] = true);
    }
}

/// Whether the emitter may exchange words between the halves in block `b`: at a uniform point, for a
/// cross-lane instruction, a mask read as a number, a whole-wave reduction or a wave's test. A block named
/// here that makes none in the end is only not copied.
fn exchanges(e: &Emitter<'_>, b: usize) -> bool {
    let xchg = &e.lane_xchg;
    if !(xchg.exact || xchg.barrier) || !xchg.uniform.get(b).copied().unwrap_or(false) {
        return false;
    }
    e.st.wave_skips.contains_key(&b)
        || xchg.agreed.keys().any(|site| site.0 == b)
        || e.wave_reduce.starts.keys().any(|site| site.0 == b)
        || e.ir.blocks[b]
            .insts
            .iter()
            .enumerate()
            .any(|(at, inst)| is_collective_kind(inst) || e.mask_words.may_ballot((b, at), inst))
}

/// Where the translation on this thread stands with its held blocks.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Plan {
    /// Nobody would run the translation again ([`falling_back`] is not around it).
    Idle,
    /// Nothing held yet.
    Armed,
    /// Some block must be emitted once.
    Held,
    /// No nesting emits them once.
    Refused,
    /// [`Plan::Armed`] again, without the barriers in loops (`lds_barrier/loops.rs`).
    NoLoops,
    /// [`Plan::NoLoops`] with a block held.
    NoLoopsHeld,
    /// The last run: no new wave test, no block held.
    Old,
}

thread_local! {
    static PLAN: Cell<Plan> = const { Cell::new(Plan::Idle) };
    /// The run asked for barriers in a loop.
    static IN_LOOPS: Cell<bool> = const { Cell::new(false) };
}

/// Whether this run may put LDS barriers in loops (`VICTORY_LDS_LOOP_BARRIERS`, `lds_barrier/loops.rs`).
pub(super) fn loops_wanted() -> bool {
    let wanted = enabled()
        && !matches!(PLAN.get(), Plan::NoLoops | Plan::NoLoopsHeld)
        && std::env::var_os("VICTORY_LDS_LOOP_BARRIERS").is_none_or(|v| v != "0");
    IN_LOOPS.set(IN_LOOPS.get() || wanted);
    wanted
}

/// Called when no nesting was legal, before the per-lane state machine. True where blocks were held: the
/// machine makes no exchange outside the entry block, so the plan built on those exchanges ends here and
/// [`falling_back`] runs the whole translation with the old plan.
pub(crate) fn refuse() -> bool {
    let held = matches!(PLAN.get(), Plan::Held | Plan::NoLoopsHeld);
    if held {
        PLAN.set(Plan::Refused);
    }
    held
}

/// Runs a translation, and again with the old plan if its blocks could not be held.
pub(crate) fn falling_back<T>(f: impl Fn() -> Result<T, crate::Error>) -> Result<T, crate::Error> {
    if !enabled() {
        return f();
    }
    // A worker survives a translator panic.
    struct Restore(Plan);
    impl Drop for Restore {
        fn drop(&mut self) {
            PLAN.set(self.0);
        }
    }
    let _restore = Restore(PLAN.replace(Plan::Armed));
    IN_LOOPS.set(false);
    let first = f();
    if PLAN.get() != Plan::Refused {
        return first;
    }
    if IN_LOOPS.get() {
        PLAN.set(Plan::NoLoops);
        let second = f();
        if PLAN.get() != Plan::Refused {
            return second;
        }
    }
    tracing::info!("VICTORY_LDS_NO_SKIP: a block with a barrier cannot be emitted once: the old plan");
    PLAN.set(Plan::Old);
    f()
}

/// `st` with each per-lane skip over several LDS phases made the wave's test, where every invocation
/// arrives at it; `None` keeps `st`. `settle`: what the caller does to a plan last.
pub(super) fn retry(
    program: &NativeProgram,
    p: &Program,
    st: &Structured,
    settle: impl Fn(Structured) -> Structured,
) -> Option<Structured> {
    // A program with `s_barrier`s says its phases itself.
    if !enabled()
        || !one_split_wave(program, p)
        || p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_barrier")
        || own_stacks(program, p, st)
    {
        return None;
    }
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let cyclic = blocks_in_cycles(succ.len(), &succ);
    let wanted: Vec<usize> = (0..succ.len()).filter(|&b| !cyclic[b] && holds_phases(p, b)).collect();
    let mut best: Option<Structured> = None;
    let mut refused: BTreeSet<usize> = BTreeSet::new();
    // One candidate at a time, once a plan of several failed without naming the one to blame.
    let mut single = false;
    // A nested skip becomes a uniform point once the one around it is the wave's: a level a round. Every
    // round takes or refuses a candidate, but for the one that sets `single`.
    for _ in 0..=wanted.len() {
        let now = best.as_ref().unwrap_or(st);
        let uniform = uniform_blocks(program, p, now);
        let (enter, mut wave) = (entered(p, now), wave_tests(p, now));
        let mut new: Vec<usize> = wanted
            .iter()
            .copied()
            .filter(|b| uniform[*b] && !enter[*b] && !wave[*b] && !refused.contains(b))
            .collect();
        if single {
            new.truncate(1);
        }
        if new.is_empty() {
            break;
        }
        new.iter().for_each(|&b| wave[b] = true);
        // A descriptor waterfall may need the lane branches: never lose a translation.
        let trial = structure::structure_plan(p, enter, wave).ok().map(&settle).filter(|t| {
            victory_shader::resource::track(p, &program.layout, program.stage, Some(t)).is_ok()
        });
        let Some(trial) = trial else {
            if new.len() == 1 {
                refused.insert(new[0]);
            }
            single = true;
            continue;
        };
        // Without the exchange (a program with loops and no lane read has no exact plan) each half would
        // decide alone: such a candidate goes, the others are tried again without it.
        let sites = wave_sites(program, p, &trial);
        let bad: Vec<usize> = new.iter().copied().filter(|&b| !sites[b]).collect();
        if bad.is_empty() {
            best = Some(trial);
        } else {
            refused.extend(bad);
        }
    }
    best
}

/// `VICTORY_LDS_TABLES` (keyed; on by default, `=0` = old): also [`retry`] a program that fills a table in a loop
/// and has no lane read, and a skip to the end of a program that ends in the skipped body as well.
/// `sr_denoising:CS_TemporalResolveAlpha` (5c4b1f49, 8x8x1): each lane writes entries `i` and `i + 64` of a 10x10
/// table of pixels, then reads its neighbours'. Every half read what the other had not written yet.
fn tables() -> bool {
    std::env::var_os("VICTORY_LDS_TABLES").is_none_or(|v| v != "0")
}

/// Whether the skipped body writes LDS before it reads any, and reads some then. A body that starts with a read is a
/// reduction only the lower half enters (`CS_Reduce*`, `32 > lane`) or a read and a write of different words
/// (`CS_DrawBatch`): neither needs a barrier, and it would cost up to 29. One that never reads has no table.
fn fills_first(p: &Program, b: usize) -> bool {
    let kinds = skipped_kinds(p, b);
    kinds.first().is_some_and(|k| *k != LdsAccess::Read) && kinds.contains(&LdsAccess::Read)
}

/// Whether a wave's test of `st` is one [`retry`] wants with [`tables`], in a program the exact plan does not take
/// for a lane read of its own.
pub(super) fn wants_exact(p: &Program, st: &Structured) -> bool {
    enabled() && tables() && st.wave_skips.keys().any(|&b| fills_first(p, b))
}

/// Whether block `b` skips forward to a block that only ends the program, over a body that ends it too: both ways
/// lead out, so the skip is a mask skip but for the second `s_endpgm`.
fn skips_to_end(p: &Program, b: usize) -> bool {
    let Exit::Branch { taken, .. } = p.blocks[b].exit else { return false };
    let end = &p.blocks[taken];
    p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz")
        && end.offset > p.blocks[b].offset
        && matches!(end.exit, Exit::End)
        && end.insts.iter().all(|i| matches!(i.name(), "s_endpgm" | "s_nop"))
        && !p.blocks.iter().any(|k| matches!(k.exit, Exit::Indirect))
}

/// The kinds of the LDS accesses a forward mask skip at the end of block `b` jumps over, in code order.
fn skipped_kinds(p: &Program, b: usize) -> Vec<LdsAccess> {
    let Exit::Branch { taken, .. } = p.blocks[b].exit else { return Vec::new() };
    if !structure::mask_skip(p, b) && !(tables() && skips_to_end(p, b)) {
        return Vec::new();
    }
    let (from, to) = (p.blocks[b].offset, p.blocks[taken].offset);
    let mut body: Vec<_> = p.blocks.iter().filter(|k| k.offset > from && k.offset < to).collect();
    body.sort_by_key(|k| k.offset);
    body.into_iter().flat_map(|k| k.insts.iter().filter_map(lds_access)).collect()
}

/// Whether block `b` ends in a forward mask skip over LDS accesses of different kinds, one a write.
fn holds_phases(p: &Program, b: usize) -> bool {
    let kinds = skipped_kinds(p, b);
    kinds.iter().any(|k| *k != LdsAccess::Read) && kinds.iter().any(|k| *k != kinds[0])
}
