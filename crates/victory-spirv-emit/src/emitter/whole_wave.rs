//! Whole-wave mode inside an `s_cbranch_execz` region
//! ([`victory_shader::structure::whole_wave`]): the region's branch is the wave's.
//!
//! A forward `s_cbranch_execz` over a region that switches to whole-wave mode
//! (`s_or_saveexec_b64 sN, -1`: a wave-wide scan, a `WaveActive*` reduction, a
//! `v_readlane` of every lane) was a per-lane branch: lanes outside EXEC jumped
//! over it, so the whole-wave section ran in the invocations that entered only,
//! and a DPP/permlane/readlane read of a lane that did not enter was undefined (a
//! partial scan, a wrong count). Now ([`plan`]) the branch is taken only when no
//! lane of the console wave is in EXEC (`Atom::WaveNone`, computed here at the
//! branch: a ballot of the EXEC bit, both host halves of a split wave64 through
//! the exchange where one is available); otherwise every invocation enters, and
//! each instruction keeps its own lane guard, so lanes outside EXEC take part in
//! the whole-wave section only and change nothing else, as on the console.
//!
//! Left per lane: a region whose whole-wave sections are all reductions
//! [`super::wave_reduce`] replaces by one group operation (exact over the
//! invocations that entered: the others add the identity). The exact plan
//! ([`super::lane_exact`]) entered every region with the whole workgroup, so a wave
//! with no lane in EXEC ran the whole-wave section too; where the branch is a uniform
//! point the region is now the wave's there as well (`exact_regions::exact_wave_skips`,
//! the halves' counts exchanged), elsewhere it stays entered.
//! `VICTORY_WHOLE_WAVE_SKIP=0` = all of the old behaviour (keyed).
//!
//! The same wave test stands where a region only writes a scalar word that lanes outside EXEC use
//! after it (`exact_regions::fresh_scalars`).
//!
//! Where the wave's answer cannot be formed, each half decides alone: a split wave64
//! with no exchange (recorded as a `lane-count` split hazard; the opt-in rendezvous
//! answers for the wave), and the per-lane state machine, where invocations are not
//! together at the branch (the old per-lane skip).

use victory_shader::ir::Program;
use victory_shader::structure::whole_wave;
use victory_spirv::builder::Builder;
use victory_spirv::det::HashSet;
use victory_spirv::module::Id;

use super::{Emitter, wave, wave_reduce::WaveReduce};

/// `VICTORY_WHOLE_WAVE_SKIP` (keyed): `0` keeps the per-lane skip of every region.
pub fn enabled() -> bool {
    !std::env::var_os("VICTORY_WHOLE_WAVE_SKIP").is_some_and(|v| v == "0")
}

/// What [`plan`] decided for one program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// Per block: the region's branch is the wave's.
    pub wave_skip: Vec<bool>,
    /// Regions (blocks) holding a whole-wave switch.
    pub regions: usize,
    /// Of those, left per lane because every switch in them is a replaced reduction.
    pub reduced: usize,
}

/// The blocks whose `s_cbranch_execz` becomes the wave's, for a program on a host
/// of `host_lanes`-wide subgroups.
pub fn plan(p: &Program, host_lanes: u32) -> Plan {
    let all = whole_wave::whole_wave_skips(p);
    let regions = all.iter().filter(|&&w| w).count();
    if !enabled() || regions == 0 {
        return Plan { wave_skip: Vec::new(), regions, reduced: 0 };
    }
    let split = p.wave64 && host_lanes < wave::CONSOLE_WAVE;
    let saves: HashSet<(usize, usize)> = WaveReduce::plan(p, split, None).saves.into_iter().collect();
    let mut reduced = 0;
    let wave_skip = all
        .iter()
        .enumerate()
        .map(|(b, &w)| {
            let replaced = w && whole_wave::switches_in(p, b).iter().all(|s| saves.contains(s));
            reduced += usize::from(replaced);
            w && !replaced
        })
        .collect();
    Plan { wave_skip, regions, reduced }
}

impl Emitter<'_> {
    /// At the exit of block `block` whose branch is the wave's: `Atom::WaveNone(block)`
    /// into its variable, before the branch condition reads it.
    pub(crate) fn wave_none_at(&mut self, b: &mut Builder, block: usize) {
        let Some(&exec) = self.st.wave_skips.get(&block) else { return };
        self.close_guard(b);
        // The exact plan's exchange is legal where the block is a uniform point (`guarded`).
        self.lane_xchg.site_ok = self.lane_xchg.exact
            && self.lane_xchg.uniform.get(block).copied().unwrap_or(false)
            && self.machine.is_none();
        let bool_ = self.types.bool_;
        let Some(mine) = self.lane_bit(b, exec) else {
            self.guards.unevaluated += 1;
            return;
        };
        let none = if self.machine.is_some() {
            // Invocations are not together at a block of the state machine: each lane
            // decides alone (the per-lane skip).
            b.logical_not(bool_, mine)
        } else {
            let u32_ = self.types.u32_;
            let group = b.constant_u32(super::dpp::SUBGROUP);
            let uvec4 = b.vector(u32_, 4);
            let ballot = b.group_ballot(uvec4, group, mine);
            // A zero test only needs the bits, never their population count.
            let zero = b.constant_u32(0);
            let bits = if !self.ir.wave64 {
                self.wave32_ballot(b, ballot).1
            } else {
                let own = b.composite_extract(u32_, ballot, 0);
                let other = if self.split_wave() {
                    self.wave_other_word(b, own).unwrap_or(zero)
                } else {
                    b.composite_extract(u32_, ballot, 1)
                };
                b.bitwise_or(u32_, own, other)
            };
            let none = b.iequal(bool_, bits, zero);
            // A helper invocation may be left out of a ballot; it enters with its own quad.
            let away = b.logical_not(bool_, mine);
            b.logical_and(bool_, none, away)
        };
        let var = self.wave_none_var(b, block);
        b.store(var, none);
    }

    /// The variable of `Atom::WaveNone(block)`, made on first use. False until the branch is
    /// reached: a guard of a path that never passed it still evaluates the atom (ANDed with
    /// that path being false), and a read before the store must not be undefined.
    pub(crate) fn wave_none_var(&mut self, b: &mut Builder, block: usize) -> Id {
        if let Some(&var) = self.wave_none.get(&block) {
            return var;
        }
        let (bool_, no) = (self.types.bool_, b.constant_bool(false));
        let var = self.new_variable_init(b, bool_, Some(no));
        self.wave_none.insert(block, var);
        var
    }
}

/// What the translation does with each whole-wave region of one program, at one host wave
/// ([`census`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Census {
    /// `s_cbranch_execz` regions that switch to whole-wave mode (static: the hazard's shape).
    pub regions: usize,
    /// Skipped by the console wave (a ballot of one subgroup, or both halves exchanged).
    pub wave: usize,
    /// Skipped by each host half alone: a split wave64 with no exchange at the branch.
    pub own_half: usize,
    /// Entered by the whole workgroup (the exact plan where the branch is not a uniform
    /// point): a wave with no lane in EXEC still runs the whole-wave section.
    pub entered: usize,
    /// Left per lane because each switch in it is a replaced reduction (exact).
    pub reduced: usize,
    /// Still skipped per lane: the hazard.
    pub per_lane: usize,
    /// Whole-wave switches anywhere whose block some lanes of the wave may be away from
    /// (a divergent per-lane branch before it that it does not post-dominate: a loop with a
    /// per-lane exit, a `vccz` branch, a guarded early exit).
    pub divergent_switches: usize,
}

/// [`Census`] of `program` translated for a host of `host` lanes (`None`: not translatable).
pub fn census(program: &victory_shader::native::NativeProgram, host: u32) -> Option<Census> {
    use victory_shader::structure::{Bool, LaneExit};
    victory_shader::emit::with_host_max_wave(host, || {
        let p = victory_shader::spill::build(program).ok()?;
        let io = victory_shader::io::raise(&p, program).ok()?;
        let st = super::exact_structure(program, &p, &io).ok()?;
        let all = whole_wave::whole_wave_skips(&p);
        let split = p.wave64 && host < wave::CONSOLE_WAVE;
        let exact = super::lane_exact::exact_wanted(program, &p);
        let saves: HashSet<(usize, usize)> = WaveReduce::plan(&p, split, None).saves.into_iter().collect();
        let mut c = Census { regions: all.iter().filter(|&&w| w).count(), ..Census::default() };
        for b in (0..p.blocks.len()).filter(|&b| all[b]) {
            let when = match st.exits.get(b) {
                Some(&LaneExit::Branch { when, .. }) => when,
                _ => Bool::FALSE,
            };
            if st.wave_skips.contains_key(&b) {
                if split && !exact {
                    c.own_half += 1;
                } else {
                    c.wave += 1;
                }
            } else if when == Bool::FALSE {
                c.entered += 1;
            } else if whole_wave::switches_in(&p, b).iter().all(|s| saves.contains(s)) {
                c.reduced += 1;
            } else {
                c.per_lane += 1;
            }
        }
        c.divergent_switches = divergent_switches(&p, &st, &saves, None);
        Some(c)
    })
}

/// The census of `program` at `host` with the reason for each divergent switch, or why it has none.
pub fn explain(program: &victory_shader::native::NativeProgram, host: u32) -> Result<(Census, Vec<String>), String> {
    victory_shader::emit::with_host_max_wave(host, || {
        let p = victory_shader::spill::build(program).map_err(|e| format!("build: {e}"))?;
        let io = victory_shader::io::raise(&p, program).map_err(|e| format!("io: {e}"))?;
        let st = super::exact_structure(program, &p, &io).map_err(|e| format!("structure: {e}"))?;
        let c = census(program, host).ok_or("census")?;
        let mut why = Vec::new();
        if let Err(e) = victory_shader::structure::structure_plan(&p, Vec::new(), plan(&p, host).wave_skip) {
            why.push(format!("the wave's skips do not structure ({e}): per lane as before"));
        }
        let split = p.wave64 && host < wave::CONSOLE_WAVE;
        let saves: HashSet<(usize, usize)> = WaveReduce::plan(&p, split, None).saves.into_iter().collect();
        divergent_switches(&p, &st, &saves, Some(&mut why));
        Ok((c, why))
    })
}

/// Whole-wave switches in a block that does not post-dominate every divergent per-lane
/// branch reaching it ([`Census::divergent_switches`]).
fn divergent_switches(
    p: &Program,
    st: &victory_shader::structure::Structured,
    reduced: &HashSet<(usize, usize)>,
    mut why: Option<&mut Vec<String>>,
) -> usize {
    use victory_shader::structure::{Atom, Bool, LaneExit};
    let n = p.blocks.len();
    let mut divergent = vec![false; n];
    let succ: Vec<Vec<usize>> = (0..n)
        .map(|b| match st.exits.get(b) {
            Some(&LaneExit::Branch { when, taken, not_taken }) => {
                if when == Bool::FALSE {
                    vec![not_taken]
                } else if when == Bool::TRUE {
                    vec![taken]
                } else {
                    divergent[b] = !st.wave_skips.contains_key(&b)
                        && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)));
                    vec![taken, not_taken]
                }
            }
            _ => p.blocks[b].exit.successors(),
        })
        .collect();
    // A guarded `s_endpgm` lets some lanes leave: they are away from all that follows.
    let mut leaves = vec![false; n];
    for (b, d) in leaves.iter_mut().enumerate() {
        *d = p.blocks[b].insts.iter().enumerate().any(|(at, i)| {
            matches!(i.name(), "s_endpgm" | "s_trap")
                && st.guards.get(b).and_then(|g| g.get(at)).copied().flatten().is_some()
        });
    }
    let reach = super::cfg_graph::reachable_from_entry(&succ);
    let post = super::cfg_graph::post_dominators(&succ, &reach);
    // `to` is reached from `from` without passing `avoid` (where the lanes split at `from` meet again).
    let reaches = |from: usize, to: usize, avoid: Option<usize>| {
        let (mut seen, mut stack) = (vec![false; n], succ[from].clone());
        while let Some(x) = stack.pop() {
            if Some(x) == avoid {
                continue;
            }
            if x == to {
                return true;
            }
            if !std::mem::replace(&mut seen[x], true) {
                stack.extend(succ[x].iter().copied());
            }
        }
        false
    };
    let mut count = 0;
    for k in (0..n).filter(|&k| reach[k]) {
        // A replaced reduction is exact over the invocations that are there.
        let here = (p.blocks[k].insts.iter().enumerate())
            .filter(|(at, i)| whole_wave::is_whole_wave_switch(i) && !reduced.contains(&(k, *at)))
            .count();
        // Away: `k` is between a divergent branch and the block its lanes meet again in (`k`
        // itself on a cycle with a per-lane exit: lanes that left are away next time round).
        let away = |x: usize| {
            let meet = super::cfg_graph::immediate_postdom(&post, x, None);
            (divergent[x] && reaches(x, k, meet)) || (leaves[x] && reaches(x, k, None))
        };
        let Some(x) = (0..n).find(|&x| here > 0 && away(x)) else { continue };
        count += here;
        if let Some(why) = why.as_deref_mut() {
            let last = p.blocks[x].insts.last().map(|i| i.machine.text(p.wave64)).unwrap_or_default();
            let when = match st.exits.get(x) {
                Some(&LaneExit::Branch { when, .. }) => format!("{:?}", st.bools.support(when)),
                _ => "guarded end".into(),
            };
            why.push(format!("switch in block {k} ({:#x}) away from block {x} ({:#x}: {last}; {when})", p.blocks[k].offset, p.blocks[x].offset));
        }
    }
    count
}
