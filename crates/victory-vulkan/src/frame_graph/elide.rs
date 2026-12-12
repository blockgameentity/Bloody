//! `VICTORY_BARRIER_ELIDE=1`: leave out title barriers an earlier barrier of the
//! same stream already provides (off by default).
//!
//! The proof, per elided barrier `B` (a global `MemoryScoped` dependency):
//!
//! - `P` is the last global barrier this plan keeps before `B` in the stream,
//!   with no generic (`Memory`) barrier, query, conditional or unknown command
//!   between them (any of those forgets `P`);
//! - `P` covers `B`: `P.src ⊇ B.src`, `P.dst ⊇ B.dst` and both access masks
//!   contain `B`'s, after expanding meta flags ([`super::stages`]);
//! - no command between `P` and `B` executes in a stage of `B.src`
//!   ([`super::stages::work_stages`], which is conservative: an indirect draw
//!   counts compute for the clamp batch, a pass's load/store counts all of
//!   graphics, a barrier inside an open pass counts the pass's store).
//!
//! Then `B`'s first synchronization scope holds only work from before `P`, in
//! stages `P.src` names; `P` already made that work happen-before, and its
//! writes available and visible to, every later command in `B.dst` with `B`'s
//! accesses. `B` adds nothing, so dropping it changes no ordering and no
//! visibility. Image barriers are never dropped and never serve as `P`. The
//! first barrier of every stream is kept (earlier submissions may be in flight).

use ash::vk;

use super::stages::{Scope, work_stages};
use crate::command::Barrier;
use crate::stream::Command;

/// Whether the switch is on (`VICTORY_BARRIER_ELIDE=1`; off by default).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BARRIER_ELIDE").is_ok_and(|v| v.trim() == "1"))
}

static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts barrier entries the recorder left out; the first one is logged.
pub fn note_dropped(n: usize) {
    if n == 0 {
        return;
    }
    let before = DROPPED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    if before == 0 {
        tracing::info!("VICTORY_BARRIER_ELIDE: leaving out title barriers an earlier barrier already provides");
    }
}

/// Barrier entries left out so far in this process.
pub fn dropped_total() -> u64 {
    DROPPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Which barrier entries of a stream to leave out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// `(command index, entry index in that Barrier command)`, sorted.
    pub dropped: Vec<(usize, usize)>,
    /// Global barrier entries looked at (kept + dropped).
    pub judged: usize,
}

impl Plan {
    /// Whether entry `entry` of the barrier command at `command` stays.
    pub fn keeps(&self, command: usize, entry: usize) -> bool {
        self.dropped.binary_search(&(command, entry)).is_err()
    }

    /// The entries of `barriers` (command `command`) this plan keeps.
    pub fn filter(&self, command: usize, barriers: &[Barrier]) -> Vec<Barrier> {
        barriers.iter().enumerate().filter(|(i, _)| self.keeps(command, *i)).map(|(_, b)| *b).collect()
    }
}

/// The plan for `commands`; `enabled(command, index)` says whether the
/// recorder will record a command at all (`crate::bisect`).
pub fn plan_with(commands: &[Command], enabled: impl Fn(&Command, usize) -> bool) -> Plan {
    let mut plan = Plan::default();
    let mut prev: Option<Scope> = None;
    let mut since = vk::PipelineStageFlags2::empty();
    // Whether a title pass may be open: a barrier then closes it (store ops).
    let mut pass_open = false;
    for (index, command) in commands.iter().enumerate() {
        if !enabled(command, index) {
            continue;
        }
        let Command::Barrier(barriers) = command else {
            let stages = work_stages(command);
            if stages.is_empty() {
                continue;
            }
            match command {
                Command::BeginTarget { .. } | Command::BeginRendering { .. } => pass_open = true,
                Command::EndRendering => pass_open = false,
                // A draw after a close reopens the pass (load ops: graphics, in its stages).
                _ if crate::stream_opt::is_draw(command) => pass_open = true,
                // Other work closes an open pass first: its store ops run here.
                _ => {
                    if pass_open {
                        since |= work_stages(&Command::EndRendering);
                    }
                    pass_open = false;
                }
            }
            since |= stages;
            if stages.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
                prev = None;
            }
            continue;
        };
        if pass_open && !barriers.is_empty() {
            since |= work_stages(&Command::EndRendering);
            pass_open = false;
        }
        for (entry, b) in barriers.iter().enumerate() {
            match *b {
                Barrier::Image { .. } => {}
                Barrier::Memory { .. } => prev = None,
                Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                    plan.judged += 1;
                    let scope = Scope::new(src_stage, dst_stage, src_access, dst_access);
                    let redundant = match (prev, scope) {
                        (Some(p), Some(s)) => p.covers(&s) && !since.intersects(s.src_stage),
                        _ => false,
                    };
                    if redundant {
                        plan.dropped.push((index, entry));
                    } else {
                        prev = scope;
                        since = vk::PipelineStageFlags2::empty();
                    }
                }
            }
        }
    }
    plan
}

/// [`plan_with`] over every command.
pub fn plan(commands: &[Command]) -> Plan {
    plan_with(commands, |_, _| true)
}
