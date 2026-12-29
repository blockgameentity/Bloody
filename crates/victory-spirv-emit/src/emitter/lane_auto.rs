//! `auto` for `VICTORY_LANE_UNIFORM`, `VICTORY_INLOOP_RESOLVE_LCA` and `VICTORY_LANE_FF1_REUSE`: each applies only to a
//! program where **one exchanged wave mask answers at least [`MIN_REUSED`] later exchanges on one path**.
//!
//! On a 32-lane host a wave64 mask costs a workgroup barrier: each half stores its ballot and loads the other's. The
//! console reads EXEC for free, so its compilers ask again and again. The shape is the compacted append of
//! `CS_TemporalResolve2` (`3971f541`): inside one `s_and_saveexec` region the first lane (`s_ff1_i32_b64`) adds the lane
//! count (`s_bcnt1_i32_b64`) to a counter and every lane takes its own place (`v_mbcnt`). The mask is the same each
//! time, but the questions stand in blocks of their own, which `lane_batch` (one block at a time) cannot join: five
//! barriers one after the other where one will do. That program was 47 % faster in the paired A/B of w278
//! (`docs/status/lane-auto-2026-12-26.md`); the ones that lose a single barrier showed no gain.
//!
//! `finish` (`post_licm.rs`) asks where `lane_ff1_reuse` stands, on the module it would rewrite. If the shape is there,
//! the passes start over from the hoisted module with the switches on, as two of the three act earlier.

use std::cell::{Cell, RefCell};

/// Later exchanges one mask must answer. 3971f541 has four; the programs without a measured gain have one.
pub(crate) const MIN_REUSED: usize = 3;

/// Earliest pass in `post_licm::finish` whose behavior changes once `auto` matches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Replay {
    /// No `auto` switch still needs deciding (either none is `auto`, or `MATCHED` is already set).
    None,
    /// `VICTORY_INLOOP_RESOLVE_LCA=auto`: replay from `inloop_lca::apply`.
    FromInloopLca,
    /// `VICTORY_LANE_UNIFORM=auto` (without `inloop_lca=auto`): replay from early `lane_batch::apply`.
    FromLaneBatch,
    /// Only `VICTORY_LANE_FF1_REUSE=auto`: no pre-check pass changes, go straight to `lane_ff1_reuse`.
    TailOnly,
}

#[derive(Default)]
struct PathScratch {
    best: Vec<usize>,
    seen_stamp: Vec<u32>,
    stamp: u32,
    stack: Vec<(usize, usize)>,
}

thread_local! {
    static MATCHED: Cell<bool> = const { Cell::new(false) };
    static PATH_SCRATCH: RefCell<PathScratch> = RefCell::new(PathScratch::default());
}

fn is_auto(switch: &str) -> bool {
    std::env::var(switch).is_ok_and(|v| v.trim().eq_ignore_ascii_case("auto"))
}

/// Whether `switch` is `auto` and the program being finished has the shape.
pub(crate) fn on(switch: &str) -> bool {
    MATCHED.get() && is_auto(switch)
}

/// The earliest `post_licm::finish` point that must replay if [`holds`] returns `true`.
pub(crate) fn replay() -> Replay {
    if MATCHED.get() {
        return Replay::None;
    }
    if is_auto("VICTORY_INLOOP_RESOLVE_LCA") {
        Replay::FromInloopLca
    } else if is_auto("VICTORY_LANE_UNIFORM") {
        Replay::FromLaneBatch
    } else if is_auto("VICTORY_LANE_FF1_REUSE") {
        Replay::TailOnly
    } else {
        Replay::None
    }
}

/// Whether the program being finished still has to be judged: some switch is `auto` and this is the first pass.
#[cfg(test)]
pub(crate) fn undecided() -> bool {
    replay() != Replay::None
}

/// Whether `spirv`, as it stands before `lane_ff1_reuse`, has the shape.
pub(crate) fn holds(spirv: &[u8]) -> bool {
    reused(spirv) >= MIN_REUSED
}

/// The most later exchanges one wave mask of `spirv` answers on one path.
pub(crate) fn reused(spirv: &[u8]) -> usize {
    super::lane_ff1_reuse::run(spirv).map_or(0, |(_, stats)| stats.on_one_path)
}

/// Runs `f` with the `auto` switches on for this thread.
pub(crate) fn matched<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            MATCHED.set(self.0);
        }
    }
    let _restore = Restore(MATCHED.replace(true));
    f()
}

/// The largest sum of `weight` over one path of the graph `succs` from `from`; a back edge ends the path.
pub(crate) fn heaviest_path(succs: &[Vec<usize>], from: usize, weight: &[usize]) -> usize {
    let n = succs.len();
    PATH_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        if s.best.len() < n {
            s.best.resize(n, 0);
            s.seen_stamp.resize(n, 0);
        }
        s.stamp = s.stamp.wrapping_add(1);
        if s.stamp == 0 {
            s.seen_stamp.fill(0);
            s.stamp = 1;
        }
        let stamp = s.stamp;
        s.best[from] = 0;
        s.seen_stamp[from] = stamp;
        s.stack.clear();
        s.stack.push((from, 0));
        while let Some((block, next)) = s.stack.last_mut() {
            let block = *block;
            if let Some(&to) = succs[block].get(*next) {
                *next += 1;
                if s.seen_stamp[to] != stamp {
                    s.seen_stamp[to] = stamp;
                    s.best[to] = 0;
                    s.stack.push((to, 0));
                }
            } else {
                let mut mx = 0;
                for &succ in &succs[block] {
                    if s.seen_stamp[succ] == stamp && s.best[succ] > mx {
                        mx = s.best[succ];
                    }
                }
                s.best[block] = weight[block] + mx;
                s.stack.pop();
            }
        }
        s.best[from]
    })
}
