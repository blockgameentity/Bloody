//! `work.*` for the counters file: what the title asked for against what the card was asked to run, and why the rest was left out.
//!
//! `asked` is counted at the hooks (an indirect call counts once, as a draw or a dispatch by its signature), `issued` at the recorder's
//! gate, so the two differ by what was left out and by the lists not submitted yet. `work.policy.<class>.<hash>` are the *binds* of each
//! compute program a switch leaves out (ray tracing off, no BVH builder): the title binds one for one dispatch, and the dropped
//! dispatches themselves are `taint.dropped_by_policy`. The soak's `work` lines read all of it (`report_work.rs`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Once, OnceLock};

use parking_lot::Mutex;

use crate::sharded::Sharded;

/// Programs exported by name, the most bound first.
const TOP: usize = 24;

/// One program a switch leaves out.
pub(crate) struct Program {
    hash: Arc<str>,
    why: &'static str,
    binds: Sharded,
}

static PROGRAMS: Mutex<Vec<&'static Program>> = Mutex::new(Vec::new());
static INDIRECT_REFUSED: AtomicU64 = AtomicU64::new(0);
static THREAD_DIMS: AtomicU64 = AtomicU64::new(0);
static THREAD_DIMS_LIVE: AtomicU64 = AtomicU64::new(0);
static THREAD_DIMS_RUN: AtomicU64 = AtomicU64::new(0);
static MOVIE_BINDS: AtomicU64 = AtomicU64::new(0);
static MOVIE_DRAWS: Sharded = Sharded::new();
static POLICY_DRAWS: Sharded = Sharded::new();

/// Draw policy classification stored on a command list at graphics bind time.
pub(crate) const DRAW_NONE: u8 = 0;
pub(crate) const DRAW_MOVIE: u8 = 1;
pub(crate) const DRAW_POLICY: u8 = 2;

/// Maps a graphics pipeline skip reason to a draw policy counter class.
/// Anything unknown counts as [`DRAW_NONE`] so a real loss is never hidden.
pub(crate) fn draw_policy(why: Option<&str>) -> u8 {
    match why {
        Some("movie decoding disabled by skip-all policy") => DRAW_MOVIE,
        Some("VICTORY_SKIP_PIPELINES") => DRAW_POLICY,
        _ => DRAW_NONE,
    }
}

/// The class of a skip reason (`pipeline::skip_reason`) in a counter's name.
fn class(why: &str) -> &'static str {
    match why {
        "binary shaders off" => "builder",
        "ray tracing off" => "rt",
        "VICTORY_SKIP_PIPELINES" => "switch",
        _ => "other",
    }
}

/// A compute program left out by policy was bound; `cell` is the pipeline's own.
#[inline]
pub(crate) fn policy_bind(cell: &OnceLock<&'static Program>, hash: &Arc<str>, why: &'static str) {
    cell.get_or_init(|| program(hash, why)).binds.add(1);
}

/// The entry of `hash` and `why`, made once: several pipeline objects share one program.
#[cold]
fn program(hash: &Arc<str>, why: &'static str) -> &'static Program {
    register();
    let mut all = PROGRAMS.lock();
    if let Some(p) = all.iter().find(|p| p.hash == *hash && p.why == why) {
        return p;
    }
    // Kept for the run: one per program the policy names, some dozens.
    let p: &'static Program = Box::leak(Box::new(Program { hash: Arc::clone(hash), why, binds: Sharded::new() }));
    all.push(p);
    p
}

/// An indirect call that could not be recorded.
pub(crate) fn indirect_refused() {
    register();
    INDIRECT_REFUSED.fetch_add(1, Relaxed);
}

/// What became of a `DispatchX` in thread dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ThreadDims {
    /// Recorded, in groups.
    Run,
    /// Its program is one the policy leaves out anyway.
    Policy,
    Lost,
}

/// Counts one. `work.thread_dims` are those not recorded, `work.thread_dims_live` the lost ones among them.
pub(crate) fn thread_dimensions(what: ThreadDims) {
    register();
    if what == ThreadDims::Run {
        THREAD_DIMS_RUN.fetch_add(1, Relaxed);
        return;
    }
    THREAD_DIMS.fetch_add(1, Relaxed);
    if what == ThreadDims::Lost {
        THREAD_DIMS_LIVE.fetch_add(1, Relaxed);
    }
}

/// `(run, not recorded, lost)`.
#[cfg(test)]
pub(crate) fn thread_dims_counts() -> (u64, u64, u64) {
    (THREAD_DIMS_RUN.load(Relaxed), THREAD_DIMS.load(Relaxed), THREAD_DIMS_LIVE.load(Relaxed))
}

/// A graphics bind left out because movies are skipped.
pub(crate) fn movie_bind() {
    register();
    MOVIE_BINDS.fetch_add(1, Relaxed);
}

/// A draw recorded while a policy-skipped graphics pipeline was bound on the list.
#[cold]
pub(crate) fn policy_draw(kind: u8) {
    match kind {
        DRAW_MOVIE => {
            register();
            MOVIE_DRAWS.add(1);
        }
        DRAW_POLICY => {
            register();
            POLICY_DRAWS.add(1);
        }
        _ => {}
    }
}

#[cfg(test)]
pub(crate) fn draw_counts() -> (u64, u64) {
    (MOVIE_DRAWS.get(), POLICY_DRAWS.get())
}

pub(crate) fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    let (draws, dispatches) = crate::list::asked_ever();
    let issued = |(_, issued): (u64, u64)| issued;
    for (name, v) in [
        ("asked.draws", draws),
        ("asked.dispatches", dispatches),
        ("issued.draws", issued(victory_vulkan::command::issued::draws())),
        ("issued.dispatches", issued(victory_vulkan::command::issued::dispatches())),
        ("indirect_refused", INDIRECT_REFUSED.load(Relaxed)),
        ("thread_dims", THREAD_DIMS.load(Relaxed)),
        ("thread_dims_live", THREAD_DIMS_LIVE.load(Relaxed)),
        ("thread_dims_run", THREAD_DIMS_RUN.load(Relaxed)),
        ("movie_binds", MOVIE_BINDS.load(Relaxed)),
        ("movie_draws", MOVIE_DRAWS.get()),
        ("policy_draws", POLICY_DRAWS.get()),
    ] {
        out.push((format!("work.{name}"), v));
    }
    let mut programs: Vec<(u64, &Program)> = PROGRAMS.lock().iter().map(|p| (p.binds.get(), *p)).collect();
    programs.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    out.push(("work.policy_binds".into(), programs.iter().map(|(n, _)| n).sum()));
    out.push(("work.policy_programs".into(), programs.len() as u64));
    for (n, p) in programs.into_iter().take(TOP) {
        out.push((format!("work.policy.{}.{}", class(p.why), p.hash), n));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binds_of_one_program_are_summed_over_its_pipelines_and_named() {
        let hash: Arc<str> = "00000000feedbeef".into();
        let (a, b) = (OnceLock::new(), OnceLock::new());
        policy_bind(&a, &hash, "ray tracing off");
        policy_bind(&a, &hash, "ray tracing off");
        policy_bind(&b, &Arc::from("00000000feedbeef"), "ray tracing off");
        let mut out = Vec::new();
        fields(&mut out);
        let named: Vec<_> = out.iter().filter(|(n, _)| n.ends_with("feedbeef")).collect();
        assert_eq!(named, [&("work.policy.rt.00000000feedbeef".to_owned(), 3)]);
    }

    #[test]
    fn a_live_program_is_told_from_a_skipped_one() {
        let _serial = crate::test_serial::lock();
        let before = thread_dims_counts();
        for what in [ThreadDims::Policy, ThreadDims::Lost, ThreadDims::Run] {
            thread_dimensions(what);
        }
        assert_eq!(thread_dims_counts(), (before.0 + 1, before.1 + 2, before.2 + 1));
    }

    #[test]
    fn draw_policy_counts_only_known_graphics_policy_skips() {
        assert_eq!(draw_policy(Some("movie decoding disabled by skip-all policy")), DRAW_MOVIE);
        assert_eq!(draw_policy(Some("VICTORY_SKIP_PIPELINES")), DRAW_POLICY);
        assert_eq!(draw_policy(Some("ray tracing off")), DRAW_NONE);
        assert_eq!(draw_policy(Some("binary shaders off")), DRAW_NONE);
        assert_eq!(draw_policy(Some("unknown reason")), DRAW_NONE);
        assert_eq!(draw_policy(None), DRAW_NONE);

        let before = (MOVIE_DRAWS.get(), POLICY_DRAWS.get());
        policy_draw(DRAW_NONE);
        policy_draw(DRAW_MOVIE);
        policy_draw(DRAW_MOVIE);
        policy_draw(DRAW_POLICY);
        policy_draw(99);
        assert_eq!((MOVIE_DRAWS.get(), POLICY_DRAWS.get()), (before.0 + 2, before.1 + 1));
    }
}
