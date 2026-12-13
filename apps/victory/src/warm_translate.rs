//! The translation half of `translate --warm`, with a time box per shader.
//!
//! One shader the translator takes minutes over (a 13,890-block compute
//! program) used to hold the whole warm: the other workers ran dry, the scope
//! waited for the straggler, and the pipeline builds behind it never started.
//! Now the workers are detached; once every shader has been taken the caller
//! stops waiting for any translation that has been running longer than
//! `VICTORY_WARM_TRANSLATE_MAX_S` (default 60), names it, and goes on with what
//! is ready. A skipped shader keeps translating in its thread (into the same
//! cache) until the process exits, and its pipelines are not built.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::shader::{MAX_FILE, sources};

/// Worker ids are unique across files (a dead worker's `in_flight` entry must not be overwritten).
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

/// Default time box of one translation, seconds.
pub const DEFAULT_MAX_S: u64 = 60;

/// `VICTORY_WARM_TRANSLATE_MAX_S`, `0` = no limit.
pub fn max_seconds() -> u64 {
    std::env::var("VICTORY_WARM_TRANSLATE_MAX_S")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_MAX_S)
}

/// Whether the caller may stop waiting: every shader is taken and every
/// worker still running is stuck on one over its time box.
pub fn may_go_on(all_taken: bool, active: usize, over_limit: usize) -> bool {
    all_taken && active <= over_limit
}

/// The entries none of whose shaders were skipped.
pub fn without_skipped<T>(
    entries: Vec<T>,
    hashes: impl Fn(&T) -> Vec<String>,
    skipped: &HashSet<String>,
) -> (Vec<T>, usize) {
    let before = entries.len();
    let kept: Vec<T> = entries
        .into_iter()
        .filter(|e| !hashes(e).iter().any(|h| skipped.contains(h)))
        .collect();
    let dropped = before - kept.len();
    (kept, dropped)
}

pub struct Settings {
    pub all: bool,
    pub wanted: HashSet<String>,
    pub needed: std::collections::BTreeSet<String>,
    pub limit: Option<u64>,
    pub threads: usize,
    pub max_s: u64,
}

#[derive(Default)]
pub struct Outcome {
    /// Containers of the shaders pipelines need.
    pub kept: HashMap<String, Vec<u8>>,
    /// Hashes whose translation outran its time box.
    pub skipped: HashSet<String>,
    /// translated now, there already, failed, stopped at the limit, asked.
    pub counts: [usize; 5],
    /// Every wanted hash a container was found for.
    pub seen: HashSet<String>,
}

struct Shared {
    active: AtomicUsize,
    counts: [AtomicUsize; 5],
    done: Mutex<HashSet<String>>,
    kept: Mutex<HashMap<String, Vec<u8>>>,
    in_flight: Mutex<HashMap<usize, (String, Instant)>>,
}

/// Translates one container; a panic anywhere in it is an `Err` (the reason), never a dead worker.
pub(crate) fn translate(bytes: &[u8]) -> Result<bool, String> {
    translate_with(|| victory_shaders::fast_cache::precompile_container(bytes))
}

pub(crate) fn translate_with(f: impl FnOnce() -> Result<bool, String>) -> Result<bool, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r.map(|was_there| !was_there),
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| (*s).to_owned()).or_else(|| p.downcast_ref::<String>().cloned());
            Err(format!("translator panic: {}", msg.unwrap_or_else(|| "non-string panic".into())))
        }
    }
}

/// Decrements the active-worker count however the worker ends (a panic outside `translate` included).
struct ActiveGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Translates the wanted containers of every file under `paths`.
pub fn run(paths: &[std::path::PathBuf], s: Settings) -> Outcome {
    let began = Instant::now();
    let shared = Arc::new(Shared {
        active: AtomicUsize::new(0),
        counts: Default::default(),
        done: Mutex::new(HashSet::new()),
        kept: Mutex::new(HashMap::new()),
        in_flight: Mutex::new(HashMap::new()),
    });
    let s = Arc::new(s);
    let mut skipped = HashSet::new();
    for root in paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            // Detached workers outlive this call when one is skipped, so the
            // archive's bytes live for the process.
            let data: &'static [u8] = Box::leak(data.into_boxed_slice());
            let jobs = Arc::new(sources(data));
            let next = Arc::new(AtomicUsize::new(0));
            let workers = s.threads.min(jobs.len());
            for _ in 0..workers {
                shared.active.fetch_add(1, Ordering::AcqRel);
                let (shared, s, jobs, next) =
                    (Arc::clone(&shared), Arc::clone(&s), Arc::clone(&jobs), Arc::clone(&next));
                let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                std::thread::spawn(move || {
                    let _active = ActiveGuard(&shared.active);
                    work(id, &shared, &s, &jobs, &next, began);
                });
            }
            wait(&shared, &s, &next, jobs.len(), &mut skipped);
        }
    }
    let mut counts = [0; 5];
    for (c, a) in counts.iter_mut().zip(&shared.counts) {
        *c = a.load(Ordering::Relaxed);
    }
    let kept = std::mem::take(&mut *shared.kept.lock());
    let seen = std::mem::take(&mut *shared.done.lock());
    Outcome { kept, skipped, counts, seen }
}

fn work(
    id: usize,
    sh: &Shared,
    s: &Settings,
    jobs: &[crate::shader::Source<'static>],
    next: &AtomicUsize,
    began: Instant,
) {
    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
        let Some(bytes) = job.bytes() else { continue };
        let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
        if s.limit.is_some_and(|n| began.elapsed().as_secs() >= n) {
            sh.counts[3].fetch_add(1, Ordering::Relaxed);
            break;
        }
        if (!s.all && !s.wanted.contains(&hash)) || !sh.done.lock().insert(hash.clone()) {
            continue;
        }
        if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE")
            && victory_core::ensure_outside_repo(Path::new(&dir)).is_ok()
        {
            let _ = std::fs::write(Path::new(&dir).join(format!("{hash}.cdxil")), &bytes);
        }
        if s.needed.contains(&hash) {
            sh.kept.lock().insert(hash.clone(), bytes.to_vec());
        }
        let n = sh.counts[4].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(1000) {
            println!("warm-up      {n} shaders so far, {:.0} s", began.elapsed().as_secs_f64());
        }
        sh.in_flight.lock().insert(id, (hash.clone(), Instant::now()));
        let which = match translate(&bytes) {
            Ok(true) => 0,
            Ok(false) => 1,
            Err(why) => {
                println!("warm-up      refused {hash}: {why}");
                2
            }
        };
        let took = sh.in_flight.lock().remove(&id).map_or(0.0, |(_, t)| t.elapsed().as_secs_f64());
        if took >= 10.0 {
            println!("warm-up      slow translation {hash} took {took:.0} s");
        }
        sh.counts[which].fetch_add(1, Ordering::Relaxed);
    }
}

fn wait(sh: &Shared, s: &Settings, next: &AtomicUsize, total: usize, skipped: &mut HashSet<String>) {
    let max = Duration::from_secs(s.max_s);
    let (mut beat, mut beat_at, mut beat_count) = (Instant::now(), 0usize, 0usize);
    loop {
        let taken = next.load(Ordering::Relaxed) >= total || sh.counts[3].load(Ordering::Relaxed) > 0;
        let active = sh.active.load(Ordering::Acquire);
        let over: Vec<String> = if s.max_s == 0 {
            Vec::new()
        } else {
            sh.in_flight.lock().values().filter(|(_, t)| t.elapsed() >= max).map(|(h, _)| h.clone()).collect()
        };
        if active == 0 {
            return;
        }
        if may_go_on(taken, active, over.len()) {
            for h in over {
                if skipped.insert(h.clone()) {
                    println!(
                        "warm-up      skipped {h}: translating for over {} s (VICTORY_WARM_TRANSLATE_MAX_S); \
                         its pipelines are not built",
                        s.max_s
                    );
                }
            }
            return;
        }
        // The harness stops a warm that prints nothing for VICTORY_WARM_STALL_MIN: say so while it moves.
        let done: usize = sh.counts.iter().take(3).map(|c| c.load(Ordering::Relaxed)).sum();
        if beat.elapsed() >= Duration::from_secs(30) {
            if done != beat_count || taken != (beat_at != 0) {
                println!("warm-up      {done} shaders translated so far, {} running", active);
            }
            (beat, beat_at, beat_count) = (Instant::now(), usize::from(taken), done);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_work_and_for_workers_inside_their_time_box() {
        assert!(!may_go_on(false, 3, 3), "shaders left to take");
        assert!(!may_go_on(true, 3, 2), "one worker is still inside its box");
        assert!(may_go_on(true, 3, 3), "every remaining worker is stuck");
        assert!(may_go_on(true, 0, 0));
    }

    #[test]
    fn a_translation_that_panics_is_a_refusal_with_its_message() {
        let r = translate_with(|| panic!("index out of bounds: the len is 39 but the index is 58"));
        assert_eq!(r, Err("translator panic: index out of bounds: the len is 39 but the index is 58".to_owned()));
        assert_eq!(translate_with(|| Ok(false)), Ok(true), "the thread goes on: not there before = translated now");
    }

    fn shared() -> Arc<Shared> {
        Arc::new(Shared {
            active: AtomicUsize::new(0),
            counts: Default::default(),
            done: Mutex::new(HashSet::new()),
            kept: Mutex::new(HashMap::new()),
            in_flight: Mutex::new(HashMap::new()),
        })
    }

    #[test]
    fn a_worker_that_dies_does_not_leave_the_caller_waiting() {
        let sh = shared();
        let s = Settings { all: true, wanted: HashSet::new(), needed: Default::default(), limit: None, threads: 2, max_s: 0 };
        let next = AtomicUsize::new(3);
        for _ in 0..2 {
            sh.active.fetch_add(1, Ordering::AcqRel);
        }
        // One worker dies holding an in-flight entry, the other finishes: with `max_s == 0`
        // (no time box) the old code waited for ever on the count the dead one never lowered.
        let dead = Arc::clone(&sh);
        let h = std::thread::spawn(move || {
            let _active = ActiveGuard(&dead.active);
            dead.in_flight.lock().insert(7, ("dead".into(), Instant::now()));
            panic!("worker bug outside translate");
        });
        assert!(h.join().is_err());
        sh.active.fetch_sub(1, Ordering::AcqRel);
        let (tx, rx) = std::sync::mpsc::channel();
        let sh2 = Arc::clone(&sh);
        std::thread::spawn(move || {
            wait(&sh2, &s, &next, 3, &mut HashSet::new());
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("wait() returned");
    }

    #[test]
    fn entries_with_a_skipped_shader_are_dropped() {
        let skipped: HashSet<String> = ["bad".to_owned()].into();
        let (kept, dropped) = without_skipped(
            vec![vec!["a", "b"], vec!["a", "bad"], vec!["c"]],
            |e| e.iter().map(|s| (*s).to_owned()).collect(),
            &skipped,
        );
        assert_eq!(kept, vec![vec!["a", "b"], vec!["c"]]);
        assert_eq!(dropped, 1);
    }
}
