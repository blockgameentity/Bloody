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

fn translate(bytes: &[u8]) -> Result<bool, ()> {
    #[cfg(windows)]
    return victory_hle::modules::d3d12x::warm_shader(bytes).map_err(|_| ());
    #[cfg(not(windows))]
    victory_shaders::fast_cache::precompile_container(bytes)
        .map(|was_there| !was_there)
        .map_err(|_| ())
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
            for id in 0..workers {
                shared.active.fetch_add(1, Ordering::AcqRel);
                let (shared, s, jobs, next) =
                    (Arc::clone(&shared), Arc::clone(&s), Arc::clone(&jobs), Arc::clone(&next));
                std::thread::spawn(move || {
                    work(id, &shared, &s, &jobs, &next, began);
                    shared.active.fetch_sub(1, Ordering::AcqRel);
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
            Err(()) => 2,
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

/// The executables and libraries beside the given files and directories (and
/// beside the game directory): the title and its DLLs carry shader containers
/// of their own that `shaders.rpf` does not (the ray-tracing structure
/// builder's compute programs, the upscaler, a few blit/clear pipelines of
/// the title), and a recorded pipeline may name one. Already-listed paths and
/// non-files are left out; the order of `paths` is kept, the additions follow.
pub fn with_binaries(paths: Vec<std::path::PathBuf>, game_dir: Option<&Path>) -> Vec<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = game_dir.map(Path::to_path_buf).into_iter().collect();
    for p in &paths {
        let dir = if p.is_dir() { Some(p.as_path()) } else { p.parent() };
        if let Some(d) = dir.filter(|d| !d.as_os_str().is_empty()) {
            dirs.push(d.to_path_buf());
        }
    }
    let mut out = paths;
    let mut seen = HashSet::new();
    for dir in dirs {
        if !seen.insert(dir.clone()) {
            continue;
        }
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        let mut found: Vec<_> = read
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_binary(p))
            .collect();
        found.sort();
        for f in found {
            if !out.contains(&f) && !out.iter().any(|o| f.starts_with(o) && o.is_dir()) {
                out.push(f);
            }
        }
    }
    out
}

fn is_binary(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "exe" | "dll"))
}

#[cfg(test)]
mod bin_tests {
    use super::*;

    #[test]
    fn binaries_beside_a_file_are_appended_once() {
        let d = std::env::temp_dir().join(format!("warm-bin-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for n in ["shaders.rpf", "game.exe", "Bvh.DLL", "readme.txt"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let rpf = d.join("shaders.rpf");
        let got = with_binaries(vec![rpf.clone()], Some(&d));
        assert_eq!(got, vec![rpf, d.join("Bvh.DLL"), d.join("game.exe")]);
        // a directory already covers its files
        let got = with_binaries(vec![d.clone()], None);
        assert_eq!(got, vec![d.clone()]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
