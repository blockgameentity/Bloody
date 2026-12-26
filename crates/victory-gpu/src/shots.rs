//! `VICTORY_SHOTS=<from>:<to>:<step>` (soak `--shots`): the shown picture alone, half size, at each step of the time after the first
//! world frame, so one load gives the whole scene. Off by default.
//!
//! The time is `victory_core::world_clock`'s: title time with `VICTORY_FRAME_CLOCK`, real time without. No pass dump runs and nothing is
//! walked at submission. The present only records one copy; a worker of its own reads it back, writes
//! `<VICTORY_SCREENSHOT_DIR>/shots/w0012.400.png` and adds a line to `shots/index.txt` (`time file frame`). With the clock locked a
//! present waits (at most [`WAIT`]) for the picture before it rather than miss its own moment; the clock is held meanwhile.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire}};
use std::time::{Duration, Instant};

use victory_core::shots::Spec;
use victory_core::world_clock;

use crate::screenshot::dump_async::Dumper;
use crate::target::shown_async::{PendingPng, begin_png};

/// Longest a present waits for the worker, the queue lock and the dump's memory budget, with the clock locked.
const WAIT: Duration = Duration::from_secs(5);

struct Shots {
    spec: Spec,
    dir: PathBuf,
    worker: Dumper,
    /// The next picture's number.
    next: AtomicU64,
}

fn shots() -> Option<&'static Shots> {
    static S: OnceLock<Option<Shots>> = OnceLock::new();
    S.get_or_init(|| {
        let text = std::env::var("VICTORY_SHOTS").ok().filter(|v| !v.trim().is_empty())?;
        let Some(spec) = Spec::parse(&text) else {
            tracing::error!(text, "VICTORY_SHOTS wants <from>:<to>:<step> in seconds: ignored");
            return None;
        };
        let dir = std::env::var_os("VICTORY_SCREENSHOT_DIR").map_or_else(|| PathBuf::from("."), PathBuf::from).join("shots");
        if let Err(why) = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(dir.join(INDEX), "# seconds after the first world frame, file, frame\n")) {
            tracing::error!(%why, dir = %dir.display(), "VICTORY_SHOTS: no folder, no pictures");
            return None;
        }
        tracing::info!(count = spec.count(), dir = %dir.display(), "VICTORY_SHOTS: {text}");
        Some(Shots { spec, dir, worker: Dumper::spawn(), next: AtomicU64::new(0) })
    })
    .as_ref()
}

const INDEX: &str = "index.txt";

/// Runs `f` until it answers something else than `None`: once, or for [`WAIT`] when the clock is locked.
fn retry<T>(mut f: impl FnMut() -> Option<T>) -> Option<T> {
    let until = Instant::now() + if world_clock::locks() { WAIT } else { Duration::ZERO };
    loop {
        if let Some(v) = f() {
            return Some(v);
        }
        if Instant::now() >= until {
            return None;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Called for every present once its work is issued.
pub(crate) fn on_present(frame: u64, shown: Option<usize>) {
    let Some(s) = shots() else { return };
    let (Some(at), Some(key)) = (world_clock::at_frame(frame), shown) else { return };
    let next = s.next.load(Acquire);
    let Some(after) = s.spec.due(at, next) else { return };
    let Some(shared) = crate::record::shared() else { return };
    let _hold = world_clock::hold();
    let Some(claim) = retry(|| s.worker.try_claim()) else { return };
    let file = format!("w{at:08.3}.png");
    let path = s.dir.join(&file);
    let mut why = String::new();
    let begun = retry(|| match begin_png(shared.device(), &path, Some(key), false) {
        Ok(p) => Some(p),
        Err(e) => {
            why = e;
            None
        }
    });
    let Some(pending) = begun else {
        // Asked again at the next present.
        tracing::info!(frame, at, why, "VICTORY_SHOTS: no picture of this frame");
        return;
    };
    s.next.store(after, std::sync::atomic::Ordering::Release);
    let index = s.dir.join(INDEX);
    claim.run(move || match PendingPng::finish_half(pending).and_then(|()| add_line(&index, at, &file, frame)) {
        Ok(()) => {
            static WRITTEN: AtomicU64 = AtomicU64::new(0);
            let n = WRITTEN.fetch_add(1, AcqRel) + 1;
            tracing::info!(n, at, frame, file, "VICTORY_SHOTS: picture written");
        }
        Err(why) => tracing::warn!(frame, at, %why, "VICTORY_SHOTS: a picture is lost"),
    });
}

fn add_line(index: &Path, at: f64, file: &str, frame: u64) -> Result<(), String> {
    use std::io::Write;
    let line = format!("{at:.3} {file} {frame}\n");
    std::fs::OpenOptions::new().append(true).create(true).open(index).and_then(|mut f| f.write_all(line.as_bytes())).map_err(|e| format!("{}: {e}", index.display()))
}
