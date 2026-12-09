//! Frame capture (`VICTORY_CAPTURE=<dir>`, Linux): one presented frame's
//! command streams and the world they ran in, written as a
//! `victory_vulkan::capture` file that `victory replay` runs again.
//!
//! - `VICTORY_CAPTURE_FRAME=<n>`: the first frame numbered `n` or later.
//!
//! The captured frame is the one *after* the present that matched: at that
//! present the title is quiet, the queues are drained and the render targets and
//! UAVs used in the last `VICTORY_CAPTURE_RECENT_FRAMES` (2) frames are read
//! back (the history a frame loads); the next frame is encoded; at its present
//! the textures it samples are read back. A target whose first use is a clear
//! keeps no contents. Image contents: colour 2D images only; depth and other
//! formats go into `not_captured` unless cleared first.
//! - `VICTORY_CAPTURE_KEEP=<needle>`: the first frame whose summary (one line
//!   per pass and per `draw|dispatch <shaders>`) holds the needle, like
//!   `VICTORY_FRAME_DUMP_KEEP`.
//! - neither: the first frame with 200 or more draws and dispatches.
//! - `VICTORY_CAPTURE_MAX_MIB=<n>`: the raw size bound (default 4096).
//!
//! One capture per process. Submissions are encoded as they are made (after
//! pipeline injection, where `frame_dump` also looks); the world is read at
//! the frame's present. See `collect` for what is and is not captured.

mod collect;
mod snap;
pub(crate) mod pipes;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use victory_vulkan::capture::CmdRec;
use victory_vulkan::stream::{Command, Stream};

static ARMED: AtomicBool = AtomicBool::new(false);
static DONE: AtomicBool = AtomicBool::new(false);

/// Where captures go; `None` unless `VICTORY_CAPTURE` names a folder (and not
/// on Windows, where that variable names the older PNG capture).
pub(crate) fn dir() -> Option<&'static PathBuf> {
    static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        if cfg!(windows) {
            return None;
        }
        std::env::var_os("VICTORY_CAPTURE").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from)
    })
    .as_ref()
}

/// Arms the capture's shadows. Called when the queue opens, before any
/// descriptor is written: a slot written earlier would be missing.
pub(crate) fn init() {
    if dir().is_some() {
        victory_vulkan::capture::shadow::arm();
        ARMED.store(true, Ordering::Release);
        tracing::info!(dir = ?dir(), "VICTORY_CAPTURE: armed; one frame will be written");
    }
}

/// Whether a capture is armed and has not yet been taken.
#[inline]
pub(crate) fn armed() -> bool {
    ARMED.load(Ordering::Acquire)
}

#[derive(Default)]
pub(crate) struct Frame {
    pub subs: Vec<(u32, bool, Vec<CmdRec>)>,
    pub unsupported: BTreeMap<String, u64>,
    pub lines: BTreeSet<String>,
    pub work: u64,
}

/// What the capture is doing: tallying frames to find its frame, or holding the
/// initial image state and encoding the frame after the one that matched.
#[derive(Default)]
struct State {
    frame: Frame,
    collecting: Option<String>,
    initial: Option<snap::Reading>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// One submission's streams, encoded into the frame being collected.
pub(crate) fn on_submission(queue_kind: u32, compute: bool, streams: &[Stream]) {
    if !armed() || DONE.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = STATE.lock();
    let state = guard.get_or_insert_with(State::default);
    let encode = state.collecting.is_some();
    let frame = &mut state.frame;
    let mut label = String::from("-");
    for stream in streams {
        let mut recs = Vec::with_capacity(if encode { stream.len() } else { 0 });
        for c in stream.commands() {
            if encode {
                match victory_vulkan::capture::encode::encode(c) {
                    Ok(rec) => recs.push(rec),
                    Err(e) => *frame.unsupported.entry(e.0.to_owned()).or_default() += 1,
                }
            }
            match c {
                Command::BindPipeline { pipeline, .. } => {
                    label = crate::frame_dump::pipeline_label(victory_vulkan::stream::handles::pipeline_raw(*pipeline))
                        .unwrap_or_else(|| "?".into());
                }
                Command::BeginTarget { color, extent, .. } => {
                    frame.lines.insert(format!("pass {}x{} colour={}", extent.width, extent.height, color.len()));
                }
                Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                    frame.work += 1;
                    frame.lines.insert(format!("dispatch {label}"));
                }
                Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DrawIndirect { .. }
                | Command::DrawIndexedIndirect { .. }
                | Command::DrawIndirectCount { .. }
                | Command::DrawIndexedIndirectCount { .. }
                | Command::MultiDraw { .. }
                | Command::MultiDrawIndexed { .. }
                | Command::DrawMeshTasks { .. }
                | Command::DrawMeshTasksIndirect { .. }
                | Command::DrawMeshTasksIndirectCount { .. } => {
                    frame.work += 1;
                    frame.lines.insert(format!("draw {label}"));
                }
                _ => {}
            }
        }
        if encode {
            frame.subs.push((queue_kind, compute, recs));
        }
    }
}

/// What picks the frame.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Latch {
    Frame(u64),
    Needle(String),
    Busy,
}

impl Latch {
    pub(crate) fn from_env() -> Latch {
        let get = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        if let Some(n) = get("VICTORY_CAPTURE_KEEP") {
            Latch::Needle(n)
        } else if let Some(n) = get("VICTORY_CAPTURE_FRAME").and_then(|s| s.parse().ok()) {
            Latch::Frame(n)
        } else {
            Latch::Busy
        }
    }

    /// Why `frame` (number `n`) is taken, or `None`.
    pub(crate) fn matches(&self, n: u64, frame: &Frame) -> Option<String> {
        match self {
            Latch::Frame(want) => (n + 1 >= *want && frame.work > 0).then(|| format!("frame {} (>= {want})", n + 1)),
            Latch::Needle(needle) => frame
                .lines
                .iter()
                .find(|l| l.contains(needle.as_str()))
                .map(|l| format!("needle {needle:?} in {l:?}")),
            Latch::Busy => (frame.work >= 200).then(|| format!("first frame with {} draws+dispatches", frame.work)),
        }
    }
}

/// A present. Idle: if the latch matches the frame just finished, read the
/// render targets' initial state now and capture the *next* frame (the one
/// that starts from it). Collecting: the frame that began at the last present is
/// complete, so write the capture.
pub(crate) fn on_present(n: u64, shown: Option<usize>) {
    if !armed() || DONE.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = STATE.lock();
    let Some(state) = guard.as_mut() else { return };
    let Some(why) = state.collecting.clone() else {
        let Some(why) = Latch::from_env().matches(n, &state.frame) else {
            state.frame = Frame::default();
            return;
        };
        let min = n.saturating_sub(snap::recent_frames());
        state.frame = Frame::default();
        state.initial = Some(snap::begin("initial render targets", min, |c| c.writable && c.recent));
        state.collecting = Some(format!("{why}; captured frame is the next one ({})", n + 1));
        tracing::info!(frame = n + 1, "VICTORY_CAPTURE: initial image copies enqueued; collecting the next frame");
        return;
    };
    let State { frame, initial, .. } = std::mem::take(&mut *state);
    drop(guard);
    DONE.store(true, Ordering::Relaxed);
    let Some(dir) = dir() else { return };
    let presented = shown.and_then(crate::target::image_of_key);
    let job = collect::prepare(dir, n, &why, frame, initial.unwrap_or_default(), presented);
    // The rest is the capture thread's: the title carries on.
    let spawned = std::thread::Builder::new().name("capture".into()).spawn(move || match job.run() {
        Ok(report) => tracing::info!(%report, "frame capture written"),
        Err(e) => tracing::error!(%e, "frame capture failed: no .vcap was left behind"),
    });
    if let Err(e) = spawned {
        tracing::error!(%e, "frame capture: the capture thread would not start");
    }
}
