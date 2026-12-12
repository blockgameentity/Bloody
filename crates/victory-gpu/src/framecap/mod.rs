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
//! - `VICTORY_CAPTURE_WORLD=<min>` (`--capture world[:min]`): the first frame whose G-buffer pass (4+ colour
//!   attachments) holds `min` (default 50) direct draws; `VICTORY_CAPTURE_WORLD_INDIRECT=1` counts indirect ones.
//! - `VICTORY_CAPTURE_AT=<s>` (`--capture at:<s>`): the first frame with work `s` seconds after arming.
//! - `VICTORY_CAPTURE_AUTO=1`: the first lit-world frame (see [`Latch::Lit`]).
//! - neither: the first frame with 200 or more draws and dispatches.
//! - `VICTORY_CAPTURE_MAX_MIB=<n>`: the bound on the raw size of the file (default 12288); what does not fit is dropped and listed in `not_captured`.
//! - `VICTORY_CAPTURE_RAM_MIB=<n>`: the bound on extra RAM the capture holds (default 512): image staging in flight (half), the compression batch and the ring. Image contents and root-target spans go through disk scratch files (`spill`), never RAM; set `VICTORY_CAPTURE_KEEP_MIB` for disk.
//!
//! One capture per process. Submissions are encoded as they are made (after
//! pipeline injection, where `frame_dump` also looks); the world is read at
//! the frame's present. See `collect` for what is and is not captured.

mod cleared;
pub(crate) mod collect;
pub(crate) mod hostargs;
mod out;
mod roots;
mod snap;
mod spill;
mod world;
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

/// When the capture was armed.
pub(crate) fn armed_at() -> std::time::Instant {
    static AT: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *AT.get_or_init(std::time::Instant::now)
}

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
        armed_at();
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
    /// `(pipeline handle, is a dispatch)` that did work, and `(w, h, colour count)` of passes:
    /// kept only for a needle latch, which is the one that reads text.
    pub pipes: std::collections::HashSet<(u64, bool)>,
    pub passes: std::collections::HashSet<(u32, u32, usize)>,
    pub work: u64,
    /// Draws into G-buffer passes (the `world` latch).
    pub(crate) gbuffer: world::Gbuffer,
    /// Host-written transients as they were at submission (`hostargs`).
    pub(crate) host: hostargs::Taken,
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
    let want_lines = matches!(latch(), Latch::Needle(_) | Latch::Lit);
    let mut pipe = 0u64;
    let mut gbuf = frame.gbuffer;
    let mut ranges: Option<Vec<crate::resource::ImportRange>> = None;
    for stream in streams {
        let mut recs = Vec::with_capacity(if encode { stream.len() } else { 0 });
        let sub = frame.subs.len() as u32;
        for c in stream.commands() {
            if encode {
                match victory_vulkan::capture::encode::encode(c) {
                    Ok(rec) => {
                        if hostargs::wants(&rec) {
                            let r = ranges.get_or_insert_with(crate::resource::import_ranges);
                            hostargs::note(&mut frame.host, sub, recs.len() as u32, &rec, r, &collect::read_own);
                        }
                        if let Some(off) = roots::block_offset(&rec) {
                            let r = ranges.get_or_insert_with(crate::resource::import_ranges);
                            roots::note(&mut frame.host.roots, sub, off, r, &collect::read_own);
                        }
                        recs.push(rec);
                    }
                    Err(e) => *frame.unsupported.entry(e.0.to_owned()).or_default() += 1,
                }
            }
            if let Some(ind) = world::draw_kind(c) {
                gbuf.draw(ind);
            }
            match c {
                Command::BindPipeline { pipeline, .. } => {
                    pipe = victory_vulkan::stream::handles::pipeline_raw(*pipeline);
                }
                Command::BeginTarget { color, extent, .. } => {
                    gbuf.pass(color.len());
                    if want_lines {
                        frame.passes.insert((extent.width, extent.height, color.len()));
                    }
                }
                Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                    frame.work += 1;
                    if want_lines {
                        frame.pipes.insert((pipe, true));
                    }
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
                    if want_lines {
                        frame.pipes.insert((pipe, false));
                    }
                }
                _ => {}
            }
        }
        frame.gbuffer = gbuf;
        if encode {
            frame.subs.push((queue_kind, compute, recs));
        }
    }
}

/// `--capture auto`: the draws that make a frame the lit world (harness `milestones.rs`: `LIT_DRAWN`,
/// and the mesh and deferred pipelines it waits for).
pub(crate) const LIT_WORK: u64 = 200;
pub(crate) const LIT_MESH: &str = "MS_VS_Transform";
pub(crate) const LIT_DEFERRED: &str = "PS_DeferredTextured";

/// What picks the frame.
#[derive(Debug, PartialEq)]
pub(crate) enum Latch {
    Frame(u64),
    Needle(String),
    /// The soak's `--capture auto`: the world is lit (the harness's `lit` milestone): mesh and
    /// deferred pipelines both drew and the frame has [`LIT_WORK`] or more draws and dispatches.
    Lit,
    /// `--capture world[:N]`: the G-buffer pass holds N direct draws (see [`world`]).
    World { min: u64, any: bool },
    /// `--capture at:<s>`: the first frame with work after `s` seconds.
    At(f64),
    /// `--capture settled`: a lit-world frame after the compile queue drained ([`crate::settled`]).
    Settled,
    Busy,
}

impl Latch {
    pub(crate) fn from_env() -> Latch {
        let get = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        if let Some(n) = get("VICTORY_CAPTURE_KEEP") {
            Latch::Needle(n)
        } else if let Some(s) = get("VICTORY_CAPTURE_AT").and_then(|s| s.parse::<f64>().ok()) {
            Latch::At(s)
        } else if let Some(m) = get("VICTORY_CAPTURE_WORLD") {
            let any = get("VICTORY_CAPTURE_WORLD_INDIRECT").is_some_and(|v| v != "0");
            Latch::World { min: m.parse().unwrap_or(world::WORLD_MIN), any }
        } else if get("VICTORY_CAPTURE_SETTLED").is_some_and(|v| v != "0") {
            Latch::Settled
        } else if get("VICTORY_CAPTURE_AUTO").is_some_and(|v| v != "0") {
            Latch::Lit
        } else if let Some(n) = get("VICTORY_CAPTURE_FRAME").and_then(|s| s.parse().ok()) {
            Latch::Frame(n)
        } else {
            Latch::Busy
        }
    }

    /// The summary lines of a frame (what a needle is looked for in), with
    /// `label` naming a pipeline handle; built once per frame, only for a needle.
    fn lines(frame: &Frame, label: &dyn Fn(u64) -> String) -> BTreeSet<String> {
        let passes = frame.passes.iter().map(|(w, h, c)| format!("pass {w}x{h} colour={c}"));
        let work = frame.pipes.iter().map(|(p, dispatch)| format!("{} {}", if *dispatch { "dispatch" } else { "draw" }, label(*p)));
        passes.chain(work).collect()
    }

    /// Why `frame` (number `n`) is taken, or `None`.
    pub(crate) fn matches(&self, n: u64, frame: &Frame) -> Option<String> {
        self.matches_with(n, frame, &|p| crate::frame_dump::pipeline_label(p).unwrap_or_else(|| "?".into()))
    }

    pub(crate) fn matches_with(&self, n: u64, frame: &Frame, label: &dyn Fn(u64) -> String) -> Option<String> {
        match self {
            Latch::Frame(want) => (n + 1 >= *want && frame.work > 0).then(|| format!("frame {} (>= {want})", n + 1)),
            Latch::Needle(needle) => Self::lines(frame, label)
                .into_iter()
                .find(|l| l.contains(needle.as_str()))
                .map(|l| format!("needle {needle:?} in {l:?}")),
            Latch::Lit => {
                let lines = Self::lines(frame, label);
                let has = |s: &str| lines.iter().any(|l| l.contains(s));
                (frame.work >= LIT_WORK && has(LIT_MESH) && has(LIT_DEFERRED))
                    .then(|| format!("lit world: {} draws+dispatches with {LIT_MESH} and {LIT_DEFERRED}", frame.work))
            }
            Latch::Settled => {
                let lines = Self::lines(frame, label);
                let has = |s: &str| lines.iter().any(|l| l.contains(s));
                (crate::settled::is_settled() && frame.work >= LIT_WORK && has(LIT_MESH) && has(LIT_DEFERRED))
                    .then(|| format!("settled lit world: {} draws+dispatches, compile queue drained", frame.work))
            }
            Latch::World { min, any } => world::world_why(frame, *min, *any),
            Latch::At(s) => world::at_why(frame, *s, world::elapsed()),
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
        let Some(why) = latch().matches(n, &state.frame) else {
            state.frame = Frame::default();
            return;
        };
        crate::settled::pending_line("capture", n + 1);
        let min = n.saturating_sub(snap::recent_frames());
        state.frame = Frame::default();
        state.initial = Some(match spill::Spill::create(dir().map_or(std::path::Path::new("."), |d| d.as_path())) {
            Ok(spill) => snap::begin("initial render targets", min, std::sync::Arc::new(spill), |c| c.writable && c.recent),
            Err(e) => {
                tracing::error!(%e, "VICTORY_CAPTURE: no scratch file, no initial image contents");
                snap::Reading::default()
            }
        });
        state.collecting = Some(format!("{why}; captured frame is the next one ({})", n + 1));
        tracing::info!(frame = n + 1, "VICTORY_CAPTURE: initial image copies enqueued; collecting the next frame");
        return;
    };
    let State { frame, initial, .. } = std::mem::take(&mut *state);
    drop(guard);
    DONE.store(true, Ordering::Relaxed);
    let Some(dir) = dir() else { return };
    let presented = shown.and_then(crate::target::image_of_key);
    // The captured frame's own pass targets, beside the `.vcap` (`VICTORY_PASS_TARGETS=1`): what a
    // replay of it is held against (`framereplay::fidelity`).
    if std::env::var_os("VICTORY_PASS_TARGETS").is_some_and(|v| !v.is_empty() && v != "0")
        && let Some(queue) = crate::record::shared()
    {
        crate::screenshot::dump_pass_targets(queue.device(), dir, n, shown);
        tracing::info!(frame = n, dir = %dir.display(), "VICTORY_CAPTURE: pass targets of the captured frame written");
    }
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

/// The latch, read from the environment once.
fn latch() -> &'static Latch {
    static LATCH: std::sync::OnceLock<Latch> = std::sync::OnceLock::new();
    LATCH.get_or_init(Latch::from_env)
}
