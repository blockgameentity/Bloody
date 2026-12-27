//! `VICTORY_DUMP_IMAGES=<shader substring>:<slots>[,...]`: the contents of the GPU-written images
//! a named shader's root tables hold, read back right after that dispatch or draw.
//!
//! * `<shader substring>` is matched against the shader label (`<hash>(<name>)`; a draw's label
//!   joins its stages with `+`): `CS_MaterialTiles`, `25aa0b52c18f84be`, `TL_PS_`.
//! * `<slots>` is `all` or `+`-separated table slots: a hex number is the byte offset in the table
//!   (`0x60` = slot 3, the way `archdiff` and the notes print them), a decimal one the slot index.
//!   Every root table is searched. `CS_MaterialTiles:0+0x20+0x60+0x80` is the two bit images
//!   and the two cell images.
//! * `<draw>:rt0` copies the first color attachment immediately after that draw.
//!   `<draw>:rt0pair` also copies RT0 immediately before the recorded draw.
//!   The end-of-frame PNG can include later writers to the same image.
//! * When: with `VICTORY_DUMP_AT=t:75,105` once at each time (the first matching work after it,
//!   into `<VICTORY_SCREENSHOT_DIR>/at-<s>/images/`), with `VICTORY_DUMP_AT=settled` once the
//!   compile queue settled, else on the first `VICTORY_DUMP_IMAGES_ROUNDS` (1) frames that have
//!   matching work (`<VICTORY_SCREENSHOT_DIR>/images/`). Each spec fires once per round by default.
//!   Set `VICTORY_DUMP_IMAGES_REPEAT=N` to capture up to N matching draws or dispatches per
//!   spec per round, still subject to the image and staging budgets.
//!
//! The recording pushes a `CopyImageToBuffer` of mip 0 / layer 0 of every matching image into a
//! staging buffer, in the stream right after the work (the image is whatever the GPU left: the
//! snapshot is *after* that dispatch, like `args_snap`), plus a tagged 8-byte copy past the images the
//! submission path finds again; once the queue completed it, `<seq>-<shader>-r<root>s<slot>-<srv|uav>`
//! `.raw` (bytes as copied), `.png` (opaque, scaled by the maximum, small images enlarged) and
//! `.cells.txt` (ranges, value histogram, bit census, per-cell grids; `texels::report`) are
//! written, and `index.txt` lists every image with its decoded view (`views::ImageView`).
//! Depth images give the depth aspect (24-bit depth in the low 24 bits of a 32-bit word) and, for a
//! depth-stencil image, a second `<name>-stencil` entry (R8_UINT, `VICTORY_DUMP_STENCIL=0` = off).
//! A **block-compressed** 2D texture (since 2026-12-27; skipped before) is copied with all its levels: `.dds` beside the `.raw`, and in the index
//! a hash and the share of zero blocks of each level (`dds.rs`): the maps of a material, compared between two runs. `VICTORY_DUMP_BLOCKS=0` = skipped.
//! A **3D image** is copied whole: every z slice, tightly, in one `.raw`; the index head line says
//! `WxHxD` (`layout.rs`; `VICTORY_DUMP_SLICES=0` = slice 0 only, the old dump).
//!
//! `VICTORY_DUMP_AFTER=<hash>[,<hash>]` (`snapshot.rs`; works with or without `VICTORY_DUMP_IMAGES`): right after
//! each dispatch or draw of a program whose label holds the hash, the UAV images (and RT0 of a draw) its tables name
//! are copied under `<name>-after-<hash8>-<n>` (`VICTORY_DUMP_AFTER_MAX`, 4 runs per round), into the same round and
//! directory as the consumers' images. Round and views share a frame: the frame dump also writes `[VIEWS]` and the
//! buffers for the round's frame (`VICTORY_DUMP_SYNC=0` = the periodic cadence only).
//!
//! `VICTORY_DUMP_IMAGES_OPEN=<hash>` (off when unset): a round opens only at the work of a program whose label holds
//! the hash, which must itself be named in `VICTORY_DUMP_IMAGES` or `VICTORY_DUMP_AFTER`. Name the first producer of a
//! chain: a round that opens at the consumer has missed that frame's producers and spends the consumer's spec on it.
//!
//! Memory (`stage`, `write`, [`crate::dump_mem`]): the copies wait in a device-memory buffer (`VICTORY_DUMP_VRAM=0`: host
//! memory, exact size) and are read back one image at a time through one reused host window, on the
//! `img-dump-write` thread; the host bytes held at once stay under `VICTORY_DUMP_MEM_MIB` (256), and a round
//! that would cross the soak's PSS ceiling (`VICTORY_PSS_CEILING_MIB`) is skipped and logged. The old
//! `VICTORY_SNAPSHOT_BUDGET_MIB` no longer applies here.
//!
//! Caps: `VICTORY_DUMP_IMAGES_MAX` images per round (160), 128 MiB each, `VICTORY_DUMP_IMAGES_CELL` texels
//! per cell side (0/unset: 20 columns), `VICTORY_DUMP_IMAGES_FRAMES` frames a round stays open (3: a round
//! opens mid-frame at the first matching work, so a shader earlier in that frame would be missed).
//! Off, and free, when unset.
//!
//! `VICTORY_DRAW_COVERAGE=1` (`coverage`) says which draw wrote which part of a frame.

mod attachment;
mod constants;
mod coverage;
mod dds;
mod layout;
mod skin_inputs;
mod snapshot;
mod stage;
mod texels;
mod views;
mod write;
mod writers;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::copy_memory::MemoryCopy;
use victory_vulkan::stream::{Command, Stream, handles};

pub(crate) use views::image_view;

use crate::object::This;

/// Set in a tagged copy's `note` (`args_snap` uses bit 62).
const NOTE: u64 = 1 << 61;
/// A 3440x1440 RGBA32F image is 76 MiB.
const MAX_IMAGE_BYTES: u64 = 128 << 20;
const MAX_TABLE_SLOTS: u64 = 256;
/// Jobs recorded and never issued (a reset list) are dropped past this.
const KEPT: usize = 256;

#[derive(Debug, PartialEq, Eq)]
struct Spec {
    needle: String,
    /// Table slots; `None` = every image slot.
    slots: Option<Vec<u64>>,
}

/// `name:slots,name:slots` (see the module docs).
fn parse(raw: &str) -> Vec<Spec> {
    let mut out = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (needle, tail) = match part.rsplit_once(':') {
            Some((n, t)) if t == "all" || t.split('+').all(|s| slot_of(s).is_some()) => (n, Some(t)),
            _ => (part, None),
        };
        let slots = match tail {
            None | Some("all") => None,
            Some(t) => Some(t.split('+').filter_map(slot_of).collect()),
        };
        if !needle.is_empty() {
            out.push(Spec { needle: needle.to_owned(), slots });
        }
    }
    out
}

/// A table slot from `0x60` (byte offset) or `3` (index).
fn slot_of(tok: &str) -> Option<u64> {
    if tok == "rt0pair" { return Some(attachment::PAIR); }
    if tok == "rt0" { return Some(attachment::RT0); }
    match tok.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok().map(|o| o / 32),
        None => tok.parse().ok(),
    }
}

struct Config {
    specs: Vec<Spec>,
    max_images: u64,
    repeat: u64,
    cell: usize,
    rounds: u64,
    /// Frames a round stays open (`VICTORY_DUMP_IMAGES_FRAMES`, 3; 1 = the frame it opened in).
    window: u64,
    /// `VICTORY_DUMP_AFTER=<hash>[,<hash>]`: producers whose images are copied right after each run.
    after: Vec<String>,
    /// `VICTORY_DUMP_AFTER_MAX` (4): runs of one producer snapshotted per round.
    after_max: u64,
    /// `VICTORY_DUMP_IMAGES_OPEN=<hash>`: only this program's work opens a round (empty = any matching work).
    open: String,
}

fn config() -> &'static Option<Config> {
    static C: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let raw = std::env::var("VICTORY_DUMP_IMAGES").ok().filter(|v| !v.is_empty() && v != "0").unwrap_or_default();
        let specs = parse(&raw);
        let after = layout::parse_after(&std::env::var("VICTORY_DUMP_AFTER").unwrap_or_default());
        let num = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        (!specs.is_empty() || !after.is_empty()).then(|| Config {
            after,
            open: std::env::var("VICTORY_DUMP_IMAGES_OPEN").unwrap_or_default().trim().to_ascii_lowercase(),
            after_max: num("VICTORY_DUMP_AFTER_MAX", 4).max(1),
            specs,
            repeat: num("VICTORY_DUMP_IMAGES_REPEAT", 1).max(1),
            max_images: num("VICTORY_DUMP_IMAGES_MAX", 160),
            cell: num("VICTORY_DUMP_IMAGES_CELL", 0) as usize,
            rounds: num("VICTORY_DUMP_IMAGES_ROUNDS", 1),
            window: num("VICTORY_DUMP_IMAGES_FRAMES", 3).max(1),
        })
    })
}

/// Whether `VICTORY_DUMP_IMAGES` or `VICTORY_DUMP_AFTER` is set.
pub(crate) fn enabled() -> bool {
    config().is_some()
}

/// The frame the open round started in: the frame its images are of (`None`: dump off or no round open).
/// The frame dump (`[VIEWS]` and the buffers) is also written for this frame, so images and views agree.
pub(crate) fn round_frame() -> Option<u64> {
    config().as_ref()?;
    STATE.lock().round.as_ref().map(|r| r.frame)
}

pub(super) fn record_words(at: u64) -> Option<[u32; 8]> {
    let end = crate::resource::readable_end(at)?;
    // SAFETY: 32 readable bytes, checked against the readable end.
    (at + 32 <= end).then(|| unsafe { (at as *const [u32; 8]).read_unaligned() })
}

#[derive(Clone)]
struct Entry {
    name: String,
    width: u32,
    height: u32,
    /// Z slices copied (`1` for anything but a 3D image): slice `k` is `k * width * height * bpp` bytes in.
    depth: u32,
    /// Mip levels copied, one behind the other (more than one: a block-compressed texture, `dds`).
    levels: u32,
    /// The stencil aspect of the image (R8_UINT), not its depth or colour.
    stencil: bool,
    /// None for a block-compressed texture: no per-texel preview, a `.dds` instead.
    fmt: Option<texels::Fmt>,
    /// `(raw image, vk format number)`.
    image: (u64, i32),
    offset: u64,
    bytes: u64,
    desc: String,
}

struct Job {
    frame: u64,
    dir: PathBuf,
    label: String,
    entries: Vec<Entry>,
    constants: Option<constants::Snapshot>,
    /// The staging buffer and the budget bytes it holds; dropped when the files are written.
    held: stage::Held,
}

#[derive(Default)]
struct Round {
    frame: u64,
    /// Index into `settled::timed()` that opened it.
    due: Option<usize>,
    dir: PathBuf,
    fired: HashMap<usize, u64>,
    /// Runs of each `VICTORY_DUMP_AFTER` producer snapshotted this round.
    after_fired: HashMap<String, u64>,
}

impl Round {
    /// The number of the next snapshot of producer `hash` this round (1-based), or `None` once `limit` were taken.
    fn next_after(&mut self, hash: &str, limit: u64) -> Option<u64> {
        let n = self.after_fired.entry(hash.to_owned()).or_default();
        (*n < limit).then(|| {
            *n += 1;
            *n
        })
    }

    fn available(&self, spec: usize, limit: u64) -> bool {
        self.fired.get(&spec).copied().unwrap_or(0) < limit
    }

    fn claim(&mut self, hit: &[usize], limit: u64) -> bool {
        // Other lists can finish recording while we allocate staging. Don't emit a
        // partial match with slots from an already exhausted spec.
        if !hit.iter().all(|&i| self.available(i, limit)) {
            return false;
        }
        for &i in hit {
            *self.fired.entry(i).or_default() += 1;
        }
        true
    }
}

#[derive(Default)]
struct State {
    round: Option<Round>,
    next_due: usize,
    plain_rounds: u64,
    settled_done: bool,
}

static STATE: Mutex<State> = Mutex::new(State { round: None, next_due: 0, plain_rounds: 0, settled_done: false });
static TABLE: Mutex<Option<(HashMap<u64, Job>, Vec<u64>)>> = Mutex::new(None);
static DUE: Mutex<Vec<(bool, u64, Job)>> = Mutex::new(Vec::new());

static NEXT: AtomicU64 = AtomicU64::new(1);
static IMAGES: AtomicU64 = AtomicU64::new(0);
/// First frame after the open round (the cap applies until then); a new round resets `IMAGES`.
static ROUND_END: AtomicU64 = AtomicU64::new(0);

fn base_dir() -> PathBuf {
    std::env::var_os("VICTORY_SCREENSHOT_DIR").map_or_else(|| PathBuf::from("."), PathBuf::from)
}

/// The directory for the round that the work `label` at `frame` belongs to, opening one when it is time.
fn round_dir(st: &mut State, cfg: &Config, frame: u64, label: &str) -> Option<()> {
    if st.round.as_ref().is_some_and(|r| frame >= r.frame + cfg.window) {
        let r = st.round.take()?;
        match r.due {
            Some(_) => {
                let now = crate::settled::dump_clock().unwrap_or(0.0);
                let timed = crate::settled::timed();
                st.next_due = timed.iter().position(|&t| t > now).unwrap_or(timed.len());
            }
            None if std::env::var("VICTORY_DUMP_AT").is_ok_and(|v| v == "settled") => st.settled_done = true,
            None => st.plain_rounds += 1,
        }
    }
    if st.round.is_some() {
        return Some(());
    }
    if !label.contains(cfg.open.as_str()) {
        return None;
    }
    let timed = crate::settled::timed();
    let (due, dir) = if !timed.is_empty() {
        let now = crate::settled::dump_clock()?;
        let at = *timed.get(st.next_due)?;
        if now < at {
            return None;
        }
        (Some(st.next_due), base_dir().join(crate::settled::dump_dir(at)).join("images"))
    } else if std::env::var("VICTORY_DUMP_AT").is_ok_and(|v| v == "settled") {
        if st.settled_done || !crate::settled::is_settled() {
            return None;
        }
        (None, base_dir().join("images"))
    } else {
        if st.plain_rounds >= cfg.rounds {
            return None;
        }
        (None, base_dir().join("images"))
    };
    IMAGES.store(0, Relaxed);
    ROUND_END.store(frame + cfg.window, Relaxed);
    st.round = Some(Round { frame, due, dir, ..Round::default() });
    Some(())
}

/// The label of the bound draw: its stages' `hash(name)` joined with `+`.
fn draw_label(this: This) -> Option<String> {
    let state = crate::pipeline::draw_state::snapshot(this);
    let (_, shaders) = state.bind.as_ref()?;
    let parts: Vec<String> = shaders.iter().map(|s| victory_shaders::names::label(s.hash())).collect();
    Some(parts.join("+"))
}

/// The work the title just recorded on `this` (a dispatch when `compute`): when its shader is
/// asked for and a round is open, snapshots the images its root tables name. `push` appends a
/// command to the list's stream.
pub(crate) fn after_work(this: This, compute: bool, push: fn(This, Command)) {
    if compute {
        coverage::after_dispatch(this, push);
    } else {
        coverage::after_draw(this, push);
    }
    let Some(cfg) = config() else { return };
    snapshot::after_work(cfg, this, compute, push);
}

/// Counts why `after_work` returned early (`image dump: census ...`, logged at powers of two of the
/// calls that reached a spec check): b26d set `VICTORY_DUMP_IMAGES` and got neither a dump nor a
/// "nothing to dump" line, so something before the images was silent.
fn census(slot: usize, why: &str) {
    static C: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    let n = C[slot].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let all: Vec<u64> = C.iter().map(|c| c.load(Relaxed)).collect();
        tracing::info!("image dump: census [no_label, no_spec, no_round, fired, no_image_or_staging] = {all:?} (this: {why}) at frame {}", crate::frame::current());
    }
}

/// Why a matching shader produced no dump, logged for the first few (a spec that never fires was
/// the b17 question: nothing said whether the shader was not seen or its slots held no image).
fn skip_note(label: &str, skipped: &[String]) {
    static NOTES: AtomicU64 = AtomicU64::new(0);
    if NOTES.fetch_add(1, Relaxed) < 24 {
        let shown: Vec<&str> = skipped.iter().take(8).map(String::as_str).collect();
        tracing::info!("image dump: nothing to dump for {label} at frame {}: {}", crate::frame::current(), shown.join("; "));
    }
}

/// `streams` went out as `value` on a lane: their tagged copies are due once it completes.
pub(crate) fn issued_on(compute: bool, value: u64, streams: &[Stream], submit_frame: u64) {
    coverage::issued(compute, value, streams);
    writers::issued(streams);
    if !enabled() {
        return;
    }
    let mut table = TABLE.lock();
    let Some((jobs, order)) = table.as_mut() else { return };
    let mut due = DUE.lock();
    for stream in streams {
        for command in stream.commands() {
            if let Command::CopyMemory(copy) = command
                && copy.note & NOTE != 0
                && copy.note & (1 << 62) == 0
                && let Some(mut job) = jobs.remove(&(copy.note & !NOTE))
            {
                order.retain(|&i| i != copy.note & !NOTE);
                // Keep the title's recording frame for older tools. Argument snapshots
                // use the frame at queue issue, which can differ on pipelined lists.
                for entry in &mut job.entries {
                    use std::fmt::Write as _;
                    let _ = write!(entry.desc, " submit_frame={submit_frame}");
                }
                due.push((compute, value, job));
            }
        }
    }
}

/// The lane completed everything up to `done`: writes the files of the jobs it ran.
pub(crate) fn completed_on(compute: bool, done: u64) {
    coverage::completed(compute, done);
    if !enabled() {
        return;
    }
    let ready: Vec<Job> = {
        let mut due = DUE.lock();
        if due.is_empty() {
            return;
        }
        let (ready, kept): (Vec<_>, Vec<_>) = due.drain(..).partition(|(lane, at, _)| *lane == compute && *at <= done);
        *due = kept;
        ready.into_iter().map(|(_, _, j)| j).collect()
    };
    for job in ready {
        write::submit(job);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_counts_successful_matches_per_spec_and_round() {
        let mut r = Round::default();
        assert!(r.claim(&[0, 1], 2));
        assert!(r.claim(&[0], 2));
        assert!(!r.claim(&[1, 0], 2));
        assert!(r.claim(&[1], 2));
        assert!(!r.available(1, 2));
        assert!(Round::default().claim(&[0], 1));
    }

    #[test]
    fn only_the_named_program_opens_a_round_and_the_others_join_it() {
        let _serial = crate::test_serial::lock();
        let cfg = |open: &str| Config {
            specs: parse("ce74af93:0xf20"),
            max_images: 160,
            repeat: 1,
            cell: 0,
            rounds: 2,
            window: 3,
            after: vec!["0c9f3d9e".into()],
            after_max: 4,
            open: open.into(),
        };
        let (first, last) = ("0c9f3d9ebbfdbfb6(CS_Masks)", "606e9bee(VS)+ce74af936e809178(PS_Hair)");
        let mut st = State::default();
        let named = cfg("0c9f3d9e");
        // The consumer of a frame whose producer ran before the dump time must not open the round.
        assert!(round_dir(&mut st, &named, 10, last).is_none() && st.round.is_none());
        assert!(round_dir(&mut st, &named, 11, first).is_some());
        assert!(round_dir(&mut st, &named, 11, last).is_some());
        assert_eq!(st.round.as_ref().map(|r| r.frame), Some(11));
        // The round closes on time whoever asks, and the consumer cannot open the next one either.
        assert!(round_dir(&mut st, &named, 14, last).is_none() && st.round.is_none());
        assert_eq!(st.plain_rounds, 1);
        // Unset: any matching work opens it, as before.
        assert!(round_dir(&mut State::default(), &cfg(""), 10, last).is_some());
    }

    #[test]
    fn specs_split_shader_and_slots() {
        let _serial = crate::test_serial::lock();
        let s = parse("CS_MaterialTiles:0+0x20+0x60+0x80, TL_PS_:all,8a807bf7cf216f60");
        assert_eq!(s.len(), 3);
        assert_eq!(s[0], Spec { needle: "CS_MaterialTiles".into(), slots: Some(vec![0, 1, 3, 4]) });
        assert_eq!(s[1], Spec { needle: "TL_PS_".into(), slots: None });
        assert_eq!(s[2], Spec { needle: "8a807bf7cf216f60".into(), slots: None });
        // A label with its own colons is still a shader name.
        assert_eq!(parse("compute:tiled:CS_X:0x20")[0], Spec { needle: "compute:tiled:CS_X".into(), slots: Some(vec![1]) });
        assert!(parse(":all").is_empty());
        assert_eq!(parse("PS_Material:rt0+0x40")[0].slots, Some(vec![attachment::RT0, 2]));
    }
}
