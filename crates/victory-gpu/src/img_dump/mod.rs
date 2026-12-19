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
//! Depth images give the depth aspect (24-bit depth in the low 24 bits of a 32-bit word).
//!
//! Caps: `VICTORY_DUMP_IMAGES_MAX` images per round (160), 64 MiB each, `VICTORY_DUMP_IMAGES_CELL` texels
//! per cell side (0/unset: 20 columns), `VICTORY_DUMP_IMAGES_FRAMES` frames a round stays open (3: a round
//! opens mid-frame at the first matching work, so a shader earlier in that frame would be missed).
//! Off, and free, when unset.
//!
//! `VICTORY_DRAW_COVERAGE=1` (`coverage`) says which draw wrote which part of a frame.

mod attachment;
mod constants;
mod coverage;
mod skin_inputs;
mod texels;
mod views;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::copy_memory::{ImageToBuffer, MemoryCopy, Staging};
use victory_vulkan::stream::{Command, Stream, handles};

pub(crate) use views::image_view;

use crate::object::This;

/// Set in a tagged copy's `note` (`args_snap` uses bit 62).
const NOTE: u64 = 1 << 61;
const MAX_IMAGE_BYTES: u64 = 64 << 20;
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
}

fn config() -> &'static Option<Config> {
    static C: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let raw = std::env::var("VICTORY_DUMP_IMAGES").ok().filter(|v| !v.is_empty() && v != "0")?;
        let specs = parse(&raw);
        let num = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        (!specs.is_empty()).then(|| Config {
            specs,
            repeat: num("VICTORY_DUMP_IMAGES_REPEAT", 1).max(1),
            max_images: num("VICTORY_DUMP_IMAGES_MAX", 160),
            cell: num("VICTORY_DUMP_IMAGES_CELL", 0) as usize,
            rounds: num("VICTORY_DUMP_IMAGES_ROUNDS", 1),
            window: num("VICTORY_DUMP_IMAGES_FRAMES", 3).max(1),
        })
    })
}

/// Whether `VICTORY_DUMP_IMAGES` is set.
pub(crate) fn enabled() -> bool {
    config().is_some()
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
    fmt: texels::Fmt,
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
    staging: Staging,
}

#[derive(Default)]
struct Round {
    frame: u64,
    /// Index into `settled::timed()` that opened it.
    due: Option<usize>,
    dir: PathBuf,
    fired: HashMap<usize, u64>,
}

impl Round {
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

/// The directory for the round that work at `frame` belongs to, opening one when it is time.
fn round_dir(st: &mut State, cfg: &Config, frame: u64) -> Option<()> {
    if st.round.as_ref().is_some_and(|r| frame >= r.frame + cfg.window) {
        let r = st.round.take()?;
        match r.due {
            Some(_) => {
                let now = crate::settled::since_first_present().unwrap_or(0.0);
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
    let timed = crate::settled::timed();
    let (due, dir) = if !timed.is_empty() {
        let now = crate::settled::since_first_present()?;
        let at = *timed.get(st.next_due)?;
        if now < at {
            return None;
        }
        (Some(st.next_due), base_dir().join(format!("at-{at:.0}")).join("images"))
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
    // The cap is per round (b20: a global cap of 64 let one 79-image MaterialTilesInitial dump starve
    // VS_TiledLighting and the 105 s round).
    if IMAGES.load(Relaxed) >= cfg.max_images && crate::frame::current() < ROUND_END.load(Relaxed) {
        return;
    }
    let label = if compute { crate::indirect_audit::current_compute_shader(this as usize).map(|t| t.1) } else { draw_label(this) };
    let Some(label) = label else {
        census(0, "no shader label for the work");
        return;
    };
    let wanted: Vec<usize> = (0..cfg.specs.len()).filter(|&i| label.contains(cfg.specs[i].needle.as_str())).collect();
    if wanted.is_empty() {
        census(1, "label matches no spec");
        return;
    }
    let frame = crate::frame::current();
    let (dir, opened, hit) = {
        let mut st = STATE.lock();
        if round_dir(&mut st, cfg, frame).is_none() {
            census(2, "no round open (dump time not reached or round closed)");
            return;
        }
        let Some(r) = st.round.as_mut() else { return };
        let hit: Vec<usize> = wanted.into_iter().filter(|i| r.available(*i, cfg.repeat)).collect();
        if hit.is_empty() {
            census(3, "every matching spec already fired this round");
            return;
        }
        (r.dir.clone(), r.frame, hit)
    };
    let mut skipped: Vec<String> = Vec::new();
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut total = 0u64;
    let asks = |slot| hit.iter().any(|&i| cfg.specs[i].slots.as_ref().is_some_and(|s| s.contains(&slot)));
    let paired = !compute && asks(attachment::PAIR);
    if !compute && (paired || asks(attachment::RT0)) {
        if let Some(entry) = attachment::first_color(this) {
            total = entry.bytes;
            if paired {
                if !crate::list::vulkan(this).is_some_and(|l| attachment::ends_in_draw(l.stream())) {
                    return;
                }
                let mut before = entry.clone();
                before.name = "rt0-before".into();
                before.offset = total.next_multiple_of(16);
                total = before.offset + before.bytes;
                entries.push(entry);
                entries.push(before);
            } else {
                entries.push(entry);
            }
        } else {
            skipped.push("rt0: no readable single-layer base attachment".into());
        }
    }
    let needs_tables = hit.iter().any(|&i| cfg.specs[i].slots.as_ref().is_none_or(|s| s.iter().any(|&v| v < MAX_TABLE_SLOTS)));
    let tables = if needs_tables { crate::list::roots::parameters_of(this, compute) } else { Default::default() };
    for &(root, table) in &tables {
        let Some(end) = crate::resource::readable_end(table) else { continue };
        for slot in 0..(end.saturating_sub(table) / 32).min(MAX_TABLE_SLOTS) {
            if !hit.iter().any(|&i| cfg.specs[i].slots.as_ref().is_none_or(|s| s.contains(&slot))) {
                continue;
            }
            let Some(v) = image_view(table + slot * 32) else {
                skipped.push(format!("r{root}s{slot}: not an image view"));
                continue;
            };
            let Some(info) = v.image else {
                skipped.push(format!("r{root}s{slot}: no GPU image (key {:#x})", v.key));
                continue;
            };
            let Some(fmt) = texels::classify(info.bits) else {
                skipped.push(format!("r{root}s{slot}: format {} not readable", info.bits));
                continue;
            };
            let bytes = u64::from(info.width) * u64::from(info.height) * fmt.bytes() as u64;
            if !seen.insert((info.raw, v.view_fmt)) || bytes == 0 || bytes > MAX_IMAGE_BYTES {
                continue;
            }
            let off = total.next_multiple_of(16);
            total = off + bytes;
            entries.push(Entry {
                name: format!("r{root}s{slot}-{}", if v.uav { "uav" } else { "srv" }),
                width: info.width,
                height: info.height,
                fmt,
                image: (info.raw, info.bits),
                offset: off,
                bytes,
                desc: format!("table+{:#x} {}", slot * 32, v.describe()),
            });
        }
    }
    if entries.is_empty() {
        census(4, "no readable image slot");
        // The spec stays armed: a later frame of the round may have its images.
        skip_note(&label, &skipped);
        return;
    }
    let Some(queue) = crate::record::shared() else { return };
    let constants = constants::snapshot(this, compute, total.next_multiple_of(16));
    if let Some(cb) = &constants {
        total = cb.end();
    }
    // Taken before the spec counts as fired: b31d marked the TL spec fired, then lost the job
    // silently because the MM job still held 512 MiB of the 768 MiB staging budget (a buffer
    // returns to the pool only once its files are written). A refused buffer retries next draw.
    let staging = match crate::texcopy::take(queue.device(), total + 16) {
        Ok(s) => s,
        Err(why) => {
            census(4, "no staging buffer (budget held by jobs not yet written)");
            skip_note(&label, &[format!("{why}: {} MiB wanted (VICTORY_SNAPSHOT_BUDGET_MIB raises the budget)", (total + 16) >> 20)]);
            return;
        }
    };
    let claimed = STATE.lock().round.as_mut().is_some_and(|r| r.frame == opened && r.claim(&hit, cfg.repeat));
    if !claimed {
        crate::texcopy::give(staging);
        return;
    }
    let id = NEXT.fetch_add(1, Relaxed);
    // Record the before-copy first while the draw is still the last command.
    let before = entries.get(1).filter(|e| e.name == "rt0-before");
    for e in before.into_iter().chain(entries.iter().filter(|e| e.name != "rt0-before")) {
        let copy = Command::CopyImageToBuffer(ImageToBuffer {
            image: handles::image(e.image.0),
            format: handles::format(e.image.1),
            sub: (0, 0),
            offset: (0, 0),
            extent: (e.width, e.height),
            buffer: staging.buffer(),
            buffer_offset: e.offset,
            row_length: e.width,
            grid: (0, 0),
        });
        if e.name == "rt0-before" {
            let mut list = crate::list::vulkan(this).expect("recording list");
            attachment::before_draw(list.stream_mut(), copy);
        } else {
            push(this, copy);
        }
    }
    if let Some(cb) = &constants {
        for copy in cb.copies(staging.buffer()) {
            push(this, copy);
        }
    }
    push(
        this,
        Command::CopyMemory(MemoryCopy {
            src: staging.buffer(),
            src_offset: total,
            dst: staging.buffer(),
            dst_offset: total + 8,
            size: 8,
            note: NOTE | id,
        }),
    );
    IMAGES.fetch_add(entries.len() as u64, Relaxed);
    let job = Job { frame, dir, label, entries, staging, constants };
    let mut table = TABLE.lock();
    let (jobs, order) = table.get_or_insert_with(|| (HashMap::new(), Vec::new()));
    jobs.insert(id, job);
    order.push(id);
    while order.len() > KEPT {
        let old = order.remove(0);
        if let Some(j) = jobs.remove(&old) {
            crate::texcopy::give(j.staging);
        }
    }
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
pub(crate) fn issued_on(compute: bool, value: u64, streams: &[Stream]) {
    coverage::issued(compute, value, streams);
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
                && let Some(job) = jobs.remove(&(copy.note & !NOTE))
            {
                order.retain(|&i| i != copy.note & !NOTE);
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
    let cell = config().as_ref().map_or(0, |c| c.cell);
    for job in ready {
        write_job(&job, cell);
        crate::texcopy::give(job.staging);
    }
}

fn write_job(job: &Job, cell: usize) {
    let total = job.constants.as_ref().map_or_else(
        || job.entries.last().map_or(0, |e| e.offset + e.bytes),
        constants::Snapshot::end,
    ) as usize;
    // SAFETY: the queue completed the submission that copied into it.
    let all = unsafe { job.staging.bytes(total) };
    if let Err(e) = std::fs::create_dir_all(&job.dir) {
        tracing::warn!("image dump: {}: {e}", job.dir.display());
        return;
    }
    let short: String = job
        .label
        .rsplit(['(', ':'])
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .take(40)
        .collect();
    let short = if short.is_empty() { "work".into() } else { short };
    let seq = std::fs::read_dir(&job.dir).map_or(0, |d| d.count() / 3);
    let mut index = String::new();
    if let Some(cb) = &job.constants {
        index.push_str(&cb.write(&job.dir, seq, all));
    }
    if let [after, before, ..] = &job.entries[..] && before.name == "rt0-before" {
        let data = |e: &Entry| &all[e.offset as usize..(e.offset + e.bytes) as usize];
        let (changed, widest) = attachment::changes(data(after), data(before), after.width as usize, after.fmt.bytes());
        index.push_str(&format!("RT0 pair {seq:03} changed_pixels={changed} max_changed_in_row={widest}\n"));
    }
    let mut empty = 0usize;
    for (n, e) in job.entries.iter().enumerate() {
        let bytes = &all[e.offset as usize..(e.offset + e.bytes) as usize];
        let base = job.dir.join(format!("{:03}-{short}-{}", seq + n, e.name));
        let (w, h) = (e.width as usize, e.height as usize);
        let title = format!("{} frame {} {}\n{}", job.label, job.frame, e.name, e.desc);
        let _ = std::fs::write(base.with_extension("raw"), bytes);
        let _ = std::fs::write(base.with_extension("cells.txt"), texels::report(&title, e.fmt, bytes, w, h, cell));
        let k = (320 / w.max(1)).clamp(1, 32);
        let (px, pw, ph) = texels::enlarge(&texels::rgba(e.fmt, bytes, w, h), w, h, k);
        let _ = std::fs::write(base.with_extension("png"), victory_vulkan::png::rgba_png(pw as u32, ph as u32, &px));
        index.push_str(&format!("{} frame={} {} {}x{} -> {}\n  {}\n", job.label, job.frame, e.name, w, h, base.display(), e.desc));
        let content = texels::content_line(bytes);
        empty += usize::from(content.contains("EMPTY"));
        index.push_str(&content);
    }
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(job.dir.join("index.txt")) {
        let _ = f.write_all(index.as_bytes());
    }
    tracing::info!("image dump: {} image(s) of {} at frame {} -> {} ({empty} all zero)", job.entries.len(), job.label, job.frame, job.dir.display());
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
