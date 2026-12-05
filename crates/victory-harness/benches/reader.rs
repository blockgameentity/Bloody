//! What the soak's line reader costs, measured: 200k lines of synthetic child
//! output through the collector's own per-line work (`on_line`), twice — once
//! with `BufRead::lines`, which the collector used to read with, and once with
//! `read_line_into`, which it reads with now. A soak reads every line its child
//! prints, and at 200k lines the reader is visible in the run's time.
//!
//! Both sides run the same per-line work on purpose: a soak's line is matched
//! against `--stop-on` (which strips the colour the child's log puts on every
//! line), parsed for the image base, and put in the tail. The only difference
//! measured is where the line's text lives between the read and the tail.
//!
//! Run: `cargo bench -p victory-harness -- reader`.

use std::collections::VecDeque;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Cursor};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use parking_lot::Mutex;

use victory_harness::collector::{self, LineCtx};
use victory_harness::report;

/// Lines the synthetic child prints.
const LINES: usize = 200_000;
/// Lines the collector keeps (mirrors `collector::TAIL_LINES`).
const TAIL_LINES: usize = 2000;
/// Rounds timed; the reported number is the median, the range shows the noise.
const ROUNDS: usize = 7;
/// What `--stop-on` looks for in a soak that watches for a milestone.
const NEEDLE: &str = "frame presented";

/// The child's lines as they really arrive: a log body with ANSI codes around
/// every field, so the reader sees the width and the bytes it sees in a soak,
/// and the one `mapped at` line a run prints when its image is mapped.
fn log() -> Vec<u8> {
    let mut log = String::with_capacity(LINES * 128);
    for i in 0..LINES {
        if i == 5 {
            log.push_str("mapped at      0x140000000 (preferred 0x140000000)\n");
            continue;
        }
        // What `--stop-on` looks for, on the lines that carry it: a soak that
        // never matches is not the case worth timing alone.
        if i % 500 == 0 {
            log.push_str(&format!(
                "\x1b[32m INFO\x1b[0m victory_gpu: \x1b[3mframe presented\x1b[0m \
                 \x1b[3mframe\x1b[0m={i} \x1b[3mtime_ms\x1b[0m=16.6\n"
            ));
            continue;
        }
        log.push_str(&format!(
            "\x1b[2m2026-12-04T07:2{}:{:02}.{:03}Z\x1b[0m \x1b[32m INFO\x1b[0m victory_gpu::record: \
             \x1b[3mframe\x1b[0m={i} \x1b[3mdraws\x1b[0m=1284 \x1b[3mreads\x1b[0m=16384 \
             \x1b[3msubmissions\x1b[0m=3 \x1b[3mbudget_ms\x1b[0m=16.6\n",
            i % 10,
            i % 60,
            i % 1000
        ));
    }
    log.into_bytes()
}

/// One round's state: what a soak armed with `--stop-on` gives the reader.
struct State {
    frame_reached: AtomicBool,
    stop_matched: AtomicBool,
    stop_on: Option<String>,
    peak: AtomicU64,
    image_base: AtomicU64,
    seen_mappings: Mutex<Vec<Option<String>>>,
    timeline_wait: AtomicU64,
    last: Mutex<Instant>,
    tail: Mutex<VecDeque<String>>,
    clean: String,
}

impl State {
    fn new() -> Self {
        Self {
            frame_reached: AtomicBool::new(false),
            stop_matched: AtomicBool::new(false),
            stop_on: Some(NEEDLE.to_owned()),
            peak: AtomicU64::new(0),
            image_base: AtomicU64::new(0),
            seen_mappings: Mutex::new(Vec::new()),
            timeline_wait: AtomicU64::new(0),
            last: Mutex::new(Instant::now()),
            tail: Mutex::new(VecDeque::with_capacity(TAIL_LINES + 1)),
            clean: String::new(),
        }
    }
}

/// The per-line work as it was: `strip_ansi` built a fresh `String` for every
/// line `--stop-on` was matched against, and the image base was parsed out of
/// one more. (The tail here is the collector's own piece of `on_line`, so the
/// rest of the work a soak does per line is the same on both sides.)
fn work_old(state: &mut State, line: &str) -> bool {
    let matched = line.contains(NEEDLE)
        || (line.contains('\x1b') && report::strip_ansi(line).contains(NEEDLE));
    if state.image_base.load(Ordering::Relaxed) == 0
        && let Some(base) = parse_mapped_base(&report::strip_ansi(line))
    {
        state.image_base.store(base, Ordering::Release);
    }
    matched
}

/// The per-line work as it is: no stripped copy for a search, and none for the
/// image base either, which is only parsed for the one line that holds it.
fn work_new(state: &mut State, line: &str) -> bool {
    let matched = report::contains_uncoloured(line, NEEDLE);
    if state.image_base.load(Ordering::Relaxed) == 0
        && report::contains_uncoloured(line, "mapped at")
    {
        report::strip_ansi_into(line, &mut state.clean);
        if let Some(base) = parse_mapped_base(&state.clean) {
            state.image_base.store(base, Ordering::Release);
        }
    }
    matched
}

/// `mapped at      0x140000000`: the line whose text is parsed.
fn parse_mapped_base(clean: &str) -> Option<u64> {
    let tok = clean
        .trim()
        .strip_prefix("mapped at")?
        .split_whitespace()
        .next()?;
    u64::from_str_radix(tok.strip_prefix("0x")?, 16).ok()
}

fn read(log: &[u8], work: fn(&mut State, &str) -> bool) -> (usize, usize, usize, usize) {
    let mut state = State::new();
    let mut last_sample = Instant::now();
    let mut matched = 0;
    for line in BufReader::new(Cursor::new(log)).lines() {
        let Ok(mut line) = line else { break };
        if work(&mut state, &line) {
            matched += 1;
        }
        // The tail, and the rest of what a soak does per line, through the
        // collector's own `on_line`. Last, because it takes the line's storage.
        let mut ctx = LineCtx {
            // No child process: the RSS sample reads this test's own.
            pid: std::process::id(),
            last_sample: &mut last_sample,
            frame_reached: &state.frame_reached,
            stop_matched: &state.stop_matched,
            stop_on: &state.stop_on,
            until_frame: None,
            wait_shot: false,
            peak: &state.peak,
            image_base: &state.image_base,
            watch_specs: &[],
            seen_mappings: &state.seen_mappings,
            timeline_wait: &state.timeline_wait,
            last: &state.last,
            tail: &state.tail,
            clean: &mut state.clean,
        };
        collector::on_line(&mut ctx, &mut line);
    }
    let tail = state.tail.lock();
    (
        tail.len(),
        tail.iter().map(String::len).sum(),
        matched,
        state.image_base.load(Ordering::Relaxed) as usize,
    )
}

fn time(name: &str, log: &[u8], work: fn(&mut State, &str) -> bool) {
    let mut runs = Vec::with_capacity(ROUNDS);
    let mut seen = (0, 0, 0, 0);
    for _ in 0..ROUNDS {
        let began = Instant::now();
        seen = black_box(read(black_box(log), work));
        runs.push(began.elapsed().as_secs_f64() * 1e3);
    }
    runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = runs[runs.len() / 2];
    println!(
        "{name}: {LINES} lines, median {median:.1} ms  (spread {:.1}-{:.1} ms, {} runs), \
         tail {} lines / {} bytes, {} lines matched, image base {:#x}",
        runs[0],
        runs[runs.len() - 1],
        runs.len(),
        seen.0,
        seen.1,
        seen.2,
        seen.3
    );
}

fn main() {
    let log = log();
    time("before", &log, work_old);
    time("after ", &log, work_new);
}
