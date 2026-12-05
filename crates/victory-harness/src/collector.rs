//! What a soak reads from its child: every line of stdout and stderr, on a
//! thread each, into the tail the report quotes -- and what those lines say
//! as they go by: the `--stop-on` needle, the `--until-frame` frame, the
//! image base for `--watch`, the RSS peak, and how long the GPU timeline has
//! been stuck on one value ([`timeline_wait_ms`]).

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::cli::WatchSpec;
use crate::procfs;
use crate::report::{contains_uncoloured, strip_ansi, strip_ansi_into};

/// Lines of the child's output kept for the report.
pub(crate) const TAIL_LINES: usize = 2000;
/// How often the readers sample the child's RSS.
const RSS_SAMPLE: Duration = Duration::from_millis(50);

/// The longest the child has said it waited for one GPU timeline value, in
/// ms, from its "still waiting for a timeline value ... waited_ms=N" lines
/// (sampled every 2 s by `victory_gpu::record::shared`); back to 0 when it
/// says the value was reached. A submission the GPU never finishes (a hung
/// channel: kernel Xid 109, CTX SWITCH TIMEOUT) only ever grows it.
pub(crate) fn timeline_wait_ms(line: &str, wait: &AtomicU64) {
    if !line.contains("timeline value") && !line.contains("the value it was waiting for") {
        return;
    }
    let clean = strip_ansi(line);
    if clean.contains("the queue reached the value it was waiting for") {
        wait.store(0, Ordering::Release);
    } else if let Some(at) = clean
        .find("still waiting for a timeline value")
        .and_then(|_| clean.find("waited_ms="))
    {
        let digits: String = clean[at + 10..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(ms) = digits.parse() {
            wait.fetch_max(ms, Ordering::AcqRel);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_collector(
    child: &mut std::process::Child,
    tail: Arc<Mutex<VecDeque<String>>>,
    last: Arc<Mutex<Instant>>,
    peak: Arc<AtomicU64>,
    image_base: Arc<AtomicU64>,
    active_readers: Arc<AtomicUsize>,
    stop_on: Arc<Option<String>>,
    until_frame: Option<u64>,
    wait_shot: bool,
    stop_matched: Arc<AtomicBool>,
    watch_specs: Arc<Vec<WatchSpec>>,
    seen_mappings: Arc<Mutex<Vec<Option<String>>>>,
    timeline_wait: Arc<AtomicU64>,
) -> std::thread::JoinHandle<()> {
    let pid = child.id();
    let frame_reached = Arc::new(AtomicBool::new(false));
    let mut sinks: Vec<Box<dyn std::io::Read + Send>> = Vec::new();
    if let Some(out) = child.stdout.take() {
        sinks.push(Box::new(out));
    }
    if let Some(err) = child.stderr.take() {
        sinks.push(Box::new(err));
    }
    active_readers.store(sinks.len(), Ordering::Release);
    std::thread::spawn(move || {
        let readers: Vec<_> = sinks
            .into_iter()
            .map(|sink| {
                let tail = Arc::clone(&tail);
                let last = Arc::clone(&last);
                let peak = Arc::clone(&peak);
                let image_base = Arc::clone(&image_base);
                let active_readers = Arc::clone(&active_readers);
                let stop_on = Arc::clone(&stop_on);
                let stop_matched = Arc::clone(&stop_matched);
                let frame_reached = Arc::clone(&frame_reached);
                let watch_specs = Arc::clone(&watch_specs);
                let seen_mappings = Arc::clone(&seen_mappings);
                let timeline_wait = Arc::clone(&timeline_wait);
                std::thread::spawn(move || {
                    let mut last_sample = Instant::now() - RSS_SAMPLE;
                    let mut clean = String::new();
                    let mut ctx = LineCtx {
                        pid,
                        last_sample: &mut last_sample,
                        frame_reached: &frame_reached,
                        stop_matched: &stop_matched,
                        stop_on: &stop_on,
                        until_frame,
                        wait_shot,
                        peak: &peak,
                        image_base: &image_base,
                        watch_specs: &watch_specs,
                        seen_mappings: &seen_mappings,
                        timeline_wait: &timeline_wait,
                        last: &last,
                        tail: &tail,
                        clean: &mut clean,
                    };
                    for line in BufReader::new(sink).lines() {
                        let Ok(mut line) = line else { break };
                        on_line(&mut ctx, &mut line);
                    }
                    active_readers.fetch_sub(1, Ordering::AcqRel);
                })
            })
            .collect();
        for reader in readers {
            let _ = reader.join();
        }
    })
}

/// Everything one line of the child's output is checked against as it goes by,
/// and where its text ends up. Borrowed by the read loop and by
/// `benches/reader.rs`, so the benchmark measures this work and not a copy.
pub struct LineCtx<'a> {
    pub pid: u32,
    pub last_sample: &'a mut Instant,
    pub frame_reached: &'a AtomicBool,
    pub stop_matched: &'a AtomicBool,
    pub stop_on: &'a Option<String>,
    pub until_frame: Option<u64>,
    pub wait_shot: bool,
    pub peak: &'a AtomicU64,
    pub image_base: &'a AtomicU64,
    pub watch_specs: &'a [WatchSpec],
    pub seen_mappings: &'a Mutex<Vec<Option<String>>>,
    pub timeline_wait: &'a AtomicU64,
    pub last: &'a Mutex<Instant>,
    pub tail: &'a Mutex<VecDeque<String>>,
    /// The line without its colour, reused between lines: only the lines that
    /// carry escape codes need it, and a soak sees one of those per line.
    pub clean: &'a mut String,
}

/// What reading one line does: the timeline wait, `--stop-on`, `--until-frame`,
/// the RSS sample, the image base, `--watch`, the last-output clock, and the
/// tail. `line` is emptied into the tail rather than copied into it, and its
/// capacity comes back for the next read.
///
/// Nothing here builds a colourless `String` for a line that is only searched:
/// `contains_uncoloured` looks through the escape sequences in place, which is
/// what `strip_ansi` followed by `contains` answered. A soak matches every line
/// against `--stop-on`, so that `String` was 200k allocations on a 200k-line
/// run; `ctx.clean` is reused for the few lines whose text is then parsed.
pub fn on_line(ctx: &mut LineCtx<'_>, line: &mut String) {
    // Matched on the line as it reads, not as it is coloured: the child's log
    // puts ANSI codes around every `field=value`, so `reads=16384` was never in
    // the raw line.
    let base_known = ctx.image_base.load(Ordering::Relaxed) != 0;
    timeline_wait_ms(line, ctx.timeline_wait);
    if let Some(needle) = ctx.stop_on.as_deref()
        && contains_uncoloured(line, needle)
    {
        ctx.stop_matched.store(true, Ordering::Release);
    }
    if let Some(target) = ctx.until_frame {
        let shot = contains_uncoloured(line, "a screenshot was written");
        // The frame number is parsed, so this is the one line a read keeps a
        // colourless copy of: the search says whether it is worth making.
        let reached = contains_uncoloured(line, "frame") && {
            strip_ansi_into(line, ctx.clean);
            crate::env_banner::parse_frame_number(&ctx.clean).is_some_and(|f| f >= target)
        };
        if reached {
            ctx.frame_reached.store(true, Ordering::Release);
            if !ctx.wait_shot || shot {
                ctx.stop_matched.store(true, Ordering::Release);
            }
        } else if ctx.wait_shot && ctx.frame_reached.load(Ordering::Acquire) && shot {
            ctx.stop_matched.store(true, Ordering::Release);
        }
    }
    if ctx.last_sample.elapsed() >= RSS_SAMPLE {
        ctx.peak
            .fetch_max(procfs::resident_of(ctx.pid), Ordering::Relaxed);
        *ctx.last_sample = Instant::now();
    }
    if !base_known && contains_uncoloured(line, "mapped at") {
        strip_ansi_into(line, ctx.clean);
        if let Some(base) = parse_mapped_base(&ctx.clean) {
            ctx.image_base.store(base, Ordering::Release);
        }
    }
    if !ctx.watch_specs.is_empty() {
        let base = {
            let b = ctx.image_base.load(Ordering::Acquire);
            (b != 0).then_some(b)
        };
        let mut maps = ctx.seen_mappings.lock();
        for (idx, spec) in ctx.watch_specs.iter().enumerate() {
            if maps[idx].is_none()
                && let Some(addr) = spec.resolve(base)
                && let Some(what) = procfs::mapping_of(ctx.pid, addr)
            {
                maps[idx] = Some(what);
            }
        }
    }
    *ctx.last.lock() = Instant::now();
    let mut tail = ctx.tail.lock();
    if tail.len() == TAIL_LINES {
        tail.pop_front();
    }
    // The tail takes the one copy: `line` is drained, not copied, and its
    // capacity is reused by the next read.
    tail.push_back(std::mem::take(line));
}

/// Parses `mapped at      0x140000000 (preferred ...)` from `victory run`
/// stdout, from the line with its colour already stripped (the caller keeps
/// that copy, so this does not make one).
fn parse_mapped_base(clean: &str) -> Option<u64> {
    let rest = clean.trim().strip_prefix("mapped at")?;
    let tok = rest.split_whitespace().next()?;
    let hex = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mapped_base_line() {
        assert_eq!(
            parse_mapped_base("mapped at      0x140000000 (preferred 0x140000000)"),
            Some(0x140000000)
        );
        assert_eq!(parse_mapped_base("other line"), None);
    }

    #[test]
    fn a_timeline_wait_grows_until_the_value_is_reached() {
        let wait = AtomicU64::new(0);
        let still = |ms: u64| {
            format!(
                "\x1b[33m WARN\x1b[0m victory_gpu::record::shared: still waiting for a timeline value \x1b[3mwanted\x1b[0m=82 \x1b[3mat\x1b[0m=81 \x1b[3mwaited_ms\x1b[0m\x1b[2m=\x1b[0m{ms} submission=\"\""
            )
        };
        timeline_wait_ms(&still(2000), &wait);
        timeline_wait_ms(&still(4000), &wait);
        assert_eq!(wait.load(Ordering::Acquire), 4000);
        timeline_wait_ms(
            "the queue reached the value it was waiting for wanted=82 after_ms=4100",
            &wait,
        );
        assert_eq!(wait.load(Ordering::Acquire), 0);
        timeline_wait_ms("frame presented frame=3", &wait);
        assert_eq!(wait.load(Ordering::Acquire), 0);
    }
}
