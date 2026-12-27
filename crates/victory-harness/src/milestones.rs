//! Load milestones: how far, and how fast, a game load got.
//!
//! A soak that reaches the world and one that stays on the key art both
//! "ran past --for"; the only comparable number between them is *when* each
//! stage of the load happened. This reads the child's whole log
//! (`run-*.log`, every line starts with an ISO timestamp) and finds, with wall
//! time since the first log line and the frame number:
//!
//! | key | signal |
//! |---|---|
//! | `first_present` | first `frame presented` line |
//! | `mesh_pipelines` | builds of both `MS_VS_Transform*` and `PS_DeferredTextured*` confirmed by shader stats, slow compiles or completed graphics waits; or in warm binary-cache runs, a multi-target G-buffer `mesh:`+`pixel:` `hot-pipeline|g|` line backed by `store prefetch: finished` (`prelinked > 0`) or a completed `mesh:` graphics wait |
//! | `indirect_nonzero` | `execute_indirect non-zero telemetry` (every 10 s) or `[INDIRECT AUDIT] draw_indirect` first shows non-zero draw args (`total_draw`/`total_indexed`) |
//! | `lit` | proxy: after both of the above, the first `frame presented` line with `drawn >= LIT_DRAWN` (a frame with the world's draws; no lighting target is read here) |
//! | `queue_drained` | `compile queue depth` (10 s, `victory-gpu`) at or under `QUEUE_LOW` after a deeper sample; for logs without it, the first 10 s window with few null-bind warnings after a busy one |
//! | `streaming_quiet` | the last `dstorage(portable): reads so far` line, when the log goes on for `QUIET_SECS` after it |
//!
//! Plus a time series per 10 s window ([`Sample`]). Resolution of the
//! indirect and queue signals is the 10 s tick that logs them.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// `drawn` in one `frame presented` line that makes the frame a world frame.
pub const LIT_DRAWN: u64 = 200;
/// A compile queue this short counts as drained.
pub const QUEUE_LOW: u64 = 2;
/// Null-bind warnings per 10 s window under which the fallback calls it drained.
pub const NULL_QUIET: u64 = 10;
/// Seconds of log after the last DirectStorage read line that make it quiet.
pub const QUIET_SECS: f64 = 20.0;
/// Series window.
pub const WINDOW_SECS: f64 = 10.0;

/// The milestones, in report order: key and label.
pub const KEYS: [(&str, &str); 6] = [
    ("first_present", "first presented frame"),
    ("mesh_pipelines", "mesh + deferred pipelines built"),
    ("indirect_nonzero", "indirect draws non-zero"),
    ("lit", "lit world frame (proxy)"),
    ("queue_drained", "compile queue drained"),
    ("streaming_quiet", "streaming quiet"),
];

/// One milestone reached.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub key: &'static str,
    /// Seconds since the log's first line.
    pub t: f64,
    pub frame: u64,
    /// Which signal fired when there is more than one.
    pub via: &'static str,
}

/// One 10 s window of the time series.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    pub t: f64,
    /// Highest frame number logged so far.
    pub frame: u64,
    pub null_binds: u64,
    /// Those of the graphics bind point.
    pub null_graphics: u64,
    pub queue: Option<u64>,
    pub draws: u64,
    pub drawn: u64,
}

impl Sample {
    pub fn ratio(&self) -> Option<f64> {
        (self.draws > 0).then(|| self.drawn as f64 / self.draws as f64)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Milestones {
    pub hits: Vec<Hit>,
    pub series: Vec<Sample>,
    /// Seconds from the first log line to the last.
    pub span: f64,
}

impl Milestones {
    pub fn get(&self, key: &str) -> Option<&Hit> {
        self.hits.iter().find(|h| h.key == key)
    }

    /// Reads the whole log at `path`; `None` when it cannot be opened or has no timestamps.
    pub fn from_log(path: &Path) -> Option<Milestones> {
        let file = std::fs::File::open(path).ok()?;
        let mut det = Detector::default();
        for raw in BufReader::new(file).split(b'\n') {
            let Ok(raw) = raw else { break };
            det.feed(&String::from_utf8_lossy(&raw));
        }
        det.finish()
    }

    /// The first `run-*.log` in a run directory (a previous run's, for diffs).
    pub fn from_dir(dir: &Path) -> Option<Milestones> {
        let mut logs: Vec<_> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.starts_with("run-") && n.ends_with(".log")
            })
            .collect();
        logs.sort();
        logs.iter().find_map(|p| Self::from_log(p))
    }
}

#[derive(Default)]
struct Bucket {
    frame: u64,
    null_binds: u64,
    null_graphics: u64,
    queue: Option<u64>,
    draws: u64,
    drawn: u64,
}

/// Feeds log lines one at a time; pure, so tests drive it with synthetic lines.
#[derive(Default)]
pub struct Detector {
    t0: Option<i64>,
    last_ms: i64,
    frame: u64,
    hits: Vec<Hit>,
    buckets: BTreeMap<u64, Bucket>,
    saw_ms: bool,
    saw_ps: bool,
    saw_gbuffer_mesh: bool,
    saw_prelinked: bool,
    saw_mesh_made: bool,
    deep_queue: bool,
    last_read: Option<(f64, u64)>,
    busy_nulls: bool,
    /// Null-bind count and queue-sample presence, for the fallback.
    queue_lines: bool,
    null_fallback: Option<Hit>,
    /// Null binds by point: a rate-limited line stands for every bind since the last one.
    nulls: crate::null_binds::Tally,
}

impl Detector {
    fn has(&self, key: &str) -> bool {
        self.hits.iter().any(|h| h.key == key)
    }

    fn hit(&mut self, key: &'static str, t: f64, via: &'static str) {
        if !self.has(key) {
            self.hits.push(Hit { key, t, frame: self.frame, via });
        }
    }

    pub fn feed(&mut self, line: &str) {
        let Some(ms) = parse_time(line) else { return };
        let t0 = *self.t0.get_or_insert(ms);
        self.last_ms = ms;
        let t = (ms - t0) as f64 / 1000.0;
        let idx = (t / WINDOW_SECS) as u64;
        if let Some(f) = kv(line, " frame=") {
            self.frame = self.frame.max(f);
        }
        if let Some((point, binds)) = self.nulls.add(line) {
            let b = self.buckets.entry(idx).or_default();
            b.null_binds += binds;
            if point == "GRAPHICS" {
                b.null_graphics += binds;
            }
            b.frame = b.frame.max(self.frame);
            return;
        }
        if line.contains("frame presented") {
            self.presented(line, t, idx);
        } else if line.contains("shader stats pipeline=") || line.contains("slow graphics pipeline compile")
            // A warm binary may produce neither line. Only successful graphics
            // completions count, never queued or refused pipeline requests.
            || (line.contains("pipeline-wait|made|") && line.contains("|hot-pipeline|g|"))
        {
            self.saw_ms |= line.contains("MS_VS_Transform");
            self.saw_ps |= line.contains("PS_DeferredTextured");
            if self.saw_ms && self.saw_ps {
                self.hit("mesh_pipelines", t, "pipeline names");
            } else if line.contains("pipeline-wait|made|")
                && line.contains("|hot-pipeline|g|")
                && has_mesh_stage(line)
            {
                self.saw_mesh_made = true;
                if self.saw_gbuffer_mesh {
                    self.hit("mesh_pipelines", t, "warm mesh+gbuffer");
                }
            }
        } else if line.contains("hot-pipeline|g|") && !line.contains("pipeline-wait") {
            if is_gbuffer_mesh_hot_pipeline(line) {
                self.saw_gbuffer_mesh = true;
                if self.saw_prelinked || self.saw_mesh_made {
                    self.hit("mesh_pipelines", t, "warm mesh+gbuffer");
                }
            }
        } else if line.contains("store prefetch: finished") {
            if kv(line, " prelinked=").is_some_and(|n| n > 0) {
                self.saw_prelinked = true;
                if self.saw_gbuffer_mesh {
                    self.hit("mesh_pipelines", t, "warm mesh+gbuffer");
                }
            }
        } else if line.contains("execute_indirect non-zero telemetry") {
            let nz = |k| pair(line, k).map_or(0, |(n, _)| n);
            if nz(" total_draw=") + nz(" total_indexed=") > 0 {
                self.hit("indirect_nonzero", t, "indirect_stats");
            }
        } else if line.contains("[INDIRECT AUDIT] draw_indirect nonzero=") {
            if pair(line, " nonzero=").is_some_and(|(n, _)| n > 0) {
                self.hit("indirect_nonzero", t, "indirect audit");
            }
        } else if line.contains("compile queue depth") {
            self.queue_depth(line, t, idx);
        } else if line.contains("dstorage(portable): reads so far") {
            self.last_read = Some((t, self.frame));
        }
    }

    fn presented(&mut self, line: &str, t: f64, idx: u64) {
        let (draws, drawn) = (kv(line, " draws=").unwrap_or(0), kv(line, " drawn=").unwrap_or(0));
        let b = self.buckets.entry(idx).or_default();
        b.frame = b.frame.max(self.frame);
        b.draws += draws;
        b.drawn += drawn;
        self.hit("first_present", t, "frame presented");
        if drawn >= LIT_DRAWN && self.has("mesh_pipelines") && self.has("indirect_nonzero") {
            self.hit("lit", t, "drawn >= 200");
        }
    }

    fn queue_depth(&mut self, line: &str, t: f64, idx: u64) {
        let queued = kv(line, " queued=").unwrap_or(0);
        self.queue_lines = true;
        let b = self.buckets.entry(idx).or_default();
        b.queue = Some(queued);
        b.frame = b.frame.max(self.frame);
        if queued > QUEUE_LOW {
            self.deep_queue = true;
        } else if self.deep_queue {
            self.hit("queue_drained", t, "queue depth");
        }
    }

    /// Closes the run: windows, the fallback and the streaming milestone.
    pub fn finish(mut self) -> Option<Milestones> {
        let t0 = self.t0?;
        let span = (self.last_ms - t0) as f64 / 1000.0;
        if !self.has("queue_drained") && !self.queue_lines {
            // Old logs: the first quiet window after a busy one.
            let mut busy = false;
            for (idx, b) in &self.buckets {
                if b.null_binds >= NULL_QUIET {
                    busy = true;
                } else if busy && !self.busy_nulls {
                    let t = (*idx as f64 + 1.0) * WINDOW_SECS;
                    self.null_fallback =
                        Some(Hit { key: "queue_drained", t: t.min(span), frame: b.frame, via: "null binds quiet" });
                    break;
                }
            }
        }
        if let Some(h) = self.null_fallback.take() {
            self.hits.push(h);
        }
        if let Some((t, frame)) = self.last_read {
            if span - t >= QUIET_SECS {
                self.hits.push(Hit { key: "streaming_quiet", t, frame, via: "last dstorage read" });
            }
        }
        self.hits.sort_by_key(|h| KEYS.iter().position(|(k, _)| *k == h.key));
        let mut frame = 0;
        let series = self
            .buckets
            .iter()
            .map(|(idx, b)| {
                frame = frame.max(b.frame);
                Sample {
                    t: *idx as f64 * WINDOW_SECS,
                    frame,
                    null_binds: b.null_binds,
                    null_graphics: b.null_graphics,
                    queue: b.queue,
                    draws: b.draws,
                    drawn: b.drawn,
                }
            })
            .collect();
        Some(Milestones { hits: self.hits, series, span })
    }
}

/// `marker<digits>` anywhere in `line` (the marker carries its leading space).
fn kv(line: &str, marker: &str) -> Option<u64> {
    let at = line.find(marker)? + marker.len();
    let digits: String = line[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Whether a `hot-pipeline|g|` line names a mesh stage (`|mesh:` or `,mesh:`).
fn has_mesh_stage(line: &str) -> bool {
    line.contains("|mesh:") || line.contains(",mesh:")
}

/// Whether a `hot-pipeline|g|<colors>|<depth>|<topo>|<elems>|<shaders>` token
/// describes a multi-target (G-buffer, >= 4 color targets + depth) mesh+pixel pipeline.
fn is_gbuffer_mesh_hot_pipeline(line: &str) -> bool {
    let Some(rest) = line.split_once("hot-pipeline|g|").map(|(_, r)| r) else {
        return false;
    };
    let tok = rest.split_whitespace().next().unwrap_or("");
    let mut parts = tok.split('|');
    let Some(colors) = parts.next() else { return false };
    let Some(depth) = parts.next() else { return false };
    let Some(_topo) = parts.next() else { return false };
    let Some(_elems) = parts.next() else { return false };
    let Some(shaders) = parts.next() else { return false };
    colors.split(',').filter(|c| !c.is_empty()).count() >= 4
        && !depth.is_empty()
        && depth != "-"
        && shaders.contains("mesh:")
        && shaders.contains("pixel:")
}

/// `marker<K>/<N>`.
fn pair(line: &str, marker: &str) -> Option<(u64, u64)> {
    let at = line.find(marker)? + marker.len();
    let rest = &line[at..];
    let (k, n) = rest.split_once('/')?;
    let n: String = n.chars().take_while(char::is_ascii_digit).collect();
    Some((k.parse().ok()?, n.parse().ok()?))
}

/// Epoch milliseconds of a leading `YYYY-MM-DDTHH:MM:SS.ffffffZ`.
pub fn parse_time(line: &str) -> Option<i64> {
    let b = line.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[10] != b'T' || b[13] != b':' {
        return None;
    }
    let num = |a: usize, z: usize| line.get(a..z)?.parse::<i64>().ok();
    let (y, mo, d) = (num(0, 4)?, num(5, 7)?, num(8, 10)?);
    let (h, mi, s) = (num(11, 13)?, num(14, 16)?, num(17, 19)?);
    let frac: String = line[19..].chars().skip(1).take_while(char::is_ascii_digit).take(3).collect();
    let ms = format!("{frac:0<3}").parse::<i64>().ok()?;
    // Days from civil (Howard Hinnant).
    let y = if mo <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (mo + if mo > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(((days * 24 + h) * 60 + mi) * 60_000 + s * 1000 + ms)
}
