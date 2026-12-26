//! `VICTORY_DRAW_STATS=<n>`: the spans of `victory_vulkan::draw_stats` added up by pipeline, written to `draw-stats.tsv`
//! beside the counters at the end of every `gpu_time` window (the last, partial one is not).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use parking_lot::Mutex;
use victory_vulkan::draw_stats::pools::Measured;
use victory_vulkan::draw_stats::{Kind, every, table};

/// One pipeline in one window.
#[derive(Clone, Debug, Default, PartialEq)]
struct Sum {
    row: table::Row,
    /// Of the spans whose workgroups the commands name: the workgroups, and what the driver counted.
    direct: (u64, u64),
}

#[derive(Default)]
struct State {
    pipelines: HashMap<u64, Sum>,
    /// Every frame measured so far, so that one whose buffers are read in two windows counts once.
    seen: HashSet<u64>,
    frames: u64,
    lost: u64,
    unit: Option<Unit>,
    text: String,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Threads of a workgroup, by mesh pipeline.
static THREADS: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

pub(crate) use victory_vulkan::draw_stats::enabled;

/// A graphics pipeline was made, `threads` = the group size of its mesh program. Said of every one: handles come back.
pub(crate) fn pipeline(raw: u64, threads: Option<u32>) {
    let mut map = THREADS.lock();
    let map = map.get_or_insert_with(HashMap::new);
    match threads {
        Some(n) => map.insert(raw, n),
        None => map.remove(&raw),
    };
}

/// `to` is `from`'s program linked again.
pub(crate) fn same_program(from: u64, to: u64) {
    let threads = THREADS.lock().as_ref().and_then(|m| m.get(&from).copied());
    pipeline(to, threads);
}

/// What the driver counts as a mesh shader invocation. Vulkan says threads; the spans with known workgroups show it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unit {
    Threads,
    Groups,
}

/// From `(workgroups, counted, threads of a group)`.
fn unit(direct: impl Iterator<Item = (u64, u64, u64)>) -> Option<Unit> {
    let (mut groups, mut threads, mut counted) = (0u64, 0u64, 0u64);
    for (g, c, t) in direct.filter(|d| d.2 > 1) {
        groups += g;
        threads += g * t;
        counted += c;
    }
    if counted == 0 || groups == 0 {
        return None;
    }
    Some(if counted.abs_diff(groups) < counted.abs_diff(threads) { Unit::Groups } else { Unit::Threads })
}

fn workgroups(counted: u64, threads: Option<u32>, unit: Unit) -> Option<u64> {
    match unit {
        Unit::Groups => Some(counted),
        Unit::Threads => threads.filter(|t| *t != 0).map(|t| counted.div_ceil(u64::from(t))),
    }
}

impl State {
    /// One command buffer of `frame`.
    fn add(&mut self, frame: u64, spans: &[Measured], lost: u64) {
        if self.seen.insert(frame) {
            self.frames += 1;
        }
        self.lost += lost;
        let mut targets = HashSet::new();
        for m in spans {
            let (s, c) = (&m.scope, &m.counts);
            let sum = self.pipelines.entry(s.pipeline).or_default();
            let r = &mut sum.row;
            r.mesh = s.kind == Kind::Mesh;
            r.ms += m.ms;
            r.spans += 1;
            r.draws += s.draws;
            r.at_most += s.at_most;
            r.shader += c.shader;
            r.prims += c.prims;
            r.clipped += c.clipped;
            r.fragments += c.fragments;
            if targets.insert((s.pipeline, s.target)) {
                r.pixels += s.pixels;
            }
            if let Some(groups) = s.groups {
                sum.direct.0 += groups;
                sum.direct.1 += c.shader;
            }
        }
    }

    /// The window so far, which starts anew.
    fn window(&mut self, end_ms: u64, secs: f64, threads: impl Fn(u64) -> Option<u32>, name: impl Fn(&mut String, u64)) -> table::Window {
        let sums = std::mem::take(&mut self.pipelines);
        let known = unit(sums.iter().filter_map(|(&p, s)| Some((s.direct.0, s.direct.1, u64::from(threads(p)?)))));
        self.unit = known.or(self.unit);
        let unit = self.unit.unwrap_or(Unit::Threads);
        let rows = sums.into_iter().map(|(p, sum)| {
            let mut row = sum.row;
            name(&mut row.label, p);
            row.groups = if row.mesh { workgroups(row.shader, threads(p), unit) } else { None };
            row
        });
        let mut window = table::Window {
            end_ms,
            secs,
            every: every(),
            frames: std::mem::take(&mut self.frames),
            lost: std::mem::take(&mut self.lost),
            rows: rows.collect(),
        };
        window.rows.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        window
    }
}

/// Adds one command buffer that has completed.
pub(crate) fn add(frame: u64, spans: &[Measured], lost: u64) {
    STATE.lock().get_or_insert_with(State::default).add(frame, spans, lost);
}

fn path() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("VICTORY_COUNTERS")?).with_file_name(table::FILE))
}

/// Ends a window of `secs` and writes the file anew, whole: a reader never sees half of it.
pub(crate) fn flush(secs: f64) {
    let mut guard = STATE.lock();
    let Some(state) = guard.as_mut() else { return };
    let Some(path) = path() else { return };
    let end_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
    let threads = |p: u64| THREADS.lock().as_ref().and_then(|m| m.get(&p).copied());
    let window = state.window(end_ms, secs, threads, crate::frame_dump::write_label);
    if state.text.is_empty() {
        state.text.push_str(table::HEADER);
    }
    window.write(&mut state.text);
    let new = path.with_extension(format!("tsv.{}.new", std::process::id()));
    if let Err(why) = std::fs::write(&new, &state.text).and_then(|()| std::fs::rename(&new, &path)) {
        tracing::warn!(%why, ?path, "draw stats: not written");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_vulkan::draw_stats::{Counts, Scope};

    fn span(pipeline: u64, target: u64, groups: Option<u64>, shader: u64, ms: f64) -> Measured {
        let scope = Scope { pipeline, kind: Kind::Mesh, query: 0, mark: Some(0), draws: 2, at_most: 0, groups, target, pixels: 100 };
        Measured { scope, counts: Counts { shader, prims: 5, clipped: 4, fragments: 50 }, ms }
    }

    fn label(out: &mut String, p: u64) {
        out.push_str(&format!("p{p}"));
    }

    #[test]
    fn spans_add_up_by_pipeline_and_a_target_counts_once_a_buffer() {
        let mut s = State::default();
        s.add(30, &[span(1, 7, None, 64, 1.0), span(1, 7, None, 64, 0.5), span(2, 7, None, 32, 4.0), span(1, 8, None, 0, 0.0)], 3);
        s.add(30, &[span(1, 7, None, 64, 1.0)], 0);
        let w = s.window(9, 5.0, |p| (p == 1).then_some(32), label);
        assert_eq!((w.frames, w.lost, w.end_ms), (1, 3, 9), "two buffers of one frame");
        assert_eq!(w.rows.iter().map(|r| r.label.as_str()).collect::<Vec<_>>(), ["p2", "p1"]);
        let r = &w.rows[1];
        assert_eq!((r.ms, r.spans, r.draws, r.fragments, r.prims), (2.5, 4, 8, 200, 20));
        assert_eq!(r.pixels, 300, "targets 7 and 8 in the first buffer, 7 in the second");
        assert_eq!((r.groups, w.rows[0].groups), (Some(6), None), "192 threads of 32; no group size, no groups");
        // The frame goes on in the next window: its spans count there, the frame does not again.
        s.add(30, &[span(1, 7, None, 64, 1.0)], 0);
        let next = s.window(10, 5.0, |_| None, label);
        assert_eq!((next.frames, next.rows.len(), next.lost), (0, 1, 0));
    }

    #[test]
    fn known_workgroups_show_what_the_driver_counts_and_it_is_remembered() {
        assert_eq!(unit([(10, 320, 32), (1, 64, 64)].into_iter()), Some(Unit::Threads));
        assert_eq!(unit([(10, 10, 32)].into_iter()), Some(Unit::Groups));
        assert_eq!(unit([(10, 10, 1), (0, 0, 32)].into_iter()), None, "a group of one thread tells nothing");
        let mut s = State::default();
        s.add(1, &[span(1, 7, Some(10), 10, 1.0), span(2, 7, None, 6, 1.0)], 0);
        let groups = |w: table::Window, p: &str| w.rows.iter().find(|r| r.label == p).unwrap().groups;
        assert_eq!(groups(s.window(0, 5.0, |_| Some(32), label), "p2"), Some(6));
        s.add(2, &[span(2, 7, None, 6, 1.0)], 0);
        assert_eq!(groups(s.window(0, 5.0, |_| Some(32), label), "p2"), Some(6), "no direct draw in this window");
    }

    #[test]
    fn a_relinked_pipeline_keeps_the_group_size_and_a_reused_handle_does_not() {
        let get = |p: u64| THREADS.lock().as_ref().and_then(|m| m.get(&p).copied());
        pipeline(0xd5_0001, Some(64));
        same_program(0xd5_0001, 0xd5_0002);
        assert_eq!(get(0xd5_0002), Some(64));
        pipeline(0xd5_0002, None);
        assert_eq!(get(0xd5_0002), None);
    }
}
