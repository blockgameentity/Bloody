//! `draw-stats.tsv`: what `victory-gpu` writes and `victory-soak` reads, in windows of a few seconds, and the report's lines.
//!
//! An `F` row opens a window (its end, its length, how many frames were measured, how many draws had no query); the `P` rows
//! after it are its pipelines, sums over those frames.

use std::collections::HashMap;
use std::fmt::Write;

pub const FILE: &str = "draw-stats.tsv";

/// The first line of the file.
pub const HEADER: &str = "# F window_end_unix_ms window_s one_frame_in frames lost_draws | \
P kind ms spans draws draws_at_most mesh_workgroups shader_invocations primitives primitives_clipped fragments target_pixels pipeline\n";

/// One pipeline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub mesh: bool,
    pub ms: f64,
    /// Runs of draws between binds.
    pub spans: u64,
    pub draws: u64,
    /// How many of `draws` are only the most a count in GPU memory allows.
    pub at_most: u64,
    /// Mesh workgroups; `None`: a vertex pipeline, or its group size is not known.
    pub groups: Option<u64>,
    /// Vertex or mesh shader invocations, as the driver counts them.
    pub shader: u64,
    pub prims: u64,
    pub clipped: u64,
    pub fragments: u64,
    /// Pixels of the targets it drew into, each once a command buffer; 0 = not known.
    pub pixels: u64,
    pub label: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Window {
    pub end_ms: u64,
    pub secs: f64,
    pub every: u64,
    pub frames: u64,
    pub lost: u64,
    pub rows: Vec<Row>,
}

impl Window {
    pub fn write(&self, out: &mut String) {
        let _ = writeln!(out, "F\t{}\t{:.3}\t{}\t{}\t{}", self.end_ms, self.secs, self.every, self.frames, self.lost);
        for r in &self.rows {
            let groups = r.groups.map_or_else(|| "?".to_owned(), |g| g.to_string());
            let _ = writeln!(
                out,
                "P\t{}\t{:.6}\t{}\t{}\t{}\t{groups}\t{}\t{}\t{}\t{}\t{}\t{}",
                if r.mesh { "mesh" } else { "vertex" },
                r.ms,
                r.spans,
                r.draws,
                r.at_most,
                r.shader,
                r.prims,
                r.clipped,
                r.fragments,
                r.pixels,
                r.label.replace(['\t', '\n'], " ")
            );
        }
    }
}

fn row(f: &[&str]) -> Option<Row> {
    let n = |at: usize| f.get(at)?.parse::<u64>().ok();
    Some(Row {
        mesh: *f.get(1)? == "mesh",
        ms: f.get(2)?.parse().ok()?,
        spans: n(3)?,
        draws: n(4)?,
        at_most: n(5)?,
        groups: n(6),
        shader: n(7)?,
        prims: n(8)?,
        clipped: n(9)?,
        fragments: n(10)?,
        pixels: n(11)?,
        label: (*f.get(12)?).to_owned(),
    })
}

fn window(f: &[&str]) -> Option<Window> {
    let n = |at: usize| f.get(at)?.parse::<u64>().ok();
    Some(Window { end_ms: n(1)?, secs: f.get(2)?.parse().ok()?, every: n(3)?, frames: n(4)?, lost: n(5)?, rows: Vec::new() })
}

/// The windows of a file; a line that cannot be read is left out.
pub fn parse(text: &str) -> Vec<Window> {
    let mut out: Vec<Window> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "F" => out.extend(window(&f)),
            "P" => {
                if let (Some(w), Some(r)) = (out.last_mut(), row(&f)) {
                    w.rows.push(r);
                }
            }
            _ => {}
        }
    }
    out
}

/// Several windows as one, a pipeline's rows added up, the most expensive first.
pub fn merge<'a>(windows: impl IntoIterator<Item = &'a Window>) -> Window {
    let mut sum = Window::default();
    let mut rows: HashMap<(&str, bool), Row> = HashMap::new();
    for w in windows {
        sum.end_ms = sum.end_ms.max(w.end_ms);
        sum.secs += w.secs;
        sum.every = w.every;
        sum.frames += w.frames;
        sum.lost += w.lost;
        for r in &w.rows {
            rows.entry((r.label.as_str(), r.mesh))
                .and_modify(|t| {
                    t.ms += r.ms;
                    t.spans += r.spans;
                    t.draws += r.draws;
                    t.at_most += r.at_most;
                    t.groups = t.groups.zip(r.groups).map(|(a, b)| a + b);
                    t.shader += r.shader;
                    t.prims += r.prims;
                    t.clipped += r.clipped;
                    t.fragments += r.fragments;
                    t.pixels += r.pixels;
                })
                .or_insert_with(|| r.clone());
        }
    }
    sum.rows = rows.into_values().collect();
    sum.rows.sort_by(|a, b| b.ms.total_cmp(&a.ms).then_with(|| a.label.cmp(&b.label)));
    sum
}

/// `ms` per one of `n`, in units of `1 / scale` ms.
fn per(ms: f64, scale: f64, n: u64) -> String {
    if n == 0 { "-".to_owned() } else { format!("{:.2}", ms * scale / n as f64) }
}

/// The report's lines, one per pipeline for the `top` most expensive. Empty without a measured frame.
pub fn lines(w: &Window, top: usize) -> Vec<String> {
    if w.frames == 0 {
        return Vec::new();
    }
    let frames = w.frames as f64;
    let total: f64 = w.rows.iter().map(|r| r.ms).sum();
    let mut out = vec![
        format!(
            "draw stats    {:.2} ms/frame in the draws of {} pipelines ({} frames measured, one in {}); {} draws had no query",
            total / frames,
            w.rows.len(),
            w.frames,
            w.every,
            w.lost
        ),
        "draw stats    all of a pipeline's time over each count: what it follows is the column that stays alike. frag/px: fragments per \
         pixel of the whole target, the least the overdraw can be; >: draws counted in GPU memory, at least this long each"
            .to_owned(),
        format!(
            "  {:>8} {:>8} {:>8} {:>9} {:>7} {:>8} {:>9} {:>10} {:>10}  pipeline",
            "ms/frame", "ns/frag", "ns/group", "us/draw", "frag/px", "draws/f", "groups/f", "prims/f", "frags/f"
        ),
    ];
    for r in w.rows.iter().take(top) {
        let a_frame = |n: u64| format!("{:.0}", n as f64 / frames);
        let mark = if r.at_most > 0 { ">" } else { "" };
        let unknown = if r.mesh { "?" } else { "-" };
        out.push(format!(
            "  {:>8.3} {:>8} {:>8} {:>9} {:>7} {:>8} {:>9} {:>10} {:>10}  {}",
            r.ms / frames,
            per(r.ms, 1e6, r.fragments),
            r.groups.map_or_else(|| unknown.to_owned(), |g| per(r.ms, 1e6, g)),
            format!("{mark}{}", per(r.ms, 1e3, r.draws)),
            if r.pixels == 0 { "?".to_owned() } else { format!("{:.2}", r.fragments as f64 / r.pixels as f64) },
            a_frame(r.draws),
            r.groups.map_or_else(|| unknown.to_owned(), a_frame),
            a_frame(r.prims),
            a_frame(r.fragments),
            r.label
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(label: &str, ms: f64, groups: Option<u64>) -> Row {
        Row { mesh: true, ms, spans: 2, draws: 4, at_most: 0, groups, shader: 640, prims: 100, clipped: 90, fragments: 1000, pixels: 500, label: label.to_owned() }
    }

    fn window(end_ms: u64, rows: Vec<Row>) -> Window {
        Window { end_ms, secs: 5.0, every: 30, frames: 2, lost: 1, rows }
    }

    #[test]
    fn a_file_reads_back_as_written() {
        let windows = [window(1000, vec![row("mesh:ab+pixel:cd", 1.5, Some(10)), row("x", 0.25, None)]), window(6000, Vec::new())];
        let mut text = HEADER.to_owned();
        windows.iter().for_each(|w| w.write(&mut text));
        assert_eq!(parse(&text), windows);
        // A line cut off by the end of the run is left out, the rest stands.
        let cut = &text[..text.find("\tx\n").unwrap()];
        assert_eq!(parse(cut)[0].rows.len(), 1);
    }

    #[test]
    fn windows_add_up_and_an_unknown_part_makes_the_sum_unknown() {
        let a = window(1000, vec![row("a", 1.0, Some(10)), row("b", 5.0, Some(1))]);
        let b = window(6000, vec![row("a", 3.0, Some(30)), row("b", 1.0, None)]);
        let sum = merge([&a, &b]);
        assert_eq!((sum.frames, sum.lost, sum.end_ms), (4, 2, 6000));
        assert_eq!(sum.rows.iter().map(|r| r.label.as_str()).collect::<Vec<_>>(), ["b", "a"], "the most expensive first");
        assert_eq!((sum.rows[1].ms, sum.rows[1].groups, sum.rows[1].fragments), (4.0, Some(40), 2000));
        assert_eq!(sum.rows[0].groups, None);
    }

    #[test]
    fn the_table_divides_by_each_count_and_says_what_it_does_not_know() {
        let mut memory = row("counted", 0.5, None);
        memory.at_most = 4;
        memory.pixels = 0;
        memory.fragments = 0;
        let out = lines(&window(0, vec![row("known", 2.0, Some(10)), memory]), 30);
        let cells = |l: &str| l.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        // 2 ms in 2 frames; 2e6 ns over 1000 fragments and 10 groups; 2000 us over 4 draws; 1000 fragments on 500 pixels.
        assert_eq!(cells(&out[3]), ["1.000", "2000.00", "200000.00", "500.00", "2.00", "2", "5", "50", "500", "known"]);
        assert_eq!(cells(&out[4]), ["0.250", "-", "?", ">125.00", "?", "2", "?", "50", "0", "counted"]);
        assert_eq!(lines(&window(0, vec![row("a", 1.0, None), row("b", 1.0, None)]), 1).len(), 4, "the top one only");
        assert!(lines(&Window::default(), 30).is_empty());
    }
}
