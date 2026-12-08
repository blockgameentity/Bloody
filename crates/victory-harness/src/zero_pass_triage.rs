//! "Why is this pass 0.00%?": every all-zero render pass of a run, explained
//! from what the run already wrote: `passes.md` (which passes are empty),
//! `frame-dump.txt` (what each pass drew and with which pipeline), the
//! pipeline counters (queued lanes, refusals) and `run-*.log` (the last
//! `execute_indirect` non-zero telemetry, compute still compiling).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::report_pipelines::PipelineStats;
use crate::report_triage::PipelineTriage;

/// Findings printed in `report.txt`; the rest is counted (`report.json` has all).
const MAX_FINDINGS: usize = 24;
/// Below this share of non-zero indirect args a producer is called "mostly zero".
const MOSTLY_ZERO_PCT: u64 = 5;

/// One `passes.md` row.
#[derive(Clone, Debug, PartialEq)]
pub struct PassRow {
    pub idx: usize,
    pub size: String,
    pub format: String,
    pub shaders: String,
    pub nonzero_pct: f64,
}

/// What `frame-dump.txt` says one pass drew.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DumpPass {
    pub draws: u64,
    pub null_draws: u64,
    pub mesh_indirect: u64,
    pub indexed_indirect: u64,
    pub plain_indirect: u64,
    pub rc4_zero: u64,
}

impl DumpPass {
    pub fn indirect(&self) -> u64 {
        self.mesh_indirect + self.indexed_indirect + self.plain_indirect
    }
}

/// `non-zero / total` of one `execute_indirect` kind.
pub type Ratio = (u64, u64);

/// The run-wide facts a pass is explained against.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Context {
    pub refused: u64,
    pub queued_graphics: u64,
    pub queued_giant: u64,
    pub uncompiled_compute: Vec<String>,
    pub mesh: Option<Ratio>,
    pub indexed: Option<Ratio>,
    pub draw: Option<Ratio>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub row: PassRow,
    pub dump: Option<DumpPass>,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ZeroPassTriage {
    pub passes: usize,
    pub frame: Option<u64>,
    pub dump_frame: Option<u64>,
    pub findings: Vec<Finding>,
}

impl ZeroPassTriage {
    /// Reads `passes.md` and `frame-dump.txt` in `out` plus the log. `None`
    /// when the run wrote no `passes.md` (`VICTORY_PASS_TARGETS` unset).
    pub fn load(
        out: &Path,
        log: Option<&Path>,
        pipelines: Option<&PipelineStats>,
        triage: Option<&PipelineTriage>,
    ) -> Option<Self> {
        let md = std::fs::read_to_string(out.join("passes.md")).ok()?;
        let (frame, rows) = parse_passes_md(&md);
        if rows.is_empty() {
            return None;
        }
        let dump = std::fs::read_to_string(out.join("frame-dump.txt")).ok();
        let (dump_frame, passes) = dump.as_deref().map(parse_frame_dump).unzip();
        let mut ctx = Context::default();
        if let Some(p) = pipelines {
            ctx.refused = p.get("refused");
            ctx.queued_graphics = p.get("queue_fast_graphics") + p.get("queue_graphics");
            ctx.queued_giant = p.get("queue_giant_graphics");
        }
        if let Some(t) = triage {
            ctx.uncompiled_compute.clone_from(&t.uncompiled_compute);
        }
        if let Some((mesh, indexed, draw)) = log.and_then(last_indirect_totals) {
            (ctx.mesh, ctx.indexed, ctx.draw) = (mesh, indexed, draw);
        }
        Some(Self::build(frame, dump_frame.flatten(), rows, passes.as_ref(), &ctx))
    }

    pub fn build(
        frame: Option<u64>,
        dump_frame: Option<u64>,
        rows: Vec<PassRow>,
        dump: Option<&BTreeMap<usize, DumpPass>>,
        ctx: &Context,
    ) -> Self {
        let passes = rows.len();
        let findings = rows
            .into_iter()
            .filter(|r| r.nonzero_pct < 0.005)
            .map(|row| {
                let d = dump.and_then(|m| m.get(&row.idx)).cloned();
                let reasons = explain(&row, d.as_ref(), dump.is_some(), ctx);
                Finding { row, dump: d, reasons }
            })
            .collect();
        Self { passes, frame, dump_frame, findings }
    }

    pub fn lines(&self) -> Vec<String> {
        let at = |f: Option<u64>| f.map_or_else(|| "?".to_owned(), |f| f.to_string());
        let mut out = vec![format!(
            "zero-pass triage {} of {} passes at 0.00% (passes.md frame {}, frame-dump frame {})",
            self.findings.len(),
            self.passes,
            at(self.frame),
            at(self.dump_frame)
        )];
        for f in self.findings.iter().take(MAX_FINDINGS) {
            out.push(format!(
                "  #{} {} {}: {}",
                f.row.idx,
                f.row.size,
                f.row.format,
                f.reasons.join("; ")
            ));
        }
        if self.findings.len() > MAX_FINDINGS {
            out.push(format!("  (+{} more in report.json)", self.findings.len() - MAX_FINDINGS));
        }
        out
    }

    pub fn json(&self) -> String {
        let num = |f: Option<u64>| f.map_or_else(|| "null".to_owned(), |f| f.to_string());
        let items: Vec<String> = self
            .findings
            .iter()
            .map(|f| {
                let d = f.dump.clone().unwrap_or_default();
                let reasons: Vec<String> = f.reasons.iter().map(|r| format!("\"{}\"", esc(r))).collect();
                format!(
                    "{{\"pass\":{},\"size\":\"{}\",\"format\":\"{}\",\"draws\":{},\"null_draws\":{},\"indirect_draws\":{},\"reasons\":[{}]}}",
                    f.row.idx,
                    esc(&f.row.size),
                    esc(&f.row.format),
                    d.draws,
                    d.null_draws,
                    d.indirect(),
                    reasons.join(",")
                )
            })
            .collect();
        format!(
            "{{\"passes\":{},\"zero\":{},\"frame\":{},\"dump_frame\":{},\"findings\":[{}]}}",
            self.passes,
            self.findings.len(),
            num(self.frame),
            num(self.dump_frame),
            items.join(",")
        )
    }
}

fn esc(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '"' | '\\' => vec!['\\', c],
            c if c.is_control() => vec![' '],
            c => vec![c],
        })
        .collect()
}

/// Why `row` (an all-zero pass) drew nothing, most telling first.
pub fn explain(row: &PassRow, dump: Option<&DumpPass>, have_dump: bool, ctx: &Context) -> Vec<String> {
    let Some(d) = dump else {
        return vec![if have_dump {
            "absent from frame-dump.txt (another frame, or the pass was not recorded)".to_owned()
        } else {
            "no frame-dump.txt (run with --frame-dump)".to_owned()
        }];
    };
    let mut why = Vec::new();
    let bound = d.draws.saturating_sub(d.null_draws);
    if d.draws == 0 {
        why.push("no draws recorded".to_owned());
    } else if d.null_draws == d.draws {
        why.push(format!("all {} draws are pipe:0x0 (no host pipeline bound)", d.draws));
    } else if d.null_draws > 0 {
        why.push(format!("{}/{} draws are pipe:0x0", d.null_draws, d.draws));
    }
    if d.null_draws > 0 {
        let queued = ctx.queued_graphics + ctx.queued_giant;
        if queued > 0 {
            why.push(format!(
                "{queued} graphics pipelines still queued (G={} GiantG={})",
                ctx.queued_graphics, ctx.queued_giant
            ));
        }
        if ctx.refused > 0 {
            why.push(format!("{} pipelines refused in the run", ctx.refused));
        }
    }
    for (n, ratio, kind) in [
        (d.mesh_indirect, ctx.mesh, "draw_mesh_indirect"),
        (d.indexed_indirect, ctx.indexed, "draw_indexed_indirect"),
        (d.plain_indirect, ctx.draw, "draw_indirect"),
    ] {
        if n == 0 {
            continue;
        }
        why.push(match ratio {
            Some((0, total)) => format!("{n} {kind}: args all zero (0/{total} non-zero)"),
            Some((nz, total)) if nz * 100 < total * MOSTLY_ZERO_PCT => {
                format!("{n} {kind}: args mostly zero ({nz}/{total} non-zero)")
            }
            Some((nz, total)) => format!("{n} {kind}: args {nz}/{total} non-zero"),
            None => format!("{n} {kind}: args producer not measured"),
        });
    }
    if d.rc4_zero > 0 {
        why.push(format!("{} of {} draws have rc4[0]=0x0 (root constant 4 unset)", d.rc4_zero, d.draws));
    }
    let tiled = row.shaders.to_ascii_lowercase().contains("tiledlighting");
    if (d.indirect() > 0 || tiled) && !ctx.uncompiled_compute.is_empty() {
        let list: Vec<&str> = ctx.uncompiled_compute.iter().take(3).map(String::as_str).collect();
        let more = ctx.uncompiled_compute.len().saturating_sub(3);
        let tail = if more > 0 { format!(" (+{more})") } else { String::new() };
        why.push(format!(
            "{} compute pipelines still compiling at exit: {}{tail}",
            ctx.uncompiled_compute.len(),
            list.join(",")
        ));
    }
    if why.is_empty() && bound > 0 {
        why.push(format!("{bound} bound draws drew nothing: check depth/stencil, scissor, culling"));
    }
    why
}

/// `| #4 | addr | WxH | `fmt` | shaders | 100.00% | ... |` rows and the frame.
pub fn parse_passes_md(text: &str) -> (Option<u64>, Vec<PassRow>) {
    let frame = text.lines().next().and_then(|l| number_after(l, "(frame "));
    let rows = text
        .lines()
        .filter(|l| l.starts_with("| #"))
        .filter_map(|l| {
            let c: Vec<&str> = l.split('|').map(str::trim).collect();
            Some(PassRow {
                idx: c.get(1)?.trim_start_matches('#').parse().ok()?,
                size: (*c.get(3)?).to_owned(),
                format: c.get(4)?.trim_matches('`').to_owned(),
                shaders: (*c.get(5)?).to_owned(),
                nonzero_pct: c.get(6)?.trim_end_matches('%').parse().ok()?,
            })
        })
        .collect();
    (frame, rows)
}

/// The draws of every pass in a `frame-dump.txt`, keyed by pass number.
pub fn parse_frame_dump(text: &str) -> (Option<u64>, BTreeMap<usize, DumpPass>) {
    let mut frame = None;
    let mut passes: BTreeMap<usize, DumpPass> = BTreeMap::new();
    let mut cur: Option<usize> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("pass #") {
            let idx = rest.split(':').next().and_then(|n| n.parse().ok());
            cur = idx;
            if let Some(i) = idx {
                let d = passes.entry(i).or_default();
                d.draws += line.rfind("draws=").and_then(|p| number_after(&line[p..], "draws=")).unwrap_or(0);
            }
        } else if line.starts_with("frame=") {
            frame = number_after(line, "frame=");
        } else if let (Some(i), Some((n, kind))) = (cur, draw_line(line)) {
            let d = passes.entry(i).or_default();
            if line.contains("pipe:0x0") {
                d.null_draws += n;
            }
            if line.contains("rc4=[0x0,") {
                d.rc4_zero += n;
            }
            if kind.contains("indirect") {
                if kind.contains("mesh") {
                    d.mesh_indirect += n;
                } else if kind.contains("indexed") {
                    d.indexed_indirect += n;
                } else {
                    d.plain_indirect += n;
                }
            }
        }
    }
    (frame, passes)
}

/// `  59x draw_mesh_indirect(1x1) ...` into `(59, "draw_mesh_indirect")`.
fn draw_line(line: &str) -> Option<(u64, &str)> {
    let (count, rest) = line.trim_start().split_once("x ")?;
    let kind = rest.split('(').next()?;
    Some((count.parse().ok()?, kind))
}

fn number_after(line: &str, key: &str) -> Option<u64> {
    let rest = &line[line.find(key)? + key.len()..];
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// The last `execute_indirect non-zero telemetry` line's run totals.
fn last_indirect_totals(log: &Path) -> Option<(Option<Ratio>, Option<Ratio>, Option<Ratio>)> {
    const KEY: &[u8] = b"execute_indirect non-zero telemetry";
    let mut reader = BufReader::new(std::fs::File::open(log).ok()?);
    let (mut buf, mut last) = (Vec::new(), None);
    while reader.read_until(b'\n', &mut buf).ok()? > 0 {
        if buf.windows(KEY.len()).any(|w| w == KEY) {
            last = Some(String::from_utf8_lossy(&buf).into_owned());
        }
        buf.clear();
    }
    let line = last?;
    let ratio = |key: &str| {
        let rest = &line[line.find(key)? + key.len()..];
        let (nz, rest) = rest.split_once('/')?;
        let total = rest.split(|c: char| !c.is_ascii_digit()).next()?;
        Some((nz.parse().ok()?, total.parse().ok()?))
    };
    Some((ratio("total_mesh="), ratio("total_indexed="), ratio("total_draw=")))
}

#[cfg(test)]
#[path = "zero_pass_triage_tests.rs"]
mod tests;
