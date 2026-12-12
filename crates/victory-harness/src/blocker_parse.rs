//! The readers behind `blocker`: `passes.md`, `frame-dump.txt` and the run
//! log's null-bind telemetry.

use std::collections::{HashMap, HashSet};

/// One `passes.md` row.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub idx: usize,
    pub addr: String,
    pub w: u64,
    pub h: u64,
    pub format: String,
    pub shaders: String,
    pub nonzero: f64,
    /// `NaN / Inf / neg` cell: pixels with a NaN, an Inf.
    pub nan: u64,
    pub inf: u64,
    /// The `PNG` cell (`pass-N-ADDR.png`, beside the `passes.md`).
    pub png: String,
    /// Channel balance: from the row's own cells, or filled from the PNG
    /// (`pass_channels::fill_from_pngs`) for a dump older than those cells.
    pub channels: Option<crate::pass_channels::Channels>,
}

/// `[INDIRECT AUDIT]` of one indirect draw group.
#[derive(Clone, Debug, PartialEq)]
pub struct Audit {
    pub kind: String,
    pub nonzero: u64,
    pub total: u64,
    pub producer: String,
    pub compiled: bool,
}

impl Audit {
    /// Under 5% of the argument records non-zero.
    pub fn zero(&self) -> bool {
        self.nonzero * 100 < self.total * 5
    }
}

/// `  3x draw_mesh_indirect(1x1) ... mesh:HASH(NAME)`.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawLine {
    pub count: u64,
    pub hashes: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DumpPass {
    pub idx: usize,
    pub target: Option<String>,
    pub w: u64,
    pub h: u64,
    pub presented: bool,
    pub draws: u64,
    pub depth_test: Option<bool>,
    pub depth_cmp: String,
    pub draw_lines: Vec<DrawLine>,
    pub audits: Vec<Audit>,
    pub names: Vec<(String, String)>,
}

impl DumpPass {
    /// `PS_Name` strings in draw order, pixel names first.
    pub fn draw_names(&self, names: &HashMap<String, String>) -> Vec<String> {
        let mut out: Vec<String> = self
            .names
            .iter()
            .filter(|(s, _)| s == "pixel")
            .filter_map(|(_, h)| names.get(h).cloned())
            .collect();
        out.dedup();
        out
    }

    fn hashes(&self) -> HashSet<&str> {
        self.draw_lines.iter().flat_map(|d| d.hashes.iter().map(String::as_str)).collect()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Dump {
    pub frame: Option<u64>,
    pub passes: Vec<DumpPass>,
    pub null_dispatches: u64,
}

pub fn esc(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '"' | '\\' => vec!['\\', c],
            c if c.is_control() => vec![' '],
            c => vec![c],
        })
        .collect()
}

pub fn short(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_owned()
    } else {
        s.chars().take(n).collect::<String>() + "..."
    }
}

fn number_after(line: &str, key: &str) -> Option<u64> {
    let rest = &line[line.find(key)? + key.len()..];
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn dims(tok: &str) -> Option<(u64, u64)> {
    let (w, h) = tok.split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?))
}

/// Field `i` of a `NaN / Inf / neg` cell (`3 / 0 / -`); 0 when absent.
fn nan_inf(cell: Option<&str>, i: usize) -> u64 {
    cell.and_then(|c| c.split('/').nth(i)).and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// `(frame, rows)` of a `passes.md`.
pub fn passes_md(text: &str) -> (Option<u64>, Vec<Row>) {
    let frame = text.lines().next().and_then(|l| number_after(l, "(frame "));
    let rows = text
        .lines()
        .filter(|l| l.starts_with("| #"))
        .filter_map(|l| {
            let c: Vec<&str> = l.split('|').map(str::trim).collect();
            let (w, h) = dims(c.get(3)?)?;
            Some(Row {
                idx: c.get(1)?.trim_start_matches('#').parse().ok()?,
                addr: c.get(2)?.trim_matches('`').to_owned(),
                w,
                h,
                format: c.get(4)?.trim_matches('`').to_owned(),
                shaders: (*c.get(5)?).to_owned(),
                nonzero: c.get(6)?.trim_end_matches('%').parse().ok()?,
                nan: nan_inf(c.get(8).copied(), 0),
                inf: nan_inf(c.get(8).copied(), 1),
                png: c.get(9).map_or_else(String::new, |p| p.trim_matches('`').to_owned()),
                channels: crate::pass_channels::Channels::parse_cells(&c).map(|(ch, _)| ch),
            })
        })
        .collect();
    (frame, rows)
}

/// `stage:HASH(NAME)` triples in a line.
pub fn stage_hashes(line: &str) -> Vec<(String, String, String)> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 18 < b.len() {
        if b[i] == b':' && b[i + 17] == b'(' && b[i + 1..i + 17].iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
            let start = line[..i].rfind(|c: char| !c.is_ascii_alphabetic()).map_or(0, |p| p + 1);
            let end = line[i + 18..].find(')').map_or(line.len(), |p| i + 18 + p);
            out.push((line[start..i].to_owned(), line[i + 1..i + 17].to_owned(), line[i + 18..end].to_owned()));
            i = end;
        }
        i += 1;
    }
    out
}

/// Hash -> name for every `stage:HASH(NAME)` in `text`.
pub fn names_in(text: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for l in text.lines().filter(|l| l.contains('(')) {
        for (_, h, n) in stage_hashes(l) {
            m.entry(h).or_insert(n);
        }
    }
    m
}

/// Adds the shader-names table beside the shader cache, when there is one.
pub fn load_names_file(into: &mut HashMap<String, String>) {
    let Some(dir) = victory_core::Config::load().ok().map(|c| c.cache_dir) else { return };
    let Ok(text) = std::fs::read_to_string(dir.join("shader-names").join("shaders.names")) else { return };
    for l in text.lines() {
        if let Some((h, n)) = l.split_once(' ')
            && h.len() == 16
        {
            into.entry(h.to_ascii_lowercase()).or_insert_with(|| n.to_owned());
        }
    }
}

/// A shader's family: the part before `:` (`meshlet_culling:CS_x`), else the name.
/// The `_<8 hex>_Wrapped` / `_Wrapped` variant suffix a permutation carries is dropped.
pub fn family_of(name: &str) -> String {
    let base = name.split_once(':').map_or(name, |(f, _)| f);
    let base = base.strip_suffix("_Wrapped").unwrap_or(base);
    match base.rsplit_once('_') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_hexdigit()) => head.to_owned(),
        _ => base.to_owned(),
    }
}

pub fn frame_dump(text: &str) -> Dump {
    let mut d = Dump::default();
    let mut in_dispatch = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("pass #") {
            in_dispatch = false;
            let mut p = DumpPass { idx: rest.split(':').next().and_then(|n| n.parse().ok()).unwrap_or(0), ..DumpPass::default() };
            let mut it = line.split_whitespace();
            while let Some(tok) = it.next() {
                if let Some(t) = tok.strip_prefix("target=") {
                    p.target = (t != "unknown").then(|| t.to_owned());
                    if let Some((w, h)) = it.next().and_then(dims) {
                        (p.w, p.h) = (w, h);
                    }
                } else if let Some(c) = tok.strip_prefix("depth_cmp=") {
                    p.depth_cmp = c.to_owned();
                } else if let Some(t) = tok.strip_prefix("depth_test=Some(") {
                    p.depth_test = Some(t.starts_with("true"));
                }
            }
            p.draws = line.rfind("draws=").and_then(|i| number_after(&line[i..], "draws=")).unwrap_or(0);
            p.presented = line.ends_with("[PRESENTED]");
            d.passes.push(p);
        } else if line.starts_with("frame=") {
            d.frame = number_after(line, "frame=");
        } else if line.starts_with("dispatch order") {
            in_dispatch = true;
        } else if in_dispatch {
            if line.trim_start().starts_with('#') && line.contains(" pipe:0x0") {
                d.null_dispatches += 1;
            }
        } else if let Some(p) = d.passes.last_mut() {
            if let Some(a) = line.trim_start().strip_prefix("[INDIRECT AUDIT] ") {
                if let Some(a) = audit(a) {
                    p.audits.push(a);
                }
            } else if let Some((n, _)) = line.trim_start().split_once("x ").filter(|(n, _)| n.parse::<u64>().is_ok()) {
                let hs = stage_hashes(line);
                p.names.extend(hs.iter().map(|(s, h, _)| (s.clone(), h.clone())));
                p.draw_lines.push(DrawLine { count: n.parse().unwrap_or(1), hashes: hs.into_iter().map(|(_, h, _)| h).collect() });
            }
        }
    }
    d
}

fn audit(a: &str) -> Option<Audit> {
    let kind = a.split_whitespace().next()?.to_owned();
    let (nz, rest) = a.split_once("nonzero=")?.1.split_once('/')?;
    let total = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    let producer = a.split_once("producer=").map(|x| x.1.trim()).unwrap_or("none");
    Some(Audit {
        kind,
        nonzero: nz.parse().ok()?,
        total: total.parse().ok()?,
        compiled: !producer.contains("pipe:0x0") && producer.ends_with("compiled"),
        producer: producer.trim_end_matches("compiled").trim().to_owned(),
    })
}

/// The dump pass a `passes.md` row came from: same size, most shader hashes
/// in common (targets move between frames, shaders do not).
pub fn match_pass<'a>(row: &Row, passes: &'a [DumpPass]) -> Option<&'a DumpPass> {
    let want: HashSet<String> = stage_hashes(&row.shaders).into_iter().map(|(_, h, _)| h).collect();
    if want.is_empty() {
        return None;
    }
    passes
        .iter()
        .filter(|p| (p.w, p.h) == (row.w, row.h))
        .map(|p| (p.hashes().iter().filter(|h| want.contains(**h)).count(), p))
        .filter(|(n, _)| *n > 0)
        .max_by_key(|(n, p)| (*n, p.draws))
        .map(|(_, p)| p)
}

/// One distinct bind of no pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Unbound {
    /// `pending`, `refused` or `other`.
    pub code: String,
    /// Milliseconds since its last null bind (`None` in the old format).
    pub age_ms: Option<u64>,
    pub count: u64,
    pub stages: Vec<(String, String)>,
}

impl Unbound {
    pub fn has_hash(&self, h: &str) -> bool {
        self.stages.iter().any(|(_, x)| x == h)
    }

    /// The family of its first named stage (pixel preferred), else the hash.
    pub fn family(&self, names: &HashMap<String, String>) -> String {
        let pick = self.stages.iter().find(|(s, _)| s == "pixel").or(self.stages.first());
        pick.map_or_else(|| "?".to_owned(), |(s, h)| names.get(h).map_or_else(|| format!("{s}:{h}"), |n| family_of(n)))
    }
}

/// The last `unbound-top|` batch; without one, the first-seen lines
/// (`a title pipeline binds as no pipeline ... why=".." stages=[pixel H, ..]`).
pub fn unbound_in(log: &str) -> Vec<Unbound> {
    let mut batch: Vec<Unbound> = Vec::new();
    let mut seen_batch = false;
    for l in log.lines() {
        if l.contains("unbound-top-batch|") {
            batch.clear();
            seen_batch = true;
        } else if let Some(at) = l.find("unbound-top|") {
            let f: Vec<&str> = l[at + 12..].split(|c: char| c.is_whitespace() || c == '\u{1b}').next().unwrap_or("").split('|').collect();
            if let [code, age, count, stages] = f[..] {
                batch.push(Unbound {
                    code: code.to_owned(),
                    age_ms: age.parse().ok(),
                    count: count.parse().unwrap_or(1),
                    stages: stages.split(',').filter_map(|t| t.split_once(':')).map(|(s, h)| (s.to_owned(), h.to_owned())).collect(),
                });
            }
        }
    }
    if seen_batch {
        return batch;
    }
    log.lines()
        .filter(|l| l.contains("a title pipeline binds as no pipeline"))
        .filter_map(|l| {
            let why = l.split_once("why=\"")?.1.split_once('"')?.0;
            let stages = l.split_once("stages=[")?.1.split_once(']')?.0;
            let code = if why.contains("refused") {
                "refused"
            } else if why.contains("being made") || why.contains("not started") {
                "pending"
            } else {
                "other"
            };
            Some(Unbound {
                code: code.to_owned(),
                age_ms: None,
                count: 1,
                stages: stages.split(", ").filter_map(|t| t.split_once(' ')).map(|(s, h)| (s.to_owned(), h.to_owned())).collect(),
            })
        })
        .collect()
}

fn after_last(log: &str, key: &str) -> Option<String> {
    let l = log.lines().rev().find(|l| l.contains(key))?;
    Some(l[l.find(key)? + key.len()..].trim().to_owned())
}

/// `frame=7706 queued=0 pending_binds=6044 fast=0 ...` of the last depth line.
pub fn queue_line(log: &str) -> Option<String> {
    after_last(log, "compile queue depth")
}

/// `total=4096 distinct=630 by_reason={...}` of the last null-bind total.
pub fn null_total_line(log: &str) -> Option<String> {
    after_last(log, "binds of no pipeline so far")
}
