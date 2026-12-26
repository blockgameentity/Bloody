//! `blocker`: why the world frame is black, from what a run already wrote.
//!
//! Inputs: `passes.md` (per offscreen target: size, format, shaders, non-zero
//! %), `frame-dump.txt` (every pass, its draws, `[INDIRECT AUDIT]` lines, the
//! `[PRESENTED]` pass) and `run-*.log` (`unbound-top|` batches from
//! `victory_gpu::pipeline::unbound`, or its first-seen "binds as no pipeline"
//! lines, and the compile-queue depth line).
//!
//! The walk: take the frame-sized (>= ~1.4 MP) targets of `passes.md` with the
//! presented target's aspect (when the dump names none, that of `VICTORY_OUTPUT`,
//! else 16:9) in pass order -- the G-buffer, lighting, composite, post chain -- as the chain that
//! feeds the presented image, find the first one that is ~0% non-zero after
//! content existed upstream (or the first at all when nothing ever drew), and
//! say why from that pass's draws in the dump.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::blocker_parse::{self as parse, Audit, DumpPass, Row, Unbound};

/// A target at or under this share of non-zero pixels counts as empty.
const EMPTY_PCT: f64 = 0.05;
/// "Frame sized": 2560x1440 is 3.7 MP; anything above this is on the chain.
const CHAIN_MIN_PIXELS: u64 = 1_400_000;
/// The title's own output, whose aspect is assumed when nothing names another.
const STOCK_OUTPUT: (u32, u32) = (3840, 2160);
/// Rows of each family table in the report.
const TOP_FAMILIES: usize = 15;

/// One link of the chain.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub row: Row,
    /// The dump pass that drew it, when the dump has one.
    pub draws: Option<u64>,
}

/// Why the first empty pass is empty.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Why {
    pub reasons: Vec<String>,
}

/// A family of shaders and what became of their binds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Family {
    pub name: String,
    pub pending: u64,
    pub refused: u64,
    pub other: u64,
    pub pipelines: u64,
    /// Pipelines whose last null bind was recent (still waiting at the end).
    pub live: u64,
}

impl Family {
    pub fn total(&self) -> u64 {
        self.pending + self.refused + self.other
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Blocker {
    pub dump_frame: Option<u64>,
    pub passes_frame: Option<u64>,
    pub presented: Option<String>,
    /// The output size whose aspect chose the chain, when no presented target is known.
    pub assumed: Option<(u64, u64)>,
    pub chain: Vec<Link>,
    /// Index into `chain` of the first empty link.
    pub first_empty: Option<usize>,
    pub why: Why,
    pub unbound_dispatches: u64,
    pub queue: Option<String>,
    pub null_total: Option<String>,
    pub families: Vec<Family>,
    /// Set when there was nothing to analyse.
    pub note: Option<String>,
}

impl Blocker {
    /// Reads `passes.md`, `frame-dump.txt` and the log in `out`.
    pub fn load(out: &Path, log: Option<&Path>) -> Self {
        let md = std::fs::read_to_string(out.join("passes.md")).ok();
        let dump = std::fs::read_to_string(out.join("frame-dump.txt")).ok();
        let log_text = log.and_then(|p| std::fs::read_to_string(p).ok());
        let mut names = parse::names_in(dump.as_deref().unwrap_or(""));
        parse::load_names_file(&mut names);
        Self::build(md.as_deref(), dump.as_deref(), log_text.as_deref(), &names, victory_core::output::asked())
    }

    /// `output` is the size `VICTORY_OUTPUT` asks for, if it is on.
    pub fn build(
        md: Option<&str>,
        dump: Option<&str>,
        log: Option<&str>,
        names: &HashMap<String, String>,
        output: Option<(u32, u32)>,
    ) -> Self {
        let mut b = Self::default();
        let (passes_frame, rows) = md.map(parse::passes_md).unwrap_or_default();
        b.passes_frame = passes_frame;
        let parsed = dump.map(parse::frame_dump);
        let (passes, unbound_dispatches) = parsed.as_ref().map_or((Vec::new(), 0), |p| (p.passes.clone(), p.null_dispatches));
        b.dump_frame = parsed.as_ref().and_then(|p| p.frame);
        b.unbound_dispatches = unbound_dispatches;
        let unbound = log.map(parse::unbound_in).unwrap_or_default();
        b.queue = log.and_then(parse::queue_line);
        b.null_total = log.and_then(parse::null_total_line);
        b.families = families(&unbound, names);
        let present = passes.iter().rev().find(|p| p.presented);
        b.presented = present.map(|p| {
            format!(
                "pass #{} {}x{} {}",
                p.idx,
                p.w,
                p.h,
                p.draw_names(names).first().cloned().unwrap_or_else(|| "?".into())
            )
        });
        if rows.is_empty() {
            b.note = Some(if md.is_none() {
                "no passes.md (run with VICTORY_PASS_TARGETS=1 and --frame-dump)".to_owned()
            } else {
                "passes.md has no rows".to_owned()
            });
            return b;
        }
        let shown = present.map(|p| (p.w, p.h)).filter(|&(w, h)| w > 0 && h > 0);
        let shown = shown.unwrap_or_else(|| {
            let (w, h) = output.unwrap_or(STOCK_OUTPUT);
            *b.assumed.insert((u64::from(w), u64::from(h)))
        });
        let mut chain: Vec<Link> = rows
            .into_iter()
            .filter(|r| on_chain((r.w, r.h), shown))
            .map(|row| {
                let draws = parse::match_pass(&row, &passes).map(|p| p.draws);
                Link { row, draws }
            })
            .collect();
        chain.sort_by_key(|l| l.row.idx);
        b.first_empty = first_empty(&chain);
        if let Some(i) = b.first_empty {
            let upstream = chain[..i].last().map(|l| &l.row);
            let dump_pass = parse::match_pass(&chain[i].row, &passes);
            b.why = explain(&chain[i], dump_pass, upstream, &unbound, names, parsed.is_some());
        }
        b.chain = chain;
        b
    }

    pub fn lines(&self) -> Vec<String> {
        let at = |f: Option<u64>| f.map_or_else(|| "?".to_owned(), |f| f.to_string());
        let mut out = vec![format!(
            "blocker       (passes.md frame {}, frame-dump frame {}; presented {})",
            at(self.passes_frame),
            at(self.dump_frame),
            self.presented.as_deref().unwrap_or("unknown")
        )];
        if let Some((w, h)) = self.assumed {
            out.push(format!("  presented size not known: only targets with the aspect of {w}x{h} are listed"));
        }
        if let Some(note) = &self.note {
            out.push(format!("  {note}"));
        }
        for (i, l) in self.chain.iter().enumerate() {
            out.push(format!(
                "  {} #{:<4} {:>9} {:<18} {:>6.2}%  {:<9}  {}",
                if self.first_empty == Some(i) { ">>" } else { "  " },
                l.row.idx,
                format!("{}x{}", l.row.w, l.row.h),
                l.row.format,
                l.row.nonzero,
                l.draws.map_or_else(|| "draws ?".to_owned(), |d| format!("{d} draws")),
                parse::short(&l.row.shaders, 110),
            ));
        }
        if let Some(i) = self.first_empty {
            out.push(format!("  first empty: #{} -- {}", self.chain[i].row.idx, self.why.reasons.join("; ")));
        } else if !self.chain.is_empty() {
            out.push("  no frame-sized target is empty".to_owned());
        }
        if self.unbound_dispatches > 0 {
            out.push(format!("  {} dispatches of the dumped frame are pipe:0x0 (no host pipeline)", self.unbound_dispatches));
        }
        out.extend(self.queue_lines());
        out
    }

    /// The end-of-run compile queue and family tables.
    pub fn queue_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        out.push(format!("  compile queue at the end: {}", self.queue.as_deref().unwrap_or("not logged")));
        if let Some(t) = &self.null_total {
            out.push(format!("  null binds: {t}"));
        }
        let mut live: Vec<&Family> = self.families.iter().filter(|f| f.live > 0).collect();
        live.sort_by_key(|f| std::cmp::Reverse((f.live, f.pending)));
        if !live.is_empty() {
            out.push(format!("  top {} families still pending (pipelines bound as null in the last 10 s):", TOP_FAMILIES.min(live.len())));
            for f in live.iter().take(TOP_FAMILIES) {
                out.push(format!("    {:<44} {:>4} pipelines pending, {} null binds", f.name, f.live, f.pending));
            }
        }
        let mut all: Vec<&Family> = self.families.iter().collect();
        all.sort_by_key(|f| std::cmp::Reverse(f.total()));
        if !all.is_empty() {
            out.push(format!("  null binds by family (top {}):", TOP_FAMILIES.min(all.len())));
            for f in all.iter().take(TOP_FAMILIES) {
                out.push(format!(
                    "    {:<44} {:>7} (pending {}, refused {}, other {}; {} pipelines)",
                    f.name, f.total(), f.pending, f.refused, f.other, f.pipelines
                ));
            }
        }
        out
    }

    pub fn json(&self) -> String {
        let q = |s: &str| format!("\"{}\"", parse::esc(s));
        let opt = |s: &Option<String>| s.as_deref().map_or_else(|| "null".to_owned(), q);
        let num = |n: Option<u64>| n.map_or_else(|| "null".to_owned(), |n| n.to_string());
        let chain: Vec<String> = self
            .chain
            .iter()
            .map(|l| {
                format!(
                    "{{\"pass\":{},\"size\":\"{}x{}\",\"format\":{},\"nonzero_pct\":{},\"draws\":{},\"shaders\":{}}}",
                    l.row.idx, l.row.w, l.row.h, q(&l.row.format), l.row.nonzero, num(l.draws), q(&l.row.shaders)
                )
            })
            .collect();
        let fam: Vec<String> = self
            .families
            .iter()
            .map(|f| {
                format!(
                    "{{\"family\":{},\"pending\":{},\"refused\":{},\"other\":{},\"pipelines\":{},\"live\":{}}}",
                    q(&f.name), f.pending, f.refused, f.other, f.pipelines, f.live
                )
            })
            .collect();
        let why: Vec<String> = self.why.reasons.iter().map(|r| q(r)).collect();
        format!(
            "{{\"passes_frame\":{},\"dump_frame\":{},\"presented\":{},\"first_empty\":{},\"why\":[{}],\"chain\":[{}],\"unbound_dispatches\":{},\"queue\":{},\"null_total\":{},\"families\":[{}],\"note\":{}}}",
            num(self.passes_frame),
            num(self.dump_frame),
            opt(&self.presented),
            num(self.first_empty.map(|i| self.chain[i].row.idx as u64)),
            why.join(","),
            chain.join(","),
            self.unbound_dispatches,
            opt(&self.queue),
            opt(&self.null_total),
            fam.join(","),
            opt(&self.note),
        )
    }
}

/// Whether a target of `size` is on the chain that feeds a presented target of
/// `shown`: large enough, and within 3 % of its aspect.
fn on_chain((w, h): (u64, u64), (sw, sh): (u64, u64)) -> bool {
    w * h >= CHAIN_MIN_PIXELS && (w * sh).abs_diff(h * sw) * 33 <= h * sw
}

/// The first empty link after content existed upstream, else the first empty
/// one (nothing upstream ever drew).
fn first_empty(chain: &[Link]) -> Option<usize> {
    let mut content = false;
    let mut first_any = None;
    for (i, l) in chain.iter().enumerate() {
        if l.row.nonzero > EMPTY_PCT {
            content = true;
        } else {
            first_any.get_or_insert(i);
            if content {
                return Some(i);
            }
        }
    }
    first_any
}

/// Per family: binds by reason class, distinct pipelines and how many are
/// recent.
pub fn families(unbound: &[Unbound], names: &HashMap<String, String>) -> Vec<Family> {
    let mut by: BTreeMap<String, Family> = BTreeMap::new();
    for u in unbound {
        let name = u.family(names);
        let f = by.entry(name.clone()).or_insert_with(|| Family { name, ..Family::default() });
        match u.code.as_str() {
            "pending" => f.pending += u.count,
            "refused" => f.refused += u.count,
            _ => f.other += u.count,
        }
        f.pipelines += 1;
        if u.code == "pending" && u.age_ms.is_some_and(|a| a <= 10_000) {
            f.live += 1;
        }
    }
    by.into_values().collect()
}

fn explain(
    link: &Link,
    dump: Option<&DumpPass>,
    upstream: Option<&Row>,
    unbound: &[Unbound],
    names: &HashMap<String, String>,
    have_dump: bool,
) -> Why {
    let mut r = Vec::new();
    let Some(p) = dump else {
        r.push(if link.row.shaders == "-" {
            "written by compute only (no draw), check its producer dispatch".to_owned()
        } else if have_dump {
            "pass absent from frame-dump.txt (another frame was dumped)".to_owned()
        } else {
            "no frame-dump.txt (run with --frame-dump)".to_owned()
        });
        return Why { reasons: r };
    };
    if p.draws == 0 {
        r.push("0 draws were recorded in it".to_owned());
    }
    let (mut pending, mut refused, mut other) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for d in &p.draw_lines {
        let hit = unbound.iter().find(|u| d.hashes.iter().any(|h| u.has_hash(h)));
        if let Some(u) = hit {
            let fam = u.family(names);
            let m = match u.code.as_str() {
                "pending" => &mut pending,
                "refused" => &mut refused,
                _ => &mut other,
            };
            *m.entry(fam).or_insert(0u64) += d.count;
        }
    }
    for (label, m) in [("pending compile", &pending), ("refused by the translator or driver", &refused), ("no pipeline for another reason", &other)] {
        if !m.is_empty() {
            let n: u64 = m.values().sum();
            let fams: Vec<String> = m.iter().map(|(f, c)| format!("{f} x{c}")).collect();
            r.push(format!("{n} of {} draws dropped for no pipeline, {label}: {}", p.draws, fams.join(", ")));
        }
    }
    for a in p.audits.iter().filter(|a| a.zero()) {
        r.push(indirect_text(a));
    }
    if r.is_empty() {
        let mut t = format!("all {} draws have pipelines and args", p.draws);
        match upstream {
            Some(u) if u.nonzero > EMPTY_PCT => t += &format!(
                "; the previous target #{} {} is {:.2}% non-zero, so the loss is inside this pass (sampled image bound wrong or empty, write mask, viewport/scissor)",
                u.idx, u.format, u.nonzero
            ),
            Some(u) => t += &format!("; the previous target #{} is empty too", u.idx),
            None => {}
        }
        t += &match p.depth_test {
            Some(true) => format!("; depth test on ({})", p.depth_cmp),
            _ => "; depth test off".to_owned(),
        };
        t += "; suspect an empty sampled input, blend or the pixel shader's output";
        r.push(t);
    }
    Why { reasons: r }
}

fn indirect_text(a: &Audit) -> String {
    format!(
        "{}: indirect args {}/{} non-zero, producer {} ({})",
        a.kind,
        a.nonzero,
        a.total,
        a.producer,
        if a.compiled { "bound" } else { "NOT bound: pipe:0x0" }
    )
}

#[cfg(test)]
#[path = "blocker_tests.rs"]
mod tests;
