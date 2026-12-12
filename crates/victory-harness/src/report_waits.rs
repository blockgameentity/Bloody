//! `waits`: which pipelines the run's frames waited on and for how long, for
//! any run (the bind->compile figure `--ab-live` gives per side, here from the
//! child's own records). Read from `victory_gpu::pipeline::waits`' log lines:
//!
//! - `pipeline-wait|<made|refused>|<waited ms>|<dropped binds>|<frames>|<name>|<token>`
//! - the last `pipeline-wait-open-batch|open=<n>|dropped=<sum>` and the
//!   `pipeline-wait-open|<age ms>|<dropped>|<frames>|<name>|<token>` lines after it.
//!
//! The waited-on set is also written as `waited-pipelines.txt` (tokens, most
//! dropped binds first) and merged into `<cache>/waited-pipelines.txt`, so the
//! next warm builds those first (`warm_auto::merged_tokens`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const FILE: &str = "waited-pipelines.txt";
/// Tokens kept in the persistent book.
const BOOK_CAP: usize = 4096;

/// One pipeline some frame waited for.
#[derive(Clone, Debug, PartialEq)]
pub struct Wait {
    pub ms: u64,
    pub dropped: u64,
    pub frames: u64,
    pub name: String,
    pub token: String,
    /// Still not made at the last open batch.
    pub open: bool,
    pub refused: bool,
}

impl Wait {
    pub fn compute(&self) -> bool {
        self.token.starts_with("hot-pipeline|c|")
    }

    /// The name without a trailing variant number (`CS_Gather_Classified_0` -> `CS_Gather_Classified`).
    pub fn family(&self) -> String {
        if self.name == "-" {
            return format!("unnamed {}", if self.compute() { "compute" } else { "graphics" });
        }
        let trimmed = self.name.trim_end_matches(|c: char| c.is_ascii_digit());
        match trimmed.strip_suffix('_') {
            Some(base) if trimmed.len() < self.name.len() => base.to_owned(),
            _ => self.name.clone(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Waits {
    pub waits: Vec<Wait>,
    /// `open=` / `dropped=` of the last open batch (the batch lists the top 40 only).
    pub open_total: u64,
    pub open_dropped: u64,
}

fn rest_after<'a>(line: &'a str, mark: &str) -> Option<&'a str> {
    let at = line.find(mark)? + mark.len();
    let rest = &line[at..];
    // A colour code ends the field (`\x1b[0m`), as in `hot_pipelines::token_of`.
    Some(rest.split('\u{1b}').next().unwrap_or("").trim_end())
}

fn kv(rest: &str, key: &str) -> Option<u64> {
    rest.split('|').find_map(|f| f.strip_prefix(key)?.parse().ok())
}

impl Waits {
    pub fn parse(log: &str) -> Option<Waits> {
        let mut done: Vec<Wait> = Vec::new();
        let mut open: Vec<Wait> = Vec::new();
        let (mut open_total, mut open_dropped, mut any) = (0, 0, false);
        for line in log.lines() {
            if let Some(rest) = rest_after(line, "pipeline-wait-open-batch|") {
                (open_total, open_dropped) = (kv(rest, "open=").unwrap_or(0), kv(rest, "dropped=").unwrap_or(0));
                open.clear();
                any = true;
            } else if let Some(rest) = rest_after(line, "pipeline-wait-open|") {
                let f: Vec<&str> = rest.splitn(5, '|').collect();
                if let [ms, dropped, frames, name, token] = f[..] {
                    let num = |s: &str| s.parse().unwrap_or(0);
                    open.push(Wait { ms: num(ms), dropped: num(dropped), frames: num(frames), name: name.into(), token: token.into(), open: true, refused: false });
                }
            } else if let Some(rest) = rest_after(line, "pipeline-wait|") {
                let f: Vec<&str> = rest.splitn(6, '|').collect();
                if let [what, ms, dropped, frames, name, token] = f[..] {
                    let num = |s: &str| s.parse().unwrap_or(0);
                    let refused = what == "refused";
                    done.push(Wait { ms: num(ms), dropped: num(dropped), frames: num(frames), name: name.into(), token: token.into(), open: false, refused });
                    any = true;
                }
            }
        }
        // A pipeline made after the last batch is not open any more.
        let made: HashSet<&str> = done.iter().map(|w| w.token.as_str()).collect();
        open.retain(|w| !made.contains(w.token.as_str()));
        done.extend(open);
        any.then_some(Waits { waits: done, open_total, open_dropped })
    }

    pub fn load(log: &Path) -> Option<Waits> {
        Waits::parse(&std::fs::read_to_string(log).ok()?)
    }

    fn pct(sorted: &[u64], p: f64) -> Option<u64> {
        (!sorted.is_empty()).then(|| sorted[(((sorted.len() - 1) as f64) * p).round() as usize])
    }

    fn made_ms(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.waits.iter().filter(|w| !w.open).map(|w| w.ms).collect();
        v.sort_unstable();
        v
    }

    /// Families by dropped binds: `(family, pipelines, dropped, p50 ms, p99 ms, open)`.
    pub fn families(&self) -> Vec<(String, usize, u64, u64, u64, usize)> {
        let mut by: HashMap<String, Vec<&Wait>> = HashMap::new();
        for w in &self.waits {
            by.entry(w.family()).or_default().push(w);
        }
        let mut out: Vec<_> = by
            .into_iter()
            .map(|(fam, ws)| {
                let mut ms: Vec<u64> = ws.iter().map(|w| w.ms).collect();
                ms.sort_unstable();
                let dropped: u64 = ws.iter().map(|w| w.dropped).sum();
                let open = ws.iter().filter(|w| w.open).count();
                (fam, ws.len(), dropped, Self::pct(&ms, 0.5).unwrap_or(0), Self::pct(&ms, 0.99).unwrap_or(0), open)
            })
            .collect();
        out.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
        out
    }

    pub fn lines(&self) -> Vec<String> {
        let s = |ms: Option<u64>| ms.map_or("?".to_owned(), |v| format!("{:.2}", v as f64 / 1e3));
        let made = self.made_ms();
        let (c, g) = self.waits.iter().fold((0, 0), |(c, g), w| if w.compute() { (c + 1, g) } else { (c, g + 1) });
        let dropped: u64 = self.waits.iter().filter(|w| !w.open).map(|w| w.dropped).sum();
        let oldest = self.waits.iter().filter(|w| w.open).map(|w| w.ms).max();
        let refused = self.waits.iter().filter(|w| w.refused).count();
        let mut lines = vec![format!(
            "waits         {} pipelines a frame waited on ({c} compute, {g} graphics): {} made after a wait, {dropped} binds dropped meanwhile, bind->made p50 {} s p99 {} s max {} s{}; open at the end: {} ({} binds dropped{})",
            self.waits.len(),
            made.len(),
            s(Self::pct(&made, 0.5)),
            s(Self::pct(&made, 0.99)),
            s(made.last().copied()),
            if refused > 0 { format!(", {refused} refused") } else { String::new() },
            self.open_total,
            self.open_dropped,
            oldest.map_or(String::new(), |ms| format!(", oldest {:.0} s", ms as f64 / 1e3)),
        )];
        for (fam, n, dropped, p50, p99, open) in self.families().into_iter().take(10) {
            lines.push(format!(
                "waits family  {fam:<40} {n:>4} pipelines {dropped:>7} dropped  p50 {:>7.2} s  p99 {:>7.2} s{}",
                p50 as f64 / 1e3,
                p99 as f64 / 1e3,
                if open > 0 { format!("  ({open} still open)") } else { String::new() }
            ));
        }
        let mut open: Vec<&Wait> = self.waits.iter().filter(|w| w.open).collect();
        open.sort_by(|a, b| b.dropped.cmp(&a.dropped));
        for w in open.into_iter().take(5) {
            lines.push(format!("waits open    {:>7.1} s {:>7} dropped  {} {}", w.ms as f64 / 1e3, w.dropped, w.name, short(&w.token)));
        }
        lines
    }

    pub fn json(&self) -> String {
        let made = self.made_ms();
        let n = |v: Option<u64>| v.map_or("null".to_owned(), |v| format!("{:.3}", v as f64 / 1e3));
        let fams: Vec<String> = self
            .families()
            .into_iter()
            .take(20)
            .map(|(f, k, d, p50, p99, o)| {
                format!("{{\"family\":{:?},\"pipelines\":{k},\"dropped\":{d},\"p50_s\":{:.3},\"p99_s\":{:.3},\"open\":{o}}}", f, p50 as f64 / 1e3, p99 as f64 / 1e3)
            })
            .collect();
        format!(
            "{{\"waited\":{},\"made_after_wait\":{},\"p50_s\":{},\"p99_s\":{},\"max_s\":{},\"open\":{},\"open_dropped\":{},\"families\":[{}]}}",
            self.waits.len(),
            made.len(),
            n(Self::pct(&made, 0.5)),
            n(Self::pct(&made, 0.99)),
            n(made.last().copied()),
            self.open_total,
            self.open_dropped,
            fams.join(",")
        )
    }

    /// Tokens, most dropped binds first (then longest wait).
    pub fn ordered_tokens(&self) -> Vec<String> {
        let mut v: Vec<&Wait> = self.waits.iter().filter(|w| !w.refused).collect();
        v.sort_by(|a, b| b.dropped.cmp(&a.dropped).then(b.ms.cmp(&a.ms)).then(a.token.cmp(&b.token)));
        let mut seen = HashSet::new();
        v.into_iter().filter(|w| seen.insert(w.token.clone())).map(|w| w.token.clone()).collect()
    }
}

/// `c:<hash>` / `g:<stage:hash,...>` for a report line.
fn short(token: &str) -> String {
    match token.strip_prefix("hot-pipeline|c|") {
        Some(h) => format!("compute:{h}"),
        None => token.rsplit('|').next().unwrap_or(token).to_owned(),
    }
}

/// This run's tokens first, then the book's; duplicates dropped, capped.
pub fn merge(run: &[String], book_text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    run.iter()
        .cloned()
        .chain(crate::hot_pipelines::extract_from_reader(std::io::Cursor::new(book_text.as_bytes())))
        .filter(|t| seen.insert(t.clone()))
        .take(BOOK_CAP)
        .collect()
}

/// Writes `<out>/waited-pipelines.txt` and merges it into `book` (when given).
pub fn persist(waits: &Waits, out: &Path, book: Option<&Path>) -> std::io::Result<usize> {
    let tokens = waits.ordered_tokens();
    if tokens.is_empty() {
        return Ok(0);
    }
    std::fs::write(out.join(FILE), tokens.join("\n") + "\n")?;
    if let Some(book) = book {
        let merged = merge(&tokens, &std::fs::read_to_string(book).unwrap_or_default());
        if let Some(dir) = book.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = book.with_extension(format!("{}.new", std::process::id()));
        std::fs::write(&tmp, merged.join("\n") + "\n")?;
        std::fs::rename(&tmp, book)?;
    }
    Ok(tokens.len())
}

/// `tokens` with the waited-on ones (in `waited` order) moved to the front;
/// waited tokens not among `tokens` are added there too (a pipeline the frames
/// waited on is one to build).
pub fn waited_first(tokens: Vec<String>, waited: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    waited.iter().cloned().chain(tokens).filter(|t| seen.insert(t.clone())).collect()
}

/// [`waited_first`] with the shared book (`VICTORY_WAITED_FIRST=0`: unchanged).
pub fn waited_first_from_book(tokens: Vec<String>) -> Vec<String> {
    if std::env::var_os("VICTORY_WAITED_FIRST").is_some_and(|v| v == "0") {
        return tokens;
    }
    let book = book_path().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let waited = crate::hot_pipelines::extract_from_reader(std::io::Cursor::new(book.as_bytes()));
    waited_first(tokens, &waited)
}

/// The shared book, `<cache>/waited-pipelines.txt`.
pub fn book_path() -> Option<std::path::PathBuf> {
    victory_core::Config::load().ok().map(|c| c.cache_dir.join(FILE))
}

#[cfg(test)]
#[path = "report_waits_tests.rs"]
mod tests;
