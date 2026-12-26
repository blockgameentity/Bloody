//! `perf pmc`: what the CPU does inside our record hooks (`VICTORY_HOOK_PMC`, `victory_core::hook_pmc`), a line a span.
//!
//! The run writes sums over its samples (`hook_pmc.<span>.<event>`); the difference between the first and the last
//! snapshot of the steady window, over the samples taken between them, is one call. Means, so a rare long stop (a
//! thread taken off the CPU) shows in `wall` and `off`, not in the cycle figures. All recording threads count, on the
//! critical path or not.

use std::collections::BTreeMap;

type Fields = BTreeMap<String, f64>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pmc {
    /// `every`, `threads`, `events`, ... as they stood at the end.
    pub run: Fields,
    /// By span, in the order of [`victory_core::hook_pmc::SPANS`]: what the window added.
    pub spans: Vec<(String, Fields)>,
}

/// The value of `hook_pmc.<rest>`, split into span and event; a figure of the run has no span.
fn split(key: &str) -> Option<(&str, &str)> {
    let rest = key.strip_prefix("hook_pmc.")?;
    Some(rest.rsplit_once('.').unwrap_or(("", rest)))
}

/// `None` when the run had no `VICTORY_HOOK_PMC`.
pub fn compute(first: &[(String, u64)], last: &[(String, u64)]) -> Option<Pmc> {
    let before: BTreeMap<&str, u64> = first.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mut by: BTreeMap<&str, Fields> = BTreeMap::new();
    for (k, v) in last {
        let Some((span, event)) = split(k) else { continue };
        let was = if span.is_empty() { 0 } else { before.get(k.as_str()).copied().unwrap_or(0) };
        by.entry(span).or_default().insert(event.to_owned(), v.saturating_sub(was) as f64);
    }
    let run = by.remove("")?;
    let spans = victory_core::hook_pmc::SPANS.iter().filter_map(|s| Some(((*s).to_owned(), by.remove(s)?))).collect();
    Some(Pmc { run, spans })
}

fn ratio(f: &Fields, over: &str, under: &str) -> Option<f64> {
    let (a, b) = (f.get(over)?, f.get(under)?);
    (*b > 0.0).then(|| a / b)
}

fn show(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "?".to_owned(), |v| format!("{v:.digits$}"))
}

fn pct(v: Option<f64>) -> String {
    v.map_or_else(|| "?".to_owned(), |v| format!("{:.0}%", 100.0 * v))
}

fn line(name: &str, f: &Fields) -> String {
    let get = |k: &str| f.get(k).copied().unwrap_or(0.0);
    let samples = get("samples");
    let waited = f.get("waited").map_or_else(String::new, |w| format!(", {w:.0} ended in a wait"));
    let head = format!("perf pmc      {name:<22} {samples:.0} samples ({:.0} lost{waited})", get("lost"));
    if samples < 1.0 {
        return head;
    }
    let per = |k: &str| f.get(k).map(|v| v / samples);
    // A cycle beside a running sibling counts half in `core_cycles`.
    let sibling = ratio(f, "core_cycles", "cycles").map(|r| (2.0 * (1.0 - r)).clamp(0.0, 1.0));
    let off = ratio(f, "on_cpu_ns", "wall_ns").map(|r| (1.0 - r).clamp(0.0, 1.0));
    let kernel = ratio(f, "user_ns", "on_cpu_ns").map(|r| (1.0 - r).clamp(0.0, 1.0));
    let of_cycles = |k: &str| pct(ratio(f, k, "cycles"));
    format!(
        "{head} | wall {} ns, on CPU {} ({} off the CPU, {} of the rest in the kernel) | {} GHz, SMT sibling busy {} | {} instr, IPC {} | a call: L2 miss {}, L3 miss (DRAM) {}, TLB walks {} | of cycles: walks {}, stalled on loads {}, front end starved {}",
        show(per("wall_ns"), 0),
        show(per("on_cpu_ns"), 0),
        pct(off),
        pct(kernel),
        show(ratio(f, "cycles", "user_ns"), 2),
        pct(sibling),
        show(per("instructions"), 0),
        show(ratio(f, "instructions", "cycles"), 2),
        show(per("l2_miss"), 2),
        show(per("l3_miss"), 2),
        show(per("walks"), 2),
        of_cycles("walk_cycles"),
        of_cycles("load_stall_cycles"),
        of_cycles("fetch_starved_cycles"),
    )
}

impl Pmc {
    pub fn lines(&self) -> Vec<String> {
        let get = |k: &str| self.run.get(k).copied().unwrap_or(0.0);
        let how = if get("rdpmc") > 0.0 { "rdpmc" } else { "read()" };
        let mut out = vec![format!(
            "perf pmc      1 span in {:.0} on {:.0} recording threads ({:.0} refused), {:.0} events in one group by {how}, {:.0} ns a reading taken off; P cores only (a sample on an E core is lost)",
            get("every"),
            get("threads"),
            get("refused_threads"),
            get("events"),
            get("read_cost_ns"),
        )];
        if get("events") > 0.0 {
            out.extend(self.spans.iter().map(|(n, f)| line(n, f)));
        } else {
            out.push("perf pmc      no thread got counters: see `hook pmc` in the log".to_owned());
        }
        out
    }

    pub fn json(&self) -> String {
        let obj = |f: &Fields| f.iter().map(|(k, v)| format!("\"{k}\":{v:.0}")).collect::<Vec<_>>().join(",");
        let spans: Vec<String> = self.spans.iter().map(|(n, f)| format!("\"{n}\":{{{}}}", obj(f))).collect();
        format!("{{\"run\":{{{}}},\"spans\":{{{}}}}}", obj(&self.run), spans.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(v: &[(&str, u64)]) -> Vec<(String, u64)> {
        v.iter().map(|(k, n)| (format!("hook_pmc.{k}"), *n)).collect()
    }

    #[test]
    fn a_span_is_the_window_over_its_samples() {
        let run = [("every", 64), ("threads", 5), ("events", 10), ("rdpmc", 1), ("read_cost_ns", 90)];
        let mut first = kv(&run);
        first.extend(kv(&[("set_pipeline.key.samples", 10), ("set_pipeline.key.wall_ns", 99_000), ("set_pipeline.key.cycles", 7)]));
        let mut last = kv(&run);
        last.extend(kv(&[
            ("set_pipeline.key.samples", 110), ("set_pipeline.key.lost", 3), ("set_pipeline.key.wall_ns", 199_000),
            ("set_pipeline.key.on_cpu_ns", 80_000), ("set_pipeline.key.user_ns", 60_000), ("set_pipeline.key.cycles", 300_007),
            ("set_pipeline.key.core_cycles", 225_000), ("set_pipeline.key.instructions", 150_000), ("set_pipeline.key.l2_miss", 420),
            ("set_pipeline.key.l3_miss", 150), ("set_pipeline.key.walks", 250), ("set_pipeline.key.walk_cycles", 60_000),
            ("title.samples", 0), ("title.waited", 4),
        ]));
        last.push(("t.submit.all.count".to_owned(), 9));
        let p = compute(&first, &last).unwrap();
        let l = p.lines();
        assert_eq!(l.len(), 3, "{l:?}");
        assert!(l[0].contains("1 span in 64 on 5 recording threads") && l[0].contains("by rdpmc, 90 ns"), "{}", l[0]);
        for want in [
            "set_pipeline.key", "100 samples (3 lost)", "wall 1000 ns, on CPU 800 (20% off the CPU, 25% of the rest in the kernel)",
            "5.00 GHz, SMT sibling busy 50%", "1500 instr, IPC 0.50", "L2 miss 4.20, L3 miss (DRAM) 1.50, TLB walks 2.50", "walks 20%, stalled on loads ?",
        ] {
            assert!(l[1].contains(want), "{want}: {}", l[1]);
        }
        assert!(l[2].ends_with("0 samples (0 lost, 4 ended in a wait)"), "{}", l[2]);
        let json: serde_json::Value = serde_json::from_str(&p.json()).unwrap();
        assert_eq!(json["spans"]["set_pipeline.key"]["l2_miss"], 420);
    }

    #[test]
    fn a_run_without_the_switch_has_no_lines() {
        assert_eq!(compute(&[], &[("t.submit.all.count".to_owned(), 9)]), None);
    }

    #[test]
    fn no_counters_is_said() {
        let l = compute(&[], &kv(&[("every", 64), ("events", 0), ("title.samples", 0)])).unwrap().lines();
        assert!(l[1].contains("no thread got counters"), "{l:?}");
    }
}
