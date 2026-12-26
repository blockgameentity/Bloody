//! What a variant A/B comes to: GPU ms a frame over sums of many programs, per arm.
//!
//! A timestamp interval runs from one completion to the next, so among overlapping jobs the time moves between
//! neighbours and one program's row can read faster while its neighbour's reads slower. A cycle's sum over them
//! does not move with that. `ab total` sums every listed program, `ab family` those of one shader file, and
//! `ab total frame` is the graphics queue's busy time over whole frames, unlisted programs included.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::{Value, json};
use victory_core::ab::{Schedule, file::RunData, stats};

/// Families whose base and whose change are both under this many ms a frame are left out.
const FAMILY_FLOOR_MS: f64 = 0.1;
/// Programs named under the total.
const TOP_PROGRAMS: usize = 3;
/// Frames the two arms of a cycle may differ by: presents and the frame numbers of the arms are not in step.
const FRAME_SLACK: u64 = 1;
/// Cycles whose arms' interval counts differ by more than this share did not run the same work.
const COUNT_SLACK: f64 = 0.03;

#[derive(Clone, Debug)]
pub struct Total {
    /// `total`, `total frame`, `of which` (a program of the total) or `family`.
    pub scope: &'static str,
    /// The family or the program; empty for the totals.
    pub name: String,
    pub arm: usize,
    pub arm_env: String,
    /// Listed programs (or graphics pipelines) in the sum; 0 for the whole frame.
    pub programs: usize,
    pub stat: stats::Change,
}

/// The shader file of a program's name: `hash(file:entry)`. A graphics pipeline's stages without a file, and
/// programs without one, go by their entry names (`MS_X+PS_Y`), whatever pass they are drawn in.
fn family(name: &str) -> String {
    if let Some((_, inner)) = name.split_once('(') {
        let inner = inner.split(')').next().unwrap_or(inner);
        return inner.split(':').next().unwrap_or(inner).to_owned();
    }
    let stages = name.split(" [").next().unwrap_or(name);
    let mut parts: Vec<&str> = stages
        .split(" + ")
        .map(|s| s.split_once(' ').map_or(s, |(_, program)| program))
        .map(|p| p.split_once(':').map_or(p, |(file, _)| file))
        .collect();
    parts.dedup();
    if parts.iter().all(|p| p.is_empty() || *p == "?") { "?".to_owned() } else { parts.join("+") }
}

/// A program by its first digits and its entry point: `2b1c3480 CS_FormulaOperation`.
fn program(key: &str, name: &str) -> String {
    let entry = match name.split_once('(') {
        Some((_, inner)) => {
            let inner = inner.split(')').next().unwrap_or(inner);
            inner.rsplit(':').next().unwrap_or(inner)
        }
        None => name.split(" [").next().unwrap_or(name),
    };
    format!("{} {entry}", crate::inrun_report::short(key))
}

/// The largest changes first, either way.
fn by_change(rows: &mut [Total]) {
    rows.sort_by(|a, b| b.stat.change.abs().total_cmp(&a.stat.change.abs()));
}

/// Per cycle: base ms, arm ms, base intervals, arm intervals.
type Cycles = BTreeMap<u64, (f64, f64, u64, u64)>;

/// `(base, arm)` ms a frame of the cycles whose arms ran the same number of intervals.
fn per_frame(cycles: &Cycles, frames: f64) -> Vec<(f64, f64)> {
    cycles
        .values()
        .filter(|(_, _, a, b)| a.abs_diff(*b) as f64 <= COUNT_SLACK * (*a).max(*b) as f64)
        .map(|(a, b, _, _)| (a / frames, b / frames))
        .collect()
}

/// The totals of every arm: the whole frame, the listed programs and the three that changed most, then the families
/// by their change.
pub fn totals(d: &RunData, notes: &mut Vec<String>) -> Vec<Total> {
    let mut out = Vec::new();
    // Each arm runs two blocks a cycle.
    let frames = (Schedule::new(d.variants.len() + 1, d.variant_block).block * 2) as f64;
    let base: HashMap<(&str, u64), (f64, u64)> =
        d.samples.iter().filter(|((_, _, a), v)| *a == 0 && v.1 > 0).map(|((h, c, _), v)| ((h.as_str(), *c), *v)).collect();
    let families: HashMap<&str, String> = d.hashes.iter().map(|(h, n)| (h.as_str(), family(n))).collect();
    for (i, env) in d.variants.iter().enumerate() {
        let arm = i + 1;
        let row = |scope, name: &str, programs, stat| Total { scope, name: name.to_owned(), arm, arm_env: env.clone(), programs, stat };
        // Boot and menu hold none of the listed programs, and at 1,000 fps most of a run's cycles (w362: 1,377 of
        // 1,772, at 0.2 ms a frame): the mean over all of them says nothing about the world.
        let ran: BTreeSet<u64> =
            d.samples.iter().filter(|((h, c, a), v)| *a == arm && v.1 > 0 && base.contains_key(&(h.as_str(), *c))).map(|((_, c, _), _)| *c).collect();
        let mut without = 0;
        let whole: Vec<(f64, f64)> = d
            .frames
            .iter()
            .filter(|((_, a), _)| *a == arm)
            .filter_map(|((c, _), (ms, n))| {
                let (was, m) = d.frames.get(&(*c, 0))?;
                // The cycles the run began or ended in are not whole.
                if n.abs_diff(*m) > FRAME_SLACK || *n.min(m) == 0 {
                    return None;
                }
                without += usize::from(!ran.contains(c));
                ran.contains(c).then(|| (was / *m as f64, ms / *n as f64))
            })
            .collect();
        match stats::change(&whole) {
            Some(stat) => {
                out.push(row("total frame", "", 0, stat));
                if without > 0 {
                    notes.push(format!("v{arm}: `ab total frame` leaves out {without} cycles in which no listed program ran (boot, menu)"));
                }
            }
            None if without > 0 => notes.push(format!("v{arm}: no `ab total frame`: no listed program ran in both arms of a cycle")),
            None => notes.push(format!("v{arm}: no `ab total frame`: the run file has no whole-frame times of both arms")),
        }
        let mut all = Cycles::new();
        let mut by: BTreeMap<&str, (Cycles, BTreeSet<&str>)> = BTreeMap::new();
        let mut programs: BTreeMap<&str, Cycles> = BTreeMap::new();
        for ((h, c, _), (ms, n)) in d.samples.iter().filter(|((_, _, a), v)| *a == arm && v.1 > 0) {
            let Some((was, m)) = base.get(&(h.as_str(), *c)) else { continue };
            let family = by.entry(families.get(h.as_str()).map_or("?", String::as_str)).or_default();
            family.1.insert(h);
            for sums in [&mut all, &mut family.0, programs.entry(h).or_default()] {
                let s = sums.entry(*c).or_default();
                *s = (s.0 + was, s.1 + ms, s.2 + m, s.3 + n);
            }
        }
        if let Some(stat) = stats::change(&per_frame(&all, frames)) {
            out.push(row("total", "", programs.len(), stat));
            let mut top: Vec<Total> = programs
                .iter()
                .filter_map(|(h, cycles)| {
                    let name = program(h, d.hashes.get(*h).map_or("?", String::as_str));
                    Some(row("of which", &name, 0, stats::change(&per_frame(cycles, frames))?))
                })
                .filter(|t| t.stat.verdict != stats::Verdict::TooFewPairs)
                .collect();
            by_change(&mut top);
            top.truncate(TOP_PROGRAMS);
            out.append(&mut top);
        }
        let mut rows: Vec<Total> = by
            .iter()
            .filter_map(|(name, (cycles, of))| Some(row("family", name, of.len(), stats::change(&per_frame(cycles, frames))?)))
            .filter(|t| t.stat.base.max(t.stat.change.abs()) > FAMILY_FLOOR_MS)
            .collect();
        by_change(&mut rows);
        out.append(&mut rows);
    }
    out
}

impl Total {
    fn label(&self) -> String {
        if self.name.is_empty() { format!("v{}", self.arm) } else { format!("v{} {}", self.arm, self.name) }
    }

    pub fn line(&self) -> String {
        let s = &self.stat;
        let programs = if self.programs > 0 { format!(", {} programs", self.programs) } else { String::new() };
        format!(
            "{:<13} {}  {:.3} ms/frame  {:+.3} ms/frame [{:+.3}, {:+.3}]  {:+.1} %  {}  (cycles {}{programs})",
            format!("ab {}", self.scope),
            self.label(),
            s.base,
            s.change,
            s.low,
            s.high,
            100.0 * s.change / s.base,
            s.verdict.text(),
            s.pairs
        )
    }

    pub fn json(&self) -> Value {
        let s = &self.stat;
        let num = |v: f64| if v.is_finite() { json!(v) } else { Value::Null };
        json!({"scope": self.scope, "name": self.name, "arm": self.arm, "env": self.arm_env, "programs": self.programs,
            "unit": "ms/frame", "base": num(s.base), "change": num(s.change), "low": num(s.low), "high": num(s.high),
            "verdict": s.verdict.text(), "cycles": s.pairs})
    }

    /// Against the same line of an earlier report's `ab.totals`.
    pub fn vs_line(&self, prev: &[Value]) -> Option<String> {
        let p = prev.iter().find(|p| p["scope"] == self.scope && p["name"] == self.name.as_str() && p["env"] == self.arm_env.as_str())?;
        Some(format!(
            "delta ab      : {} {} [{}] {:+.3} ms/frame ({}) -> {:+.3} ({})",
            self.scope,
            self.name,
            self.arm_env,
            p["change"].as_f64()?,
            p["verdict"].as_str()?,
            self.stat.change,
            self.stat.verdict.text()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two kernels of one file whose time moves between them from arm to arm, and one of another file that the
    /// variant makes 0.5 ms a frame shorter. Blocks of 4 frames: 8 frames an arm a cycle.
    fn run() -> RunData {
        let mut d = RunData { variants: vec!["VICTORY_RESOLVE_BATCH=all".into()], variant_block: 4, ..Default::default() };
        for (h, n) in [("aa", "aa(sky:CS_A)"), ("bb", "bb(sky:CS_B)"), ("cc", "cc(TAA2:CS_C)"), ("dd", "dd(tiny:CS_D)"), ("ee", "ee(ops:CS_E)")] {
            d.hashes.insert(h.into(), n.into());
        }
        for c in 0..60u64 {
            let scene = 1.0 + (c % 5) as f64 / 10.0;
            let wobble = (c % 3) as f64 / 100.0;
            for (h, base, arm) in [("aa", 1.0, 0.8), ("bb", 1.0, 1.2), ("cc", 2.0, 1.5), ("dd", 0.01, 0.01), ("ee", 0.05, 0.5)] {
                d.samples.insert((h.into(), c, 0), (8.0 * scene * base, 16));
                d.samples.insert((h.into(), c, 1), (8.0 * (scene * arm + wobble * base), 16));
            }
            d.frames.insert((c, 0), (7.0 * 20.0 * scene, 7));
            d.frames.insert((c, 1), (7.0 * (20.0 * scene - 0.3 + wobble), 7));
        }
        // The menu: a thousand short frames, none of the listed programs.
        for c in 60..1000u64 {
            d.frames.insert((c, 0), (7.0 * 0.2, 7));
            d.frames.insert((c, 1), (7.0 * 0.2, 7));
        }
        // One present more in one arm than in the other is the same frame time.
        d.frames.insert((9, 1), (8.0 / 7.0 * d.frames[&(9, 1)].0, 8));
        // An arm that ran half the work, and a cycle the run ended in: neither is a pair.
        d.samples.insert(("cc".into(), 7, 1), (1.0, 8));
        d.frames.insert((59, 1), (1.0, 2));
        d
    }

    #[test]
    fn sums_do_not_move_with_time_that_moves_between_neighbours() {
        let mut notes = Vec::new();
        let t = totals(&RunData::parse(&run().to_text()).unwrap(), &mut notes);
        let of = |scope: &str, name: &str| t.iter().find(|t| t.scope == scope && t.name == name).unwrap_or_else(|| panic!("{scope} {name}: {t:?}"));
        let near = |t: &Total, change: f64| assert!((t.stat.change - change).abs() < 0.05, "{t:?}");
        near(of("family", "sky"), 0.02);
        near(of("family", "TAA2"), -0.58);
        near(of("family", "ops"), 0.53);
        near(of("total", ""), -0.03);
        near(of("total frame", ""), -0.29);
        near(of("of which", "ee CS_E"), 0.53);
        near(of("of which", "bb CS_B"), 0.25);
        assert!(of("total frame", "").stat.base > 20.0, "the world's frames, not the menu's: {t:?}");
        assert_eq!((of("total", "").programs, of("total", "").stat.pairs, of("family", "TAA2").stat.pairs), (5, 59, 59));
        assert_eq!(of("total frame", "").stat.pairs, 59);
        let order: Vec<&str> = t.iter().filter(|t| t.scope == "family").map(|t| t.name.as_str()).collect();
        assert_eq!(order, ["TAA2", "ops", "sky"], "by the size of the change; `ops` by its change alone; `tiny` is under the floor");
        let top: Vec<&str> = t.iter().filter(|t| t.scope == "of which").map(|t| t.name.as_str()).collect();
        assert_eq!(top, ["cc CS_C", "ee CS_E", "bb CS_B"]);
        assert!(notes.len() == 1 && notes[0].contains("leaves out 940 cycles"), "{notes:?}");
        let line = of("total", "").line();
        assert!(line.starts_with("ab total      v1  4.") && line.contains("(cycles 59, 5 programs)"), "{line}");
        assert!(of("family", "sky").line().starts_with("ab family     v1 sky  "), "{t:?}");
        let prev: Vec<Value> = t.iter().map(Total::json).collect();
        assert!(t.iter().all(|t| t.vs_line(&prev).is_some()));
    }

    #[test]
    fn a_run_file_without_whole_frames_says_so_and_families_have_names() {
        let mut d = run();
        d.frames.clear();
        let mut notes = Vec::new();
        let t = totals(&d, &mut notes);
        assert!(t.iter().all(|t| t.scope != "total frame") && notes[0].contains("no `ab total frame`"), "{notes:?}");
        let pair = "mesh MSNC_VS_LinearDepthSkin + pixel PS_LinearDepth [d124]";
        assert_eq!(family(pair), "MSNC_VS_LinearDepthSkin+PS_LinearDepth");
        assert_eq!(family("vertex sky:VS_A + pixel sky:PS_B [c97 dual]"), "sky");
        assert_eq!((family("ab(CS_X)"), family("mesh ? [d1]"), family("ab12")), ("CS_X".into(), "?".into(), "ab12".into()));
    }
}
