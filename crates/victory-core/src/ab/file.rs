//! The run file of an in-run A/B (`VICTORY_AB_OUT`): tab-separated lines, rewritten whole by the child, read by
//! `victory-soak` (report, `--vs`, `--rereport`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Binds of a variant arm that ran the base module instead, by why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fallbacks {
    /// The variant pipeline was still being made.
    pub pending: u64,
    /// The arm's SPIR-V folder has no module for the hash (not warmed).
    pub missing: u64,
    /// The arm's module is byte-equal to the base's: the switch does not touch this shader.
    pub identical: u64,
    /// The driver refused the arm's module.
    pub refused: u64,
}

/// One block of a switch run (after its settle frames).
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub cycle: u64,
    pub arm: usize,
    /// Present numbers `[first, last]` the block's frames ended with (to find them in the critical-path trace).
    pub first: u64,
    pub last: u64,
    pub frames: u64,
    pub wall_ns: u64,
    /// Seconds from the run's first present to the block's start.
    pub at_s: f64,
    /// `(stage timer, ns, calls)` spent in the block, over all threads.
    pub timers: Vec<(String, u64, u64)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunData {
    /// The variant arms after the base, as `VAR=v;VAR=v`.
    pub variants: Vec<String>,
    pub variant_block: u64,
    pub switches: Vec<String>,
    pub switch_block: u64,
    pub settle: u64,
    /// Variant hashes (or graphics pipelines, `<hash>+<hash>@<key>`) and their names.
    pub hashes: BTreeMap<String, String>,
    /// `(hash, cycle, arm)` -> `(gpu ms, intervals)`.
    pub samples: BTreeMap<(String, u64, usize), (f64, u64)>,
    pub fallbacks: BTreeMap<(String, usize), Fallbacks>,
    /// `(cycle, arm)` -> `(ms the graphics queue was busy, frames)`: every pipeline of the arm's frames, listed or
    /// not. Older run files have none.
    pub frames: BTreeMap<(u64, usize), (f64, u64)>,
    /// Why the arm of a hash was refused.
    pub refusals: BTreeMap<(String, usize), String>,
    pub blocks: Vec<Block>,
}

impl RunData {
    pub fn to_text(&self) -> String {
        let mut t = String::from("victory-ab\t1\n");
        for a in &self.variants {
            let _ = writeln!(t, "variant\t{a}");
        }
        for a in &self.switches {
            let _ = writeln!(t, "switch\t{a}");
        }
        let _ = writeln!(t, "shape\t{}\t{}\t{}", self.variant_block, self.switch_block, self.settle);
        for (h, n) in &self.hashes {
            let _ = writeln!(t, "hash\t{h}\t{n}");
        }
        for ((h, cycle, arm), (ms, n)) in &self.samples {
            let _ = writeln!(t, "sample\t{h}\t{cycle}\t{arm}\t{ms:.6}\t{n}");
        }
        for ((cycle, arm), (ms, n)) in &self.frames {
            let _ = writeln!(t, "frame\t{cycle}\t{arm}\t{ms:.6}\t{n}");
        }
        for ((h, arm), f) in &self.fallbacks {
            let _ = writeln!(t, "fallback\t{h}\t{arm}\t{}\t{}\t{}\t{}", f.pending, f.missing, f.identical, f.refused);
        }
        for ((h, arm), why) in &self.refusals {
            let _ = writeln!(t, "refusal\t{h}\t{arm}\t{}", why.replace(['\t', '\n'], " "));
        }
        for b in &self.blocks {
            let _ = write!(t, "block\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}", b.cycle, b.arm, b.first, b.last, b.frames, b.wall_ns, b.at_s);
            for (name, ns, n) in &b.timers {
                let _ = write!(t, "\t{name}:{ns}:{n}");
            }
            t.push('\n');
        }
        t
    }

    /// Lines that do not parse (a run killed mid-write) are skipped. `None` when this is no run file.
    pub fn parse(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next()? != "victory-ab\t1" {
            return None;
        }
        let mut d = Self::default();
        for line in lines {
            let f: Vec<&str> = line.split('\t').collect();
            d.line(&f);
        }
        Some(d)
    }

    fn line(&mut self, f: &[&str]) -> Option<()> {
        let num = |i: usize| f.get(i)?.parse::<u64>().ok();
        match *f.first()? {
            "variant" => self.variants.push((*f.get(1)?).to_owned()),
            "switch" => self.switches.push((*f.get(1)?).to_owned()),
            "shape" => (self.variant_block, self.switch_block, self.settle) = (num(1)?, num(2)?, num(3)?),
            "hash" => {
                self.hashes.insert((*f.get(1)?).to_owned(), (*f.get(2)?).to_owned());
            }
            "sample" => {
                let key = ((*f.get(1)?).to_owned(), num(2)?, num(3)? as usize);
                self.samples.insert(key, (f.get(4)?.parse().ok()?, num(5)?));
            }
            "frame" => {
                self.frames.insert((num(1)?, num(2)? as usize), (f.get(3)?.parse().ok()?, num(4)?));
            }
            "fallback" => {
                let v = Fallbacks { pending: num(3)?, missing: num(4)?, identical: num(5)?, refused: num(6)? };
                self.fallbacks.insert(((*f.get(1)?).to_owned(), num(2)? as usize), v);
            }
            "refusal" => {
                self.refusals.insert(((*f.get(1)?).to_owned(), num(2)? as usize), (*f.get(3)?).to_owned());
            }
            "block" => {
                let timers = f[8.min(f.len())..]
                    .iter()
                    .filter_map(|t| {
                        let mut p = t.rsplitn(3, ':');
                        let n = p.next()?.parse().ok()?;
                        let ns = p.next()?.parse().ok()?;
                        Some((p.next()?.to_owned(), ns, n))
                    })
                    .collect();
                self.blocks.push(Block {
                    cycle: num(1)?,
                    arm: num(2)? as usize,
                    first: num(3)?,
                    last: num(4)?,
                    frames: num(5)?,
                    wall_ns: num(6)?,
                    at_s: f.get(7)?.parse().ok()?,
                    timers,
                });
            }
            _ => {}
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_file_round_trips_and_a_cut_line_is_skipped() {
        let mut d = RunData { variants: vec!["VICTORY_GVN_ROOT=0".into()], variant_block: 1, switches: vec!["VICTORY_BIND_FACTS=0".into()], switch_block: 60, settle: 5, ..Default::default() };
        d.hashes.insert("ab12".into(), "CS_X".into());
        d.samples.insert(("ab12".into(), 3, 1), (1.5, 4));
        d.frames.insert((3, 1), (210.5, 7));
        d.fallbacks.insert(("ab12".into(), 1), Fallbacks { pending: 2, missing: 1, identical: 0, refused: 0 });
        d.refusals.insert(("ab12".into(), 1), "pixel ab12: input location 5".into());
        d.blocks.push(Block { cycle: 0, arm: 1, first: 60, last: 114, frames: 55, wall_ns: 1_000_000, at_s: 1.0, timers: vec![("table_stamp".into(), 5, 2)] });
        let text = d.to_text();
        assert_eq!(RunData::parse(&text).unwrap(), d);
        assert_eq!(RunData::parse(&format!("{text}sample\tab12\t4\t")).unwrap(), d);
        assert!(RunData::parse("nothing").is_none());
    }
}
