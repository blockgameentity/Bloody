//! `mmap-census-<suffix>.txt`: one line per record, `key=value` fields without spaces (a space in a name becomes `_`).
//!
//! ```text
//! # mmap-census v1 detect_ms=5 sample_us=1000
//! E id=1 begin_us=1766250000123456 end_us=1766250000223456 ticks=103 running=2
//! W ep=1 tid=4242 th=guest-1 wchan=vm_mmap_pgoff op=xmem.map sys=mmap(0x7f..,0x10000,0x0) us=99000 samples=99
//! H ep=1 tid=4243 th=tex-make-1 kind=import.alloc state=R sys=running pc=0x0 begin_us=.. end_us=.. samples=90
//! S ticks=5000 detects=4000 busy_us=210000 episodes=12
//! ```
//!
//! Times are Unix microseconds, so the analyzer can lay them on the critical-path trace (`origin_unix_us`). `S` is the
//! sampler's own cumulative cost (the last one counts). `T` lines (`VICTORY_MMAP_CENSUS=raw`) are the samples themselves.

use std::collections::HashMap;
use std::fmt::Write as _;

use super::Op;
use super::track::{Episode, HolderRun, Waiter};

/// The sampler's cumulative cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Full samples taken inside episodes.
    pub ticks: u64,
    /// Detector scans (one `wchan` read per thread).
    pub detects: u64,
    /// Wall microseconds the sampler spent reading `/proc` and attributing.
    pub busy_us: u64,
    pub episodes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub detect_ms: u64,
    pub sample_us: u64,
    pub episodes: Vec<Episode>,
    pub stats: Stats,
}

fn word(s: &str) -> String {
    if s.is_empty() { "-".to_owned() } else { s.replace([' ', '\t', '\n'], "_") }
}

pub fn header(detect_ms: u64, sample_us: u64) -> String {
    format!("# mmap-census v1 detect_ms={detect_ms} sample_us={sample_us}\n")
}

pub fn stats_line(s: &Stats) -> String {
    format!("S ticks={} detects={} busy_us={} episodes={}\n", s.ticks, s.detects, s.busy_us, s.episodes)
}

/// The records of one finished episode.
pub fn episode_text(e: &Episode) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "E id={} begin_us={} end_us={} ticks={} running={}", e.id, e.begin_us, e.end_us, e.ticks, e.running);
    for w in &e.waiters {
        let _ = writeln!(out, "W ep={} tid={} th={} wchan={} op={} sys={} us={} samples={}", e.id, w.tid, word(&w.name), word(&w.wchan), w.op.name(), word(&w.sys), w.us, w.samples);
    }
    for h in &e.holders {
        let _ = writeln!(
            out,
            "H ep={} tid={} th={} kind={} state={} sys={} pc={:#x} begin_us={} end_us={} samples={}",
            e.id,
            h.tid,
            word(&h.name),
            word(&h.kind),
            h.state as char,
            word(&h.sys),
            h.pc,
            h.begin_us,
            h.end_us,
            h.samples
        );
    }
    out
}

fn fields(line: &str) -> HashMap<&str, &str> {
    line.split_ascii_whitespace().skip(1).filter_map(|f| f.split_once('=')).collect()
}

fn u(m: &HashMap<&str, &str>, k: &str) -> u64 {
    m.get(k).and_then(|v| v.strip_prefix("0x").map_or_else(|| v.parse().ok(), |h| u64::from_str_radix(h, 16).ok())).unwrap_or(0)
}

fn s(m: &HashMap<&str, &str>, k: &str) -> String {
    m.get(k).map(|v| if *v == "-" { String::new() } else { (*v).to_owned() }).unwrap_or_default()
}

fn op(name: &str) -> Op {
    Op::ALL.iter().copied().find(|o| o.name() == name).unwrap_or(Op::None)
}

/// Reads a census file. Unknown and malformed lines are skipped; a record of an episode with no `E` line is dropped.
pub fn parse(text: &str) -> Census {
    let mut c = Census::default();
    let mut index: HashMap<u32, usize> = HashMap::new();
    for line in text.lines() {
        let m = fields(line);
        match line.split_ascii_whitespace().next() {
            Some("#") => {
                c.detect_ms = u(&m, "detect_ms");
                c.sample_us = u(&m, "sample_us");
            }
            Some("E") => {
                let id = u(&m, "id") as u32;
                index.insert(id, c.episodes.len());
                c.episodes.push(Episode { id, begin_us: u(&m, "begin_us"), end_us: u(&m, "end_us"), ticks: u(&m, "ticks") as u32, running: u(&m, "running") as u32, ..Episode::default() });
            }
            Some("W") => {
                if let Some(&i) = index.get(&(u(&m, "ep") as u32)) {
                    c.episodes[i].waiters.push(Waiter { tid: u(&m, "tid") as u32, name: s(&m, "th"), wchan: s(&m, "wchan"), op: op(&s(&m, "op")), sys: s(&m, "sys"), us: u(&m, "us"), samples: u(&m, "samples") as u32 });
                }
            }
            Some("H") => {
                if let Some(&i) = index.get(&(u(&m, "ep") as u32)) {
                    c.episodes[i].holders.push(HolderRun {
                        tid: u(&m, "tid") as u32,
                        name: s(&m, "th"),
                        kind: s(&m, "kind"),
                        state: s(&m, "state").bytes().next().unwrap_or(b'?'),
                        sys: s(&m, "sys"),
                        pc: u(&m, "pc"),
                        begin_us: u(&m, "begin_us"),
                        end_us: u(&m, "end_us"),
                        samples: u(&m, "samples") as u32,
                    });
                }
            }
            Some("S") => c.stats = Stats { ticks: u(&m, "ticks"), detects: u(&m, "detects"), busy_us: u(&m, "busy_us"), episodes: u(&m, "episodes") },
            _ => {}
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Episode {
        Episode {
            id: 3,
            begin_us: 1_000_000,
            end_us: 1_100_000,
            ticks: 90,
            running: 2,
            waiters: vec![Waiter { tid: 7, name: "guest 1".into(), wchan: "vm_mmap_pgoff".into(), op: Op::XmemMap, sys: "mmap(0x7f,0x10000,0x0)".into(), us: 99_000, samples: 99 }],
            holders: vec![HolderRun { tid: 8, name: "tex-make-1".into(), kind: "import.alloc".into(), state: b'R', sys: "running".into(), pc: 0x1400_0abc, begin_us: 1_005_000, end_us: 1_095_000, samples: 90 }],
        }
    }

    #[test]
    fn an_episode_round_trips_through_the_text() {
        let mut text = header(5, 1000);
        text += &episode_text(&sample());
        text += &stats_line(&Stats { ticks: 90, detects: 400, busy_us: 12_345, episodes: 1 });
        let c = parse(&text);
        assert_eq!((c.detect_ms, c.sample_us), (5, 1000));
        assert_eq!(c.stats, Stats { ticks: 90, detects: 400, busy_us: 12_345, episodes: 1 });
        let mut want = sample();
        want.waiters[0].name = "guest_1".into();
        assert_eq!(c.episodes, vec![want]);
    }

    #[test]
    fn garbage_and_orphan_records_are_skipped() {
        let c = parse("junk\nW ep=9 tid=1 th=a wchan=x op=none sys=- us=1 samples=1\nE id=1 begin_us=5 end_us=6 ticks=1 running=0\nH ep=1 tid=2\n");
        assert_eq!(c.episodes.len(), 1);
        assert!(c.episodes[0].waiters.is_empty());
        assert_eq!(c.episodes[0].holders.len(), 1, "a short H line parses with zeros");
    }
}
