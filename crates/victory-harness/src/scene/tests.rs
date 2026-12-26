//! Synthetic runs of one 60 s scene: a loading screen at 500 fps, then frames whose cost follows the scene.

use super::*;
use crate::perf_host::SysStat;
use crate::perf_memory::MemStat;
use crate::thread_cpu::ThreadTicks;

const DAY: &str = "2026-12-26T00:00:00Z";

/// Frame cost at second `c` of the scene, ms: 25 and 40 in turn, 10 s each.
fn cost_ms(c: f64) -> f64 {
    if (c / 10.0) as u64 % 2 == 1 { 40.0 } else { 25.0 }
}

struct Run {
    load_s: f64,
    /// Frame time against `cost_ms`.
    scale: f64,
    /// The title stands still for 4 s at this second of the scene.
    stall_at: Option<f64>,
    marks: bool,
}

const PLAIN: Run = Run { load_s: 10.0, scale: 1.0, stall_at: None, marks: true };

impl Run {
    /// Its queue timeline and log. The GPU is busy for 80 % of every world frame; the scene binds something new at x.3 s.
    fn text(&self) -> (String, String) {
        let day = crate::perf_log::parse_ts(DAY).unwrap();
        let us = |t: f64| ((day + t) * 1e6).round() as u64;
        let (mut timeline, mut log) = (String::new(), format!("{DAY} INFO start\n"));
        for i in 0..(self.load_s * 500.0) as u64 {
            timeline.push_str(&format!("P {} {i}\n", us(i as f64 * 0.002)));
        }
        let (mut t, mut c, mut frame, mut mark, mut stalled) = (self.load_s, 0.0, 100_000u64, 0u32, false);
        while c < 60.0 {
            if self.stall_at.is_some_and(|at| c >= at) && !stalled {
                (t, stalled) = (t + 4.0, true);
            }
            let ms = cost_ms(c) * self.scale;
            (t, c, frame) = (t + ms / 1000.0, c + ms / 1000.0, frame + 1);
            let first = (t * 1e9) as u64;
            timeline.push_str(&format!("S g {frame} {} 0 0 1 0\nG g {frame} 0 {first} {} 1\nP {} {frame}\n", us(t - 0.001), first + (ms * 0.8e6) as u64, us(t)));
            while self.marks && f64::from(mark) + 0.3 <= c {
                log.push_str(&format!("2026-12-26T00:{:02}:{:09.6}Z  INFO victory_gpu::pipeline: first bind pipeline=0x1 frame={frame} stage=\"pixel\" size=9 hash={mark:016x}\n", (t / 60.0) as u32, t % 60.0));
                mark += 1;
            }
        }
        (timeline, log)
    }

    fn track(&self) -> Track {
        let (timeline, log) = self.text();
        Track::from_trace(&timeline, &log).expect("a world")
    }
}

/// `median +9.9 %` of the frame term.
fn median(lines: &[String]) -> f64 {
    let at = lines[0].split_once("median ").unwrap_or_else(|| panic!("{lines:?}")).1;
    at.split_once(" %").unwrap().0.parse().unwrap()
}

/// Quiet host samples over the whole scene.
fn quiet(track: &mut Track) {
    let sample = |k: u32| {
        let from = track.zero + f64::from(k) * 5.0;
        HostSample { from, to: from + 5.0, others_pct: Some(5.0), reclaims: Some(10) }
    };
    track.host = (0..12).map(sample).collect();
}

#[test]
fn windows_count_from_the_first_world_frame_and_follow_the_scene() {
    let t = PLAIN.track();
    let day = crate::perf_log::parse_ts(DAY).unwrap();
    assert!((t.zero - day - 10.0).abs() < 1e-3, "{}", t.zero - day);
    let at = |s: f64| t.cost(t.zero + s, t.zero + s + WINDOW_S).unwrap();
    for (s, ms) in [(0.0, 25.0), (10.0, 40.0), (20.0, 25.0), (50.0, 40.0)] {
        let c = at(s);
        assert!((c.frame_ms - ms).abs() < 0.5, "+{s}: {c:?}");
        assert!((c.gpu_ms.unwrap() - 0.8 * ms).abs() < 0.5, "+{s}: {c:?}");
    }
    assert!(t.cost(t.zero + 500.0, t.zero + 505.0).is_none());
    assert!(Track::from_trace("", "").is_none());
}

#[test]
fn a_slower_build_is_told_from_a_later_scene() {
    let base = PLAIN.track();
    // It loads for 13 s, and its clock starts a second into the scene: the rate signal reads whole 2 s bins.
    let now = Run { load_s: 13.0, scale: 1.1, ..PLAIN }.track();
    let offset = align::offset_between(&base, &now, 30.0).unwrap();
    assert!((offset + 1.0).abs() < 0.1, "{offset}");
    let lines = align::lines(&base, &now);
    assert!((8.5..11.5).contains(&median(&lines)), "{lines:?}");
    assert!(lines[0].contains(" | GPU "), "{lines:?}");
    assert!(lines[1].contains("shared first binds") && lines[1].contains("unchecked"), "{lines:?}");
    // The same build at another loading time shows no change.
    let same = Run { load_s: 13.0, ..PLAIN }.track();
    assert!(median(&align::lines(&base, &same)).abs() < 1.5);
}

#[test]
fn a_run_that_falls_behind_is_followed() {
    let base = PLAIN.track();
    let now = Run { stall_at: Some(30.0), ..PLAIN }.track();
    let at = |s: f64| align::offset_between(&base, &now, s).unwrap();
    assert!(at(15.0).abs() < 0.1 && (at(50.0) - 4.0).abs() < 0.1, "{} {}", at(15.0), at(50.0));
    assert!(median(&align::lines(&base, &now)).abs() < 1.5);
}

#[test]
fn scattered_marks_do_not_move_the_clock_and_disagreeing_ones_give_no_match() {
    let base = PLAIN.track();
    let mut now = PLAIN.track();
    for (k, m) in now.marks.iter_mut().enumerate().filter(|(k, _)| k % 3 == 0) {
        m.1 += 2.0 + k as f64 * 1.7;
    }
    assert!(align::offset_between(&base, &now, 30.0).unwrap().abs() < 0.1);
    for (k, m) in now.marks.iter_mut().enumerate() {
        m.1 += k as f64 * 3.0;
    }
    assert_eq!(align::offset_between(&base, &now, 30.0), None);
    assert!(align::lines(&base, &now)[0].contains("too few windows to compare"));
    // No marks at all: the first world frame, and it says so.
    let bare = Run { marks: false, ..PLAIN }.track();
    let lines = align::lines(&base, &bare);
    assert!(lines[1].contains("by the first world frame only"), "{lines:?}");
}

#[test]
fn a_disturbed_window_is_void_and_the_others_still_compare() {
    let mut base = PLAIN.track();
    assert_eq!(base.health(base.zero, base.zero + 5.0), Health::Unchecked);
    quiet(&mut base);
    let mut now = PLAIN.track();
    quiet(&mut now);
    now.host[4].others_pct = Some(40.0);
    now.host[8].reclaims = Some(2_000);
    let text = now.lines();
    assert!(text[0].ends_with(&format!("{} clean, 2 void, 0 unchecked", now.starts().len() - 2)), "{}", text[0]);
    assert!(text[5].contains("+20 ") && text[5].contains("VOID: other programs took 40 % of the P cores"), "{}", text[5]);
    assert!(text[9].contains("+40 ") && text[9].contains("VOID: 400 memory-reclaim stalls a second"), "{}", text[9]);
    let json: serde_json::Value = serde_json::from_str(&now.json()).unwrap();
    assert_eq!((json["windows"][0]["void"].as_bool(), json["windows"][4]["void"].is_string()), (Some(false), true));
    let lines = align::lines(&base, &now);
    assert!(lines[1].contains("left out: 2 void") && !lines[1].contains("unchecked"), "{lines:?}");
    assert!(!lines[2].contains("+20 s") && lines[2].contains("+25 s"), "{lines:?}");
    assert!(median(&lines).abs() < 0.1, "{lines:?}");
}

#[test]
fn unchecked_windows_are_left_out_of_a_run_that_was_watched() {
    // The samples end before the scene does.
    let watched = || {
        let mut t = PLAIN.track();
        quiet(&mut t);
        t.host.truncate(9);
        t
    };
    let (old, now) = (PLAIN.track(), watched());
    let total = old.starts().len();
    for (base, other) in [(&now, &watched()), (&now, &old), (&old, &now)] {
        let lines = align::lines(base, other);
        let used = lines[2].matches(" -> ").count();
        assert_eq!(used, 9, "{lines:?}");
        assert!(lines[1].contains(&format!("0 void, {} without host samples, ", total - 9)), "{lines:?}");
        assert!(lines[2].contains("+40 s") && !lines[2].contains("+45 s"), "{lines:?}");
    }
    // Neither run was watched: all of it is used, and the line says so.
    let lines = align::lines(&old, &PLAIN.track());
    assert!(lines[1].contains("left out: 0 void, 0 without a match") && lines[1].contains(&format!("{total} used unchecked")), "{lines:?}");
}

#[test]
fn a_host_sample_splits_the_child_from_the_rest_and_counts_reclaim() {
    let snap = |unix: f64, busy: u64, total: u64, ticks: u64, stalls: u64| Snap {
        unix,
        sys: SysStat { cpus: vec![(busy, total)], load1: None },
        mem: MemStat { known: true, reclaim_stalls: stalls, ..MemStat::default() },
        threads: vec![ThreadTicks { tid: 1, comm: "guest-19".into(), ticks, run_delay_ns: 0, cpu: None }],
        ..Snap::default()
    };
    let mut t = Track { zero: 100.0, ..Track::default() };
    // 5 s: the core 70 % busy, the child on it for 2 s (40 %).
    t.set_host(&[snap(90.0, 0, 0, 0, 0), snap(95.0, 0, 500, 0, 0), snap(101.0, 0, 1000, 0, 7), snap(106.0, 350, 1500, 200, 57)], &[0]);
    assert_eq!(t.host.len(), 2, "samples that end before the world are left out");
    assert!((t.host[1].others_pct.unwrap() - 30.0).abs() < 1e-6, "{:?}", t.host[1]);
    assert_eq!(t.host[1].reclaims, Some(50));
}

#[test]
fn overlapping_gpu_marks_count_once_and_missing_ones_give_no_mean() {
    const MS: u64 = 1_000_000;
    let gpu = gpu_by_submission(vec![(20 * MS, 30 * MS, 1), (0, 10 * MS, 1), (5 * MS, 20 * MS, 2)]);
    assert_eq!((gpu[&1], gpu[&2]), (20.0, 10.0));
    let (timeline, log) = PLAIN.text();
    // Every fourth submission lost its marks.
    let mut n = 0;
    let holes: String = timeline.lines().filter(|l| { n += u32::from(l.starts_with('G')); !(l.starts_with('G') && n % 4 == 0) }).map(|l| format!("{l}\n")).collect();
    let t = Track::from_trace(&holes, &log).unwrap();
    assert_eq!(t.cost(t.zero, t.zero + 5.0).unwrap().gpu_ms, None);
}

#[test]
fn the_kept_file_reads_back_as_the_same_windows() {
    let mut t = PLAIN.track();
    quiet(&mut t);
    t.host[3] = HostSample { others_pct: None, reclaims: None, ..t.host[3].clone() };
    t.set_paths(&t.frames.iter().map(|f| (f.number, [5.0, 10.0, 8.0, 2.0])).collect());
    let dir = std::env::temp_dir().join(format!("scene-kept-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("run-1-1.log"), "x\n").unwrap();
    std::fs::write(path_for(&dir.join("counters-1-1.json")), t.to_tsv()).unwrap();
    let back = Track::load_dir(&dir);
    let missing = vs_lines(&dir.join("none"), &t);
    std::fs::remove_dir_all(&dir).ok();
    let back = back.expect("the kept file, as there is no timeline");
    assert_eq!((back.lines(), &back.marks), (t.lines(), &t.marks));
    let line = &back.lines()[1];
    assert!(line.contains("critical path CPU 17.0 (title 5.0, hooks 10.0, other 2.0) + GPU wait 8.0"), "{line}");
    assert!(missing[0].contains("nothing to match"), "{missing:?}");
}
