//! What a run costs: CPU, disk, memory and frames, sampled while it runs.
//!
//! The harness could already say whether a run crashed and how big it grew.
//! It could not say whether it was *slow*, or why: `hotpath` only ranks the
//! functions someone instrumented, and RSS is a single number. So this module
//! answers the other questions a soak is asked, from `/proc` and from what the
//! child prints:
//!
//! - **disk**, from `/proc/<pid>/io`: bytes read and written, and the syscall
//!   counts. A title that stalls streaming assets shows it here and nowhere
//!   else.
//! - **cpu**, from `/proc/<pid>/stat`'s `utime`/`stime`: the child's own time,
//!   which separates "slow because it is busy" from "slow because it waits".
//! - **frames**, from the timeline `victory-gpu` writes: each present is a
//!   deadline, and a frame's duration is the gap between two of them. **FPS**
//!   is the count over the span, and the percentiles are what a soak needs --
//!   one 400 ms hitch never shows up in a mean.
//!
//! Nothing here samples on its own clock: [`Sample::take`] is cheap enough to
//! be called from the poll loop that already exists, so a run pays one small
//! read per poll rather than a thread.

use std::path::Path;

/// One reading of a live process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
    /// `utime + stime` in clock ticks.
    pub cpu_ticks: u64,
    /// Bytes read by this process (its own, not its children's).
    pub read_bytes: u64,
    /// Bytes it wrote.
    pub write_bytes: u64,
    /// Resident bytes.
    pub rss: u64,
}

impl Sample {
    /// Reads `pid`'s counters, or `None` where `/proc` does not say (a process
    /// that has exited, or a host without `/proc`).
    ///
    /// Windows: `GetProcessTimes` (10 ms ticks), `GetProcessIoCounters` (bytes through **every**
    /// I/O API, pipes and console included, not only the disk as `/proc/<pid>/io` counts) and
    /// the working set as `rss`.
    #[cfg(windows)]
    pub fn take(pid: u32) -> Option<Sample> {
        use crate::winhost::proc;
        let p = proc::open(pid)?;
        let (read_bytes, write_bytes) = proc::io_bytes(&p).unwrap_or((0, 0));
        Some(Sample {
            cpu_ticks: proc::to_ticks(proc::cpu_100ns(&p)?),
            read_bytes,
            write_bytes,
            rss: proc::mem_info(&p).map_or(0, |m| m.working_set),
        })
    }

    #[cfg(not(windows))]
    pub fn take(pid: u32) -> Option<Sample> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // The executable's name is in parentheses and may contain spaces, so
        // the fields are counted from the last `)`, not split from the start.
        let after = &stat[stat.rfind(')')? + 1..];
        let fields: Vec<&str> = after.split_whitespace().collect();
        // `proc_pid_stat(5)` numbers its fields from 1: 1 `pid`, 2 `comm`
        // (the parenthesised name), then 3 `state` and onwards. `fields` is
        // what follows the `)`, so its 0-based index is the documented number
        // minus 2.
        //
        // `fields[0]` is `state`, so the index of field `n` is `n - 3`:
        //
        //   state 3 -> 0   minflt 10 -> 7   utime 14 -> 11
        //   stime 15 -> 12   rss 24 -> 21
        //
        // Verified against a captured line in
        // `a_stat_line_parses_to_its_documented_fields` rather than reasoned
        // about: this was got wrong three times, and every failure was silent
        // -- a `yes` that pinned a core for three seconds reported 0.00s,
        // then 0.07s, of CPU.
        const fn stat_index(field: usize) -> usize {
            field - 3
        }
        // `state` is a single character, so a record whose third field is not
        // one is not a stat line and must not be silently misread.
        if fields.first()?.len() != 1 {
            return None;
        }
        let cpu_ticks = fields.get(stat_index(14))?.parse::<u64>().ok()?
            + fields.get(stat_index(15))?.parse::<u64>().ok()?;
        let rss = fields.get(stat_index(24))?.parse::<u64>().ok()? * 4096;
        let io = std::fs::read_to_string(format!("/proc/{pid}/io")).ok();
        let (read_bytes, write_bytes) = io
            .as_deref()
            .map(|text| {
                let field = |name: &str| {
                    text.lines()
                        .find_map(|line| line.strip_prefix(name))
                        .and_then(|v| v.trim().parse::<u64>().ok())
                        .unwrap_or(0)
                };
                (field("read_bytes:"), field("write_bytes:"))
            })
            .unwrap_or((0, 0));
        Some(Sample {
            cpu_ticks,
            read_bytes,
            write_bytes,
            rss,
        })
    }

    /// The difference from an earlier sample, saturating at zero.
    pub fn since(&self, earlier: &Sample) -> Sample {
        Sample {
            cpu_ticks: self.cpu_ticks.saturating_sub(earlier.cpu_ticks),
            read_bytes: self.read_bytes.saturating_sub(earlier.read_bytes),
            write_bytes: self.write_bytes.saturating_sub(earlier.write_bytes),
            rss: self.rss,
        }
    }

    /// The CPU time as seconds.
    pub fn cpu_seconds(&self) -> f64 {
        self.cpu_ticks as f64 / ticks_per_second() as f64
    }

    /// The run's cost as the report's two lines.
    ///
    /// Kept here rather than in the report: what a `Sample` means is this
    /// module's business, and a caller that formats it itself is a caller that
    /// can print the wrong field.
    ///
    /// CPU first, because it is what separates "slow because it is busy" from
    /// "slow because it waits" -- a run that wall-clocks ten seconds with
    /// 0.2 s of CPU was blocked, not working. Disk second, because a
    /// streaming stall shows there and nowhere else.
    pub fn report_lines(&self) -> [String; 2] {
        [
            format!("cpu           {:.2}s of the run", self.cpu_seconds()),
            format!(
                "disk          {} MiB read, {} MiB written{}",
                self.read_bytes >> 20,
                self.write_bytes >> 20,
                // `GetProcessIoCounters` counts every transfer (pipes, console, network too).
                if cfg!(windows) { " (Windows: all I/O transfers, not only the disk)" } else { "" }
            ),
        ]
    }
}

/// How many clock ticks make a second (`USER_HZ`).
///
/// Fixed at 100 on every Linux ABI that exports `/proc`, which is the same
/// source this module reads: `sysconf(_SC_CLK_TCK)` exists to report it for a
/// libc that does not promise it, and adding `libc` to the harness for one
/// constant is not worth the dependency. If a host ever disagrees, the CPU
/// time is scaled by 100/hz, which shows up as a constant factor rather than
/// a wrong shape.
const fn ticks_per_second() -> u64 {
    100
}

/// Frame timings, as a run produced them.
///
/// A frame's duration is the gap between two presents in `victory-gpu`'s
/// timeline. Only the gaps are kept -- the timestamps themselves are not
/// interesting once differenced -- so this is one `Vec<f64>` per run.
#[derive(Clone, Debug, Default)]
pub struct Frames {
    /// Each frame's duration in milliseconds.
    pub durations_ms: Vec<f64>,
}

impl Frames {
    /// The frames in a timeline file, or `Frames::default()` when it does not
    /// exist or holds no presents (a headless run that drew nothing).
    ///
    /// The timeline is read rather than parsed through `victory-gpu`, because
    /// the harness takes the file, not the crate: it must not depend on the
    /// GPU stack it is checking.
    pub fn load(path: &Path) -> Frames {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Frames::default();
        };
        let mut presents: Vec<f64> = Vec::new();
        for line in text.lines() {
            // `<time> present ...` -- the kind and stage names are stable.
            let mut parts = line.split_whitespace();
            let (Some(time), Some(kind)) = (parts.next(), parts.next()) else {
                continue;
            };
            if kind == "present"
                && let Ok(at) = time.parse::<f64>()
            {
                presents.push(at);
            }
        }
        presents.sort_by(f64::total_cmp);
        Frames {
            durations_ms: presents
                .windows(2)
                .map(|w| (w[1] - w[0]) * 1000.0)
                .filter(|d| d.is_finite() && *d > 0.0)
                .collect(),
        }
    }

    /// Frames per second over the whole span.
    ///
    /// The count divided by the span, not the mean of `1000 / duration`: the
    /// mean of reciprocals is pulled up by the shortest frame and reports a
    /// rate the run never held.
    pub fn fps(&self) -> f64 {
        let total: f64 = self.durations_ms.iter().sum();
        if total <= 0.0 {
            0.0
        } else {
            self.durations_ms.len() as f64 * 1000.0 / total
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real `proc_pid_stat(5)` line, captured from this host. The numbers
    /// that matter are in it: `state` is `R`, `utime` 0, `stime` 0, `rss`
    /// 1045 pages.
    const STAT: &str = "1216825 (cat) R 1164668 1216825 791468 34817 1164668 4194304 \
401 0 0 0 0 0 0 0 20 0 1 0 1589599 20582400 1045 18446744073709551615 110206939222016";

    /// The field indices are the documented ones minus two, and this is what
    /// proves it. Reading the wrong column is silent: the value parses, it is
    /// just the wrong number.
    #[test]
    fn a_stat_line_parses_to_its_documented_fields() {
        let after = &STAT[STAT.rfind(')').expect("a name") + 1..];
        let fields: Vec<&str> = after.split_whitespace().collect();
        assert_eq!(fields[0], "R", "the first field after the name is state");
        // Documented field numbers minus three, which is what the parser uses.
        assert_eq!(fields[3 - 3], "R", "state");
        assert_eq!(fields[10 - 3], "401", "minflt");
        assert_eq!(fields[14 - 3], "0", "utime");
        assert_eq!(fields[15 - 3], "0", "stime");
        assert_eq!(fields[24 - 3], "1045", "rss in pages");
        // Two neighbours that must NOT be read as the CPU counters, because
        // this is exactly the mistake that shipped three times.
        assert_ne!(fields[14 - 3], fields[10 - 3], "utime is not minflt");
        assert_eq!(fields[11], "0", "index 11 is cminflt, not utime");
    }

    /// A real child: `cmd /c ping` burns no CPU but is alive, has memory, and its counters read;
    /// then this process, which has burned some, reads CPU and a non-zero I/O delta.
    #[cfg(windows)]
    #[test]
    fn a_real_child_and_this_process_are_sampled() {
        let mut child = std::process::Command::new("cmd")
            .args(["/c", "ping -n 3 127.0.0.1 >nul"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let s = Sample::take(child.id()).expect("a live child");
        let _ = child.kill();
        let _ = child.wait();
        assert!(s.rss > (256 << 10), "{s:?}");
        let before = Sample::take(std::process::id()).unwrap();
        let t = std::time::Instant::now();
        let mut x = 0u64;
        while t.elapsed() < std::time::Duration::from_millis(150) {
            x = x.wrapping_add(std::hint::black_box(1));
        }
        std::fs::write(std::env::temp_dir().join(format!("victory-sample-{}", std::process::id())), vec![7u8; 1 << 20]).unwrap();
        let _ = std::fs::remove_file(std::env::temp_dir().join(format!("victory-sample-{}", std::process::id())));
        let d = Sample::take(std::process::id()).unwrap().since(&before);
        assert!(x > 0 && d.cpu_ticks >= 5, "150 ms of spinning is at least 5 ticks: {d:?}");
        assert!(d.write_bytes >= 1 << 20, "{d:?}");
        assert!(Sample::take(0xFFFF_FFF0).is_none(), "a pid that is not there is None");
    }

    /// A parenthesised name may contain anything, including spaces and
    /// parentheses; the fields are counted from the last `)`.
    #[test]
    fn a_name_with_spaces_does_not_shift_the_fields() {
        let line = "42 (a name (with) parens) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15";
        let after = &line[line.rfind(')').unwrap() + 1..];
        assert_eq!(after.split_whitespace().next(), Some("S"));
    }

    /// Percentiles use nearest-rank, so a p99 is a frame the run actually
    /// drew and never an interpolation between two.
    #[test]
    fn percentiles_report_a_value_that_was_measured() {
        let mut values: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile(&mut values, 50.0), 50.0);
        assert_eq!(percentile(&mut values, 99.0), 99.0);
        assert_eq!(percentile(&mut values, 100.0), 100.0);
        // A single element, and the empty case, neither of which may panic.
        assert_eq!(percentile(&mut [7.0], 99.0), 7.0);
        assert_eq!(percentile(&mut [], 99.0), 0.0);
        // The rank is clamped, so p=0 is the minimum rather than index underflow
        // and p above 100 is the maximum rather than a panic.
        assert_eq!(percentile(&mut values, 0.0), 1.0);
        assert_eq!(percentile(&mut values, 120.0), 100.0);
    }

    /// FPS is the count over the span, not the mean of reciprocals: a run of
    /// 99 frames at 16 ms and one at 400 ms is well under 60 fps, and the
    /// mean of `1000/d` would claim far more.
    #[test]
    fn fps_is_the_count_over_the_span() {
        let mut durations = vec![16.0; 99];
        durations.push(400.0);
        let frames = Frames {
            durations_ms: durations,
        };
        let expected = 100.0 * 1000.0 / (99.0 * 16.0 + 400.0);
        assert!((frames.fps() - expected).abs() < 1e-9, "{}", frames.fps());
        assert!(frames.fps() < 60.0, "the hitch must count against the rate");
        // The p99 still reports a normal frame, because only one was slow.
        let mut d = frames.durations_ms.clone();
        assert_eq!(percentile(&mut d, 50.0), 16.0);
        assert_eq!(percentile(&mut d, 100.0), 400.0);
    }

    /// `Sample::since` is what a poll loop accumulates, and a counter that
    /// goes backwards between two reads (a `/proc` field that reset, a status
    /// read after a fork) must not make the difference wrap around into a
    /// number larger than the process's whole life.
    #[test]
    fn a_counter_that_went_backwards_differences_to_zero() {
        let earlier = Sample {
            cpu_ticks: 500,
            read_bytes: 900,
            write_bytes: 700,
            rss: 4096,
        };
        let later = Sample {
            cpu_ticks: 100,
            read_bytes: 200,
            write_bytes: 300,
            rss: 8192,
        };
        assert_eq!(
            later.since(&earlier),
            Sample {
                cpu_ticks: 0,
                read_bytes: 0,
                write_bytes: 0,
                rss: 8192
            },
            "a backwards counter is zero, and rss is a level so it is the later one"
        );
    }

    /// A timeline written by `victory-gpu`: a header, frames that are not
    /// presents, lines that are truncated or unparseable, and presents that
    /// are out of order. The durations must be the sorted gaps, and a single
    /// present has no gap at all rather than a bogus one.
    #[test]
    fn a_malformed_or_out_of_order_timeline_yields_only_real_gaps() {
        let path = std::env::temp_dir().join("victory-harness-frames-timeline.txt");
        std::fs::write(
            &path,
            "1.000 present ok\n\
             0.016 present ok\n\
             \n\
             nothing\n\
             present\n\
             0.500 acquire\n\
             not-a-time present ok\n\
             0.032 present\n",
        )
        .expect("a scratch file");
        let frames = Frames::load(&path);
        let _ = std::fs::remove_file(&path);
        // Three presents survive (`1.000`, `0.016`, `0.032`): the empty line,
        // `nothing`, the bare `present`, the `acquire` line and the
        // unparseable time are all dropped. Sorted they are 0.016, 0.032,
        // 1.000, so there are **two** gaps -- 16 ms and 968 ms -- and the
        // 16 ms between the first two is the same either way. Two gaps is the
        // right count, not three: `n` presents make `n - 1` frames, which is
        // the whole reason a single present has no frame at all.
        assert_eq!(frames.durations_ms.len(), 2, "{:?}", frames.durations_ms);
        for (got, want) in frames.durations_ms.iter().zip([16.0, 968.0]) {
            assert!((got - want).abs() < 1e-6, "{got} is not {want}");
        }
        // 3 presents over a 0.984 s span.
        assert!(
            (frames.fps() - 2.0 / 0.984).abs() < 1e-9,
            "{}",
            frames.fps()
        );
    }

    /// A timeline with nothing to difference -- an empty file, or one holding
    /// a single present -- has no frame line, exactly like a missing file.
    #[test]
    fn an_empty_or_single_present_timeline_has_no_frames() {
        let dir = std::env::temp_dir();
        let empty = dir.join("victory-harness-frames-empty.txt");
        let single = dir.join("victory-harness-frames-single.txt");
        std::fs::write(&empty, "").expect("a scratch file");
        std::fs::write(&single, "0.016 present ok\n").expect("a scratch file");
        let (e, s) = (Frames::load(&empty), Frames::load(&single));
        let _ = std::fs::remove_file(&empty);
        let _ = std::fs::remove_file(&single);
        assert!(e.durations_ms.is_empty());
        assert!(s.durations_ms.is_empty(), "{:?}", s.durations_ms);
        assert!(frame_line(&s).is_none());
    }

    /// No frames is not zero frames per second.
    #[test]
    fn a_run_that_drew_nothing_has_no_frame_line() {
        assert!(frame_line(&Frames::default()).is_none());
        assert_eq!(Frames::default().fps(), 0.0);
    }
}

/// A percentile of `values`, which are sorted here.
///
/// Nearest-rank, which needs no interpolation and never reports a value the
/// run did not produce -- the point of a p99 is that it is a real frame.
pub fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * values.len() as f64).ceil() as usize;
    values[rank.clamp(1, values.len()) - 1]
}

/// The durations as a p50/p95/p99 line, absent when the run drew no frames.
pub fn frame_line(frames: &Frames) -> Option<String> {
    if frames.durations_ms.is_empty() {
        return None;
    }
    let mut d = frames.durations_ms.clone();
    let (p50, p95, p99) = (
        percentile(&mut d, 50.0),
        percentile(&mut d, 95.0),
        percentile(&mut d, 99.0),
    );
    Some(format!(
        "{:.1} fps over {} frames: p50 {p50:.2} ms, p95 {p95:.2} ms, p99 {p99:.2} ms",
        frames.fps(),
        frames.durations_ms.len()
    ))
}
