//! Running a capture's streams one at a time, safely.
//!
//! - Before a stream, every indirect record it reads is checked in the
//!   replay's own copy of title memory ([`check_args`]). An absurd record (the
//!   title's transient ring reused before the capture read it: `wcap-2`
//!   submission 68 hung the GPU on `indexCount` 1.2e9) is replaced by the bytes
//!   the capture kept at submission (`Meta::host_args`) when those are sane;
//!   otherwise the command is dropped and named in the report.
//! - After a stream, its timeline value must be reached within a hard bound
//!   ([`wait_bounded`], `VICTORY_REPLAY_STREAM_MS`, default 1000): a stream that
//!   does not finish stops the replay with its index, before anything else is
//!   submitted.

use std::collections::{BTreeSet, HashMap};
use std::time::{Duration, Instant};

use victory_vulkan::capture::CmdRec;
use victory_vulkan::capture::args::{self, Kind};
use victory_vulkan::capture::model::HostArgs;

/// Writable bytes of captured memory, by the capture's `(buffer, offset)`.
pub(crate) trait Mem {
    fn bytes(&mut self, buffer: u64, offset: u64, len: u64) -> Option<&mut [u8]>;
}

/// The replay's mappings of captured memory: `(captured buffer, offset, len, host pointer)`.
pub(crate) struct Hosts(pub Vec<(u64, u64, u64, usize)>, pub Option<super::memory_dl::DeviceLocal>);

impl Hosts {
    /// Writes the ranges handed out back to device-local memory (`VICTORY_REPLAY_DEVICE_LOCAL`); a
    /// no-op for imported memory, which the GPU reads where the host wrote it.
    pub(crate) fn flush(&mut self) {
        if let Some(dl) = self.1.as_mut() {
            dl.flush(&self.0);
        }
    }
}

impl Mem for Hosts {
    fn bytes(&mut self, buffer: u64, offset: u64, len: u64) -> Option<&mut [u8]> {
        let region = self.0.iter().position(|(b, o, l, _)| *b == buffer && offset >= *o && offset + len <= o + l)?;
        let (_, start, _, p) = self.0[region];
        if let Some(dl) = self.1.as_mut() {
            // SAFETY: as below.
            let host = unsafe { std::slice::from_raw_parts_mut((p + (offset - start) as usize) as *mut u8, len as usize) };
            dl.pull(region, offset - start, host);
        }
        // SAFETY: the mapping is the replay's own, `len` bytes from `offset` lie inside it (checked
        // above), and the GPU is idle on it: the previous stream was waited for.
        Some(unsafe { std::slice::from_raw_parts_mut((p + (offset - start) as usize) as *mut u8, len as usize) })
    }
}

/// What the checks did over a replay.
#[derive(Default, Debug)]
pub(crate) struct Fixes {
    pub checked: usize,
    pub restored: usize,
    /// One line per dropped command.
    pub dropped: Vec<String>,
}

/// The kept argument bytes, by `(submission, command)`.
pub(crate) fn snapshots(host: &[HostArgs]) -> HashMap<(u32, u32), &HostArgs> {
    host.iter().map(|h| ((h.submission, h.command), h)).collect()
}

fn preview(kind: Kind, bytes: &[u8]) -> String {
    let w: Vec<u32> = bytes.chunks_exact(4).take(kind.stride() as usize / 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    format!("{w:?}")
}

/// Checks (and where it can, restores) the indirect records submission `si` reads; answers the
/// command indices to leave out.
pub(crate) fn check_args(
    si: usize,
    sub: &[CmdRec],
    mem: &mut dyn Mem,
    kept: &HashMap<(u32, u32), &HostArgs>,
    fixes: &mut Fixes,
) -> BTreeSet<usize> {
    let mut drop = BTreeSet::new();
    for (ci, rec) in sub.iter().enumerate() {
        let Some((kind, buffer, offset, count)) = args::of(rec) else { continue };
        fixes.checked += 1;
        let len = kind.stride() * u64::from(count.max(1));
        let Some(now) = mem.bytes(buffer, offset, len) else {
            drop.insert(ci);
            fixes.dropped.push(format!("submission {si} command {ci} {}: its {len} argument bytes are in no captured range", rec.name()));
            continue;
        };
        if !args::any_absurd(kind, now) {
            continue;
        }
        let was = preview(kind, now);
        match kept.get(&(si as u32, ci as u32)) {
            Some(h) if h.bytes.len() as u64 == len && !args::any_absurd(kind, &h.bytes) => {
                now.copy_from_slice(&h.bytes);
                fixes.restored += 1;
            }
            other => {
                drop.insert(ci);
                let why = if other.is_some() { "kept bytes absurd too" } else { "no bytes kept at submission" };
                fixes.dropped.push(format!("submission {si} command {ci} {}: arguments {was} are absurd, {why}; dropped", rec.name()));
            }
        }
    }
    drop
}

/// The stream bound (`VICTORY_REPLAY_STREAM_MS`, default 1000 ms).
pub(crate) fn stream_bound() -> Duration {
    Duration::from_millis(std::env::var("VICTORY_REPLAY_STREAM_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000))
}

/// How long a stream that ran past the bound is still waited for before anything is torn
/// down (`VICTORY_REPLAY_DRAIN_MS`, default 10,000 ms).
pub(crate) fn drain_grace() -> Duration {
    Duration::from_millis(std::env::var("VICTORY_REPLAY_DRAIN_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000))
}

/// What a stream past the bound did in the grace that followed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Late {
    /// It finished, this long after the bound: memory may be freed now.
    Finished(Duration),
    /// Still on the GPU: nothing it can touch may be freed, unmapped or destroyed. `rp-w3`
    /// returned at the bound, dropped its imported windows under a running stream and the
    /// front end's next write faulted (Xid 31 FAULT_PDE, 0.5 s after the bound).
    Running,
}

/// After [`wait_bounded`] gave up: waits up to `grace` more before the caller may tear down.
pub(crate) fn drain(completed: &mut dyn FnMut() -> Result<u64, String>, value: u64, grace: Duration) -> Late {
    match wait_bounded(completed, value, grace) {
        Ok(after) => Late::Finished(after),
        Err(_) => Late::Running,
    }
}

/// The five slowest streams (or `--split` pieces), from `(microseconds, name)` pairs, on one line.
pub(crate) fn slowest(times: &[(u128, String)]) -> String {
    let mut t = times.to_vec();
    t.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let top: Vec<String> = t.iter().take(5).map(|(us, si)| format!("{si} {:.1} ms", *us as f64 / 1e3)).collect();
    format!("slowest streams (submit to completion): {}", if top.is_empty() { "none".to_owned() } else { top.join(", ") })
}

/// Polls `completed` until it reaches `value`, at most `bound`.
pub(crate) fn wait_bounded(completed: &mut dyn FnMut() -> Result<u64, String>, value: u64, bound: Duration) -> Result<Duration, String> {
    let began = Instant::now();
    loop {
        let at = completed()?;
        if at >= value {
            return Ok(began.elapsed());
        }
        if began.elapsed() >= bound {
            return Err(format!("timeline at {at}, wanted {value}, after {} ms", bound.as_millis()));
        }
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Points ring slot 62 (`VICTORY_PTR_CHECK`'s table header) at this process's table: the
/// captured slices hold the capturing process's, which no captured range covers (`wcap-2`: 0x44c0000
/// in all 4,393 slices). Only when the capture ran with the guard on (`env`), else slot 62 is the
/// title's. Answers how many slices moved.
pub(crate) fn restamp_guard(
    env: &std::collections::BTreeMap<String, String>,
    recorded: Option<u64>,
    ring: &mut [u8],
    now: Option<u64>,
) -> Result<usize, String> {
    use victory_vulkan::capture::slots;
    let guarded = env.get("VICTORY_PTR_CHECK").is_none_or(|v| !v.is_empty() && v != "0");
    if !guarded {
        return Ok(0);
    }
    let Some(old) = slots::captured_table(recorded, ring) else { return Ok(0) };
    let new = now.ok_or("the capture ran with the pointer guard and this replay has no guard table (VICTORY_PTR_CHECK=0?)")?;
    Ok(if old == new { 0 } else { slots::restamp(ring, victory_vulkan::pipeline::POINTER_CHECK_SLOT, old, new) })
}

/// Points ring slot 61 (`VICTORY_MESH_PROBE`'s counter buffer) at this process's buffer, or at
/// nothing (0: a probed program then counts nothing). The captured slices hold the capturing
/// process's buffer address (when it probed) or a slice serial (stamping): a probed program
/// replayed over either would write device memory this process never made. Slot 61 is never the
/// title's (roots end below the resource heap slot 60). Answers how many slices changed.
pub(crate) fn restamp_probe(ring: &mut [u8], now: Option<u64>) -> usize {
    victory_vulkan::capture::slots::set_all(ring, victory_vulkan::mesh_probe::SLOT, now.unwrap_or(0))
}

/// `"a..b"` (both ends included) or `"n"`.
pub(crate) fn parse_streams(text: &str) -> Result<(usize, usize), String> {
    let num = |s: &str| s.trim().parse::<usize>().map_err(|_| format!("--streams {text:?}: expected A..B or N"));
    match text.split_once("..") {
        Some((a, b)) => {
            let (a, b) = (num(a)?, num(b.trim_start_matches('='))?);
            if a > b {
                return Err(format!("--streams {text:?}: {a} is after {b}"));
            }
            Ok((a, b))
        }
        None => num(text).map(|n| (n, n)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Flat(Vec<u8>);
    impl Mem for Flat {
        fn bytes(&mut self, buffer: u64, offset: u64, len: u64) -> Option<&mut [u8]> {
            (buffer == 1).then_some(())?;
            self.0.get_mut(offset as usize..(offset + len) as usize)
        }
    }

    fn rec(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// `wcap-2` submission 68's shape: an indexed draw whose memory was reused for floats.
    #[test]
    fn an_absurd_record_is_restored_from_submission_or_dropped_and_named() {
        let _serial = crate::test_serial::lock();
        let garbage = rec(&[1_217_943_553, 1_097_859_072, 1_155_825_041, 1_124_702_082, 1_078_750_740]);
        let sane = rec(&[36, 2, 0, 0, 0]);
        let mut mem = Flat([garbage.clone(), garbage.clone(), sane.clone()].concat());
        let draw = |o| CmdRec::DrawIndirect { buffer: 1, offset: o, count: 1, indexed: true };
        let sub = vec![draw(0), CmdRec::Dispatch { x: 1, y: 1, z: 1 }, draw(20), draw(40), draw(4096)];
        let kept = vec![HostArgs { submission: 68, command: 0, title: 0, stride: 20, bytes: sane.clone() }];
        let mut fixes = Fixes::default();
        let drop = check_args(68, &sub, &mut mem, &snapshots(&kept), &mut fixes);
        assert_eq!(drop, BTreeSet::from([2, 4]), "{fixes:?}");
        assert_eq!((fixes.checked, fixes.restored), (4, 1));
        assert_eq!(&mem.0[..20], sane.as_slice(), "the kept bytes are written back");
        assert_eq!(&mem.0[20..40], garbage.as_slice(), "a dropped draw's memory is left alone");
        assert!(fixes.dropped[0].contains("submission 68 command 2") && fixes.dropped[0].contains("1217943553"), "{:?}", fixes.dropped);
        assert!(fixes.dropped[1].contains("no captured range"));
    }

    #[test]
    fn a_stream_that_never_finishes_is_stopped_at_the_bound() {
        let _serial = crate::test_serial::lock();
        let mut stuck = || Ok(68u64);
        let e = wait_bounded(&mut stuck, 69, Duration::from_millis(20)).unwrap_err();
        assert!(e.contains("timeline at 68, wanted 69"), "{e}");
        let mut done = || Ok(69u64);
        assert!(wait_bounded(&mut done, 69, Duration::from_millis(20)).is_ok());
    }

    #[test]
    fn a_stream_past_the_bound_is_drained_before_teardown() {
        let _serial = crate::test_serial::lock();
        let mut calls = 0;
        let mut slow = || {
            calls += 1;
            Ok(if calls > 3 { 190u64 } else { 189 })
        };
        assert!(matches!(drain(&mut slow, 190, Duration::from_millis(200)), Late::Finished(_)));
        let mut hung = || Ok(189u64);
        assert_eq!(drain(&mut hung, 190, Duration::from_millis(10)), Late::Running, "a hung stream frees nothing");
        let mut lost = || Err::<u64, _>("device lost".to_owned());
        assert_eq!(drain(&mut lost, 190, Duration::from_millis(10)), Late::Running, "an unknown timeline counts as running");
    }

    #[test]
    fn stream_ranges_parse() {
        let _serial = crate::test_serial::lock();
        assert_eq!(parse_streams("0..68"), Ok((0, 68)));
        assert_eq!(parse_streams("3..=5"), Ok((3, 5)));
        assert_eq!(parse_streams("7"), Ok((7, 7)));
        assert!(parse_streams("9..2").is_err());
        assert!(parse_streams("x").is_err());
    }
}

#[cfg(test)]
mod guard_tests {
    use std::collections::BTreeMap;

    use victory_vulkan::pipeline::{PARAMETERS_SLICE_BYTES, POINTER_CHECK_SLOT};

    use super::restamp_guard;

    fn ring(v: u64, slices: usize) -> Vec<u8> {
        let mut r = vec![0u8; slices * PARAMETERS_SLICE_BYTES as usize];
        for s in r.chunks_exact_mut(PARAMETERS_SLICE_BYTES as usize) {
            let at = POINTER_CHECK_SLOT as usize * 8;
            s[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        r
    }

    #[test]
    fn the_guard_header_follows_the_replay_only_when_the_capture_was_guarded() {
        let _serial = crate::test_serial::lock();
        let mut r = ring(0x44c_0000, 5);
        assert_eq!(restamp_guard(&BTreeMap::new(), None, &mut r, Some(0x9_0000)), Ok(5), "default: guard on");
        assert_eq!(victory_vulkan::capture::slots::most_common(&r, POINTER_CHECK_SLOT), Some(0x9_0000));
        let off = BTreeMap::from([("VICTORY_PTR_CHECK".to_owned(), "0".to_owned())]);
        let mut r = ring(0x44c_0000, 5);
        assert_eq!(restamp_guard(&off, None, &mut r, Some(0x9_0000)), Ok(0), "guard off: slot 62 is the title's");
        assert!(restamp_guard(&BTreeMap::new(), Some(0x44c_0000), &mut ring(0x44c_0000, 1), None).is_err());
    }
}
