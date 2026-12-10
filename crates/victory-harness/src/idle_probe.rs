//! `--idle-probe 5,15,30`: how much anonymous memory the child holds and does
//! not touch. At the run's midpoint the probe writes `1` to
//! `/proc/<pid>/clear_refs` (clears the *referenced/accessed* bits only), then
//! at +N s reads `smaps` and sums `Anonymous - Referenced` per class: pages
//! nobody read or wrote in those N seconds.
//!
//! Value 1, never 4: 4 clears the soft-dirty bits, which `devmem` may use to
//! track the title's writes. Clearing the accessed bits does perturb page-aging
//! (the kernel's reclaim sees every page as cold once), harmless on a machine
//! that is not swapping. memfd-backed mappings (XMem pages and the ranges we
//! import from them) and files are excluded: only anonymous memory counts.

use std::path::Path;
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
/// glibc arenas are `HEAP_MAX_SIZE` (64 MiB) aligned and at most that big.
const ARENA: u64 = 64 << 20;

/// Anonymous and idle (anonymous, unreferenced) kB of one class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bytes {
    pub anon: u64,
    pub idle: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Classes {
    /// The title's `VirtualAlloc`/commit heaps (plain anonymous memory).
    pub title_anon: Bytes,
    pub mimalloc: Bytes,
    /// glibc arenas and `[heap]` (an alignment heuristic: NVIDIA and compiler threads).
    pub arenas: Bytes,
}

/// One reading, `after_s` seconds after the bits were cleared.
#[derive(Clone, Debug, PartialEq)]
pub struct Idle {
    pub after_s: u64,
    pub classes: Classes,
}

/// Sums a `smaps` text by class (kB -> bytes).
pub fn classify(smaps: &str) -> Classes {
    let mut out = Classes::default();
    // The current mapping: (class index, anonymous kB), None = excluded.
    let mut cur: Option<(u8, u64)> = None;
    for line in smaps.lines() {
        let mut f = line.split_whitespace();
        let Some(first) = f.next() else { continue };
        if let Some((lo, hi)) = first.split_once('-')
            && let (Ok(start), Ok(end)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16))
            && let Some(perms) = f.next().filter(|p| p.len() == 4)
        {
            let path = f.skip(3).collect::<Vec<_>>().join(" ");
            cur = if path.contains("mimalloc") {
                Some((1, 0))
            } else if path == "[heap]" || (path.is_empty() && perms == "rw-p" && start % ARENA == 0 && end - start <= ARENA) {
                Some((2, 0))
            } else if path.is_empty() || path.starts_with("[anon") {
                Some((0, 0))
            } else {
                None // files, memfds, stacks, vdso
            };
            continue;
        }
        let Some((class, anon)) = cur.as_mut() else { continue };
        let kb = |v: Option<&str>| v.and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) << 10;
        match first {
            "Anonymous:" => *anon = kb(f.next()),
            "Referenced:" => {
                let referenced = kb(f.next());
                let b = match class {
                    0 => &mut out.title_anon,
                    1 => &mut out.mimalloc,
                    _ => &mut out.arenas,
                };
                b.anon += *anon;
                b.idle += anon.saturating_sub(referenced);
            }
            _ => {}
        }
    }
    out
}

/// Arms at a time, then reads at each offset.
pub struct Probe {
    offsets: Vec<u64>,
    arm_at: Duration,
    armed: Option<Instant>,
    pub done: Vec<Idle>,
}

impl Probe {
    /// `arm_at`: how far into the run to clear the bits (the `--for` midpoint).
    pub fn new(offsets: &[u64], arm_at: Duration) -> Probe {
        let mut offsets = offsets.to_vec();
        offsets.sort_unstable();
        offsets.dedup();
        Probe { offsets, arm_at, armed: None, done: Vec::new() }
    }

    pub fn active(&self) -> bool {
        !self.offsets.is_empty()
    }

    /// Call every poll with the run's elapsed time.
    pub fn tick(&mut self, pid: u32, elapsed: Duration) {
        if !self.active() || self.done.len() >= self.offsets.len() {
            return;
        }
        let Some(armed) = self.armed else {
            if elapsed >= self.arm_at && std::fs::write(format!("/proc/{pid}/clear_refs"), "1").is_ok() {
                self.armed = Some(Instant::now());
            }
            return;
        };
        let want = self.offsets[self.done.len()];
        if armed.elapsed() >= Duration::from_secs(want)
            && let Ok(text) = std::fs::read_to_string(Path::new(&format!("/proc/{pid}/smaps")))
        {
            self.done.push(Idle { after_s: want, classes: classify(&text) });
        }
    }
}

/// `5,15,30` -> seconds.
pub fn parse_offsets(spec: &str) -> Result<Vec<u64>, String> {
    spec.split(',').map(|s| s.trim().parse::<u64>().map_err(|_| format!("--idle-probe wants whole seconds like 5,15,30, not `{s}`"))).collect()
}

pub fn mib(b: u64) -> u64 {
    b / MIB
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMAPS: &str = "\
7f0000000000-7f0004000000 rw-p 00000000 00:00 0 \nAnonymous:         10240 kB\nReferenced:         2048 kB\n\
200000000000-200040000000 rw-p 00000000 00:00 0 [anon:mimalloc]\nAnonymous:        524288 kB\nReferenced:       131072 kB\n\
7f1000000000-7f1100000000 rw-p 00000000 00:00 0 \nAnonymous:       1048576 kB\nReferenced:       1000000 kB\n\
7f2000000000-7f2000100000 rw-s 00000000 00:01 5 /memfd:victory-xmem (deleted)\nAnonymous:             0 kB\nReferenced:       900000 kB\n\
7f3000000000-7f3000200000 r-xp 00000000 08:01 7 /usr/lib/libc.so\nAnonymous:             0 kB\nReferenced:          100 kB\n\
55d000000000-55d000100000 rw-p 00000000 00:00 0 [heap]\nAnonymous:          1024 kB\nReferenced:          1024 kB\n";

    #[test]
    fn idle_is_anonymous_minus_referenced_per_class() {
        let c = classify(SMAPS);
        // The first mapping is 64 MiB aligned and 64 MiB long: an arena. The 4 GiB one is title anon.
        assert_eq!(c.arenas, Bytes { anon: (10240 + 1024) << 10, idle: 8192 << 10 });
        assert_eq!(c.mimalloc, Bytes { anon: 524_288 << 10, idle: 393_216 << 10 });
        assert_eq!(c.title_anon, Bytes { anon: 1_048_576 << 10, idle: 48_576 << 10 });
    }

    #[test]
    fn offsets_parse() {
        assert_eq!(parse_offsets("5, 15,30"), Ok(vec![5, 15, 30]));
        assert!(parse_offsets("5,x").is_err());
    }

    #[test]
    fn a_probe_with_no_offsets_does_nothing() {
        let mut p = Probe::new(&[], Duration::ZERO);
        p.tick(std::process::id(), Duration::from_secs(99));
        assert!(!p.active() && p.done.is_empty());
    }
}
