//! `--max-vram MiB`: a VRAM ceiling for a running child, like `--max-rss` for host memory. (`--vram`
//! is only the launch-time admission guard of `vram.rs`: it refuses to start on a full card and never
//! looks again.)
//!
//! Every [`EVERY`] the watch asks `nvidia-smi` for the whole card's `memory.used` (the desktop and
//! other apps share it, so this is the number that takes a session down) and for the child's own
//! `used_memory` (`--query-compute-apps`; absent when the driver lists a Vulkan process only under
//! graphics, then the child's own figure stays unknown and only the card is judged). The run stops
//! gracefully, `stopped: past its VRAM ceiling`, when either passes the ceiling. Peaks of both go to
//! the footprint section. Every `nvidia-smi` call has its own 10 s deadline (`gpu_strikes`).

use std::time::{Duration, Instant};

pub const EVERY: Duration = Duration::from_secs(2);
/// How often the kernel log is checked for card-level lines (`journalctl`, not `nvidia-smi`).
const KERNEL_EVERY: Duration = Duration::from_secs(10);

#[derive(Debug, Default)]
pub struct Watch {
    pub ceiling_mib: u64,
    last: Option<Instant>,
    pub card_peak: u64,
    pub own_peak: u64,
    /// Why it stopped the run.
    pub breach: Option<String>,
    /// Set once the card is in trouble (a kernel Xid line, a GPU timeline wait, or an `nvidia-smi`
    /// that stopped answering, which counts as card-level): the watch never queries again.
    pub trouble: Option<String>,
    answered: bool,
    began: Option<Instant>,
    kernel_checked: Option<Instant>,
}

/// `used_memory` of `pid` from `--query-compute-apps=pid,used_memory --format=csv,noheader,nounits`.
pub fn own_of(text: &str, pid: u32) -> Option<u64> {
    text.lines().find_map(|l| {
        let (p, m) = l.split_once(',')?;
        (p.trim().parse::<u32>().ok()? == pid).then(|| m.trim().parse().ok()).flatten()
    })
}

impl Watch {
    pub fn new(ceiling_mib: Option<u64>) -> Watch {
        Watch { ceiling_mib: ceiling_mib.unwrap_or(0), ..Watch::default() }
    }

    pub fn on(&self) -> bool {
        self.ceiling_mib > 0
    }

    /// Feeds one reading; true when the ceiling is passed.
    pub fn observe(&mut self, card_used: Option<u64>, own: Option<u64>) -> bool {
        self.card_peak = self.card_peak.max(card_used.unwrap_or(0));
        self.own_peak = self.own_peak.max(own.unwrap_or(0));
        let over = |v: Option<u64>| v.is_some_and(|v| v > self.ceiling_mib);
        if self.breach.is_none() && (over(card_used) || over(own)) {
            self.breach = Some(format!(
                "card {} MiB, own {} MiB, ceiling {} MiB",
                card_used.map_or("?".into(), |v| v.to_string()),
                own.map_or("?".into(), |v| v.to_string()),
                self.ceiling_mib
            ));
        }
        self.breach.is_some()
    }

    /// Writes the peaks into the footprint (made when the run had none).
    pub fn apply(&self, footprint: &mut Option<crate::footprint::Footprint>) {
        if self.on() {
            let f = footprint.get_or_insert_with(Default::default);
            (f.vram_peak_card, f.vram_peak_own) = (self.card_peak, self.own_peak);
        }
    }

    /// Called every poll; asks `nvidia-smi` (the guarded helper, 10 s deadline) once per [`EVERY`], and
    /// never once the card is in trouble. `gpu_waits`: the child has logged a GPU timeline wait.
    pub fn tick(&mut self, pid: u32, gpu_waits: bool, tail: &parking_lot::Mutex<std::collections::VecDeque<String>>) -> bool {
        let ask = || {
            let card = crate::vram::now().map(|v| v.used);
            let own = crate::gpu_strikes::nvidia_smi(&["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
                .and_then(|o| own_of(&String::from_utf8_lossy(&o.stdout), pid));
            (card, own)
        };
        let kernel = |within: Duration| crate::report::kernel_xid(within);
        // The child's own card-level lines: the one matcher `ab_sides::card_level` also uses after a side.
        let log = || crate::ab_sides::card_level(tail.lock().iter().map(String::as_str), None, 0);
        self.tick_with(gpu_waits, ask, log, kernel)
    }

    /// [`Watch::tick`] with the two outside calls injected, so a test can count them.
    pub fn tick_with(&mut self, gpu_waits: bool, ask: impl FnOnce() -> (Option<u64>, Option<u64>), log: impl FnOnce() -> Option<String>, kernel: impl FnOnce(Duration) -> Option<String>) -> bool {
        if !self.on() || self.trouble.is_some() {
            return self.breach.is_some();
        }
        if self.last.is_some_and(|t| t.elapsed() < EVERY) {
            return false;
        }
        let began = *self.began.get_or_insert_with(Instant::now);
        if gpu_waits {
            self.trouble = Some("the child waits on a GPU timeline value".to_owned());
        } else if let Some(why) = log() {
            self.trouble = Some(format!("card-level line in the child's log: {why}"));
        } else if self.kernel_checked.is_none_or(|t| t.elapsed() >= KERNEL_EVERY) {
            self.kernel_checked = Some(Instant::now());
            if let Some(x) = kernel(began.elapsed() + Duration::from_secs(5)) {
                self.trouble = Some(format!("kernel line during the run: {x}"));
            }
        }
        if self.trouble.is_some() {
            return false;
        }
        self.last = Some(Instant::now());
        let (card, own) = ask();
        if card.is_none() {
            // The helper returns `None` for a timeout as for no `nvidia-smi`; after one answer, silence is card-level.
            if self.answered {
                self.trouble = Some("nvidia-smi did not answer within its 10 s deadline".to_owned());
            }
            return false;
        }
        self.answered = true;
        self.observe(card, own)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_usage_is_found_by_pid() {
        assert_eq!(own_of("111, 500\n222, 8123\n", 222), Some(8123));
        assert_eq!(own_of("111, 500\n", 222), None);
        assert_eq!(own_of("", 1), None);
    }

    #[test]
    fn the_card_or_our_own_figure_trips_the_ceiling_and_peaks_are_kept() {
        let mut w = Watch::new(Some(20000));
        assert!(!w.observe(Some(15000), Some(9000)));
        assert!(!w.observe(Some(19000), None));
        assert!(w.observe(Some(21000), Some(12000)));
        assert_eq!((w.card_peak, w.own_peak), (21000, 12000));
        assert!(w.breach.as_ref().unwrap().contains("card 21000"));
        let mut o = Watch::new(Some(10000));
        assert!(o.observe(Some(5000), Some(11000)));
        assert!(!Watch::new(None).on());
    }
}

#[cfg(test)]
mod trouble_tests {
    use super::*;

    fn watch() -> Watch {
        let mut w = Watch::new(Some(20000));
        w.last = Some(Instant::now() - EVERY * 2);
        w
    }

    #[test]
    fn it_stops_querying_once_trouble_is_flagged() {
        let mut w = watch();
        let mut calls = 0;
        // A GPU timeline wait flags trouble: nvidia-smi is not asked.
        assert!(!w.tick_with(true, || { calls += 1; (Some(1), None) }, || None, |_| None));
        assert_eq!(calls, 0);
        assert!(w.trouble.is_some());
        // And it stays off, however long we wait.
        w.last = Some(Instant::now() - EVERY * 5);
        assert!(!w.tick_with(false, || { calls += 1; (Some(1), None) }, || None, |_| None));
        assert_eq!(calls, 0);
    }

    #[test]
    fn a_kernel_line_flags_trouble_before_the_query() {
        let mut w = watch();
        let mut calls = 0;
        w.tick_with(false, || { calls += 1; (Some(1), None) }, || None, |_| Some("Xid 109".into()));
        assert_eq!(calls, 0);
        assert!(w.trouble.as_deref().unwrap().contains("Xid 109"));
    }

    #[test]
    fn a_smi_that_stops_answering_is_card_level_and_ends_the_queries() {
        let mut w = watch();
        assert!(!w.tick_with(false, || (Some(5000), None), || None, |_| None));
        w.last = Some(Instant::now() - EVERY * 2);
        assert!(!w.tick_with(false, || (None, None), || None, |_| None));
        assert!(w.trouble.as_deref().unwrap().contains("did not answer"));
        let mut calls = 0;
        w.last = Some(Instant::now() - EVERY * 2);
        w.tick_with(false, || { calls += 1; (None, None) }, || None, |_| None);
        assert_eq!(calls, 0);
    }

    #[test]
    fn a_healthy_card_is_queried_and_can_breach() {
        let mut w = watch();
        assert!(w.tick_with(false, || (Some(21000), None), || None, |_| None));
    }
}

#[cfg(test)]
mod log_scan_tests {
    use super::*;

    #[test]
    fn a_card_level_log_line_flags_trouble_and_stops_queries() {
        for line in ["x NVRM can't alloc VA space", "GPU is probably locked", "FAULT_UNBOUND_INST_BLOCK", "TLB invalidation failed", "GSP Timeout", "vkCreateDevice failed", "NVRM: Xid 154"] {
            let tail = parking_lot::Mutex::new(std::collections::VecDeque::from(vec!["fine".to_owned(), line.to_owned()]));
            let mut w = Watch::new(Some(20000));
            let mut calls = 0;
            let log = || crate::ab_sides::card_level(tail.lock().iter().map(String::as_str), None, 0);
            w.tick_with(false, || { calls += 1; (Some(1), None) }, log, |_| None);
            assert_eq!(calls, 0, "{line}");
            assert!(w.trouble.as_deref().unwrap().contains("child's log"), "{line}");
        }
    }

    #[test]
    fn an_ordinary_log_leaves_the_watch_querying() {
        let mut w = Watch::new(Some(20000));
        let mut calls = 0;
        w.tick_with(false, || { calls += 1; (Some(1), None) }, || None, |_| None);
        assert_eq!(calls, 1);
        assert!(w.trouble.is_none());
    }
}
