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

#[derive(Debug, Default)]
pub struct Watch {
    pub ceiling_mib: u64,
    last: Option<Instant>,
    pub card_peak: u64,
    pub own_peak: u64,
    /// Why it stopped the run.
    pub breach: Option<String>,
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

    /// Called every poll; asks `nvidia-smi` once per [`EVERY`].
    pub fn tick(&mut self, pid: u32) -> bool {
        if !self.on() || self.last.is_some_and(|t| t.elapsed() < EVERY) {
            return false;
        }
        self.last = Some(Instant::now());
        let card = crate::vram::now().map(|v| v.used);
        let own = crate::gpu_strikes::nvidia_smi(&["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
            .and_then(|o| own_of(&String::from_utf8_lossy(&o.stdout), pid));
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
