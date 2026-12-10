//! Release after migrate (`VICTORY_DEVMEM_RELEASE=1`): once a granule's bytes are in VRAM and
//! nothing on the GPU side can still name its host pages, the host pages are punched out of the
//! backing memfd. VRAM then holds the only copy; a CPU touch faults, [`Executor::on_fault`] writes
//! the bytes back into fresh pages (`readback` repopulates the hole) and unprotects the views.
//!
//! Order matters and is what the tests pin: promote (views PROT_NONE, upload, publish) -> a GPU
//! mark is taken -> after `quiet_ticks` ticks and once the mark is reached (no submission recorded
//! against the old host window can still read it: a punched page reads as zeros) -> `Host::unpin`
//! (no GPU import still pins the pages: a punch under a pin frees nothing and leaves the import
//! showing stale pages) -> `Host::punch`.

use super::*;

/// What release asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelCfg {
    pub enabled: bool,
    /// Ticks a granule must have been resident in VRAM (no CPU touch, i.e. still `Vram`).
    pub quiet_ticks: u64,
    /// Most bytes released at once (`VICTORY_DEVMEM_RELEASE_MAX_MIB`).
    pub max_bytes: u64,
    /// Neighbouring released granules brought home on the same fault (0 = one granule at a time).
    pub faultback_run: u64,
    /// Ticks a refused `unpin` is retried before the run is given up (kept in VRAM, host pages kept).
    pub retries: u32,
    /// `VICTORY_DEVMEM_RELEASE_TEX=1`: textures (image-backed granules) may be released too.
    pub tex: bool,
}

impl Default for RelCfg {
    fn default() -> Self {
        RelCfg { enabled: false, quiet_ticks: 5, max_bytes: 4 << 30, faultback_run: 8, retries: 30, tex: false }
    }
}

impl RelCfg {
    /// `VICTORY_DEVMEM_RELEASE` (`1` = on), `_RELEASE_QUIET`, `_RELEASE_MAX_MIB`, `_RELEASE_AHEAD`.
    pub fn parse(get: &dyn Fn(&str) -> Option<String>) -> RelCfg {
        let d = RelCfg::default();
        let num = |k: &str| get(k).and_then(|v| v.trim().parse::<u64>().ok());
        RelCfg {
            enabled: get("VICTORY_DEVMEM_RELEASE").is_some_and(|v| v.trim() == "1"),
            quiet_ticks: num("VICTORY_DEVMEM_RELEASE_QUIET").unwrap_or(d.quiet_ticks),
            max_bytes: num("VICTORY_DEVMEM_RELEASE_MAX_MIB").map_or(d.max_bytes, |m| m << 20),
            faultback_run: num("VICTORY_DEVMEM_RELEASE_AHEAD").unwrap_or(d.faultback_run),
            retries: d.retries,
            tex: get("VICTORY_DEVMEM_RELEASE_TEX").is_some_and(|v| v.trim() == "1"),
        }
    }
}

/// A promoted piece waiting to be released.
pub(super) struct Pending {
    pub va: u64,
    pub len: u64,
    pub mark: Mark,
    pub tick: u64,
    pub tries: u32,
}

impl<H: Host> Executor<H> {
    /// Maximal runs of `va..end` whose granules are in VRAM and not released yet.
    fn unreleased_runs(&self, va: u64, end: u64) -> Vec<(u64, u64)> {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for g in (va / GRANULE)..end.div_ceil(GRANULE) {
            if self.coh.state(g) != State::Vram || self.released.contains(&g) {
                continue;
            }
            let (s, e) = (g * GRANULE, (g + 1) * GRANULE);
            match runs.last_mut() {
                Some(r) if r.1 == s => r.1 = e,
                _ => runs.push((s, e)),
            }
        }
        runs
    }

    pub(super) fn release_tick(&mut self) {
        if !self.rel.enabled || self.coh.disabled() {
            return;
        }
        for mut p in std::mem::take(&mut self.pending) {
            if self.ticks < p.tick + self.rel.quiet_ticks || !self.host.reached(&mut p.mark) {
                self.pending.push(p);
                continue;
            }
            let mut blocked = false;
            for (s, e) in self.unreleased_runs(p.va, p.va + p.len) {
                let room = self.rel.max_bytes.saturating_sub(self.stats.released_bytes) / GRANULE * GRANULE;
                let len = (e - s).min(room);
                if len < e - s {
                    self.stats.release_over_cap += 1;
                }
                if len == 0 {
                    continue;
                }
                let e = s + len;
                self.host.exclude(s, len);
                if !self.host.unpin(s, len) {
                    blocked = true;
                    continue;
                }
                if self.host.punch(s, len).is_err() {
                    self.stats.release_failed += 1;
                    continue;
                }
                for g in (s / GRANULE)..(e / GRANULE) {
                    self.released.insert(g);
                }
                self.stats.released_granules += len / GRANULE;
                self.stats.released_bytes += len;
            }
            if blocked {
                p.tries += 1;
                if p.tries >= self.rel.retries {
                    self.stats.release_blocked += 1;
                    for (s, e) in self.unreleased_runs(p.va, p.va + p.len) {
                        self.host.include(s, e - s);
                    }
                } else {
                    self.pending.push(p);
                }
            }
        }
    }

    pub fn released_granules(&self) -> usize {
        self.released.len()
    }

    pub fn is_released(&self, va: u64) -> bool {
        self.released.contains(&(va / GRANULE))
    }

    /// Whether any granule of `start..end` is released: an image made from that title memory
    /// must not be evicted (its VRAM copy of the *source* is the only one; see design 4.3).
    pub fn released_overlaps(&self, start: u64, end: u64) -> bool {
        if end <= start {
            return false;
        }
        self.released.range(start / GRANULE..end.div_ceil(GRANULE)).next().is_some()
    }
}
