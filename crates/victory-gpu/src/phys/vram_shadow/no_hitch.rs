//! `VICTORY_TILE_NO_HITCH=1` policy for `vram_shadow`:
//! 1. Guest CPU stores (`Cause::Cpu { write: true, .. }`) become permanent `Kind::Hard` bans on the
//!    first hit, eliminating the ban-expiry -> re-shadow -> re-fault -> synchronous readback loop
//!    (`0x73916c4d00`, `0x73077f0680`, `0x730857c700`).
//! 2. After 2 distinct guest CPU stores in the same `len` and tight address neighborhood
//!    (margin = `len.clamp(1 MiB, 4 MiB)`, cluster gap = `2 * margin`), future siblings inside
//!    that tight interval `[min_start - margin, max_start + len + margin)` are refused
//!    preemptively (`0x73915ad000+1144064`, `0x73916c4500+1144064`, `0x73917dba00+1144064`;
//!    `0x730786e680+2097152`, `0x7307a6e680+2097152`), without blocking unrelated buffers across
//!    a 256 MiB arena (`start >> 28`).
//! 3. Cross-system handoff refuses ranges containing any granule struck by a guest CPU write fault
//!    in `vram_tiles` (`0x73915a0000` inside `0x73915ad800+1144064`).
//! 4. Concurrent CPU faults on an already-demoting/aborted shadow skip duplicate WARN logs.

use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;

use super::bans::Kind;
use super::coherence::Cause;
use super::home::Life;

/// Minimum/maximum neighborhood margin around a repeated-store cluster (replaces the old
/// 256 MiB `start >> 28` bucket that collateral-blocked unrelated buffers across an entire arena).
pub(super) const NEIGHBORHOOD_MIN_MARGIN: u64 = 1 << 20;
pub(super) const NEIGHBORHOOD_MAX_MARGIN: u64 = 4 << 20;
/// Distinct stored ranges in one tight `(len, neighborhood)` cluster before preemptive quarantine.
pub(super) const FAMILY_STRIKES: usize = 2;
const MAX_FAMILIES: usize = 1024;
const MAX_SEEN_PER_LEN: usize = 16;
const MAX_CLUSTERS_PER_LEN: usize = 8;

/// Quarantine margin on each side of a cluster of length `len`: `len.clamp(1 MiB, 4 MiB)`.
/// For 1.09 MiB (`1_144_064`) buffers this yields a ~4.4 MiB cluster (58× narrower than 256 MiB);
/// for 2 MiB buffers this yields an 8 MiB cluster (32× narrower than 256 MiB).
#[inline]
pub(super) fn neighborhood_margin(len: u64) -> u64 {
    len.clamp(NEIGHBORHOOD_MIN_MARGIN, NEIGHBORHOOD_MAX_MARGIN)
}

/// Maximum distance between two offending `start` addresses to form one tight sibling cluster.
#[inline]
pub(super) fn cluster_gap(len: u64) -> u64 {
    neighborhood_margin(len).saturating_mul(2)
}

#[derive(Default)]
pub(super) struct FamilyBook {
    seen: FxHashMap<u64, smallvec::SmallVec<[u64; 4]>>,
    quarantined: FxHashMap<u64, smallvec::SmallVec<[(u64, u64); 2]>>,
}

impl FamilyBook {
    pub(super) fn note_store(&mut self, start: u64, len: u64) -> bool {
        if len == 0 || start < 0x10000 {
            return false;
        }
        let margin = neighborhood_margin(len);
        let gap = cluster_gap(len);
        if let Some(clusters) = self.quarantined.get_mut(&len) {
            for &mut (lo, hi) in clusters.iter_mut() {
                if start >= lo && start < hi {
                    return false;
                }
            }
        }
        if self.seen.len() >= MAX_FAMILIES && !self.seen.contains_key(&len) {
            self.seen.clear();
        }
        let starts = self.seen.entry(len).or_default();
        if let Some(&mate) = starts.iter().find(|&&s| s != start && s.abs_diff(start) <= gap) {
            let lo = start.min(mate).saturating_sub(margin);
            let hi = start.max(mate).saturating_add(len).saturating_add(margin);
            let clusters = self.quarantined.entry(len).or_default();
            if clusters.len() >= MAX_CLUSTERS_PER_LEN {
                clusters.remove(0);
            }
            clusters.push((lo, hi));
            return true;
        }
        if !starts.contains(&start) {
            if starts.len() >= MAX_SEEN_PER_LEN {
                starts.remove(0);
            }
            starts.push(start);
        }
        false
    }

    pub(super) fn is_quarantined(&self, start: u64, len: u64) -> bool {
        self.quarantined
            .get(&len)
            .is_some_and(|clusters| clusters.iter().any(|&(lo, hi)| start >= lo && start < hi))
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.seen.clear();
        self.quarantined.clear();
    }
}

static FAMILIES: RwLock<Option<FamilyBook>> = RwLock::new(None);
static ANY_FAMILY: AtomicBool = AtomicBool::new(false);

static HARD_STORE_BANS: AtomicU64 = AtomicU64::new(0);
static FAMILIES_QUARANTINED: AtomicU64 = AtomicU64::new(0);
static FAMILY_BLOCKED: AtomicU64 = AtomicU64::new(0);
static TILE_FAULT_BLOCKED: AtomicU64 = AtomicU64::new(0);
static DEDUP_FAULT_LOGS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn enabled() -> bool {
    crate::phys::vram_tiles::written::no_hitch::enabled()
}

/// Ban kind for a shadow demotion cause (`Kind::Hard` on guest CPU stores when `VICTORY_TILE_NO_HITCH=1`).
#[inline]
pub(super) fn ban_kind(cause: Cause) -> Kind {
    match cause {
        Cause::Cpu { write: true, ours: false } if enabled() => {
            HARD_STORE_BANS.fetch_add(1, Relaxed);
            Kind::Hard
        }
        Cause::Cpu { write: true, .. } => Kind::Store,
        _ => Kind::Soft,
    }
}

/// Whether a fault on `life` should emit the `CPU touched a shadowed range` WARN.
#[inline]
pub(super) fn should_log_fault(life: &Life) -> bool {
    if !enabled() {
        return true;
    }
    if life.is_live() {
        return true;
    }
    DEDUP_FAULT_LOGS.fetch_add(1, Relaxed);
    false
}

/// Records a guest CPU store on a shadow range for `(len, region)` sibling quarantine.
pub(super) fn note_store_fault(start: u64, len: u64, write: bool, ours: bool) {
    if !enabled() || !write || ours || len == 0 || start < 0x10000 {
        return;
    }
    let newly = {
        let mut g = FAMILIES.write();
        let b = g.get_or_insert_with(FamilyBook::default);
        let q = b.note_store(start, len);
        if q {
            ANY_FAMILY.store(true, Release);
        }
        q
    };
    if newly {
        FAMILIES_QUARANTINED.fetch_add(1, Relaxed);
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            margin = neighborhood_margin(len),
            "VICTORY_TILE_NO_HITCH: quarantined tight shadow sibling neighborhood after repeated CPU stores"
        );
    }
}

/// Whether `VICTORY_TILE_NO_HITCH` preemptively refuses shadowing `[start, start + len)`.
#[inline]
pub(super) fn blocked(start: u64, len: u64, count: bool) -> bool {
    if !enabled() {
        return false;
    }
    if ANY_FAMILY.load(Acquire) && FAMILIES.read().as_ref().is_some_and(|b| b.is_quarantined(start, len)) {
        if count {
            FAMILY_BLOCKED.fetch_add(1, Relaxed);
        }
        return true;
    }
    if crate::phys::vram_tiles::written::no_hitch::blocks_shadow(start, len) {
        if count {
            TILE_FAULT_BLOCKED.fetch_add(1, Relaxed);
        }
        return true;
    }
    false
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, val) in [
        ("on", u64::from(enabled())),
        ("hard_store_bans", HARD_STORE_BANS.load(Relaxed)),
        ("families_quarantined", FAMILIES_QUARANTINED.load(Relaxed)),
        ("family_blocked", FAMILY_BLOCKED.load(Relaxed)),
        ("tile_fault_blocked", TILE_FAULT_BLOCKED.load(Relaxed)),
        ("dedup_fault_logs", DEDUP_FAULT_LOGS.load(Relaxed)),
    ] {
        out.push((format!("vram_shadow.no_hitch.{name}"), val));
    }
}

#[cfg(test)]
pub(super) fn test_reset() {
    if let Some(b) = FAMILIES.write().as_mut() {
        b.clear();
    }
    ANY_FAMILY.store(false, Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys::vram_shadow::bans::{self, Bans};
    use crate::phys::vram_tiles::written::no_hitch as tiles_nh;

    struct ForceGuard(u8);
    impl ForceGuard {
        fn set(v: u8) -> Self {
            tiles_nh::FORCE.store(v, Release);
            tiles_nh::test_reset();
            test_reset();
            Self(v)
        }
    }
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            tiles_nh::test_reset();
            test_reset();
            tiles_nh::FORCE.store(0, Release);
            let _ = self.0;
        }
    }

    #[test]
    fn hard_ban_sibling_quarantine_and_tile_fault_handoff() {
        let _serial = crate::test_serial::lock();
        let _g = ForceGuard::set(1);

        // 1. Guest CPU store ban is immediately Kind::Hard (no 16 s retry -> re-fault hitch).
        let kind = ban_kind(Cause::Cpu { write: true, ours: false });
        assert_eq!(kind, Kind::Hard);
        let mut b = Bans::default();
        let (s, len) = (0x73916c4d00u64, 1_144_064u64);
        b.add_with(s, s + len, kind, 1000, true, 4000, 4);
        assert!(b.blocks(s, s + len, 10_000_000), "no retry after CPU store");

        // 2. Tight neighborhood quarantine blocks immediate siblings without poisoning a 256 MiB arena.
        note_store_fault(0x73916c4d00, 1_144_064, true, false);
        assert!(!blocked(0x73915ad800, 1_144_064, false));
        note_store_fault(0x73917dc200, 1_144_064, true, false);
        assert!(blocked(0x73915ad800, 1_144_064, true));
        // Unrelated buffer elsewhere in the SAME 256 MiB arena stays eligible!
        assert!(!blocked(0x7394000000, 1_144_064, false));
        // Same length in a different 256 MiB region stays eligible.
        assert!(!blocked(0x73a15ad800, 1_144_064, false));
        // Different length in the same neighborhood stays eligible.
        assert!(!blocked(0x73915ad800, 2_097_152, false));

        // Replays real `r200-w11-rt-warm` 2 MiB offending pair (`0x730786e680`, `0x7307a6e680`):
        // tight 8 MiB cluster blocks immediate ring siblings while leaving distant 2 MiB buffers
        // in the SAME 256 MiB `0x730` arena unblocked!
        note_store_fault(0x730786e680, 2_097_152, true, false);
        assert!(!blocked(0x7307875000, 2_097_152, false));
        // Distant single fault (`0x730857c700`, 13 MiB away) must NOT merge into the 0x7307 cluster.
        note_store_fault(0x730857c700, 2_097_152, true, false);
        assert!(!blocked(0x7307875000, 2_097_152, false));
        assert!(!blocked(0x7308601000, 2_097_152, false));
        // Second fault in the 0x7307 cluster quarantines only its tight neighborhood.
        note_store_fault(0x7307a6e680, 2_097_152, true, false);
        assert!(blocked(0x7307875000, 2_097_152, false));
        assert!(blocked(0x730766e680, 2_097_152, false));
        assert!(!blocked(0x73085fa700, 2_097_152, false), "13.5 MiB away in same 256 MiB arena must stay unblocked");
        assert!(!blocked(0x73087fa700, 2_097_152, false), "15.5 MiB away in same 256 MiB arena must stay unblocked");
        assert!(!blocked(0x730e000000, 2_097_152, false), "distant arena buffer must stay unblocked");
        // Second fault in the 0x7308 cluster quarantines that ring independently.
        note_store_fault(0x730877c700, 2_097_152, true, false);
        assert!(blocked(0x7308601000, 2_097_152, false));
        assert!(!blocked(0x730f000000, 2_097_152, false));
        // Adjacent siblings straddling a 4 MiB boundary still cluster together.
        note_store_fault(0x7317fe0000, 2_097_152, true, false);
        note_store_fault(0x73181e0000, 2_097_152, true, false);
        assert!(blocked(0x73180e0000, 2_097_152, false));
        assert!(!blocked(0x731c000000, 2_097_152, false));

        // 3. Cross-system tile write-fault handoff blocks shadow over `0x73915a0000`.
        let other_len = 524_288u64;
        let struck_va = 0x73915a0000u64;
        assert!(!blocked(struck_va + 0xd800, other_len, false));
        tiles_nh::note_fault(struck_va + 0x100, 0x1450e23ed, true, false);
        assert!(blocked(struck_va + 0xd800, other_len, true));

        // 4. Duplicate fault logging skipped while shadow is already creating/demoting.
        let life = Life::new();
        assert!(!should_log_fault(&life), "creating shadow skips duplicate log");
        assert!(life.go_live());
        assert!(should_log_fault(&life));
        assert!(life.begin_demote());
        assert!(!should_log_fault(&life));
        let _ = bans::now_ms();
    }

    #[test]
    fn off_mode_keeps_shadow_policy_unchanged() {
        let _serial = crate::test_serial::lock();
        let _g = ForceGuard::set(2);
        note_store_fault(0x73916c4d00, 1_144_064, true, false);
        note_store_fault(0x73917dc200, 1_144_064, true, false);
        tiles_nh::note_fault(0x73915a0100, 0x1450e23ed, true, false);
        assert!(!blocked(0x73915ad800, 1_144_064, false));
        assert_eq!(ban_kind(Cause::Cpu { write: true, ours: false }), Kind::Store);
        let life = Life::new();
        assert!(should_log_fault(&life));
    }
}
