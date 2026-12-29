//! `VICTORY_TILE_NO_HITCH=1` policy for `vram_shadow`:
//! 1. Guest CPU stores (`Cause::Cpu { write: true, .. }`) become permanent `Kind::Hard` bans on the
//!    first hit, eliminating the ban-expiry -> re-shadow -> re-fault -> synchronous readback loop
//!    (`0x73916c4d00`, `0x73077f0680`, `0x730857c700`).
//! 2. After 2 distinct guest CPU stores in the same `(len, start >> 28)` 256 MiB arena family, future
//!    siblings of that exact `(len, region)` are refused preemptively (`0x73915ad800+1144064`,
//!    `0x730877c700+2097152`, `0x7307875000+2097152`, `0x7308601000+2097152`).
//! 3. Cross-system handoff refuses ranges containing any granule struck by a guest CPU write fault
//!    in `vram_tiles` (`0x73915a0000` inside `0x73915ad800+1144064`).
//! 4. Concurrent CPU faults on an already-demoting/aborted shadow skip duplicate WARN logs.

use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};

use super::bans::Kind;
use super::coherence::Cause;
use super::home::Life;

/// 256 MiB region bucket for `(len, region)` sibling family quarantine.
pub(super) const REGION_SHIFT: u32 = 28;
/// Distinct stored ranges in one `(len, region)` family before preemptive quarantine.
pub(super) const FAMILY_STRIKES: usize = 2;
const MAX_FAMILIES: usize = 1024;

#[derive(Default)]
pub(super) struct FamilyBook {
    seen: FxHashMap<(u64, u64), smallvec::SmallVec<[u64; 4]>>,
    quarantined: FxHashSet<(u64, u64)>,
}

impl FamilyBook {
    #[inline]
    fn key(start: u64, len: u64) -> (u64, u64) {
        (len, start >> REGION_SHIFT)
    }

    pub(super) fn note_store(&mut self, start: u64, len: u64) -> bool {
        if len == 0 || start < 0x10000 {
            return false;
        }
        let k = Self::key(start, len);
        if self.quarantined.contains(&k) {
            return false;
        }
        if self.seen.len() >= MAX_FAMILIES && !self.seen.contains_key(&k) {
            self.seen.clear();
        }
        let starts = self.seen.entry(k).or_default();
        if !starts.contains(&start) && starts.len() < FAMILY_STRIKES + 1 {
            starts.push(start);
        }
        if starts.len() >= FAMILY_STRIKES {
            self.quarantined.insert(k);
            return true;
        }
        false
    }

    pub(super) fn is_quarantined(&self, start: u64, len: u64) -> bool {
        self.quarantined.contains(&Self::key(start, len))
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
            region = format_args!("{:#x}", start >> REGION_SHIFT),
            "VICTORY_TILE_NO_HITCH: quarantined shadow sibling family after repeated CPU stores"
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

        // 2. Sibling family `(len, start >> 28)` quarantines 3rd buffer in same 256 MiB arena.
        note_store_fault(0x73916c4d00, 1_144_064, true, false);
        assert!(!blocked(0x73915ad800, 1_144_064, false));
        note_store_fault(0x73917dc200, 1_144_064, true, false);
        assert!(blocked(0x73915ad800, 1_144_064, true));
        // Same length in a different 256 MiB region stays eligible.
        assert!(!blocked(0x73a15ad800, 1_144_064, false));
        // Different length in the same 256 MiB region stays eligible.
        assert!(!blocked(0x73915ad800, 2_097_152, false));

        // Replays 2 MiB `0x75885` family from both logs.
        note_store_fault(0x73077f0680, 2_097_152, true, false);
        note_store_fault(0x730857c700, 2_097_152, true, false);
        assert!(blocked(0x730877c700, 2_097_152, false));
        assert!(blocked(0x7307875000, 2_097_152, false));
        assert!(blocked(0x7308601000, 2_097_152, false));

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
