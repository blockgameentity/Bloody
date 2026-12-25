//! `VICTORY_SHARED_COUNTERS` (default on, `=0` = the one counter of `raybin.rs`): every small counter the title's
//! compute programs add to is served from VRAM.
//!
//! **The price (gate G27, RTX 4090).** One `buffer_atomic_add` a workgroup on a counter in system memory costs 28 ns, one
//! after the other, whatever the counter (53 us for 2,560 groups, 402 for 14,400, 1,675 for 57,600); in video memory the
//! same dispatches take 3, 9 and 31 us. The counters stayed in system memory because their 64 KiB page also holds
//! indirect arguments (`vram_tiles_args.rs`): w276 logs 52, 64, 88, 4, 128 and 80 bytes, all
//! `host.not_promoted ... reason=indirect_args`. `CS_MaterialTilesInitial`, 14,400 groups with one add each, went from
//! 191 us (w47) to 590 (w220..w276): 399 us, the gate's figure. 91 programs of a frame add to such counters, 9.7 ms.
//!
//! **What this adds to the small shadows of `vram_shadow.rs`** (their coherence rules are unchanged): the programs
//! below propose every range of 4 bytes to 1 KiB they write; six of them also their 16..256 KiB ranges (as trapped
//! "medium" shadows). A list recorded before a counter moved holds the old address: `stamp_trace` puts the new one in
//! when the list is issued, for every compute table that names a watched range. It looks at tables only while a counter may
//! move ([`armed`]): from its first sighting (at least `_DELAY_MS` before the move) until [`AFTER_MS`] after it, so a
//! settled scene pays one load of a word a dispatch.
//!
//! **Not covered**, as for tiles and large shadows: a graphics table, a bindless heap record or indirect arguments
//! recorded before the move and issued after it read the old copy once.
//!
//! Counters `vram_shadow.shared.{sighted,watched,armed}`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, OnceLock};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

/// The compute programs of w276's frames that have a buffer atomic (console code), by hash prefix, sorted.
pub(super) const KERNELS: &str = "\
     01de77a8,05a5cd9c,0c9f3d9e,0dcec482,0dd93c5a,0ec65b01,0f82c700,10c8e11b,12349d67,1436802b,151fe94a,19010d6e,199d6777,\
     19f092b5,1cb2c442,20319d6f,23423dfb,2bca053e,2f302729,30de849c,394150c6,3971f541,3ae8718a,3d66a6f4,3e239f11,3f197610,\
     3f37ec3d,3f425c44,4641096a,4f426e1f,50a0587a,525ed3d4,52ca6a87,53295aef,5c2aea34,5c96e78c,5ead1561,6397c5b9,667cc1a5,\
     682e3ecc,68fd7d30,6e91a64c,7428c920,78fea531,7a724c7f,7b819595,7de70a3e,81f80da3,8301c3da,88b0aa88,88fdebee,8bc3d516,\
     8ec5cd4c,92747d83,92ceac99,935274b5,947e0722,9c6a0916,9ca8a3e7,9cf2499b,9ff509f9,a638b583,ac4497d1,b2c93c42,b45e2f7f,\
     b6242075,b8eb4c35,ba9a2f0c,bc21738c,be6a7e38,c174a0d8,c4ffafd0,c92ddcce,ca099b3f,caf49d50,ce0eee49,d0719b77,d523a49e,\
     d7afc2a7,d90c6caa,d9653f9c,db0805b2,e72257ea,ebd0f308,ec3e6dbf,ee0e9720,f154ff53,f2c83cc9,f5ee6f5f,f8e9acf4,fc788baf";
/// Programs whose 16..256 KiB atomic targets are worth a trapped shadow too (w276: `host.cooling`, one dispatch a frame,
/// 65,540 to 233,280 bytes; `fc788baf` six a frame).
const MEDIUM_KERNELS: &str = "19f092b5,3ae8718a,3f425c44,4f426e1f,7de70a3e,fc788baf";

/// How long after a move lists recorded before it may still be issued.
const AFTER_MS: u64 = 2_000;
/// Watched ranges kept; a title has tens.
const WATCH_MOST: usize = 512;

/// Whether the preset applies.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHARED_COUNTERS").is_none_or(|v| v != "0") && super::raybin::enabled())
}

/// The preset's value of `name` (an explicit variable wins, `raybin::var`).
pub(super) fn preset(name: &str) -> Option<&'static str> {
    Some(match name {
        "VICTORY_VRAM_SHADOW_SMALL" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_MIN" => "4",
        "VICTORY_VRAM_SHADOW_SMALL_MAX_KIB" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_KERNELS" => KERNELS,
        "VICTORY_VRAM_SHADOW_SMALL_REFRESH" => "1",
        "VICTORY_VRAM_SHADOW_SMALL_CAP" => "128",
        "VICTORY_VRAM_SHADOW_MEDIUM" => "1",
        "VICTORY_VRAM_SHADOW_MEDIUM_KERNELS" => MEDIUM_KERNELS,
        "VICTORY_REPAIR_SMALL_STAMP" => "1",
        "VICTORY_REPAIR_SMALL_BYTES" => "watched",
        "VICTORY_REPAIR_SMALL_KERNELS" => "*",
        _ => return None,
    })
}

static UNTIL: AtomicU64 = AtomicU64::new(0);
static SIGHTED: AtomicU64 = AtomicU64::new(0);
/// `(start, end)` of every range proposed as a small shadow, sorted by start. Never shrinks: a range may move again.
static WATCH: LazyLock<ArcSwap<Vec<(u64, u64)>>> = LazyLock::new(Default::default);
static WRITE: Mutex<()> = Mutex::new(());

fn arm(ms: u64) {
    UNTIL.fetch_max(super::bans::now_ms().saturating_add(ms).max(1), Relaxed);
}

/// Whether a counter may move soon or moved just now: the tables recorded now are looked at.
#[inline]
pub(crate) fn armed() -> bool {
    let until = UNTIL.load(Relaxed);
    until != 0 && super::bans::now_ms() < until
}

fn insert(all: &[(u64, u64)], start: u64, end: u64) -> Option<Vec<(u64, u64)>> {
    if all.len() >= WATCH_MOST || all.contains(&(start, end)) {
        return None;
    }
    let mut v = all.to_vec();
    let at = v.partition_point(|&r| r < (start, end));
    v.insert(at, (start, end));
    Some(v)
}

fn contains(all: &[(u64, u64)], start: u64, end: u64) -> bool {
    // Ranges of at most 1 KiB: only those that start within the last KiB can hold `start`.
    let lo = all.partition_point(|r| r.0 + 1024 < start);
    all[lo..].iter().take_while(|r| r.0 <= start).any(|r| end <= r.1)
}

/// `[start, start + len)` was proposed as a small shadow; it may be made once `delay_ms` have passed.
pub(super) fn sighted(start: u64, len: u64, delay_ms: u64) {
    if !enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
    SIGHTED.fetch_add(1, Relaxed);
    {
        let _one = WRITE.lock();
        if let Some(v) = insert(&WATCH.load(), start, start + len) {
            WATCH.store(std::sync::Arc::new(v));
        }
    }
    // The watch is published first: a table recorded while armed is compared with it.
    arm(delay_ms + AFTER_MS);
}

/// A move happened (or is about to): the lists recorded so far are still to come.
pub(super) fn moving() {
    if enabled() {
        arm(AFTER_MS);
    }
}

/// Whether `[start, start + len)` lies in a watched range.
#[inline]
pub(crate) fn watches(start: u64, len: u64) -> bool {
    contains(&WATCH.load(), start, start.saturating_add(len))
}

fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("sighted", SIGHTED.load(Relaxed)), ("watched", WATCH.load().len() as u64), ("armed", u64::from(armed()))] {
        out.push((format!("vram_shadow.shared.{n}"), v));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lists_are_sorted_prefixes_and_hold_the_first_counter() {
        for list in [KERNELS, MEDIUM_KERNELS] {
            let v: Vec<&str> = list.split(',').collect();
            assert!(v.iter().all(|h| h.len() == 8 && h.bytes().all(|b| b.is_ascii_hexdigit())), "{list}");
            assert!(v.windows(2).all(|w| w[0] < w[1]));
        }
        assert!(KERNELS.contains(super::super::raybin::KERNEL));
        assert!(MEDIUM_KERNELS.split(',').all(|h| KERNELS.contains(h)));
    }

    #[test]
    fn a_view_is_watched_only_inside_a_range() {
        let mut all = Vec::new();
        for (s, e) in [(0x5000, 0x5058), (0x1000, 0x1400), (0x1010, 0x1014), (0x5058, 0x505c)] {
            all = insert(&all, s, e).unwrap();
        }
        assert!(all.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(insert(&all, 0x5000, 0x5058), None);
        for (s, e, want) in [
            (0x5000, 0x5058, true),
            (0x5004, 0x5008, true),
            (0x5000, 0x505c, false),
            (0x5058, 0x505c, true),
            (0x13fc, 0x1400, true),
            (0x1020, 0x1030, true),
            (0x0ffc, 0x1004, false),
            (0x1400, 0x1404, false),
            (0x4000, 0x4004, false),
        ] {
            assert_eq!(contains(&all, s, e), want, "{s:#x}..{e:#x}");
        }
    }
}
