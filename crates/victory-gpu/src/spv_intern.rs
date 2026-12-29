//! SPIR-V bytes kept for the frame dump and the frame capture, one copy per distinct module.
//!
//! With `VICTORY_FRAME_DUMP`, `VICTORY_CAPTURE` or `VICTORY_DROP_SHADER_BYTES=0` every pipeline
//! part keeps the bytes of its stages, every linked pipeline clones them again, and the frame
//! dump's pipeline table clones them once more for the fast link and once for the optimised
//! relink: p2-hair's mimalloc heap was 2250 MiB at 40 s against 1496 MiB in a plain load
//! (w145), ~750 MiB of SPIR-V held by ~940 pipelines that mostly share their vertex and pixel
//! modules. A module is now stored once, shared by `Arc`, keyed by a 128-bit hash of its bytes
//! (two modules with the same hash name different retyped inputs apart, so the hash is of the
//! bytes, not of the shader's name).
//!
//! Under `VICTORY_RECLAIM_ZERO=1` the table stores `Weak<[u8]>` instead of strong `Arc<[u8]>`:
//! live duplicates still share one allocation, and modules whose pipelines/callers are dropped
//! are actually freed back to the allocator instead of staying pinned forever (`r200-native4k-3200`
//! pinned 256 MiB in `spv_intern.kept_bytes` at t=40 alone).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

/// A SPIR-V module's bytes, shared.
pub(crate) type Spv = Arc<[u8]>;

const SWEEP_MIN_CAPACITY: usize = 256;
const SWEEP_INSERT_INTERVAL: u64 = 128;

enum Entry {
    Strong(Spv),
    Weak { weak: Weak<[u8]>, len: usize },
}

#[derive(Default)]
struct InternTable {
    map: HashMap<u128, Entry>,
    inserts_since_sweep: u64,
    dead_swept: u64,
    freed_bytes: u64,
}

impl InternTable {
    fn intern(&mut self, bytes: &[u8], key: u128, weak_mode: bool) -> (Spv, bool) {
        if let Some(entry) = self.map.get(&key) {
            match entry {
                Entry::Strong(have) if have.len() == bytes.len() => {
                    return (Arc::clone(have), false);
                }
                Entry::Weak { weak, len } if *len == bytes.len() => {
                    if let Some(have) = weak.upgrade() {
                        return (have, false);
                    }
                }
                _ => {}
            }
        }
        let made: Spv = Arc::from(bytes);
        let replaced = self.map.insert(
            key,
            if weak_mode {
                Entry::Weak { weak: Arc::downgrade(&made), len: bytes.len() }
            } else {
                Entry::Strong(Arc::clone(&made))
            },
        );
        if let Some(Entry::Weak { weak, len }) = replaced
            && weak.strong_count() == 0
        {
            self.dead_swept += 1;
            self.freed_bytes += len as u64;
        }
        if weak_mode {
            self.inserts_since_sweep += 1;
            if self.inserts_since_sweep >= SWEEP_INSERT_INTERVAL {
                self.inserts_since_sweep = 0;
                self.reclaim_dead();
            }
        }
        (made, true)
    }

    /// Drops dead `Weak` entries and shrinks spare hash-map capacity.
    /// Returns `(entries_removed, bytes_reclaimed)`.
    fn reclaim_dead(&mut self) -> (usize, u64) {
        let mut removed = 0usize;
        let mut freed = 0u64;
        self.map.retain(|_, entry| match entry {
            Entry::Strong(_) => true,
            Entry::Weak { weak, len } => {
                if weak.strong_count() == 0 {
                    removed += 1;
                    freed += *len as u64;
                    false
                } else {
                    true
                }
            }
        });
        if removed > 0 {
            self.dead_swept += removed as u64;
            self.freed_bytes += freed;
        }
        if self.map.capacity() >= SWEEP_MIN_CAPACITY && self.map.capacity() > self.map.len().saturating_mul(4) {
            self.map.shrink_to_fit();
        }
        (removed, freed)
    }

    fn live_bytes(&self) -> u64 {
        self.map
            .values()
            .filter_map(|e| match e {
                Entry::Strong(s) => Some(s.len() as u64),
                Entry::Weak { weak, len } => (weak.strong_count() > 0).then_some(*len as u64),
            })
            .sum()
    }
}

static TABLE: Mutex<Option<InternTable>> = Mutex::new(None);
static ASKED: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);

/// The shared empty module (nothing is kept).
pub(crate) fn empty() -> Spv {
    static E: std::sync::OnceLock<Spv> = std::sync::OnceLock::new();
    Arc::clone(E.get_or_init(|| Arc::from(Vec::new())))
}

/// `bytes` as a shared module; the second ask for the same bytes costs a hash and a clone of the `Arc`.
pub(crate) fn intern(bytes: &[u8]) -> Spv {
    if bytes.is_empty() {
        return empty();
    }
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| crate::counters::register_provider(fields));
    let key = if bytes.len() >= victory_blood::xxh3_fast::XXH3_128_MIN_BYTES && victory_blood::xxh3_fast::enabled() {
        victory_blood::xxh3_fast::xxh3_128_raw(bytes)
    } else {
        xxhash_rust::xxh3::xxh3_128(bytes)
    };
    ASKED.fetch_add(bytes.len() as u64, Relaxed);
    let weak_mode = victory_core::pagecache::reclaim_zero();
    let mut table = TABLE.lock();
    let (made, inserted) = table.get_or_insert_with(InternTable::default).intern(bytes, key, weak_mode);
    if inserted {
        KEPT.fetch_add(bytes.len() as u64, Relaxed);
    }
    made
}

/// Reclaims dead weak entries from the global SPIR-V intern table and shrinks spare buckets.
#[allow(dead_code)]
pub(crate) fn reclaim_dead() -> (usize, u64) {
    TABLE.lock().as_mut().map_or((0, 0), InternTable::reclaim_dead)
}

/// `spv_intern.*` for the counters file: bytes asked for against bytes held.
fn fields(out: &mut Vec<(String, u64)>) {
    let (asked, kept) = totals();
    out.push(("spv_intern.asked_bytes".into(), asked));
    out.push(("spv_intern.kept_bytes".into(), kept));
    if victory_core::pagecache::reclaim_zero() {
        let (live, swept, freed) = TABLE.lock().as_ref().map_or((0, 0, 0), |t| (t.live_bytes(), t.dead_swept, t.freed_bytes));
        out.push(("spv_intern.weak_mode".into(), 1));
        out.push(("spv_intern.live_bytes".into(), live));
        out.push(("spv_intern.dead_swept".into(), swept));
        out.push(("spv_intern.freed_bytes".into(), freed));
    }
}

/// `(bytes asked for, bytes kept)`: what a copy per ask would have held against what is held.
pub(crate) fn totals() -> (u64, u64) {
    (ASKED.load(Relaxed), KEPT.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_bytes_share_one_allocation_and_different_bytes_do_not() {
        let a = intern(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let b = intern(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let c = intern(&[1, 2, 3, 4, 5, 6, 7, 9]);
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &c));
        assert_eq!(&*c, &[1, 2, 3, 4, 5, 6, 7, 9]);
    }

    #[test]
    fn nothing_kept_is_one_shared_empty_module() {
        assert!(Arc::ptr_eq(&intern(&[]), &empty()));
        assert!(empty().is_empty());
    }

    #[test]
    fn a_thousand_pipelines_over_forty_modules_hold_forty_copies() {
        let (asked0, kept0) = totals();
        let modules: Vec<Vec<u8>> = (0..40u8).map(|m| (0..4096u32).map(|i| (i as u8) ^ m ^ 0xa5).collect()).collect();
        let mut held = Vec::new();
        for pipeline in 0..1000usize {
            held.push((intern(&modules[pipeline % 40]), intern(&modules[(pipeline * 7) % 40])));
        }
        let (asked, kept) = totals();
        assert_eq!(kept - kept0, 40 * 4096);
        assert_eq!(asked - asked0, 2000 * 4096);
        assert!(Arc::ptr_eq(&held[0].0, &held[40].0));
    }

    #[test]
    fn weak_mode_deduplicates_live_and_frees_dropped_modules() {
        let mut table = InternTable::default();
        let modules: Vec<Vec<u8>> = (0..32u8).map(|m| vec![m ^ 0x5a; 4096]).collect();
        let mut live = Vec::new();
        for m in &modules {
            let key = xxhash_rust::xxh3::xxh3_128(m);
            let (first, ins1) = table.intern(m, key, true);
            let (second, ins2) = table.intern(m, key, true);
            assert!(ins1 && !ins2);
            assert!(Arc::ptr_eq(&first, &second));
            live.push(first);
        }
        assert_eq!(table.live_bytes(), 32 * 4096);
        assert_eq!(table.reclaim_dead(), (0, 0));

        // Drop all 32 modules: weak table must free all 128 KiB.
        drop(live);
        assert_eq!(table.live_bytes(), 0);
        assert_eq!(table.reclaim_dead(), (32, 32 * 4096));
        assert_eq!(table.map.len(), 0);
        assert_eq!((table.dead_swept, table.freed_bytes), (32, 32 * 4096));

        // Re-interning the same bytes after free creates a fresh entry cleanly.
        let key0 = xxhash_rust::xxh3::xxh3_128(&modules[0]);
        let (fresh, ins) = table.intern(&modules[0], key0, true);
        assert!(ins);
        assert_eq!(&*fresh, modules[0].as_slice());
        assert_eq!(table.live_bytes(), 4096);
    }

    #[test]
    fn weak_mode_auto_sweeps_and_shrinks_after_insert_interval() {
        let mut table = InternTable::default();
        for i in 0..300u64 {
            let bytes = i.to_le_bytes();
            let key = xxhash_rust::xxh3::xxh3_128(&bytes);
            let _ = table.intern(&bytes, key, true);
            // Immediately dropped: becomes dead.
        }
        assert!(table.dead_swept > 0, "periodic sweep removes dead entries automatically");
        assert!(table.freed_bytes >= table.dead_swept * 8);
        assert!(table.map.len() < 128);
    }
}
