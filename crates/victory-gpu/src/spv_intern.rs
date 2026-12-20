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

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

/// A SPIR-V module's bytes, shared.
pub(crate) type Spv = Arc<[u8]>;

static TABLE: Mutex<Option<HashMap<u128, Spv>>> = Mutex::new(None);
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
    let key = xxhash_rust::xxh3::xxh3_128(bytes);
    ASKED.fetch_add(bytes.len() as u64, Relaxed);
    let mut table = TABLE.lock();
    let table = table.get_or_insert_with(HashMap::new);
    if let Some(have) = table.get(&key).filter(|h| h.len() == bytes.len()) {
        return Arc::clone(have);
    }
    let made: Spv = Arc::from(bytes);
    KEPT.fetch_add(bytes.len() as u64, Relaxed);
    table.insert(key, Arc::clone(&made));
    made
}

/// `spv_intern.*` for the counters file: bytes asked for against bytes held.
fn fields(out: &mut Vec<(String, u64)>) {
    let (asked, kept) = totals();
    out.push(("spv_intern.asked_bytes".into(), asked));
    out.push(("spv_intern.kept_bytes".into(), kept));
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
}
