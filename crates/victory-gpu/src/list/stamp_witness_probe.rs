//! Diagnostics of the slot witnesses that change no stamp (both off by default):
//!
//! - `VICTORY_WITNESS_RUN_PROBE=1`: how often a run-stamped view (`nomemo_const` / `nomemo_placed`: no memo entry to make a
//!   witness from) is met a second time in the same frame on the same thread, by the digest of its 32 bytes. A witness made
//!   from the whole-stamp result could only ever skip those repeats; w219 had 18.7M such visits against 6.6M records and
//!   ~1.5 skips per record for the memo-made kind, and the per-draw constant view is new every time, so the repeat rate
//!   bounds what a run witness is worth (`run_seen`, `run_repeat`).
//! - `VICTORY_WITNESS_CENSUS=1`: which tables the title's fill hook announced (`table_fill::fill_gen_at`): only a
//!   announced table's slots are marked transient, so the indexed heap slots (45 % of w219's slot visits) may be the slots of
//!   tables the hook never saw (`fill_tables`, `nofill_tables`, `nofill_indexed`).

use std::cell::RefCell;

fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0")
}

#[cold]
fn init_flag(slot: &std::sync::atomic::AtomicU8, name: &str) -> bool {
    let on = flag(name);
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[inline]
pub(super) fn run_probe() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_flag(&ON, "VICTORY_WITNESS_RUN_PROBE"),
    }
}

#[inline]
pub(super) fn census() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_flag(&ON, "VICTORY_WITNESS_CENSUS"),
    }
}

const TAGS: usize = 4096;

thread_local! {
    static SEEN: RefCell<Box<[u64; TAGS]>> = RefCell::new(Box::new([0; TAGS]));
}

/// Notes a sight of the run-stamped view whose slot digest is `digest` in `frame`: `true` when this thread saw the same
/// digest in this frame already (a direct-mapped tag table: a collision forgets, so repeats are a lower bound).
pub(super) fn seen_again(digest: u64, frame: u64) -> bool {
    let tag = (digest ^ frame.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
    SEEN.with(|s| {
        let slot = &mut s.borrow_mut()[(tag >> 40) as usize % TAGS];
        let again = *slot == tag;
        *slot = tag;
        again
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeat_is_seen_in_its_frame_only() {
        assert!(!seen_again(0xabcd_ef01_2345_6789, 7));
        assert!(seen_again(0xabcd_ef01_2345_6789, 7));
        assert!(!seen_again(0xabcd_ef01_2345_6789, 8), "another frame is a first sight");
        assert!(!seen_again(0x1111, 8));
    }
}
