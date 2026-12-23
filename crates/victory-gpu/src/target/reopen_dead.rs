//! A descriptor whose image was retired because its memory changed is stamped again.
//!
//! b13 (2026-12-12): static world surfaces sampled black albedo. A placed
//! texture the title streams into (DirectStorage `memory_written`) is marked
//! dirty; its heap descriptors keep their words, so nothing looks at them again;
//! 16 frames later [`super::residency::reclaim_dead_targets`] retired the image
//! ("never re-bound since") and `RetiredTarget` set every Set 1 slot it held
//! back to the stand-in `(0,0,0,0)`, for good (41k such retires in b13; only an
//! LRU eviction asked the heap to stamp the descriptors again). The same happens
//! to the *other* descriptors of a texture when one stamp finds it stale and
//! retires it. Here the retire asks for the owners (`list::heap_owners`) to be
//! stamped again, so the next scan makes the image from the memory as it is now.
//! `VICTORY_REOPEN_DEAD=0` = the old behaviour.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static KEYS: AtomicU64 = AtomicU64::new(0);
static SLOTS: AtomicU64 = AtomicU64::new(0);

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_REOPEN_DEAD").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Asks the heap to stamp again the descriptors of each retired texture in `keys`;
/// answers how many descriptor slots were asked for.
pub(crate) fn reopen(keys: &[usize]) -> usize {
    if !enabled() || keys.is_empty() {
        return 0;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let slots: usize = keys.iter().map(|&k| crate::list::heap_owners::reopen_for(k as u64)).sum();
    KEYS.fetch_add(keys.len() as u64, Relaxed);
    SLOTS.fetch_add(slots as u64, Relaxed);
    slots
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("reopen_dead.keys".to_owned(), KEYS.load(Relaxed)));
    out.push(("reopen_dead.slots".to_owned(), SLOTS.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retired_textures_slots_are_asked_for_once() {
        let _serial = crate::test_serial::lock();
        let tex = 0x7100_0000_0040u64;
        crate::list::heap_owners::note(0x5000, tex);
        crate::list::heap_owners::note(0x5020, tex);
        assert_eq!(reopen(&[tex as usize, 0x7100_0000_9999]), 2);
        assert_eq!(reopen(&[tex as usize]), 0, "taken once");
        assert_eq!(reopen(&[]), 0);
    }
}
