//! Reading a few bytes of title memory (a value-wait label) without `process_vm_readv`.
//!
//! w212 (`docs/status/mmap-lock-2026-12-20.md`): the submit thread slept in `process_vm_rw` 27 times for
//! 0.3-3.2 s inside `submit.value_hold` / `submit.plan`. `process_vm_readv` pins the remote page
//! with `mmap_read_lock`, so one call queues behind any `mmap` / `munmap` / `mprotect` writer, and the
//! submission reads ~4 labels per wait (38k waits in the run), `VALUE_WAITS` held across them.
//!
//! A label read of 8 bytes or less is a plain load instead: the host registers a fault-safe 8-byte load
//! ([`set_fault_safe_read64`]; the loader's probe, whose fault the signal handler recovers before the
//! title's own fault path, so a page the VRAM tiles or the device-memory trap protect answers `None`
//! and never parks the thread). A present page needs no lock at all. Where the load answers `None`
//! (not mapped, protected) or no host registered one, the old `process_vm_readv` answers as before.
//! `VICTORY_VALUE_READ_DIRECT=0` always asks the kernel.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static LOAD: OnceLock<fn(u64) -> Option<u64>> = OnceLock::new();

/// Registers the host's fault-safe 8-byte load (the first registration stays).
pub fn set_fault_safe_read64(load: fn(u64) -> Option<u64>) {
    let _ = LOAD.set(load);
}

/// Reads answered by the direct load, and those that fell back to the kernel call.
static DIRECT: crate::sharded::Sharded = crate::sharded::Sharded::new();
static FALLBACK: AtomicU64 = AtomicU64::new(0);

pub(crate) fn counts() -> [(&'static str, u64); 2] {
    [("direct", DIRECT.get()), ("fallback", FALLBACK.load(Relaxed))]
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_VALUE_READ_DIRECT").is_ok_and(|v| v.trim() == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// `buf.len()` (at most 8) bytes at `at` through `load`, as the 8-aligned word that holds them;
/// `None` when they do not fit one word or the load faults.
#[inline]
pub(crate) fn via(load: impl Fn(u64) -> Option<u64>, at: u64, buf: &mut [u8]) -> Option<()> {
    let base = at & !7;
    let off = (at - base) as usize;
    if buf.is_empty() || off + buf.len() > 8 {
        return None;
    }
    let word = load(base)?.to_le_bytes();
    buf.copy_from_slice(&word[off..off + buf.len()]);
    Some(())
}

/// Fills `buf` (at most 8 bytes) from title memory at `at`; false if it is unreadable. The direct
/// load first, the kernel's answer for what it cannot read.
#[inline]
pub(crate) fn read_value(at: u64, buf: &mut [u8]) -> bool {
    if enabled()
        && let Some(load) = LOAD.get()
        && via(load, at, buf).is_some()
    {
        DIRECT.add(1);
        return true;
    }
    FALLBACK.fetch_add(1, Relaxed);
    crate::host_os::read_own_memory(at, buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_inside_one_word_is_cut_from_it() {
        let word = 0x8877_6655_4433_2211u64;
        let mut four = [0u8; 4];
        assert!(via(|a| (a == 0x1000).then_some(word), 0x1004, &mut four).is_some());
        assert_eq!(four, [0x55, 0x66, 0x77, 0x88]);
        let mut eight = [0u8; 8];
        assert!(via(|_| Some(word), 0x2000, &mut eight).is_some());
        assert_eq!(u64::from_le_bytes(eight), word);
    }

    #[test]
    fn a_value_across_two_words_or_a_faulting_load_answers_none() {
        let mut eight = [0u8; 8];
        assert!(via(|_| Some(0), 0x1004, &mut eight).is_none(), "straddles two words");
        let mut four = [0u8; 4];
        assert!(via(|_| None, 0x1000, &mut four).is_none(), "the load faulted");
        assert!(via(|_| Some(0), 0x1000, &mut []).is_none());
    }
}
