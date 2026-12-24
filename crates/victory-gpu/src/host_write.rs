//! Writing a few bytes of title memory without `process_vm_writev`.
//!
//! w215 (`docs/status/mmap-lock-r2-2026-12-20.md`): `dxr_zero` zeroes the 64-byte header of every
//! acceleration-structure destination at the title's own `BuildRaytracingAccelerationStructureBatched`
//! / rehydrate / copy calls, on the job threads, with `process_vm_writev`: 17.7k calls that wrote and
//! 13.3k that were refused (a protected page) in a 120 s run. Each takes `mmap_read_lock` for the
//! page walk and so queues behind every `mmap` / `munmap` / `mprotect` writer, and the title's thread
//! slept in `process_vm_rw` for 0.5 s over 5-6 stalls at a time.
//!
//! A store of whole 8-byte words through the host's fault-safe store ([`set_fault_safe_write64`]; the
//! loader's probe, a fault at which the signal handler recovers *before* the title's fault path) needs
//! no lock for a present page, and a page that is not writable (not mapped, `PROT_NONE`, read-only,
//! protected by the VRAM tiles or the device-memory trap) answers false with nothing written, as
//! `process_vm_writev` (no `FOLL_FORCE`) does. Anything that is not a multiple of 8 bytes at an
//! 8-aligned address, no registered store or `VICTORY_STORE_DIRECT=0` takes the kernel call.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static STORE: OnceLock<fn(u64, u64) -> bool> = OnceLock::new();

/// Registers the host's fault-safe 8-byte store (the first registration stays).
pub fn set_fault_safe_write64(store: fn(u64, u64) -> bool) {
    let _ = STORE.set(store);
}

static DIRECT: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);

pub(crate) fn counts() -> [(&'static str, u64); 3] {
    [("direct", DIRECT.load(Relaxed)), ("refused", REFUSED.load(Relaxed)), ("fallback", FALLBACK.load(Relaxed))]
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_STORE_DIRECT").is_ok_and(|v| v.trim() == "0");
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

/// The most bytes written word by word (a header; a big write is the kernel's).
const MOST: usize = 256;

/// Stores `bytes` at `at` word by word through `store`; `None` when the shape is not words.
/// The first refused word ends it (false): a header lies in one page, so the first decides.
#[inline]
pub(crate) fn via(store: impl Fn(u64, u64) -> bool, at: u64, bytes: &[u8]) -> Option<bool> {
    if bytes.is_empty() || bytes.len() > MOST || !bytes.len().is_multiple_of(8) || !at.is_multiple_of(8) {
        return None;
    }
    for (k, w) in bytes.chunks_exact(8).enumerate() {
        let word = u64::from_le_bytes(w.try_into().expect("8 bytes"));
        if !store(at + 8 * k as u64, word) {
            return Some(false);
        }
    }
    Some(true)
}

/// Writes `bytes` at `at` with the fault-safe store; `None` when it does not apply (the caller
/// asks the kernel).
#[inline]
pub(crate) fn write_small(at: u64, bytes: &[u8]) -> Option<bool> {
    if !enabled() {
        return None;
    }
    let Some(&store) = STORE.get() else {
        FALLBACK.fetch_add(1, Relaxed);
        return None;
    };
    let done = via(store, at, bytes);
    match done {
        Some(true) => DIRECT.fetch_add(1, Relaxed),
        Some(false) => REFUSED.fetch_add(1, Relaxed),
        None => FALLBACK.fetch_add(1, Relaxed),
    };
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;

    #[test]
    fn a_header_is_written_word_by_word_in_order() {
        let log = Mutex::new(Vec::new());
        let ok = via(|a, v| { log.lock().push((a, v)); true }, 0x1000, &[0u8; 64]);
        assert_eq!(ok, Some(true));
        let log = log.lock();
        assert_eq!(log.len(), 8);
        assert_eq!(log[0], (0x1000, 0));
        assert_eq!(log[7].0, 0x1038);
    }

    #[test]
    fn a_refused_first_word_stops_the_write() {
        let calls = Mutex::new(0);
        let ok = via(|_, _| { *calls.lock() += 1; false }, 0x1000, &[0u8; 64]);
        assert_eq!(ok, Some(false));
        assert_eq!(*calls.lock(), 1, "no more stores to a page that refused the first");
    }

    #[test]
    fn a_shape_that_is_not_words_is_the_kernels() {
        assert_eq!(via(|_, _| true, 0x1004, &[0u8; 8]), None, "unaligned");
        assert_eq!(via(|_, _| true, 0x1000, &[0u8; 12]), None, "not a whole word");
        assert_eq!(via(|_, _| true, 0x1000, &[0u8; 512]), None, "too big");
        assert_eq!(via(|_, _| true, 0x1000, &[]), None);
    }

    #[test]
    fn the_words_carry_the_bytes_little_endian() {
        let seen = Mutex::new(0u64);
        via(|_, v| { *seen.lock() = v; true }, 0x1000, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(*seen.lock(), 0x0807_0605_0403_0201);
    }
}
