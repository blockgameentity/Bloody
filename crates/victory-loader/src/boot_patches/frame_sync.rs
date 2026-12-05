//! The main thread's 100 ms wait for a consumer that is not running.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1): once a frame,
//! title-main (+0x5ab12e0) hands one of two buffers of a context
//! (`[+0x9ae9950][id]`, `id` at `+0xaa31c48`) to a consumer, after waiting
//! up to 100 ms (+0x5ab1460) for the consumer to have released the other one
//! (its semaphore, at `*[ctx + 40 * [ctx+0xc8]]`). The result is not
//! looked at: the wait only paces. The consumer is the render thread's
//! end-of-frame (+0x43ae230 → +0x6d8da0 → +0x43a6b40). While the loading
//! screen is up the render thread's loop (+0x1e95040) is parked on a lock
//! another thread holds (`render+0x3ced0`, +0x5594650), so nothing releases
//! either semaphore: every main-thread frame times out at 100 ms, and the
//! loop runs at 7.5 a second (100 ms wait + 33 ms frame). Loading advances
//! with it: from the last loading texture to the prompt took 1.11 s, 8
//! frames of title-main.
//!
//! Here the wait waits 100 ms while the consumer answers, and not at all
//! once two in a row went unanswered; the first one answered (a release,
//! seen by a wait of 0 ms) brings the 100 ms back. A consumer that is slow
//! but running is waited for as the title waits for it; one that is not
//! running is not waited for 100 ms a frame. What follows the wait is the
//! same either way, since the title proceeds on a timeout exactly as on a
//! release.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// The context table (`.data`).
pub const CONTEXTS: usize = 0x9ae9950;
/// The import slot of `WaitForSingleObject`: called through it, the call is
/// traced and timed as the title's own is.
pub const WAIT_IMPORT: usize = 0x6793b20;
/// The title's wait.
pub const TIMEOUT_MS: u32 = 100;
/// Unanswered waits in a row before the waiting stops.
pub const PATIENCE: u32 = 2;

/// The image, set when the patch is applied.
pub(super) static BASE: AtomicUsize = AtomicUsize::new(0);
/// Consecutive full-length waits that timed out. One counter: only
/// title-main runs +0x5ab12e0, for its one context.
static UNANSWERED: AtomicU32 = AtomicU32::new(0);
/// Waits skipped so far (`VICTORY_TIMER_LOG`-style diagnostics, and tests).
pub static SKIPPED: AtomicU32 = AtomicU32::new(0);

/// How long the next wait is, after `unanswered` timeouts in a row.
pub fn timeout_after(unanswered: u32) -> u32 {
    if unanswered >= PATIENCE {
        0
    } else {
        TIMEOUT_MS
    }
}

/// What the counter becomes after a wait of `waited` ms that returned
/// `result` (`WAIT_OBJECT_0` is 0).
pub fn unanswered_after(unanswered: u32, waited: u32, result: u32) -> u32 {
    match (result, waited) {
        (0, _) => 0,
        (_, 0) => unanswered,
        _ => unanswered.saturating_add(1),
    }
}

/// Called by the title in place of +0x5ab1460 (`ecx` = the context's id):
/// the same wait, shortened as said above. Returns the title's own answer
/// (`al` = the wait was answered).
///
/// # Safety
/// Called only from the patched code, after [`super::apply`] set the base.
pub unsafe extern "win64" fn wait(id: u32) -> u8 {
    if (id as i32) < 0 {
        return 0;
    }
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the title's own table and context, read as +0x4dcbc10 reads
    // them; the import slot is bound before any title code runs.
    unsafe {
        let table = *((base + CONTEXTS) as *const *const usize);
        let context = *table.add(id as usize);
        let slot = ((context + 0xc8) as *const i32).read() as isize;
        let state = *((context as isize + slot * 40) as *const *const usize);
        let handle = *state;
        let wait_for: extern "win64" fn(usize, u32) -> u32 =
            std::mem::transmute(*((base + WAIT_IMPORT) as *const usize));
        let before = UNANSWERED.load(Ordering::Relaxed);
        let ms = timeout_after(before);
        if ms == 0 {
            SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        let result = wait_for(handle, ms);
        UNANSWERED.store(unanswered_after(before, ms, result), Ordering::Relaxed);
        u8::from(result == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_unanswered_waits_stop_the_waiting_and_one_answer_brings_it_back() {
        const TIMEOUT: u32 = 0x102;
        let mut n = 0;
        let mut waits = Vec::new();
        for result in [TIMEOUT, TIMEOUT, TIMEOUT, TIMEOUT, 0, TIMEOUT, 0, 0] {
            let ms = timeout_after(n);
            waits.push(ms);
            n = unanswered_after(n, ms, result);
        }
        assert_eq!(waits, [100, 100, 0, 0, 0, 100, 100, 100]);
    }

    #[test]
    fn a_consumer_that_answers_late_is_still_waited_for() {
        // Answered after a while, every time: the title's 100 ms, always.
        let mut n = 0;
        for _ in 0..10 {
            assert_eq!(timeout_after(n), 100);
            n = unanswered_after(n, 100, 0);
        }
    }
}
