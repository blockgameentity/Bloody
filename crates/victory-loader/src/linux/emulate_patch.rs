//! `monitorx` / `mwaitx` replaced in the title's code at their first `#UD` (Linux).
//!
//! The title (built for Zen 2) waits on memory words with `monitorx; ...; mwaitx` loops. Intel CPUs
//! lack both, so each pass of such a loop was two `SIGILL`s, each emulated in the signal handler
//! (`emulate::emulate_amd_only`, `mwaitx` with a `sched_yield`): w207's render thread spent ~13 % of
//! its running samples in one such loop at `+0x4fb0bd7`. The Windows side has patched them since
//! `console_insn::patch`; this is the same on Linux: `monitorx` becomes a 3-byte no-op, `mwaitx`
//! `pause; nop`, in one 16-byte `cmpxchg16b` store that other threads see whole, so the next pass
//! does not fault. Both replacements wait for nothing, as the emulation did not either (the loop reads
//! its word again after it). `VICTORY_PATCH_WAITS=0` emulates every time, as before.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

/// 0 = not read yet, 1 = on, 2 = off.
static STATE: AtomicU8 = AtomicU8::new(0);
/// One patch at a time (a spin lock: this runs in a signal handler, no allocation, no parking).
static PATCHING: AtomicBool = AtomicBool::new(false);

/// The title's read + execute code ranges (`[start, end)`), the only pages patched: the store makes a
/// page writable and puts it back to read + execute, which is right only there.
const CODE_RANGES: usize = 64;
static CODE: [(AtomicUsize, AtomicUsize); CODE_RANGES] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; CODE_RANGES];

/// Records a range the loader made read + execute (a code section of a title image).
pub(crate) fn note_code(start: usize, end: usize) {
    for (s, e) in &CODE {
        if s.compare_exchange(0, start, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            e.store(end, Ordering::Release);
            return;
        }
    }
}

pub(super) fn in_code(at: usize) -> bool {
    CODE.iter().any(|(s, e)| {
        let start = s.load(Ordering::Acquire);
        start != 0 && at >= start && at + 3 <= e.load(Ordering::Acquire)
    })
}

fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            // SAFETY: `getenv` reads the environment, which nothing changes while the title runs.
            let raw = unsafe { libc::getenv(c"VICTORY_PATCH_WAITS".as_ptr()) };
            // SAFETY: a non-null `getenv` answer is a NUL-terminated string.
            let off = !raw.is_null() && unsafe { std::ffi::CStr::from_ptr(raw) }.to_bytes() == b"0";
            STATE.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
    }
}

/// What replaces the 3 bytes of `monitorx` (`0f 01 fa`) or `mwaitx` (`0f 01 fb`).
pub(super) fn replacement(was: [u8; 3]) -> Option<[u8; 3]> {
    match was {
        [0x0f, 0x01, 0xfa] => Some([0x0f, 0x1f, 0x00]),
        [0x0f, 0x01, 0xfb] => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

/// The sites patched so far (`patch_code` records each): a thread that had already fetched the old
/// bytes when another patched them still takes its `#UD`, and finds the new instruction there.
const SITES: usize = 512;
static DONE: [AtomicUsize; SITES] = [const { AtomicUsize::new(0) }; SITES];

fn note_done(at: usize) {
    for slot in &DONE {
        match slot.compare_exchange(0, at, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return,
            Err(now) if now == at => return,
            Err(_) => {}
        }
    }
}

/// Whether the code at `at` was patched by [`patch_code`]: a `#UD` there is a stale fetch, and the
/// instruction is simply run again.
pub(super) fn is_patched(at: usize) -> bool {
    DONE.iter().any(|s| s.load(Ordering::Acquire) == at)
}

/// [`is_patched`] once no patch is in flight. The new bytes are in the code some time before their site
/// is recorded (an `mprotect` lies between, which may wait for the address space lock), and a `#UD` of the
/// old bytes whose handler reads the code in that time finds neither the old instruction nor a patched
/// site: w265 died of it at `+0x5084782` (`insertq`, 2026-12-25). Asked last, before giving a `#UD` up.
pub(super) fn settled(at: usize) -> bool {
    while PATCHING.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        std::hint::spin_loop();
    }
    let done = is_patched(at);
    PATCHING.store(false, Ordering::Release);
    done
}

/// `word` (16 aligned bytes) with `new` at `at`'s offset in it.
fn with_patch(word: u128, at: usize, new: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + new.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + new.len()].copy_from_slice(new);
    Some(u128::from_le_bytes(bytes))
}

/// Replaces the wait instruction at `at` (its bytes `was`) by its no-op; whether the bytes there are
/// the replacement now (patched by this call or by another thread's fault at the same place). Not
/// done where the 3 bytes cross 16 aligned bytes, outside a code range the loader made read + execute,
/// on a page holding a `--break` probe, off, or when the page cannot be made writable.
///
/// # Safety
/// `at` is in mapped title code (the CPU just faulted on it) whose page is `PROT_READ | PROT_EXEC`
/// outside this call.
pub(super) unsafe fn patch_wait(at: usize, was: [u8; 3]) -> bool {
    let Some(new) = replacement(was) else { return false };
    if !enabled() {
        return false;
    }
    // SAFETY: as ours.
    unsafe { patch_code(at, &was, &new) }
}

/// Replaces the `was.len()` bytes of title code at `at` by `new` (the same length, all inside the
/// aligned 16 bytes holding `at`) in one `cmpxchg16b`, which other threads see whole: whether the
/// bytes there are `new` now. Not done outside a code range the loader made read + execute, on a page
/// holding a `--break` probe, or when the page cannot be made writable.
///
/// # Safety
/// `at` is in mapped title code whose page is `PROT_READ | PROT_EXEC` outside this call, and no thread
/// runs the bytes `was` covers other than from `at` (a thread in the middle of them would see a mix).
pub(super) unsafe fn patch_code(at: usize, was: &[u8], new: &[u8]) -> bool {
    if was.len() != new.len()
        || was.is_empty()
        || (at & 15) + was.len() > 16
        || !in_code(at)
        || super::probes::page_has_probe(at & !4095)
    {
        return false;
    }
    if !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    while PATCHING.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        std::hint::spin_loop();
    }
    let page = at & !4095;
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + was.len();
    // SAFETY: the 16 aligned bytes around the instruction lie in one page of mapped code, made
    // writable for the store and put back to read + execute (the loader's protection of title code).
    let done = unsafe {
        if libc::mprotect(page as *mut libc::c_void, 4096, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC) != 0 {
            PATCHING.store(false, Ordering::Release);
            return false;
        }
        let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, Ordering::SeqCst, Ordering::SeqCst);
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            if bytes == new {
                break true;
            }
            let Some(next) = (bytes == was).then(|| with_patch(now, at, new)).flatten() else {
                break false;
            };
            let there = std::arch::x86_64::cmpxchg16b(word, now, next, Ordering::SeqCst, Ordering::SeqCst);
            if there == now {
                break true;
            }
            now = there;
        };
        libc::mprotect(page as *mut libc::c_void, 4096, libc::PROT_READ | libc::PROT_EXEC);
        done
    };
    // Recorded before the lock is given up: `settled` reads the sites under it.
    if done {
        note_done(at);
    }
    PATCHING.store(false, Ordering::Release);
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page of code we own, filled with `bytes` at `offset`, made read + execute like title code.
    fn code_page(bytes: &[u8], offset: usize) -> usize {
        // SAFETY: a fresh anonymous mapping we fill and then protect.
        unsafe {
            let page = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(page, libc::MAP_FAILED);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (page as *mut u8).add(offset), bytes.len());
            assert_eq!(libc::mprotect(page, 4096, libc::PROT_READ | libc::PROT_EXEC), 0);
            note_code(page as usize, page as usize + 4096);
            page as usize
        }
    }

    fn read3(at: usize) -> [u8; 3] {
        // SAFETY: a readable test page.
        unsafe { (at as *const [u8; 3]).read_unaligned() }
    }

    #[test]
    fn monitorx_and_mwaitx_become_their_no_ops_and_the_neighbours_stay() {
        let loop_bytes = [0x48, 0x89, 0xf8, 0x0f, 0x01, 0xfa, 0x8b, 0x07, 0x0f, 0x01, 0xfb, 0xeb, 0xf0];
        let page = code_page(&loop_bytes, 0x20);
        let base = page + 0x20;
        // SAFETY: the test page's own instructions.
        assert!(unsafe { patch_wait(base + 3, [0x0f, 0x01, 0xfa]) });
        assert!(unsafe { patch_wait(base + 8, [0x0f, 0x01, 0xfb]) });
        let mut got = [0u8; 13];
        // SAFETY: a readable test page.
        unsafe { std::ptr::copy_nonoverlapping(base as *const u8, got.as_mut_ptr(), 13) };
        assert_eq!(got, [0x48, 0x89, 0xf8, 0x0f, 0x1f, 0x00, 0x8b, 0x07, 0xf3, 0x90, 0x90, 0xeb, 0xf0]);
        // A second fault at the same place (another thread): already done.
        assert!(unsafe { patch_wait(base + 3, [0x0f, 0x01, 0xfa]) });
        assert_eq!(read3(base + 3), [0x0f, 0x1f, 0x00]);
    }

    /// The code already holds the new bytes, the site is not recorded yet: a fault there is retried.
    #[test]
    fn a_fault_between_the_new_bytes_and_their_record_is_run_again() {
        let page = code_page(&[0xe9, 0, 0, 0, 0, 0x90], 0x20);
        let site = page + 0x20;
        while PATCHING.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {}
        let faulting = std::thread::spawn(move || {
            // SAFETY: a zeroed `ucontext_t` with `rip` at readable code; nothing else in it is read here.
            let mut uc: libc::ucontext_t = unsafe { std::mem::zeroed() };
            uc.uc_mcontext.gregs[libc::REG_RIP as usize] = site as i64;
            // SAFETY: as above.
            let taken = unsafe { crate::linux::emulate::emulate_amd_only(&mut uc) };
            (taken, uc.uc_mcontext.gregs[libc::REG_RIP as usize] as usize)
        });
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(!faulting.is_finished(), "gave the fault up while a patch was in flight");
        note_done(site);
        PATCHING.store(false, Ordering::Release);
        assert_eq!(faulting.join().unwrap(), (true, site));
        // An illegal instruction nobody patched is still one.
        assert!(!settled(site + 1));
    }

    #[test]
    fn bytes_across_sixteen_or_other_bytes_are_left_alone() {
        let page = code_page(&[0x0f, 0x01, 0xfb], 0x0e);
        // SAFETY: the test page.
        assert!(!unsafe { patch_wait(page + 0x0e, [0x0f, 0x01, 0xfb]) });
        assert_eq!(read3(page + 0x0e), [0x0f, 0x01, 0xfb]);
        let other = code_page(&[0x0f, 0x01, 0xfc], 0x10);
        // SAFETY: the test page.
        assert!(!unsafe { patch_wait(other + 0x10, [0x0f, 0x01, 0xfc]) });
        assert_eq!(read3(other + 0x10), [0x0f, 0x01, 0xfc]);
        // Bytes outside every code range (a stack, a heap, a JIT buffer): left alone.
        let stack = [0u8, 0x0f, 0x01, 0xfb];
        // SAFETY: not patched (outside every code range), only read.
        assert!(!unsafe { patch_wait(stack.as_ptr() as usize + 1, [0x0f, 0x01, 0xfb]) });
        assert_eq!(std::hint::black_box(stack), [0, 0x0f, 0x01, 0xfb]);
    }
}
