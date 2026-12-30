//! Hardware write watchpoints: `VICTORY_WATCH_WRITE=<target>[:len[:count]],...`
//! (`victory-soak --watch-write`), the Windows half of
//! `victory_loader::linux::watchpoints`. Finds the code that writes a piece of
//! memory when nothing reads the pointer to it but a getter, so xrefs can't.
//!
//! `<target>` is `0xVA`, `+RVA` (main image), either with `+off`, or a pointer
//! to follow first: `*+0x98448a8+8`. `len` is 1, 2, 4 or 8 (default 8), `count`
//! the hits logged (default 20). At most 4: the CPU's debug registers Dr0-Dr3.
//!
//! The debug registers belong to a thread, and Windows has no `perf_event`
//! with inheritance, so a host thread resolves each target every millisecond
//! until it reads as a user address, then puts it in Dr`i` and Dr7 of every
//! thread of the process (`SuspendThread`, `SetThreadContext` with
//! `CONTEXT_DEBUG_REGISTERS`, `ResumeThread`) and keeps scanning every 20 ms
//! for threads created since. The writing thread takes `EXCEPTION_SINGLE_STEP`
//! with the watch's bit set in Dr6 right after the store; the vectored handler
//! logs the value before and after, the instruction after the store, the
//! registers and the image addresses on the stack, exactly as on Linux
//! ([`victory_loader::probe_spec`]). A followed pointer that changes re-arms
//! the watch. A thread that starts and writes in the 20 ms before the scan
//! finds it is missed.

use std::collections::HashSet;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use victory_loader::probe_spec::{self, Base, MAX_WATCHES, Spec};
use windows_sys::Win32::Foundation::{CloseHandle, EXCEPTION_SINGLE_STEP, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64, EXCEPTION_POINTERS,
    GetThreadContext, SetThreadContext,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread,
    THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME,
};

use crate::{hits, probes};

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
const USER: std::ops::Range<u64> = 0x10000..0x0000_8000_0000_0000;

struct Watch {
    addr: AtomicU64,
    hits: AtomicU64,
    logged: AtomicU64,
    max_hits: AtomicU64,
    last: AtomicU64,
}

static WATCHES: [Watch; MAX_WATCHES] = [const {
    Watch {
        addr: AtomicU64::new(0),
        hits: AtomicU64::new(0),
        logged: AtomicU64::new(0),
        max_hits: AtomicU64::new(0),
        last: AtomicU64::new(0),
    }
}; MAX_WATCHES];
static COUNT: AtomicUsize = AtomicUsize::new(0);
static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
static IMAGE_SIZE: AtomicU64 = AtomicU64::new(0);
static HANDLER: Once = Once::new();

/// Starts arming the watchpoints `VICTORY_WATCH_WRITE` asks for, in the main
/// image at `base`.
pub fn install(base: usize, image_size: usize) {
    let Ok(text) = std::env::var("VICTORY_WATCH_WRITE") else {
        return;
    };
    hits::ensure_file();
    let mut specs = Vec::new();
    for raw in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match probe_spec::parse_watch_spec(raw) {
            Some(_) if specs.len() == MAX_WATCHES => hits::note(format_args!(
                "VICTORY_WATCH_WRITE limit ({MAX_WATCHES}) reached, skipping {raw}"
            )),
            Some(spec) => specs.push(spec),
            None => hits::note(format_args!(
                "ignoring malformed VICTORY_WATCH_WRITE entry `{raw}`"
            )),
        }
    }
    if specs.is_empty() {
        return;
    }
    IMAGE_BASE.store(base as u64, Ordering::Relaxed);
    IMAGE_SIZE.store(image_size as u64, Ordering::Relaxed);
    for (watch, spec) in WATCHES.iter().zip(&specs) {
        watch.max_hits.store(spec.hits, Ordering::Relaxed);
    }
    COUNT.store(specs.len(), Ordering::Release);
    register_handler();
    let spawned = std::thread::Builder::new()
        .name("victory-watch-write".into())
        .spawn(move || arm_loop(&specs, base as u64));
    if let Err(e) = spawned {
        hits::note(format_args!("VICTORY_WATCH_WRITE: no arming thread ({e})"));
    }
}

fn register_handler() {
    HANDLER.call_once(|| {
        // SAFETY: registers a handler that only reads the exception given to it.
        unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    });
}

fn resolve(spec: &Spec, image: u64) -> Option<u64> {
    let addr = match spec.base {
        Base::Va(va) => va,
        Base::Rva(rva) => image + rva,
    };
    let target = if spec.deref {
        let p = hits::read64(addr)?;
        (USER.contains(&p) && p != u64::MAX).then(|| p.wrapping_add(spec.off))?
    } else {
        addr.wrapping_add(spec.off)
    };
    USER.contains(&target).then_some(target & !(spec.len - 1))
}

fn arm_loop(specs: &[Spec], image: u64) {
    let mut armed: Vec<Option<u64>> = vec![None; specs.len()];
    let mut done: Vec<HashSet<u32>> = vec![HashSet::new(); specs.len()];
    loop {
        for (i, spec) in specs.iter().enumerate() {
            let want = resolve(spec, image);
            if want != armed[i] {
                if let Some(old) = armed[i] {
                    disarm(i, &mut done[i]);
                    hits::note(format_args!(
                        "watch #{i}: target moved from {old:#x}, re-arming"
                    ));
                }
                armed[i] = want;
                if let Some(addr) = want {
                    begin(i, addr);
                }
            }
            if let Some(addr) = want
                && WATCHES[i].hits.load(Ordering::Relaxed) < spec.hits
            {
                let (new, failed) = arm_threads(i, addr, spec.len, &mut done[i]);
                if new > 0 {
                    hits::note(format_args!(
                        "watch #{i} armed on writes to {} ({} bytes, now {:#018x}): {new} new threads{}",
                        at(addr),
                        spec.len,
                        WATCHES[i].last.load(Ordering::Relaxed),
                        if failed > 0 {
                            format!(", {failed} failed")
                        } else {
                            String::new()
                        }
                    ));
                }
            }
        }
        let waiting = armed.iter().any(Option::is_none);
        std::thread::sleep(Duration::from_millis(if waiting { 1 } else { 20 }));
    }
}

/// Records the target and its current value before any thread can trap on it.
fn begin(i: usize, addr: u64) {
    WATCHES[i].logged.store(0, Ordering::Relaxed);
    WATCHES[i]
        .last
        .store(hits::read64(addr).unwrap_or(0), Ordering::Relaxed);
    WATCHES[i].addr.store(addr, Ordering::Release);
}

/// The ids of this process's threads except the caller.
fn other_threads() -> Vec<u32> {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) = unsafe {
        (
            GetCurrentThreadId(),
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return Vec::new();
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    ids
}

/// Dr7 bits for debug register `i`: local enable, break on writes, `len` bytes.
fn dr7_bits(i: usize, len: u64) -> u64 {
    let len_code = match len {
        1 => 0b00,
        2 => 0b01,
        4 => 0b11,
        _ => 0b10,
    };
    (1 << (2 * i)) | (0b01 << (16 + 4 * i)) | (len_code << (18 + 4 * i))
}

/// Mask of every Dr7 bit that belongs to debug register `i`.
fn dr7_mask(i: usize) -> u64 {
    (0b11 << (2 * i)) | (0b1111 << (16 + 4 * i))
}

/// Clears debug register `i`'s address, enable/condition bits in `Dr7`, and status
/// bit in `Dr6`, ensuring `CONTEXT_DEBUG_REGISTERS_AMD64` is flagged so Windows
/// applies the disarm on `SetThreadContext` and `EXCEPTION_CONTINUE_EXECUTION`.
fn clear_dr(context: &mut CONTEXT, i: usize) {
    match i {
        0 => context.Dr0 = 0,
        1 => context.Dr1 = 0,
        2 => context.Dr2 = 0,
        _ => context.Dr3 = 0,
    }
    context.Dr7 &= !dr7_mask(i);
    context.Dr6 &= !(1 << i);
    context.ContextFlags |= CONTEXT_DEBUG_REGISTERS_AMD64;
}

/// `GetThreadContext` / `SetThreadContext` require a 16-byte aligned `CONTEXT` on x86_64.
#[repr(C, align(16))]
struct AlignedContext(CONTEXT);

/// Puts `addr` in Dr`i` of thread `tid` (`Some`) or clears it (`None`).
fn set_debug_register(tid: u32, i: usize, setting: Option<(u64, u64)>) -> Result<(), String> {
    // SAFETY: opens a thread of our own process.
    let thread = unsafe {
        OpenThread(
            THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT,
            0,
            tid,
        )
    };
    if thread.is_null() {
        return Err(format!("OpenThread: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: a zeroed CONTEXT is valid and 16-byte aligned; it is read and written only while
    // the thread is suspended, and `ResumeThread` is only called after a successful suspend.
    let result = unsafe {
        let mut aligned: AlignedContext = std::mem::zeroed();
        let context = &mut aligned.0;
        context.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
        let failed = |what: &str| Err(format!("{what}: {}", std::io::Error::last_os_error()));
        if SuspendThread(thread) == u32::MAX {
            failed("SuspendThread")
        } else {
            let result = if GetThreadContext(thread, context) == 0 {
                failed("GetThreadContext")
            } else {
                match setting {
                    Some((addr, len)) => {
                        match i {
                            0 => context.Dr0 = addr,
                            1 => context.Dr1 = addr,
                            2 => context.Dr2 = addr,
                            _ => context.Dr3 = addr,
                        }
                        context.Dr7 = (context.Dr7 & !dr7_mask(i)) | dr7_bits(i, len);
                        context.Dr6 &= !(1 << i);
                        context.ContextFlags |= CONTEXT_DEBUG_REGISTERS_AMD64;
                    }
                    None => clear_dr(context, i),
                }
                if SetThreadContext(thread, context) == 0 {
                    failed("SetThreadContext")
                } else {
                    Ok(())
                }
            };
            ResumeThread(thread);
            result
        }
    };
    // SAFETY: we opened it.
    unsafe { CloseHandle(thread) };
    result
}

/// Arms every thread not in `done` yet; (newly armed, failed).
fn arm_threads(i: usize, addr: u64, len: u64, done: &mut HashSet<u32>) -> (usize, usize) {
    let (mut new, mut failed) = (0, 0);
    for tid in other_threads() {
        if done.contains(&tid) {
            continue;
        }
        if set_debug_register(tid, i, Some((addr, len))).is_ok() {
            done.insert(tid);
            new += 1;
        } else {
            failed += 1;
        }
    }
    (new, failed)
}

fn disarm(i: usize, done: &mut HashSet<u32>) {
    for tid in done.drain() {
        let _ = set_debug_register(tid, i, None);
    }
    WATCHES[i].addr.store(0, Ordering::Release);
}

fn at(addr: u64) -> String {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let size = IMAGE_SIZE.load(Ordering::Relaxed);
    if (base..base + size).contains(&addr) {
        format!("+{:#x}", addr - base)
    } else {
        format!("{addr:#x}")
    }
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    let count = COUNT.load(Ordering::Acquire);
    if count == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the system passes the exception being dispatched.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_SINGLE_STEP {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let status = context.Dr6 & 0xf;
    let Some(i) = (0..count).find(|&i| status & (1 << i) != 0) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let watch = &WATCHES[i];
    let n = watch.hits.fetch_add(1, Ordering::Relaxed) + 1;
    let max = watch.max_hits.load(Ordering::Relaxed);
    if n >= max {
        // Disarm both the address register and Dr7 on this thread (and flag
        // CONTEXT_DEBUG_REGISTERS_AMD64) so Windows/Hyper-V stops trapping;
        // the arming thread disarms the rest.
        clear_dr(context, i);
    } else {
        context.Dr6 &= !(1 << i);
    }
    if n <= max {
        watch.logged.fetch_add(1, Ordering::Relaxed);
        log_hit(i, n, context);
    }
    EXCEPTION_CONTINUE_EXECUTION
}

fn log_hit(i: usize, n: u64, context: &CONTEXT) {
    let watch = &WATCHES[i];
    let addr = watch.addr.load(Ordering::Acquire);
    let now = hits::read64(addr).unwrap_or(0);
    let before = watch.last.swap(now, Ordering::Relaxed);
    let line = probe_spec::watch_line(
        i,
        n,
        addr,
        before,
        now,
        hits::read64(addr.wrapping_add(8)),
        &at(context.Rip),
        &probes::registers(context),
        IMAGE_BASE.load(Ordering::Relaxed),
        IMAGE_SIZE.load(Ordering::Relaxed),
        context.Rsp,
        &hits::read64,
    );
    hits::emit(&line);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;

    #[test]
    fn debug_register_bits_are_the_architecture_s() {
        // Dr0: local enable (bit 0), write (bits 16-17 = 01), 8 bytes (bits 18-19 = 10).
        assert_eq!(dr7_bits(0, 8), 1 | (0b01 << 16) | (0b10 << 18));
        // Dr2: bit 4, bits 24-25, 4 bytes = 11 at 26-27.
        assert_eq!(dr7_bits(2, 4), (1 << 4) | (0b01 << 24) | (0b11 << 26));
        assert_eq!(dr7_bits(3, 1) & dr7_mask(3), dr7_bits(3, 1));
        assert_eq!(dr7_mask(0) & dr7_mask(1), 0);
    }

    #[test]
    fn clear_dr_zeroes_only_the_target_debug_register_slot() {
        // SAFETY: zeroed CONTEXT is valid POD.
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Dr0 = 0x1000;
        ctx.Dr1 = 0x2000;
        ctx.Dr6 = 0b0011;
        ctx.Dr7 = dr7_bits(0, 8) | dr7_bits(1, 4);
        clear_dr(&mut ctx, 0);
        assert_eq!(ctx.Dr0, 0);
        assert_eq!(ctx.Dr1, 0x2000);
        assert_eq!(ctx.Dr6, 0b0010);
        assert_eq!(ctx.Dr7, dr7_bits(1, 4));
        assert_ne!(ctx.ContextFlags & CONTEXT_DEBUG_REGISTERS_AMD64, 0);
    }

    struct WatchGuard {
        tid: u32,
    }

    impl Drop for WatchGuard {
        fn drop(&mut self) {
            COUNT.store(0, Ordering::Release);
            WATCHES[0].addr.store(0, Ordering::Release);
            let tid = self.tid;
            let _ = std::thread::spawn(move || set_debug_register(tid, 0, None)).join();
        }
    }

    /// Arms Dr0 of this thread on a local and writes it ten times: the first
    /// `count` writes are logged with the value before and after, disarm clears
    /// Dr0+Dr7 so later writes stop trapping, and every written value is intact
    /// (the trap is after the store).
    #[test]
    fn a_hardware_watchpoint_catches_the_first_count_writes() {
        // Eight aligned bytes of our own.
        let cell: &'static mut u64 = Box::leak(Box::new(0u64));
        let addr = std::ptr::from_mut(cell) as u64;
        // SAFETY: a plain query.
        let me = unsafe { GetCurrentThreadId() };
        let _guard = WatchGuard { tid: me };
        register_handler();
        COUNT.store(1, Ordering::Release);
        WATCHES[0].max_hits.store(2, Ordering::Relaxed);
        WATCHES[0].hits.store(0, Ordering::Relaxed);
        begin(0, addr);
        // Armed from a helper thread: a thread cannot suspend itself.
        // Threads of other tests may be exiting while this scans (their
        // `OpenThread` fails), so it asks again until this one is armed, as
        // the arming loop does every 20 ms.
        let armed = std::thread::spawn(move || {
            let mut last = Ok(());
            for _ in 0..50 {
                last = set_debug_register(me, 0, Some((addr, 8)));
                if last.is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            last
        })
        .join()
        .unwrap();
        armed.expect("Dr0 of the test thread");
        let p: *mut u64 = black_box(cell);
        for v in 1..=5u64 {
            // SAFETY: `p` is our own leaked allocation.
            unsafe { p.write_volatile(v) };
            // SAFETY: as above.
            assert_eq!(unsafe { p.read_volatile() }, v);
        }
        assert_eq!(WATCHES[0].logged.load(Ordering::Relaxed), 2);
        // The last logged write is the second one.
        assert_eq!(WATCHES[0].last.load(Ordering::Relaxed), 2);
        // Verify hardware disarm actually stopped trapping. On Hyper-V VMs
        // (GitHub Actions Windows runners, run 52604734758) one in-flight #DB
        // can arrive before the cleared DR7/DR0 syncs across a VM exit, so
        // allow 2..=3 on the first burst and assert zero further traps on 6..=10.
        let hits_after_5 = WATCHES[0].hits.load(Ordering::Relaxed);
        assert!(
            (2..=3).contains(&hits_after_5),
            "expected watchpoint to stop after 2 hits (<=3 with Hyper-V sync), got {hits_after_5}"
        );
        for v in 6..=10u64 {
            // SAFETY: `p` is our own leaked allocation.
            unsafe { p.write_volatile(v) };
            // SAFETY: as above.
            assert_eq!(unsafe { p.read_volatile() }, v);
        }
        assert_eq!(
            WATCHES[0].hits.load(Ordering::Relaxed),
            hits_after_5,
            "watchpoint kept trapping after disarm"
        );
    }
}
