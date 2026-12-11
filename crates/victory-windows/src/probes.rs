//! Zero-rebuild live probe breakpoints: `VICTORY_BREAK_RVA=<rva>[:count][:[reg+off]],...`
//! (`victory-soak --break`), the Windows half of `victory_loader::linux::probes`.
//!
//! An `int3` (`0xCC`) goes over the first byte of each guest RVA once the main
//! image is mapped. A hit raises `EXCEPTION_BREAKPOINT`; the vectored handler
//! (registered first, ahead of the crash reporter, which treats a breakpoint
//! as fatal) logs the registers, string previews of the first four arguments
//! and the image addresses on the stack through [`victory_loader::probe_spec`]
//! (so a line reads the same as on Linux), puts the original byte back, sets
//! the trap flag and re-arms the `int3` on the single-step that follows, until
//! `count` hits (default 5) are logged.
//!
//! The handler takes no lock and allocates only the line it prints.

use std::sync::Once;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use victory_loader::probe_spec::{self, Deref, Regs};
use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, EXCEPTION_SINGLE_STEP};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, FlushInstructionCache,
};
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

use crate::hits;

const MAX_PROBES: usize = 16;
const MAX_PENDING: usize = 32;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// `EFLAGS.TF`: single-step the next instruction.
const TRAP_FLAG: u32 = 0x100;

struct Slot {
    addr: AtomicUsize,
    rva: AtomicU64,
    orig: AtomicU32,
    max_hits: AtomicU64,
    hits: AtomicU64,
    /// Register to dereference on a hit (`u64::MAX` = none) and its offset.
    deref_reg: AtomicU64,
    deref_off: AtomicU64,
}

impl Slot {
    const fn empty() -> Self {
        Self {
            addr: AtomicUsize::new(0),
            rva: AtomicU64::new(0),
            orig: AtomicU32::new(0),
            max_hits: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            deref_reg: AtomicU64::new(u64::MAX),
            deref_off: AtomicU64::new(0),
        }
    }
}

/// A thread between its `int3` and the single-step that re-arms it.
struct Pending {
    tid: AtomicU32,
    probe: AtomicUsize,
}

static SLOTS: [Slot; MAX_PROBES] = [const { Slot::empty() }; MAX_PROBES];
static PENDING: [Pending; MAX_PENDING] = [const {
    Pending {
        tid: AtomicU32::new(0),
        probe: AtomicUsize::new(usize::MAX),
    }
}; MAX_PENDING];
static COUNT: AtomicUsize = AtomicUsize::new(0);
static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
static IMAGE_SIZE: AtomicU64 = AtomicU64::new(0);
static HANDLER: Once = Once::new();

/// Installs the probes `VICTORY_BREAK_RVA` asks for into the main image at
/// `base` (`image_size` bytes). Nothing happens without the variable.
pub fn install(base: usize, image_size: usize) {
    let Ok(spec) = std::env::var("VICTORY_BREAK_RVA") else {
        return;
    };
    IMAGE_BASE.store(base as u64, Ordering::Relaxed);
    IMAGE_SIZE.store(image_size as u64, Ordering::Relaxed);
    hits::ensure_file();
    for raw in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some((rva, max_hits, deref)) = probe_spec::parse_break_spec(raw) else {
            hits::note(format_args!(
                "ignoring malformed VICTORY_BREAK_RVA entry `{raw}`"
            ));
            continue;
        };
        if rva as usize >= image_size {
            hits::note(format_args!(
                "probe +{rva:#x} is outside image size {image_size:#x}"
            ));
            continue;
        }
        if arm(rva, base + rva as usize, max_hits, deref).is_none() {
            hits::note(format_args!("could not arm probe +{rva:#x}"));
        }
    }
}

/// Arms one probe at `addr` (labelled `rva` in its lines); the slot index.
pub(crate) fn arm(rva: u64, addr: usize, max_hits: u64, deref: Option<Deref>) -> Option<usize> {
    let idx = COUNT.load(Ordering::Acquire);
    if idx >= MAX_PROBES {
        hits::note(format_args!(
            "VICTORY_BREAK_RVA limit ({MAX_PROBES}) reached, skipping +{rva:#x}"
        ));
        return None;
    }
    HANDLER.call_once(|| {
        // SAFETY: registers a handler that only reads the exception given to it.
        // `1` puts it ahead of the crash reporter's, which prints a breakpoint
        // as fatal.
        unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    });
    let mut old = 0;
    // SAFETY: one byte of mapped code, made writable so the handler can toggle
    // the trap byte without a system call.
    let ok = unsafe { VirtualProtect(addr as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) };
    if ok == 0 {
        return None;
    }
    // SAFETY: the page is mapped and readable.
    let orig = unsafe { (addr as *const u8).read_volatile() };
    let slot = &SLOTS[idx];
    slot.addr.store(addr, Ordering::Relaxed);
    slot.rva.store(rva, Ordering::Relaxed);
    slot.orig.store(u32::from(orig), Ordering::Relaxed);
    slot.max_hits.store(max_hits, Ordering::Relaxed);
    slot.hits.store(0, Ordering::Relaxed);
    let (reg, off) = deref.unwrap_or((u64::MAX, 0));
    slot.deref_reg.store(reg, Ordering::Relaxed);
    slot.deref_off.store(off, Ordering::Relaxed);
    COUNT.store(idx + 1, Ordering::Release);
    write_byte(addr, 0xCC);
    hits::note(format_args!(
        "probe armed at +{rva:#x} (va {addr:#x}, max {max_hits} hits)"
    ));
    Some(idx)
}

/// How many times probe `idx` has fired.
#[cfg(test)]
pub(crate) fn hit_count(idx: usize) -> u64 {
    SLOTS[idx].hits.load(Ordering::Relaxed)
}

fn write_byte(addr: usize, byte: u8) {
    // SAFETY: `arm` made this page writable; the instruction cache is flushed
    // for the one byte so another core does not run the old one.
    unsafe {
        (addr as *mut u8).write_volatile(byte);
        FlushInstructionCache(GetCurrentProcess(), addr as *const _, 1);
    }
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if COUNT.load(Ordering::Acquire) == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the system passes the exception being dispatched.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let handled = match record.ExceptionCode {
        EXCEPTION_BREAKPOINT => on_int3(record.ExceptionAddress as usize, context),
        EXCEPTION_SINGLE_STEP => on_single_step(context),
        _ => false,
    };
    if handled {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

fn on_int3(hit_addr: usize, context: &mut CONTEXT) -> bool {
    let count = COUNT.load(Ordering::Acquire);
    let Some(idx) = (0..count).find(|&i| SLOTS[i].addr.load(Ordering::Relaxed) == hit_addr) else {
        return false;
    };
    let slot = &SLOTS[idx];
    let n = slot.hits.fetch_add(1, Ordering::Relaxed) + 1;
    let max = slot.max_hits.load(Ordering::Relaxed);
    let reg = slot.deref_reg.load(Ordering::Relaxed);
    let deref = (reg != u64::MAX).then(|| (reg, slot.deref_off.load(Ordering::Relaxed)));
    let regs = registers(context);
    let line = probe_spec::probe_line(
        slot.rva.load(Ordering::Relaxed),
        n,
        &regs,
        deref,
        IMAGE_BASE.load(Ordering::Relaxed),
        IMAGE_SIZE.load(Ordering::Relaxed),
        context.Rsp,
        &hits::read64,
    );
    hits::emit(&line);

    write_byte(hit_addr, slot.orig.load(Ordering::Relaxed) as u8);
    context.Rip = hit_addr as u64;
    if n < max && record_pending(unsafe { GetCurrentThreadId() }, idx) {
        context.EFlags |= TRAP_FLAG; // step over the original byte, then re-arm
    }
    true
}

fn on_single_step(context: &mut CONTEXT) -> bool {
    // SAFETY: a plain query.
    let Some(idx) = take_pending(unsafe { GetCurrentThreadId() }) else {
        return false;
    };
    let addr = SLOTS[idx].addr.load(Ordering::Relaxed);
    if addr != 0 {
        write_byte(addr, 0xCC);
    }
    context.EFlags &= !TRAP_FLAG;
    true
}

/// The integer registers in x86 order (rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15).
pub(crate) fn registers(c: &CONTEXT) -> Regs {
    Regs([
        c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12,
        c.R13, c.R14, c.R15,
    ])
}

fn record_pending(tid: u32, probe: usize) -> bool {
    for slot in &PENDING {
        if slot
            .tid
            .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            slot.probe.store(probe, Ordering::Release);
            return true;
        }
    }
    false
}

fn take_pending(tid: u32) -> Option<usize> {
    for slot in &PENDING {
        if slot.tid.load(Ordering::Acquire) == tid {
            let idx = slot.probe.swap(usize::MAX, Ordering::AcqRel);
            slot.tid.store(0, Ordering::Release);
            if idx != usize::MAX {
                return Some(idx);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;

    /// `mov rax, rcx; inc rax; ret` in a page of our own: a probe over code
    /// the feet of tests that read it (`crash::memory_at`).
    fn code_page() -> extern "system" fn(u64) -> u64 {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
        // SAFETY: a fresh page, written before it is called.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let code = [0x48, 0x89, 0xC8, 0x48, 0xFF, 0xC0, 0xC3];
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            std::mem::transmute::<*mut u8, extern "system" fn(u64) -> u64>(page)
        }
    }

    /// An `int3` over a function logs its first `count` hits, the function
    /// still computes its result each time (the original byte is put back and
    /// the probe re-armed by the single-step), and after `count` hits the
    /// probe is gone.
    #[test]
    fn an_int3_probe_fires_count_times_and_the_function_still_works() {
        let f = code_page();
        let idx = arm(0x4242, f as usize, 3, Some((1, 0))).expect("armed");
        for i in 0..6u64 {
            assert_eq!(f(black_box(i)), i + 1, "call {i}");
            assert_eq!(hit_count(idx), (i + 1).min(3), "after call {i}");
        }
        // The original byte is back: nothing left to trap.
        // SAFETY: reads the first byte of our own code.
        assert_eq!(unsafe { (f as usize as *const u8).read() }, 0x48);
    }

    /// A breakpoint that is not ours (a plain `int3` elsewhere) is left to
    /// the next handler.
    #[test]
    fn a_foreign_breakpoint_is_not_taken() {
        // SAFETY: a zeroed CONTEXT is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        assert!(!on_int3(0x1234_5678, &mut context));
        assert!(!on_single_step(&mut context));
    }
}
