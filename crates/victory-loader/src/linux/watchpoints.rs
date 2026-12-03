//! Hardware write watchpoints: `VICTORY_WATCH_WRITE=<target>[:len[:count]],...`
//! (`victory-soak --watch-write`). Finds the code that writes a piece of
//! memory when nothing reads the pointer to it but a getter, so xrefs can't.
//!
//! `<target>` is `0xVA`, `+RVA` (main image), either with `+off`, or a
//! pointer to follow first: `*+0x98448a8+8` is "8 bytes at `[base+0x98448a8]
//! + 8`". `len` is 1, 2, 4 or 8 (default 8; the address is aligned down to
//! it), `count` the hits logged (default 20) before the watch is disabled.
//! At most 4 (the CPU's debug registers).
//!
//! A host thread resolves each target every millisecond until it reads as a
//! user address, then opens a `perf_event_open` breakpoint on every thread
//! of the process with `inherit` (threads created later get it too) and
//! `sigtrap`: the writing thread takes a synchronous `SIGTRAP`
//! (`TRAP_PERF`) right after the store, and [`on_trap`] logs the value
//! before and after, the instruction after the store, the registers and the
//! image addresses on the stack (callers, unverified) to stderr and
//! `run-*.log.probes`. A followed pointer that changes re-arms the watch.
//!
//! A thread created while a watch is being armed by a thread not yet armed
//! is missed; arming scans the threads twice to make that window small.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use super::{asm, probes};

const MAX_WATCHES: usize = 4;
const MAX_FDS: usize = 1024;
const DEFAULT_HITS: u64 = 20;
const TRAP_PERF: i32 = 6;
const PERF_TYPE_BREAKPOINT: u32 = 5;
const HW_BREAKPOINT_W: u32 = 2;
const PERF_FLAG_FD_CLOEXEC: libc::c_ulong = 8;
const PERF_EVENT_IOC_DISABLE: libc::c_ulong = 0x2401;
/// `sig_data` of our events: this tag and the watch index in the low byte.
const SIG_TAG: u64 = 0x5741_7700;
const USER: std::ops::Range<u64> = 0x10000..0x0000_8000_0000_0000;

/// `struct perf_event_attr` up to `sig_data` (`PERF_ATTR_SIZE_VER7`).
#[repr(C)]
#[derive(Default)]
struct PerfEventAttr {
    kind: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
    bp_addr: u64,
    bp_len: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    sample_max_stack: u16,
    reserved_2: u16,
    aux_sample_size: u32,
    reserved_3: u32,
    sig_data: u64,
}
const _: () = assert!(std::mem::size_of::<PerfEventAttr>() == 128);

// Bit positions in `perf_event_attr`'s flag word.
const INHERIT: u64 = 1 << 1;
const EXCLUDE_KERNEL: u64 = 1 << 5;
const EXCLUDE_HV: u64 = 1 << 6;
const INHERIT_THREAD: u64 = 1 << 35;
const REMOVE_ON_EXEC: u64 = 1 << 36;
const SIGTRAP: u64 = 1 << 37;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    Va(u64),
    Rva(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spec {
    base: Base,
    deref: bool,
    off: u64,
    len: u64,
    hits: u64,
}

struct Watch {
    addr: AtomicU64,
    hits: AtomicU64,
    max_hits: AtomicU64,
    last: AtomicU64,
}

static WATCHES: [Watch; MAX_WATCHES] = [const {
    Watch {
        addr: AtomicU64::new(0),
        hits: AtomicU64::new(0),
        max_hits: AtomicU64::new(0),
        last: AtomicU64::new(0),
    }
}; MAX_WATCHES];
static WATCH_COUNT: AtomicUsize = AtomicUsize::new(0);
static FDS: [[AtomicI32; MAX_FDS]; MAX_WATCHES] = [const { [const { AtomicI32::new(-1) }; MAX_FDS] }; MAX_WATCHES];
static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
static IMAGE_SIZE: AtomicU64 = AtomicU64::new(0);

/// Starts arming the watchpoints `VICTORY_WATCH_WRITE` asks for, in the main image at `base`.
pub fn install(base: usize, image_size: usize) {
    let Ok(text) = std::env::var("VICTORY_WATCH_WRITE") else {
        return;
    };
    let mut specs = Vec::new();
    for raw in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match parse_spec(raw) {
            Some(_) if specs.len() == MAX_WATCHES => {
                eprintln!("VIctory: VICTORY_WATCH_WRITE limit ({MAX_WATCHES}) reached, skipping {raw}");
            }
            Some(spec) => specs.push(spec),
            None => eprintln!("VIctory: ignoring malformed VICTORY_WATCH_WRITE entry `{raw}`"),
        }
    }
    if specs.is_empty() {
        return;
    }
    probes::ensure_hits_file();
    IMAGE_BASE.store(base as u64, Ordering::Relaxed);
    IMAGE_SIZE.store(image_size as u64, Ordering::Relaxed);
    for (watch, spec) in WATCHES.iter().zip(&specs) {
        watch.max_hits.store(spec.hits, Ordering::Relaxed);
    }
    WATCH_COUNT.store(specs.len(), Ordering::Release);
    let spawned = std::thread::Builder::new()
        .name("victory-watch-write".into())
        .spawn(move || arm_loop(&specs, base as u64));
    if let Err(e) = spawned {
        eprintln!("VIctory: VICTORY_WATCH_WRITE: no arming thread ({e})");
    }
}

fn resolve(spec: &Spec, image: u64) -> Option<u64> {
    let addr = match spec.base {
        Base::Va(va) => va,
        Base::Rva(rva) => image + rva,
    };
    let target = if spec.deref {
        let p = asm::read64(addr)?;
        (USER.contains(&p) && p != u64::MAX).then(|| p.wrapping_add(spec.off))?
    } else {
        addr.wrapping_add(spec.off)
    };
    USER.contains(&target).then_some(target & !(spec.len - 1))
}

fn arm_loop(specs: &[Spec], image: u64) {
    let mut armed: Vec<Option<u64>> = vec![None; specs.len()];
    loop {
        for (i, spec) in specs.iter().enumerate() {
            let want = resolve(spec, image);
            if want == armed[i] {
                continue;
            }
            if let Some(old) = armed[i] {
                disarm(i);
                eprintln!("VIctory: watch #{i}: target moved from {old:#x}, re-arming");
            }
            armed[i] = want;
            if let Some(addr) = want {
                arm(i, addr, spec.len);
            }
        }
        let waiting = armed.iter().any(Option::is_none);
        std::thread::sleep(Duration::from_millis(if waiting { 1 } else { 20 }));
    }
}

fn threads() -> Vec<i32> {
    let Ok(dir) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    dir.filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok()).collect()
}

fn arm(i: usize, addr: u64, len: u64) {
    let watch = &WATCHES[i];
    if watch.hits.load(Ordering::Relaxed) >= watch.max_hits.load(Ordering::Relaxed) {
        return;
    }
    watch.last.store(asm::read64(addr).unwrap_or(0), Ordering::Relaxed);
    watch.addr.store(addr, Ordering::Release);
    let attr = PerfEventAttr {
        kind: PERF_TYPE_BREAKPOINT,
        size: std::mem::size_of::<PerfEventAttr>() as u32,
        sample_period: 1,
        flags: INHERIT | EXCLUDE_KERNEL | EXCLUDE_HV | INHERIT_THREAD | REMOVE_ON_EXEC | SIGTRAP,
        bp_type: HW_BREAKPOINT_W,
        bp_addr: addr,
        bp_len: len,
        sig_data: SIG_TAG | i as u64,
        ..PerfEventAttr::default()
    };
    let (mut done, mut opened, mut failed, mut first_err) = (Vec::new(), 0usize, 0usize, 0);
    for _pass in 0..2 {
        for tid in threads() {
            if done.contains(&tid) {
                continue;
            }
            done.push(tid);
            if opened == MAX_FDS {
                failed += 1;
                continue;
            }
            // SAFETY: a valid attr on our stack; the kernel copies it.
            let fd = unsafe {
                libc::syscall(libc::SYS_perf_event_open, &attr as *const PerfEventAttr, tid, -1, -1, PERF_FLAG_FD_CLOEXEC)
            };
            if fd < 0 {
                failed += 1;
                if first_err == 0 {
                    first_err = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                }
                continue;
            }
            FDS[i][opened].store(fd as i32, Ordering::Release);
            opened += 1;
        }
    }
    eprintln!(
        "VIctory: watch #{i} armed on writes to {} ({len} bytes, now {:#018x}): {opened} threads{}",
        image_addr(addr),
        watch.last.load(Ordering::Relaxed),
        if failed > 0 { format!(", {failed} failed (first errno {first_err})") } else { String::new() }
    );
}

fn disarm(i: usize) {
    for slot in &FDS[i] {
        let fd = slot.swap(-1, Ordering::AcqRel);
        if fd >= 0 {
            // SAFETY: a perf fd this module opened; closing frees inherited copies too.
            unsafe { libc::close(fd) };
        }
    }
    WATCHES[i].addr.store(0, Ordering::Release);
}

fn image_addr(addr: u64) -> String {
    let mut b = probes::Buf::new();
    write_addr(&mut b, addr);
    String::from_utf8_lossy(&b.data[..b.len]).into_owned()
}

fn write_addr(out: &mut probes::Buf, addr: u64) {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let size = IMAGE_SIZE.load(Ordering::Relaxed);
    if (base..base + size).contains(&addr) {
        let _ = write!(out, "+{:#x}", addr - base);
    } else {
        let _ = write!(out, "{addr:#x}");
    }
}

/// Handles a `SIGTRAP` from one of our breakpoints. Returns `true` if it
/// was ours (the store is done; the thread just carries on).
pub(crate) fn on_trap(si: &libc::siginfo_t, uc: &libc::ucontext_t) -> bool {
    let count = WATCH_COUNT.load(Ordering::Acquire);
    if count == 0 || si.si_code != TRAP_PERF {
        return false;
    }
    // SAFETY: for `TRAP_PERF` the kernel fills `_sigfault._perf._data`, at
    // byte 24 of `siginfo_t` on x86-64 (after `si_addr`).
    let data = unsafe { (si as *const libc::siginfo_t).cast::<u8>().add(24).cast::<u64>().read_unaligned() };
    let i = (data & 0xff) as usize;
    if data & !0xff != SIG_TAG || i >= count {
        return false;
    }
    let watch = &WATCHES[i];
    let n = watch.hits.fetch_add(1, Ordering::Relaxed) + 1;
    let max = watch.max_hits.load(Ordering::Relaxed);
    if n >= max {
        for slot in &FDS[i] {
            let fd = slot.load(Ordering::Acquire);
            if fd >= 0 {
                // SAFETY: async-signal-safe ioctl on our perf fd; children follow the parent.
                unsafe { libc::ioctl(fd, PERF_EVENT_IOC_DISABLE, 0) };
            }
        }
    }
    if n > max {
        return true;
    }
    log_hit(i, n, uc);
    true
}

fn log_hit(i: usize, n: u64, uc: &libc::ucontext_t) {
    let watch = &WATCHES[i];
    let addr = watch.addr.load(Ordering::Acquire);
    let now = asm::read64(addr).unwrap_or(0);
    let before = watch.last.swap(now, Ordering::Relaxed);
    let g = &uc.uc_mcontext.gregs;
    let mut line = probes::Buf::new();
    let _ = write!(line, "VIctory: watch #{i} #{n} [{addr:#x}] {before:#018x} -> {now:#018x}");
    if let Some(next) = asm::read64(addr.wrapping_add(8)) {
        let _ = write!(line, " (next {next:#018x})");
    }
    let _ = write!(line, " after ");
    write_addr(&mut line, g[libc::REG_RIP as usize] as u64);
    for (name, reg) in [("rAX", 0), ("rCX", 1), ("rDX", 2), ("rBX", 3), ("rSI", 6), ("rDI", 7), ("r8", 8), ("r9", 9)] {
        if let Some(v) = probes::reg_value(g, reg) {
            let _ = write!(line, " {name}={v:#x}");
        }
    }
    // Image addresses on the stack: return addresses, mostly, nearest first.
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let text = base + 0x1000..base + IMAGE_SIZE.load(Ordering::Relaxed);
    let rsp = g[libc::REG_RSP as usize] as u64;
    let _ = write!(line, " stack:");
    let mut found = 0;
    for k in 0..96u64 {
        let Some(v) = asm::read64(rsp.wrapping_add(k * 8)) else {
            break;
        };
        if text.contains(&v) {
            let _ = write!(line, " +{:#x}", v - base);
            found += 1;
            if found == 8 {
                break;
            }
        }
    }
    let _ = writeln!(line);
    probes::emit(&line);
}

fn parse_hex(text: &str) -> Option<u64> {
    let t = text.trim();
    let t = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    u64::from_str_radix(t, 16).ok()
}

fn parse_spec(raw: &str) -> Option<Spec> {
    let mut parts = raw.split(':').map(str::trim);
    let target = parts.next()?;
    let len = match parts.next().filter(|s| !s.is_empty()) {
        Some(l) => l.parse::<u64>().ok().filter(|l| matches!(l, 1 | 2 | 4 | 8))?,
        None => 8,
    };
    let hits = match parts.next().filter(|s| !s.is_empty()) {
        Some(c) => c.parse::<u64>().ok()?.max(1),
        None => DEFAULT_HITS,
    };
    let (deref, target) = match target.strip_prefix('*') {
        Some(rest) => (true, rest),
        None => (false, target),
    };
    let (rva, target) = match target.strip_prefix('+') {
        Some(rest) => (true, rest),
        None => (false, target),
    };
    let (num, off) = match target.split_once('+') {
        Some((n, o)) => (n, parse_hex(o)?),
        None => (target, 0),
    };
    let n = parse_hex(num)?;
    let base = if rva { Base::Rva(n) } else { Base::Va(n) };
    Some(Spec { base, deref, off, len, hits })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_watch_specs() {
        let s = |base, deref, off, len, hits| Some(Spec { base, deref, off, len, hits });
        assert_eq!(parse_spec("*+0x98448a8+8"), s(Base::Rva(0x98448a8), true, 8, 8, DEFAULT_HITS));
        assert_eq!(parse_spec("+0x98448a8:8:3"), s(Base::Rva(0x98448a8), false, 0, 8, 3));
        assert_eq!(parse_spec("0x1498448a8+0x10:4"), s(Base::Va(0x1498448a8), false, 0x10, 4, DEFAULT_HITS));
        assert_eq!(parse_spec("*0x7f00:2::"), s(Base::Va(0x7f00), true, 0, 2, DEFAULT_HITS));
        assert_eq!(parse_spec("+0x10:3"), None);
        assert_eq!(parse_spec("nothex"), None);
    }

    #[test]
    fn resolves_and_aligns() {
        let spec = Spec { base: Base::Rva(0x10), deref: false, off: 0x7f0003, len: 8, hits: 1 };
        assert_eq!(resolve(&spec, 0x1_4000_0000), Some(0x1_4000_0000 + 0x7f0010));
    }
}
