//! Zero-rebuild live probe breakpoints via `VICTORY_BREAK_RVA=<rva>[:count][,...]`.
//!
//! Places temporary `int3` (`0xCC`) traps on guest RVAs after the main image is
//! mapped. When hit, the signal handler logs registers and safe ASCII/UTF-16LE
//! argument previews to stderr, restores the original byte, single-steps via
//! `EFLAGS.TF`, and re-arms until `count` hits (default 5) are reached.
//!
//! Everything on the signal path is lock-free and zero-allocation.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::asm;

const MAX_PROBES: usize = 16;
const MAX_PENDING: usize = 32;
const DEFAULT_HITS: u64 = 5;

struct ProbeSlot {
    addr: AtomicUsize,
    rva: AtomicU64,
    orig_byte: AtomicU64,
    max_hits: AtomicU64,
    hits: AtomicU64,
    /// Optional register index (`0..16`, `u64::MAX` = none) to dereference on hit.
    deref_reg: AtomicU64,
    deref_off: AtomicU64,
}

impl ProbeSlot {
    const fn empty() -> Self {
        Self {
            addr: AtomicUsize::new(0),
            rva: AtomicU64::new(0),
            orig_byte: AtomicU64::new(0),
            max_hits: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            deref_reg: AtomicU64::new(u64::MAX),
            deref_off: AtomicU64::new(0),
        }
    }
}

struct PendingSlot {
    tid: AtomicU64,
    probe_idx: AtomicUsize,
}

impl PendingSlot {
    const fn empty() -> Self {
        Self {
            tid: AtomicU64::new(0),
            probe_idx: AtomicUsize::new(usize::MAX),
        }
    }
}

/// The main image, for the stack scan a hit appends.
static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static IMAGE_SIZE: AtomicUsize = AtomicUsize::new(0);
static PROBE_COUNT: AtomicUsize = AtomicUsize::new(0);
static PROBES: [ProbeSlot; MAX_PROBES] = [const { ProbeSlot::empty() }; MAX_PROBES];
static PENDING: [PendingSlot; MAX_PENDING] = [const { PendingSlot::empty() }; MAX_PENDING];
/// Where every hit is also written, whole: `<VICTORY_LOG_FILE>.probes`
/// (`run-*.log.probes` under a soak), or `-1`. stderr reaches a soak's
/// report only as its last few dozen lines, so a probe that fired 300 times
/// left 20 of them to read, none with a time or a thread.
static HITS_FD: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// Opens the hits file once, for probes and watchpoints alike.
pub(super) fn ensure_hits_file() {
    if HITS_FD.load(Ordering::Acquire) < 0 {
        open_hits_file();
    }
}

fn open_hits_file() {
    let Some(log) = std::env::var_os("VICTORY_LOG_FILE") else {
        return;
    };
    let mut path = log;
    path.push(".probes");
    let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    else {
        return;
    };
    use std::os::fd::IntoRawFd as _;
    HITS_FD.store(file.into_raw_fd(), Ordering::Release);
    eprintln!(
        "VIctory: probe hits are written to {}",
        std::path::Path::new(&path).display()
    );
}

/// Installs any probes requested by `VICTORY_BREAK_RVA` into the main image at `base`.
pub fn install(base: usize, image_size: usize) {
    let Ok(spec) = std::env::var("VICTORY_BREAK_RVA") else {
        return;
    };
    IMAGE_BASE.store(base, Ordering::Relaxed);
    IMAGE_SIZE.store(image_size, Ordering::Relaxed);
    ensure_hits_file();
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
    let mut installed = PROBE_COUNT.load(Ordering::Relaxed);
    for raw in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if installed >= MAX_PROBES {
            note(format_args!(
                "VICTORY_BREAK_RVA limit ({MAX_PROBES}) reached, skipping {raw}"
            ));
            break;
        }
        let Some((rva, max_hits, deref)) = parse_spec(raw) else {
            note(format_args!(
                "ignoring malformed VICTORY_BREAK_RVA entry `{raw}`"
            ));
            continue;
        };
        if (rva as usize) >= image_size {
            note(format_args!(
                "probe +{rva:#x} is outside image size {image_size:#x}"
            ));
            continue;
        }
        let addr = base + rva as usize;
        let page = addr & !(page_size - 1);
        // SAFETY: `addr` lies inside the mapped main image. Making the page RWX
        // allows the signal handler to toggle the trap byte without syscalls.
        let rc = unsafe {
            libc::mprotect(
                page as *mut libc::c_void,
                page_size,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            )
        };
        if rc != 0 {
            note(format_args!("mprotect failed for probe +{rva:#x}"));
            continue;
        }
        let orig = unsafe { *(addr as *const u8) };
        let slot = &PROBES[installed];
        slot.addr.store(addr, Ordering::Relaxed);
        slot.rva.store(rva, Ordering::Relaxed);
        slot.orig_byte.store(u64::from(orig), Ordering::Relaxed);
        slot.max_hits.store(max_hits, Ordering::Relaxed);
        slot.hits.store(0, Ordering::Relaxed);
        let (dreg, doff) = deref.unwrap_or((u64::MAX, 0));
        slot.deref_reg.store(dreg, Ordering::Relaxed);
        slot.deref_off.store(doff, Ordering::Relaxed);
        installed += 1;
        PROBE_COUNT.store(installed, Ordering::Release);
        // SAFETY: page was just made writable; arm the int3 trap.
        unsafe { (addr as *mut u8).write_volatile(0xCC) };
        note(format_args!(
            "probe armed at +{rva:#x} (va {addr:#x}, max {max_hits} hits)"
        ));
    }
}

/// Handles a `SIGTRAP` (`trap == 3`, `int3`) if it belongs to a registered probe.
/// Returns `true` if handled (signal handler should return directly to guest).
pub(crate) fn on_int3(uc: &mut libc::ucontext_t) -> bool {
    if super::tee::on_int3(uc) {
        return true;
    }
    let count = PROBE_COUNT.load(Ordering::Acquire);
    if count == 0 {
        return false;
    }
    let rip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as usize;
    let hit_addr = rip.wrapping_sub(1);
    let Some(idx) = (0..count).find(|&i| PROBES[i].addr.load(Ordering::Relaxed) == hit_addr) else {
        return false;
    };
    let slot = &PROBES[idx];
    let hit_num = slot.hits.fetch_add(1, Ordering::Relaxed) + 1;
    let max_hits = slot.max_hits.load(Ordering::Relaxed);
    let rva = slot.rva.load(Ordering::Relaxed);
    let orig = slot.orig_byte.load(Ordering::Relaxed) as u8;

    let dreg = slot.deref_reg.load(Ordering::Relaxed);
    let doff = slot.deref_off.load(Ordering::Relaxed);
    log_hit(rva, hit_num, dreg, doff, uc);

    // SAFETY: `install` made this page RWX. Restore original instruction byte.
    unsafe { (hit_addr as *mut u8).write_volatile(orig) };
    uc.uc_mcontext.gregs[libc::REG_RIP as usize] = hit_addr as i64;

    if hit_num < max_hits && record_pending(current_tid(), idx) {
        uc.uc_mcontext.gregs[libc::REG_EFL as usize] |= 0x100; // TF: single-step to re-arm
    }
    true
}

/// Handles a `SIGTRAP` (`trap == 1`, single-step) to re-arm a probe after stepping over it.
pub(crate) fn on_single_step(uc: &mut libc::ucontext_t) -> bool {
    if super::tee::on_single_step(uc) {
        return true;
    }
    if PROBE_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let Some(idx) = take_pending(current_tid()) else {
        return false;
    };
    let addr = PROBES[idx].addr.load(Ordering::Relaxed);
    if addr != 0 {
        // SAFETY: `install` made this page RWX. Re-arm the int3 trap.
        unsafe { (addr as *mut u8).write_volatile(0xCC) };
    }
    uc.uc_mcontext.gregs[libc::REG_EFL as usize] &= !0x100;
    true
}

pub(super) fn current_tid() -> u64 {
    // SAFETY: `gettid` syscall has no side effects and is async-signal-safe.
    unsafe { libc::syscall(libc::SYS_gettid) as u64 }
}

fn record_pending(tid: u64, probe_idx: usize) -> bool {
    for slot in &PENDING {
        if slot
            .tid
            .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            slot.probe_idx.store(probe_idx, Ordering::Release);
            return true;
        }
    }
    false
}

fn take_pending(tid: u64) -> Option<usize> {
    for slot in &PENDING {
        if slot.tid.load(Ordering::Acquire) == tid {
            let idx = slot.probe_idx.swap(usize::MAX, Ordering::AcqRel);
            slot.tid.store(0, Ordering::Release);
            if idx != usize::MAX {
                return Some(idx);
            }
        }
    }
    None
}

pub(super) struct Buf {
    pub(super) data: [u8; 768],
    pub(super) len: usize,
}

impl Buf {
    pub(super) const fn new() -> Self {
        Self {
            data: [0; 768],
            len: 0,
        }
    }
}

impl std::fmt::Write for Buf {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let take = s.len().min(self.data.len() - self.len);
        self.data[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

pub(super) fn reg_value(g: &[libc::greg_t; 23], idx: u64) -> Option<u64> {
    let reg = match idx {
        0 => libc::REG_RAX,
        1 => libc::REG_RCX,
        2 => libc::REG_RDX,
        3 => libc::REG_RBX,
        4 => libc::REG_RSP,
        5 => libc::REG_RBP,
        6 => libc::REG_RSI,
        7 => libc::REG_RDI,
        8 => libc::REG_R8,
        9 => libc::REG_R9,
        10 => libc::REG_R10,
        11 => libc::REG_R11,
        12 => libc::REG_R12,
        13 => libc::REG_R13,
        14 => libc::REG_R14,
        15 => libc::REG_R15,
        _ => return None,
    };
    Some(g[reg as usize] as u64)
}

fn log_hit(rva: u64, hit_num: u64, dreg: u64, doff: u64, uc: &libc::ucontext_t) {
    let g = &uc.uc_mcontext.gregs;
    let rax = g[libc::REG_RAX as usize] as u64;
    let rcx = g[libc::REG_RCX as usize] as u64;
    let rdx = g[libc::REG_RDX as usize] as u64;
    let r8 = g[libc::REG_R8 as usize] as u64;
    let r9 = g[libc::REG_R9 as usize] as u64;
    let rsi = g[libc::REG_RSI as usize] as u64;
    let rdi = g[libc::REG_RDI as usize] as u64;
    let r12 = g[libc::REG_R12 as usize] as u64;
    let r13 = g[libc::REG_R13 as usize] as u64;
    let r14 = g[libc::REG_R14 as usize] as u64;
    let r15 = g[libc::REG_R15 as usize] as u64;

    let mut line = Buf::new();
    let _ = write!(
        line,
        "VIctory: probe +{rva:#x} #{hit_num} rCX={rcx:#x} rDX={rdx:#x} r8={r8:#x} r9={r9:#x} rAX={rax:#x} rSI={rsi:#x} rDI={rdi:#x} r12={r12:#x} r13={r13:#x} r14={r14:#x} r15={r15:#x}"
    );
    for (name, val) in [("rCX", rcx), ("rDX", rdx), ("r8", r8), ("r9", r9)] {
        append_preview(&mut line, name, val);
    }
    if let Some(base) = reg_value(g, dreg) {
        let addr = base.wrapping_add(doff);
        if (0x10000..0x0000_8000_0000_0000).contains(&addr) {
            if let (Some(w0), Some(w1)) = (asm::read64(addr), asm::read64(addr.wrapping_add(8))) {
                let _ = write!(line, " *({addr:#x})={w0:#018x},{w1:#018x}");
            }
        }
    }
    // Image addresses on the stack, nearest first: the callers (unverified, a
    // stale word reads like a return address), so a hit says who was running.
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let text = base + 0x1000..base + IMAGE_SIZE.load(Ordering::Relaxed);
    let rsp = g[libc::REG_RSP as usize] as u64;
    let _ = write!(line, " stack:");
    let mut found = 0;
    for k in 0..64u64 {
        let Some(v) = asm::read64(rsp.wrapping_add(k * 8)) else {
            break;
        };
        if text.contains(&(v as usize)) {
            let _ = write!(line, " +{:#x}", v as usize - base);
            found += 1;
            if found == 8 {
                break;
            }
        }
    }
    let _ = writeln!(line);
    emit(&line);
}

/// A status line (armed, refused) through [`emit`], so it lands in the hits
/// file beside the hits it explains: `run-*.log` only takes tracing output.
pub(super) fn note(args: std::fmt::Arguments<'_>) {
    let mut line = Buf::new();
    let _ = writeln!(line, "VIctory: {args}");
    emit(&line);
}

/// Writes a finished `VIctory: ...` line to stderr and, with the wall-clock
/// time and thread in front, to the hits file. Async-signal-safe.
pub(super) fn emit(line: &Buf) {
    // SAFETY: async-signal-safe write to stderr.
    unsafe { libc::write(2, line.data.as_ptr().cast(), line.len) };
    let fd = HITS_FD.load(Ordering::Acquire);
    if fd >= 0 {
        // The same line, after the wall-clock time (the log's own clock, so
        // the two read side by side) and the thread. `clock_gettime`,
        // `gettid` and `write` are async-signal-safe.
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: writes the timespec on our stack.
        unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut now) };
        let mut head = Buf::new();
        let secs_of_day = now.tv_sec.rem_euclid(86_400);
        let _ = write!(
            head,
            "{:02}:{:02}:{:02}.{:06} tid={} ",
            secs_of_day / 3600,
            secs_of_day / 60 % 60,
            secs_of_day % 60,
            now.tv_nsec / 1000,
            current_tid()
        );
        let body = line.data[..line.len]
            .strip_prefix(b"VIctory: ")
            .unwrap_or(&line.data[..line.len]);
        // SAFETY: async-signal-safe writes to a file this module opened.
        unsafe {
            libc::write(fd, head.data.as_ptr().cast(), head.len);
            libc::write(fd, body.as_ptr().cast(), body.len());
        }
    }
}

fn append_preview(out: &mut Buf, name: &str, addr: u64) {
    if !(0x10000..0x0000_8000_0000_0000).contains(&addr) {
        return;
    }
    let mut raw = [0u8; 40];
    let mut len = 0usize;
    for i in 0..5u64 {
        let Some(w) = asm::read64(addr.wrapping_add(i * 8)) else {
            break;
        };
        raw[len..len + 8].copy_from_slice(&w.to_le_bytes());
        len += 8;
    }
    if len < 4 {
        return;
    }
    let ascii = raw[..len]
        .iter()
        .take_while(|&&b| (0x20..0x7f).contains(&b))
        .count();
    if ascii >= 4 {
        if let Ok(s) = std::str::from_utf8(&raw[..ascii]) {
            let _ = write!(out, " {name}=\"{s}\"");
            return;
        }
    }
    let mut wbuf = [0u8; 20];
    let mut wlen = 0usize;
    for pair in raw[..len].chunks_exact(2) {
        let ch = u16::from_le_bytes([pair[0], pair[1]]);
        if ch == 0 {
            break;
        }
        if (0x20..0x7f).contains(&ch) && wlen < wbuf.len() {
            wbuf[wlen] = ch as u8;
            wlen += 1;
        } else {
            return;
        }
    }
    if wlen >= 4 {
        if let Ok(s) = std::str::from_utf8(&wbuf[..wlen]) {
            let _ = write!(out, " {name}=L\"{s}\"");
        }
    }
}

fn parse_deref(raw: &str) -> Option<(u64, u64)> {
    let inner = raw.trim().strip_prefix('[')?.strip_suffix(']')?.trim();
    let (reg_s, off_s) = match inner.split_once('+') {
        Some((r, o)) => (r.trim(), Some(o.trim())),
        None => (inner, None),
    };
    let idx = match reg_s.to_ascii_lowercase().as_str() {
        "rax" => 0,
        "rcx" => 1,
        "rdx" => 2,
        "rbx" => 3,
        "rsp" => 4,
        "rbp" => 5,
        "rsi" => 6,
        "rdi" => 7,
        "r8" => 8,
        "r9" => 9,
        "r10" => 10,
        "r11" => 11,
        "r12" => 12,
        "r13" => 13,
        "r14" => 14,
        "r15" => 15,
        _ => return None,
    };
    let off = match off_s {
        Some(o) => {
            let h = o.trim_start_matches("0x").trim_start_matches("0X");
            u64::from_str_radix(h, 16).ok()?
        }
        None => 0,
    };
    Some((idx, off))
}

fn parse_spec(raw: &str) -> Option<(u64, u64, Option<(u64, u64)>)> {
    let mut parts = raw.split(':');
    let rva_s = parts.next()?.trim();
    let count_s = parts.next().map(str::trim).filter(|s| !s.is_empty());
    let deref_s = parts.next().map(str::trim).filter(|s| !s.is_empty());
    let hex = rva_s
        .trim_start_matches('+')
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    let rva = u64::from_str_radix(hex, 16).ok()?;
    let (hits, deref) = match (count_s, deref_s) {
        (Some(c), Some(d)) => (c.parse::<u64>().ok()?.max(1), parse_deref(d)),
        (Some(c), None) if c.starts_with('[') => (DEFAULT_HITS, parse_deref(c)),
        (Some(c), None) => (c.parse::<u64>().ok()?.max(1), None),
        (None, _) => (DEFAULT_HITS, None),
    };
    Some((rva, hits, deref))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_probe_specs() {
        assert_eq!(
            parse_spec("0x2236e6e"),
            Some((0x2236e6e, DEFAULT_HITS, None))
        );
        assert_eq!(parse_spec("+0x1234:10"), Some((0x1234, 10, None)));
        assert_eq!(
            parse_spec("2236e6e:1:[r15+0x10]"),
            Some((0x2236e6e, 1, Some((15, 0x10))))
        );
        assert_eq!(
            parse_spec("0x292d610:[rsi]"),
            Some((0x292d610, DEFAULT_HITS, Some((6, 0))))
        );
        assert_eq!(parse_spec("nothex"), None);
    }
}
