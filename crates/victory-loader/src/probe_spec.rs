//! The portable half of the live probes: `VICTORY_BREAK_RVA` (int3 probes)
//! and `VICTORY_WATCH_WRITE` (hardware write watchpoints).
//!
//! What a probe is told (`<rva>[:count][:[reg+off]]`, `<target>[:len[:count]]`)
//! and how a hit is printed do not depend on the host; how a trap is taken
//! (signals and `perf_event_open` on Linux, a vectored handler and the debug
//! registers in a thread `CONTEXT` on Windows) does. Both platform halves
//! parse here and format here, so a hit reads the same on either.

use std::fmt::Write as _;

/// Hits logged per `--break` probe when the spec gives no count.
pub const DEFAULT_BREAK_HITS: u64 = 5;
/// Hits logged per `--watch-write` watch when the spec gives no count.
pub const DEFAULT_WATCH_HITS: u64 = 20;
/// At most this many watches: the CPU's debug registers.
pub const MAX_WATCHES: usize = 4;

/// A register to dereference on a probe hit: x86 numbering (rax, rcx, rdx,
/// rbx, rsp, rbp, rsi, rdi, r8..r15) and a byte offset.
pub type Deref = (u64, u64);

fn parse_hex(text: &str) -> Option<u64> {
    let t = text.trim();
    let t = t
        .strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .unwrap_or(t);
    u64::from_str_radix(t, 16).ok()
}

/// `[reg]` or `[reg+0xoff]` as (register number, offset).
pub fn parse_deref(raw: &str) -> Option<Deref> {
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
        Some(o) => parse_hex(o)?,
        None => 0,
    };
    Some((idx, off))
}

/// One `VICTORY_BREAK_RVA` entry: (rva, hits, deref).
pub fn parse_break_spec(raw: &str) -> Option<(u64, u64, Option<Deref>)> {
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
        (Some(c), None) if c.starts_with('[') => (DEFAULT_BREAK_HITS, parse_deref(c)),
        (Some(c), None) => (c.parse::<u64>().ok()?.max(1), None),
        (None, _) => (DEFAULT_BREAK_HITS, None),
    };
    Some((rva, hits, deref))
}

/// Where a watch's target address starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    /// An absolute address.
    Va(u64),
    /// An offset into the main image.
    Rva(u64),
}

/// One `VICTORY_WATCH_WRITE` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub base: Base,
    /// `*`: the target is the pointer stored at `base`, plus `off`.
    pub deref: bool,
    pub off: u64,
    /// 1, 2, 4 or 8 bytes.
    pub len: u64,
    pub hits: u64,
}

/// `<target>[:len[:count]]`, where `<target>` is `0xVA`, `+RVA`, either with
/// `+off`, optionally behind a `*` (follow the pointer there first).
pub fn parse_watch_spec(raw: &str) -> Option<Spec> {
    let mut parts = raw.split(':').map(str::trim);
    let target = parts.next()?;
    let len = match parts.next().filter(|s| !s.is_empty()) {
        Some(l) => l
            .parse::<u64>()
            .ok()
            .filter(|l| matches!(l, 1 | 2 | 4 | 8))?,
        None => 8,
    };
    let hits = match parts.next().filter(|s| !s.is_empty()) {
        Some(c) => c.parse::<u64>().ok()?.max(1),
        None => DEFAULT_WATCH_HITS,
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
    Some(Spec {
        base,
        deref,
        off,
        len,
        hits,
    })
}

/// A readable word of memory, or `None` when the address would fault.
pub type Reader<'a> = &'a dyn Fn(u64) -> Option<u64>;

/// ` name="text"` (or `L"text"`) when `addr` points at printable ASCII or
/// UTF-16, so a probe on a function that takes a string says which string.
pub fn append_preview(out: &mut String, name: &str, addr: u64, read: Reader<'_>) {
    if !(0x10000..0x0000_8000_0000_0000).contains(&addr) {
        return;
    }
    let mut raw = [0u8; 40];
    let mut len = 0usize;
    for i in 0..5u64 {
        let Some(w) = read(addr.wrapping_add(i * 8)) else {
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
    if ascii >= 4
        && let Ok(s) = std::str::from_utf8(&raw[..ascii])
    {
        let _ = write!(out, " {name}=\"{s}\"");
        return;
    }
    let mut wide = String::new();
    for pair in raw[..len].as_chunks::<2>().0 {
        let ch = u16::from_le_bytes([pair[0], pair[1]]);
        if ch == 0 {
            break;
        }
        if (0x20..0x7f).contains(&ch) && wide.len() < 20 {
            wide.push(ch as u8 as char);
        } else {
            return;
        }
    }
    if wide.len() >= 4 {
        let _ = write!(out, " {name}=L\"{wide}\"");
    }
}

/// The image addresses among the words at `rsp` (callers, unverified: a stale
/// word reads like a return address), nearest first, as ` stack: +rva ...`.
pub fn append_stack(
    out: &mut String,
    rsp: u64,
    base: u64,
    size: u64,
    words: u64,
    read: Reader<'_>,
) {
    let image = base + 0x1000..base + size;
    let _ = write!(out, " stack:");
    let mut found = 0;
    for k in 0..words {
        let Some(v) = read(rsp.wrapping_add(k * 8)) else {
            break;
        };
        if image.contains(&v) {
            let _ = write!(out, " +{:#x}", v - base);
            found += 1;
            if found == 8 {
                break;
            }
        }
    }
}

/// The registers a probe line prints, x86 numbering.
pub struct Regs(pub [u64; 16]);

#[allow(clippy::too_many_arguments)]
/// One probe hit as a line (without the newline).
pub fn probe_line(
    rva: u64,
    hit: u64,
    regs: &Regs,
    deref: Option<Deref>,
    base: u64,
    size: u64,
    rsp: u64,
    read: Reader<'_>,
) -> String {
    let r = &regs.0;
    let mut line = String::with_capacity(512);
    let _ = write!(
        line,
        "VIctory: probe +{rva:#x} #{hit} rCX={:#x} rDX={:#x} r8={:#x} r9={:#x} rAX={:#x} rSI={:#x} rDI={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
        r[1], r[2], r[8], r[9], r[0], r[6], r[7], r[12], r[13], r[14], r[15]
    );
    for (name, val) in [("rCX", r[1]), ("rDX", r[2]), ("r8", r[8]), ("r9", r[9])] {
        append_preview(&mut line, name, val, read);
    }
    if let Some((reg, off)) = deref
        && let Some(&b) = r.get(reg as usize)
    {
        let addr = b.wrapping_add(off);
        if (0x10000..0x0000_8000_0000_0000).contains(&addr)
            && let (Some(w0), Some(w1)) = (read(addr), read(addr.wrapping_add(8)))
        {
            let _ = write!(line, " *({addr:#x})={w0:#018x},{w1:#018x}");
        }
    }
    append_stack(&mut line, rsp, base, size, 64, read);
    line
}

#[allow(clippy::too_many_arguments)]
/// One watch hit as a line (without the newline). `at` is the address
/// printed for the instruction after the store, already `+rva` or absolute.
pub fn watch_line(
    index: usize,
    hit: u64,
    addr: u64,
    before: u64,
    now: u64,
    next: Option<u64>,
    at: &str,
    regs: &Regs,
    base: u64,
    size: u64,
    rsp: u64,
    read: Reader<'_>,
) -> String {
    let r = &regs.0;
    let mut line = String::with_capacity(512);
    let _ = write!(
        line,
        "VIctory: watch #{index} #{hit} [{addr:#x}] {before:#018x} -> {now:#018x}"
    );
    if let Some(next) = next {
        let _ = write!(line, " (next {next:#018x})");
    }
    let _ = write!(line, " after {at}");
    for (name, reg) in [
        ("rAX", 0),
        ("rCX", 1),
        ("rDX", 2),
        ("rBX", 3),
        ("rSI", 6),
        ("rDI", 7),
        ("r8", 8),
        ("r9", 9),
    ] {
        let _ = write!(line, " {name}={:#x}", r[reg]);
    }
    append_stack(&mut line, rsp, base, size, 96, read);
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_break_specs() {
        assert_eq!(
            parse_break_spec("0x2236e6e"),
            Some((0x2236e6e, DEFAULT_BREAK_HITS, None))
        );
        assert_eq!(parse_break_spec("+0x1234:10"), Some((0x1234, 10, None)));
        assert_eq!(
            parse_break_spec("2236e6e:1:[r15+0x10]"),
            Some((0x2236e6e, 1, Some((15, 0x10))))
        );
        assert_eq!(
            parse_break_spec("0x292d610:[rsi]"),
            Some((0x292d610, DEFAULT_BREAK_HITS, Some((6, 0))))
        );
        assert_eq!(parse_break_spec("nothex"), None);
    }

    #[test]
    fn parses_watch_specs() {
        let s = parse_watch_spec("*+0x98448a8+8").unwrap();
        assert_eq!(s.base, Base::Rva(0x98448a8));
        assert!(s.deref);
        assert_eq!((s.off, s.len, s.hits), (8, 8, DEFAULT_WATCH_HITS));
        let s = parse_watch_spec("0x7ff000:4:3").unwrap();
        assert_eq!(s.base, Base::Va(0x7ff000));
        assert_eq!((s.len, s.hits), (4, 3));
        assert!(parse_watch_spec("0x10:3").is_none());
    }

    #[test]
    fn a_hit_line_names_its_string_and_stack() {
        let mem: Vec<u8> = b"hello world\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0".to_vec();
        let at = mem.as_ptr() as u64;
        let read = |a: u64| -> Option<u64> {
            let o = a.checked_sub(at)? as usize;
            let b = mem.get(o..o + 8)?;
            Some(u64::from_le_bytes(b.try_into().unwrap()))
        };
        let mut regs = Regs([0; 16]);
        regs.0[1] = at;
        let line = probe_line(0x1234, 1, &regs, None, 0x1000_0000, 0x10_0000, 0, &read);
        assert!(line.contains("probe +0x1234 #1"), "{line}");
        assert!(line.contains("rCX=\"hello world\""), "{line}");
    }
}
