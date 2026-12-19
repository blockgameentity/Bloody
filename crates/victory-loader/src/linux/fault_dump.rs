//! Rich, fault-safe register, pointer, and stack dumps for first-chance SEH reports.
//!
//! Uses [`super::asm::read64`] for every guest memory probe so an unmapped or
//! non-canonical register value can never fault inside the crash reporter.

use std::io::Write;

use super::asm;
use super::context::Context;

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSP: usize = 4;
const RBP: usize = 5;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R9: usize = 9;
const R10: usize = 10;
const R11: usize = 11;
const R12: usize = 12;
const R13: usize = 13;
const R14: usize = 14;
const R15: usize = 15;

/// Inline summary appended to the `VIctory: first chance ...` line (keeps format compatible).
pub(crate) fn format_inline(context: &Context) -> String {
    let g = &context.gpr;
    let first = g[RCX];
    let mut text = format!(
        " regs@fault[rAX={:#x} rCX={first:#x} rDX={:#x} r8={:#x} r9={:#x}]",
        g[RAX], g[RDX], g[R8], g[R9]
    );
    if let Some(words) = read_qwords(first, 4) {
        text.push_str(&format!(
            " [at rCX]={:#x},{:#x},{:#x},{:#x}",
            words[0], words[1], words[2], words[3]
        ));
        if let Some(slot) = safe_read64(words[0].wrapping_add(0xe0)) {
            text.push_str(&format!(" [vtable+0xe0]={slot:#x}"));
        }
    }
    text
}

/// Prints the remaining GPRs, pointed-to memory/string previews, and stack strings to stderr.
pub(crate) fn print_details(context: &Context) {
    let g = &context.gpr;
    eprintln!(
        "VIctory: fault regs  rBX={:#x} rSI={:#x} rDI={:#x} rBP={:#x} rSP={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
        g[RBX], g[RSI], g[RDI], g[RBP], g[RSP], g[R10], g[R11], g[R12], g[R13], g[R14], g[R15]
    );
    for (name, val) in [
        ("rCX", g[RCX]),
        ("rDX", g[RDX]),
        ("rSI", g[RSI]),
        ("rDI", g[RDI]),
        ("r8", g[R8]),
        ("r9", g[R9]),
        ("r12", g[R12]),
        ("r13", g[R13]),
        ("r14", g[R14]),
        ("r15", g[R15]),
        // `+0x4e9b578` (the fence-list walk): r15 is a 24-byte list node at
        // `slot+8` of a 32-byte slot. `r15-8` shows the whole slot (tag+i,
        // generation+size, owner, count+seal) and `r15-0x28` the slot below
        // it, which says whether the title's or our bytes lie over the node.
        ("r15-0x8", g[R15].wrapping_sub(0x8)),
        ("r15-0x28", g[R15].wrapping_sub(0x28)),
    ] {
        if let Some(words) = read_qwords(val, 4) {
            let preview = string_preview(val)
                .map(|s| format!(" {s}"))
                .unwrap_or_default();
            eprintln!(
                "VIctory: fault mem   [{name}={val:#x}] = {:#018x} {:#018x} {:#018x} {:#018x}{preview}",
                words[0], words[1], words[2], words[3]
            );
        }
    }
    print_stack_preview(g[RSP]);
    let _ = std::io::stderr().flush();
}

/// Scans `[rsp..rsp+0x80]` for readable qwords and embedded ASCII strings (e.g. decrypted stack paths).
fn print_stack_preview(rsp: u64) {
    let mut raw = [0u8; 0x80];
    let mut valid_bytes = 0usize;
    for i in 0..16u64 {
        let Some(w) = safe_read64(rsp.wrapping_add(i * 8)) else {
            break;
        };
        raw[(i as usize) * 8..(i as usize) * 8 + 8].copy_from_slice(&w.to_le_bytes());
        valid_bytes += 8;
    }
    if valid_bytes == 0 {
        return;
    }
    let mut strings = Vec::new();
    let mut i = 0usize;
    while i < valid_bytes {
        let start = i;
        while i < valid_bytes && (0x20..0x7f).contains(&raw[i]) {
            i += 1;
        }
        if i - start >= 4 {
            if let Ok(s) = std::str::from_utf8(&raw[start..i]) {
                strings.push(format!("[rsp+{start:#x}]=\"{s}\""));
            }
        }
        i += 1;
    }
    if !strings.is_empty() {
        eprintln!("VIctory: fault stack {}", strings.join("  "));
    }
}

pub(crate) fn safe_read64(addr: u64) -> Option<u64> {
    if !(0x10000..0x0000_8000_0000_0000).contains(&addr) {
        return None;
    }
    asm::read64(addr)
}

fn read_qwords(addr: u64, count: usize) -> Option<Vec<u64>> {
    if !(0x10000..0x0000_8000_0000_0000).contains(&addr) {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(asm::read64(addr.wrapping_add((i * 8) as u64))?);
    }
    Some(out)
}

/// Fault-safe ASCII or UTF-16LE string preview at `addr` (if >= 4 printable chars).
pub(crate) fn string_preview(addr: u64) -> Option<String> {
    let mut bytes = [0u8; 64];
    let mut len = 0usize;
    for i in 0..8u64 {
        let Some(w) = safe_read64(addr.wrapping_add(i * 8)) else {
            break;
        };
        bytes[len..len + 8].copy_from_slice(&w.to_le_bytes());
        len += 8;
    }
    if len < 4 {
        return None;
    }
    let ascii_len = bytes[..len]
        .iter()
        .take_while(|&&b| (0x20..0x7f).contains(&b))
        .count();
    if ascii_len >= 4 {
        let s = std::str::from_utf8(&bytes[..ascii_len]).ok()?;
        return Some(format!("\"{s}\""));
    }
    let mut utf16 = String::new();
    for pair in bytes[..len].chunks_exact(2) {
        let ch = u16::from_le_bytes([pair[0], pair[1]]);
        if ch == 0 {
            break;
        }
        if (0x20..0x7f).contains(&ch) {
            utf16.push(ch as u8 as char);
        } else {
            return None;
        }
    }
    (utf16.len() >= 4).then(|| format!("L\"{utf16}\""))
}
