//! Lock-free inline argument string previews for [`crate::trace`].
//!
//! Captures short UTF-8 previews of path/string arguments at `trace_enter` time
//! (before stack-allocated guest buffers are overwritten), using fault-safe
//! memory reads on Linux so an invalid guest pointer can never crash tracing.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::trace::TRACE_DEPTH;

/// Maximum preview bytes stored per ring slot.
pub const PREVIEW_CAP: usize = 56;

static PREVIEW_LEN: [AtomicU8; TRACE_DEPTH] = [const { AtomicU8::new(0) }; TRACE_DEPTH];
static PREVIEW_BUF: [[AtomicU8; PREVIEW_CAP]; TRACE_DEPTH] =
    [const { [const { AtomicU8::new(0) }; PREVIEW_CAP] }; TRACE_DEPTH];

/// Precomputed at import binding time so `trace_enter` never string-matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewKind {
    None,
    Utf16A,
    AsciiA,
    AsciiB,
    AsciiC,
    Utf16C,
}

/// Classifies an HLE import (`dll!symbol`) for argument string preview capture.
///
/// Captures OS/file/DLL/debug APIs while skipping hot CRT string routines
/// (`strlen`, `strcmp`, `atoi`, etc.) that execute hundreds of thousands of times
/// during boot.
pub fn kind_of(name: &str) -> PreviewKind {
    let sym = name.rsplit_once('!').map_or(name, |(_, s)| s);
    match sym {
        "GetFileAttributesW"
        | "GetFileAttributesExW"
        | "CreateFileW"
        | "CreateFile2"
        | "DeleteFileW"
        | "CreateDirectoryW"
        | "FindFirstFileW"
        | "FindFirstFileExW"
        | "LoadLibraryW"
        | "LoadLibraryExW"
        | "GetModuleHandleW"
        | "GetModuleHandleExW"
        | "OutputDebugStringW"
        | "SetCurrentDirectoryW"
        | "MoveFileExW"
        | "GetFullPathNameW"
        | "OpenFileMappingW"
        | "_wfopen" => PreviewKind::Utf16A,

        "GetFileAttributesA"
        | "CreateFileA"
        | "DeleteFileA"
        | "CreateDirectoryA"
        | "FindFirstFileA"
        | "LoadLibraryA"
        | "LoadLibraryExA"
        | "GetModuleHandleA"
        | "OutputDebugStringA"
        | "fopen"
        | "getenv" => PreviewKind::AsciiA,

        "GetProcAddress" => PreviewKind::AsciiB,
        "MultiByteToWideChar" => PreviewKind::AsciiC,
        "WideCharToMultiByte" => PreviewKind::Utf16C,
        _ => PreviewKind::None,
    }
}

/// Clears and optionally populates the argument preview for `slot` at call entry.
pub fn capture(slot: usize, kind: PreviewKind, a: u64, b: u64, c: u64) {
    PREVIEW_LEN[slot].store(0, Ordering::Relaxed);
    if kind == PreviewKind::None {
        return;
    }
    let mut out = [0u8; PREVIEW_CAP];
    let len = match kind {
        PreviewKind::None => 0,
        PreviewKind::Utf16A => read_utf16(a, &mut out),
        PreviewKind::AsciiA => read_ascii(a, &mut out),
        PreviewKind::AsciiB => read_ascii(b, &mut out),
        PreviewKind::AsciiC => read_ascii(c, &mut out),
        PreviewKind::Utf16C => read_utf16(c, &mut out),
    };
    if len == 0 {
        return;
    }
    let capped = len.min(PREVIEW_CAP);
    for (dst, &byte) in PREVIEW_BUF[slot][..capped].iter().zip(&out[..capped]) {
        dst.store(byte, Ordering::Relaxed);
    }
    PREVIEW_LEN[slot].store(capped as u8, Ordering::Relaxed);
}

/// Copies the recorded preview for `slot` into `out` and returns its byte length.
pub fn copy_preview(slot: usize, out: &mut [u8; PREVIEW_CAP]) -> usize {
    let len = (PREVIEW_LEN[slot].load(Ordering::Relaxed) as usize).min(PREVIEW_CAP);
    for (dst, src) in out[..len].iter_mut().zip(&PREVIEW_BUF[slot][..len]) {
        *dst = src.load(Ordering::Relaxed);
    }
    len
}

fn read_pair(a: u64, b: u64, wide: bool, out: &mut [u8; PREVIEW_CAP]) -> usize {
    let mut left = [0u8; 24];
    let mut right = [0u8; 24];
    let l = if wide {
        read_utf16_into(a, &mut left)
    } else {
        read_ascii_into(a, &mut left)
    };
    let r = if wide {
        read_utf16_into(b, &mut right)
    } else {
        read_ascii_into(b, &mut right)
    };
    if l == 0 && r == 0 {
        return 0;
    }
    let mut n = 0usize;
    let mut push = |bytes: &[u8]| {
        let take = bytes.len().min(out.len().saturating_sub(n));
        out[n..n + take].copy_from_slice(&bytes[..take]);
        n += take;
    };
    push(&left[..l]);
    push(b"\" vs \"");
    push(&right[..r]);
    n
}

fn read_ascii(ptr: u64, out: &mut [u8; PREVIEW_CAP]) -> usize {
    read_ascii_into(ptr, out)
}

fn read_utf16(ptr: u64, out: &mut [u8; PREVIEW_CAP]) -> usize {
    read_utf16_into(ptr, out)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn safe_read64(addr: u64) -> Option<u64> {
    if !(0x10000..0x0000_8000_0000_0000).contains(&addr) {
        return None;
    }
    crate::linux::asm::read64(addr)
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn safe_read64(_addr: u64) -> Option<u64> {
    None
}

fn read_ascii_into(ptr: u64, out: &mut [u8]) -> usize {
    if ptr < 0x10000 {
        return 0;
    }
    let mut n = 0usize;
    let mut off = 0u64;
    while n < out.len() {
        let Some(word) = safe_read64(ptr.wrapping_add(off)) else {
            break;
        };
        let bytes = word.to_le_bytes();
        for &b in &bytes {
            if b == 0 {
                return n;
            }
            if n >= out.len() {
                return n;
            }
            out[n] = sanitize(b);
            n += 1;
        }
        off += 8;
    }
    n
}

fn read_utf16_into(ptr: u64, out: &mut [u8]) -> usize {
    if ptr < 0x10000 {
        return 0;
    }
    let mut n = 0usize;
    let mut off = 0u64;
    while n < out.len() {
        let Some(word) = safe_read64(ptr.wrapping_add(off)) else {
            break;
        };
        let bytes = word.to_le_bytes();
        for pair in bytes.chunks_exact(2) {
            let ch = u16::from_le_bytes([pair[0], pair[1]]);
            if ch == 0 {
                return n;
            }
            if n >= out.len() {
                return n;
            }
            let b = if ch < 0x80 { ch as u8 } else { b'?' };
            out[n] = sanitize(b);
            n += 1;
        }
        off += 8;
    }
    n
}

fn sanitize(b: u8) -> u8 {
    match b {
        0x20..=0x7e if b != b'"' => b,
        b'"' => b'\'',
        _ => b'.',
    }
}
