//! SSE4a immediate `insertq` / `extrq` replaced in the title's code at their first `#UD` (Linux).
//!
//! Xbox Series titles are built for AMD Zen 2 and emit SSE4a `insertq` / `extrq`. Intel CPUs lack
//! SSE4a, so each execution takes a `SIGILL` (~1.1-3.4 us) even after `clzero` and `monitorx`/`mwaitx`
//! are patched. In w257-free, `game_scarlett_master.exe+0x2e7ff1` (`insertq xmm0, xmm1, 0x10, 0x10`)
//! took 12 samples across `jobs-23-24-25` (0.13 % of all samples, 0.29 % of title leaf samples).
//!
//! On the first `#UD` of an immediate-form `insertq` (`f2 [rex] 0f 78 /r imm8 imm8`, 6-7 bytes) or
//! `extrq` (`66 [rex] 0f 78 /0 imm8 imm8`, 6-7 bytes), `emulate::emulate_amd_only` emulates the
//! instruction as before and then replaces its bytes with `jmp rel32` (+ `nop`s) to a stub in the
//! near RWX pool (`emulate_clzero::room`). The stub uses legacy SSE instructions (`pextrw`/`pinsrw`
//! when `len == 16` and `idx % 16 == 0`, otherwise `movq`/`pinsrq`), preserving all GPRs, EFLAGS,
//! `XMM[127:64]`, and `YMM[255:128]`. `VICTORY_PATCH_SSE4A=0` keeps `#UD` emulation every time.

use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

use super::emulate::Sse4aOp;

static EMULATED: AtomicU64 = AtomicU64::new(0);
static PATCHED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

const TRIED: usize = 1024;
static TRIED_AT: [AtomicUsize; TRIED] = [const { AtomicUsize::new(0) }; TRIED];

/// 0 = unread, 1 = on, 2 = off.
static STATE: AtomicU8 = AtomicU8::new(0);

fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            // SAFETY: `getenv` reads the process environment, unchanged while the title runs.
            let raw = unsafe { libc::getenv(c"VICTORY_PATCH_SSE4A".as_ptr()) };
            // SAFETY: a non-null `getenv` result is NUL-terminated.
            let off = !raw.is_null() && unsafe { std::ffi::CStr::from_ptr(raw) }.to_bytes() == b"0";
            STATE.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
    }
}

/// Adds the SSE4a counters to a dump (`sse4a.*`).
pub fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("sse4a.emulated", EMULATED.load(Ordering::Relaxed)),
        ("sse4a.patched", PATCHED.load(Ordering::Relaxed)),
        ("sse4a.refused", REFUSED.load(Ordering::Relaxed)),
    ] {
        out.push((name.to_string(), v));
    }
}

fn first_try(at: usize) -> bool {
    for slot in &TRIED_AT {
        match slot.compare_exchange(0, at, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(now) if now == at => return false,
            Err(_) => {}
        }
    }
    false
}

struct Code {
    bytes: [u8; 96],
    len: usize,
}

impl Code {
    fn new() -> Self {
        Self { bytes: [0; 96], len: 0 }
    }

    fn push(&mut self, more: &[u8]) {
        self.bytes[self.len..self.len + more.len()].copy_from_slice(more);
        self.len += more.len();
    }

    /// `movq gpr (0=rax, 1=rcx), xmm` (legacy SSE2, preserves `YMM[255:128]` and EFLAGS).
    fn movq_gpr_xmm(&mut self, gpr: u8, xmm: usize) {
        let rex = 0x48 | if xmm >= 8 { 0x04 } else { 0 };
        let modrm = 0xc0 | (((xmm as u8) & 7) << 3) | (gpr & 7);
        self.push(&[0x66, rex, 0x0f, 0x7e, modrm]);
    }

    /// `pinsrq xmm, gpr, 0` (legacy SSE4.1, preserves `XMM[127:64]`, `YMM[255:128]`, and EFLAGS).
    fn pinsrq_xmm_gpr(&mut self, xmm: usize, gpr: u8) {
        let rex = 0x48 | if xmm >= 8 { 0x04 } else { 0 };
        let modrm = 0xc0 | (((xmm as u8) & 7) << 3) | (gpr & 7);
        self.push(&[0x66, rex, 0x0f, 0x3a, 0x22, modrm, 0x00]);
    }

    /// `pextrw eax, xmm, 0` (legacy SSE4.1, zero-extends word 0 into `eax`, preserves YMM/EFLAGS).
    fn pextrw_eax_xmm0(&mut self, xmm: usize) {
        self.push(&[0x66]);
        if xmm >= 8 {
            self.push(&[0x44]);
        }
        let modrm = 0xc0 | (((xmm as u8) & 7) << 3);
        self.push(&[0x0f, 0x3a, 0x15, modrm, 0x00]);
    }

    /// `pinsrw xmm, eax, word_idx` (legacy SSE2, preserves all other XMM/YMM bits and EFLAGS).
    fn pinsrw_xmm_eax(&mut self, xmm: usize, word_idx: u8) {
        self.push(&[0x66]);
        if xmm >= 8 {
            self.push(&[0x44]);
        }
        let modrm = 0xc0 | (((xmm as u8) & 7) << 3);
        self.push(&[0x0f, 0xc4, modrm, word_idx]);
    }

    fn jump(&mut self, place: usize, to: usize) -> Option<()> {
        let rel = i32::try_from(to as i64 - (place + self.len + 5) as i64).ok()?;
        self.push(&[0xe9]);
        self.push(&rel.to_le_bytes());
        Some(())
    }
}

/// Builds the replacement stub at `place` for immediate SSE4a `op` originally at `at`.
fn build_stub(at: usize, place: usize, op: Sse4aOp) -> Option<Code> {
    let (raw_n, raw_idx) = op.imm?;
    let (n, at_bit) = (u32::from(raw_n & 63), u32::from(raw_idx & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let back = at + op.len;
    let mut c = Code::new();

    if !op.extrq && bits == 16 && at_bit.is_multiple_of(16) {
        // Fast path (covers `game_scarlett_master.exe+0x2e7ff1`: `insertq xmm0, xmm1, 0x10, 0x10`):
        // no EFLAGS modified, only `rax` saved/restored, works even when `dst == src`.
        c.push(&[0x50]); // push rax
        c.pextrw_eax_xmm0(op.src);
        c.pinsrw_xmm_eax(op.dst, (at_bit / 16) as u8);
        c.push(&[0x58]); // pop rax
        c.jump(place, back)?;
        return Some(c);
    }

    if op.extrq {
        let target = op.src;
        c.push(&[0x9c, 0x50, 0x51]); // pushfq; push rax; push rcx
        c.movq_gpr_xmm(0, target);
        if at_bit != 0 {
            c.push(&[0x48, 0xc1, 0xe8, at_bit as u8]); // shr rax, at_bit
        }
        if mask != u64::MAX {
            c.push(&[0x48, 0xb9]); // mov rcx, mask
            c.push(&mask.to_le_bytes());
            c.push(&[0x48, 0x21, 0xc8]); // and rax, rcx
        }
        c.pinsrq_xmm_gpr(target, 0);
        c.push(&[0x59, 0x58, 0x9d]); // pop rcx; pop rax; popfq
        c.jump(place, back)?;
        return Some(c);
    }

    // General immediate `insertq xmm_dst, xmm_src, n, at_bit`.
    let clear_mask = !(mask << at_bit);
    c.push(&[0x9c, 0x50, 0x51, 0x52]); // pushfq; push rax; push rcx; push rdx
    c.movq_gpr_xmm(0, op.dst); // movq rax, xmm_dst
    c.movq_gpr_xmm(1, op.src); // movq rcx, xmm_src
    c.push(&[0x48, 0xba]); // mov rdx, clear_mask
    c.push(&clear_mask.to_le_bytes());
    c.push(&[0x48, 0x21, 0xd0]); // and rax, rdx
    if mask != u64::MAX {
        c.push(&[0x48, 0xba]); // mov rdx, mask
        c.push(&mask.to_le_bytes());
        c.push(&[0x48, 0x21, 0xd1]); // and rcx, rdx
    }
    if at_bit != 0 {
        c.push(&[0x48, 0xc1, 0xe1, at_bit as u8]); // shl rcx, at_bit
    }
    c.push(&[0x48, 0x09, 0xc8]); // or rax, rcx
    c.pinsrq_xmm_gpr(op.dst, 0); // pinsrq xmm_dst, rax, 0
    c.push(&[0x5a, 0x59, 0x58, 0x9d]); // pop rdx; pop rcx; pop rax; popfq
    c.jump(place, back)?;
    Some(c)
}

/// Counts one emulated SSE4a instruction and, for immediate forms, replaces it with a jump stub.
pub(super) fn after_emulate(at: usize, code: &[u8], op: Sse4aOp) {
    EMULATED.fetch_add(1, Ordering::Relaxed);
    if op.imm.is_none() || op.len < 5 || op.len > 8 || !enabled() {
        return;
    }
    if !std::is_x86_feature_detected!("sse4.1") {
        return;
    }
    if super::emulate_patch::is_patched(at) || !super::emulate_patch::in_code(at) || !first_try(at) {
        return;
    }
    let refuse = || {
        REFUSED.fetch_add(1, Ordering::Relaxed);
    };
    if code.len() < op.len || (at & 15) + op.len > 16 {
        return refuse();
    }
    let Some(place) = super::emulate_clzero::room(at, 96) else {
        return refuse();
    };
    let Some(stub) = build_stub(at, place, op) else {
        return refuse();
    };
    // SAFETY: fresh RWX stub memory that no thread executes yet.
    unsafe { std::ptr::copy_nonoverlapping(stub.bytes.as_ptr(), place as *mut u8, stub.len) };
    let Ok(rel) = i32::try_from(place as i64 - (at as i64 + 5)) else {
        return refuse();
    };
    let mut patch = [0x90u8; 8];
    patch[0] = 0xe9;
    patch[1..5].copy_from_slice(&rel.to_le_bytes());
    // SAFETY: `at` is inside a title code page; `op` is a single instruction of length `op.len`.
    if unsafe { super::emulate_patch::patch_code(at, &code[..op.len], &patch[..op.len]) } {
        PATCHED.fetch_add(1, Ordering::Relaxed);
    } else {
        refuse();
    }
}

#[cfg(test)]
#[path = "emulate_sse4a_tests.rs"]
mod tests;
