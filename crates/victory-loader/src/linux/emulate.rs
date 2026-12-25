//! Emulation of Zen 2 / AMD-only instructions that Intel CPUs lack.
//!
//! Xbox Series X|S titles are compiled for AMD Zen 2 and execute `clzero`,
//! `monitorx`/`mwaitx`, `clwb` (absent on pre-Ice Lake Intel), and SSE4a
//! (`extrq`/`insertq`). On Linux we handle their `#UD` (`SIGILL`) directly
//! inside the signal handler on the kernel's `ucontext_t`, preserving full
//! XSTATE/YMM/x87 state and avoiding guest-stack SEH dispatch overhead.

use super::context::M128A;

pub(super) const GPR_ORDER: [i32; 16] = [
    libc::REG_RAX,
    libc::REG_RCX,
    libc::REG_RDX,
    libc::REG_RBX,
    libc::REG_RSP,
    libc::REG_RBP,
    libc::REG_RSI,
    libc::REG_RDI,
    libc::REG_R8,
    libc::REG_R9,
    libc::REG_R10,
    libc::REG_R11,
    libc::REG_R12,
    libc::REG_R13,
    libc::REG_R14,
    libc::REG_R15,
];

/// Attempts to emulate an AMD-only / Zen 2 instruction at `uc`'s `RIP`.
/// Returns `true` if the instruction was emulated and `uc` was updated so
/// execution can resume directly from `rt_sigreturn`.
///
/// # Safety
/// `uc` must be a valid `ucontext_t` passed to a `SIGILL` handler, with
/// `RIP` pointing at readable code bytes (the CPU just fetched them).
pub(crate) unsafe fn emulate_amd_only(uc: &mut libc::ucontext_t) -> bool {
    let rip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64;
    let code = rip as *const u8;
    // Only read within the faulting instruction's page for lookahead; the
    // next page may not be mapped.
    let room = 0x1000 - (rip as usize & 0xfff);
    let mut bytes = [0u8; 32];
    let n = room.min(bytes.len());
    // SAFETY: `rip` is mapped readable (the CPU just fetched from it), and
    // `n` does not cross the page boundary.
    unsafe { std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n) };

    // SAFETY: the 3-byte opcode is already fetched by the CPU even if it
    // straddles a page boundary.
    let first3 = unsafe { code.cast::<[u8; 3]>().read_unaligned() };
    match first3 {
        [0x0f, 0x01, 0xfc] => {
            // `clzero`: zeroes the 64-byte cache line containing `rax`. The title's loops of it are
            // done whole, and replaced (`emulate_clzero`).
            if super::emulate_clzero::emulate(uc, rip, &bytes[..n]) {
                return true;
            }
            let rax = uc.uc_mcontext.gregs[libc::REG_RAX as usize] as u64;
            // SAFETY: `clzero` zeroes the 64-byte line holding `rax`.
            unsafe { ((rax & !63) as *mut u8).write_bytes(0, 64) };
            uc.uc_mcontext.gregs[libc::REG_RIP as usize] = rip.wrapping_add(3) as i64;
            true
        }
        [0x0f, 0x01, 0xfa] => {
            // `monitorx`: wait hint, no-op; replaced by a 3-byte no-op so it never faults again
            // (`emulate_patch`, `VICTORY_PATCH_WAITS=0` = emulate every time).
            // SAFETY: title code that just faulted here.
            let _ = unsafe { super::emulate_patch::patch_wait(rip as usize, first3) };
            uc.uc_mcontext.gregs[libc::REG_RIP as usize] = rip.wrapping_add(3) as i64;
            true
        }
        [0x0f, 0x01, 0xfb] => {
            // `mwaitx`: wait hint; replaced by `pause; nop` (`emulate_patch`). Unpatched: yield.
            // SAFETY: title code that just faulted here.
            if unsafe { super::emulate_patch::patch_wait(rip as usize, first3) } {
                std::hint::spin_loop();
            } else {
                // SAFETY: `sched_yield` has no preconditions and is async-signal-safe.
                unsafe { libc::sched_yield() };
            }
            uc.uc_mcontext.gregs[libc::REG_RIP as usize] = rip.wrapping_add(3) as i64;
            true
        }
        _ => {
            // A thread that fetched the old bytes of a wait or a `clzero` loop another thread replaced
            // meanwhile: the new instruction is run again.
            if super::emulate_patch::is_patched(rip as usize) {
                super::emulate_clzero::stale();
                return true;
            }
            if let Some(pass) = clwb_loop(&bytes[..n]) {
                let limit_idx = GPR_ORDER[(pass.limit & 15) as usize] as usize;
                let base_idx = GPR_ORDER[(pass.base & 15) as usize] as usize;
                let limit = uc.uc_mcontext.gregs[limit_idx] as u64;
                let base = uc.uc_mcontext.gregs[base_idx] as u64;
                let next = if base <= limit {
                    base.wrapping_add(((limit - base) / 64 + 1) * 64)
                } else {
                    base.wrapping_add(64)
                };
                uc.uc_mcontext.gregs[base_idx] = next as i64;
                let efl = uc.uc_mcontext.gregs[libc::REG_EFL as usize] as u64;
                let flags = u64::from(cmp_flags(next, limit));
                uc.uc_mcontext.gregs[libc::REG_EFL as usize] =
                    ((efl & !u64::from(CMP_FLAGS)) | flags) as i64;
                uc.uc_mcontext.gregs[libc::REG_RIP as usize] =
                    rip.wrapping_add(pass.len as u64) as i64;
                return true;
            }
            if n >= 15
                && let Some(len) = clwb_len(bytes[..15].try_into().unwrap_or([0; 15]))
            {
                uc.uc_mcontext.gregs[libc::REG_RIP as usize] = rip.wrapping_add(len as u64) as i64;
                return true;
            }
            // From the copy where it holds the whole instruction: another thread may be replacing the code.
            let whole = if n >= 8 { bytes.as_ptr() } else { code };
            // SAFETY: `whole` is the copy or the faulting instruction itself, both readable.
            if let Some(op) = unsafe { decode_sse4a(whole) } {
                // SAFETY: `uc` is a valid signal ucontext.
                let Some(xmm) = (unsafe { xmm_from_ucontext(uc) }) else {
                    return false;
                };
                apply_sse4a(op, xmm);
                uc.uc_mcontext.gregs[libc::REG_RIP as usize] =
                    rip.wrapping_add(op.len as u64) as i64;
                super::emulate_sse4a::after_emulate(rip as usize, &bytes[..n], op);
                return true;
            }
            if super::emulate_patch::settled(rip as usize) {
                super::emulate_clzero::stale();
                return true;
            }
            false
        }
    }
}

/// Returns mutable access to XMM0..15 in the kernel's saved FP/XSTATE frame,
/// ensuring the XSAVE SSE bit is set so `rt_sigreturn` reloads the changes.
///
/// # Safety
/// `uc` must be a valid `ucontext_t` from a Linux x86-64 signal frame.
unsafe fn xmm_from_ucontext(uc: &mut libc::ucontext_t) -> Option<&mut [M128A; 16]> {
    let fp = uc.uc_mcontext.fpregs as *mut u8;
    if fp.is_null() {
        return None;
    }
    // SAFETY: Linux x86-64 fpregs starts with a 512-byte FXSAVE area (XMM0..15 at +160).
    // If FP_XSTATE_MAGIC1 is present at +464, xstate_bv is at +512; bit 1 is SSE.
    unsafe {
        let magic = (fp.add(464) as *const u32).read_unaligned();
        if magic == 0x4650_5853 {
            let bv_ptr = fp.add(512) as *mut u64;
            let bv = bv_ptr.read_unaligned();
            if bv & 2 == 0 {
                std::ptr::write_bytes(fp.add(160), 0, 256);
                bv_ptr.write_unaligned(bv | 2);
            }
        }
        Some(&mut *(fp.add(160) as *mut [M128A; 16]))
    }
}

/// `clwb m8` (`66 [rex] 0f ae /6`, a memory operand), which Intel CPUs before
/// Ice Lake lack: its length, or `None` for any other instruction.
fn clwb_len(code: [u8; 15]) -> Option<usize> {
    let at = if code[1] & 0xf0 == 0x40 { 2 } else { 1 };
    if code[0] != 0x66 || code[at] != 0x0f || code[at + 1] != 0xae {
        return None;
    }
    let modrm = code[at + 2];
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = code[len] & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(len)
}

/// A `clwb` write-back loop as the title's compilers build it:
/// ```text
/// top: clwb [base]
///      add  base, 0x40
///      cmp  base, limit
///      jbe  top
/// ```
struct ClwbLoop {
    base: u8,
    limit: u8,
    len: usize,
}

fn clwb_loop(code: &[u8]) -> Option<ClwbLoop> {
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | base >> 3, 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || (cmp_modrm & 7 | (cmp_rex & 1) << 3) != base {
        return None;
    }
    let limit = (cmp_modrm >> 3) & 7 | (cmp_rex & 4) << 1;
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some(ClwbLoop { base, limit, len })
}

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
pub(super) fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
pub(super) const CMP_FLAGS: u32 = 0x8d5;

#[derive(Clone, Copy)]
pub(super) struct Sse4aOp {
    pub(super) extrq: bool,
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) imm: Option<(u8, u8)>,
    pub(super) len: usize,
}

/// Decodes SSE4a `extrq`/`insertq` (register forms) without mutating state.
pub(super) unsafe fn decode_sse4a(code: *const u8) -> Option<Sse4aOp> {
    // SAFETY: the caller's code bytes are readable up to the instruction's end.
    let b = |i: usize| unsafe { code.add(i).read() };
    let prefix = b(0);
    let (rex, at) = if b(1) & 0xf0 == 0x40 {
        (b(1), 2)
    } else {
        (0, 1)
    };
    if !matches!(prefix, 0x66 | 0xf2) || b(at) != 0x0f || !matches!(b(at + 1), 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2);
    if modrm >> 6 != 3 {
        return None;
    }
    let extrq = prefix == 0x66;
    let immediate = b(at + 1) == 0x78;
    if extrq && immediate && (modrm >> 3) & 7 != 0 {
        return None;
    }
    let dst = usize::from((modrm >> 3) & 7 | (rex & 4) << 1);
    let src = usize::from(modrm & 7 | (rex & 1) << 3);
    let (imm, len) = if immediate {
        (Some((b(at + 3), b(at + 4))), at + 5)
    } else {
        (None, at + 3)
    };
    Some(Sse4aOp {
        extrq,
        dst,
        src,
        imm,
        len,
    })
}

pub(super) fn apply_sse4a(op: Sse4aOp, xmm: &mut [M128A; 16]) {
    let fields = match op.imm {
        Some(f) => f,
        None => {
            let f = if op.extrq {
                xmm[op.src].low
            } else {
                xmm[op.src].high
            };
            (f as u8, (f >> 8) as u8)
        }
    };
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if op.extrq {
        let target = if op.imm.is_some() { op.src } else { op.dst };
        xmm[target].low = (xmm[target].low >> at_bit) & mask;
    } else {
        let value = (xmm[op.src].low & mask) << at_bit;
        xmm[op.dst].low = xmm[op.dst].low & !(mask << at_bit) | value;
    }
}

#[cfg(test)]
#[path = "emulate_tests.rs"]
mod tests;
