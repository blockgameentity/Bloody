//! The title's `clzero` loops on Linux: emulated whole at their `#UD`, then replaced by plain stores.
//!
//! The title (built for Zen 2) zeroes blocks of memory with a 12-byte loop
//! ```text
//! top: clzero             ; 0f 01 fc
//!      add  rax, 0x40
//!      cmp  rax, limit
//!      jb|jbe top
//! ```
//! (`+0x4e8aa70`, `+0x4e8aa90`, ...: five of them in one function). Intel CPUs have no `clzero`, so each
//! pass of a loop was one `SIGILL`: kernel trap, an xsave signal frame, our handler, `rt_sigreturn`.
//! Measured on the i7-14700K (`scripts/microbench/title_runtime.c`): 1.1-3.4 us a signal against
//! 72-157 ns for the same 3-7 KB zeroed with plain stores. In w221 the render thread `guest-19` had
//! ~2 % of its samples (about 1.8 ms a frame) parked on those four `clzero` addresses.
//!
//! The Windows host replaced the loops from the start (`victory-windows/console_insn.rs`); this is the
//! Linux half. The first `#UD` of a loop zeroes the whole loop, as before, and then points the loop's
//! first five bytes at a stub (`jmp rel32`, in one `cmpxchg16b` store: `emulate_patch::patch_code`).
//! The stub zeroes a 64-byte line with eight 8-byte stores a pass while `rax` is line-aligned, and
//! hands any other `rax` to the original loop, kept at the end of the stub, which is emulated as
//! before. It touches no register but `rax` and the flags, which come out of the same `cmp` the loop
//! ends with, and it uses no stack. `VICTORY_PATCH_CLZERO=0` emulates every pass, as before.
//!
//! Nothing runs the loop's other instructions: an emulated loop is always finished (a block of more
//! than [`CHUNK`] bytes is done in pieces with `rip` left at the `clzero`), so no thread stands at the
//! `add` the jump's bytes overlap.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use super::emulate::{CMP_FLAGS, GPR_ORDER, cmp_flags};

/// Most bytes one `#UD` zeroes; a larger block is finished by the next `#UD` at the same `clzero`.
const CHUNK: u64 = 64 << 20;
/// Bytes of the loop.
const LOOP_LEN: usize = 12;
/// Memory made for stubs in one piece, within `jmp rel32` reach of the code it serves.
const REGION: usize = 64 << 10;
/// The `jmp rel32` must reach this far both ways (a margin under 2 GiB).
const REACH: i64 = 0x7000_0000;
const REGIONS: usize = 16;
const TRIED: usize = 1024;

/// Loops zeroed in a pass by emulation, the lines they zeroed, loops replaced, loops left emulated
/// (no room, outside code, off), and `#UD`s at an already replaced loop (a stale fetch).
static EMULATED: AtomicU64 = AtomicU64::new(0);
static LINES: AtomicU64 = AtomicU64::new(0);
static PATCHED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);

/// Adds the counters to a dump (`clzero.*`).
pub fn fields(out: &mut Vec<(String, u64)>) {
    let get = |s: &AtomicU64| s.load(Ordering::Relaxed);
    for (name, v) in [
        ("clzero.emulated", get(&EMULATED)),
        ("clzero.lines", get(&LINES)),
        ("clzero.patched", get(&PATCHED)),
        ("clzero.refused", get(&REFUSED)),
        ("clzero.stale", get(&STALE)),
    ] {
        out.push((name.to_string(), v));
    }
}

/// Counts a `#UD` at a loop another thread already replaced.
pub(super) fn stale() {
    STALE.fetch_add(1, Ordering::Relaxed);
}

/// 0 = not read yet, 1 = on, 2 = off.
static STATE: AtomicU8 = AtomicU8::new(0);

fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            // SAFETY: `getenv` reads the environment, which nothing changes while the title runs.
            let raw = unsafe { libc::getenv(c"VICTORY_PATCH_CLZERO".as_ptr()) };
            // SAFETY: a non-null `getenv` answer is a NUL-terminated string.
            let off = !raw.is_null() && unsafe { std::ffi::CStr::from_ptr(raw) }.to_bytes() == b"0";
            STATE.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
    }
}

/// A `clzero` cache-line zeroing loop (see the module doc).
pub(super) struct ClzeroLoop {
    pub(super) limit: u8,
    pub(super) inclusive: bool,
    pub(super) len: usize,
}

pub(super) fn clzero_loop(code: &[u8]) -> Option<ClzeroLoop> {
    // clzero: 0f 01 fc
    if code.get(0..3)? != [0x0f, 0x01, 0xfc] {
        return None;
    }
    // add rax, 0x40: 48 83 c0 40
    if code.get(3..7)? != [0x48, 0x83, 0xc0, 0x40] {
        return None;
    }
    // cmp rax, limit: REX.W(+R) 39 /r with mod=3, rm=0 (rax), REX.B=0.
    let &[cmp_rex, 0x39, cmp_modrm] = code.get(7..10)? else {
        return None;
    };
    if !matches!(cmp_rex, 0x48 | 0x4c) || (cmp_modrm & 0xc7) != 0xc0 {
        return None;
    }
    let limit = ((cmp_modrm >> 3) & 7) | ((cmp_rex & 4) << 1);
    if limit == 0 {
        return None;
    }
    // jb (0x72) or jbe (0x76) back to top (-12).
    let &[jcc, rel] = code.get(10..12)? else {
        return None;
    };
    let inclusive = match jcc {
        0x72 => false,
        0x76 => true,
        _ => return None,
    };
    if i64::from(rel as i8) != -(LOOP_LEN as i64) {
        return None;
    }
    Some(ClzeroLoop { limit, inclusive, len: LOOP_LEN })
}

/// How many times the loop runs from `rax` against `limit` (it tests after the first pass: at least 1).
pub(super) fn passes(rax: u64, limit: u64, inclusive: bool) -> u64 {
    match (inclusive, limit.checked_sub(rax)) {
        (false, Some(d)) if d > 0 => d.div_ceil(64),
        (true, Some(d)) => d / 64 + 1,
        _ => 1,
    }
}

/// Emulates the loop whose bytes start `code` (at least 12 of them) at `rip`, the whole of it, and
/// replaces it for the next time. Whether `code` is such a loop.
pub(super) fn emulate(uc: &mut libc::ucontext_t, rip: u64, code: &[u8]) -> bool {
    let Some(pass) = clzero_loop(code) else {
        return false;
    };
    let g = &mut uc.uc_mcontext.gregs;
    let rax = g[libc::REG_RAX as usize] as u64;
    let limit = g[GPR_ORDER[usize::from(pass.limit & 15)] as usize] as u64;
    let wanted = passes(rax, limit, pass.inclusive);
    let done = wanted.min(CHUNK / 64);
    let (start, bytes) = (rax & !63, done * 64);
    let Some(next) = rax.checked_add(bytes) else {
        return false;
    };
    if start.checked_add(bytes).is_none() {
        return false;
    }
    // SAFETY: the title's loop zeroes `[start, start + bytes)` (the line of each pass).
    unsafe { (start as *mut u8).write_bytes(0, bytes as usize) };
    g[libc::REG_RAX as usize] = next as i64;
    EMULATED.fetch_add(1, Ordering::Relaxed);
    LINES.fetch_add(done, Ordering::Relaxed);
    if done < wanted {
        // The rest is the next `#UD` at this `clzero`; `rax` stands where the loop's jump back leaves it.
        return true;
    }
    let efl = g[libc::REG_EFL as usize] as u64;
    g[libc::REG_EFL as usize] = ((efl & !u64::from(CMP_FLAGS)) | u64::from(cmp_flags(next, limit))) as i64;
    g[libc::REG_RIP as usize] = rip.wrapping_add(pass.len as u64) as i64;
    replace(rip as usize, code);
    true
}

/// Sites a replacement was tried at (whatever came of it): a site is tried once.
static TRIED_AT: [AtomicUsize; TRIED] = [const { AtomicUsize::new(0) }; TRIED];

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

/// Machine code under construction.
struct Code {
    bytes: [u8; 128],
    len: usize,
}

impl Code {
    fn push(&mut self, more: &[u8]) {
        self.bytes[self.len..self.len + more.len()].copy_from_slice(more);
        self.len += more.len();
    }

    /// `jmp rel32` at the end of the code placed at `place`, to `to`, if it reaches.
    fn jump(&mut self, place: usize, to: usize) -> Option<()> {
        let rel = i32::try_from(to as i64 - (place + self.len + 5) as i64).ok()?;
        self.push(&[0xe9]);
        self.push(&rel.to_le_bytes());
        Some(())
    }
}

/// The stub for the loop at `at` (its `cmp` and `jcc` bytes given), placed at `place`.
fn stub(at: usize, place: usize, cmp: [u8; 3], jcc: u8) -> Option<Code> {
    let mut c = Code { bytes: [0; 128], len: 0 };
    let back = at + LOOP_LEN;
    c.push(&[0xa8, 0x3f]); // test al, 0x3f
    c.push(&[0x75, 0]); // jnz slow (filled in below)
    let jnz = c.len - 1;
    for k in 0..8u8 {
        c.push(&[0x48, 0xc7, 0x40, k * 8, 0, 0, 0, 0]); // mov qword [rax + 8k], 0
    }
    c.push(&[0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    c.push(&cmp);
    let rel = i8::try_from(-(c.len as i64 + 2)).ok()?;
    c.push(&[jcc, rel as u8]); // jb|jbe the start
    c.jump(place, back)?;
    c.bytes[jnz] = u8::try_from(c.len - (jnz + 1)).ok()?;
    // The loop itself, for a `rax` that is not at a line start.
    c.push(&[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40]);
    c.push(&cmp);
    c.push(&[jcc, (-(LOOP_LEN as i64)) as u8]);
    c.jump(place, back)?;
    Some(c)
}

/// Stub memory: the regions made and the bytes used in each. Held under [`LOCK`].
static REGION_AT: [AtomicUsize; REGIONS] = [const { AtomicUsize::new(0) }; REGIONS];
static REGION_USED: [AtomicUsize; REGIONS] = [const { AtomicUsize::new(0) }; REGIONS];
/// A spin lock: this runs in a signal handler.
static LOCK: AtomicBool = AtomicBool::new(false);

fn reaches(from: usize, to: usize) -> bool {
    (to as i64 - from as i64).abs() < REACH
}

/// Memory for `len` bytes of stub that `at` and `at + len` both reach.
pub(super) fn room(at: usize, len: usize) -> Option<usize> {
    while LOCK.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        std::hint::spin_loop();
    }
    let found = (|| {
        for i in 0..REGIONS {
            let place = REGION_AT[i].load(Ordering::Relaxed);
            let used = REGION_USED[i].load(Ordering::Relaxed);
            if place != 0 && used + len <= REGION && reaches(at, place) && reaches(at, place + REGION) {
                REGION_USED[i].store((used + len).next_multiple_of(16), Ordering::Relaxed);
                return Some(place + used);
            }
        }
        let free = (0..REGIONS).find(|&i| REGION_AT[i].load(Ordering::Relaxed) == 0)?;
        let place = near(at)?;
        REGION_AT[free].store(place, Ordering::Relaxed);
        REGION_USED[free].store(len.next_multiple_of(16), Ordering::Relaxed);
        Some(place)
    })();
    LOCK.store(false, Ordering::Release);
    found
}

/// A fresh read, write, execute region near `at`, found by trying addresses outward from it, and
/// entered in the region table so the title's own `VirtualAlloc` leaves it alone.
fn near(at: usize) -> Option<usize> {
    let base = at & !0xffff;
    for d in (0x10_0000..REACH as usize - REGION).step_by(0x10_0000) {
        for cand in [base.checked_sub(d), base.checked_add(d)].into_iter().flatten() {
            if cand < 0x10_0000 {
                continue;
            }
            // SAFETY: a mapping at a free address, or a refusal: `MAP_FIXED_NOREPLACE` never replaces.
            let got = unsafe {
                libc::mmap(
                    cand as *mut libc::c_void,
                    REGION,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if got == libc::MAP_FAILED {
                continue;
            }
            if got as usize != cand {
                // An old kernel that takes the address as a hint.
                // SAFETY: the mapping just made.
                unsafe { libc::munmap(got, REGION) };
                continue;
            }
            super::vm::adopt(cand, REGION, 0x40);
            return Some(cand);
        }
    }
    None
}

/// Points the loop at `at` (its bytes `code`) at a stub, once.
fn replace(at: usize, code: &[u8]) {
    if !enabled() || super::emulate_patch::is_patched(at) || !super::emulate_patch::in_code(at) || !first_try(at) {
        return;
    }
    let refuse = || {
        REFUSED.fetch_add(1, Ordering::Relaxed);
    };
    if (at & 15) + 5 > 16 || code.len() < LOOP_LEN {
        return refuse();
    }
    let cmp = [code[7], code[8], code[9]];
    let Some(place) = room(at, 112) else {
        return refuse();
    };
    let Some(body) = stub(at, place, cmp, code[10]) else {
        return refuse();
    };
    // SAFETY: memory made for the stub, which nothing runs yet.
    unsafe { std::ptr::copy_nonoverlapping(body.bytes.as_ptr(), place as *mut u8, body.len) };
    let Ok(rel) = i32::try_from(place as i64 - (at as i64 + 5)) else {
        return refuse();
    };
    let mut jump = [0xe9, 0, 0, 0, 0];
    jump[1..].copy_from_slice(&rel.to_le_bytes());
    // SAFETY: `at` is in the title's code, where this thread just emulated the whole loop; no thread
    // runs the loop's other instructions (see the module doc).
    if unsafe { super::emulate_patch::patch_code(at, &code[..5], &jump) } {
        PATCHED.fetch_add(1, Ordering::Relaxed);
    } else {
        refuse();
    }
}

#[cfg(test)]
#[path = "emulate_clzero_tests.rs"]
mod tests;
