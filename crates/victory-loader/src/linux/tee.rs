//! `VICTORY_TEE_RVA=<rva>` + `VICTORY_TEE_FILE=<path>`: copy what a title `Read(this, dest, len)`
//! method returns.
//!
//! A probe on the method's entry notes `this`, `dest`, `len` and the return address and
//! plants a one-shot `int3` at the return address; when the call returns, `eax` bytes of
//! `dest` are appended to the file as `[this: u64][n: u32][bytes]`. The title decrypts and
//! decompresses its archives itself and hands plain bytes to its Scaleform loader through
//! such a method, so this sees them without a key or any decryption of ours (used by
//! `VICTORY_UI_FONT_CAPTURE`). Signal-safe: atomics, `write`, no allocation.

use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::*};

const SLOTS: usize = 8;
const MAX_BYTES: u64 = 768 << 20;

static ENTRY: AtomicUsize = AtomicUsize::new(0);
static ENTRY_ORIG: AtomicU64 = AtomicU64::new(0);
static FD: AtomicI32 = AtomicI32::new(-1);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
/// Thread whose entry int3 is being stepped over (single-step re-arms it).
static STEPPING: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];

struct Ret {
    tid: AtomicU64,
    addr: AtomicUsize,
    orig: AtomicU64,
    dest: AtomicU64,
    len: AtomicU64,
    obj: AtomicU64,
}
static RETS: [Ret; SLOTS] = [const {
    Ret {
        tid: AtomicU64::new(0),
        addr: AtomicUsize::new(0),
        orig: AtomicU64::new(0),
        dest: AtomicU64::new(0),
        len: AtomicU64::new(0),
        obj: AtomicU64::new(0),
    }
}; SLOTS];

fn tid() -> u64 {
    super::probes::current_tid()
}

pub fn install(base: usize, image_size: usize) {
    let (Ok(rva), Ok(path)) = (
        std::env::var("VICTORY_TEE_RVA"),
        std::env::var("VICTORY_TEE_FILE"),
    ) else {
        return;
    };
    let rva = u64::from_str_radix(rva.trim().trim_start_matches("0x"), 16).unwrap_or(0) as usize;
    if rva == 0 || rva >= image_size {
        return;
    }
    let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    else {
        return;
    };
    use std::os::fd::IntoRawFd as _;
    FD.store(file.into_raw_fd(), Release);
    // The return addresses are anywhere in the image's code: make it all writable.
    // SAFETY: the range is the mapped main image.
    let rc = unsafe {
        libc::mprotect(
            base as *mut _,
            image_size,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        )
    };
    if rc != 0 {
        return;
    }
    let addr = base + rva;
    // SAFETY: inside the image, now writable.
    unsafe {
        ENTRY_ORIG.store(u64::from(*(addr as *const u8)), Relaxed);
        ENTRY.store(addr, Release);
        (addr as *mut u8).write_volatile(0xCC);
    }
    super::probes::note(format_args!("tee armed at +{rva:#x} -> {path}"));
}

fn poke(addr: usize, byte: u8) {
    // SAFETY: `install` made the whole image writable and `addr` came from a return address in it.
    unsafe { (addr as *mut u8).write_volatile(byte) };
}

pub(crate) fn on_int3(uc: &mut libc::ucontext_t) -> bool {
    let entry = ENTRY.load(Acquire);
    if entry == 0 {
        return false;
    }
    let g = &mut uc.uc_mcontext.gregs;
    let hit = (g[libc::REG_RIP as usize] as usize).wrapping_sub(1);
    let me = tid();
    if hit == entry {
        let rsp = g[libc::REG_RSP as usize] as u64;
        poke(entry, ENTRY_ORIG.load(Relaxed) as u8);
        g[libc::REG_RIP as usize] = hit as i64;
        if let Some(slot) = STEPPING
            .iter()
            .find(|s| s.compare_exchange(0, me, AcqRel, Relaxed).is_ok())
        {
            let _ = slot;
            g[libc::REG_EFL as usize] |= 0x100;
        }
        let Some(ret) = super::asm::read64(rsp) else {
            return true;
        };
        let ret = ret as usize;
        // A slot of this thread's (a stale one), else a free one.
        let slot = RETS.iter().find(|r| r.tid.load(Acquire) == me).or_else(|| {
            RETS.iter()
                .find(|r| r.tid.compare_exchange(0, me, AcqRel, Relaxed).is_ok())
        });
        let Some(slot) = slot else { return true };
        // Another slot may already have 0xCC at the same address.
        let orig = RETS
            .iter()
            .find(|r| r.addr.load(Acquire) == ret && r.tid.load(Acquire) != me)
            .map_or_else(
                || unsafe { *(ret as *const u8) },
                |r| r.orig.load(Relaxed) as u8,
            );
        slot.addr.store(ret, Release);
        slot.orig.store(u64::from(orig), Relaxed);
        slot.obj.store(g[libc::REG_RCX as usize] as u64, Relaxed);
        slot.dest.store(g[libc::REG_RDX as usize] as u64, Relaxed);
        slot.len
            .store(g[libc::REG_R8 as usize] as u32 as u64, Relaxed);
        poke(ret, 0xCC);
        return true;
    }
    let Some(slot) = RETS
        .iter()
        .find(|r| r.tid.load(Acquire) == me && r.addr.load(Acquire) == hit)
    else {
        return false;
    };
    // Return: the call's result is in eax.
    let n = u64::from(g[libc::REG_RAX as usize] as u32);
    let (dest, len, obj) = (
        slot.dest.load(Relaxed),
        slot.len.load(Relaxed),
        slot.obj.load(Relaxed),
    );
    let orig = slot.orig.load(Relaxed) as u8;
    slot.addr.store(0, Release);
    slot.tid.store(0, Release);
    if !RETS.iter().any(|r| r.addr.load(Acquire) == hit) {
        poke(hit, orig);
    }
    g[libc::REG_RIP as usize] = hit as i64;
    let fd = FD.load(Acquire);
    if fd >= 0 && n > 0 && n <= len && WRITTEN.load(Relaxed) < MAX_BYTES {
        WRITTEN.fetch_add(n, Relaxed);
        let mut head = [0u8; 12];
        head[..8].copy_from_slice(&obj.to_le_bytes());
        head[8..].copy_from_slice(&(n as u32).to_le_bytes());
        let iov = [
            libc::iovec {
                iov_base: head.as_mut_ptr().cast(),
                iov_len: 12,
            },
            libc::iovec {
                iov_base: dest as *mut _,
                iov_len: n as usize,
            },
        ];
        // SAFETY: writev reports a bad `dest` as EFAULT.
        unsafe { libc::writev(fd, iov.as_ptr(), 2) };
    }
    true
}

pub(crate) fn on_single_step(uc: &mut libc::ucontext_t) -> bool {
    let entry = ENTRY.load(Acquire);
    if entry == 0 {
        return false;
    }
    let me = tid();
    let Some(s) = STEPPING.iter().find(|s| s.load(Acquire) == me) else {
        return false;
    };
    s.store(0, Release);
    poke(entry, 0xCC);
    uc.uc_mcontext.gregs[libc::REG_EFL as usize] &= !0x100;
    true
}
