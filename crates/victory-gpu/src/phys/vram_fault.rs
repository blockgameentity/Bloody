//! A CPU touch of a VRAM pool view (`devmem::trap`): who did it, and the answer.
//!
//! The first live run (`target/loop/b4`) demoted all three chunks within 0.6 s and the log could
//! not say who touched them. Every fault on pool memory is now attributed: the faulting thread
//! (name, tid), the instruction (`title name+0xRVA` from the loader's image registry, or
//! `object+0xoffset` of our binary or a shared library, ready for `addr2line`), read or write,
//! and the first frames found on its stack; the first [`LOG_FIRST`] are logged, all are counted
//! (`phys.vram.faults_by_title` / `faults_by_us`). A read by our own code is served from a snapshot
//! (`victory_devmem::vram::snap`); a write, or a title read (unless
//! `VICTORY_VRAM_POOL_TITLE_READS=snapshot`), demotes the chunk as before.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::park::Fault;
use victory_devmem::vram::{Answer, Cause, Outcome, TitleReads, answer, demote, parse_title_reads};

use super::vram::{LIVE, bump, publish};
use super::vram_lock::{Site, lock, split};
use super::vram_host::Mover;

static TITLE_IMAGE: OnceLock<fn(u64) -> Option<(u64, String)>> = OnceLock::new();
static LOGGED: AtomicU64 = AtomicU64::new(0);
/// Faults described in the log (all are counted).
const LOG_FIRST: u64 = 32;
/// The most a snapshot reads back for one fault (a reader walks forward: 2 MiB saves 31 faults).
const SNAP_GRANULES: u64 = 32;

pub(crate) fn set_title_image_lookup(f: fn(u64) -> Option<(u64, String)>) {
    let _ = TITLE_IMAGE.set(f);
}

fn title_reads() -> TitleReads {
    static T: OnceLock<TitleReads> = OnceLock::new();
    *T.get_or_init(|| parse_title_reads(std::env::var("VICTORY_VRAM_POOL_TITLE_READS").ok().as_deref()))
}

/// Where an instruction address is: `(ours, description)`. `ours`: our binary or a shared library.
pub(super) fn place_of(pc: u64) -> (bool, Option<String>) {
    if let Some((base, name)) = TITLE_IMAGE.get().and_then(|f| f(pc)) {
        return (false, Some(format!("title {}+{:#x}", if name.is_empty() { "image" } else { &name }, pc - base)));
    }
    #[cfg(unix)]
    {
        // SAFETY: dladdr only reads the dynamic loader's link map.
        let mut dl: libc::Dl_info = unsafe { std::mem::zeroed() };
        if unsafe { libc::dladdr(pc as *const libc::c_void, &mut dl) } != 0 && !dl.dli_fname.is_null() {
            // SAFETY: a NUL-terminated path owned by the loader.
            let name = unsafe { std::ffi::CStr::from_ptr(dl.dli_fname) }.to_string_lossy();
            let short = name.rsplit('/').next().unwrap_or(&name).to_owned();
            return (true, Some(format!("{short}+{:#x}", pc.wrapping_sub(dl.dli_fbase as u64))));
        }
    }
    (false, None)
}

pub(super) fn thread_name(tid: u64) -> String {
    std::fs::read_to_string(format!("/proc/self/task/{tid}/comm")).map_or_else(|_| "?".into(), |s| s.trim().to_owned())
}

/// The first code addresses found on the parked thread's stack (read with `process_vm_readv`: an
/// unmapped word is an error, never a fault).
pub(super) fn stack_frames(rsp: u64) -> String {
    let mut out = String::new();
    #[cfg(target_os = "linux")]
    {
        let mut words = vec![0u64; 512];
        let local = libc::iovec { iov_base: words.as_mut_ptr().cast(), iov_len: words.len() * 8 };
        let remote = libc::iovec { iov_base: rsp as *mut libc::c_void, iov_len: words.len() * 8 };
        // SAFETY: reads our own address space into `words`; a bad range returns an error.
        let got = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        let mut n = 0;
        for &w in &words[..(got.max(0) as usize / 8)] {
            if w < 0x10000 {
                continue;
            }
            if let (_, Some(d)) = place_of(w) {
                let _ = write!(out, "{}{d}", if n == 0 { "" } else { " <- " });
                n += 1;
                if n == 12 {
                    break;
                }
            }
        }
    }
    let _ = rsp;
    out
}

/// The parked fault at `addr` (`devmem::trap`). `None`: not pool memory, ask the executor.
pub(crate) fn on_fault(addr: u64, held: bool, f: Fault) -> Option<bool> {
    if let Some(res) = super::vram_shadow::on_fault(addr, held, f) {
        return Some(res);
    }
    // Whatever the switch says: `None` for a page that is a tile's goes on to the title as an access violation.
    if let Some(res) = super::vram_tiles::on_fault(addr, held, f) {
        return Some(res);
    }
    let lows_v4 = crate::target::gpu_detile::lows_v4::enabled();
    let mut book = lock(Site::Fault);
    let key = loop {
        let Some(k) = book.owner(addr) else {
            if book.was_freed(addr) {
                bump(19, 1);
                return Some(true);
            }
            return book.is_lost(addr).then_some(false);
        };
        // A chunk still being made (data pages copying in, outside the lock): wait for the maker, then
        // look again. A failed make unprotected its views (`was_freed` answers the retry).
        if split()
            && let Some(c) = book.get(k).map(|e| e.chunk.clone())
            && c.ready.is_pending()
        {
            drop(book);
            c.ready.wait();
            if lows_v4 {
                crate::target::gpu_detile::lows_v4::note_fault_ready_retry();
                book = lock(Site::Fault);
                continue;
            }
            return on_fault(addr, held, f);
        }
        break k;
    };
    let known = f.rip != 0;
    let (ours, at) = if known { place_of(f.rip) } else { (false, None) };
    bump(if ours { 30 } else { 29 }, 1);
    let what = answer(known, f.write, ours, title_reads());
    if LOGGED.fetch_add(1, Relaxed) < LOG_FIRST {
        let (thread, stack) = if lows_v4 {
            // Avoid blocking `/proc` open + `process_vm_readv` + loader-lock `dladdr` stack walks on hot faults.
            crate::target::gpu_detile::lows_v4::note_fault_stack_skip();
            (String::new(), String::new())
        } else {
            (thread_name(f.tid), stack_frames(f.rsp))
        };
        tracing::warn!(
            address = format_args!("{addr:#x}"),
            thread,
            tid = f.tid,
            rip = format_args!("{:#x}", f.rip),
            at = at.as_deref().unwrap_or("unknown code"),
            write = f.write,
            answer = ?what,
            stack,
            backing = key.0,
            start = key.1,
            "VICTORY_VRAM_POOL: the CPU touched pool memory"
        );
    }
    if what == Answer::Snapshot {
        if book.is_snapshot(addr) {
            // Another thread's read made it readable meanwhile.
            return Some(true);
        }
        if let Some(s) = book.snapshot_span(addr, SNAP_GRANULES) {
            let chunk = book.get(s.key).map(|e| e.chunk.clone());
            let outcome = match chunk.as_ref() {
                // The GPU wait and the copy-out run without the book's lock (b14: 1,999 snapshots, each
                // waiting for all issued GPU work, stalled every other thread behind the lock).
                // Under `VICTORY_LOWS_V4=1`, never hold `Site::Fault` across `snapshot` even if `split()` is off.
                Some(c) if split() || lows_v4 => {
                    drop(book);
                    if lows_v4 {
                        crate::target::gpu_detile::lows_v4::note_fault_unlocked_snapshot();
                    }
                    let r = c.snapshot_gated(s.key.1, &s);
                    book = lock(Site::Fault);
                    r
                }
                Some(c) => c.snapshot(s.key.1, &s).map(Some),
                None => Ok(None),
            };
            match outcome {
                Ok(Some(_)) => {
                    // The chunk may have gone home while we copied: the view is then plain memory.
                    if chunk.as_ref().is_some_and(|c| !c.dead.load(std::sync::atomic::Ordering::SeqCst)) {
                        book.note_snapshot(&s);
                        if let Some(c) = chunk.as_ref().filter(|_| super::vram_punch::enabled()) {
                            c.punch.lock().noted(s.off, s.len);
                        }
                    }
                    bump(25, 1);
                    bump(26, s.len);
                    return Some(true);
                }
                // Went home before we started: the retried access finds ordinary memory.
                Ok(None) if chunk.is_some() => return Some(true),
                Ok(None) => {}
                Err(why) => {
                    bump(28, 1);
                    tracing::warn!(why, "VICTORY_VRAM_POOL: a read could not be served from a snapshot; the chunk goes home");
                }
            }
        }
    }
    if held {
        bump(18, 1);
    }
    let out = demote(&mut book, key, Cause::Cpu, held, &Mover);
    LIVE.store(book.len() as u64, Relaxed);
    publish(&book);
    Some(match out {
        Outcome::Moved { written } => {
            bump(14, 1);
            bump(17, 1);
            bump(21, written);
            tracing::warn!(
                address = format_args!("{addr:#x}"),
                backing = key.0,
                start = key.1,
                write = f.write,
                at = at.as_deref().unwrap_or("unknown code"),
                "VICTORY_VRAM_POOL: that chunk is back on the host for the run"
            );
            true
        }
        Outcome::Lost => {
            bump(20, 1);
            tracing::error!(address = format_args!("{addr:#x}"), "VICTORY_VRAM_POOL: a VRAM chunk could not be read back; its views stay unreadable");
            false
        }
        Outcome::Missing => true,
    })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// Our own code is named as `object+offset` and counted as ours; an address in no image is not.
    #[test]
    fn our_code_is_told_apart_from_unknown_code() {
        let pc = our_code_is_told_apart_from_unknown_code as fn() as usize as u64;
        let (ours, at) = place_of(pc);
        assert!(ours, "{at:?}");
        assert!(at.unwrap().contains("+0x"));
        let heap = Box::new(0u64);
        let (ours, at) = place_of(&*heap as *const u64 as u64);
        assert!(!ours && at.is_none(), "{at:?}");
        assert_eq!(thread_name(0), "?");
    }

    /// The stack scan reads with `process_vm_readv`: a bad stack pointer is an empty answer, never a
    /// fault, and a real one finds our own frames.
    #[test]
    fn the_stack_scan_never_faults() {
        assert_eq!(stack_frames(0x10), "");
        let probe = [our_code_is_told_apart_from_unknown_code as fn() as usize as u64; 4];
        let s = stack_frames(probe.as_ptr() as u64);
        assert!(s.contains("+0x"), "{s}");
    }
}
