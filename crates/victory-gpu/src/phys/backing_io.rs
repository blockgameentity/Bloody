//! Bytes of a title backing (the memfd behind `XMemMapPhysicalPages` pages) without the address-space lock.
//!
//! Every host-side byte move between the backing and VRAM used to go through a fresh shared mapping of the
//! memfd (`phys::map_view`): `mmap` of a `PROT_NONE` reservation, `mmap(MAP_FIXED)` of the file over it and a
//! `munmap` when the view dropped, three acquisitions of `mmap_lock` *for writing* per move, however small the
//! move (the vram shadow's 528-byte counter reads, a 64 KiB tile). In w232 the `vram-shadow` thread waited
//! 6.4 s and `vram-promote` 5.0 s in `vm_mmap_pgoff` / `__vm_munmap` for exactly those calls, `phase.upload_map_us`
//! was 3.9 s, and every one of those writers made the whole process's page faults and the title's own
//! `XMemMapPhysicalPages` mmaps (255k of them a run) queue behind it.
//!
//! `pread` / `pwrite` on the memfd reach the same shmem page cache a `MAP_SHARED` view reaches, so the bytes the
//! title's mappings show are exactly the bytes these calls move, in both directions, and no page protection
//! changes: no mapping of ours is made, so neither the title's views nor the GPU's imports see anything
//! different. The kernel never takes the address-space lock for writing in them (the copy to and from *our*
//! buffer faults only our own pages).
//!
//! `VICTORY_BACKING_IO=0` = every move through `map_view` as before. A short transfer or an error (a read past
//! the file's end, which a mapping answers with `SIGBUS`) also falls back to the mapping, so no byte is ever
//! lost to this path.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

/// Largest read answered through the scratch buffer; a bigger one maps (a chunk window is not a tile).
const SCRATCH_MAX: u64 = 16 << 20;

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = cfg!(target_os = "linux")
        && !matches!(std::env::var("VICTORY_BACKING_IO").ok().as_deref(), Some("0" | "off"));
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `pread` / `pwrite` replace the mappings (`VICTORY_BACKING_IO`, default on, `0`/`off` = mappings).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

static READS: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);
static WRITE_BYTES: AtomicU64 = AtomicU64::new(0);
static MAPPED: AtomicU64 = AtomicU64::new(0);

/// `(name, value)` for the counters dump (`phys.backing_io.*`).
pub(crate) fn fields() -> [(&'static str, u64); 5] {
    [
        ("backing_io.reads", READS.load(Relaxed)),
        ("backing_io.writes", WRITES.load(Relaxed)),
        ("backing_io.read_bytes", READ_BYTES.load(Relaxed)),
        ("backing_io.write_bytes", WRITE_BYTES.load(Relaxed)),
        // Moves that went through a mapping: switch off, too large, short transfer.
        ("backing_io.mapped", MAPPED.load(Relaxed)),
    ]
}

/// `pread` of exactly `len` bytes at `off` into `out`; `false` on an error or a short read (end of file).
///
/// # Safety
/// `out` must be valid for `len` writes.
#[cfg(target_os = "linux")]
unsafe fn pread_all(fd: i32, mut off: u64, out: *mut u8, len: usize) -> bool {
    let mut done = 0usize;
    while done < len {
        // SAFETY: `out + done` is inside the buffer the caller vouched for.
        let r = unsafe { libc::pread(fd, out.add(done).cast(), len - done, off as libc::off_t) };
        if r < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if r <= 0 {
            return false;
        }
        done += r as usize;
        off += r as u64;
    }
    true
}

/// `pwrite` of all of `bytes` at `off`; `false` on an error.
#[cfg(target_os = "linux")]
fn pwrite_all(fd: i32, mut off: u64, bytes: &[u8]) -> bool {
    let mut done = 0usize;
    while done < bytes.len() {
        // SAFETY: `bytes[done..]` is the caller's buffer.
        let r = unsafe { libc::pwrite(fd, bytes[done..].as_ptr().cast(), bytes.len() - done, off as libc::off_t) };
        if r < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if r <= 0 {
            return false;
        }
        done += r as usize;
        off += r as u64;
    }
    true
}

#[cfg(not(target_os = "linux"))]
unsafe fn pread_all(_fd: i32, _off: u64, _out: *mut u8, _len: usize) -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
fn pwrite_all(_fd: i32, _off: u64, _bytes: &[u8]) -> bool {
    false
}

/// Fills `out` with the backing bytes `off..off + out.len()`. `false`: neither path could read them.
#[cfg(test)]
pub(crate) fn read_into(fd: i32, off: u64, out: &mut [u8]) -> bool {
    read_into_mode(enabled(), fd, off, out)
}

#[cfg(test)]
fn read_into_mode(on: bool, fd: i32, off: u64, out: &mut [u8]) -> bool {
    if out.is_empty() {
        return true;
    }
    // SAFETY: `out` is a live slice, `len` bytes long.
    if on && unsafe { pread_all(fd, off, out.as_mut_ptr(), out.len()) } {
        READS.fetch_add(1, Relaxed);
        READ_BYTES.fetch_add(out.len() as u64, Relaxed);
        return true;
    }
    MAPPED.fetch_add(1, Relaxed);
    let page = off & !4095;
    let Some(view) = super::map_view(fd, page, (off - page) + out.len() as u64, 4096) else { return false };
    // SAFETY: the view maps `(off - page) + len` bytes of the backing.
    out.copy_from_slice(unsafe { std::slice::from_raw_parts(view.ptr.add((off - page) as usize), out.len()) });
    true
}

/// Writes `bytes` at the backing offset `off`. `false`: neither path could write them.
pub(crate) fn write(fd: i32, off: u64, bytes: &[u8]) -> bool {
    write_mode(enabled(), fd, off, bytes)
}

fn write_mode(on: bool, fd: i32, off: u64, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if on && pwrite_all(fd, off, bytes) {
        WRITES.fetch_add(1, Relaxed);
        WRITE_BYTES.fetch_add(bytes.len() as u64, Relaxed);
        return true;
    }
    MAPPED.fetch_add(1, Relaxed);
    let page = off & !4095;
    let Some(view) = super::map_view(fd, page, (off - page) + bytes.len() as u64, 4096) else { return false };
    // SAFETY: the view maps `(off - page) + len` bytes of the backing, shared and writable.
    unsafe { std::slice::from_raw_parts_mut(view.ptr.add((off - page) as usize), bytes.len()) }.copy_from_slice(bytes);
    true
}

/// Buffers a thread keeps for the next read (a batch holds one per run of tiles).
const KEEP: usize = 4;

thread_local! {
    /// Reusable read buffers of this thread (a buffer is out of the stack while a closure or a batch holds it, so
    /// a nested read takes another one).
    static SCRATCH: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

/// An empty buffer from this thread's stack (or a new one) for [`fill_buf`].
pub(crate) fn take_buf() -> Vec<u8> {
    let mut v = SCRATCH.with(|s| s.borrow_mut().pop()).unwrap_or_default();
    v.clear();
    v
}

/// Gives a buffer back for the next [`take_buf`] (dropped when the stack is full or the buffer is a lot bigger
/// than a batch needs).
pub(crate) fn give_buf(v: Vec<u8>) {
    if v.capacity() as u64 <= SCRATCH_MAX {
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            if s.len() < KEEP {
                s.push(v);
            }
        });
    }
}

/// Reads `n` bytes at `off` into `buf` with `pread` (no zeroing first). `false`: switch off, error or short read,
/// `buf` is left empty.
pub(crate) fn fill_buf(fd: i32, off: u64, n: usize, buf: &mut Vec<u8>) -> bool {
    fill_buf_mode(enabled(), fd, off, n, buf)
}

fn fill_buf_mode(on: bool, fd: i32, off: u64, n: usize, buf: &mut Vec<u8>) -> bool {
    buf.clear();
    if !on {
        return false;
    }
    buf.reserve(n);
    // SAFETY: the spare capacity holds `n` bytes; `set_len` only after `n` were written.
    if unsafe { pread_all(fd, off, buf.as_mut_ptr(), n) } {
        unsafe { buf.set_len(n) };
        READS.fetch_add(1, Relaxed);
        READ_BYTES.fetch_add(n as u64, Relaxed);
        return true;
    }
    false
}

/// Runs `f` on the backing bytes `off..off + n`: read into this thread's scratch buffer, or, when that is off or
/// the range is large, through a mapping. `None`: the bytes could not be read at all.
pub(crate) fn read_with<R>(fd: i32, off: u64, n: u64, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    read_with_mode(enabled(), fd, off, n, f)
}

fn read_with_mode<R>(on: bool, fd: i32, off: u64, n: u64, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    if n == 0 {
        return Some(f(&[]));
    }
    if on && n <= SCRATCH_MAX {
        let mut buf = take_buf();
        if fill_buf_mode(on, fd, off, n as usize, &mut buf) {
            let r = f(&buf);
            give_buf(buf);
            return Some(r);
        }
        give_buf(buf);
    }
    MAPPED.fetch_add(1, Relaxed);
    let page = off & !4095;
    let view = super::map_view(fd, page, (off - page) + n, 4096)?;
    // SAFETY: the view maps `(off - page) + n` bytes of the backing.
    Some(f(unsafe { std::slice::from_raw_parts(view.ptr.add((off - page) as usize), n as usize) }))
}

#[cfg(all(test, target_os = "linux"))]
mod tests;

#[cfg(all(test, target_os = "linux"))]
mod bench;
