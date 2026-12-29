//! Executing the portable queue's reads: the file read, the inflate and/or
//! BCPack unpack, and the write into title memory or physical pages.
//!
//! A `Submit`'s reads between two status (or signal) entries have no order
//! among themselves -- on the console they run in parallel on the decompression
//! hardware, and only their *completion* is reported in order. So they run on a
//! pool here too ([`execute_all`]), and the title's thread, which waits in
//! `Submit` for all of it, waits for the slowest read instead of the sum of
//! them: a loading screen's first batch is ~4000 reads and 750 ms of inflate
//! one after the other.
//!
//! Each read decodes straight into its destination when that is plain memory
//! or physical pages can be mapped, so a 64 KiB chunk is not inflated into a
//! buffer and then copied again. Scattered pages get one temporary contiguous
//! view of their actual backing, keeping zlib and BCPack output sequential.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::Instant;

use rayon::prelude::*;


use super::inflate_cache::Out;
use super::portable_reads::{Phase, bytes, lap};
use super::queue::{DStorageFile, Instance, Request, plausible_object};
use super::{E_INVALIDARG, E_NOTIMPL};

pub(super) const END_OF_FILE: i32 = 0x8007_0026_u32 as i32;
pub(super) const INVALID_DATA: i32 = 0x8007_000D_u32 as i32;

const ZLIB: u64 = 1;
const BCPACK: u64 = 0xf << 1;
pub(super) const PAGE_DESTINATION: u64 = 1 << 21;
pub(super) const MEMORY_SOURCE: u64 = 1 << 22;
/// The largest single transfer a request may describe. A title's own reads are
/// tens of KiB; anything near this is a request read through the wrong offsets.
const MAX_TRANSFER: usize = 64 << 20;

thread_local! {
    /// Reusable per-worker decode buffer so 100k DirectStorage reads never
    /// allocate/zero-fill or mmap/munmap per chunk.
    static DST_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable per-worker source buffer for un-coalesced reads.
    static SRC_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable per-worker 4 KiB-aligned buffer for `VICTORY_DSTORAGE_DIRECT=1` single reads.
    static ALIGNED_SCRATCH: std::cell::RefCell<super::direct::AlignedBuf> = const { std::cell::RefCell::new(super::direct::AlignedBuf::new()) };
    /// Reusable per-worker intermediate buffer for chained zlib -> BCPack reads.
    static MID_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-worker read counter to throttle `trim_thread_soon` clock checks.
    static READS_SINCE_TRIM: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(super) fn coalesce_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init_coalesce_enabled(&ON),
    }
}

#[cold]
fn init_coalesce_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_DSTORAGE_COALESCE").is_some_and(|v| v == "0");
    state.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// The workers reads run on: one per core up to 16, named so a stack dump
/// says whose they are. Their own pool, so a title's load never waits behind
/// some other user of rayon's global one.
///
/// `VICTORY_DSTORAGE_SERIAL=1` runs every read inline on the title's thread
/// instead, one after another: the switch that says whether a fault or a
/// timing is the pool's.
fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        if std::env::var_os("VICTORY_DSTORAGE_SERIAL").is_some_and(|v| v == "1") {
            tracing::info!("dstorage(portable): VICTORY_DSTORAGE_SERIAL=1, reads run inline");
            return None;
        }
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(2, 16);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("dstorage-{i}"))
            .start_handler(|_| crate::roles::apply(crate::roles::Role::Background))
            .build()
            .inspect_err(
                |e| tracing::warn!(%e, "dstorage(portable): no read pool, reads run inline"),
            )
            .ok()
    })
    .as_ref()
}

/// Runs `reads`, coalescing adjacent file reads (O7) and decoding in parallel
/// on the DirectStorage worker pool, returning results in request order.
pub(super) fn execute_all(reads: &[Request]) -> Vec<Result<(), i32>> {
    match super::pipe::get() {
        Some(pipe) => pipe.execute(reads, coalesce_enabled()),
        None => execute_pooled(reads),
    }
}

/// The rayon path: every file read of the submission, then every decode.
pub(super) fn execute_pooled(reads: &[Request]) -> Vec<Result<(), i32>> {
    let started = Instant::now();
    let prefetched = if reads.len() > 1 && coalesce_enabled() {
        prefetch_coalesced(reads)
    } else {
        Vec::new()
    };
    super::latency::fetched(started);
    let marks = super::latency::Marks::new();
    let run_one = |(idx, req): (usize, &Request)| {
        let pre = prefetched.get(idx).and_then(|p| p.as_ref());
        marks.around(|| execute_read(req, pre))
    };
    let has_prefetched = !prefetched.is_empty();
    let results = match pool() {
        Some(pool) if reads.len() > 1 => pool.install(|| {
            reads
                .par_iter()
                .enumerate()
                .with_max_len(1)
                .map(run_one)
                .collect()
        }),
        _ => reads.iter().enumerate().map(run_one).collect(),
    };
    marks.close();
    drop(prefetched);
    if has_prefetched {
        victory_core::arena::trim_thread_soon();
    }
    results
}

pub(super) fn execute_read(req: &Request, prefetched: Option<&Prefetched>) -> Result<(), i32> {
    let done = execute_read_inner(req, prefetched);
    // A plain destination is written by this thread (a page list goes through
    // `write_physical`, which counts its own).
    if done.is_ok() && req.options & PAGE_DESTINATION == 0 {
        victory_gpu::counters::memory::wrote(
            victory_gpu::counters::memory::Writer::DStorage,
            req.destination as u64,
            u64::from(req.destination_size),
        );
        // An image made from this memory before the bytes landed (the heap
        // stamps a texture when its view is created, which the title does
        // before it streams the texels in) is made again from the new bytes;
        // a page-list read does the same through `write_physical`.
        if remake_on_read() {
            victory_gpu::remap::memory_written(req.destination as u64, u64::from(req.destination_size));
        }
    }
    // Each `dstorage-0..15` worker holds a thread-local mimalloc heap; check
    // the 2 s purge timer once every 64 reads per worker instead of calling
    // `Instant::now()` on every single read.
    let should_trim = READS_SINCE_TRIM.with(|cell| {
        let n = cell.get().wrapping_add(1);
        cell.set(n);
        (n & 63) == 0
    });
    if should_trim {
        victory_core::arena::trim_thread_soon();
    }
    done
}

fn with_source<R>(
    req: &Request,
    prefetched: Option<&Prefetched>,
    src_len: usize,
    mut f: impl FnOnce(&[u8]) -> Result<R, i32>,
) -> Result<R, i32> {
    if let Some(pre) = prefetched {
        return f(pre.slice());
    }
    if req.options & MEMORY_SOURCE != 0 {
        if req.source.is_null() {
            return Err(E_INVALIDARG);
        }
        // Zero-copy slice straight from guest memory when `MEMORY_SOURCE` is set.
        // SAFETY: guest memory source holds `src_len` readable bytes.
        let slice = unsafe { std::slice::from_raw_parts(req.source.cast::<u8>(), src_len) };
        return f(slice);
    }
    if super::pipe::on_worker() && super::direct::enabled() && plausible_object(req.source) {
        let dfile = file_of(req.source);
        // `f` runs once: it comes back when nothing was read.
        let tried = ALIGNED_SCRATCH.with(|cell| {
            let mut abuf = cell.borrow_mut();
            let res = match super::direct::read_direct(dfile, req.offset, src_len, &mut abuf) {
                Some(head) => Ok(f(&abuf.as_slice()[head..head + src_len])),
                None => Err(f),
            };
            abuf.shrink_if_large();
            res
        });
        f = match tried {
            Ok(res) => return res,
            Err(f) => f,
        };
        super::direct::note_fallback(src_len);
    }
    SRC_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let read_res = if super::fast_v2::enabled() && req.options & MEMORY_SOURCE == 0 {
            read_source_into_vec(req, src_len, &mut buf)
        } else {
            if buf.len() < src_len {
                buf.resize(src_len, 0);
            }
            read_source(req, &mut buf[..src_len])
        };
        let res = match read_res {
            Ok(()) => f(&buf[..src_len]),
            Err(e) => Err(e),
        };
        shrink_scratch(&mut buf);
        res
    })
}

fn execute_read_inner(req: &Request, prefetched: Option<&Prefetched>) -> Result<(), i32> {
    if req.destination.is_null() {
        return Err(E_INVALIDARG);
    }
    let src_len = req.source_size as usize;
    let dst_len = req.destination_size as usize;
    // A request's sizes come from the title, so they are bounded before they
    // become an allocation: `vec![0u8; source_size]` with a word read off the
    // wrong offset is a 4 GiB ask.
    if src_len > MAX_TRANSFER || dst_len > MAX_TRANSFER {
        return Err(E_INVALIDARG);
    }
    // Bit 0 is set on every one of this title's reads (`options == 1`), each
    // with a destination of 64 KiB and a source of ~18 KiB: a compressed chunk
    // with the uncompressed size in the destination. `UncompressedSize` itself
    // stays zero, so it cannot be used to tell a compressed request from a
    // plain one -- copying these through raw instead feeds the title its own
    // compressed bytes, which it consumes as data and dies on (`+0x248febc`,
    // inside its `unordered_map`).
    let use_zlib = req.options & ZLIB != 0;
    let bc_fmt = ((req.options & BCPACK) >> 1) as u8;
    let pages = req.options & PAGE_DESTINATION != 0;
    if !pages && victory_gpu::remap::must_write_through_backing(req.destination as u64, dst_len as u64) {
        return super::portable_reads::through_backing(req, dst_len, |r| execute_read_inner(r, prefetched));
    }
    let started = Instant::now();

    // A plain copy into plain memory: the source is read where it goes.
    if !use_zlib && bc_fmt == 0 && !pages && src_len <= dst_len {
        // SAFETY: the title's destination buffer holds `destination_size` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(req.destination.cast::<u8>(), src_len) };
        if let Some(pre) = prefetched {
            out.copy_from_slice(pre.slice());
        } else if (super::pipe::on_worker() || super::fast_v2::enabled()) && req.options & MEMORY_SOURCE == 0 {
            read_buffered(req, out)?;
            lap(Phase::Read, started);
        } else {
            read_source(req, out)?;
            lap(Phase::Read, started);
        }
        bytes(src_len, src_len);
        return Ok(());
    }

    with_source(req, prefetched, src_len, |src| {
        let decoding = if prefetched.is_some() {
            started
        } else {
            lap(Phase::Read, started)
        };

        if use_zlib || bc_fmt != 0 {
            let run_stage2 = |source: &[u8]| -> Result<(), i32> {
                let decode = |out: &mut [u8]| -> Result<usize, i32> {
                    if bc_fmt != 0 {
                        unpack_bcpack(source, bc_fmt, out)?;
                        Ok(out.len())
                    } else {
                        super::inflate_cache::inflate_zlib_cached(source, out, if pages { Out::Scratch } else { Out::Title })
                    }
                };

                if !pages {
                    // SAFETY: as above; the decoder writes at most `destination_size` bytes.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(req.destination.cast::<u8>(), dst_len)
                    };
                    let written = decode(out)?;
                    if (req.options & MEMORY_SOURCE) == 0 && !req.source.is_null() {
                        super::provenance::record(
                            req.destination as u64,
                            req.source as u64,
                            req.offset,
                            written as u32,
                            bc_fmt,
                        );
                    }
                    lap(Phase::Decode, decoding);
                    bytes(src_len, written);
                    return Ok(());
                }

                // Decode into a thread-local scratch buffer and copy directly into the
                // physical memfd (no per-read mmap/munmap TLB shootdowns).
                let mut res = Ok(());
                DST_SCRATCH.with(|cell| {
                    let mut out = cell.borrow_mut();
                    if out.len() < dst_len {
                        out.resize(dst_len, 0);
                    }
                    match decode(&mut out[..dst_len]) {
                        Ok(written) => {
                            let writing = lap(Phase::Decode, decoding);
                            bytes(src_len, written);
                            res = write_pages(req, &out[..written]);
                            lap(Phase::Write, writing);
                        }
                        Err(e) => res = Err(e),
                    }
                    shrink_scratch(&mut out);
                });
                res
            };

            // The console's order is zlib then BCPack. Reuse `MID_SCRATCH` for the
            // intermediate inflated buffer instead of allocating a fresh Vec per read.
            if use_zlib && bc_fmt != 0 {
                let cap = req.intermediate_size.max(req.destination_size) as usize;
                return MID_SCRATCH.with(|cell| {
                    let mut mid = cell.borrow_mut();
                    if mid.len() < cap {
                        mid.resize(cap, 0);
                    }
                    let res = match super::inflate_cache::inflate_zlib_cached(src, &mut mid[..cap], Out::Scratch) {
                        Ok(n) => run_stage2(&mid[..n]),
                        Err(e) => Err(e),
                    };
                    shrink_scratch(&mut mid);
                    res
                });
            }
            return run_stage2(src);
        }

        let writing = lap(Phase::Decode, decoding);
        let write_len = src.len().min(dst_len);
        bytes(src_len, write_len);
        if pages {
            let res = write_pages(req, &src[..write_len]);
            lap(Phase::Write, writing);
            return res;
        }
        // SAFETY: guest destination buffer holds at least `destination_size` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), req.destination.cast::<u8>(), write_len);
        }
        lap(Phase::Write, writing);
        Ok(())
    })
}

fn shrink_scratch(out: &mut Vec<u8>) {
    let (max_cap, keep_cap) = if super::fast_v2::enabled() {
        (4 << 20, 2 << 20)
    } else {
        (1 << 20, 256 << 10)
    };
    if out.capacity() > max_cap {
        out.truncate(keep_cap);
        out.shrink_to(keep_cap);
    }
}

/// A `PAGE_DESTINATION` read: `destination` is an array of 64 KiB physical
/// page numbers (as `XMemAllocatePhysicalPages` gave them out), and the low
/// 16 bits of `page_offset` are where in the first page the bytes start. The
/// pages need not be mapped anywhere; whoever maps them later sees the bytes.
fn write_pages(req: &Request, bytes: &[u8]) -> Result<(), i32> {
    const PAGE: usize = 64 * 1024;
    let offset = (req.page_offset & 0xffff) as usize;
    let count = (offset + bytes.len()).div_ceil(PAGE);
    // SAFETY: the title's page list for this request, `count` entries long
    // for the bytes it asked for.
    let pages = unsafe { std::slice::from_raw_parts(req.destination.cast::<usize>(), count) };
    if crate::modules::xmem::write_physical(pages, offset, bytes) {
        Ok(())
    } else {
        tracing::warn!(
            pages = format_args!("{pages:#x?}"),
            offset,
            len = bytes.len(),
            "dstorage(portable): a page destination names a page we never handed out"
        );
        Err(E_INVALIDARG)
    }
}

#[allow(dead_code)]
fn destination_window(req: &Request, len: usize) -> Option<crate::modules::xmem::PageWindow> {
    const PAGE: usize = 64 * 1024;
    let offset = (req.page_offset & 0xffff) as usize;
    let count = (offset + len).div_ceil(PAGE);
    // SAFETY: the title's page list for this request has one entry per
    // destination page. `page_window` validates the entries before decoding.
    let pages = unsafe { std::slice::from_raw_parts(req.destination.cast::<usize>(), count) };
    crate::modules::xmem::page_window(pages, offset, len)
}

fn map_io_err(err: std::io::Error) -> i32 {
    if err.kind() == std::io::ErrorKind::UnexpectedEof {
        END_OF_FILE
    } else {
        E_INVALIDARG
    }
}

/// Reads `len` bytes from a file request into `buf` without pre-zeroing on Linux,
/// then queues a non-blocking coalesced page-cache drop under `FAST_V2`.
fn read_source_into_vec(req: &Request, len: usize, buf: &mut Vec<u8>) -> Result<(), i32> {
    if !plausible_object(req.source) {
        return Err(E_INVALIDARG);
    }
    let file = file_of(req.source);
    spans::read_exact_at_into_raw(file, req.offset, len, buf).map_err(map_io_err)?;
    super::fast_v2::maybe_drop_range(Some(req.source), file, req.offset, len as u64);
    Ok(())
}

fn read_source(req: &Request, out: &mut [u8]) -> Result<(), i32> {
    if req.options & MEMORY_SOURCE != 0 {
        if req.source.is_null() {
            return Err(E_INVALIDARG);
        }
        unsafe {
            out.copy_from_slice(std::slice::from_raw_parts(
                req.source.cast::<u8>(),
                out.len(),
            ));
        }
        return Ok(());
    }
    if !plausible_object(req.source) {
        return Err(E_INVALIDARG);
    }
    let file = file_of(req.source);
    let mut done = 0usize;
    while done < out.len() {
        match file.read_at(&mut out[done..], req.offset + done as u64) {
            Ok(0) => return Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            // A kernel copy into a page we protected (a VRAM tile, `VICTORY_VRAM_TILES`) fails
            // with `EFAULT` instead of raising the fault our handler demotes on. Read into a
            // bounce buffer and store by hand: that store faults like any title write.
            Err(e) => {
                super::portable_reads::bounce_read(Some(req.source), file, req.offset + done as u64, &mut out[done..], &e)?;
                break;
            }
        }
    }
    super::fast_v2::maybe_drop_range(Some(req.source), file, req.offset, out.len() as u64);
    Ok(())
}

/// [`read_source`] through a small buffer. A page the kernel has to fault in while it copies into title
/// memory takes the address-space lock (`mmap_lock`), which mapping threads hold for milliseconds (w381:
/// 287 samples of workers waiting there); a fault of our own copy takes only the lock of its mapping.
fn read_buffered(req: &Request, out: &mut [u8]) -> Result<(), i32> {
    let fast_v2 = super::fast_v2::enabled();
    let piece_size = if fast_v2 { 1 << 20 } else { 256 << 10 };
    if super::direct::enabled() && plausible_object(req.source) {
        let dfile = file_of(req.source);
        return ALIGNED_SCRATCH.with(|cell| {
            let mut abuf = cell.borrow_mut();
            let mut offset = req.offset;
            for part in out.chunks_mut(piece_size) {
                if let Some(head) = super::direct::read_direct(dfile, offset, part.len(), &mut abuf) {
                    part.copy_from_slice(&abuf.as_slice()[head..head + part.len()]);
                } else {
                    super::direct::note_fallback(part.len());
                    SRC_SCRATCH.with(|scell| {
                        let mut buf = scell.borrow_mut();
                        let res = if fast_v2 {
                            read_source_into_vec(&Request { offset, ..*req }, part.len(), &mut buf)
                        } else {
                            if buf.len() < part.len() {
                                buf.resize(part.len(), 0);
                            }
                            read_source(&Request { offset, ..*req }, &mut buf[..part.len()])
                        };
                        if res.is_ok() {
                            part.copy_from_slice(&buf[..part.len()]);
                        }
                        res
                    })?;
                }
                offset += part.len() as u64;
            }
            abuf.shrink_if_large();
            Ok(())
        });
    }
    if fast_v2 {
        if !plausible_object(req.source) {
            return Err(E_INVALIDARG);
        }
        let file = file_of(req.source);
        return SRC_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            let mut offset = req.offset;
            for part in out.chunks_mut(piece_size) {
                spans::read_exact_at_into_raw(file, offset, part.len(), &mut buf).map_err(map_io_err)?;
                part.copy_from_slice(&buf[..part.len()]);
                offset += part.len() as u64;
            }
            shrink_scratch(&mut buf);
            super::fast_v2::maybe_drop_range(Some(req.source), file, req.offset, out.len() as u64);
            Ok(())
        });
    }
    SRC_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let piece = piece_size.min(out.len());
        if buf.len() < piece {
            buf.resize(piece, 0);
        }
        let mut offset = req.offset;
        for part in out.chunks_mut(piece_size) {
            let from = &mut buf[..part.len()];
            read_source(&Request { offset, ..*req }, from)?;
            part.copy_from_slice(from);
            offset += part.len() as u64;
        }
        Ok(())
    })
}

fn file_of(source: *const c_void) -> &'static DStorageFile {
    // SAFETY: a file object this module handed out, kept alive by the
    // reference `enqueue_request` took until the read is done.
    &unsafe { &*source.cast::<Instance<DStorageFile>>() }.state
}


/// Whether a plain-destination read marks the images made from its bytes
/// (`VICTORY_DSTORAGE_REMAKE=0` = the old behaviour: only page-list reads do).
#[inline]
fn remake_on_read() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init_remake_on_read(&ON),
    }
}

#[cold]
fn init_remake_on_read(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_DSTORAGE_REMAKE").is_none_or(|v| v != "0");
    state.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[path = "portable_codec.rs"]
mod codec;
#[path = "portable_spans.rs"]
pub(super) mod spans;
use spans::{Prefetched, prefetch_coalesced};
#[cfg(all(test, target_os = "linux"))]
use codec::TEST_TABLES;
pub(super) use codec::inflate_zlib;
use codec::unpack_bcpack;

#[cfg(test)]
#[path = "portable_exec_tests.rs"]
mod tests;
