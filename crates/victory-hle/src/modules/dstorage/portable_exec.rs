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
use victory_formats::bcpack::{self, Tables};

use super::portable_reads::{Phase, bytes, lap};
use super::queue::{DStorageFile, Instance, Request, plausible_object};
use super::{E_INVALIDARG, E_NOTIMPL};

const END_OF_FILE: i32 = 0x8007_0026_u32 as i32;
const INVALID_DATA: i32 = 0x8007_000D_u32 as i32;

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
    /// Reusable per-worker intermediate buffer for chained zlib -> BCPack reads.
    static MID_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable per-worker zlib inflater (~40 KiB window + Huffman tables):
    /// `reset(true)` avoids allocating/zeroing/freeing it on every 64 KiB read.
    static INFLATER: std::cell::RefCell<zlib_rs::Inflate> =
        std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    /// Per-worker read counter to throttle `trim_thread_soon` clock checks.
    static READS_SINCE_TRIM: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn coalesce_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_DSTORAGE_COALESCE").is_some_and(|v| v == "0"))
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
    let prefetched = if reads.len() > 1 && coalesce_enabled() {
        prefetch_coalesced(reads)
    } else {
        Vec::new()
    };
    let run_one = |(idx, req): (usize, &Request)| {
        let pre = prefetched.get(idx).and_then(|p| p.as_ref());
        execute_read(req, pre)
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
    drop(prefetched);
    if has_prefetched {
        victory_core::arena::trim_thread_soon();
    }
    results
}

struct Prefetched {
    buf: std::sync::Arc<Vec<u8>>,
    start: usize,
    len: usize,
}

impl Prefetched {
    fn slice(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.len]
    }
}

/// Coalesces adjacent/near-adjacent file reads (gap <= 64 KiB, span <= 2 MiB)
/// in a `Submit` batch into single `pread` calls run in parallel.
fn prefetch_coalesced(reads: &[Request]) -> Vec<Option<Prefetched>> {
    const MAX_GAP: u64 = 64 << 10;
    const MAX_SPAN: u64 = 2 << 20;

    let mut items: Vec<(usize, u64, u64, usize)> = Vec::new();
    for (idx, r) in reads.iter().enumerate() {
        if r.options & MEMORY_SOURCE != 0 || !plausible_object(r.source) {
            continue;
        }
        let len = r.source_size as usize;
        if len == 0 || len > MAX_SPAN as usize || r.destination_size as usize > MAX_TRANSFER {
            continue;
        }
        items.push((r.source as usize, r.offset, r.offset.saturating_add(len as u64), idx));
    }
    if items.len() < 2 {
        return Vec::new();
    }
    items.sort_unstable_by_key(|&(file, off, _, _)| (file, off));

    struct Span {
        file: usize,
        start: u64,
        end: u64,
        members: Vec<(usize, u64, usize)>,
    }
    let mut spans: Vec<Span> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        let (file, start, mut end, idx0) = items[i];
        let mut members = vec![(idx0, start, (end - start) as usize)];
        let mut j = i + 1;
        while j < items.len() {
            let (f2, s2, e2, idx2) = items[j];
            if f2 != file || s2 > end.saturating_add(MAX_GAP) {
                break;
            }
            let new_end = end.max(e2);
            if new_end - start > MAX_SPAN {
                break;
            }
            end = new_end;
            members.push((idx2, s2, (e2 - s2) as usize));
            j += 1;
        }
        if members.len() >= 2 {
            spans.push(Span { file, start, end, members });
        }
        i = j;
    }
    if spans.is_empty() {
        return Vec::new();
    }

    if spans.len() > 2 {
        for span in &spans {
            advise_willneed(
                file_of(span.file as *const c_void),
                span.start,
                (span.end - span.start) as usize,
            );
        }
    }

    let read_span = |span: &Span| -> Option<std::sync::Arc<Vec<u8>>> {
        let started = Instant::now();
        let file = file_of(span.file as *const c_void);
        let len = (span.end - span.start) as usize;
        let buf = read_exact_at_vec(file, span.start, len).ok()?;
        lap(Phase::Read, started);
        Some(std::sync::Arc::new(buf))
    };

    let bufs: Vec<Option<std::sync::Arc<Vec<u8>>>> = match pool() {
        Some(pool) if spans.len() > 1 => pool.install(|| spans.par_iter().map(read_span).collect()),
        _ => spans.iter().map(read_span).collect(),
    };

    let mut out: Vec<Option<Prefetched>> = (0..reads.len()).map(|_| None).collect();
    for (span, buf) in spans.into_iter().zip(bufs) {
        let Some(buf) = buf else { continue };
        for (idx, off, len) in span.members {
            out[idx] = Some(Prefetched {
                buf: std::sync::Arc::clone(&buf),
                start: (off - span.start) as usize,
                len,
            });
        }
    }
    out
}

fn execute_read(req: &Request, prefetched: Option<&Prefetched>) -> Result<(), i32> {
    let done = execute_read_inner(req, prefetched);
    // A plain destination is written by this thread (a page list goes through
    // `write_physical`, which counts its own).
    if done.is_ok() && req.options & PAGE_DESTINATION == 0 {
        victory_gpu::counters::memory::wrote(
            victory_gpu::counters::memory::Writer::DStorage,
            req.destination as u64,
            u64::from(req.destination_size),
        );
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
    f: impl FnOnce(&[u8]) -> Result<R, i32>,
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
    SRC_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < src_len {
            buf.resize(src_len, 0);
        }
        let read_res = read_source(req, &mut buf[..src_len]);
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
    let started = Instant::now();

    // A plain copy into plain memory: the source is read where it goes.
    if !use_zlib && bc_fmt == 0 && !pages && src_len <= dst_len {
        // SAFETY: the title's destination buffer holds `destination_size` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(req.destination.cast::<u8>(), src_len) };
        if let Some(pre) = prefetched {
            out.copy_from_slice(pre.slice());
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
                        inflate_zlib(source, out)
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
                    let res = match inflate_zlib(src, &mut mid[..cap]) {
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
    const MAX_RETAINED_SCRATCH: usize = 256 << 10;
    if out.capacity() > (1 << 20) {
        out.truncate(MAX_RETAINED_SCRATCH);
        out.shrink_to(MAX_RETAINED_SCRATCH);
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

fn destination_window(req: &Request, len: usize) -> Option<crate::modules::xmem::PageWindow> {
    const PAGE: usize = 64 * 1024;
    let offset = (req.page_offset & 0xffff) as usize;
    let count = (offset + len).div_ceil(PAGE);
    // SAFETY: the title's page list for this request has one entry per
    // destination page. `page_window` validates the entries before decoding.
    let pages = unsafe { std::slice::from_raw_parts(req.destination.cast::<usize>(), count) };
    crate::modules::xmem::page_window(pages, offset, len)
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
            Err(_) => return Err(E_INVALIDARG),
        }
    }
    Ok(())
}

fn file_of(source: *const c_void) -> &'static DStorageFile {
    // SAFETY: a file object this module handed out, kept alive by the
    // reference `enqueue_request` took until the read is done.
    &unsafe { &*source.cast::<Instance<DStorageFile>>() }.state
}

/// Reads `len` bytes from `file` at `offset` without pre-zeroing the buffer on Linux.
fn read_exact_at_vec(file: &DStorageFile, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let fd = file.file.as_raw_fd();
        let mut buf = Vec::<u8>::with_capacity(len);
        let mut done = 0usize;
        while done < len {
            // SAFETY: `buf` has `len - done` writable spare bytes starting at `done`.
            let n = unsafe {
                libc::pread(
                    fd,
                    buf.as_mut_ptr().add(done).cast(),
                    len - done,
                    (offset + done as u64) as libc::off_t,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
            }
            done += n as usize;
        }
        // SAFETY: `pread` initialized all `len` bytes.
        unsafe { buf.set_len(len) };
        Ok(buf)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut buf = vec![0u8; len];
        let mut done = 0usize;
        while done < len {
            match file.read_at(&mut buf[done..], offset + done as u64)? {
                0 => return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)),
                n => done += n,
            }
        }
        Ok(buf)
    }
}

/// Advises the OS page cache to prefetch `[offset, offset + len)`.
fn advise_willneed(file: &DStorageFile, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: advisory hint on a live open file descriptor.
        unsafe {
            libc::posix_fadvise(
                file.file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

pub(super) fn inflate_zlib(source: &[u8], out: &mut [u8]) -> Result<usize, i32> {
    INFLATER.with(|cell| {
        let mut state = cell.borrow_mut();
        state.reset(true);
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            _ => Err(INVALID_DATA),
        }
    })
}

fn bcpack_tables() -> Result<&'static Tables, i32> {
    #[cfg(test)]
    if let Some(tables) = TEST_TABLES.get() {
        return Ok(tables);
    }
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    TABLES
        .get_or_init(|| Tables::builtin().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|_| E_NOTIMPL)
}

#[cfg(test)]
static TEST_TABLES: OnceLock<Tables> = OnceLock::new();

fn unpack_bcpack(source: &[u8], fmt: u8, out: &mut [u8]) -> Result<(), i32> {
    let tables = bcpack_tables()?;
    bcpack::decode(fmt, source, out, tables).map_err(|_| INVALID_DATA)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deflate(bytes: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; bytes.len() + 1024];
        let config = zlib_rs::DeflateConfig::default();
        let (done, rc) = zlib_rs::compress_slice(&mut out, bytes, config);
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let n = done.len();
        out.truncate(n);
        out
    }

    fn memory_read(source: &[u8], destination: &mut [u8], options: u64) -> Request {
        Request {
            options: options | MEMORY_SOURCE,
            destination: destination.as_mut_ptr().cast(),
            page_offset: 0,
            destination_size: destination.len() as u32,
            source: source.as_ptr().cast(),
            offset: 0,
            source_size: source.len() as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    /// Many compressed reads at once land, each in its own destination, the
    /// same as one at a time -- and a bad one fails alone, in its place.
    #[test]
    fn parallel_reads_inflate_into_their_own_destinations() {
        let plain: Vec<Vec<u8>> = (0..64u32)
            .map(|i| {
                (0..65536u32)
                    .map(|b| (b.wrapping_mul(i + 1) >> 3) as u8)
                    .collect()
            })
            .collect();
        let packed: Vec<Vec<u8>> = plain.iter().map(|p| deflate(p)).collect();
        let mut outs: Vec<Vec<u8>> = plain.iter().map(|p| vec![0u8; p.len()]).collect();
        let garbage = [0xffu8; 32];
        let mut bad_out = vec![0u8; 1024];
        let mut reads: Vec<Request> = packed
            .iter()
            .zip(outs.iter_mut())
            .map(|(s, d)| memory_read(s, d, ZLIB))
            .collect();
        reads.insert(10, memory_read(&garbage, &mut bad_out, ZLIB));
        let results = execute_all(&reads);
        assert_eq!(results.len(), 65);
        assert_eq!(results[10], Err(INVALID_DATA));
        assert!(
            results
                .iter()
                .enumerate()
                .all(|(i, r)| i == 10 || r.is_ok())
        );
        assert!(
            outs.iter().zip(&plain).all(|(o, p)| o == p),
            "every chunk inflated in place"
        );
    }

    /// A plain copy is read straight into its destination, the whole source.
    #[test]
    fn a_plain_read_copies_the_source() {
        let source: Vec<u8> = (0..300u32).map(|b| b as u8).collect();
        let mut out = vec![0u8; 512];
        assert_eq!(
            execute_all(&[memory_read(&source, &mut out, 0)]),
            vec![Ok(())]
        );
        assert_eq!(&out[..300], &source[..]);
        assert!(out[300..].iter().all(|&b| b == 0));
    }

    #[cfg(target_os = "linux")]
    const PAGE: usize = 64 * 1024;

    #[cfg(target_os = "linux")]
    struct PageGuard(Vec<usize>);

    #[cfg(target_os = "linux")]
    impl PageGuard {
        fn allocate(n: usize) -> Self {
            let mut pages = vec![0usize; n];
            let mut count = n;
            assert_eq!(
                crate::modules::xmem::XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr(),),
                1
            );
            Self(pages)
        }
    }

    #[cfg(target_os = "linux")]
    impl Drop for PageGuard {
        fn drop(&mut self) {
            assert_eq!(
                crate::modules::xmem::XMemFreePhysicalPages(self.0.len(), self.0.as_ptr()),
                1
            );
        }
    }

    #[cfg(target_os = "linux")]
    fn page_read(source: &[u8], pages: &mut [usize], len: usize, options: u64) -> Request {
        let mut out = Vec::new();
        let mut request = memory_read(source, &mut out, options | PAGE_DESTINATION);
        request.destination = pages.as_mut_ptr().cast();
        request.destination_size = len as u32;
        request.page_offset = PAGE as u64 - 37;
        request
    }

    #[cfg(target_os = "linux")]
    fn page_bytes(pages: &[usize], offset: usize, len: usize) -> Vec<u8> {
        crate::modules::xmem::page_window(pages, offset, len)
            .expect("test pages map")
            .bytes()
            .to_vec()
    }

    #[cfg(target_os = "linux")]
    fn dstorage_writes() -> (u64, u64) {
        let mut fields = Vec::new();
        victory_gpu::counters::memory::fields(&mut fields);
        fields
            .into_iter()
            .fold((0, 0), |(calls, bytes), (name, value)| {
                if name.starts_with("write.dstorage.") && name.ends_with(".count") {
                    (calls + value, bytes)
                } else if name.starts_with("write.dstorage.") && name.ends_with(".bytes") {
                    (calls, bytes + value)
                } else {
                    (calls, bytes)
                }
            })
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn zlib_decodes_sequentially_into_scattered_pages_without_touching_guards() {
        let plain: Vec<u8> = (0..PAGE + 113usize).map(|i| (i * 29) as u8).collect();
        let packed = deflate(&plain);
        let first = PageGuard::allocate(1);
        let last = PageGuard::allocate(2);
        // Separate allocations, out of order: this cannot be one pre-existing map.
        let mut list = vec![last.0[1], first.0[0], last.0[0]];
        let offset = PAGE - 37;
        let before = page_bytes(&list, 0, 3 * PAGE);
        let writes_before = dstorage_writes();
        let request = page_read(&packed, &mut list, plain.len(), ZLIB);

        assert_eq!(execute_read_inner(&request, None), Ok(()));
        assert_eq!(page_bytes(&list, offset, plain.len()), plain);
        let after = page_bytes(&list, 0, 3 * PAGE);
        assert_eq!(&after[..offset], &before[..offset], "leading guard");
        assert_eq!(
            &after[offset + plain.len()..],
            &before[offset + plain.len()..],
            "trailing guard"
        );
        let writes_after = dstorage_writes();
        assert_eq!(
            (
                writes_after.0 - writes_before.0,
                writes_after.1 - writes_before.1
            ),
            (1, plain.len() as u64),
            "the direct mapping retains DirectStorage write provenance"
        );

        let empty = deflate(&[]);
        let request = page_read(&empty, &mut list, 0, ZLIB);
        assert_eq!(
            execute_read_inner(&request, None),
            Ok(()),
            "valid empty stream needs no output mapping"
        );
        assert_eq!(dstorage_writes(), writes_after, "no empty write event");
    }

    fn install_test_tables() {
        TEST_TABLES.get_or_init(|| {
            let mut raw = Vec::new();
            for model in 0..128 {
                let group = model / 16;
                for bucket in 0..9 {
                    let frequency: u16 = if bucket < group + 2 {
                        1 << (15 - group)
                    } else {
                        0
                    };
                    raw.extend_from_slice(&frequency.to_le_bytes());
                }
            }
            raw.extend([0; 256 + 64 + 256]);
            raw.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            raw.resize(bcpack::TABLES_SIZE, 0);
            Tables::parse(&raw).expect("focused BCPack tables")
        });
    }

    // Two BC4 blocks from the format decoder's test encoder.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    #[cfg(target_os = "linux")]
    #[test]
    fn bcpack_and_zlib_then_bcpack_decode_into_the_actual_pages() {
        install_test_tables();
        let mut expected = [0u8; 16];
        unpack_bcpack(&BC4_STREAM, 4, &mut expected).unwrap();
        let pages = PageGuard::allocate(1);
        let mut list = vec![pages.0[0]];

        for chained in [false, true] {
            let (source, options) = if chained {
                (deflate(&BC4_STREAM), ZLIB | (4 << 1))
            } else {
                (BC4_STREAM.to_vec(), 4 << 1)
            };
            let mut request = page_read(&source, &mut list, expected.len(), options);
            request.intermediate_size = BC4_STREAM.len() as u32;
            assert_eq!(execute_read_inner(&request, None), Ok(()), "chained: {chained}");
            assert_eq!(page_bytes(&list, PAGE - 37, expected.len()), expected);
        }

        let request = page_read(&[], &mut list, 0, 4 << 1);
        assert_eq!(
            execute_read_inner(&request, None),
            Err(INVALID_DATA),
            "empty BCPack remains invalid"
        );
    }

    #[test]
    fn scratch_shrinks_only_above_one_mib_threshold() {
        let mut normal = Vec::with_capacity(512 << 10);
        shrink_scratch(&mut normal);
        assert_eq!(normal.capacity(), 512 << 10);

        let mut spike = Vec::with_capacity(8 << 20);
        spike.resize(8 << 20, 1);
        shrink_scratch(&mut spike);
        assert_eq!(spike.capacity(), 256 << 10);
    }

    #[test]
    fn reusable_inflater_recovers_after_corrupt_stream_and_reads_varied_sizes() {
        let small: Vec<u8> = (0..137u32).map(|i| (i * 7) as u8).collect();
        let big: Vec<u8> = (0..65536u32).map(|i| ((i * 19) >> 2) as u8).collect();
        let small_z = deflate(&small);
        let big_z = deflate(&big);

        let mut out = vec![0u8; 65536];
        assert_eq!(inflate_zlib(&small_z, &mut out[..small.len()]), Ok(small.len()));
        assert_eq!(&out[..small.len()], &small[..]);

        // Corrupt input must fail cleanly and leave the thread-local inflater usable.
        assert_eq!(inflate_zlib(&[0xde, 0xad, 0xbe, 0xef], &mut out[..64]), Err(INVALID_DATA));

        assert_eq!(inflate_zlib(&big_z, &mut out), Ok(big.len()));
        assert_eq!(&out[..], &big[..]);
    }

    #[test]
    fn read_exact_at_vec_reads_exact_range_and_detects_eof() {
        use std::io::Write;
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let payload: Vec<u8> = (0..16384u32).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
        tmp.write_all(&payload).expect("write");
        tmp.flush().expect("flush");
        let file = DStorageFile {
            file: tmp.reopen().expect("reopen"),
            path: "exact.bin".to_owned(),
        };
        let got = read_exact_at_vec(&file, 1234, 4096).expect("read exact");
        assert_eq!(got, &payload[1234..1234 + 4096]);
        assert!(read_exact_at_vec(&file, 16000, 1024).is_err());
    }
}
