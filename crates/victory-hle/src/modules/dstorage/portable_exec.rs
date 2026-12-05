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
//! Each read decodes straight into its destination when that is plain memory,
//! so a 64 KiB chunk is not inflated into a buffer and then copied again.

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
const PAGE_DESTINATION: u64 = 1 << 21;
pub(super) const MEMORY_SOURCE: u64 = 1 << 22;
/// The largest single transfer a request may describe. A title's own reads are
/// tens of KiB; anything near this is a request read through the wrong offsets.
const MAX_TRANSFER: usize = 64 << 20;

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
            .build()
            .inspect_err(
                |e| tracing::warn!(%e, "dstorage(portable): no read pool, reads run inline"),
            )
            .ok()
    })
    .as_ref()
}

/// Runs `reads`, in parallel when there is more than one, and returns each
/// one's result in the order given.
pub(super) fn execute_all(reads: &[Request]) -> Vec<Result<(), i32>> {
    match pool() {
        Some(pool) if reads.len() > 1 => {
            pool.install(|| reads.par_iter().with_max_len(1).map(execute_read).collect())
        }
        _ => reads.iter().map(execute_read).collect(),
    }
}

fn execute_read(req: &Request) -> Result<(), i32> {
    let done = execute_read_inner(req);
    // A plain destination is written by this thread (a page list goes through
    // `write_physical`, which counts its own).
    if done.is_ok() && req.options & PAGE_DESTINATION == 0 {
        victory_gpu::counters::memory::wrote(
            victory_gpu::counters::memory::Writer::DStorage,
            req.destination as u64,
            u64::from(req.destination_size),
        );
    }
    done
}

fn execute_read_inner(req: &Request) -> Result<(), i32> {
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
        read_source(req, out)?;
        lap(Phase::Read, started);
        bytes(src_len, src_len);
        return Ok(());
    }

    let mut src = vec![0u8; src_len];
    read_source(req, &mut src)?;
    let decoding = lap(Phase::Read, started);

    if !pages && (use_zlib || bc_fmt != 0) {
        // SAFETY: as above; the decoder writes at most `destination_size` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(req.destination.cast::<u8>(), dst_len) };
        let written = if use_zlib && bc_fmt != 0 {
            let mid = inflate_to_vec(
                &src,
                req.intermediate_size.max(req.destination_size) as usize,
            )?;
            unpack_bcpack(&mid, bc_fmt, out)?;
            dst_len
        } else if use_zlib {
            inflate_zlib(&src, out)?
        } else {
            unpack_bcpack(&src, bc_fmt, out)?;
            dst_len
        };
        lap(Phase::Decode, decoding);
        bytes(src_len, written);
        return Ok(());
    }

    let payload = if use_zlib && bc_fmt != 0 {
        let mid = inflate_to_vec(
            &src,
            req.intermediate_size.max(req.destination_size) as usize,
        )?;
        let mut out = vec![0u8; dst_len];
        unpack_bcpack(&mid, bc_fmt, &mut out)?;
        out
    } else if use_zlib {
        inflate_to_vec(&src, dst_len)?
    } else if bc_fmt != 0 {
        let mut out = vec![0u8; dst_len];
        unpack_bcpack(&src, bc_fmt, &mut out)?;
        out
    } else {
        src
    };
    let writing = lap(Phase::Decode, decoding);
    let write_len = payload.len().min(dst_len);
    bytes(src_len, write_len);
    if pages {
        let res = write_pages(req, &payload[..write_len]);
        lap(Phase::Write, writing);
        return res;
    }
    // SAFETY: guest destination buffer holds at least `destination_size` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(payload.as_ptr(), req.destination.cast::<u8>(), write_len);
    }
    lap(Phase::Write, writing);
    Ok(())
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

/// Inflates into a new buffer of at most `capacity` bytes, cut to what came out.
fn inflate_to_vec(source: &[u8], capacity: usize) -> Result<Vec<u8>, i32> {
    let mut out = vec![0u8; capacity];
    let n = inflate_zlib(source, &mut out)?;
    out.truncate(n);
    Ok(out)
}

pub(super) fn inflate_zlib(source: &[u8], out: &mut [u8]) -> Result<usize, i32> {
    let mut state = zlib_rs::Inflate::new(true, 15);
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
}

fn unpack_bcpack(source: &[u8], fmt: u8, out: &mut [u8]) -> Result<(), i32> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    let tables = TABLES
        .get_or_init(|| Tables::builtin().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|_| E_NOTIMPL)?;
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
}
