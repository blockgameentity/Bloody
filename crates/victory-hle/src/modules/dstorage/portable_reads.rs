//! How the portable queue's reads went: a failed read is only an error
//! status the title polls, so a title waiting on one looks merely idle.
//!
//! Also where the reads' time went: the file read, the inflate/unpack and the
//! write into title memory are timed separately, with the bytes on each side,
//! so a slow load says which of the three it is waiting on.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Instant;

/// Cache-line padded atomic counter so the 16 DirectStorage workers do not
/// false-share unrelated phase/byte/submission counters across cores.
#[repr(align(64))]
struct AlignedU64(AtomicU64);

impl AlignedU64 {
    const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

static DONE: AlignedU64 = AlignedU64::new(0);
static FAILED: AlignedU64 = AlignedU64::new(0);

/// Nanoseconds spent in each phase, summed over every worker.
static READ_NS: AlignedU64 = AlignedU64::new(0);
static DECODE_NS: AlignedU64 = AlignedU64::new(0);
static WRITE_NS: AlignedU64 = AlignedU64::new(0);
static BYTES_IN: AlignedU64 = AlignedU64::new(0);
static BYTES_OUT: AlignedU64 = AlignedU64::new(0);
/// Wall time the title spent inside `Submit`, and how many it made.
static SUBMIT_NS: AlignedU64 = AlignedU64::new(0);
static SUBMITS: AlignedU64 = AlignedU64::new(0);
/// The longest one `Submit` kept the title waiting.
static LONGEST_SUBMIT_NS: AlignedU64 = AlignedU64::new(0);

/// One of a read's three phases.
#[derive(Clone, Copy)]
pub(super) enum Phase {
    Read,
    Decode,
    Write,
}

/// Adds the time since `start` to `phase`, and returns now (the next phase's start).
pub(super) fn lap(phase: Phase, start: Instant) -> Instant {
    let now = Instant::now();
    let ns = now.duration_since(start).as_nanos() as u64;
    let counter = match phase {
        Phase::Read => &READ_NS.0,
        Phase::Decode => &DECODE_NS.0,
        Phase::Write => &WRITE_NS.0,
    };
    counter.fetch_add(ns, Ordering::Relaxed);
    now
}

/// Counts the bytes a read took from its source and gave its destination.
pub(super) fn bytes(source: usize, destination: usize) {
    victory_gpu::screen::note_title_io(destination as u64);
    BYTES_IN.0.fetch_add(source as u64, Ordering::Relaxed);
    BYTES_OUT.0.fetch_add(destination as u64, Ordering::Relaxed);
    LAST_OUT.set(destination);
}

thread_local! {
    /// The bytes this thread's last read gave its destination ([`through_backing`]).
    static LAST_OUT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
/// Plain-destination reads redirected through the backing of a VRAM pool chunk's views.
static REDIRECTED: AlignedU64 = AlignedU64::new(0);

/// A plain-destination read whose destination is (partly) a protected view of a VRAM pool chunk
/// (`VICTORY_VRAM_POOL`): written by address it would fault and send the chunk home (the first
/// live run, `target/loop/b4`, lost all three chunks within 0.6 s, very likely so). `run` decodes
/// into a scratch buffer instead; the bytes go in through the pages' backing
/// (`xmem::write_virtual`), which hands them to the chunk's VRAM copy. Provenance is recorded at
/// the real destination.
pub(super) fn through_backing(
    req: &super::queue::Request,
    len: usize,
    run: impl FnOnce(&super::queue::Request) -> Result<(), i32>,
) -> Result<(), i32> {
    let mut buf = vec![0u8; len];
    let mut scratch = *req;
    scratch.destination = buf.as_mut_ptr().cast();
    LAST_OUT.set(0);
    run(&scratch)?;
    let n = LAST_OUT.get().min(len);
    if let Some(p) = super::provenance::lookup(scratch.destination as u64) {
        super::provenance::record(req.destination as u64, p.file_id, p.file_offset, p.dst_size, p.bc_fmt);
    }
    if !crate::modules::xmem::write_virtual(req.destination as usize, &buf[..n]) {
        // Not physical pages after all: by address, as before (a fault there demotes the chunk).
        // SAFETY: the title's destination holds `destination_size >= n` bytes.
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), req.destination.cast::<u8>(), n) };
    }
    let k = REDIRECTED.0.fetch_add(1, Ordering::Relaxed) + 1;
    if k <= 4 || k.is_power_of_two() {
        let at = format!("{:#x}", req.destination as usize);
        tracing::info!(redirected = k, at, bytes = n, "dstorage(portable): a read into VRAM pool memory went through its backing");
    }
    Ok(())
}

/// Adds one `Submit`'s wall time, as the title's thread saw it.
pub(super) fn submitted(start: Instant) {
    let ns = start.elapsed().as_nanos() as u64;
    SUBMIT_NS.0.fetch_add(ns, Ordering::Relaxed);
    LONGEST_SUBMIT_NS.0.fetch_max(ns, Ordering::Relaxed);
    SUBMITS.0.fetch_add(1, Ordering::Relaxed);
}

/// Counts one read; a failed one is said (bounded), and the running totals at
/// powers of two and every 4096 reads.
pub(super) fn note_read(options: u64, source: u64, destination: u64, res: Result<(), i32>) {
    let total = DONE.0.fetch_add(1, Ordering::Relaxed) + 1;
    if let Err(hr) = res {
        let failed = FAILED.0.fetch_add(1, Ordering::Relaxed) + 1;
        if failed <= 16 || failed.is_power_of_two() {
            let (hr, options) = (format!("{:#010x}", hr as u32), format!("{options:#x}"));
            tracing::warn!(
                failed,
                hr,
                options,
                source,
                destination,
                "dstorage(portable): a read failed"
            );
        }
    }
    if total.is_power_of_two() || total.is_multiple_of(4096) {
        let failed = FAILED.0.load(Ordering::Relaxed);
        let ms = |c: &AlignedU64| c.0.load(Ordering::Relaxed) / 1_000_000;
        let mib = |c: &AlignedU64| c.0.load(Ordering::Relaxed) >> 20;
        tracing::info!(
            reads = total,
            failed,
            read_ms = ms(&READ_NS),
            decode_ms = ms(&DECODE_NS),
            write_ms = ms(&WRITE_NS),
            submit_ms = ms(&SUBMIT_NS),
            longest_submit_ms = ms(&LONGEST_SUBMIT_NS),
            submits = SUBMITS.0.load(Ordering::Relaxed),
            in_mib = mib(&BYTES_IN),
            out_mib = mib(&BYTES_OUT),
            "dstorage(portable): reads so far"
        );
    }
}

/// Commands enqueued on any queue and not yet taken by a `Submit`.
static UNSUBMITTED: AtomicI64 = AtomicI64::new(0);
/// Status polls that answered "still pending".
static PENDING_POLLS: AlignedU64 = AlignedU64::new(0);

/// `n` commands were enqueued (positive) or taken by a `Submit` (negative).
pub(super) fn unsubmitted(n: i64) {
    UNSUBMITTED.fetch_add(n, Ordering::Relaxed);
}

/// A title polled a status that is still pending. Said at powers of two, with
/// how much is enqueued and never submitted: a title that waits for work it
/// has not submitted looks exactly like a slow load.
pub(super) fn polled_pending(array: usize, index: u32) {
    let polls = PENDING_POLLS.0.fetch_add(1, Ordering::Relaxed) + 1;
    if polls.is_power_of_two() && polls >= 64 {
        tracing::info!(
            polls,
            array = format_args!("{array:#x}"),
            index,
            unsubmitted = UNSUBMITTED.load(Ordering::Relaxed),
            reads = DONE.0.load(Ordering::Relaxed),
            "dstorage(portable): a status is polled while still pending"
        );
    }
}

/// Retries a plain file read whose direct `read_at` into title memory failed (a kernel copy
/// into a page we protected, a VRAM tile under `VICTORY_VRAM_TILES`, gives `EFAULT` instead
/// of the fault our handler demotes on): reads into a bounce buffer, then stores by hand, and
/// that store faults like any title write.
pub(super) fn bounce_read(
    file: &super::queue::DStorageFile,
    offset: u64,
    out: &mut [u8],
    first: &std::io::Error,
) -> Result<(), i32> {
    static BOUNCED: AlignedU64 = AlignedU64::new(0);
    let mut buf = vec![0u8; out.len()];
    let mut done = 0usize;
    while done < buf.len() {
        match file.read_at(&mut buf[done..], offset + done as u64) {
            Ok(0) => return Err(super::exec::END_OF_FILE),
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                tracing::warn!(first = %first, error = %e, offset, len = out.len(), "dstorage(portable): a file read failed into a bounce buffer too");
                return Err(super::E_INVALIDARG);
            }
        }
    }
    out.copy_from_slice(&buf);
    let k = BOUNCED.0.fetch_add(1, Ordering::Relaxed) + 1;
    if k <= 4 || k.is_power_of_two() {
        tracing::info!(bounced = k, error = %first, offset, len = out.len(), "dstorage(portable): a direct file read failed; read through a bounce buffer");
    }
    Ok(())
}
