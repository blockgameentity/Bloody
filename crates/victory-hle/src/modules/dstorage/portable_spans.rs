//! Which file reads of a submission are read together, and the raw reads (split out of
//! `portable_exec` for the line cap).
//!
//! Behind default-OFF `VICTORY_IMPORT_BATCH=1` (accepts `1|on|true`, runtime, no shader
//! cache key change):
//! * bounded [`SpanBuf`] pools recycle both plain `Vec<u8>` and `O_DIRECT` [`AlignedBuf`]
//!   span buffers across workers via `Drop`, eliminating per-span 2-4 MiB `mmap`/`munmap`
//!   storms (`mmap_lock` contention on `dstorage-*`);
//! * wider amortized gap coalescing (up to 128 KiB gap when `gap <= prev_len + next_len`,
//!   up to 4 MiB span) reduces `pread64` / `folio_wait_bit_common` spikes;
//! * skips serial `posix_fadvise(WILLNEED)` calls in `prefetch_coalesced` (which stall
//!   12-79 ms in btrfs metadata mutexes).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use rayon::prelude::*;

use super::super::direct::AlignedBuf;
use super::super::portable_reads::{Phase, lap};
use super::super::queue::{DStorageFile, Request, plausible_object};
use super::{MAX_TRANSFER, MEMORY_SOURCE, file_of, pool};

/// Default coalescing limits.
pub(in crate::modules::dstorage) const MAX_GAP: u64 = 64 << 10;
pub(in crate::modules::dstorage) const MAX_SPAN: u64 = 2 << 20;
/// Amortized coalescing limits when `VICTORY_IMPORT_BATCH=1`.
pub(in crate::modules::dstorage) const BATCH_MAX_GAP: u64 = 128 << 10;
pub(in crate::modules::dstorage) const BATCH_MAX_SPAN: u64 = 4 << 20;
/// Bounded recycled buffer counts per pool (capped to keep RSS tight).
const MAX_POOLED_VECS: usize = 16;
const MAX_POOLED_ALIGNED: usize = 16;
const MAX_POOLED_BYTES: usize = BATCH_MAX_SPAN as usize + (64 << 10);

static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);
static POOL_RETURNS: AtomicU64 = AtomicU64::new(0);
static POOL_DROPS: AtomicU64 = AtomicU64::new(0);

/// Parses a boolean runtime switch accepting `1|on|true` (trimmed, ASCII case-insensitive).
pub(in crate::modules::dstorage) fn parse_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// Whether `VICTORY_IMPORT_BATCH` is active (default OFF; `1|on|true`).
#[inline]
pub(in crate::modules::dstorage) fn batch_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init_batch_enabled(&ON),
    }
}

#[cold]
fn init_batch_enabled(state: &AtomicU8) -> bool {
    let on = parse_on(std::env::var("VICTORY_IMPORT_BATCH").ok().as_deref());
    state.store(if on { 1 } else { 2 }, Ordering::Relaxed);
    if on {
        tracing::info!(
            batch_max_gap_kib = BATCH_MAX_GAP >> 10,
            batch_max_span_mib = BATCH_MAX_SPAN >> 20,
            pooled_vecs = MAX_POOLED_VECS,
            "dstorage(portable): VICTORY_IMPORT_BATCH=1 active (pooled span buffers + amortized coalescing, no WILLNEED)"
        );
    }
    on
}

/// `(pool_hits, pool_misses, pool_returns, pool_drops)` for tests and benches.
#[cfg(test)]
#[allow(dead_code)]
pub(in crate::modules::dstorage) fn pool_totals() -> (u64, u64, u64, u64) {
    (
        POOL_HITS.load(Ordering::Relaxed),
        POOL_MISSES.load(Ordering::Relaxed),
        POOL_RETURNS.load(Ordering::Relaxed),
        POOL_DROPS.load(Ordering::Relaxed),
    )
}

static VEC_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
static ALIGNED_POOL: Mutex<Vec<AlignedBuf>> = Mutex::new(Vec::new());

/// Whether pooled `SpanBuf`s, wider coalescing, and skipping `WILLNEED` are active.
/// True when either W5-02 `VICTORY_IMPORT_BATCH=1` or W6-11 `VICTORY_DSTORAGE_FAST_V2=1` is set.
#[inline]
fn pool_or_fast_v2() -> bool {
    batch_enabled() || super::super::fast_v2::enabled()
}

fn take_vec(len: usize) -> Vec<u8> {
    if !pool_or_fast_v2() {
        return Vec::with_capacity(len);
    }
    let recycled = {
        let mut pool = VEC_POOL.lock();
        // Best-fit among the small bounded list so we reuse an already-large buffer.
        let best = pool
            .iter()
            .enumerate()
            .filter(|(_, v)| v.capacity() >= len)
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i);
        best.map(|i| pool.swap_remove(i)).or_else(|| pool.pop())
    };
    match recycled {
        Some(mut v) => {
            POOL_HITS.fetch_add(1, Ordering::Relaxed);
            v.clear();
            if v.capacity() < len {
                v.reserve(len);
            }
            v
        }
        None => {
            POOL_MISSES.fetch_add(1, Ordering::Relaxed);
            Vec::with_capacity(len)
        }
    }
}

fn return_vec(mut buf: Vec<u8>) {
    if !pool_or_fast_v2() || buf.capacity() == 0 {
        return;
    }
    if buf.capacity() > MAX_POOLED_BYTES {
        POOL_DROPS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    buf.clear();
    let mut pool = VEC_POOL.lock();
    if pool.len() < MAX_POOLED_VECS {
        pool.push(buf);
        POOL_RETURNS.fetch_add(1, Ordering::Relaxed);
    } else {
        POOL_DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn take_aligned() -> AlignedBuf {
    if !pool_or_fast_v2() {
        return AlignedBuf::new();
    }
    match ALIGNED_POOL.lock().pop() {
        Some(mut b) => {
            POOL_HITS.fetch_add(1, Ordering::Relaxed);
            b.clear();
            b
        }
        None => {
            POOL_MISSES.fetch_add(1, Ordering::Relaxed);
            AlignedBuf::new()
        }
    }
}

fn return_aligned(mut buf: AlignedBuf) {
    if !pool_or_fast_v2() || buf.cap() == 0 {
        return;
    }
    if buf.cap() > MAX_POOLED_BYTES {
        buf.shrink_if_over(MAX_POOLED_BYTES, MAX_SPAN as usize);
    }
    buf.clear();
    let mut pool = ALIGNED_POOL.lock();
    if pool.len() < MAX_POOLED_ALIGNED {
        pool.push(buf);
        POOL_RETURNS.fetch_add(1, Ordering::Relaxed);
    } else {
        POOL_DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Backing buffer for a coalesced span: plain heap `Vec` or 4 KiB-aligned `O_DIRECT` buffer.
pub(in crate::modules::dstorage) enum SpanBuf {
    Vec(Vec<u8>),
    Aligned(AlignedBuf),
}

impl SpanBuf {
    pub(in crate::modules::dstorage) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Vec(v) => v.as_slice(),
            Self::Aligned(b) => b.as_slice(),
        }
    }
}

impl Drop for SpanBuf {
    fn drop(&mut self) {
        if !pool_or_fast_v2() {
            return;
        }
        match self {
            Self::Vec(v) => return_vec(std::mem::take(v)),
            Self::Aligned(b) => return_aligned(std::mem::replace(b, AlignedBuf::new())),
        }
    }
}

/// A span buffer paired with the offset where the span's first byte starts inside it.
pub(in crate::modules::dstorage) struct RawSpan {
    pub(in crate::modules::dstorage) buf: Arc<SpanBuf>,
    pub(in crate::modules::dstorage) head: usize,
}

/// Bytes of a file, read once for the reads that lie in them.
pub(in crate::modules::dstorage) struct Prefetched {
    pub(in crate::modules::dstorage) buf: Arc<SpanBuf>,
    pub(in crate::modules::dstorage) start: usize,
    pub(in crate::modules::dstorage) len: usize,
}

impl Prefetched {
    pub(super) fn slice(&self) -> &[u8] {
        &self.buf.as_slice()[self.start..self.start + self.len]
    }
}

/// One file read that serves the reads `items[first..first + count]` of its [`Plan`].
#[repr(C)]
#[derive(Clone, Copy)]
pub(in crate::modules::dstorage) struct Span {
    pub(in crate::modules::dstorage) file: usize,
    pub(in crate::modules::dstorage) start: u64,
    pub(in crate::modules::dstorage) end: u64,
    pub(in crate::modules::dstorage) first: usize,
    pub(in crate::modules::dstorage) count: usize,
}

/// A read inside a span: where its bytes are in the file, and its index in the submission.
#[repr(C)]
pub(in crate::modules::dstorage) struct Item {
    file: usize,
    pub(in crate::modules::dstorage) start: u64,
    pub(in crate::modules::dstorage) end: u64,
    pub(in crate::modules::dstorage) idx: usize,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<Item>() == std::mem::size_of::<[u64; 4]>());
    assert!(std::mem::offset_of!(Item, file) == 0);
    assert!(std::mem::offset_of!(Item, start) == 8);
    assert!(std::mem::offset_of!(Item, end) == 16);
    assert!(std::mem::offset_of!(Item, idx) == 24);
    assert!(std::mem::size_of::<Span>() == std::mem::size_of::<[u64; 5]>());
    assert!(std::mem::offset_of!(Span, file) == 0);
    assert!(std::mem::offset_of!(Span, start) == 8);
    assert!(std::mem::offset_of!(Span, end) == 16);
    assert!(std::mem::offset_of!(Span, first) == 24);
    assert!(std::mem::offset_of!(Span, count) == 32);
};

#[derive(Default)]
pub(in crate::modules::dstorage) struct Plan {
    pub(in crate::modules::dstorage) items: Vec<Item>,
    /// Only spans of two reads or more.
    pub(in crate::modules::dstorage) spans: Vec<Span>,
}

/// Groups adjacent and near-adjacent file reads.
/// Default: gap <= 64 KiB, span <= 2 MiB.
/// `VICTORY_IMPORT_BATCH=1`: gap <= 64 KiB always, up to 128 KiB when amortized
/// (`gap <= prev_len + next_len`), span <= 4 MiB.
pub(in crate::modules::dstorage) fn plan(reads: &[Request]) -> Plan {
    if pool_or_fast_v2() {
        plan_with_limits(reads, MAX_GAP, BATCH_MAX_GAP, BATCH_MAX_SPAN, true)
    } else {
        plan_with_limits(reads, MAX_GAP, MAX_GAP, MAX_SPAN, false)
    }
}

pub(in crate::modules::dstorage) fn plan_with_limits(
    reads: &[Request],
    base_gap: u64,
    hard_gap: u64,
    max_span: u64,
    amortize_extra_gap: bool,
) -> Plan {
    if reads.len() < 2 {
        return Plan::default();
    }
    let mut items: Vec<Item> = Vec::with_capacity(reads.len());
    for (idx, r) in reads.iter().enumerate() {
        if r.options & MEMORY_SOURCE != 0 || !plausible_object(r.source) {
            continue;
        }
        let len = r.source_size as usize;
        if len == 0 || len > max_span as usize || r.destination_size as usize > MAX_TRANSFER {
            continue;
        }
        items.push(Item {
            file: r.source as usize,
            start: r.offset,
            end: r.offset.saturating_add(len as u64),
            idx,
        });
    }
    if items.len() < 2 {
        return Plan::default();
    }
    items.sort_unstable_by_key(|i| (i.file, i.start));

    #[cfg(target_pointer_width = "64")]
    if victory_blood::dstorage_fast::enabled() {
        let cap = items.len() / 2;
        let mut spans: Vec<Span> = vec![Span { file: 0, start: 0, end: 0, first: 0, count: 0 }; cap];
        // SAFETY: compile-time assertions verify `Item` == `[u64; 4]` and `Span` == `[u64; 5]` on 64-bit.
        let raw_items = unsafe { std::slice::from_raw_parts(items.as_ptr().cast::<[u64; 4]>(), items.len()) };
        let raw_spans = unsafe { std::slice::from_raw_parts_mut(spans.as_mut_ptr().cast::<[u64; 5]>(), spans.len()) };
        if let Some(count) = victory_blood::dstorage_fast::coalesce_spans(
            raw_items,
            base_gap,
            hard_gap,
            max_span,
            amortize_extra_gap,
            raw_spans,
        ) {
            spans.truncate(count);
            return Plan { items, spans };
        }
    }

    let mut spans: Vec<Span> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        let (file, start, mut end) = (items[i].file, items[i].start, items[i].end);
        let mut prev_len = items[i].end - items[i].start;
        let mut j = i + 1;
        while let Some(next) = items.get(j) {
            if next.file != file {
                break;
            }
            let gap = next.start.saturating_sub(end);
            let next_len = next.end - next.start;
            let allowed_gap = if amortize_extra_gap {
                base_gap.max(prev_len.saturating_add(next_len).min(hard_gap))
            } else {
                base_gap
            };
            if gap > allowed_gap {
                break;
            }
            let new_end = end.max(next.end);
            if new_end - start > max_span {
                break;
            }
            end = new_end;
            prev_len = next_len;
            j += 1;
        }
        if j - i >= 2 {
            spans.push(Span { file, start, end, first: i, count: j - i });
        }
        i = j;
    }
    Plan { items, spans }
}

/// Reads one span's bytes; `None` when the file read failed (its reads are then made one by one).
pub(in crate::modules::dstorage) fn read_span(span: &Span) -> Option<RawSpan> {
    let started = Instant::now();
    let file = file_of(span.file as *const c_void);
    let len = (span.end - span.start) as usize;
    let use_direct = super::super::pipe::on_worker() && super::super::direct::enabled();
    if use_direct {
        let mut abuf = take_aligned();
        if let Some(head) = super::super::direct::read_direct(file, span.start, len, &mut abuf) {
            lap(Phase::Read, started);
            return Some(RawSpan { buf: Arc::new(SpanBuf::Aligned(abuf)), head });
        }
        return_aligned(abuf);
        super::super::direct::note_fallback(len);
    }
    let mut buf = take_vec(len);
    if read_exact_at_into_raw(file, span.start, len, &mut buf).is_err() {
        return_vec(buf);
        return None;
    }
    super::super::fast_v2::maybe_drop_range(Some(span.file as *const c_void), file, span.start, len as u64);
    lap(Phase::Read, started);
    Some(RawSpan { buf: Arc::new(SpanBuf::Vec(buf)), head: 0 })
}

/// The bytes of `item` inside its span's buffer.
pub(in crate::modules::dstorage) fn part(span: &Span, item: &Item, raw: &RawSpan) -> Prefetched {
    Prefetched {
        buf: Arc::clone(&raw.buf),
        start: raw.head + (item.start - span.start) as usize,
        len: (item.end - item.start) as usize,
    }
}

/// Reads every span of a submission, in parallel, before any of it is decoded.
pub(super) fn prefetch_coalesced(reads: &[Request]) -> Vec<Option<Prefetched>> {
    let Plan { items, spans } = plan(reads);
    if spans.is_empty() {
        return Vec::new();
    }
    // `posix_fadvise(WILLNEED)` stalls 12-79 ms in btrfs metadata mutexes; skip in batch / fast_v2 mode.
    if !pool_or_fast_v2() && spans.len() > 2 {
        for span in &spans {
            advise_willneed(file_of(span.file as *const c_void), span.start, (span.end - span.start) as usize);
        }
    }
    let bufs: Vec<Option<RawSpan>> = match pool() {
        Some(pool) if spans.len() > 1 => pool.install(|| spans.par_iter().map(read_span).collect()),
        _ => spans.iter().map(read_span).collect(),
    };
    let mut out: Vec<Option<Prefetched>> = (0..reads.len()).map(|_| None).collect();
    for (span, buf) in spans.iter().zip(bufs) {
        let Some(buf) = buf else { continue };
        for item in &items[span.first..span.first + span.count] {
            out[item.idx] = Some(part(span, item, &buf));
        }
    }
    out
}

/// Reads `len` bytes from `file` at `offset` into a freshly allocated `Vec<u8>`.
#[cfg(test)]
pub(in crate::modules::dstorage) fn read_exact_at_vec(file: &DStorageFile, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(len);
    read_exact_at_into(file, offset, len, &mut buf)?;
    Ok(buf)
}

/// Reads `len` bytes from `file` at `offset` into `buf` without pre-zeroing on Linux,
/// then advises page-cache drop through `fast_v2::maybe_drop_range`.
#[cfg(test)]
pub(in crate::modules::dstorage) fn read_exact_at_into(
    file: &DStorageFile,
    offset: u64,
    len: usize,
    buf: &mut Vec<u8>,
) -> std::io::Result<()> {
    read_exact_at_into_raw(file, offset, len, buf)?;
    // The bytes are ours now and go to title memory: under cgroup pressure the file cache is a second copy.
    super::super::fast_v2::maybe_drop_range(None, file, offset, len as u64);
    Ok(())
}

/// Reads `len` bytes from `file` at `offset` into `buf` without pre-zeroing on Linux
/// and without issuing a page-cache drop hint (caller handles `maybe_drop_range`).
pub(in crate::modules::dstorage) fn read_exact_at_into_raw(
    file: &DStorageFile,
    offset: u64,
    len: usize,
    buf: &mut Vec<u8>,
) -> std::io::Result<()> {
    buf.clear();
    if buf.capacity() < len {
        buf.reserve(len);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let fd = file.file.as_raw_fd();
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
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        buf.resize(len, 0);
        let mut done = 0usize;
        while done < len {
            match file.read_at(&mut buf[done..], offset + done as u64)? {
                0 => return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)),
                n => done += n,
            }
        }
        Ok(())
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
