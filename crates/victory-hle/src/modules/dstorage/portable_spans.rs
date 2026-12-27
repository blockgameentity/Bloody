//! Which file reads of a submission are read together, and the raw reads (split out of
//! `portable_exec` for the line cap).

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use super::super::portable_reads::{Phase, lap};
use super::super::queue::{DStorageFile, Request, plausible_object};
use super::{MAX_TRANSFER, MEMORY_SOURCE, file_of, pool};

/// Backing buffer for a coalesced span: plain heap `Vec` or 4 KiB-aligned `O_DIRECT` buffer.
pub(in crate::modules::dstorage) enum SpanBuf {
    Vec(Vec<u8>),
    Aligned(super::super::direct::AlignedBuf),
}

impl SpanBuf {
    pub(in crate::modules::dstorage) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Vec(v) => v.as_slice(),
            Self::Aligned(b) => b.as_slice(),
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
pub(in crate::modules::dstorage) struct Span {
    pub(in crate::modules::dstorage) file: usize,
    pub(in crate::modules::dstorage) start: u64,
    pub(in crate::modules::dstorage) end: u64,
    pub(in crate::modules::dstorage) first: usize,
    pub(in crate::modules::dstorage) count: usize,
}

/// A read inside a span: where its bytes are in the file, and its index in the submission.
pub(in crate::modules::dstorage) struct Item {
    file: usize,
    pub(in crate::modules::dstorage) start: u64,
    pub(in crate::modules::dstorage) end: u64,
    pub(in crate::modules::dstorage) idx: usize,
}

#[derive(Default)]
pub(in crate::modules::dstorage) struct Plan {
    pub(in crate::modules::dstorage) items: Vec<Item>,
    /// Only spans of two reads or more.
    pub(in crate::modules::dstorage) spans: Vec<Span>,
}

/// Groups adjacent and near-adjacent file reads (gap <= 64 KiB, span <= 2 MiB).
pub(in crate::modules::dstorage) fn plan(reads: &[Request]) -> Plan {
    const MAX_GAP: u64 = 64 << 10;
    const MAX_SPAN: u64 = 2 << 20;

    let mut items: Vec<Item> = Vec::with_capacity(reads.len());
    for (idx, r) in reads.iter().enumerate() {
        if r.options & MEMORY_SOURCE != 0 || !plausible_object(r.source) {
            continue;
        }
        let len = r.source_size as usize;
        if len == 0 || len > MAX_SPAN as usize || r.destination_size as usize > MAX_TRANSFER {
            continue;
        }
        items.push(Item { file: r.source as usize, start: r.offset, end: r.offset.saturating_add(len as u64), idx });
    }
    if items.len() < 2 {
        return Plan::default();
    }
    items.sort_unstable_by_key(|i| (i.file, i.start));

    let mut spans: Vec<Span> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        let (file, start, mut end) = (items[i].file, items[i].start, items[i].end);
        let mut j = i + 1;
        while let Some(next) = items.get(j) {
            if next.file != file || next.start > end.saturating_add(MAX_GAP) {
                break;
            }
            let new_end = end.max(next.end);
            if new_end - start > MAX_SPAN {
                break;
            }
            end = new_end;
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
        let mut abuf = super::super::direct::AlignedBuf::new();
        if let Some(head) = super::super::direct::read_direct(file, span.start, len, &mut abuf) {
            lap(Phase::Read, started);
            return Some(RawSpan { buf: Arc::new(SpanBuf::Aligned(abuf)), head });
        }
        super::super::direct::note_fallback(len);
    }
    let buf = read_exact_at_vec(file, span.start, len).ok()?;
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
    if spans.len() > 2 {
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

/// Reads `len` bytes from `file` at `offset` without pre-zeroing the buffer on Linux.
pub(in crate::modules::dstorage) fn read_exact_at_vec(file: &DStorageFile, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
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
        // The bytes are ours now and go to title memory: under cgroup pressure the file cache is a second copy.
        victory_core::pagecache::drop_range_pressed(&file.file, offset, len as u64);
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
