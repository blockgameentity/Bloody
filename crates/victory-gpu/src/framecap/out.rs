//! The capture file's writer on the capture thread: a batch of small sections compressed in
//! parallel, and big ones (title memory, spilled image bytes) streamed piece by piece.

use std::io::BufWriter;

use victory_vulkan::capture::container::Writer;

use super::collect::{CHUNK, read_into};
use super::spill::Spill;

/// Raw bytes waiting to be compressed together.
#[derive(Default)]
struct Batch {
    items: Vec<(String, Vec<u8>)>,
    bytes: u64,
}

pub(super) struct Out {
    pub(super) writer: Writer<BufWriter<std::fs::File>>,
    pool: rayon::ThreadPool,
    batch: Batch,
    limit: u64,
}

impl Out {
    pub(super) fn new(file: std::fs::File, limit: u64) -> Result<Out, String> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("capture-zstd-{i}"))
            .start_handler(|_| lower_priority())
            .build()
            .map_err(|e| e.to_string())?;
        let writer = Writer::new(BufWriter::with_capacity(1 << 20, file), limit).map_err(|e| e.to_string())?;
        Ok(Out { writer, pool, batch: Batch::default(), limit })
    }

    /// Whether `len` more raw bytes (and the queued ones) fit.
    pub(super) fn fits(&self, len: u64) -> bool {
        self.writer.fits(self.batch.bytes + len)
    }

    pub(super) fn add(&mut self, name: String, data: Vec<u8>) -> Result<(), String> {
        self.batch.bytes += data.len() as u64;
        self.batch.items.push((name, data));
        if self.batch.bytes >= CHUNK {
            self.flush()?;
        }
        Ok(())
    }

    /// A range of this process's memory as one section, read and compressed piece by piece.
    pub(super) fn add_range(&mut self, name: String, base: u64, len: u64) -> Result<(), String> {
        self.flush()?;
        self.writer
            .section_stream(&name, len, |at, buf| read_into(base + at, buf).then_some(()).ok_or_else(|| format!("unreadable at +{at:#x}")))
            .map_err(|e| e.to_string())
    }

    /// `len` bytes of a spill file at `off` as one section, compressed piece by piece.
    pub(super) fn add_spill(&mut self, name: String, spill: &Spill, off: u64, len: u64) -> Result<(), String> {
        self.flush()?;
        self.writer
            .section_stream(&name, len, |at, buf| spill.read_at(off + at, buf).map_err(|e| format!("spill read +{at:#x}: {e}")))
            .map_err(|e| e.to_string())
    }

    pub(super) fn flush(&mut self) -> Result<(), String> {
        let items = std::mem::take(&mut self.batch.items);
        self.batch.bytes = 0;
        self.writer.sections_parallel(&items, &self.pool).map_err(|e| e.to_string())
    }
}

/// The capture thread niced to the lowest priority: the title comes first.
pub(super) fn lower_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: `who` 0 is the calling thread on Linux; this only lowers its priority.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
    }
}

