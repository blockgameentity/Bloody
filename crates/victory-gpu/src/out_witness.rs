//! `VICTORY_OUT_WITNESS=<hash prefix,...>` (off): what becomes of the buffers a named compute program wrote.
//!
//! For data written once and read for the rest of the scene (`ped_standard_head_cs:CS_ComputeBlendshapeMappings`, 10c8e11b) a picture says
//! that it is wrong and not when it went wrong. Each range the program writes is read back as the title's CPU would see it
//! [`LOOKS`] frames after the dispatch and at every `VICTORY_DUMP_AT` time; a `out-witness|` line gives its digest, how many words are
//! 0 / all ones, and whether it changed since the look before. The bytes go to `<screenshot dir>/witness/`. Another program that writes a
//! byte of a watched range is named once.
//!
//! A look reads the page, so a tile the GPU wrote is snapshotted as for any CPU read: a diagnostic, not for a speed run.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release}};

use parking_lot::Mutex;

/// Frames after a dispatch at which its output is looked at.
const LOOKS: [u64; 3] = [10, 60, 600];
const RANGES_MOST: usize = 64;
const LEN_MOST: u64 = 4 << 20;

static KERNELS: LazyLock<Vec<String>> = LazyLock::new(|| {
    std::env::var("VICTORY_OUT_WITNESS")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() >= 4)
        .collect()
});

pub(crate) fn enabled() -> bool {
    !KERNELS.is_empty()
}

#[derive(Clone, Debug, PartialEq)]
struct Watched {
    hash: String,
    start: u64,
    len: u64,
    wrote: u64,
    looked: usize,
    digest: Option<u64>,
    others: Vec<String>,
}

#[derive(Default)]
struct Book(Vec<Watched>);

impl Book {
    /// `hash` writes `[start, start + len)` in `frame`; `named` = one of the programs asked for. The other writer to name, if any.
    fn write(&mut self, named: bool, hash: &str, start: u64, len: u64, frame: u64) -> Vec<(u64, u64)> {
        if named {
            if len == 0 || len > LEN_MOST {
                return Vec::new();
            }
            let fresh = Watched { hash: hash.to_owned(), start, len, wrote: frame, looked: 0, digest: None, others: Vec::new() };
            match self.0.iter().position(|w| w.start == start && w.len == len && w.hash == hash) {
                Some(i) => self.0[i] = fresh,
                None if self.0.len() < RANGES_MOST => self.0.push(fresh),
                None => {}
            }
            return Vec::new();
        }
        let mut hit = Vec::new();
        for w in &mut self.0 {
            if start < w.start + w.len && w.start < start + len && w.others.len() < 16 && !w.others.iter().any(|o| o == hash) {
                w.others.push(hash.to_owned());
                hit.push((w.start, w.len));
            }
        }
        hit
    }

    /// The ranges due for a look in `frame` (every one when `all`).
    fn due(&mut self, frame: u64, all: bool) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for w in &mut self.0 {
            let step = LOOKS.get(w.looked).is_some_and(|&n| w.wrote + n <= frame);
            if step {
                w.looked += 1;
            }
            if step || all {
                out.push((w.start, w.len));
            }
        }
        out
    }
}

static BOOK: LazyLock<Mutex<Book>> = LazyLock::new(Default::default);
static ANY: AtomicBool = AtomicBool::new(false);

/// A dispatch of `list` writes `ranges`.
pub(crate) fn note(list: usize, ranges: &[(u64, u64)]) {
    if ranges.is_empty() || !enabled() {
        return;
    }
    let named = crate::indirect_audit::matching_compute(list, &KERNELS, false);
    let bound = named.as_ref().is_some_and(|n| n.1);
    let named = named.is_some();
    if !named && !ANY.load(Acquire) {
        return;
    }
    let Some(hash) = crate::indirect_audit::with_compute_shader(list, |h, _| h.to_owned()) else { return };
    let frame = crate::frame::current();
    let mut book = BOOK.lock();
    for &(a, n) in ranges {
        for (start, len) in book.write(named, &hash, a, n, frame) {
            tracing::info!("out-witness|other-writer|{}|{a:#x}+{n}|over={start:#x}+{len}|frame={frame}", victory_shaders::names::label(&hash));
        }
        if named {
            ANY.store(true, Release);
            tracing::info!(
                "out-witness|write|{hash}|{a:#x}+{n}|device={:#x}|tile={}|bound={bound}|frame={frame}",
                crate::resource::device_address_for(a, n),
                crate::phys::vram_tiles::owns(a, n)
            );
        }
    }
}

/// `(digest, words that are 0, words that are all ones)`.
fn sum(bytes: &[u8]) -> (u64, usize, usize) {
    let word = |c: &[u8]| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
    let count = |v: u32| bytes.chunks_exact(4).filter(|c| word(c) == v).count();
    (xxhash_rust::xxh3::xxh3_64(bytes), count(0), count(u32::MAX))
}

fn read(start: u64, len: u64) -> Option<Vec<u8>> {
    if crate::resource::readable_end(start).is_none_or(|e| e < start + len) {
        return None;
    }
    let mut out = vec![0u8; len as usize];
    // SAFETY: the range is mapped title memory (just asked); a page the GPU wrote is trapped and the fault service fills it.
    unsafe { std::ptr::copy_nonoverlapping(start as *const u8, out.as_mut_ptr(), out.len()) };
    Some(out)
}

/// Every present, before a timed dump is taken (`dump_at` = its time).
pub(crate) fn on_present(frame: u64, dump_at: Option<f64>) {
    if !ANY.load(Acquire) {
        return;
    }
    let due = BOOK.lock().due(frame, dump_at.is_some());
    for (start, len) in due {
        let Some(bytes) = read(start, len) else {
            tracing::info!("out-witness|look|{start:#x}+{len}|frame={frame}|not readable");
            continue;
        };
        let (digest, zero, ones) = sum(&bytes);
        let mut hash = String::new();
        let mut before = None;
        let mut wrote = 0;
        if let Some(w) = BOOK.lock().0.iter_mut().find(|w| w.start == start && w.len == len) {
            before = w.digest.replace(digest);
            wrote = w.wrote;
            hash.clone_from(&w.hash);
        }
        tracing::info!(
            "out-witness|look|{hash}|{start:#x}+{len}|frame={frame}|wrote={wrote}|digest={digest:016x}|zero={zero}|ones={ones}|words={}|changed={}|tile={}",
            len / 4,
            before.is_some_and(|b| b != digest),
            crate::phys::vram_tiles::owns(start, len)
        );
        let base = std::env::var_os("VICTORY_SCREENSHOT_DIR").map_or_else(|| std::path::PathBuf::from("."), std::path::PathBuf::from).join("witness");
        let _ = std::fs::create_dir_all(&base);
        let _ = std::fs::write(base.join(format!("{hash}-{start:x}-{len}-f{frame}.bin")), &bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_output_is_looked_at_on_schedule_and_at_a_dump() {
        let mut b = Book::default();
        assert!(b.write(true, "10c8", 0x1000, 64, 100).is_empty());
        assert!(b.due(109, false).is_empty());
        assert_eq!(b.due(110, false), [(0x1000, 64)]);
        assert!(b.due(111, false).is_empty());
        assert_eq!(b.due(111, true), [(0x1000, 64)]);
        // Written again: the schedule starts over.
        b.write(true, "10c8", 0x1000, 64, 200);
        assert_eq!((b.0.len(), b.due(205, false).len(), b.due(210, false).len()), (1, 0, 1));
    }

    #[test]
    fn another_writer_of_a_watched_byte_is_named_once() {
        let mut b = Book::default();
        assert!(b.write(false, "aa", 0x1000, 64, 1).is_empty());
        b.write(true, "10c8", 0x1000, 64, 1);
        assert_eq!(b.write(false, "aa", 0x103f, 8, 2), [(0x1000, 64)]);
        assert!(b.write(false, "aa", 0x1000, 8, 3).is_empty());
        assert!(b.write(false, "bb", 0x1040, 8, 3).is_empty());
    }

    #[test]
    fn the_sum_counts_cleared_words() {
        let bytes: Vec<u8> = [0u32, u32::MAX, u32::MAX, 7].iter().flat_map(|w| w.to_ne_bytes()).collect();
        let (_, zero, ones) = sum(&bytes);
        assert_eq!((zero, ones), (1, 2));
    }
}
