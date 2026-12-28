//! The capture file: named sections, each zstd-compressed with a checksum,
//! followed by an index and a fixed trailer.
//!
//! ```text
//! "VICTCAP\0" u32 version | section frames ... | index (JSON) | u64 index_offset u64 index_len "VICTEND\0"
//! ```
//!
//! The index lives at the end so a writer can stream sections out and stop at
//! its size bound; a reader finds it from the trailer. Every length read from
//! a file is bounded before anything is allocated.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};

use serde::{Deserialize, Serialize};

/// First bytes of a capture.
pub const MAGIC: &[u8; 8] = b"VICTCAP\0";
/// Last bytes of a capture.
pub const END_MAGIC: &[u8; 8] = b"VICTEND\0";
/// The format this build writes. A reader refuses any other: bump it when a
/// section's meaning changes, never reuse a number.
/// 2: `f32` fields as their bit patterns (`fbits`), so NaN and infinity survive.
pub const VERSION: u32 = 2;
/// The oldest format a reader still opens: 1 differs from 2 only in how `f32`
/// fields are written, which `fbits` reads either way.
pub const MIN_VERSION: u32 = 1;
/// Raw bytes a streamed section holds in memory at once.
pub const PIECE: u64 = 8 << 20;
/// The largest index a reader will parse.
const MAX_INDEX: u64 = 64 << 20;
/// The largest section a reader will inflate.
pub const MAX_SECTION: u64 = 8 << 30;

/// Why a capture could not be written or read.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// Not a capture, or cut short.
    Malformed(String),
    /// Written by a build with another format number.
    Version { found: u32, supported: u32 },
    /// The writer's bound would be passed.
    TooLarge { wanted: u64, limit: u64 },
    /// A section that is not in the file.
    Missing(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "capture i/o: {e}"),
            Error::Malformed(why) => write!(f, "malformed capture: {why}"),
            Error::Version { found, supported } => write!(
                f,
                "capture format version {found}, this build reads {supported}: capture again with this build"
            ),
            Error::TooLarge { wanted, limit } => write!(
                f,
                "capture refused: {} MiB of raw data would pass the {} MiB bound (VICTORY_CAPTURE_MAX_MIB)",
                wanted >> 20,
                limit >> 20
            ),
            Error::Missing(name) => write!(f, "capture has no section {name:?}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Where one section sits in the file.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Entry {
    pub offset: u64,
    pub stored: u64,
    pub raw: u64,
}

/// Writes sections, refusing to pass `limit` raw bytes in total.
pub struct Writer<W: Write + Seek> {
    out: W,
    index: BTreeMap<String, Entry>,
    raw_total: u64,
    limit: u64,
}

impl<W: Write + Seek> Writer<W> {
    /// Starts a capture with the header written.
    pub fn new(mut out: W, limit: u64) -> Result<Self, Error> {
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        Ok(Writer { out, index: BTreeMap::new(), raw_total: 0, limit })
    }

    /// Raw bytes written so far.
    pub fn raw_total(&self) -> u64 {
        self.raw_total
    }

    /// Whether `raw` more bytes still fit.
    pub fn fits(&self, raw: u64) -> bool {
        self.raw_total.saturating_add(raw) <= self.limit
    }

    /// Adds a section; a name used twice is an error, not an overwrite.
    pub fn section(&mut self, name: &str, data: &[u8]) -> Result<(), Error> {
        self.check(name, data.len() as u64)?;
        let stored = compress(data)?;
        self.put(name, &stored, data.len() as u64)
    }

    /// Adds several sections, compressing them in parallel on `pool` (the caller's
    /// own, sized to its CPU budget) and writing them in order.
    pub fn sections_parallel(&mut self, items: &[(String, Vec<u8>)], pool: &rayon::ThreadPool) -> Result<(), Error> {
        use rayon::prelude::*;
        for (name, data) in items {
            self.check(name, data.len() as u64)?;
        }
        let stored: Vec<std::io::Result<Vec<u8>>> = pool.install(|| items.par_iter().map(|(_, d)| compress(d)).collect());
        for ((name, data), s) in items.iter().zip(stored) {
            self.put(name, &s?, data.len() as u64)?;
        }
        Ok(())
    }

    /// Adds a section of `raw` bytes produced piece by piece: `fill(offset, buf)` writes the bytes
    /// at `offset` into `buf` (at most 8 MiB) or fails. Compressed straight onto the file, so memory
    /// held is one piece, never the section. A failed fill rewinds the file to where the section
    /// began (the caller truncates at the end, see `finish`'s size) and nothing is recorded.
    pub fn section_stream(
        &mut self,
        name: &str,
        raw: u64,
        mut fill: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<(), Error> {
        self.check(name, raw)?;
        let start = self.out.stream_position()?;
        let mut buf = vec![0u8; (raw.min(PIECE) as usize).max(1)];
        let done = (|| -> Result<(), Error> {
            let mut enc = zstd::Encoder::new(&mut self.out, 3)?;
            enc.include_checksum(true)?;
            let mut at = 0u64;
            while at < raw {
                let n = (raw - at).min(PIECE) as usize;
                fill(at, &mut buf[..n]).map_err(Error::Malformed)?;
                enc.write_all(&buf[..n])?;
                at += n as u64;
            }
            enc.finish()?;
            Ok(())
        })();
        if let Err(e) = done {
            self.out.seek(SeekFrom::Start(start))?;
            return Err(e);
        }
        let end = self.out.stream_position()?;
        self.index.insert(name.to_owned(), Entry { offset: start, stored: end - start, raw });
        self.raw_total += raw;
        Ok(())
    }

    fn check(&self, name: &str, len: u64) -> Result<(), Error> {
        if self.index.contains_key(name) {
            return Err(Error::Malformed(format!("section {name:?} written twice")));
        }
        let wanted = self.raw_total.saturating_add(len);
        if wanted > self.limit {
            return Err(Error::TooLarge { wanted, limit: self.limit });
        }
        Ok(())
    }

    fn put(&mut self, name: &str, stored: &[u8], raw: u64) -> Result<(), Error> {
        self.check(name, raw)?;
        let offset = self.out.stream_position()?;
        self.out.write_all(stored)?;
        self.index.insert(name.to_owned(), Entry { offset, stored: stored.len() as u64, raw });
        self.raw_total += raw;
        Ok(())
    }

    /// Writes the index and trailer; answers the file's size and the writer.
    pub fn finish(mut self) -> Result<(u64, W), Error> {
        let json = serde_json::to_vec(&self.index).map_err(|e| Error::Malformed(e.to_string()))?;
        let at = self.out.stream_position()?;
        self.out.write_all(&json)?;
        self.out.write_all(&at.to_le_bytes())?;
        self.out.write_all(&(json.len() as u64).to_le_bytes())?;
        self.out.write_all(END_MAGIC)?;
        let size = self.out.stream_position()?;
        self.out.flush()?;
        Ok((size, self.out))
    }
}

/// Reads sections by name.
pub struct Reader<R: Read + Seek> {
    input: R,
    index: BTreeMap<String, Entry>,
    size: u64,
}

impl<R: Read + Seek> Reader<R> {
    /// Opens a capture: checks both magics and the version, loads the index.
    pub fn new(mut input: R) -> Result<Self, Error> {
        let size = input.seek(SeekFrom::End(0))?;
        if size < 12 + 24 {
            return Err(Error::Malformed(format!("{size} bytes is too short")));
        }
        input.seek(SeekFrom::Start(0))?;
        let mut head = [0u8; 12];
        input.read_exact(&mut head)?;
        if &head[..8] != MAGIC {
            return Err(Error::Malformed("no VICTCAP header".into()));
        }
        let found = u32::from_le_bytes(head[8..].try_into().unwrap());
        if !(MIN_VERSION..=VERSION).contains(&found) {
            return Err(Error::Version { found, supported: VERSION });
        }
        input.seek(SeekFrom::Start(size - 24))?;
        let mut tail = [0u8; 24];
        input.read_exact(&mut tail)?;
        if &tail[16..] != END_MAGIC {
            return Err(Error::Malformed("no trailer: the capture was cut short".into()));
        }
        let at = u64::from_le_bytes(tail[..8].try_into().unwrap());
        let len = u64::from_le_bytes(tail[8..16].try_into().unwrap());
        if len > MAX_INDEX || at.checked_add(len).is_none_or(|e| e > size - 24) || at < 12 {
            return Err(Error::Malformed("index out of bounds".into()));
        }
        let mut json = vec![0u8; len as usize];
        input.seek(SeekFrom::Start(at))?;
        input.read_exact(&mut json)?;
        let index: BTreeMap<String, Entry> =
            serde_json::from_slice(&json).map_err(|e| Error::Malformed(format!("index: {e}")))?;
        for (name, e) in &index {
            if e.offset < 12 || e.offset.saturating_add(e.stored) > at || e.raw > MAX_SECTION {
                return Err(Error::Malformed(format!("section {name:?} out of bounds")));
            }
        }
        Ok(Reader { input, index, size })
    }

    /// The file's size.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Section names and entries, in name order.
    pub fn entries(&self) -> &BTreeMap<String, Entry> {
        &self.index
    }

    /// Whether a section exists.
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Inflates a section straight into `dst`, which must be exactly its raw length: no second copy.
    pub fn section_into(&mut self, name: &str, dst: &mut [u8]) -> Result<(), Error> {
        let e = self.index.get(name).cloned().ok_or_else(|| Error::Missing(name.to_owned()))?;
        if e.raw != dst.len() as u64 {
            return Err(Error::Malformed(format!("section {name:?} holds {} bytes, the caller wants {}", e.raw, dst.len())));
        }
        self.input.seek(SeekFrom::Start(e.offset))?;
        let stored = (&mut self.input).take(e.stored);
        let mut dec = zstd::Decoder::new(stored)?;
        dec.read_exact(dst)?;
        let mut extra = [0u8; 1];
        if dec.read(&mut extra)? != 0 {
            return Err(Error::Malformed(format!("section {name:?} is longer than the index says")));
        }
        Ok(())
    }

    /// Inflates a section, checking its recorded length and checksum.
    pub fn section(&mut self, name: &str) -> Result<Vec<u8>, Error> {
        let e = self.index.get(name).cloned().ok_or_else(|| Error::Missing(name.to_owned()))?;
        self.input.seek(SeekFrom::Start(e.offset))?;
        let mut stored = (&mut self.input).take(e.stored);
        let mut dec = zstd::Decoder::new(&mut stored)?;
        let mut out = Vec::with_capacity(e.raw as usize);
        // One byte past the recorded length: a longer stream is corrupt.
        (&mut dec).take(e.raw + 1).read_to_end(&mut out)?;
        if out.len() as u64 != e.raw {
            return Err(Error::Malformed(format!(
                "section {name:?} holds {} bytes, the index says {}",
                out.len(),
                e.raw
            )));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample() -> Vec<u8> {
        let mut w = Writer::new(Cursor::new(Vec::new()), 1 << 20).unwrap();
        w.section("a", b"hello hello hello hello").unwrap();
        w.section("b/zeros", &vec![0u8; 100_000]).unwrap();
        w.finish().unwrap().1.into_inner()
    }

    #[test]
    fn round_trips_sections() {
        let bytes = sample();
        assert!(bytes.len() < 10_000, "zeros compress: {}", bytes.len());
        let mut r = Reader::new(Cursor::new(bytes)).unwrap();
        assert_eq!(r.section("a").unwrap(), b"hello hello hello hello");
        assert_eq!(r.section("b/zeros").unwrap().len(), 100_000);
        assert!(matches!(r.section("c"), Err(Error::Missing(_))));
    }

    #[test]
    fn another_version_is_refused() {
        let mut bytes = sample();
        bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
        match Reader::new(Cursor::new(bytes)) {
            Err(Error::Version { found: 99, supported: VERSION }) => {}
            other => panic!("{:?}", other.err()),
        }
    }

    #[test]
    fn the_previous_format_still_opens() {
        let mut bytes = sample();
        bytes[8..12].copy_from_slice(&MIN_VERSION.to_le_bytes());
        assert!(Reader::new(Cursor::new(bytes)).is_ok());
    }

    #[test]
    fn a_truncated_file_is_refused() {
        let bytes = sample();
        let cut = bytes[..bytes.len() - 5].to_vec();
        assert!(matches!(Reader::new(Cursor::new(cut)), Err(Error::Malformed(_))));
        assert!(Reader::new(Cursor::new(vec![1u8; 10])).is_err());
    }

    #[test]
    fn a_corrupt_section_is_refused() {
        let mut bytes = sample();
        bytes[14] ^= 0xff;
        let mut r = Reader::new(Cursor::new(bytes)).unwrap();
        assert!(r.section("a").is_err());
    }

    #[test]
    fn parallel_sections_read_back_like_serial_ones() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let items: Vec<(String, Vec<u8>)> = (0..8u8).map(|i| (format!("s{i}"), vec![i; 50_000 + usize::from(i)])).collect();
        let mut w = Writer::new(Cursor::new(Vec::new()), 1 << 22).unwrap();
        w.sections_parallel(&items, &pool).unwrap();
        let mut r = Reader::new(Cursor::new(w.finish().unwrap().1.into_inner())).unwrap();
        for (n, d) in &items {
            assert_eq!(&r.section(n).unwrap(), d);
        }
    }

    #[test]
    fn the_size_bound_holds() {
        let mut w = Writer::new(Cursor::new(Vec::new()), 100).unwrap();
        w.section("a", &[1u8; 60]).unwrap();
        assert!(w.fits(40) && !w.fits(41));
        assert!(matches!(w.section("b", &[1u8; 41]), Err(Error::TooLarge { .. })));
        assert!(w.section("b", &[1u8; 40]).is_ok());
        assert!(w.section("b", &[]).is_err(), "duplicate names are refused");
    }
}

/// One section's zstd frame, with a checksum.
fn compress(data: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() / 3 + 64);
    let mut enc = zstd::Encoder::new(&mut out, 3)?;
    enc.include_checksum(true)?;
    enc.write_all(data)?;
    enc.finish()?;
    Ok(out)
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::io::Cursor;

    /// Peak resident set of this process (`VmHWM`), KiB.
    #[cfg(not(windows))]
    fn hwm_kib() -> u64 {
        let s = std::fs::read_to_string("/proc/self/status").unwrap();
        s.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|v| v.split_whitespace().next()).and_then(|v| v.parse().ok()).unwrap()
    }

    /// The Windows spelling of `VmHWM`: `PeakWorkingSetSize` of this process.
    #[cfg(windows)]
    fn hwm_kib() -> u64 {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a zeroed plain-data struct with `cb` set, filled by the call for the current process.
        let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        assert!(ok != 0, "GetProcessMemoryInfo failed");
        c.PeakWorkingSetSize as u64 >> 10
    }

    /// Mostly-zero data with a counter every 64 KiB: compresses well, cannot be all one value.
    fn fill(at: u64, buf: &mut [u8]) -> Result<(), String> {
        buf.fill(0);
        let first = at.next_multiple_of(65536);
        let mut p = first;
        while p < at + buf.len() as u64 {
            buf[(p - at) as usize..][..8].copy_from_slice(&p.to_le_bytes());
            p += 65536;
        }
        Ok(())
    }

    #[test]
    fn a_streamed_section_round_trips_and_a_failed_one_leaves_no_trace() {
        #[cfg(target_os = "linux")]
        let _rss_guard = crate::cache_io::tests::RSS_TEST_LOCK.lock();
        let mut w = Writer::new(Cursor::new(Vec::new()), 1 << 30).unwrap();
        w.section_stream("big", 20 << 20, fill).unwrap();
        let bad = w.section_stream("bad", 20 << 20, |at, b| if at >= 8 << 20 { Err("gone".into()) } else { fill(at, b) });
        assert!(bad.is_err());
        assert_eq!(w.raw_total(), 20 << 20, "a failed section counts for nothing");
        w.section("after", b"tail").unwrap();
        let (size, out) = w.finish().unwrap();
        let mut bytes = out.into_inner();
        bytes.truncate(size as usize);
        let mut r = Reader::new(Cursor::new(bytes)).unwrap();
        assert!(!r.has("bad"));
        let mut dst = vec![1u8; 20 << 20];
        r.section_into("big", &mut dst).unwrap();
        let mut want = vec![0u8; 20 << 20];
        fill(0, &mut want).unwrap();
        assert!(dst == want);
        assert_eq!(r.section("after").unwrap(), b"tail");
        assert!(r.section_into("big", &mut dst[..100]).is_err(), "a wrong destination length is refused");
    }

    /// 2 GiB written and read back with the process's peak RSS growing by a small fraction of that.
    #[test]
    fn two_gib_streams_through_bounded_memory() {
        #[cfg(target_os = "linux")]
        let _rss_guard = crate::cache_io::tests::RSS_TEST_LOCK.lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big.vcap");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let before = hwm_kib();
        let mut w = Writer::new(file, 4 << 30).unwrap();
        for i in 0..8 {
            w.section_stream(&format!("mem/{i}"), 256 << 20, fill).unwrap();
        }
        assert_eq!(w.raw_total(), 2 << 30);
        let (_, out) = w.finish().unwrap();
        drop(out.into_inner().unwrap());
        let wrote = hwm_kib();
        // Reading: one 256 MiB destination at a time, as a replay's region would be.
        let mut r = Reader::new(std::fs::File::open(&path).unwrap()).unwrap();
        let mut dst = vec![0u8; 256 << 20];
        for i in 0..8 {
            r.section_into(&format!("mem/{i}"), &mut dst).unwrap();
            assert_eq!(&dst[65536..65544], &65536u64.to_le_bytes());
        }
        let read = hwm_kib();
        let disk = std::fs::metadata(&path).unwrap().len();
        eprintln!("2 GiB raw, {} MiB on disk; peak RSS +{} MiB writing, +{} MiB reading (one 256 MiB destination)", disk >> 20, (wrote - before) >> 10, (read - before) >> 10);
        assert!((wrote - before) < 64 << 10, "writing held {} MiB", (wrote - before) >> 10);
        assert!((read - before) < 320 << 10, "reading held {} MiB", (read - before) >> 10);
    }
}
