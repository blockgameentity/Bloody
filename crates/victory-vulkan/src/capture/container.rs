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
