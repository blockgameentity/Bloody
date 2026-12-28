//! Pipeline cache file I/O without a heap copy of the payload (`VICTORY_CACHE_IO`).
//!
//! The two cache files are 2.1 GB (graphics) and 2.8 GB (compute) by 2026-12-12 (`b11`: `bytes=2134238892`,
//! `bytes=2765620314`). Read into a `Vec` they were 4.9 GB of our own anonymous memory at boot, next to the
//! driver's copy, and every save (`cache_saves` 2 in `b11`'s 57 s, plus the stop's flush of both) put
//! the whole cache into a `Vec` again: +2.1 / +2.8 GB of anon per save, three such buffers when the file
//! had to be merged (the disk file, the driver's scratch, the merged bytes), and as many dirty page-cache
//! bytes again, all charged to the 24 GB `victory-heavy.slice` (`memory.events max 313202`, `oom_kill 1`).
//!
//! Mapped (the default): a read maps the file (page cache, clean and reclaimable, never anon) and hands
//! the mapping to `vkCreatePipelineCache`; a write sizes the temporary file, maps it shared and lets
//! `vkGetPipelineCacheData` write straight into it, then `fdatasync`s it. Both drop the file's pages from
//! the page cache once done (`POSIX_FADV_DONTNEED`): the bytes are in the driver by then, and the next
//! reader is another process minutes later. `VICTORY_CACHE_IO=vec` = the old heap buffers, no sync, no
//! drop.

use std::fs;
use std::io::{Read as _, Write as _};
use std::path::Path;
use std::sync::OnceLock;

use crate::cache_merge::Stamp;

/// The file's magic, so a file that is not ours is not read as one.
pub(crate) const MAGIC: &[u8; 8] = b"VICTORIA";

/// This module's format version. Bumped when the layout below changes, which
/// is what makes an old file a miss rather than a misread.
pub(crate) const VERSION: u32 = 1;

/// The header's length in bytes: magic, version, fingerprint, data length.
pub(crate) const HEADER: usize = 8 + 4 + 8 + 8;

/// The header of a file holding `len` payload bytes written for `fingerprint`.
pub(crate) fn header(fingerprint: u64, len: u64) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_ne_bytes());
    h[12..20].copy_from_slice(&fingerprint.to_ne_bytes());
    h[20..28].copy_from_slice(&len.to_ne_bytes());
    h
}

/// Whether payloads go through file mappings (default) or heap buffers (`VICTORY_CACHE_IO=vec`).
pub(crate) fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_CACHE_IO").is_ok_and(|v| v.trim() == "vec"))
}

/// A cache file's payload: a mapping of the file or a heap copy of it.
pub(crate) struct Body {
    heap: Vec<u8>,
    map: Option<memmap2::Mmap>,
    file: Option<fs::File>,
    len: usize,
}

impl Body {
    /// The payload bytes (without the header).
    pub fn bytes(&self) -> &[u8] {
        match &self.map {
            Some(map) => &map[HEADER..HEADER + self.len],
            None => &self.heap,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the payload is a mapping (no heap copy).
    pub fn is_mapped(&self) -> bool {
        self.map.is_some()
    }
}

impl Drop for Body {
    fn drop(&mut self) {
        if let Some(map) = self.map.take() {
            drop(map);
            if let Some(file) = &self.file {
                drop_cached(file);
            }
        }
    }
}

/// Asks the kernel to drop `file`'s clean page-cache pages (unix; elsewhere nothing).
pub(crate) fn drop_cached(file: &fs::File) {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        // SAFETY: advisory call on an open descriptor this function borrows.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(unix))]
    let _ = file;
}

/// Reads the header, checks it (`want` when given), then the payload: mapped
/// (`MAP_POPULATE`, so a prefetch thread still does the disk read) or into a
/// heap buffer. Returns the fingerprint found, the payload and the file's stamp.
pub(crate) fn read_checked(path: &Path, want: Option<u64>, mapped: bool) -> Result<(u64, Body, Stamp), String> {
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err("no file yet".to_owned());
        }
        Err(e) => return Err(format!("{e}")),
    };
    let meta = file.metadata().map_err(|e| format!("stat {path:?}: {e}"))?;
    let stamp = Stamp::of(&meta);
    let file_len = meta.len();
    if file_len < HEADER as u64 {
        return Err(format!("{file_len} bytes is shorter than a header"));
    }
    let mut hdr = [0u8; HEADER];
    file.read_exact(&mut hdr).map_err(|e| format!("{e}"))?;
    if &hdr[..8] != MAGIC {
        return Err("not a cache file of ours".to_owned());
    }
    let version = u32::from_ne_bytes(hdr[8..12].try_into().unwrap_or([0; 4]));
    if version != VERSION {
        return Err(format!("version {version}, not {VERSION}"));
    }
    let found = u64::from_ne_bytes(hdr[12..20].try_into().unwrap_or([0; 8]));
    if let Some(expected) = want
        && found != expected
    {
        return Err(format!("written for fingerprint {found:#x}, not {expected:#x}"));
    }
    let length = u64::from_ne_bytes(hdr[20..28].try_into().unwrap_or([0; 8]));
    let available = file_len - HEADER as u64;
    if length > available {
        return Err(format!("the header says {length} bytes, the file has {available}"));
    }
    let len = usize::try_from(length).map_err(|_| "pipeline cache exceeds usize".to_owned())?;
    if mapped && len > 0 {
        // SAFETY: every writer of these files writes a temporary file and renames it over this
        // one, so the inode mapped here is never truncated or rewritten while mapped.
        let map = unsafe { memmap2::MmapOptions::new().len(HEADER + len).populate().map(&file) }
            .map_err(|e| format!("mapping {path:?}: {e}"))?;
        return Ok((found, Body { heap: Vec::new(), map: Some(map), file: Some(file), len }, stamp));
    }
    let mut heap = vec![0u8; len];
    file.read_exact(&mut heap).map_err(|e| format!("{e}"))?;
    Ok((found, Body { heap, map: None, file: None, len }, stamp))
}

/// What one fill of the payload buffer did.
pub(crate) enum Fill {
    /// Wrote this many bytes (at most the buffer's length).
    Done(usize),
    /// The source grew past the buffer (`VK_INCOMPLETE`): size again.
    Grew,
}

/// Writes `<header><payload>` to `tmp`: `size` says how many bytes the source
/// has now, `fill` writes them into the buffer it is given. Mapped, the buffer
/// is the file itself (no heap copy) and the file is synced and dropped from
/// the page cache; otherwise a heap buffer and a buffered write, as before.
/// `Ok(None)` when the source has nothing (no file is left behind).
pub(crate) fn write_file(
    tmp: &Path,
    fingerprint: u64,
    mapped: bool,
    mut size: impl FnMut() -> Result<usize, String>,
    mut fill: impl FnMut(&mut [u8]) -> Result<Fill, String>,
) -> Result<Option<(Stamp, usize)>, String> {
    for _ in 0..8 {
        let n = size()?;
        if n == 0 {
            return Ok(None);
        }
        let done = if mapped { write_mapped(tmp, fingerprint, n, &mut fill)? } else { write_heap(tmp, fingerprint, n, &mut fill)? };
        if let Some(done) = done {
            return Ok(Some(done));
        }
    }
    let _ = fs::remove_file(tmp);
    Err("the pipeline cache kept growing while it was read".to_owned())
}

fn write_heap(
    tmp: &Path,
    fingerprint: u64,
    n: usize,
    fill: &mut impl FnMut(&mut [u8]) -> Result<Fill, String>,
) -> Result<Option<(Stamp, usize)>, String> {
    let mut data = vec![0u8; n];
    let m = match fill(&mut data)? {
        Fill::Done(m) => m.min(n),
        Fill::Grew => return Ok(None),
    };
    data.truncate(m);
    let file = fs::File::create(tmp).map_err(|e| format!("creating {tmp:?}: {e}"))?;
    let mut file = std::io::BufWriter::new(file);
    file.write_all(&header(fingerprint, m as u64))
        .and_then(|()| file.write_all(&data))
        .map_err(|e| format!("writing {tmp:?}: {e}"))?;
    // The rename after this is what makes the write atomic; the flush is
    // what makes the bytes reach the file before it happens.
    file.flush().map_err(|e| format!("flushing {tmp:?}: {e}"))?;
    let stamp = file.get_ref().metadata().map(|m| Stamp::of(&m)).map_err(|e| format!("stat {tmp:?}: {e}"))?;
    Ok(Some((stamp, m)))
}

fn write_mapped(
    tmp: &Path,
    fingerprint: u64,
    n: usize,
    fill: &mut impl FnMut(&mut [u8]) -> Result<Fill, String>,
) -> Result<Option<(Stamp, usize)>, String> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(tmp)
        .map_err(|e| format!("creating {tmp:?}: {e}"))?;
    let total = HEADER + n;
    reserve(&file, total).map_err(|e| format!("reserving {total} bytes for {tmp:?}: {e}"))?;
    // SAFETY: a file this function just created and alone writes; it is fully
    // allocated above, so a store into the mapping cannot hit a missing block.
    let mut map = unsafe { memmap2::MmapMut::map_mut(&file) }.map_err(|e| format!("mapping {tmp:?}: {e}"))?;
    let m = match fill(&mut map[HEADER..])? {
        Fill::Done(m) => m.min(n),
        Fill::Grew => return Ok(None),
    };
    map[..HEADER].copy_from_slice(&header(fingerprint, m as u64));
    drop(map);
    file.set_len((HEADER + m) as u64).map_err(|e| format!("trimming {tmp:?}: {e}"))?;
    file.sync_data().map_err(|e| format!("syncing {tmp:?}: {e}"))?;
    drop_cached(&file);
    let stamp = file.metadata().map(|m| Stamp::of(&m)).map_err(|e| format!("stat {tmp:?}: {e}"))?;
    Ok(Some((stamp, m)))
}

/// Gives `file` `len` bytes of real blocks (a full disk fails here, not as a
/// `SIGBUS` on a store into the mapping).
fn reserve(file: &fs::File, len: usize) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd as _;
        // SAFETY: an open descriptor this function borrows.
        let r = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, len as libc::off_t) };
        if r != 0 {
            return Err(std::io::Error::from_raw_os_error(r));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    file.set_len(len as u64)
}

#[cfg(test)]
#[path = "cache_io_tests.rs"]
pub(crate) mod tests;
