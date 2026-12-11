//! Capture data parked on disk instead of in RAM.
//!
//! A frame capture used to hold every image's bytes (2+ GB of render targets) and the root spans
//! (up to 768 MiB) in `Vec`s until the file was written, which with a world already at 15-18 GB PSS
//! got the process OOM-killed. A [`Spill`] is an unlinked scratch file next to the capture: bytes are
//! appended as they are produced and streamed back into the `.vcap` one piece at a time.
//!
//! `VICTORY_CAPTURE_RAM_MIB` (default 512) is the bound on the *extra* RAM the capture may hold:
//! staging in flight, the drain's copy of one image, and the compression batch.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use parking_lot::Mutex;

/// Where one image's bytes sit in the spill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub layout: i32,
    pub off: u64,
    pub len: u64,
}

#[derive(Default)]
struct Index {
    len: u64,
    images: HashMap<u64, Slot>,
    /// `(image raw, why)` for images that could not be read.
    refused: Vec<(u64, String)>,
}

/// An append-only scratch file with an index of images in it.
pub(crate) struct Spill {
    file: File,
    index: Mutex<Index>,
}

/// The bound on extra RAM a capture may hold, in bytes (`VICTORY_CAPTURE_RAM_MIB`, default 512).
pub(crate) fn ram_budget() -> u64 {
    std::env::var("VICTORY_CAPTURE_RAM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|m| *m > 0).unwrap_or(512) << 20
}

impl Spill {
    /// A new scratch file in `dir` (created if missing), unlinked at once so a crash leaves nothing.
    pub(crate) fn create(dir: &Path) -> std::io::Result<Spill> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!(".spill-{}-{}", std::process::id(), SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        #[cfg(unix)]
        let file = {
            let file = File::options().read(true).write(true).create_new(true).open(&path)?;
            let _ = std::fs::remove_file(&path);
            file
        };
        // An open file cannot be unlinked on Windows: the system deletes it when the handle closes.
        #[cfg(windows)]
        let file = {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
            File::options().read(true).write(true).create_new(true).custom_flags(FILE_FLAG_DELETE_ON_CLOSE).open(&path)?
        };
        Ok(Spill { file, index: Mutex::new(Index::default()) })
    }

    /// Appends raw bytes; returns their offset.
    pub(crate) fn append(&self, bytes: &[u8]) -> std::io::Result<u64> {
        let mut ix = self.index.lock();
        let off = ix.len;
        crate::file_at::write_all_at(&self.file, bytes, off)?;
        ix.len += bytes.len() as u64;
        Ok(off)
    }

    /// Bytes appended so far.
    pub(crate) fn len(&self) -> u64 {
        self.index.lock().len
    }

    pub(crate) fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
        crate::file_at::read_exact_at(&self.file, buf, off)
    }

    /// Reads `len` bytes at `off` (small spans only).
    pub(crate) fn read_vec(&self, off: u64, len: u64) -> Option<Vec<u8>> {
        let mut v = vec![0u8; len as usize];
        self.read_at(off, &mut v).ok().map(|()| v)
    }

    /// Appends one image's bytes and indexes them under `raw`.
    pub(crate) fn put_image(&self, raw: u64, layout: i32, bytes: &[u8]) {
        match self.append(bytes) {
            Ok(off) => {
                self.index.lock().images.insert(raw, Slot { layout, off, len: bytes.len() as u64 });
            }
            Err(e) => self.refuse(raw, format!("spill write failed: {e}")),
        }
    }

    pub(crate) fn refuse(&self, raw: u64, why: String) {
        self.index.lock().refused.push((raw, why));
    }

    pub(crate) fn image(&self, raw: u64) -> Option<Slot> {
        self.index.lock().images.get(&raw).copied()
    }

    pub(crate) fn refused(&self) -> Vec<(u64, String)> {
        self.index.lock().refused.clone()
    }
}

static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_come_back_from_the_unlinked_file() {
        let _serial = crate::test_serial::lock();
        let dir = tempfile::tempdir().unwrap();
        let s = Spill::create(dir.path()).unwrap();
        s.put_image(7, 3, &[1, 2, 3, 4]);
        s.put_image(9, 5, &[9; 10]);
        s.refuse(11, "no".into());
        assert_eq!(s.image(9), Some(Slot { layout: 5, off: 4, len: 10 }));
        assert_eq!(s.read_vec(0, 4).unwrap(), [1, 2, 3, 4]);
        assert_eq!(s.refused().len(), 1);
        // Windows deletes the file when its handle closes (`FILE_FLAG_DELETE_ON_CLOSE`), not at once.
        #[cfg(unix)]
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "the scratch file is unlinked");
        #[cfg(windows)]
        {
            drop(s);
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "the scratch file is gone with its handle");
        }
    }
}
