//! A file mapped instead of copied.
//!
//! A title's image, a shader cache entry and a 200 GB precompiler walk all
//! have the same shape: a file exists, and every byte of it is read once.
//! `fs::read` puts a copy of it in the heap and then the caller reads that;
//! mapping hands back the page cache and lets the kernel fault it in.
//!
//! Read-only on purpose. A writable mapping of a title file is a copy-on-write
//! the loader cannot see, and the title's memory model needs its own region
//! table for anything writable.

use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

/// A file's bytes, mapped.
pub struct Mapped {
    map: Mmap,
    path: PathBuf,
}

impl Mapped {
    /// Maps `path` read-only.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Mapped> {
        let path = path.as_ref();
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only and this type never hands out a
        // mutable reference to it. A title file that is truncated underneath
        // the map is the caller's concern, and `Mapped::bytes` is the only
        // way to reach the contents.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Mapped {
            map,
            path: path.to_owned(),
        })
    }

    /// The whole file.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the mapping is backed by huge pages, which is what a 256 MiB
    /// image wants. A hint only: the kernel may refuse.
    #[cfg(target_os = "linux")]
    pub fn advise_huge_pages(&self) {
        let _ = self.map.advise(memmap2::Advice::HugePage);
    }

    #[cfg(not(target_os = "linux"))]
    pub fn advise_huge_pages(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn a_mapped_file_reads_back_what_was_written() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("image.bin");
        let mut file = File::create(&path).expect("create");
        file.write_all(b"title bytes").expect("write");
        drop(file);

        let mapped = Mapped::open(&path).expect("map");
        assert_eq!(mapped.bytes(), b"title bytes");
        assert_eq!(mapped.len(), 11);
        assert!(!mapped.is_empty());
        assert_eq!(mapped.path(), path);
    }

    #[test]
    fn an_empty_file_maps_to_no_bytes() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("empty.bin");
        File::create(&path).expect("create");
        let mapped = Mapped::open(&path).expect("map");
        assert!(mapped.is_empty());
        assert_eq!(mapped.bytes(), b"");
    }

    #[test]
    fn a_missing_file_is_an_io_error_not_a_panic() {
        let dir = tempfile::tempdir().expect("a temp dir");
        assert!(Mapped::open(dir.path().join("absent.bin")).is_err());
    }
}
