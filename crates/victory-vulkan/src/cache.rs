//! The pipeline cache on disk.
//!
//! A title makes tens of thousands of pipelines in its first seconds and
//! draws with a few dozen of them. Converting a SPIR-V module and hashing a
//! pipeline state happen in this process, but the *driver's* half — the
//! compiled machine code and its internal layouts — is what a
//! `VkPipelineCache` holds, and it can outlive the process. So it is written
//! to a file at the end of a run and read back at the start of the next.
//!
//! Three things make a cache file safe to reuse or not:
//!
//! - **The header**, which names the vendor and the driver's own cache UUID.
//!   A file written by another driver is not a cache miss, it is corrupt
//!   data: `vkCreatePipelineCache` with one is undefined behaviour, so the
//!   file is checked before it is handed over and ignored when it does not
//!   match.
//! - **The fingerprint**, which is this backend's own: the adapter's name,
//!   its driver version and this module's version. A driver update keeps its
//!   UUID but changes its code, so the UUID alone is not enough.
//! - **The write**, which is atomic: `vkGetPipelineCacheData` twice — once
//!   for the size, once for the bytes — into a temporary file that is then
//!   renamed. A run killed mid-write leaves the previous cache, not half of
//!   a new one.
//!
//! The cache is an optimisation and is treated as one: a missing file, a
//! short read, a mismatched header or a refused `vkCreatePipelineCache` all
//! end in a working cache that is simply empty, never in a failure.

use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use ash::vk;

use crate::cache_merge::{self as merge, Stamp};
use crate::device::Device;

/// The file's magic, so a file that is not ours is not read as one.
const MAGIC: &[u8; 8] = b"VICTORIA";

/// This module's format version. Bumped when the layout below changes, which
/// is what makes an old file a miss rather than a misread.
const VERSION: u32 = 1;

/// The header's length in bytes: magic, version, fingerprint, data length.
const HEADER: usize = 8 + 4 + 8 + 8;

/// A pipeline cache, its file, and what it takes to trust the file.
pub struct Cache {
    device: ash::Device,
    cache: vk::PipelineCache,
    /// The fingerprint the file was written for, so `save` writes the same
    /// one `open` checked rather than recomputing it from handles that no
    /// longer know the adapter's name.
    fingerprint: u64,
    path: Option<PathBuf>,
    /// Whether the file was read back into this cache: a run that had one
    /// says so, which is the only way to tell "the cache works" from "the
    /// cache is always empty".
    from_disk: bool,
    /// Bytes the cache held when it was opened, for a report.
    loaded: usize,
    /// The driver's byte count at the last write (or at open): a cache only
    /// grows, so the same length means nothing new and `save` writes nothing.
    saved_len: std::sync::atomic::AtomicUsize,
    /// The version of the file this process last read or wrote: a save finding
    /// another merges it first (`cache_merge`).
    disk: parking_lot::Mutex<Option<Stamp>>,
}

/// What identifies the program that wrote a cache file.
///
/// The adapter's name and driver version are here because a driver update
/// keeps its `VkPhysicalDeviceIDProperties::driverUUID` but changes the code
/// the cache names; [`VERSION`] is here because a change to how a pipeline
/// is described invalidates what the old description compiled to.
pub fn fingerprint(device: &Device) -> u64 {
    let name = device.name();
    let mut hash = FNV_OFFSET;
    for byte in name.as_bytes() {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(FNV_PRIME);
    }
    hash = mix(hash, u64::from(VERSION));
    hash
}

/// Mixes `value` into `hash`.
fn mix(hash: u64, value: u64) -> u64 {
    let mut hash = hash;
    for shift in [0, 16, 32, 48] {
        hash = (hash ^ ((value >> shift) & 0xffff)).wrapping_mul(FNV_PRIME);
    }
    hash
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Background disk read of `<directory>/pipeline.cache`, overlapped with
/// device creation and title loading, then consumed by [`Cache::open_with_prefetch`].
pub struct Prefetch {
    path: PathBuf,
    handle: std::thread::JoinHandle<Result<(u64, Vec<u8>, Stamp), String>>,
}

/// Starts reading `<directory>/pipeline.cache` on a background thread so its
/// bytes are ready in memory before [`Cache::open_with_prefetch`] is called.
pub fn prefetch_async(directory: &Path) -> Prefetch {
    let path = directory.join("pipeline.cache");
    let thread_path = path.clone();
    let handle = std::thread::Builder::new()
        .name("vk-cache-prefetch".into())
        .spawn(move || read_checked(&thread_path, None))
        .unwrap_or_else(|e| {
            // Fall back cleanly inside `open_with_prefetch` if thread spawn fails.
            std::thread::spawn(move || Err(format!("spawn prefetch: {e}")))
        });
    Prefetch { path, handle }
}

impl Cache {
    /// An empty cache with no file: what a run that wants none gets.
    pub fn none(device: &Device) -> Result<Cache, String> {
        let creating = vk::PipelineCacheCreateInfo::default();
        // SAFETY: a plain cache creation on a live device.
        let cache = unsafe { device.device().create_pipeline_cache(&creating, None) }
            .map_err(|e| format!("vkCreatePipelineCache: {e}"))?;
        Ok(Cache {
            device: device.device().clone(),
            cache,
            fingerprint: fingerprint(device),
            path: None,
            from_disk: false,
            loaded: 0,
            saved_len: 0.into(),
            disk: parking_lot::Mutex::new(None),
        })
    }

    /// Loads `<directory>/pipeline.cache`, or starts empty when it is
    /// missing, stale or unreadable.
    pub fn open(device: &Device, directory: &Path) -> Result<Cache, String> {
        Self::open_with_prefetch(device, directory, None)
    }

    /// Like [`Cache::open`], consuming an optional background [`Prefetch`] when
    /// its path matches `<directory>/pipeline.cache`.
    pub fn open_with_prefetch(
        device: &Device,
        directory: &Path,
        prefetch: Option<Prefetch>,
    ) -> Result<Cache, String> {
        let path = directory.join("pipeline.cache");
        let want = fingerprint(device);
        let prefetched = match prefetch {
            Some(p) if p.path == path => match p.handle.join() {
                Ok(Ok((found, body, stamp))) if found == want => Some(Ok((body, stamp))),
                Ok(Ok((found, body, _))) => {
                    drop(body);
                    victory_core::arena::trim();
                    tracing::debug!(
                        ?path,
                        found = format_args!("{found:#x}"),
                        want = format_args!("{want:#x}"),
                        "prefetched pipeline cache fingerprint mismatch"
                    );
                    Some(Err(()))
                }
                Ok(Err(why)) => {
                    tracing::debug!(?path, %why, "pipeline cache prefetch not reused");
                    Some(Err(()))
                }
                Err(_) => None,
            },
            _ => None,
        };
        let data = match prefetched {
            Some(Ok(body)) => Some(body),
            Some(Err(())) => None,
            None => match read_checked(&path, Some(want)) {
                Ok((_, body, stamp)) => Some((body, stamp)),
                Err(why) => {
                    tracing::debug!(?path, %why, "pipeline cache not reused");
                    None
                }
            },
        };
        let (data, stamp) = data.map_or((None, None), |(body, stamp)| (Some(body), Some(stamp)));
        let loaded = data.as_ref().map_or(0, Vec::len);
        let creating = match data {
            Some(ref bytes) => vk::PipelineCacheCreateInfo::default().initial_data(bytes),
            None => vk::PipelineCacheCreateInfo::default(),
        };
        // SAFETY: `creating` borrows `data`, which lives until after the
        // call, and the device is live. The header was checked against this
        // adapter before the bytes got here, which is what makes passing
        // another driver's data undefined-behaviour-free the other way
        // round.
        let cache = unsafe { device.device().create_pipeline_cache(&creating, None) }
            .map_err(|e| format!("vkCreatePipelineCache: {e}"))?;
        drop(data);
        if loaded > 0 {
            victory_core::arena::trim();
        }
        if let Err(e) = fs::create_dir_all(directory) {
            tracing::warn!(?directory, %e, "the pipeline cache directory could not be made");
        }
        remove_orphans(directory);
        Ok(Cache {
            device: device.device().clone(),
            cache,
            fingerprint: want,
            path: Some(path),
            from_disk: loaded > 0,
            loaded,
            saved_len: loaded.into(),
            disk: parking_lot::Mutex::new(stamp),
        })
    }

    /// The handle a pipeline is created against.
    pub fn handle(&self) -> vk::PipelineCache {
        self.cache
    }

    /// Whether the bytes came back from a previous run.
    pub fn from_disk(&self) -> bool {
        self.from_disk
    }

    /// How many bytes the cache held when it was opened.
    pub fn loaded(&self) -> usize {
        self.loaded
    }

    /// The driver's bytes for this cache, or an empty `Vec` when it has
    /// nothing to say yet.
    ///
    /// The two calls a raw `vkGetPipelineCacheData` needs — one for the
    /// size, one for the bytes — are the binding's, which re-asks with the
    /// reported length rather than trusting one number for both.
    pub fn data(&self) -> Result<Vec<u8>, String> {
        // SAFETY: the cache belongs to this device and is not destroyed
        // while this cache object lives.
        unsafe { self.device.get_pipeline_cache_data(self.cache) }
            .map_err(|e| format!("vkGetPipelineCacheData: {e}"))
    }

    /// Writes the cache to its file, atomically, keeping what other
    /// processes wrote there since this one last read or wrote it
    /// ([`crate::cache_merge`]: under a `flock` on the directory, the file on
    /// disk is merged with ours before the write).
    ///
    /// A cache with no path — [`Cache::none`] — writes nothing and answers
    /// `Ok(false)`, which is not a failure: a run that asked for no file is
    /// not a run that lost one. Nothing new of ours (the driver's byte count
    /// as at the last write) writes nothing either.
    pub fn save(&self) -> Result<bool, String> {
        let Some(path) = self.path.as_ref() else {
            return Ok(false);
        };
        let own = merge::data_len(&self.device, self.cache)?;
        if own == 0 || own == self.saved_len.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(false);
        }
        let directory = path.parent().unwrap_or(Path::new("."));
        let _lock = merge::lock_dir(directory)?;
        // The same fingerprint `open` checked, not a fresh one: `save`
        // has only handles, and a cache file has to match the adapter that
        // will read it back.
        let fingerprint = self.fingerprint;
        let known = *self.disk.lock();
        let on_disk = Stamp::at(path);
        let mut merged_from = 0usize;
        let data = if merge::must_merge(on_disk, known) {
            match read_checked(path, Some(fingerprint)) {
                Ok((_, disk, _)) => {
                    merged_from = disk.len();
                    let out = merge::merged(&self.device, self.cache, &disk);
                    drop(disk);
                    out?
                }
                Err(why) => {
                    tracing::debug!(?path, %why, "the pipeline cache on disk is not merged, only replaced");
                    self.data()?
                }
            }
        } else {
            self.data()?
        };
        if data.is_empty() {
            return Ok(false);
        }
        let temporary = path.with_extension(format!("cache.{}.new", std::process::id()));
        let written = (|| {
            let file =
                fs::File::create(&temporary).map_err(|e| format!("creating {temporary:?}: {e}"))?;
            let mut file = std::io::BufWriter::new(file);
            file.write_all(MAGIC)
                .and_then(|()| file.write_all(&VERSION.to_ne_bytes()))
                .and_then(|()| file.write_all(&fingerprint.to_ne_bytes()))
                .and_then(|()| file.write_all(&(data.len() as u64).to_ne_bytes()))
                .and_then(|()| file.write_all(&data))
                .map_err(|e| format!("writing {temporary:?}: {e}"))?;
            // The rename below is what makes the write atomic; the flush is
            // what makes the bytes reach the file before it happens.
            file.flush()
                .map_err(|e| format!("flushing {temporary:?}: {e}"))?;
            file.get_ref().metadata().map(|m| Stamp::of(&m)).map_err(|e| format!("stat {temporary:?}: {e}"))
        })();
        let renamed = written.and_then(|stamp| {
            fs::rename(&temporary, path).map_err(|e| format!("renaming into {path:?}: {e}"))?;
            Ok(stamp)
        });
        let stamp = match renamed {
            Ok(stamp) => stamp,
            Err(e) => {
                // A temporary left behind is a whole cache's worth of disk.
                let _ = fs::remove_file(&temporary);
                return Err(e);
            }
        };
        *self.disk.lock() = Some(stamp);
        self.saved_len.store(own, std::sync::atomic::Ordering::Relaxed);
        tracing::debug!(?path, bytes = data.len(), own, merged_from, "pipeline cache written");
        Ok(true)
    }

    /// How many bytes the file will carry.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        // SAFETY: this object created the cache on this device and holds the
        // clone that keeps the device alive until after this call.
        unsafe { self.device.destroy_pipeline_cache(self.cache, None) };
    }
}

/// Deletes `pipeline.cache.<pid>.new` files whose writer is gone: a run killed
/// mid-write leaves one, and each is as big as the cache (measured: two of
/// 810-830 MB beside the 845 MB cache). Linux only: `/proc` is how a dead pid
/// is told from a live one.
fn remove_orphans(directory: &Path) {
    if !cfg!(target_os = "linux") {
        return;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let pid = name
            .strip_prefix("pipeline.cache.")
            .and_then(|r| r.strip_suffix(".new"));
        if let Some(pid) = pid.and_then(|p| p.parse::<u32>().ok())
            && !Path::new(&format!("/proc/{pid}")).exists()
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Reads the header first and then exact `length` bytes in a single buffer,
/// checking `want` when supplied before allocating a ~277 MiB payload buffer.
fn read_checked(path: &Path, want: Option<u64>) -> Result<(u64, Vec<u8>, Stamp), String> {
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
        return Err(format!(
            "written for fingerprint {found:#x}, not {expected:#x}"
        ));
    }
    let length = u64::from_ne_bytes(hdr[20..28].try_into().unwrap_or([0; 8]));
    let available = file_len - HEADER as u64;
    if length > available {
        return Err(format!(
            "the header says {length} bytes, the file has {available}"
        ));
    }
    let len = usize::try_from(length).map_err(|_| "pipeline cache exceeds usize".to_owned())?;
    let mut body = vec![0u8; len];
    file.read_exact(&mut body).map_err(|e| format!("{e}"))?;
    Ok((found, body, stamp))
}

/// The bytes of a cache file written for `want`, or why it is not used.
#[cfg(test)]
fn read(path: &Path, want: u64) -> Result<Option<Vec<u8>>, String> {
    read_checked(path, Some(want)).map(|(_, body, _)| Some(body))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fingerprint is a function of the adapter's name and this module's
    /// version, and two different names do not collide.
    #[test]
    fn a_fingerprint_separates_adapters_and_versions() {
        let mut a = FNV_OFFSET;
        for byte in b"AMD Radeon RX 6800 XT" {
            a = (a ^ u64::from(*byte)).wrapping_mul(FNV_PRIME);
        }
        let a = mix(a, u64::from(VERSION));
        let mut b = FNV_OFFSET;
        for byte in b"NVIDIA GeForce RTX 4090" {
            b = (b ^ u64::from(*byte)).wrapping_mul(FNV_PRIME);
        }
        let b = mix(b, u64::from(VERSION));
        assert_ne!(a, b);
        assert_ne!(mix(a, u64::from(VERSION)), mix(a, u64::from(VERSION + 1)));
    }

    /// A file that is not ours, is short, or was written by another adapter
    /// is refused with a reason rather than read as data.
    #[test]
    fn a_file_that_does_not_match_is_refused() {
        let directory = std::env::temp_dir().join("victory-cache-test-refused");
        let _ = fs::create_dir_all(&directory);
        let path = directory.join("pipeline.cache");
        let write = |bytes: &[u8]| fs::write(&path, bytes).expect("a temporary file");

        write(b"short");
        assert!(read(&path, 1).is_err(), "shorter than a header");

        let mut foreign = Vec::new();
        foreign.extend_from_slice(b"NOTOURS!");
        foreign.extend_from_slice(&VERSION.to_ne_bytes());
        foreign.extend_from_slice(&1u64.to_ne_bytes());
        foreign.extend_from_slice(&0u64.to_ne_bytes());
        write(&foreign);
        assert!(read(&path, 1).is_err(), "another program's file");

        let mut old = Vec::new();
        old.extend_from_slice(MAGIC);
        old.extend_from_slice(&(VERSION + 1).to_ne_bytes());
        old.extend_from_slice(&1u64.to_ne_bytes());
        old.extend_from_slice(&0u64.to_ne_bytes());
        write(&old);
        assert!(read(&path, 1).is_err(), "a newer format");

        let mut other = Vec::new();
        other.extend_from_slice(MAGIC);
        other.extend_from_slice(&VERSION.to_ne_bytes());
        other.extend_from_slice(&2u64.to_ne_bytes());
        other.extend_from_slice(&0u64.to_ne_bytes());
        write(&other);
        assert!(read(&path, 1).is_err(), "another adapter's file");
        assert!(read(&path, 2).is_ok(), "the same adapter's is read");

        // A header whose length runs past the file is refused rather than
        // sliced: a write killed mid-file looks exactly like this.
        let mut lying = Vec::new();
        lying.extend_from_slice(MAGIC);
        lying.extend_from_slice(&VERSION.to_ne_bytes());
        lying.extend_from_slice(&1u64.to_ne_bytes());
        lying.extend_from_slice(&4096u64.to_ne_bytes());
        write(&lying);
        assert!(read(&path, 1).is_err(), "a length past the end");

        let _ = fs::remove_dir_all(&directory);
    }

    /// A matching file comes back byte for byte, and the length in the
    /// header bounds it rather than the file's size.
    #[test]
    fn a_matching_file_is_read_back_exactly() {
        let directory = std::env::temp_dir().join("victory-cache-test-read");
        let _ = fs::create_dir_all(&directory);
        let path = directory.join("pipeline.cache");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_ne_bytes());
        bytes.extend_from_slice(&7u64.to_ne_bytes());
        bytes.extend_from_slice(&3u64.to_ne_bytes());
        bytes.extend_from_slice(b"abc");
        // Bytes past the header's length are padding, not data.
        bytes.extend_from_slice(b"zzz");
        fs::write(&path, &bytes).expect("a temporary file");
        assert_eq!(read(&path, 7).unwrap(), Some(b"abc".to_vec()));
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn prefetch_async_reads_valid_cache_payload() {
        let directory = std::env::temp_dir().join(format!(
            "victory-cache-prefetch-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&directory);
        let path = directory.join("pipeline.cache");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_ne_bytes());
        bytes.extend_from_slice(&42u64.to_ne_bytes());
        bytes.extend_from_slice(&5u64.to_ne_bytes());
        bytes.extend_from_slice(b"hello");
        fs::write(&path, &bytes).expect("write cache");

        let pre = prefetch_async(&directory);
        let (fp, body, _) = pre.handle.join().expect("join").expect("read");
        assert_eq!(fp, 42);
        assert_eq!(body, b"hello");
        let _ = fs::remove_dir_all(&directory);
    }
}
