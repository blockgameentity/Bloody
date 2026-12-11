//! Merge-on-save: a pipeline cache file several processes write.
//!
//! `<cache>/vulkan-pipelines/compute/pipeline.cache` is written by every game
//! load, replay and warm of every worktree, each from the cache it opened at
//! start plus what it compiled itself. A plain write-and-rename made the last
//! writer win: a warm's giants (30-90 s each) were gone as soon as a load that
//! had opened the file before the warm saved its own copy, and the warm's
//! index still said "built" (`target/loop/gq-1`: 197 of 291 giants missed the
//! cache, among them `955c376f7870e2c6`, under 1 s in every earlier run).
//!
//! So a save takes an exclusive `flock` on `pipeline.cache.lock` beside the
//! file, and when the file is not the one this process last read or wrote
//! (length + mtime, [`Stamp`]), it loads it into a scratch `VkPipelineCache`,
//! `vkMergePipelineCaches` ours into that scratch (the scratch is the
//! destination: the destination must be externally synchronized and ours is
//! in use by compiles on other threads), and writes the scratch's bytes. A
//! file written for another adapter or format is not merged, only replaced.

use std::fs;
use std::path::Path;
use std::time::SystemTime;

use ash::vk;

/// What identifies one version of the file on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stamp {
    pub len: u64,
    pub modified: Option<SystemTime>,
}

impl Stamp {
    pub(crate) fn of(meta: &fs::Metadata) -> Stamp {
        Stamp { len: meta.len(), modified: meta.modified().ok() }
    }

    /// The file at `path` now, `None` when there is none.
    pub(crate) fn at(path: &Path) -> Option<Stamp> {
        fs::metadata(path).ok().map(|m| Stamp::of(&m))
    }
}

/// Whether a save must merge the file first: it exists and is not the
/// version this process last read or wrote.
pub(crate) fn must_merge(on_disk: Option<Stamp>, known: Option<Stamp>) -> bool {
    on_disk.is_some() && on_disk != known
}

/// An exclusive lock on `<directory>/pipeline.cache.lock`, held until dropped
/// (closing the descriptor releases a `flock`; on Windows `LockFileEx` on the whole
/// file, released when the handle closes). On any other host there is no lock: the
/// rename is still atomic, only the merge can race.
pub(crate) struct DirLock {
    _file: Option<fs::File>,
}

pub(crate) fn lock_dir(directory: &Path) -> Result<DirLock, String> {
    let path = directory.join("pipeline.cache.lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|e| format!("opening {path:?}: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        loop {
            // SAFETY: a descriptor this function owns; `flock` only blocks.
            let r = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if r == 0 {
                break;
            }
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::Interrupted {
                return Err(format!("flock {path:?}: {e}"));
            }
        }
    }
    #[cfg(windows)]
    lock_exclusive_windows(&file).map_err(|e| format!("LockFileEx {path:?}: {e}"))?;
    Ok(DirLock { _file: Some(file) })
}

/// Blocks until this handle holds an exclusive `LockFileEx` lock on byte range
/// `0..u32::MAX` of the file (the lock file is empty; locking past the end is allowed).
#[cfg(windows)]
fn lock_exclusive_windows(file: &fs::File) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle as _;
    use windows_sys::Win32::Storage::FileSystem::LockFileEx;
    use windows_sys::Win32::System::IO::OVERLAPPED;
    // SAFETY: a zeroed OVERLAPPED is offset 0 with no event, valid for a synchronous
    // handle; the handle is open for the whole call.
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    // SAFETY: `file` is an open handle this function borrows; without
    // `LOCKFILE_FAIL_IMMEDIATELY` the call blocks until the lock is granted.
    let ok = unsafe { LockFileEx(file.as_raw_handle(), 0x2 /* LOCKFILE_EXCLUSIVE_LOCK */, 0, u32::MAX, 0, &mut overlapped) };
    if ok == 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
}

/// The bytes of `disk` (a driver payload checked for this adapter) with
/// `ours` merged in: a scratch cache made from `disk`, ours merged into it,
/// its data read back.
pub(crate) fn merged(device: &ash::Device, ours: vk::PipelineCache, disk: &[u8]) -> Result<Vec<u8>, String> {
    let info = vk::PipelineCacheCreateInfo::default().initial_data(disk);
    // SAFETY: `disk` lives across the call and passed the same header check
    // `Cache::open` applies before handing bytes to the driver.
    let scratch = unsafe { device.create_pipeline_cache(&info, None) }
        .map_err(|e| format!("vkCreatePipelineCache (merge): {e}"))?;
    // SAFETY: `scratch` is this function's alone (the destination must be
    // externally synchronized); `ours` is only read.
    let result = unsafe { device.merge_pipeline_caches(scratch, &[ours]) }
        .map_err(|e| format!("vkMergePipelineCaches: {e}"))
        // SAFETY: the scratch cache is live and only this thread uses it.
        .and_then(|()| unsafe { device.get_pipeline_cache_data(scratch) }.map_err(|e| format!("vkGetPipelineCacheData: {e}")));
    // SAFETY: made above, no create uses it.
    unsafe { device.destroy_pipeline_cache(scratch, None) };
    result
}

/// The driver's byte count for `cache` without copying the bytes.
pub(crate) fn data_len(device: &ash::Device, cache: vk::PipelineCache) -> Result<usize, String> {
    let mut size = 0usize;
    // SAFETY: a size-only query (null data pointer) on a live cache.
    let r = unsafe { (device.fp_v1_0().get_pipeline_cache_data)(device.handle(), cache, &mut size, std::ptr::null_mut()) };
    if r == vk::Result::SUCCESS { Ok(size) } else { Err(format!("vkGetPipelineCacheData (size): {r}")) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn only_a_file_someone_else_wrote_is_merged() {
        let t = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
        let a = Stamp { len: 10, modified: Some(t) };
        let b = Stamp { len: 10, modified: Some(t + Duration::from_millis(1)) };
        assert!(!must_merge(None, Some(a)), "no file: nothing to merge");
        assert!(!must_merge(Some(a), Some(a)), "our own last write");
        assert!(must_merge(Some(b), Some(a)), "same length, rewritten since");
        assert!(must_merge(Some(a), None), "a file we never read");
    }

    #[test]
    fn the_dir_lock_excludes_a_second_holder_until_dropped() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let held = lock_dir(dir.path()).expect("the first lock");
        let (tx, rx) = std::sync::mpsc::channel();
        let path = dir.path().to_path_buf();
        let waiter = std::thread::spawn(move || {
            let _second = lock_dir(&path).expect("the second lock");
            tx.send(()).expect("send");
        });
        #[cfg(any(unix, windows))]
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err(), "the second waits while the first holds");
        drop(held);
        rx.recv_timeout(Duration::from_secs(5)).expect("the second gets it once the first is dropped");
        waiter.join().expect("join");
    }
}
