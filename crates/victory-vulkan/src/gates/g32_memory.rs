//! G32, the memory half: how much host memory the process holds, how many copies of the driver's zstd dictionary lie in
//! it, and whether those copies can share one set of pages. Nothing here needs a device (`g32_cpu` tests it).
//!
//! Every entry of the binary store holds the same 2 MiB binary (`..._NVDICT_...`, a zstd dictionary: magic `37 a4 30 ec`)
//! beside ~0.1 MiB of code, and the driver's host memory grows by about that much for each pipeline made from an entry.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::hash::{DefaultHasher, Hasher};
use std::io;
use std::os::fd::FromRawFd;
use std::os::unix::fs::FileExt;

/// Size of the dictionary in driver 620.85.02.
pub(super) const DICT: usize = 2 << 20;
const DICT_MAGIC: [u8; 4] = [0x37, 0xa4, 0x30, 0xec];
const PAGE: usize = 4096;

/// This process's host memory in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Reading {
    /// glibc bytes in use (arena chunks and mapped chunks).
    pub malloc: u64,
    /// `RssAnon + VmSwap`: a page in swap is still held.
    pub anon: u64,
}

pub(super) fn reading() -> Reading {
    // SAFETY: a plain query of the process's malloc state.
    let m = unsafe { libc::mallinfo2() };
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kib = |key: &str| -> u64 {
        status.lines().find_map(|l| l.strip_prefix(key)).and_then(|l| l.split_whitespace().next()?.parse().ok()).unwrap_or(0)
    };
    Reading { malloc: (m.uordblks + m.hblkhd) as u64, anon: (kib("RssAnon:") + kib("VmSwap:")) << 10 }
}

/// The private writable mappings with no name of at least `min` bytes.
fn anonymous(min: usize) -> io::Result<Vec<(usize, usize)>> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    Ok(maps
        .lines()
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let (range, perms) = (f.next()?, f.next()?);
            // offset, device, inode, then a name when it has one
            if !perms.starts_with("rw-p") || f.nth(3).is_some() {
                return None;
            }
            let (lo, hi) = range.split_once('-')?;
            let (lo, hi) = (usize::from_str_radix(lo, 16).ok()?, usize::from_str_radix(hi, 16).ok()?);
            (hi - lo >= min).then_some((lo, hi))
        })
        .collect())
}

/// Addresses of the whole dictionaries in this process's anonymous memory: the largest group with equal bytes.
pub(super) fn dictionaries() -> io::Result<Vec<usize>> {
    let mem = File::open("/proc/self/mem")?;
    // The heads first, read a page at a time: no buffer of dictionary size is alive that could be found itself.
    let mut heads = Vec::new();
    let mut bytes = [0u8; PAGE];
    for (lo, hi) in anonymous(DICT)? {
        for page in (lo..hi).step_by(PAGE) {
            if mem.read_exact_at(&mut bytes, page as u64).is_err() {
                continue;
            }
            for at in (0..PAGE).step_by(8) {
                if bytes[at..at + 4] == DICT_MAGIC && page + at + DICT <= hi {
                    heads.push(page + at);
                }
            }
        }
    }
    let mut groups: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut whole = vec![0u8; DICT];
    for at in heads {
        if mem.read_exact_at(&mut whole, at as u64).is_ok() {
            let mut h = DefaultHasher::new();
            h.write(&whole);
            groups.entry(h.finish()).or_default().push(at);
        }
    }
    Ok(groups.into_values().max_by_key(Vec::len).unwrap_or_default())
}

/// Puts the whole pages of each block at `blocks` (`len` equal bytes each, the same offset in their page) on one memfd,
/// mapped copy-on-write: the bytes stay, a write still changes one block only. Answers the bytes that now share pages.
///
/// # Safety
/// Every block is live `malloc` memory that nobody frees or writes during the call.
pub(super) unsafe fn share_pages(blocks: &[usize], len: usize) -> io::Result<usize> {
    let Some(&first) = blocks.first() else { return Ok(0) };
    let whole = |at: usize| (at.next_multiple_of(PAGE), (at + len) / PAGE * PAGE);
    let (lo, hi) = whole(first);
    if hi <= lo {
        return Ok(0);
    }
    let span = hi - lo;
    // SAFETY: a new descriptor from a constant name, owned by the `File`.
    let fd = unsafe { libc::memfd_create(c"g32-dictionary".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was just made and nothing else owns it.
    let file = unsafe { File::from_raw_fd(fd) };
    // SAFETY: the caller says the block is live and not written.
    let bytes = unsafe { std::slice::from_raw_parts(lo as *const u8, span) };
    file.write_all_at(bytes, 0)?;
    let mut shared = 0;
    for &at in blocks {
        let (block_lo, block_hi) = whole(at);
        if at % PAGE != first % PAGE || block_hi - block_lo != span {
            continue;
        }
        // SAFETY: the range lies inside a live block nobody writes, and the new mapping holds the same bytes.
        let same = unsafe { std::slice::from_raw_parts(block_lo as *const u8, span) == std::slice::from_raw_parts(lo as *const u8, span) };
        if !same {
            continue;
        }
        // SAFETY: as above; `MAP_FIXED` replaces only whole pages of this block.
        let got = unsafe {
            libc::mmap(block_lo as *mut c_void, span, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_FIXED, fd, 0)
        };
        if got == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        shared += span;
    }
    Ok(shared)
}

#[cfg(test)]
mod g32_cpu {
    use super::*;

    fn block(change: bool) -> usize {
        // SAFETY: a fresh block of `DICT` bytes, filled whole before use.
        unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            assert_eq!(libc::posix_memalign(&mut p, PAGE, DICT), 0);
            let p = p.cast::<u8>();
            assert!(!p.is_null());
            for i in 0..DICT {
                p.add(i).write(((i * 31) >> 3) as u8);
            }
            std::ptr::copy_nonoverlapping(DICT_MAGIC.as_ptr(), p, 4);
            if change {
                p.add(DICT / 2).write(p.add(DICT / 2).read() ^ 1);
            }
            p as usize
        }
    }

    /// Equal copies are found and end on one set of pages, a different one is left alone, a write stays private, and
    /// `free` takes the blocks as before.
    #[test]
    fn equal_dictionaries_are_found_and_share_their_pages() {
        let same = [block(false), block(false), block(false)];
        let odd = block(true);
        let mut found = dictionaries().unwrap();
        found.sort_unstable();
        let mut want = same;
        want.sort_unstable();
        assert_eq!(found, want);
        // SAFETY: this test owns the blocks and is their only user.
        let shared = unsafe { share_pages(&[same[0], same[1], same[2], odd], DICT) }.unwrap();
        assert_eq!(shared % 3, 0, "shared={shared} mods={:?}", same.map(|a| a % PAGE));
        assert!(shared / 3 >= DICT - 2 * PAGE && shared / 3 <= DICT, "{shared}");
        // SAFETY: live blocks of this test, `DICT` bytes each.
        unsafe {
            let bytes = |a: usize| std::slice::from_raw_parts(a as *const u8, DICT);
            assert!(bytes(same[0]) == bytes(same[1]) && bytes(same[0]) == bytes(same[2]));
            let middle = (same[1] + DICT / 2) as *mut u8;
            let old = middle.read();
            middle.write(!old);
            assert_eq!(((same[0] + DICT / 2) as *const u8).read(), old, "a write is the block's own");
            for a in same.into_iter().chain([odd]) {
                libc::free(a as *mut c_void);
            }
        }
    }
}
