//! Hot tables on 2 MiB pages (`VICTORY_HUGE_TABLES`, default on on Linux; `=0|off|false` disables; elsewhere nothing happens).
//!
//! A run holds ~15 GiB in 4 KiB pages, so a random look-up in one of our tables misses the TLB and often the page
//! table's own cache line too. `docs/status/huge-tables-2026-12-26.md` has the prices. Advice alone is not enough: the
//! machine rarely has a free 2 MiB block, and a table that was touched before the advice keeps its small pages. So a
//! thread of its own collapses the blocks (`MADV_COLLAPSE`, which compacts by itself). A block the kernel
//! refuses stays as it was: the contents and the addresses never change.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Bytes of a huge page.
pub const BLOCK: usize = 2 << 20;

/// 2 MiB blocks asked for, and those that are on a huge page now.
static ASKED: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
/// The last refusal's errno.
static ERRNO: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_HUGE_TABLES` (default on on Linux; `=0|off|false` disables).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(target_os = "linux")
            && !std::env::var("VICTORY_HUGE_TABLES").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// The whole blocks inside `[start, end)`, as addresses; empty when there is none.
pub fn blocks_inside(start: usize, end: usize) -> std::ops::Range<usize> {
    let first = start.next_multiple_of(BLOCK);
    let last = end / BLOCK * BLOCK;
    first..last.max(first)
}

/// Counters for the run's JSON file.
pub fn fields() -> Vec<(String, u64)> {
    vec![
        ("huge_tables.on".to_owned(), u64::from(enabled())),
        ("huge_tables.blocks_asked".to_owned(), ASKED.load(Relaxed)),
        ("huge_tables.blocks_made".to_owned(), MADE.load(Relaxed)),
        ("huge_tables.last_errno".to_owned(), ERRNO.load(Relaxed)),
    ]
}

/// Advises `blocks` and collapses them one by one; returns the blocks the kernel refused. Blocks the caller for up to some
/// milliseconds a block.
///
/// # Safety
/// `blocks` is block-aligned memory of this process that stays mapped during the call.
#[cfg(target_os = "linux")]
pub unsafe fn collapse(blocks: std::ops::Range<usize>) -> Vec<usize> {
    let blocks: Vec<usize> = blocks.step_by(BLOCK).collect();
    ASKED.fetch_add(blocks.len() as u64, Relaxed);
    // SAFETY: the caller's promise.
    unsafe { try_blocks(blocks) }
}

#[cfg(target_os = "linux")]
unsafe fn try_blocks(mut blocks: Vec<usize>) -> Vec<usize> {
    /// Not in every libc: `linux/mman.h`, Linux 6.1.
    const MADV_COLLAPSE: libc::c_int = 25;
    blocks.retain(|&at| {
        // SAFETY: mapped memory by the caller's promise; neither call changes its contents.
        let ok = unsafe {
            libc::madvise(at as *mut _, BLOCK, libc::MADV_HUGEPAGE);
            libc::madvise(at as *mut _, BLOCK, MADV_COLLAPSE) == 0
        };
        if ok {
            MADE.fetch_add(1, Relaxed);
        } else {
            ERRNO.store(std::io::Error::last_os_error().raw_os_error().unwrap_or(0) as u64, Relaxed);
        }
        !ok
    });
    blocks
}

/// The last refusal's errno (0: none yet).
pub fn last_errno() -> u64 {
    ERRNO.load(Relaxed)
}

/// Asks again for refused blocks, up to `rounds` times with a pause before each; returns those still refused.
///
/// # Safety
/// As [`collapse`].
#[cfg(target_os = "linux")]
pub unsafe fn retry(mut refused: Vec<usize>, rounds: u32, pause: std::time::Duration) -> Vec<usize> {
    for _ in 0..rounds {
        if refused.is_empty() {
            break;
        }
        std::thread::sleep(pause);
        // SAFETY: the caller's promise.
        refused = unsafe { try_blocks(refused) };
    }
    refused
}

/// Collapses the blocks inside `ranges` (`(name, start, end)`, memory that is never unmapped) on a thread of its own.
///
/// # Safety
/// Every range stays mapped for the life of the process.
#[cfg(target_os = "linux")]
pub unsafe fn collapse_later(ranges: Vec<(&'static str, usize, usize)>) {
    let work = move || {
        for (name, start, end) in ranges {
            let blocks = blocks_inside(start, end);
            let asked = blocks.len() / BLOCK;
            let began = std::time::Instant::now();
            // SAFETY: whole blocks inside a range the caller vouches for.
            let refused = unsafe { retry(collapse(blocks), 5, std::time::Duration::from_secs(3)) };
            let made = asked - refused.len();
            tracing::info!(name, asked, made, ms = began.elapsed().as_millis() as u64, "huge tables: 2 MiB blocks collapsed");
        }
    };
    if let Err(why) = std::thread::Builder::new().name("huge-tables".into()).spawn(work) {
        tracing::warn!(%why, "huge tables: the thread did not start; the tables keep small pages");
    }
}

/// `n` all-zero values in a mapping of their own, block-aligned and advised, never freed. `None` = the switch is
/// off, the array is under a block, or the host refused: the caller allocates as before.
///
/// # Safety
/// All-zero bytes must be a valid `T`, and `T` must not be zero-sized.
pub unsafe fn zeroed_static<T>(n: usize) -> Option<&'static [T]> {
    // SAFETY: the caller's promise.
    if enabled() { unsafe { map_zeroed(n) } } else { None }
}

#[cfg(target_os = "linux")]
unsafe fn map_zeroed<T>(n: usize) -> Option<&'static [T]> {
    let bytes = std::alloc::Layout::array::<T>(n).ok()?.size();
    if bytes < BLOCK || align_of::<T>() > BLOCK {
        return None;
    }
    // One block more than the array: the part before the first boundary is never touched and costs no memory.
    let len = bytes.checked_next_multiple_of(BLOCK)?;
    // SAFETY: a fresh anonymous mapping, zero-filled, kept for good; the array lies inside it, aligned.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            len + BLOCK,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return None;
        }
        let at = (p as usize).next_multiple_of(BLOCK);
        libc::madvise(at as *mut _, len, libc::MADV_HUGEPAGE);
        Some(std::slice::from_raw_parts(at as *const T, n))
    }
}

#[cfg(not(target_os = "linux"))]
unsafe fn map_zeroed<T>(_n: usize) -> Option<&'static [T]> {
    None
}

#[cfg(all(test, target_os = "linux"))]
#[path = "huge_tests.rs"]
mod tests;
