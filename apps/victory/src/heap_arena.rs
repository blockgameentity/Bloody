//! Puts mimalloc (our Rust heap) below the direct sparse window's ceiling.
//!
//! `XMemAlloc` and other HLE allocations the title (and so its GPU work) reads come from the Rust
//! heap, and mimalloc reserves its own arenas at 2 TiB (`0x200_0000_0000`), outside the direct-mode
//! window `[0, 512 GiB)`: a shader reaches nothing there (`sparse.outside`, 14 imports in `spcov2`,
//! all `[anon:mimalloc]`). With a window (`VICTORY_TITLE_HEAP_BELOW_GIB` / `VICTORY_SPARSE_DIRECT`)
//! an arena of `VICTORY_HEAP_ARENA_GIB` (default 32, `0` = off) is reserved just below the ceiling
//! and handed to mimalloc *before the first Rust allocation* (a `.init_array` constructor, so no
//! allocation of ours has already made an arena at 2 TiB), and mimalloc's own arena reservation is
//! switched off. If the arena fills, mimalloc still falls back to the OS (2 TiB), which the
//! `sparse.outside` counter would show.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::ffi::{CStr, c_int, c_long, c_void};

/// Highest address the heap arena may end at, in GiB, when asked for: the env semantics of
/// `vm_range::limit`, from already-read values (no allocation: this runs before the heap exists).
pub fn plan(below_gib: Option<&str>, direct: Option<&str>, arena_gib: Option<&str>) -> Option<(usize, usize)> {
    let ceiling = match below_gib.and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => (n > 4).then_some(n << 30)?,
        None if direct.is_some_and(|v| !v.is_empty() && v != "0") => 512 << 30,
        None => return None,
    };
    let len = arena_gib.and_then(|v| v.parse::<usize>().ok()).unwrap_or(32) << 30;
    (len > 0 && len < ceiling).then_some((ceiling, len))
}

/// `mi_option_arena_reserve` in mimalloc v3's `mi_option_e` (not exported by `libmimalloc-sys`).
const MI_OPTION_ARENA_RESERVE: libmimalloc_sys::mi_option_t = 23;

fn env(name: &CStr) -> Option<&'static str> {
    // SAFETY: a NUL-terminated name; the process environment is not changed this early.
    let p = unsafe { libc::getenv(name.as_ptr()) };
    // SAFETY: getenv answers a NUL-terminated string that lives as long as the environment.
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_str().ok()).flatten()
}

/// Reserves `len` bytes (`PROT_NONE`, `NORESERVE`) ending at or below `ceiling`, 256 MiB aligned,
/// by trying fixed addresses downwards; allocation-free. Returns the start.
pub fn reserve(ceiling: usize, len: usize) -> Option<usize> {
    const ALIGN: usize = 256 << 20;
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
    let mut at = (ceiling - len) & !(ALIGN - 1);
    for _ in 0..64 {
        if at < 1 << 32 {
            return None;
        }
        // SAFETY: an anonymous reservation at a free address; the flag refuses to replace anything.
        let p = unsafe { libc::mmap(at as *mut c_void, len, libc::PROT_NONE, flags, -1, 0) };
        if p as usize == at {
            return Some(at);
        }
        if p != libc::MAP_FAILED {
            // A kernel without MAP_FIXED_NOREPLACE treats it as a hint.
            // SAFETY: the mapping just made.
            unsafe { libc::munmap(p, len) };
        }
        at = at.checked_sub(1 << 30)?;
    }
    None
}

/// Reserves the arena and registers it with mimalloc. Returns `(start, len)` when one is in use.
pub fn install() -> Option<(usize, usize)> {
    STATUS.store(1, Relaxed);
    let (ceiling, len) = plan(
        env(c"VICTORY_TITLE_HEAP_BELOW_GIB"),
        env(c"VICTORY_SPARSE_DIRECT"),
        env(c"VICTORY_HEAP_ARENA_GIB"),
    )?;
    STATUS.store(2, Relaxed);
    let start = reserve(ceiling, len)?;
    STATUS.store(3, Relaxed);
    // SAFETY: mimalloc option setters allocate nothing.
    unsafe { libmimalloc_sys::mi_option_set(MI_OPTION_ARENA_RESERVE, 0 as c_long) };
    // mimalloc v3 refuses an arena over 16 GiB, so the reservation is handed over in 8 GiB chunks.
    const CHUNK: usize = 8 << 30;
    let mut done = 0;
    while done < len {
        let n = CHUNK.min(len - done);
        // SAFETY: an owned, 256 MiB-aligned, PROT_NONE range nothing else maps;
        // `is_committed = false` makes mimalloc commit (mprotect) what it uses.
        let ok = unsafe {
            let mut id: libmimalloc_sys::mi_arena_id_t = std::mem::zeroed();
            libmimalloc_sys::mi_manage_os_memory_ex((start + done) as *const _, n, false, false, false, -1, false, &mut id)
        };
        if !ok {
            break;
        }
        done += n;
    }
    if done < len {
        // SAFETY: the part of the reservation given to nobody.
        unsafe { libc::munmap((start + done) as *mut _, len - done) };
    }
    if done == 0 {
        return None;
    }
    let len = done;
    START.store(start, Relaxed);
    LEN.store(len, Relaxed);
    STATUS.store(4, Relaxed);
    Some((start, len))
}

static STATUS: AtomicUsize = AtomicUsize::new(0);
static START: AtomicUsize = AtomicUsize::new(0);
static LEN: AtomicUsize = AtomicUsize::new(0);

/// How far the constructor got: 0 never ran, 1 no plan (env unset), 2 no address range, 3 mimalloc refused, 4 installed.
pub fn status() -> (usize, usize, usize) {
    (STATUS.load(Relaxed), START.load(Relaxed), LEN.load(Relaxed))
}

extern "C" fn early() {
    let _ = install();
}

/// Runs before `main` and before Rust's runtime allocates anything.
#[used]
#[unsafe(link_section = ".init_array.00101")]
static EARLY: extern "C" fn() = early;

/// Whether the constructor made the arena (the log line in `main`): the arena is at the
/// ceiling-most free gap, so ask the maps instead of keeping a static.
pub fn in_use() -> Option<usize> {
    let ceiling = plan(env(c"VICTORY_TITLE_HEAP_BELOW_GIB"), env(c"VICTORY_SPARSE_DIRECT"), env(c"VICTORY_HEAP_ARENA_GIB"))?.0;
    let probe = vec![0u8; 1 << 20];
    let at = probe.as_ptr() as usize;
    (at < ceiling).then_some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_follows_the_title_heap_limit_rules() {
        assert_eq!(plan(None, None, None), None);
        assert_eq!(plan(Some("512"), None, None), Some((512 << 30, 32 << 30)));
        assert_eq!(plan(None, Some("1"), Some("8")), Some((512 << 30, 8 << 30)));
        assert_eq!(plan(None, Some("0"), None), None);
        assert_eq!(plan(Some("4"), None, None), None);
        assert_eq!(plan(Some("512"), None, Some("0")), None);
        assert_eq!(plan(Some("16"), None, Some("32")), None);
    }

    #[test]
    fn reserve_lands_below_the_ceiling_aligned_and_skips_taken_addresses() {
        let (ceiling, len) = (512usize << 30, 1usize << 30);
        let a = reserve(ceiling, len).expect("a gap");
        assert!(a + len <= ceiling && a % (256 << 20) == 0 && a >= 1 << 32);
        let b = reserve(ceiling, len).expect("the next gap down");
        assert!(b + len <= a, "{b:#x} vs {a:#x}");
        // SAFETY: the mappings just made.
        unsafe {
            libc::munmap(a as *mut _, len);
            libc::munmap(b as *mut _, len);
        }
    }

    /// The constructor ran before the test's own allocations when the env asks for it: nextest
    /// runs this with the variables set by the harness below (re-exec of the test binary).
    #[test]
    fn rust_allocations_land_inside_the_window_with_the_arena_on() {
        if std::env::var_os("HEAP_ARENA_CHILD").is_none() {
            let exe = std::env::current_exe().unwrap();
            let out = std::process::Command::new(exe)
                .args(["heap_arena::tests::rust_allocations_land_inside_the_window_with_the_arena_on", "--exact", "--nocapture"])
                .env("HEAP_ARENA_CHILD", "1")
                .env("VICTORY_TITLE_HEAP_BELOW_GIB", "512")
                .env("VICTORY_HEAP_ARENA_GIB", "2")
                .output()
                .unwrap();
            assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            return;
        }
        let blocks: Vec<Vec<u8>> = (0..8).map(|_| vec![1u8; 48 << 20]).collect();
        for b in &blocks {
            let at = b.as_ptr() as usize;
            assert!(at + b.len() <= 512 << 30, "{at:#x} is past the window");
        }
        let small = Box::new(7u64);
        assert!((&*small as *const u64 as usize) < 512 << 30);
    }
}
