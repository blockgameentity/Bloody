//! Optional glibc `M_TOP_PAD` override (`VICTORY_ARENA_TOP_PAD_MIB`, default off).
//!
//! **Why (`blood-v4-main/mmap-census-1-1.txt`).** `arena::limit_arenas` caps glibc at 4 arenas
//! and sets `M_MMAP_THRESHOLD` / `M_TRIM_THRESHOLD` to 64 KiB, leaving `M_TOP_PAD` at glibc's
//! 128 KiB default. In glibc 2.44's `grow_heap`, steady small-object growth inside a 64 MiB
//! non-main arena (`libnvidia-glcore` creating `VkImage` / `VkImageView` structs on `tex-make-0`,
//! `tex-make-1`, and `vk-record-3`) keeps a constant `top_pad` cushion and calls
//! `mprotect(addr, 0x1000, PROT_READ | PROT_WRITE)` on every 4 KiB page (~256 `mprotect`s per MiB,
//! ~15,400 per 60 MiB heap). In `blood-v4-main`, those `mprotect(0x78c3..., 0x1000, 0x3)` calls
//! accounted for 65.8 ms of lock waits across 10 episodes (`tex-make-1` 31.0 ms, `tex-make-0`
//! 30.7 ms, `vk-record-3` 4.1 ms — 17% of all 386 ms lock-waiter time in `mmap-census-1-1.txt`).
//!
//! Setting `M_TOP_PAD` to 64 MiB (glibc x86_64's `HEAP_MAX_SIZE`) lets each non-main arena heap
//! transition to `PROT_READ | PROT_WRITE` in a single `mprotect` call instead of ~15,400 4 KiB
//! calls (measured on glibc 2.44, 2 threads x 75 MiB: `38,554 -> 4` `mprotect(RW)` syscalls,
//! `AnonHugePages` `0 -> 161,792 kB`; live PSS `+4.7 MiB`, post-`free` + `malloc_trim(0)` PSS
//! `+30.5 MiB` across 2 chained heaps because `top` retains up to the tail of the chained heap).
//!
//! Default is OFF (unset, empty, `0`, or invalid leaves glibc's default untouched). Valid values
//! clamp to `1..=64` MiB.

/// Minimum and maximum `VICTORY_ARENA_TOP_PAD_MIB` (64 MiB = glibc x86_64 `HEAP_MAX_SIZE`).
const RANGE: std::ops::RangeInclusive<i32> = 1..=64;

/// `M_TOP_PAD` for glibc `mallopt` (verified on glibc 2.44: `<malloc.h>` defines `M_TOP_PAD = -2`).
#[cfg(target_env = "gnu")]
const M_TOP_PAD: std::ffi::c_int = -2;

/// Parses `VICTORY_ARENA_TOP_PAD_MIB`.
///
/// - unset, empty, `0`, negative, or unparsable: `None` (default-off; glibc's default stays).
/// - positive integer: clamped into `1..=64` MiB.
pub fn parse(value: Option<&str>) -> Option<i32> {
    let value = value?.trim();
    if value.is_empty() {
        return None;
    }
    let Ok(wanted) = value.parse::<i64>() else {
        tracing::warn!(
            value,
            "VICTORY_ARENA_TOP_PAD_MIB: not a number; glibc M_TOP_PAD is left alone"
        );
        return None;
    };
    if wanted <= 0 {
        return None;
    }
    let clamped = wanted.clamp(i64::from(*RANGE.start()), i64::from(*RANGE.end())) as i32;
    if i64::from(clamped) != wanted {
        tracing::warn!(
            value,
            clamped,
            "VICTORY_ARENA_TOP_PAD_MIB: out of range; clamped into 1..=64 MiB"
        );
    }
    Some(clamped)
}

/// Applies `M_TOP_PAD = mib << 20` on glibc targets. Returns `Some(mib)` when applied.
pub fn apply(mib: i32) -> Option<i32> {
    let mib = mib.clamp(*RANGE.start(), *RANGE.end());
    #[cfg(target_env = "gnu")]
    {
        let bytes = (mib as std::ffi::c_int) << 20;
        // SAFETY: `mallopt` takes two integers; `mib` is clamped to 1..=64 so `bytes` fits in `c_int`.
        let ok = unsafe { libc::mallopt(M_TOP_PAD, bytes) };
        if ok == 0 {
            tracing::warn!(
                mib,
                "VICTORY_ARENA_TOP_PAD_MIB: this host's malloc refused M_TOP_PAD; unchanged"
            );
            return None;
        }
        tracing::info!(
            mib,
            bytes,
            "VICTORY_ARENA_TOP_PAD_MIB: glibc M_TOP_PAD set to {mib} MiB (cuts 4 KiB grow_heap mprotect storms)"
        );
        Some(mib)
    }
    #[cfg(not(target_env = "gnu"))]
    {
        tracing::info!(
            mib,
            "VICTORY_ARENA_TOP_PAD_MIB: this target has no glibc M_TOP_PAD; nothing to set"
        );
        Some(mib)
    }
}

/// Reads `VICTORY_ARENA_TOP_PAD_MIB` from the environment and applies it when set.
pub fn apply_from_env() -> Option<i32> {
    let raw = std::env::var("VICTORY_ARENA_TOP_PAD_MIB").ok();
    parse(raw.as_deref()).and_then(apply)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_is_off_by_default_and_clamps_positive_mib() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("   ")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("-4")), None);
        assert_eq!(parse(Some("garbage")), None);
        assert_eq!(parse(Some("1")), Some(1));
        assert_eq!(parse(Some(" 64 ")), Some(64));
        assert_eq!(parse(Some("128")), Some(64));
        assert_eq!(parse(Some("99999999999999999999")), None);
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn enclosing_vma_len(addr: usize) -> Option<usize> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        for line in maps.lines() {
            let range = line.split_whitespace().next()?;
            let (s, e) = range.split_once('-')?;
            let start = usize::from_str_radix(s, 16).ok()?;
            let end = usize::from_str_radix(e, 16).ok()?;
            if start <= addr && addr < end {
                return Some(end - start);
            }
        }
        None
    }

    /// Re-execs this test in a clean child process so glibc `M_TOP_PAD` takes effect before any
    /// worker thread gets an arena, then verifies that two concurrent threads' non-main arena
    /// `rw-p` VMAs span the full ~64 MiB heap (avoiding 4 KiB-per-page `grow_heap` `mprotect`s)
    /// when `VICTORY_ARENA_TOP_PAD_MIB=64` is set, vs `< 4 MiB` with the switch off.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn top_pad_64_commits_full_non_main_arena_in_one_step() {
        use std::sync::{Arc, Barrier};

        const CHILD_ENV: &str = "VICTORY_TOP_PAD_TEST_CHILD";
        match std::env::var(CHILD_ENV).ok().as_deref() {
            None => {
                let exe = std::env::current_exe().unwrap();
                for mode in ["off", "on"] {
                    let out = std::process::Command::new(&exe)
                        .args([
                            "arena::top_pad::tests::top_pad_64_commits_full_non_main_arena_in_one_step",
                            "--exact",
                            "--nocapture",
                        ])
                        .env(CHILD_ENV, mode)
                        .output()
                        .unwrap();
                    assert!(
                        out.status.success(),
                        "mode={mode}\n{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
            }
            Some(mode) => {
                if mode == "on" {
                    assert_eq!(apply(64), Some(64));
                }
                // Force concurrent allocation across 4 threads so at least one lands in a fresh
                // non-main arena `heap_info` (not `main_arena` / `[heap]`).
                let barrier = Arc::new(Barrier::new(4));
                let handles: Vec<_> = (0..4)
                    .map(|_| {
                        let b = Arc::clone(&barrier);
                        std::thread::spawn(move || {
                            b.wait();
                            // SAFETY: allocating and freeing our own 16 KiB block via glibc malloc.
                            unsafe {
                                let p = libc::malloc(16 * 1024);
                                assert!(!p.is_null());
                                std::ptr::write_bytes(p.cast::<u8>(), 0xAB, 16 * 1024);
                                let vma_len = enclosing_vma_len(p as usize).expect("enclosing VMA");
                                b.wait();
                                libc::free(p);
                                vma_len
                            }
                        })
                    })
                    .collect();
                let lens: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();
                let max_len = lens.into_iter().max().unwrap();
                if mode == "on" {
                    assert!(
                        max_len >= 60 * 1024 * 1024,
                        "expected ~64 MiB rw-p arena VMA with M_TOP_PAD=64 MiB, got {max_len} bytes"
                    );
                } else {
                    assert!(
                        max_len < 16 * 1024 * 1024,
                        "expected small initial rw-p arena VMA with default M_TOP_PAD, got {max_len} bytes"
                    );
                }
            }
        }
    }
}
