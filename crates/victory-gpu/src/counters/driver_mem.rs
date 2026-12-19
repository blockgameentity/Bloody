//! What the driver's `malloc` holds right now, for the cases a one-second sample is too coarse.
//!
//! `other.anon` is the NVIDIA driver's glibc chunks (`smaps.t<N>.malloc.hblkhd`, see
//! `docs/status/driver-host-mem-2026-12-19.md`), and the driver is the only thing here that calls glibc
//! `malloc` for megabytes (our heap is mimalloc). Reading glibc's totals around one driver call
//! therefore says what that call kept or gave back, give or take the other threads' small
//! allocations: [`Around`] does it for `VICTORY_GPL_PART_KEEP`'s destroys, aggregated in
//! `pipelines.parts.evict_*`.

/// glibc's bytes in use: arena chunks plus individually mapped chunks (`uordblks + hblkhd`); 0 off glibc.
pub(crate) fn malloc_in_use() -> u64 {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: plain query of the process's malloc state.
        let m = unsafe { libc::mallinfo2() };
        return (m.uordblks as u64).saturating_add(m.hblkhd as u64);
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    0
}

/// A reading to compare with a later one.
pub(crate) struct Around(u64);

impl Around {
    pub(crate) fn begin() -> Around {
        Around(malloc_in_use())
    }

    /// `(freed, grew)` in bytes since [`begin`](Around::begin): one of them is 0.
    pub(crate) fn end(self) -> (u64, u64) {
        delta(self.0, malloc_in_use())
    }
}

/// `(freed, grew)` between two readings.
pub(crate) fn delta(before: u64, after: u64) -> (u64, u64) {
    (before.saturating_sub(after), after.saturating_sub(before))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fall_is_freed_and_a_rise_is_grown_and_never_both() {
        assert_eq!(delta(10, 4), (6, 0));
        assert_eq!(delta(4, 10), (0, 6));
        assert_eq!(delta(7, 7), (0, 0));
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn a_big_malloc_is_seen_by_the_reading_and_its_free_is_given_back() {
        let _serial = crate::test_serial::lock();
        // Above glibc's mmap threshold ceiling (32 MiB), so it is a mapped chunk, not arena memory.
        let n = 64usize << 20;
        let before = Around::begin();
        // SAFETY: a plain malloc/free pair of the same pointer.
        let p = std::hint::black_box(unsafe { libc::malloc(n) });
        assert!(!p.is_null());
        let (_, grew) = before.end();
        assert!(grew >= n as u64 / 2, "grew {grew}");
        let again = Around::begin();
        // SAFETY: `p` came from `libc::malloc` above.
        unsafe { libc::free(std::hint::black_box(p)) };
        let (freed, _) = again.end();
        assert!(freed >= n as u64 / 2, "freed {freed}");
    }
}
