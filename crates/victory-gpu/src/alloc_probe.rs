//! Heap allocations per call site, for the per-draw path (`alloc-probe`).
//!
//! With the feature off every item here is a no-op that compiles away. With it
//! on, the binary's global allocator wraps its own in [`Counting`], each
//! thread counts what it allocates, and a [`probe!`] scope credits the
//! allocations and bytes its thread made between entering and leaving to the
//! scope's [`Site`]. A background thread logs the running totals every 5 s
//! (`alloc-probe ...`), so a steady-state window is the difference of two
//! lines divided by the difference in `submit` calls (one per frame).
//!
//! Scopes nest: an outer site's numbers include the inner one's.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// A place whose allocations are counted.
#[cfg_attr(not(feature = "alloc-probe"), allow(dead_code))]
pub struct Site {
    name: &'static str,
    calls: AtomicU64,
    allocs: AtomicU64,
    bytes: AtomicU64,
    listed: AtomicBool,
}

impl Site {
    pub const fn new(name: &'static str) -> Self {
        Site {
            name,
            calls: AtomicU64::new(0),
            allocs: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            listed: AtomicBool::new(false),
        }
    }
}

/// Counts the allocations of the scope it lives in, under `$name`.
#[macro_export]
macro_rules! probe {
    ($name:literal) => {
        let _probe = {
            static SITE: $crate::alloc_probe::Site = $crate::alloc_probe::Site::new($name);
            $crate::alloc_probe::scope(&SITE)
        };
    };
}

#[cfg(not(feature = "alloc-probe"))]
mod imp {
    use super::Site;

    pub struct Scope;

    #[inline(always)]
    pub fn scope(_: &'static Site) -> Scope {
        Scope
    }
}

#[cfg(feature = "alloc-probe")]
mod imp {
    use super::*;
    use parking_lot::Mutex;
    use std::alloc::{GlobalAlloc, Layout};
    use std::cell::Cell;

    thread_local! {
        // `const` and no destructor: safe to touch from inside the allocator.
        static MINE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }
    static ALLOCS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    static SITES: Mutex<Vec<&'static Site>> = Mutex::new(Vec::new());

    fn note(size: usize) {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size as u64, Relaxed);
        let _ = MINE.try_with(|m| {
            let (n, b) = m.get();
            m.set((n + 1, b + size as u64));
        });
    }

    /// The program's allocator, counting.
    pub struct Counting<A>(pub A);

    // SAFETY: every call is forwarded to the wrapped allocator unchanged.
    unsafe impl<A: GlobalAlloc> GlobalAlloc for Counting<A> {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            note(l.size());
            // SAFETY: the caller's contract, passed on.
            unsafe { self.0.alloc(l) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            note(l.size());
            // SAFETY: the caller's contract, passed on.
            unsafe { self.0.alloc_zeroed(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            // SAFETY: the caller's contract, passed on.
            unsafe { self.0.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            note(n);
            // SAFETY: the caller's contract, passed on.
            unsafe { self.0.realloc(p, l, n) }
        }
    }

    pub struct Scope {
        site: &'static Site,
        start: (u64, u64),
    }

    pub fn scope(site: &'static Site) -> Scope {
        if !site.listed.swap(true, Relaxed) {
            let mut sites = SITES.lock();
            if sites.is_empty() {
                let _ = std::thread::Builder::new().name("alloc-probe".into()).spawn(report_loop);
            }
            sites.push(site);
        }
        Scope { site, start: MINE.try_with(Cell::get).unwrap_or_default() }
    }

    impl Drop for Scope {
        fn drop(&mut self) {
            let (n, b) = MINE.try_with(Cell::get).unwrap_or_default();
            self.site.calls.fetch_add(1, Relaxed);
            self.site.allocs.fetch_add(n - self.start.0, Relaxed);
            self.site.bytes.fetch_add(b - self.start.1, Relaxed);
        }
    }

    fn report_loop() {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(5));
            let mut line = format!("process allocs={} bytes={}", ALLOCS.load(Relaxed), BYTES.load(Relaxed));
            for s in SITES.lock().iter() {
                line += &format!(
                    " | {} calls={} allocs={} bytes={}",
                    s.name,
                    s.calls.load(Relaxed),
                    s.allocs.load(Relaxed),
                    s.bytes.load(Relaxed)
                );
            }
            tracing::info!("alloc-probe {line}");
        }
    }
}

pub use imp::*;
