//! `VICTORY_EI_FLUSH_FAST=1` (default off, runtime, no warm): cuts redundant work on the
//! `ExecuteIndirect` / root-flush critical path:
//!
//! 1. **Single-lock `stamp_trace` handoff**: `flush_slow` passes its already-collected
//!    `(addrs, table_mask, offset, recording)` snapshot straight into `stamp_trace::after_flush_with`,
//!    skipping the second `with_list(id, ...)` shard lock and second `collect_roots_masked` scan.
//! 2. **Zero-alloc `trace_pending::remember_fast`**: uses a single `entry()` lookup and updates
//!    occupied slice entries directly from `&[Sample]` without `new.to_vec()` (`mi_page_malloc_zero`).
//! 3. **Non-byte placed-view memo in `trace_memo`**: caches existing placed image views (whose
//!    shape and byte-lessness never change) after one descriptor-table lookup even when
//!    `VICTORY_TRACE_ONCE` is off.
//! 4. **Single `LAST_LIST` borrow** in `write_and_record_same_last` and **colocated counter span
//!    reuse** in `record_call::execute_indirect` when the count word sits inside the verified
//!    `[address, address + needed)` argument span.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

static ON: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
pub(crate) static TEST_FORCE: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init() -> bool {
    let on = std::env::var("VICTORY_EI_FLUSH_FAST")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_EI_FLUSH_FAST=1` is active (default off).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Already-collected root state from `flush_slow` handed straight to `stamp_trace`.
#[derive(Clone, Copy)]
pub(super) struct FlushSnapshot<'a> {
    pub(super) roots: &'a [(u32, u64)],
    pub(super) mask: u64,
    pub(super) offset: u32,
    pub(super) recording: u64,
}

/// If `counter` lies entirely inside the already-verified contiguous device span
/// `[address, address + needed)` for `args`, returns its derived `(buffer, offset, room)`
/// without calling `device_span_for` a second time.
#[inline]
pub(crate) fn reuse_count_span(
    address: u64,
    needed: u64,
    args: (u64, u64, u64),
    counter: u64,
) -> Option<(u64, u64, u64)> {
    let delta = counter.checked_sub(address)?;
    if delta.checked_add(4)? <= needed && args.2 >= delta + 4 {
        let off = args.1.checked_add(delta)?;
        if off % 4 == 0 {
            return Some((args.0, off, args.2 - delta));
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn force_for_test(on: Option<bool>) {
    TEST_FORCE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Relaxed,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_count_span_accepts_only_aligned_interior_counters() {
        let args = (77u64, 0x1000u64, 64u64);
        let addr = 0x5000_0000u64;
        // Inside [addr, addr + 20) and 4-byte aligned.
        assert_eq!(reuse_count_span(addr, 20, args, addr), Some((77, 0x1000, 64)));
        assert_eq!(reuse_count_span(addr, 20, args, addr + 16), Some((77, 0x1010, 48)));
        // Past `needed` (even if `args.2` is larger): must fall back to full lookup.
        assert_eq!(reuse_count_span(addr, 20, args, addr + 17), None);
        assert_eq!(reuse_count_span(addr, 20, args, addr + 20), None);
        // Before `address`: rejected.
        assert_eq!(reuse_count_span(addr, 20, args, addr - 4), None);
        // Unaligned offset: rejected.
        assert_eq!(reuse_count_span(addr, 20, args, addr + 2), None);
    }

    #[test]
    fn test_force_toggles_enabled() {
        let _serial = crate::test_serial::lock();
        force_for_test(Some(true));
        assert!(enabled());
        force_for_test(Some(false));
        assert!(!enabled());
        force_for_test(None);
    }

    /// `CARGO_BUILD_JOBS=2 scripts/shell cargo nextest run -j 2 -p victory-gpu --lib --release --run-ignored only bench_ei_flush_fast --no-capture`
    #[test]
    #[ignore = "timing: compares ns/call with VICTORY_EI_FLUSH_FAST off vs on"]
    fn bench_ei_flush_fast() {
        use super::super::stamp_trace::trace_pending::{PENDING, Sample, Samples, remember, remember_fast, take};
        use super::super::trace_memo;
        let _serial = crate::test_serial::lock();

        // 1. trace_pending occupied-slice update (zero-alloc vs to_vec).
        let samples: Vec<Sample> = (0..12u64)
            .map(|i| Sample { at: i * 32, host: 0x1000_0000 + i * 0x100, len: 480, stamped: 0x2000, record: [0; 3], root: false })
            .collect();
        let iters = 200_000u64;
        for (label, fast) in [("trace_pending.remember (old)", false), ("trace_pending.remember_fast (new)", true)] {
            PENDING.lock().clear();
            let key = (42u32, 7u64);
            remember(key, &samples);
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                if fast {
                    remember_fast(key, &samples);
                } else {
                    remember(key, &samples);
                }
            }
            let ns = t0.elapsed().as_nanos() as u64 / iters;
            let _ = take(&PENDING, &[key]);
            println!("{label:38}: {ns:5} ns/call");
        }
        // Verify equivalence on mixed vacant/occupied/overflow keys.
        let mut a = Samples::default();
        let mut b = Samples::default();
        for (k, s) in [((1, 1), &samples[..3]), ((1, 1), &samples[1..5]), ((2, 1), &samples[..])] {
            super::super::stamp_trace::trace_pending::add(&mut a, k, s.to_vec(), false);
            super::super::stamp_trace::trace_pending::add_slice(&mut b, k, s, false);
        }
        for k in [(1, 1), (2, 1)] {
            let va: Vec<_> = a[&k].iter().map(|s| (s.at, s.host, s.stamped, s.root)).collect();
            let vb: Vec<_> = b[&k].iter().map(|s| (s.at, s.host, s.stamped, s.root)).collect();
            assert_eq!(va, vb);
        }

        // 2. trace_memo::resolve on an unresolvable/placed record path.
        let buf = crate::resource::test_buffer(4096);
        let mut slot = [0u64; 5];
        let at = (slot.as_mut_ptr() as u64 + 31) & !31;
        let at = if at + 32 <= slot.as_ptr() as u64 + 40 { at } else { slot.as_ptr() as u64 };
        // Texture/placed non-byte view: use a Shader view and a constant view to verify resolve path.
        crate::descriptor::test_record(at, crate::descriptor::View::Shader(buf as usize, None));
        let rec = unsafe { (at as *const [u32; 3]).read_unaligned() };
        for (label, fast) in [("trace_memo.resolve (old)", false), ("trace_memo.resolve (new)", true)] {
            force_for_test(Some(fast));
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                std::hint::black_box(trace_memo::resolve(rec));
            }
            let ns = t0.elapsed().as_nanos() as u64 / iters;
            println!("{label:38}: {ns:5} ns/call");
        }
        force_for_test(None);
        crate::descriptor::forget(buf as usize);

        // 3. reuse_count_span vs full lookup comparison on valid colocated counter.
        let args = (77u64, 0x1000u64, 64u64);
        let addr = 0x5000_0000u64;
        let t0 = std::time::Instant::now();
        for _ in 0..iters * 10 {
            std::hint::black_box(reuse_count_span(addr, 20, args, addr + 16));
        }
        let ns = t0.elapsed().as_nanos() as u64 / (iters * 10);
        println!("{:38}: {ns:5} ns/call", "reuse_count_span (fast path)");
    }
}
