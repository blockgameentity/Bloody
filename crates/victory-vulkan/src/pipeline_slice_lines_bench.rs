//! ns per parameter slice, the whole write against `VICTORY_SLICE_LINES`.
//!
//! The ring's memory is write-combined and mapped by the driver, so it cannot be had without a device. Non-temporal stores to
//! ordinary memory go through the same write-combining buffers of the core and past its caches; that is the `wc-like` target.
//! What it does not show is the PCIe link behind the buffers. `cached` is the same code with ordinary stores.
//!
//! Both sides build the slice with `fill_slice` and end with a locked instruction, which waits for the buffers, as the
//! recorder's next lock does.

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use super::slice_lines::{self, LINE_BYTES, WORDS};
use super::*;

const N: usize = PARAMETERS_SLICES as usize;

/// # Safety
/// `to` is 64-byte aligned and valid for 1024 bytes; `line < 16`.
#[inline(always)]
unsafe fn stream_line(to: *mut u8, staged: &[u64; WORDS], line: usize) {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_stream_si128};
    // SAFETY: the caller's; SSE2 is part of x86_64.
    unsafe {
        let from = staged.as_ptr().cast::<u8>().add(line * LINE_BYTES).cast::<__m128i>();
        let to = to.add(line * LINE_BYTES).cast::<__m128i>();
        for i in 0..4 {
            _mm_stream_si128(to.add(i), _mm_loadu_si128(from.add(i)));
        }
    }
}

fn lap(base: usize, words: &[(u32, u64)], lines: bool, wc: bool) -> f64 {
    static LOCK: AtomicU64 = AtomicU64::new(0);
    let start = Instant::now();
    for idx in 0..N {
        let mut staged = [0u64; WORDS];
        // SAFETY: `staged` holds a slice, and slice `idx` is inside the bench's aligned ring.
        unsafe {
            fill_slice(staged.as_mut_ptr(), black_box(words), idx as u64, false, 0);
            let to = (base + idx * PARAMETERS_SLICE_BYTES as usize) as *mut u8;
            match (lines, wc) {
                (true, true) => slice_lines::write_with(idx, &staged, |l| stream_line(to, &staged, l)),
                (true, false) => slice_lines::write(idx, to, &staged),
                (false, true) => (0..16).for_each(|l| stream_line(to, &staged, l)),
                (false, false) => std::ptr::copy_nonoverlapping(staged.as_ptr(), to.cast(), WORDS),
            }
        }
        LOCK.fetch_add(1, Relaxed);
    }
    start.elapsed().as_nanos() as f64 / N as f64
}

#[test]
#[ignore = "timing: ns per parameter slice, whole against changed lines"]
fn bench_slice_lines() {
    let mut ring = vec![0u8; PARAMETERS_BYTES as usize + LINE_BYTES];
    let base = (ring.as_mut_ptr() as usize).next_multiple_of(LINE_BYTES);
    let usual: Vec<(u32, u64)> = [0, 1, 2, 3, 4, 55, 60, 61, 62, 63, 64, 65, 66].map(|s| (s, 0x1000 + u64::from(s))).to_vec();
    let full: Vec<(u32, u64)> = (0..WORDS as u32).map(|s| (s, 1 + u64::from(s))).collect();
    for (shape, words) in [("usual", &usual), ("full", &full)] {
        for (target, wc) in [("wc-like", true), ("cached", false)] {
            let (mut old, mut new) = (Vec::new(), Vec::new());
            // Alternating laps. A whole lap leaves zero where the new slice is zero, so each side meets the same ring.
            for _ in 0..21 {
                old.push(lap(base, words, false, wc));
                new.push(lap(base, words, true, wc));
            }
            let mid = |v: &mut Vec<f64>| {
                v.remove(0); // the lap that touches the pages, or the one that starts at `ALL`
                v.sort_by(f64::total_cmp);
                (v[0], v[v.len() / 2])
            };
            let ((o0, o), (n0, n)) = (mid(&mut old), mid(&mut new));
            let mut staged = [0u64; WORDS];
            // SAFETY: `staged` holds a slice.
            unsafe { fill_slice(staged.as_mut_ptr(), words, 0, false, 0) };
            let copied = slice_lines::lines_of(&staged).count_ones();
            println!("slice {shape:5} {target:7} {copied:2} of 16 lines: old {o:6.1} ns (best {o0:6.1})  new {n:6.1} ns (best {n0:6.1})  x{:.2}", o / n);
        }
    }
}
