//! 100%-safe SIMD descriptor-heap scanner backed by `blood/kernels/heap_scan.blood`.

/// 16-byte emitted dirty/open descriptor job matching `HeapJob` in `heap_scan.blood`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapJob {
    pub idx: u32,
    pub w0: u32,
    pub w1: u32,
    pub w2: u32,
}

/// 16-byte `seen` entry layout matching `([u32; 3], State)` when `State` is `#[repr(u8)]`
/// with `Open = 0`, `Done = 1`, `Deferred = 2`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeenSlot {
    pub words: [u32; 3],
    pub state: u8,
    pub _pad: [u8; 3],
}

const _: () = {
    assert!(std::mem::size_of::<HeapJob>() == 16);
    assert!(std::mem::size_of::<SeenSlot>() == 16);
};

unsafe extern "C" {
    fn victory_blood_heap_scan_32(
        heap: *const u8,
        heap_len: usize,
        seen: *const u8,
        seen_len: usize,
        base_idx: u64,
        count: u64,
        out_jobs: *mut HeapJob,
        out_jobs_len: usize,
        out_meta: *mut u64,
        out_meta_len: usize,
    ) -> u32;
}

/// Scans `count` contiguous 32-byte descriptor slots in `heap` against `seen`,
/// writing dirty/open slots into `out_jobs` and returning `(more, emitted, high, next_offset)`.
/// Returns `None` if slice lengths are invalid.
#[inline]
pub fn scan_32_chunk(
    heap: &[u8],
    seen: &[SeenSlot],
    base_idx: usize,
    out_jobs: &mut [HeapJob],
) -> Option<(bool, usize, usize, usize)> {
    let count = seen.len();
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut meta = [0u64; 3];
    // SAFETY: `heap` and `seen` are valid live slices (`SeenSlot` is `repr(C)`, 16 bytes),
    // `out_jobs` and `meta` are exclusive mutable slices, and Blood validates all lengths upfront.
    let rc = unsafe {
        victory_blood_heap_scan_32(
            heap.as_ptr(),
            heap.len(),
            seen.as_ptr().cast::<u8>(),
            std::mem::size_of_val(seen),
            base_idx as u64,
            count as u64,
            out_jobs.as_mut_ptr(),
            out_jobs.len(),
            meta.as_mut_ptr(),
            meta.len(),
        )
    };
    if rc == 2 {
        return None;
    }
    Some((rc == 1, meta[0] as usize, meta[1] as usize, meta[2] as usize))
}

/// Scans an entire contiguous `seen` range (`step == 32`) into `out`, looping automatically
/// if the stack scratch buffer fills. Returns `Some(high)` (highest 1-based non-zero slot index).
#[inline]
pub fn scan_32_into<J>(
    heap: &[u8],
    seen: &[SeenSlot],
    base_idx: usize,
    out: &mut Vec<J>,
    build_job: &impl Fn(usize, [u32; 3]) -> J,
) -> Option<usize> {
    let count = seen.len();
    if count == 0 {
        return Some(0);
    }
    if heap.len() < count.checked_mul(32)? {
        return None;
    }
    let mut scratch = [HeapJob::default(); 256];
    let mut cur = 0usize;
    let mut high = 0usize;
    while cur < count {
        let (more, emitted, chunk_high, next) = scan_32_chunk(
            &heap[cur * 32..],
            &seen[cur..],
            base_idx + cur,
            &mut scratch,
        )?;
        high = high.max(chunk_high);
        out.reserve(emitted);
        for job in &scratch[..emitted] {
            out.push(build_job(job.idx as usize, [job.w0, job.w1, job.w2]));
        }
        if !more {
            break;
        }
        debug_assert!(next > 0);
        cur += next;
    }
    Some(high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn rust_live_scan(heap: &[u8], seen: &[SeenSlot], base_idx: usize, jobs: &mut Vec<HeapJob>) -> usize {
        let mut high = 0usize;
        for (i, s) in seen.iter().enumerate() {
            let p = unsafe { heap.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
            let idx = base_idx + i;
            if (p[0] | p[1] | p[2]) != 0 {
                high = idx + 1;
            }
            if s.words != p || s.state == 0 {
                jobs.push(HeapJob { idx: idx as u32, w0: p[0], w1: p[1], w2: p[2] });
            }
        }
        high
    }

    /// Matched-algorithm Rust (4-slot unrolled scalar, portable x86-64 SSE2).
    fn rust_matched_scan(heap: &[u8], seen: &[SeenSlot], base_idx: usize, jobs: &mut Vec<HeapJob>) -> usize {
        let count = seen.len();
        let mut high = 0usize;
        let mut i = 0usize;
        while i + 4 <= count {
            let p0 = unsafe { heap.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
            let p1 = unsafe { heap.as_ptr().add((i + 1) * 32).cast::<[u32; 3]>().read_unaligned() };
            let p2 = unsafe { heap.as_ptr().add((i + 2) * 32).cast::<[u32; 3]>().read_unaligned() };
            let p3 = unsafe { heap.as_ptr().add((i + 3) * 32).cast::<[u32; 3]>().read_unaligned() };
            let z0 = p0[0] | p0[1] | p0[2];
            let z1 = p1[0] | p1[1] | p1[2];
            let z2 = p2[0] | p2[1] | p2[2];
            let z3 = p3[0] | p3[1] | p3[2];
            if (z0 | z1 | z2 | z3) != 0 {
                if z3 != 0 {
                    high = base_idx + i + 4;
                } else if z2 != 0 {
                    high = base_idx + i + 3;
                } else if z1 != 0 {
                    high = base_idx + i + 2;
                } else {
                    high = base_idx + i + 1;
                }
            }
            let s0 = seen[i];
            let s1 = seen[i + 1];
            let s2 = seen[i + 2];
            let s3 = seen[i + 3];
            let d0 = (s0.words != p0) | (s0.state == 0);
            let d1 = (s1.words != p1) | (s1.state == 0);
            let d2 = (s2.words != p2) | (s2.state == 0);
            let d3 = (s3.words != p3) | (s3.state == 0);
            if d0 | d1 | d2 | d3 {
                if d0 { jobs.push(HeapJob { idx: (base_idx + i) as u32, w0: p0[0], w1: p0[1], w2: p0[2] }); }
                if d1 { jobs.push(HeapJob { idx: (base_idx + i + 1) as u32, w0: p1[0], w1: p1[1], w2: p1[2] }); }
                if d2 { jobs.push(HeapJob { idx: (base_idx + i + 2) as u32, w0: p2[0], w1: p2[1], w2: p2[2] }); }
                if d3 { jobs.push(HeapJob { idx: (base_idx + i + 3) as u32, w0: p3[0], w1: p3[1], w2: p3[2] }); }
            }
            i += 4;
        }
        while i < count {
            let p = unsafe { heap.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
            let idx = base_idx + i;
            if (p[0] | p[1] | p[2]) != 0 {
                high = idx + 1;
            }
            let s = seen[i];
            if s.words != p || s.state == 0 {
                jobs.push(HeapJob { idx: idx as u32, w0: p[0], w1: p[1], w2: p[2] });
            }
            i += 1;
        }
        high
    }

    #[test]
    fn parity_across_sizes_states_and_overflow() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 63, 64, 65, 513, 2048] {
            for &dirty_mod in &[0usize, 1, 3, 17, 100] {
                let mut heap = vec![0u8; count * 32];
                let mut seen = vec![SeenSlot::default(); count];
                for i in 0..count {
                    let nz = (next() & 3) != 0;
                    let w = if nz { [next() as u32 | 1, next() as u32, next() as u32] } else { [0; 3] };
                    heap[i * 32..i * 32 + 4].copy_from_slice(&w[0].to_le_bytes());
                    heap[i * 32 + 4..i * 32 + 8].copy_from_slice(&w[1].to_le_bytes());
                    heap[i * 32 + 8..i * 32 + 12].copy_from_slice(&w[2].to_le_bytes());
                    // Put non-zero garbage in bytes 12..32 to prove mask12 ignores them!
                    heap[i * 32 + 12..i * 32 + 32].fill(0xab);
                    let state = match next() % 10 {
                        0 => 0u8, // Open
                        1 => 2u8, // Deferred
                        _ => 1u8, // Done
                    };
                    let mut sw = w;
                    if dirty_mod != 0 && (i % dirty_mod == 0) {
                        sw[i % 3] ^= 1;
                    }
                    seen[i] = SeenSlot { words: sw, state, _pad: [0x55, 0xaa, 0xff] };
                }
                let base_idx = 1000;
                let mut ref_jobs = Vec::new();
                let ref_high = rust_live_scan(&heap, &seen, base_idx, &mut ref_jobs);

                let mut blood_jobs = Vec::new();
                let blood_high = scan_32_into(&heap, &seen, base_idx, &mut blood_jobs, &|i, w| HeapJob {
                    idx: i as u32,
                    w0: w[0],
                    w1: w[1],
                    w2: w[2],
                })
                .unwrap();

                assert_eq!(blood_high, ref_high, "high mismatch count={count} dirty_mod={dirty_mod}");
                assert_eq!(blood_jobs, ref_jobs, "jobs mismatch count={count} dirty_mod={dirty_mod}");
            }
        }
    }

    fn bench_fn(iters: usize, mut f: impl FnMut() -> usize) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..10 {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..iters {
                acc ^= f();
            }
            black_box(acc);
            let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            if ns < best { best = ns; }
        }
        best
    }

    #[test]
    #[ignore = "timing"]
    fn bench_heap_scan_head_to_head() {
        println!("\n=== Heap scan head-to-head: Rust live vs Rust 4x-matched vs Blood v0.0.25 SIMD ===");
        println!("{:<22} | {:>10} | {:>10} | {:>10} | {:>8} | {:>8}", "case", "Rust live", "Rust 4x", "Blood SIMD", "vs live", "vs 4x");
        println!("{}", "-".repeat(84));

        for &(label, count, mode) in &[
            ("64 all-zero clean", 64usize, 0u8),
            ("512 all-zero clean", 512, 0),
            ("2048 all-zero clean", 2048, 0),
            ("2048 dense clean", 2048, 1),
            ("2048 dense 0.5% dirty", 2048, 2),
            ("2048 sparse 10% nz", 2048, 3),
            ("8192 all-zero clean", 8192, 0),
            ("8192 dense clean", 8192, 1),
            ("8192 dense 0.5% dirty", 8192, 2),
        ] {
            let mut heap = vec![0u8; count * 32];
            let mut seen = vec![SeenSlot { words: [0; 3], state: 1, _pad: [0; 3] }; count];
            for i in 0..count {
                let nz = match mode {
                    0 => false,
                    1 | 2 => true,
                    _ => (i % 10) == 0,
                };
                if nz {
                    let w = [0x4549_5676u32, (i as u32).wrapping_mul(2654435761), 0x8000_0001];
                    heap[i * 32..i * 32 + 4].copy_from_slice(&w[0].to_le_bytes());
                    heap[i * 32 + 4..i * 32 + 8].copy_from_slice(&w[1].to_le_bytes());
                    heap[i * 32 + 8..i * 32 + 12].copy_from_slice(&w[2].to_le_bytes());
                    seen[i].words = w;
                }
                if mode == 2 && (i % 200 == 17) {
                    seen[i].words[1] ^= 1;
                }
            }

            let iters = (400_000 / count).max(200);
            let mut jobs = Vec::with_capacity(64);
            let mut scratch = [HeapJob::default(); 256];

            let t_live = bench_fn(iters, || {
                jobs.clear();
                let h = rust_live_scan(black_box(&heap), black_box(&seen), 0, &mut jobs);
                h ^ jobs.len()
            });
            let t_4x = bench_fn(iters, || {
                jobs.clear();
                let h = rust_matched_scan(black_box(&heap), black_box(&seen), 0, &mut jobs);
                h ^ jobs.len()
            });
            let t_blood = bench_fn(iters, || {
                jobs.clear();
                let (_, n, h, _) = scan_32_chunk(black_box(&heap), black_box(&seen), 0, &mut scratch).unwrap();
                jobs.extend_from_slice(&scratch[..n]);
                h ^ jobs.len()
            });

            println!(
                "{:<22} | {:>8.1}ns | {:>8.1}ns | {:>8.1}ns | {:>7.2}x | {:>7.2}x",
                label,
                t_live,
                t_4x,
                t_blood,
                t_live / t_blood,
                t_4x / t_blood,
            );
        }
    }
}
