//! Whether the Blood Eytzinger snapshot (`range_blood`) would answer [`super::import_cache::covered_device_address`] faster than
//! its two read guards, with the snapshot built again after each write of the table as it would have to be.
//!
//! It does not, live: at five threads the snapshot wins from ~256 lookups a thread between two writes on (x2.7), and loses at 32
//! (x0.8; one thread x0.07). A frame of w240 has ~250 such lookups a thread and tens of writes. Not used there.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_covered_snapshot --no-capture`

#[test]
#[ignore = "timing"]
fn bench_covered_snapshot() {
    let _serial = crate::test_serial::lock();
    const IMPORTS: u64 = 3_000;
    let (base, len) = (0x6a00_0000_0000u64, 0x10_0000u64);
    (0..IMPORTS).for_each(|k| super::hold_import(base + k * len * 2, len, 91 + k, 0xf400_0000_0000 + k * len * 4));
    let other = base - 64 * len;
    for threads in [1u64, 5] {
        // Lookups of one thread between two writes of the table; `u64::MAX`: none.
        for every in [32u64, 256, 2_048, u64::MAX] {
            let ns = |snapshot: bool| -> f64 {
                std::thread::scope(|s| {
                    let all: Vec<_> = (0..threads)
                        .map(|t| {
                            s.spawn(move || {
                                const N: u64 = 40_960;
                                let mut x = 77 + t;
                                let from = std::time::Instant::now();
                                let mut table = std::time::Duration::ZERO;
                                for i in 0..N {
                                    if t == 0 && every != u64::MAX && i % every == 0 {
                                        let at = std::time::Instant::now();
                                        super::hold_import(other, 0x1_0000, 7, 0xe000_0000_0000 + (i & 1) * len);
                                        table += at.elapsed();
                                    }
                                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                    let a = base + (x >> 40) % IMPORTS * len * 2 + (x >> 20) % (len - 256);
                                    let got = if snapshot {
                                        super::range_blood::lookup_host_span(a).filter(|s| s.end - a >= 256).map(|s| s.device + (a - s.start))
                                    } else {
                                        super::import_cache::covered_device_address(a, 256)
                                    };
                                    std::hint::black_box(got);
                                }
                                (from.elapsed() - table).as_nanos() as f64 / N as f64
                            })
                        })
                        .collect();
                    all.into_iter().map(|h| h.join().unwrap()).sum::<f64>() / threads as f64
                })
            };
            let mut runs: Vec<(f64, f64)> = (0..7).map(|_| (ns(false), ns(true))).collect();
            runs.sort_by(|a, b| (a.0 / a.1).total_cmp(&(b.0 / b.1)));
            let (guards, snapshot) = runs[3];
            let every = if every == u64::MAX { "never".to_owned() } else { every.to_string() };
            println!("{threads} thr, a write every {every:>5}: guards {guards:6.0} ns, snapshot {snapshot:6.0} ns  x{:.2}", guards / snapshot);
        }
    }
    let _ = super::retire_imports(other, other + 0x1_0000);
    let _ = super::retire_imports(base, base + IMPORTS * len * 2);
}
