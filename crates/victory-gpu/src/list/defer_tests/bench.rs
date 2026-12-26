//! What deferring costs a recording thread.

use super::*;

/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_defer --no-capture`
#[test]
#[ignore]
fn bench_defer() {
    let _serial = crate::test_serial::lock();
    const CALLS: usize = 600;
    const LISTS: u64 = 200;
    for round in 0..4 {
        for on in [round % 2 == 0, round % 2 != 0] {
            let _mode = Mode::set(on, false);
            let l = new_list();
            let (mut calls, mut close, mut finish1) = (0u128, 0u128, 0u128);
            for i in 0..LISTS {
                let t = std::time::Instant::now();
                script(l, i + 1, CALLS);
                calls += t.elapsed().as_nanos();
                let t = std::time::Instant::now();
                list::close(l);
                close += t.elapsed().as_nanos();
                let t = std::time::Instant::now();
                list::finish_deferred(&[l]);
                finish1 += t.elapsed().as_nanos();
                list::reset(l, 1usize as This, std::ptr::null());
            }
            free(l);

            let group = [new_list(), new_list(), new_list(), new_list()];
            let mut finish4 = 0u128;
            for i in 0..(LISTS / 4) {
                for (j, &g) in group.iter().enumerate() {
                    script(g, i * 4 + j as u64 + 1, CALLS);
                    list::close(g);
                }
                let t = std::time::Instant::now();
                list::finish_deferred(&group);
                finish4 += t.elapsed().as_nanos();
                for &g in &group {
                    list::reset(g, 1usize as This, std::ptr::null());
                }
            }
            for g in group {
                free(g);
            }
            let n = u128::from(LISTS) * CALLS as u128;
            println!(
                "defer {}: {} ns/call, close {} us/list, finish1 {} us/list, finish4 {} us/4-lists",
                if on { "on " } else { "off" },
                calls / n,
                close / u128::from(LISTS) / 1000,
                finish1 / u128::from(LISTS) / 1000,
                finish4 / u128::from(LISTS / 4) / 1000,
            );
        }
    }
}
