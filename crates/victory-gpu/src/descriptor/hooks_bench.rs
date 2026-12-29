//! ns per call of the descriptor-write hooks and root-constant sets, on five threads at once (the
//! five Subrender job threads call them side by side).
//!
//! `cargo nextest run -p victory-gpu --run-ignored only bench_descriptor_hooks --no-capture`

use super::*;

const N: u32 = 100_000;
static BUF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn run(name: &str, f: fn(usize, &mut [u8], u32)) {
    let threads: u64 = std::env::var("BENCH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let handles: Vec<_> = (0..threads as usize)
        .map(|i| {
            std::thread::spawn(move || {
                crate::list::table_shared::test_on(true);
                let mut mem = vec![0u8; 4096 * 32];
                for k in 0..2_000 {
                    f(i, &mut mem, k);
                }
                let t = std::time::Instant::now();
                for k in 0..N {
                    f(i, &mut mem, k);
                }
                t.elapsed()
            })
        })
        .collect();
    let worst = handles.into_iter().map(|t| t.join().unwrap()).max().unwrap();
    println!("{name:34} {:8.0} ns/call", worst.as_nanos() as f64 / f64::from(N));
}

fn slot(mem: &mut [u8], k: u32) -> u64 {
    ((mem.as_mut_ptr() as u64 + 31) & !31) + u64::from(k % 4000) * 32
}

fn placed(i: usize, k: u32) -> ([u32; 14], [u32; 16]) {
    let mut res = [0u32; 14];
    res[0] = 3;
    res[2] = 64 + (k % 16);
    res[3] = 64;
    let mut desc = [0u32; 16];
    desc[0] = 71;
    desc[1] = 4;
    // 64 distinct addresses a thread, a handful of shapes.
    let address = 0x5000_0000u64 + ((i as u64 * 64 + u64::from(k % 64)) << 16);
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    (res, desc)
}

#[test]
#[ignore = "timing: prints ns per descriptor hook call, five threads"]
fn bench_descriptor_hooks() {
    let _serial = crate::test_serial::lock();
    let buf = crate::resource::test_buffer(0x10000);
    BUF.store(buf as usize, std::sync::atomic::Ordering::Relaxed);
    run("create_cbv", |_, mem, k| {
        let desc = [0x6000_0000 + k * 256, 0, 256, 0];
        create_cbv(std::ptr::null(), &desc, slot(mem, k));
    });
    run("create_srv (buffer)", |_, mem, k| {
        create_srv(std::ptr::null(), BUF.load(std::sync::atomic::Ordering::Relaxed) as This, std::ptr::null(), slot(mem, k));
    });
    run("create_uav (buffer)", |_, mem, k| {
        create_uav(std::ptr::null(), BUF.load(std::sync::atomic::Ordering::Relaxed) as This, std::ptr::null(), std::ptr::null(), slot(mem, k));
    });
    run("create_placed_srv", |i, mem, k| {
        let (res, desc) = placed(i, k);
        create_placed_srv(std::ptr::null(), &res, &desc, slot(mem, k));
    });
    run("create_placed_uav", |i, mem, k| {
        let (mut res, desc) = placed(i, k);
        res[0] = 1;
        res[4] = 0x1000;
        create_placed_uav(std::ptr::null(), &res, &desc, slot(mem, k));
    });
    run("copy (4 ranges)", |_, mem, k| {
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        let off = u64::from(k % 2000) * 32;
        let dst = [base + off, base + off + 64, base + off + 128, base + off + 192];
        let src = [base + 4000 * 32, base + 4001 * 32, base + 4002 * 32, base + 4003 * 32];
        let sizes = [1u32, 1, 1, 1];
        copy(
            std::ptr::null(),
            4,
            dst.as_ptr(),
            sizes.as_ptr(),
            4,
            src.as_ptr(),
            sizes.as_ptr(),
            VIEWS_KIND,
        );
    });
}

#[test]
#[ignore = "timing: the price of one shared counter on five threads"]
fn bench_shared_counter() {
    static ONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    run("one shared fetch_add", |_, _, _| {
        ONE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    run("page-gen step (4096 buckets)", |_, mem, k| {
        crate::list::table_cache::bump_range(slot(mem, k), slot(mem, k) + 32);
    });
}

#[test]
#[ignore = "timing: placed_shape and slot_res_of_record on five threads"]
fn bench_descriptor_slim_v2() {
    let _serial = crate::test_serial::lock();
    let buf = crate::resource::test_buffer(0x10000);
    let mut mem = vec![0u8; 64 * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    let mut srv_words = Vec::new();
    for k in 0..32u32 {
        let at = base + u64::from(k) * 32;
        let desc = [0u32, 0, 0, 0, k, 1, 0, 0, 0, 0];
        create_srv(std::ptr::null(), buf, &desc, at);
        srv_words.push(record_at(at).unwrap());
    }
    let (res, desc) = placed(0, 0);
    let at = base + 32 * 32;
    create_placed_srv(std::ptr::null(), &res, &desc, at);
    let placed_w = record_at(at).unwrap();
    let (shape_id, _) = placed_record(placed_w).unwrap();

    println!("DESCRIPTOR slim_v2={}", victory_vulkan::command::record_slim_v2::enabled());
    let bench_5t = |name: &str, f: &(dyn Fn(usize) + Sync)| {
        let worst = std::thread::scope(|s| {
            (0..5)
                .map(|_| {
                    s.spawn(move || {
                        for k in 0..2_000usize {
                            f(k);
                        }
                        let t = std::time::Instant::now();
                        for k in 0..N as usize {
                            f(k);
                        }
                        t.elapsed()
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|t| t.join().unwrap())
                .max()
                .unwrap()
        });
        println!("{name:34} {:8.0} ns/call", worst.as_nanos() as f64 / f64::from(N));
    };
    bench_5t("placed_shape (5t)", &|_| {
        std::hint::black_box(placed_shape(shape_id));
    });
    bench_5t("slot_res placed (5t)", &|_| {
        std::hint::black_box(crate::descriptor::live::slot_res_of_record(placed_w));
    });
    bench_5t("slot_res kind0 (5t)", &|k| {
        std::hint::black_box(crate::descriptor::live::slot_res_of_record(srv_words[k & 31]));
    });
}
