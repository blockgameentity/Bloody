//! The first stamp of a frame of resource textures, `VICTORY_STAMP_FRAME_KEEP` off against on, sides in turn, in CPU time
//! of the thread; `COLD_MIB` of other memory is read between frames, as a live thread's caches are.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_frame_keep --no-capture`

use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::list::{stamp_memo, stamp_witness};
use crate::pipeline::vulkan as slots;
use crate::resource::ResourceDesc;
use crate::target::Plane;

const RECORDS: usize = 1000;
const FRAMES: usize = 60;

fn cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[test]
#[ignore = "bench"]
fn bench_frame_keep() {
    let _serial = crate::test_serial::lock();
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_witness::TEST_ON.with(|t| t.set(Some(false)));
    TEST_TOUCH.with(|t| t.set(Some(|k| crate::target::touch(k) || true)));
    let desc = ResourceDesc::sampled(28, 64, 64);
    let mut page = vec![[0u64; 4]; RECORDS + 1];
    let base = (page.as_mut_ptr() as u64 + 31) & !31;
    let objects: Vec<usize> = (0..RECORDS)
        .map(|i| {
            let res = crate::resource::test_committed(desc) as usize;
            let at = base + i as u64 * 32;
            if i % 3 == 2 {
                slots::test_seed_storage_slot(res, 0, 1 + i as u32, Some(desc));
                crate::descriptor::test_record(at, View::Unordered(res, 0, None));
            } else {
                let mem = crate::resource::texture_memory(res as crate::object::This).map(|(p, d)| (p as usize, d));
                slots::test_seed_sampled_slot_with(res, Plane::Default, 0, 1 + i as u32, mem);
                crate::descriptor::test_record(at, View::Shader(res, None));
            }
            res
        })
        .collect();
    for cold_mib in [0usize, 4, 48] {
        let cold = vec![1u8; cold_mib << 20];
        let mut ns = [0u64; 2];
        for frame in 0..FRAMES * 2 + 2 {
            let side = frame % 2;
            TEST_ON.with(|t| t.set(Some(true)));
            if frame < 2 {
                // Learned once, by whole stamps.
                clear();
            }
            TEST_ON.with(|t| t.set(Some(side == 1 || frame < 2)));
            crate::frame::test_advance();
            std::hint::black_box(cold.iter().step_by(64).map(|&b| u64::from(b)).sum::<u64>());
            let t = cpu_ns();
            for i in 0..RECORDS {
                std::hint::black_box(stamp_slot(base + (i * 7 % RECORDS) as u64 * 32));
            }
            if frame >= 2 {
                ns[side] += cpu_ns() - t;
            }
        }
        let per = ns.map(|n| n as f64 / (FRAMES * RECORDS) as f64);
        println!("cold {cold_mib:>2} MiB: first stamp of a frame off {:.0} ns, on {:.0} ns (x{:.2})", per[0], per[1], per[0] / per[1]);
    }
    for res in objects {
        slots::forget_texture_slots(res);
        crate::descriptor::forget(res);
    }
    stamp_memo::TEST_ON.with(|t| t.set(None));
    stamp_witness::TEST_ON.with(|t| t.set(None));
    TEST_ON.with(|t| t.set(None));
    TEST_TOUCH.with(|t| t.set(None));
}
