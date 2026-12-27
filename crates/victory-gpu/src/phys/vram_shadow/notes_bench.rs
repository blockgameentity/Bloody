//! What a recording thread pays for the notes (`args.rs`) an indirect call, a side of a copy or an index buffer: five threads, notes held, nothing armed.
//!
//! `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_notes --no-capture`
use super::*;

const THREADS: u64 = 5;
const CALLS: u64 = 2_000_000;
/// Places a thread names, one after the other.
const PLACES: u64 = 512;

/// ns a call, the slowest of `threads`; `of(thread, i)`: what call `i` names.
fn round(threads: u64, of: impl Fn(u64, u64) -> (Place, u64) + Sync, beside: impl Fn() + Sync) -> f64 {
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        let side = s.spawn(|| {
            while !stop.load(Relaxed) {
                beside();
            }
        });
        let all: Vec<_> = (0..threads)
            .map(|t| {
                let of = &of;
                s.spawn(move || {
                    let began = std::time::Instant::now();
                    for i in 0..CALLS {
                        let (place, address) = of(t, i % PLACES);
                        note_place(std::hint::black_box(place), std::hint::black_box(address), 4096);
                    }
                    began.elapsed().as_nanos() as f64 / CALLS as f64
                })
            })
            .collect();
        let worst = all.into_iter().map(|t| t.join().unwrap()).fold(0.0, f64::max);
        stop.store(true, Relaxed);
        side.join().unwrap();
        worst
    })
}

#[test]
#[ignore = "timing: prints ns a call"]
fn bench_notes() {
    let _serial = crate::test_serial::lock();
    let at = |t: u64, i: u64| ((0x100 + t, i * 0x1000), 0x7200_0000_0000 + (t << 32) + i * 0x1000);
    let idle = || std::thread::sleep(std::time::Duration::from_millis(1));
    println!("no notes at all: 1 thread {:.1} ns, {THREADS} threads {:.1}", round(1, at, idle), round(THREADS, at, idle));
    // As after a move: every eighth place is noted, with the address it still has.
    {
        let mut held = NOTES.write();
        for (place, address) in (0..THREADS).flat_map(|t| (0..PLACES).step_by(8).map(move |i| at(t, i))) {
            SLOTS.enter(place, None, address);
            held.get_or_insert_default().insert(place, Noted { address, args: 0 });
        }
        LAST_MS.store(bans::now_ms() + 3_600_000, Relaxed);
        ANY.store(true, Relaxed);
        WIDE.store(true, Relaxed);
    }
    let other = |t: u64, i: u64| ((0x200 + t, i * 0x1000), 0x7300_0000_0000 + (t << 32) + i * 0x1000);
    let streams = [Stream::from_commands((0..20_000u64).map(|i| Command::CopyBuffer { src: victory_vulkan::stream::handles::buffer(1), src_offset: i, dst: victory_vulkan::stream::handles::buffer(2), dst_offset: i, size: 4 }).collect())];
    let submit = || {
        std::hint::black_box(named(&streams));
        std::thread::sleep(std::time::Duration::from_millis(3));
    };
    println!("notes held, other places: 1 thread {:.1} ns, {THREADS} threads {:.1}, beside a submission {:.1}", round(1, other, idle), round(THREADS, other, idle), round(THREADS, other, submit));
    println!("notes held, one place in eight noted: 1 thread {:.1} ns, {THREADS} threads {:.1}, beside a submission {:.1}", round(1, at, idle), round(THREADS, at, idle), round(THREADS, at, submit));
}
