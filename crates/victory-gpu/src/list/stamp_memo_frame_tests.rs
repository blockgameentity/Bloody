//! One whole stamp per texture record and frame (`stamp_memo_frame`).

use super::frame_share::TEST_FRAME_SHARE;
use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::resource::ResourceDesc;
use crate::target::Plane;

struct Slots(Vec<[u64; 4]>);

impl Slots {
    fn new(n: usize) -> Self {
        Slots(vec![[0u64; 4]; n + 1])
    }
    fn at(&self, i: usize) -> u64 {
        ((self.0.as_ptr() as u64 + 31) & !31) + i as u64 * 32
    }
}

fn bytes(slot: u64) -> [u8; 32] {
    // SAFETY: a 32-byte slot.
    unsafe { (slot as *const [u8; 32]).read() }
}

struct Reset;
impl Reset {
    fn new() -> Self {
        TEST_ON.with(|t| t.set(Some(true)));
        TEST_FRAME_SHARE.with(|t| t.set(Some(true)));
        clear();
        Reset
    }
}
impl Drop for Reset {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        TEST_FRAME_SHARE.with(|t| t.set(None));
        clear();
    }
}

fn delta(before: &[u64; N], c: C) -> u64 {
    totals()[c as usize] - before[c as usize]
}

/// A committed texture, bound in `slot_no`, with `n` slots holding its record.
fn texture(n: usize, slot_no: u32) -> (usize, Slots) {
    let tex = crate::resource::test_committed(ResourceDesc::sampled(28, 64, 64));
    let key = tex as usize;
    let mem = crate::resource::texture_memory(tex).map(|(p, d)| (p as usize, d));
    crate::pipeline::vulkan::test_seed_sampled_slot_with(key, Plane::Default, 0, slot_no, mem);
    let s = Slots::new(n);
    for i in 0..n {
        crate::descriptor::test_record(s.at(i), View::Shader(key, None));
    }
    (key, s)
}

fn on_another_thread(f: impl FnOnce() + Send) {
    std::thread::scope(|t| t.spawn(f).join().unwrap());
}

#[test]
fn another_threads_whole_stamp_of_the_frame_answers_this_threads_first() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let (key, s) = texture(5, 81);
    let at: Vec<u64> = (0..5).map(|i| s.at(i)).collect();
    assert_eq!(stamp_slot(at[0]), Stamp::Done);
    crate::frame::test_advance();
    let other = at[1];
    on_another_thread(move || assert_eq!(stamp_slot(other), Stamp::Done));
    let before = totals();
    assert_eq!(stamp_slot(at[2]), Stamp::Done);
    assert_eq!(delta(&before, C::FrameShared), 1);
    assert_eq!((delta(&before, C::MissFrame), delta(&before, C::Fill)), (0, 0), "no whole stamp");
    assert_eq!(bytes(at[2]), bytes(at[1]), "the bytes the whole stamp left");
    // Kept in this thread's level: the next one is a plain hit.
    assert_eq!(stamp_slot(at[3]), Stamp::Done);
    assert_eq!((delta(&before, C::FrameShared), delta(&before, C::Hit)), (1, 2));
    // The next frame, nobody has gone the whole way yet: this thread does.
    crate::frame::test_advance();
    assert_eq!(stamp_slot(at[4]), Stamp::Done);
    assert_eq!((delta(&before, C::MissFrame), delta(&before, C::Fill)), (1, 1));
    crate::descriptor::forget(key);
}

#[test]
fn switched_off_every_thread_goes_the_whole_way_once_a_frame() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    TEST_FRAME_SHARE.with(|t| t.set(Some(false)));
    let (key, s) = texture(3, 82);
    let (a, b, c) = (s.at(0), s.at(1), s.at(2));
    assert_eq!(stamp_slot(a), Stamp::Done);
    crate::frame::test_advance();
    on_another_thread(move || assert_eq!(stamp_slot(b), Stamp::Done));
    let before = totals();
    assert_eq!(stamp_slot(c), Stamp::Done);
    assert_eq!((delta(&before, C::FrameShared), delta(&before, C::MissFrame), delta(&before, C::Fill)), (0, 1, 1));
    assert_eq!(bytes(c), bytes(b));
    crate::descriptor::forget(key);
}

#[test]
fn a_retire_or_a_release_after_the_other_threads_stamp_is_not_adopted() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let (key, s) = texture(4, 83);
    let at: Vec<u64> = (0..4).map(|i| s.at(i)).collect();
    assert_eq!(stamp_slot(at[0]), Stamp::Done);
    crate::frame::test_advance();
    let other = at[1];
    on_another_thread(move || assert_eq!(stamp_slot(other), Stamp::Done));
    // The image is retired after the other thread stamped it.
    crate::pipeline::vulkan::forget_texture_slots(key);
    super::super::table_shared::bump_key(key);
    let before = totals();
    stamp_slot(at[2]);
    assert_eq!((delta(&before, C::FrameShared), delta(&before, C::MissKey)), (0, 1));
    assert_ne!(bytes(at[2])[24..28], bytes(at[1])[24..28], "not the retired image's slot");
    // The resource is released: its entry is freed.
    crate::descriptor::forget(key);
    assert_eq!(stamp_slot(at[3]), Stamp::Nothing);
    assert_eq!((delta(&before, C::FrameShared), delta(&before, C::MissEntry)), (0, 1));
}

/// `cargo nextest run -p victory-gpu bench_frame_share --run-ignored only --no-capture`: five threads that each stamp
/// the same `RECORDS` resource textures once a frame, as the job threads do with a world's materials.
#[test]
#[ignore = "bench"]
fn bench_frame_share() {
    const RECORDS: usize = 400;
    const FRAMES: usize = 200;
    const THREADS: usize = 5;
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let textures: Vec<(usize, Slots)> = (0..RECORDS).map(|i| texture(THREADS, 100 + i as u32)).collect();
    let run = |on: bool| {
        let gate = std::sync::Barrier::new(THREADS);
        let ns: u128 = std::thread::scope(|t| {
            let handles: Vec<_> = (0..THREADS)
                .map(|w| {
                    let (gate, slots) = (&gate, textures.iter().map(|(_, s)| s.at(w)).collect::<Vec<u64>>());
                    t.spawn(move || {
                        TEST_FRAME_SHARE.with(|t| t.set(Some(on)));
                        let mut ns = 0u128;
                        for _ in 0..FRAMES {
                            if gate.wait().is_leader() {
                                crate::frame::test_advance();
                            }
                            gate.wait();
                            // Each thread meets the materials in an order of its own.
                            let t0 = std::time::Instant::now();
                            for k in 0..RECORDS {
                                std::hint::black_box(stamp_slot(slots[(k + w * RECORDS / THREADS) % RECORDS]));
                            }
                            ns += t0.elapsed().as_nanos();
                        }
                        ns
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        ns as f64 / (THREADS * FRAMES * RECORDS) as f64
    };
    for round in 0..3 {
        let (off, on) = (run(false), run(true));
        eprintln!("round {round}: first stamp of a frame, {THREADS} threads: off {off:.0} ns, on {on:.0} ns (x{:.2})", off / on);
    }
}
