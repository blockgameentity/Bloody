//! Storage textures in the stamp memo (`stamp_memo_storage`).

use super::storage::TEST_STORAGE;
use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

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

fn word6(slot: u64) -> u32 {
    u32::from_le_bytes(bytes(slot)[24..28].try_into().unwrap())
}

struct Reset;
impl Reset {
    fn new() -> Self {
        TEST_ON.with(|t| t.set(Some(true)));
        TEST_STORAGE.with(|t| t.set(Some(true)));
        clear();
        Reset
    }
}
impl Drop for Reset {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        TEST_STORAGE.with(|t| t.set(None));
        clear();
    }
}

fn delta(before: &[u64; N], c: C) -> u64 {
    totals()[c as usize] - before[c as usize]
}

/// The bytes a whole stamp leaves for the record in `slot`.
fn whole(slot: u64) -> [u8; 32] {
    TEST_ON.with(|t| t.set(Some(false)));
    assert_eq!(stamp_slot(slot), Stamp::Done);
    TEST_ON.with(|t| t.set(Some(true)));
    bytes(slot)
}

const DXGI: u32 = 28;

fn resource_uav(n: usize, slot_no: u32) -> (usize, Slots, ResourceDesc) {
    let desc = ResourceDesc::sampled(DXGI, 64, 64);
    let key = crate::resource::test_committed(desc) as usize;
    crate::pipeline::vulkan::test_seed_storage_slot(key, DXGI, slot_no, Some(desc));
    let mut view = [0u32; 10];
    (view[0], view[1]) = (DXGI, 4);
    let s = Slots::new(n);
    for i in 0..n {
        crate::descriptor::test_record(s.at(i), View::Unordered(key, 0, Some(view)));
    }
    (key, s, desc)
}

fn placed_uav(n: usize, addr: u64, slot_no: u32) -> Slots {
    let desc = ResourceDesc::sampled(DXGI, 64, 64);
    crate::pipeline::vulkan::test_seed_storage_placed_slot(addr, 0, DXGI, slot_no, desc);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res: [u32; 14] = unsafe { std::mem::transmute(desc) };
    let mut view = [0u32; 16];
    (view[0], view[1]) = (DXGI, 4);
    (view[10], view[11]) = (addr as u32, (addr >> 32) as u32);
    let s = Slots::new(n);
    for i in 0..n {
        crate::descriptor::test_record(s.at(i), View::Placed(true, res, view));
    }
    s
}

#[test]
fn a_storage_texture_of_a_resource_is_kept_for_the_frame_and_until_its_retire() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let (key, s, desc) = resource_uav(6, 77);
    let want = whole(s.at(5));
    assert_eq!(stamp_slot(s.at(0)), Stamp::Done);
    let before = totals();
    assert_eq!(stamp_slot(s.at(1)), Stamp::Done);
    assert_eq!((delta(&before, C::Hit), delta(&before, C::Fill)), (1, 0), "answered by the memo");
    assert_eq!((bytes(s.at(0)), bytes(s.at(1))), (want, want), "the bytes a whole stamp leaves");
    // The next frame goes the whole way once.
    crate::frame::test_advance();
    assert_eq!(stamp_slot(s.at(2)), Stamp::Done);
    assert_eq!((delta(&before, C::MissFrame), delta(&before, C::Fill)), (1, 1));
    // Its image is retired in the frame and bound again in another slot.
    crate::pipeline::vulkan::forget_texture_slots(key);
    super::super::table_shared::bump_key(key);
    crate::pipeline::vulkan::test_seed_storage_slot(key, DXGI, 78, Some(desc));
    assert_eq!(stamp_slot(s.at(3)), Stamp::Done);
    assert_eq!(delta(&before, C::MissKey), 1);
    assert_eq!((word6(s.at(2)) & 0xffff, word6(s.at(3)) & 0xffff), (77, 78));
    // The resource is released.
    crate::pipeline::vulkan::forget_texture_slots(key);
    crate::descriptor::forget(key);
    assert_eq!(stamp_slot(s.at(4)), Stamp::Nothing);
    assert_eq!(delta(&before, C::MissEntry), 1);
}

#[test]
fn a_placed_storage_texture_is_kept_only_while_its_memory_has_a_device_address() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let addr = 0x73_0000_0000u64;
    let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + 901;
    hold_import(addr, 1 << 16, 5, 0xd900_0000_0000);
    let s = placed_uav(5, addr, slot_no);
    let want = whole(s.at(4));
    assert_eq!(stamp_slot(s.at(0)), Stamp::Done);
    let before = totals();
    assert_eq!(stamp_slot(s.at(1)), Stamp::Done);
    assert_eq!((delta(&before, C::Hit), delta(&before, C::Fill)), (1, 0));
    assert_eq!((bytes(s.at(0)), bytes(s.at(1))), (want, want));
    // The memory moves to another device address: the image is the same one, the address word is not.
    retire_imports(addr, addr + (1 << 16));
    super::note_import_retired();
    hold_import(addr, 1 << 16, 6, 0xda00_0000_0000);
    let moved = whole(s.at(4));
    assert_eq!(stamp_slot(s.at(2)), Stamp::Done);
    assert_eq!(bytes(s.at(2)), moved);
    assert_ne!(moved[16..24], want[16..24]);
    retire_imports(addr, addr + (1 << 16));
    crate::pipeline::vulkan::forget_texture_slots(addr as usize);
}

#[test]
fn a_lost_address_is_told_from_a_sampled_texture_and_a_buffer() {
    let uav = Memo { target: 0x73_0000_0000, keys: [0x73_0000_0000, 0], dev: 5, ..EMPTY };
    assert!(super::storage::lost_address(&uav, 0));
    assert!(!super::storage::lost_address(&uav, 5));
    assert!(!super::storage::lost_address(&Memo { owner_note: 0x73_0000_0000, ..uav }, 0), "sampled");
    assert!(!super::storage::lost_address(&Memo { keys: [0; 2], ..uav }, 0), "a buffer");
    assert!(!super::storage::lost_address(&Memo { target: 0, ..uav }, 0), "a resource's");
}

#[test]
fn switched_off_a_storage_texture_is_never_kept() {
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    TEST_STORAGE.with(|t| t.set(Some(false)));
    let (key, s, _) = resource_uav(2, 79);
    let before = totals();
    assert_eq!((stamp_slot(s.at(0)), stamp_slot(s.at(1))), (Stamp::Done, Stamp::Done));
    assert_eq!((delta(&before, C::Refused), delta(&before, C::Hit)), (2, 0));
    assert_eq!(bytes(s.at(0)), bytes(s.at(1)));
    crate::pipeline::vulkan::forget_texture_slots(key);
    crate::descriptor::forget(key);
}

/// `cargo nextest run -p victory-gpu bench_storage --run-ignored only --no-capture`: five threads that each bind the
/// same storage textures `REPEATS` times a frame.
#[test]
#[ignore = "bench"]
fn bench_storage() {
    const RECORDS: usize = 64;
    const REPEATS: usize = 4;
    const FRAMES: usize = 400;
    let _serial = crate::test_serial::lock();
    let _reset = Reset::new();
    let views: Vec<_> = (0..RECORDS).map(|i| resource_uav(5 * REPEATS, 200 + i as u32)).collect();
    let run = |on: bool, threads: usize| {
        let gate = std::sync::Barrier::new(threads);
        let ns: u128 = std::thread::scope(|t| {
            let handles: Vec<_> = (0..threads)
                .map(|w| {
                    let gate = &gate;
                    let slots: Vec<u64> =
                        (0..REPEATS).flat_map(|r| views.iter().map(move |(_, s, _)| s.at(w * REPEATS + r))).collect();
                    t.spawn(move || {
                        TEST_STORAGE.with(|t| t.set(Some(on)));
                        let mut ns = 0u128;
                        for _ in 0..FRAMES {
                            if gate.wait().is_leader() {
                                crate::frame::test_advance();
                            }
                            gate.wait();
                            let t0 = std::time::Instant::now();
                            for &s in &slots {
                                std::hint::black_box(stamp_slot(s));
                            }
                            ns += t0.elapsed().as_nanos();
                        }
                        ns
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        ns as f64 / (threads * FRAMES * RECORDS * REPEATS) as f64
    };
    for threads in [1, 5] {
        for round in 0..3 {
            let (off, on) = (run(false, threads), run(true, threads));
            eprintln!("round {round}: storage texture stamp, {threads} threads: off {off:.0} ns, on {on:.0} ns (x{:.2})", off / on);
        }
    }
}
