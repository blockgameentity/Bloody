//! Who waits for queued tables (`stamp_late`): the title's calls that read what a stamp makes or that take memory away,
//! the order between threads, and a flip of the switch. The helpers are held, so a table is stamped by the wait or not
//! at all.

use super::*;
use crate::list::copies::CopyLocation;
use crate::list::{barrier_groups, barriers, copy_images, copy_vulkan, create, execute, state};
use crate::object::This;
use crate::resource::{PlacedFootprint, ResourceDesc, test_committed};

/// Two filled tables, helpers held, the first table queued.
struct Held {
    heap: Slots,
    page: Slots,
    /// What table 0 is filled with.
    seed: std::cell::Cell<u64>,
}

impl Held {
    fn new() -> Held {
        let (heap, _) = world(CB, TEX);
        let page = Slots::low(PAGE + 1, 0x7b_1800_0000);
        filled(&heap, &page, 8);
        queue::HOLD.store(true, SeqCst);
        let held = Held { heap, page, seed: std::cell::Cell::new(3) };
        held.queue();
        held
    }

    /// Fills and queues table 0 again.
    fn queue(&self) {
        late(Some(true));
        fill(&mut Rng(self.seed.get()), &self.heap, &self.page, 0);
        stamp_late::ensure(self.page.at(0));
        assert!(unstamped(&self.page, 1) > 0, "held");
    }

    /// `call` waits for the queued table and is counted under `why`.
    fn waits(&self, why: &str, call: impl FnOnce()) {
        if unstamped(&self.page, 1) == 0 {
            self.queue();
        }
        let before = counter(&format!("wait.{why}"));
        call();
        assert_eq!(unstamped(&self.page, 1), 0, "{why}: not stamped");
        assert_eq!(counter(&format!("wait.{why}")), before + 1, "{why}");
    }

    /// `call` has nothing to wait for.
    fn passes(&self, what: &str, call: impl FnOnce()) {
        if unstamped(&self.page, 1) == 0 {
            self.queue();
        }
        call();
        assert!(unstamped(&self.page, 1) > 0, "{what}: waited for nothing");
    }

    fn end(self) {
        stamp_late::join();
        queue::HOLD.store(false, SeqCst);
        assert_eq!(counter("panicked"), 0);
        done(self.heap);
    }
}

fn location(resource: This, kind: u32, footprint: PlacedFootprint) -> CopyLocation {
    CopyLocation { resource, kind, footprint }
}

#[test]
fn every_copy_waits() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    let null = std::ptr::null();
    let (a, b) = (test_committed(ResourceDesc::sampled(28, 64, 64)), test_committed(ResourceDesc::sampled(28, 64, 64)));
    let buffer = test_committed(ResourceDesc::sampled(0, 65_536, 1).with_dimension(1).with_layout(1));
    let (whole, rows) = (PlacedFootprint::test_new(0, 0, 0, 0, 0, 0), PlacedFootprint::test_new(0, 28, 8, 8, 1, 256));
    let region = |dst: CopyLocation, src: CopyLocation| copy_vulkan::copy_texture_region_val(null, &dst, (0, 0, 0), &src, Some(&[0, 0, 0, 8, 8, 1]));
    held.waits("copy", || copy_images::copy_resource(null, a, b));
    held.waits("copy", || region(location(a, 0, whole), location(b, 0, whole)));
    held.waits("copy", || region(location(buffer, 1, rows), location(a, 0, whole)));
    held.waits("copy", || region(location(a, 0, whole), location(buffer, 1, rows)));
    held.end();
}

#[test]
fn a_clear_waits() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    let target = test_committed(ResourceDesc::sampled(28, 64, 64));
    let view = Box::new([0u64; 16]);
    crate::descriptor::create_rtv(std::ptr::null(), target, std::ptr::null(), view.as_ptr() as u64);
    let colour = victory_vulkan::stream::ClearValue::Color([0.0; 4]);
    held.waits("clear", || state::clear_target(std::ptr::null(), view.as_ptr() as u64, colour, Default::default()));
    held.end();
}

#[test]
fn a_target_waits_only_when_its_image_has_to_be_made() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    held.passes("an image that is there", || crate::target::attach::test_attach(true, || panic!("made")));
    held.waits("target", || crate::target::attach::test_attach(false, || assert_eq!(unstamped(&held.page, 1), 0, "before it is made")));
    held.end();
}

/// A `D3D12_TEXTURE_BARRIER` in a group, as the enhanced barrier call passes it.
fn enhanced(resource: This, access: [u32; 2]) {
    let mut texture = [0u32; 16];
    texture[2..4].copy_from_slice(&access);
    texture[6..8].copy_from_slice(&[resource as u64 as u32, (resource as u64 >> 32) as u32]);
    #[repr(C)]
    struct Group(u32, u32, *const u32);
    let group = Group(1, 1, texture.as_ptr());
    let _ = barrier_groups::enhanced_read(1, std::ptr::from_ref(&group).cast());
}

#[test]
fn a_barrier_waits_when_it_takes_a_depth_texture_in_or_out_of_unordered_access() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    let depth = test_committed(ResourceDesc::sampled(40, 64, 64).with_mips_and_flags(1, 0x2));
    let colour = test_committed(ResourceDesc::sampled(28, 64, 64));
    let legacy = |r: This, before: u64, after: u64| {
        barriers::record_barriers(std::ptr::null(), &[barriers::Barrier { kind: 0, flags: 0, first: r, second: before << 32, last: after }]);
    };
    held.waits("twin", || legacy(depth, 0x8, 0x40));
    held.waits("twin", || legacy(depth, 0x40, 0x8));
    held.passes("a colour texture", || legacy(colour, 0x8, 0x40));
    held.passes("no unordered access", || legacy(depth, 0x10, 0x40));
    held.waits("twin", || enhanced(depth, [0x10, 0x20]));
    held.passes("a colour texture", || enhanced(colour, [0x10, 0x20]));
    // The switch was turned off with the table still queued.
    held.waits("twin", || {
        late(Some(false));
        enhanced(depth, [0x20, 0x10]);
        late(Some(true));
    });
    held.end();
}

#[test]
fn memory_goes_only_after_the_tables_in_it_are_stamped() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    let len = 1 << 16;
    // SAFETY: a mapping of this test's own; the table is copied in before it is queued and unmapped after the wait.
    unsafe {
        let at = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        assert_ne!(at, libc::MAP_FAILED);
        std::ptr::copy_nonoverlapping(held.page.at(0) as *const u8, at.cast(), CELL * 32);
        table_fill::note_count(at as u64, CELL as u64);
        stamp_late::ensure(at as u64);
        assert!(stamp_late::waiting());
        // As `XMemVirtualFree`, `XMemMapPhysicalPages`, `VirtualProtect` begin.
        held.waits("unmap", crate::before_unmap);
        assert!(!stamp_late::waiting(), "nothing is left that would read the pages");
        assert_eq!(libc::munmap(at, len), 0);
    }
    queue::HOLD.store(false, SeqCst);
    late(Some(true));
    stamp_late::ensure(held.page.at(CELL));
    stamp_late::join();
    assert_eq!(unstamped(&held.page, 2), 0, "the helpers live");
    queue::HOLD.store(true, SeqCst);
    // The last release of an object with memory; not one before it.
    let texture = test_committed(ResourceDesc::sampled(28, 64, 64));
    crate::object::add_ref(texture);
    held.passes("not the last reference", || drop(crate::resource::test_release(texture)));
    held.waits("unmap", || drop(crate::resource::test_release(texture)));
    held.end();
}

#[test]
fn a_list_thrown_away_waits_at_its_reset_and_a_submitted_one_does_not() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    let list: This = Box::into_raw(create::boxed(0, std::ptr::null(), false)).cast_const().cast();
    crate::object::add_ref(list);
    let allocator: This = std::ptr::without_provenance(0x1000);
    let reset = || assert_eq!(create::reset(list, allocator, std::ptr::null()), 0);
    held.waits("reset", reset);
    // Submitted: its own tables were waited for then, these are another list's.
    execute::finish_deferred(&[list]);
    held.passes("a submitted list", reset);
    held.waits("reset", reset);
    held.waits("unmap", || drop(create::list_release(list)));
    held.end();
}

#[test]
fn a_table_whose_image_a_later_stamp_retired_is_stamped_again_at_the_join() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    stamp_late::join();
    let texture = (0..TEXTURES).map(|t| (TEX + (t << 16)) as usize);
    let answered = || matches!(table_shared::lookup(held.page.at(0), crate::frame::current()), table_shared::Lookup::Done);
    // A table that names a texture, not constants alone.
    let names_one = (3..40).any(|seed| {
        held.seed.set(seed);
        held.queue();
        stamp_late::join();
        texture.clone().for_each(table_shared::bump_key);
        !answered()
    });
    assert!(names_one);
    let look = |retire: &dyn Fn(usize)| {
        held.queue();
        stamp_late::settle(Why::Copy);
        assert!(answered());
        texture.clone().for_each(retire);
        assert!(!answered());
        *RAN.lock() = Some(Vec::new());
        stamp_late::join();
        (RAN.lock().take().unwrap(), answered())
    };
    // A stamp behind another thread, as a first write's.
    assert_eq!(look(&|key| queue::order::test_as_stamp(|| table_shared::bump_key(key))), (vec![held.page.at(0)], true));
    // The title's own retires, after the set: the table keeps what it names, as one stamped in place does.
    assert_eq!(look(&table_shared::bump_key), (vec![], false));
    // Once per retire.
    *RAN.lock() = Some(Vec::new());
    stamp_late::join();
    assert!(RAN.lock().take().unwrap().is_empty());
    held.end();
}

#[test]
fn a_first_write_lets_the_tables_other_threads_set_before_it_go_first() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    let elsewhere = |f: &(dyn Fn() + Sync)| std::thread::scope(|s| s.spawn(f).join().unwrap());
    // Held helpers: it gives up instead of hanging.
    let given_up = counter("first_write.given_up");
    elsewhere(&|| queue::order::test_as_stamp(stamp_late::before_first_write));
    assert_eq!(counter("first_write.given_up"), given_up + 1);
    assert!(unstamped(&held.page, 1) > 0);
    // A table set after it is not waited for.
    elsewhere(&|| {
        let waits = counter("first_write.waits");
        queue::order::test_as_stamp_at(1, stamp_late::before_first_write);
        assert_eq!(counter("first_write.waits"), waits);
    });
    // Outside a queued stamp there is nobody to wait for.
    stamp_late::before_first_write();
    assert!(unstamped(&held.page, 1) > 0);
    // One table is too few to wake a helper, so the wait does.
    queue::HOLD.store(false, SeqCst);
    for _ in 0..100 {
        elsewhere(&|| queue::order::test_as_stamp(stamp_late::before_first_write));
        if unstamped(&held.page, 1) == 0 {
            break;
        }
    }
    assert_eq!(unstamped(&held.page, 1), 0);
    held.end();
}

#[test]
fn a_thread_that_was_turned_off_stamps_after_what_others_queued() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    std::thread::scope(|s| {
        s.spawn(|| {
            late(Some(false));
            stamp_late::ensure(held.page.at(CELL));
        });
    });
    assert_eq!(unstamped(&held.page, 2), 0, "the queued one as well");
    assert!(!stamp_late::waiting());
    held.end();
}

#[test]
fn a_switch_flipped_at_random_leaves_the_same_bytes() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let (here, behind) = (Slots::low(PAGE + 1, 0x7b_0000_0000), Slots::low(PAGE + 1, 0x7b_0400_0000));
    let slots = TABLES * CELL;
    for seed in [0x61u64, 0x4321, 0xfeed_beef] {
        fresh();
        stream(seed, &heap, &here, |_| false, false);
        fresh();
        let before = counter("queued");
        // A list's worth of calls an arm.
        stream(seed, &heap, &behind, |n| (n / 23).wrapping_mul(0x9e37_79b9) >> 7 & 1 == 0, false);
        assert!(counter("queued") > before + 1000);
        assert!(bytes(&here, slots) == bytes(&behind, slots), "seed {seed:#x}: {}", first_difference(&here, &behind, slots));
    }
    assert_eq!(counter("panicked"), 0);
    done(heap);
}

#[test]
fn a_table_whose_stamp_panicked_is_stamped_at_the_join() {
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    stamp_late::PANIC_ON.store(held.page.at(0), SeqCst);
    let panicked = counter("panicked");
    stamp_late::settle(Why::Copy);
    assert_eq!(counter("panicked"), panicked + 1);
    assert!(unstamped(&held.page, 1) > 0 && !stamp_late::waiting(), "nobody hangs on it");
    stamp_late::join();
    assert_eq!(unstamped(&held.page, 1), 0);
    queue::HOLD.store(false, SeqCst);
    done(held.heap);
}

#[test]
fn a_table_is_stamped_under_the_switches_its_thread_had_at_the_set() {
    use victory_core::ab::live;
    let _serial = crate::test_serial::lock();
    let held = Held::new();
    stamp_late::join();
    live::set(live::Live::LowStamp, Some(0));
    live::latch();
    held.queue();
    // The flip; this thread's next list and the waiting thread are in the other arm already.
    live::set(live::Live::LowStamp, Some(1));
    std::thread::scope(|s| {
        s.spawn(|| {
            live::latch();
            stamp_late::join();
            assert_eq!(live::get(live::Live::LowStamp), Some(true), "it has its own back");
        });
    });
    assert_eq!(stamp_late::SAW_LOW.load(SeqCst), 0);
    live::latch();
    held.queue();
    stamp_late::join();
    assert_eq!(stamp_late::SAW_LOW.load(SeqCst), 1);
    held.end();
}
