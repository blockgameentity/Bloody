//! The memo for records of table entries (kind 0, views of resource objects): never a stamp the
//! whole path would not write, after a release, a retire, a remap or the frame's end.

use super::*;
use super::super::stamp::stamp_slot;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};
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

fn addr_of(slot: u64) -> u64 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 16) as *const u64).read() }
}

fn word6(slot: u64) -> u32 {
    // SAFETY: a 32-byte slot.
    unsafe { ((slot + 24) as *const u32).read() }
}

struct On;
impl On {
    fn new() -> Self {
        TEST_ON.with(|t| t.set(Some(true)));
        TEST_KIND0.with(|t| t.set(Some(true)));
        clear();
        On
    }
}
impl Drop for On {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        TEST_KIND0.with(|t| t.set(None));
        clear();
    }
}

fn delta(before: &[u64; N], c: C) -> u64 {
    totals()[c as usize] - before[c as usize]
}

#[test]
fn a_remembered_resource_buffer_view_is_not_served_after_the_release() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let buf = crate::resource::test_buffer(4096);
    let ptr = crate::resource::buffer_bytes(buf).expect("a buffer").0 as u64;
    // A committed buffer's bytes are a mirrored heap's: the device address is the mirror's.
    let dev = crate::resource::device_address_of(ptr);
    assert_ne!(dev, 0);
    let s = Slots::new(4);
    let (sa, sb, sc) = (s.at(0), s.at(1), s.at(2));
    for at in [sa, sb, sc] {
        crate::descriptor::test_record(at, View::Shader(buf as usize, None));
    }
    assert_eq!(stamp_slot(sa), Stamp::Done);
    assert_eq!(addr_of(sa), dev);
    let before = totals();
    assert_eq!(stamp_slot(sb), Stamp::Done);
    assert_eq!(addr_of(sb), dev, "the remembered address");
    assert_eq!(delta(&before, C::Kind0Hit), 1, "answered by the memo");
    // The title releases the buffer: its views' entry is freed, and a slot that still holds the
    // old record stamps nothing (as the whole stamp: no view).
    crate::descriptor::forget(buf as usize);
    assert_eq!(stamp_slot(sc), Stamp::Nothing);
    assert_eq!(addr_of(sc), 0, "no address written for a released resource");
    assert_eq!(delta(&before, C::MissEntry), 1);
    // A new view of it takes a new entry and is stamped (and remembered) again.
    let sd = s.at(3);
    crate::descriptor::test_record(sd, View::Shader(buf as usize, None));
    assert_eq!(stamp_slot(sd), Stamp::Done);
    assert_eq!(addr_of(sd), dev);
    crate::descriptor::forget(buf as usize);
}

#[test]
fn a_remembered_resource_texture_holds_until_retired_remapped_or_the_frame_ends() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let desc = ResourceDesc::sampled(28, 64, 64);
    let tex = crate::resource::test_committed(desc);
    let key = tex as usize;
    let mem = crate::resource::texture_memory(tex).map(|(p, d)| (p as usize, d));
    let seed = |slot: u32| crate::pipeline::vulkan::test_seed_sampled_slot_with(key, Plane::Default, 0, slot, mem);
    seed(77);
    let s = Slots::new(8);
    for i in 0..8 {
        crate::descriptor::test_record(s.at(i), View::Shader(key, None));
    }
    assert_eq!(stamp_slot(s.at(0)), Stamp::Done);
    assert_eq!(word6(s.at(0)) & 0xffff, 77, "the bound slot");
    let stamped = word6(s.at(0));
    // Its slot is forgotten without a retire: the memo still answers (which shows it is used).
    crate::pipeline::vulkan::forget_texture_slots(key);
    let before = totals();
    assert_eq!(stamp_slot(s.at(1)), Stamp::Done);
    assert_eq!(word6(s.at(1)), stamped);
    assert_eq!(delta(&before, C::Kind0Hit), 1);
    // A retire of the key: the whole stamp, which finds no slot (no device here: 0).
    super::super::table_shared::bump_key(key);
    stamp_slot(s.at(2));
    assert_eq!(word6(s.at(2)), 0, "not the retired image's slot");
    assert_eq!(delta(&before, C::MissKey), 1);
    // No slot is not remembered: bound again, the next stamp finds it.
    seed(78);
    stamp_slot(s.at(3));
    assert_eq!(word6(s.at(3)) & 0xffff, 78);
    // The memory under it changes (a remap): dirty, so the whole stamp takes the stale mark.
    let ptr = mem.expect("a texture").0 as u64;
    crate::target::test_mark_uploaded(key, ptr, 64 * 64 * 4, &desc);
    // Really new bytes: the content gate (`VICTORY_CONTENT_GATE`) keeps an image whose bytes did not change.
    unsafe { std::ptr::write_bytes(ptr as *mut u8, 0x5a, 4096) };
    assert!(crate::target::memory_changed(ptr, ptr + 4096) > 0);
    std::thread::sleep(std::time::Duration::from_millis(60)); // past the dirty quiet time (`target::dirty`)
    stamp_slot(s.at(4));
    assert_eq!(word6(s.at(4)), 0, "a remapped texture's old slot is not served");
    assert!(!crate::target::is_dirty(key), "the mark was taken by the whole stamp");
    // (What that retire does for a key with an image; the test made none.)
    super::super::table_shared::bump_key(key);
    // A new frame: the first stamp goes the whole way.
    seed(79);
    stamp_slot(s.at(5));
    assert_eq!(word6(s.at(5)) & 0xffff, 79);
    crate::pipeline::vulkan::forget_texture_slots(key);
    crate::frame::test_advance();
    stamp_slot(s.at(6));
    assert_eq!(word6(s.at(6)), 0, "next frame: looked up");
    crate::descriptor::forget(key);
}

#[test]
fn a_mapped_texture_and_a_storage_texture_are_never_remembered() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let desc = ResourceDesc::sampled(28, 32, 32);
    let tex = crate::resource::test_committed(desc);
    let key = tex as usize;
    let mem = crate::resource::texture_memory(tex).map(|(p, d)| (p as usize, d));
    crate::pipeline::vulkan::test_seed_sampled_slot_with(key, Plane::Default, 0, 91, mem);
    crate::target::note_mapped(key);
    let s = Slots::new(4);
    crate::descriptor::test_record(s.at(0), View::Shader(key, None));
    crate::descriptor::test_record(s.at(1), View::Shader(key, None));
    crate::descriptor::test_record(s.at(2), View::Unordered(key, 0, None));
    crate::descriptor::test_record(s.at(3), View::Unordered(key, 0, None));
    let before = totals();
    for i in 0..4 {
        stamp_slot(s.at(i));
    }
    assert_eq!(delta(&before, C::Kind0Hit), 0, "the CPU writes a mapped texture; a storage bind is never skipped");
    assert_eq!(delta(&before, C::Fill), 0);
    crate::pipeline::vulkan::forget_texture_slots(key);
    crate::descriptor::forget(key);
}
