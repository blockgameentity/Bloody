use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::{Duration, Instant};

use super::super::{resource_release, test_buffer, test_texture_2d, texture_memory};
use super::*;
use crate::descriptor::live::pinned_view_of_record;
use crate::descriptor::{View, record_at, test_record};

/// The record of a view of `texture`, written to a slot of its own.
fn record_of(view: View) -> [u32; 3] {
    let mut slot = [0u64; 4];
    let at = slot.as_mut_ptr() as u64;
    test_record(at, view);
    record_at(at).expect("a record")
}

/// A release of some other resource: what frees the ones a pin outlived.
fn release_another() {
    assert_eq!(resource_release(test_buffer(0x100)), 0);
}

/// Fails when the last release frees at once. The release runs on the thread that holds the pin, as one from inside
/// a stamp would: if it waited for the pin, this would hang.
#[test]
fn a_pinned_texture_outlives_its_release_and_is_freed_by_a_later_one() {
    let _serial = crate::test_serial::lock();
    let tex = test_texture_2d(64, 32, 28);
    let key = tex as usize;
    let (freed, found) = (test_freed(key), FOUND_PINNED.load(SeqCst));
    let words = record_of(View::Shader(key, None));
    let (view, buffers, pin) = pinned_view_of_record(words).expect("a live view");
    let pin = pin.expect("a texture is pinned");
    assert_eq!((view, buffers), (View::Shader(key, None), [None, None]));

    assert_eq!(resource_release(tex), 0, "the title sees its last reference go");
    assert!(pinned_view_of_record(words).is_none(), "no new pin after the release");
    assert_eq!(FOUND_PINNED.load(SeqCst), found + 1);
    release_another();
    assert_eq!(test_freed(key), freed, "freed under a pin");
    let (at, desc) = texture_memory(pin.0).expect("still a texture");
    assert_eq!((desc.width, desc.height), (64, 32));
    assert_eq!(pin.desc(), desc);
    // SAFETY: the pin keeps the texture's memory.
    assert_eq!(unsafe { at.cast::<u32>().read_volatile() }, 0);

    drop(pin);
    assert_eq!(test_freed(key), freed, "the pin's holder does not call the title's allocator");
    release_another();
    assert_eq!(test_freed(key), freed + 1);
    // Not by the count of another round: the next buffer may be made, and freed, at the address just given back.
    assert!(!DEFERRED.lock().contains(&key), "once: nothing left to free");
}

#[test]
fn a_texture_no_longer_pinned_is_freed_by_its_own_release() {
    let _serial = crate::test_serial::lock();
    let tex = test_texture_2d(16, 16, 28);
    let key = tex as usize;
    let freed = test_freed(key);
    let words = record_of(View::Unordered(key, 0, None));
    let (one, two) = (pinned_view_of_record(words), pinned_view_of_record(words));
    drop(one);
    drop(two);
    assert_eq!(resource_release(tex), 0);
    assert_eq!(test_freed(key), freed + 1);
}

#[test]
fn a_buffer_is_not_pinned() {
    let _serial = crate::test_serial::lock();
    let buffer = test_buffer(0x400);
    let (_, buffers, pin) = pinned_view_of_record(record_of(View::Shader(buffer as usize, None))).expect("a live view");
    assert!(pin.is_none() && buffers[0].is_some(), "its range was read under the lock");
    assert!(Pin::texture(std::ptr::null()).is_none());
    assert_eq!(resource_release(buffer), 0);
}

/// What the pinned stamp keeps under the address after the release retired it is gone before the address can be
/// another resource's.
#[test]
fn an_image_made_under_a_pin_is_retired_before_the_free() {
    let _serial = crate::test_serial::lock();
    let tex = test_texture_2d(64, 64, 28);
    let (_, _, pin) = pinned_view_of_record(record_of(View::Shader(tex as usize, None))).expect("a live view");
    let pin = pin.expect("a texture is pinned");
    assert_eq!(resource_release(tex), 0);
    let (at, desc) = texture_memory(pin.0).expect("still a texture");
    crate::target::test_mark_uploaded(tex as usize, at as u64, 64 * 64 * 4, &desc);
    assert!(crate::target::made_from_memory(tex));
    drop(pin);
    release_another();
    assert!(!crate::target::made_from_memory(tex), "a new resource at this address would find the old image");
}

/// Threads that pin a texture and read it after the lock, against one that releases it meanwhile. Width, height and
/// the first word of the memory agree, so an answer from freed or reused memory shows.
#[test]
fn readers_with_a_pin_race_releases() {
    let _serial = crate::test_serial::lock();
    let from = FREED.lock().len();
    let record = Arc::new(AtomicU64::new(0));
    let pinned = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..4)
        .map(|_| {
            let (record, pinned, done) = (Arc::clone(&record), Arc::clone(&pinned), Arc::clone(&done));
            std::thread::spawn(move || {
                while !done.load(SeqCst) {
                    let packed = record.load(SeqCst);
                    let words = [u32::from_le_bytes(*b"vVIE"), packed as u32, (packed >> 32) as u32];
                    let Some((_, _, pin)) = (packed != 0).then(|| pinned_view_of_record(words)).flatten() else {
                        std::hint::spin_loop();
                        continue;
                    };
                    let pin = pin.expect("a texture is pinned");
                    let freed = test_freed(pin.0 as usize);
                    pinned.fetch_add(1, SeqCst);
                    // The release runs about now.
                    for _ in 0..500 {
                        std::hint::spin_loop();
                    }
                    let desc = pin.desc();
                    let (at, _) = texture_memory(pin.0).expect("a texture");
                    // SAFETY: the pin keeps the texture's memory.
                    let first = unsafe { at.cast::<u64>().read_volatile() };
                    assert_eq!((desc.width, first), (u64::from(desc.height), desc.width));
                    assert_eq!(test_freed(pin.0 as usize), freed, "freed under a pin");
                }
            })
        })
        .collect();
    let mut made: HashMap<usize, usize> = HashMap::new();
    for k in 0..512u32 {
        let side = 16 * (1 + k % 7);
        let tex = test_texture_2d(u64::from(side), side, 28);
        let (at, _) = texture_memory(tex).expect("a texture");
        // SAFETY: the texture's own memory, at least 16 x 16 x 4 bytes; nobody else has it yet.
        unsafe { at.cast_mut().cast::<u64>().write_volatile(u64::from(side)) };
        *made.entry(tex as usize).or_default() += 1;
        let [_, i, generation] = record_of(View::Shader(tex as usize, None));
        let before = pinned.load(SeqCst);
        record.store(u64::from(i) | u64::from(generation) << 32, SeqCst);
        let until = Instant::now() + Duration::from_millis(20);
        while pinned.load(SeqCst) == before && Instant::now() < until {
            std::hint::spin_loop();
        }
        assert_eq!(resource_release(tex), 0);
    }
    done.store(true, SeqCst);
    for r in readers {
        r.join().expect("a reader");
    }
    assert!(pinned.load(SeqCst) > 0);
    release_another();
    let freed = FREED.lock()[from..].to_vec();
    for (key, times) in made {
        // (The buffer of `release_another` may have had the address of one.)
        assert!(freed.iter().filter(|&&k| k == key).count() >= times, "a texture was never freed");
    }
}

/// A resource was 1,848 bytes: a mirrored heap's `Buffer` holds its device's function table, by value (1,640 bytes) until
/// 2026-12-27, and `Backing` has the room for it inline whether the resource is mirrored or only placed in a heap.
#[test]
fn a_resource_takes_216_bytes_and_the_counter_follows_it() {
    let _serial = crate::test_serial::lock();
    assert_eq!(size_of::<Resource>(), 1848 - 1632);
    let read = || {
        let mut out = Vec::new();
        fields(&mut out);
        let of = |name: &str| out.iter().find(|(n, _)| n == name).unwrap().1;
        (of("resource.live"), of("resource.live_bytes"))
    };
    let before = read().0;
    let buffer = test_buffer(0x100);
    assert_eq!(read(), (before + 1, (before + 1) * 216));
    assert_eq!(resource_release(buffer), 0);
    assert_eq!(read().0, before);
}
