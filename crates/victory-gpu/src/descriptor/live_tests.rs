use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::super::batch::Slim;
use super::super::batch_memo::resolve_records_with;
use super::*;
use crate::resource::{buffer_bytes, test_buffer};

fn release(object: This) {
    crate::object::slot::<extern "win64" fn(This) -> u32>(object, 0x10)(object);
}

fn range(r: usize) -> Option<(u64, u64)> {
    buffer_bytes(r as This).map(|(at, len)| (at as u64, len))
}

#[test]
fn a_view_comes_with_its_buffers_until_one_is_released() {
    let _serial = crate::test_serial::lock();
    let mut heap = [0u64; 8];
    let at = heap.as_mut_ptr() as u64;
    let (res, counter) = (test_buffer(0x400), test_buffer(0x100));
    create_uav(std::ptr::null(), res, counter, std::ptr::null(), at);
    let (view, buffers) = view_and_buffers(at).expect("a live view");
    assert_eq!(view, View::Unordered(res as usize, counter as usize, None));
    assert_eq!(buffers, [range(res as usize), range(counter as usize)]);
    assert!(buffers.iter().all(Option::is_some));
    assert_eq!(buffers_of(&view), buffers);
    release(counter);
    assert_eq!(view_and_buffers(at), None);
    assert_eq!(buffers_of(&view), [None, None], "a view kept past the release reads nothing");
    release(res);
    assert_eq!(view_and_buffers_of_record([0; 3]), None);
}

static SLOT: AtomicU64 = AtomicU64::new(0);
static WATCHED: AtomicUsize = AtomicUsize::new(0);
/// 0: not asked, 1: the view was gone, 2: it was still there.
static SEEN: AtomicUsize = AtomicUsize::new(0);

fn look(object: usize) {
    if object == WATCHED.load(SeqCst) {
        SEEN.store(if view(SLOT.load(SeqCst)).is_none() { 1 } else { 2 }, SeqCst);
    }
}

/// Fails when `forget` runs from `Drop`: the view could then still be read while the exclusive `Box` exists.
#[test]
fn a_released_resource_has_no_view_before_its_box_is_made() {
    let _serial = crate::test_serial::lock();
    let mut heap = [0u64; 4];
    let at = heap.as_mut_ptr() as u64;
    let res = test_buffer(0x400);
    create_uav(std::ptr::null(), res, std::ptr::null(), std::ptr::null(), at);
    assert!(view(at).is_some());
    SLOT.store(at, SeqCst);
    WATCHED.store(res as usize, SeqCst);
    crate::object::BEFORE_BOX.set(Some(look));
    release(res);
    crate::object::BEFORE_BOX.set(None);
    assert_eq!(SEEN.load(SeqCst), 1, "the view outlived the shared borrow of its resource");
}

/// A release on another thread cannot finish while a reader is between the view and its resource.
#[test]
fn a_release_waits_for_a_reader_of_the_resource() {
    let _serial = crate::test_serial::lock();
    let mut heap = [0u64; 4];
    let at = heap.as_mut_ptr() as u64;
    let res = test_buffer(0x400) as usize;
    create_uav(std::ptr::null(), res as This, std::ptr::null(), std::ptr::null(), at);
    let expected = range(res);
    let words = record_at(at).expect("a record");
    let (started, freed) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|s| {
        let (_, buffers) = read_live(words, |view| {
            s.spawn(|| {
                started.store(true, SeqCst);
                release(res as This);
                freed.store(true, SeqCst);
            });
            while !started.load(SeqCst) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(50));
            assert!(!freed.load(SeqCst), "freed under a reader");
            read_buffers(view)
        })
        .expect("a live view");
        assert_eq!(buffers, [expected, None]);
    });
    assert!(freed.load(SeqCst));
    assert_eq!(view_and_buffers_of_record(words), None);
}

/// Readers of both kinds against a thread that releases what they read. The counter is always 0x100 longer than
/// the resource, so an answer from freed or reused memory shows.
#[test]
fn readers_race_releases() {
    let _serial = crate::test_serial::lock();
    let record = Arc::new(AtomicU64::new(0));
    let reads = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let check = |[a, b]: Bufs| {
        let ((a, la), (b, lb)) = (a.expect("the resource"), b.expect("the counter"));
        assert!(a != 0 && b != 0);
        assert!(la >= 0x1000 && la % 0x1000 == 0, "{la:#x}");
        assert_eq!(lb, la + 0x100);
    };
    let readers: Vec<_> = (0..4)
        .map(|n| {
            let (record, reads, done) = (Arc::clone(&record), Arc::clone(&reads), Arc::clone(&done));
            std::thread::spawn(move || {
                while !done.load(SeqCst) {
                    let packed = record.load(SeqCst);
                    if packed == 0 {
                        std::hint::spin_loop();
                        continue;
                    }
                    let words = [VIEW_TAG, packed as u32, (packed >> 32) as u32];
                    let found = if n % 2 == 0 {
                        view_and_buffers_of_record(words).map(|(_, b)| b)
                    } else {
                        let mut out = SmallVec::new();
                        resolve_records_with(false, &[words], &mut out, |s| match *s {
                            Slim::Unordered(r, c) => [range(r), range(c)],
                            _ => [None, None],
                        });
                        out[0].map(|(_, b)| b)
                    };
                    if let Some(b) = found {
                        check(b);
                        reads.fetch_add(1, SeqCst);
                    }
                }
            })
        })
        .collect();
    let mut heap = [0u64; 4];
    let at = heap.as_mut_ptr() as u64;
    for k in 0..512u64 {
        let len = 0x1000 * (1 + k % 7);
        let (res, counter) = (test_buffer(len), test_buffer(len + 0x100));
        create_uav(std::ptr::null(), res, counter, std::ptr::null(), at);
        let [_, i, generation] = record_at(at).expect("a record");
        let before = reads.load(SeqCst);
        record.store(u64::from(i) | u64::from(generation) << 32, SeqCst);
        // Release under the readers' hands: the record stays published.
        let until = Instant::now() + Duration::from_millis(20);
        while reads.load(SeqCst) == before && Instant::now() < until {
            std::hint::spin_loop();
        }
        let (first, second) = if k % 2 == 0 { (res, counter) } else { (counter, res) };
        release(first);
        release(second);
    }
    done.store(true, SeqCst);
    for r in readers {
        r.join().expect("a reader");
    }
    assert!(reads.load(SeqCst) > 0);
}
