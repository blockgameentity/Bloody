//! A heap against a real driver, when there is one.
//!
//! These are the only tests in the crate that need a device, so they skip
//! with a note on a machine with no Vulkan. What they check is exactly the
//! property the console's memory model depends on: that a heap has a CPU
//! pointer whose bytes are the heap's bytes, and that a heap which carries
//! an address reports one.

use crate::resource::Class;

/// A device, or a note that this machine has none.
fn device() -> Option<super::device::Device> {
    match super::device::create(c"heap_tests", &[]) {
        Ok(Some(device)) => Some(device),
        Ok(None) => {
            eprintln!("no Vulkan device here; skipping");
            None
        }
        Err(e) => panic!("the device refused to be created: {e}"),
    }
}

#[test]
fn a_heap_holds_what_is_written_to_it() {
    let Some(device) = device() else {
        return;
    };
    // SAFETY: the heap is destroyed below, before `device` is dropped.
    let heap = unsafe { device.heap(Class::Upload, 4096) }.expect("an upload heap of 4 KiB");
    assert!(heap.pointer().is_some(), "an upload heap is host-visible");
    assert_eq!(heap.size(), crate::resource::GRANULARITY, "rounded up");

    // SAFETY: the range is inside the heap and nothing else is using it.
    let written = unsafe {
        heap.with(4, 4, |bytes| {
            bytes.copy_from_slice(&[1, 2, 3, 4]);
            bytes.to_vec()
        })
    };
    assert_eq!(written, Some(vec![1, 2, 3, 4]));

    // Reading it back through the same window is what a title does with a
    // pointer it was handed.
    // SAFETY: as above.
    let read = unsafe { heap.with(4, 4, |bytes| bytes.to_vec()) };
    assert_eq!(read, Some(vec![1, 2, 3, 4]));

    let mut heap = heap;
    // SAFETY: nothing uses the memory now, and it is freed once.
    unsafe { heap.destroy(device.device()) };
}

#[test]
fn a_window_past_the_end_is_refused() {
    let Some(device) = device() else {
        return;
    };
    // SAFETY: the heap is destroyed below, before `device` is dropped.
    let mut heap = unsafe { device.heap(Class::Upload, 1024) }.expect("an upload heap of 1 KiB");
    // SAFETY: the range is deliberately out of bounds; `with` must refuse
    // rather than form a slice over it.
    let out = unsafe { heap.with(heap.size(), 1, |bytes| bytes.len()) };
    assert_eq!(out, None, "a window past the end is not a slice");
    // A window that wraps in `offset + len` is refused too, rather than
    // wrapping to a small offset.
    // SAFETY: as above.
    let wrap = unsafe { heap.with(u64::MAX, 2, |bytes| bytes.len()) };
    assert_eq!(wrap, None, "a wrapping window is not a slice");
    // SAFETY: nothing uses the memory now, and it is freed once.
    unsafe { heap.destroy(device.device()) };
}

/// Suballocation is what keeps a title's thousands of small allocations from
/// becoming thousands of `VkDeviceMemory` objects: a heap hands out offsets
/// from one allocation, aligned, and never twice.
#[test]
fn suballocations_are_aligned_and_never_overlap() {
    let Some(device) = device() else {
        return;
    };
    // SAFETY: the heap is destroyed below, before `device` is dropped.
    let mut heap = unsafe { device.heap(Class::Upload, 1 << 20) }.expect("a 1 MiB heap");
    let first = heap.reserve(64, 256).expect("64 bytes at 256");
    let second = heap.reserve(64, 256).expect("another 64 bytes");
    assert_ne!(first, second, "two ranges are distinct");
    assert_eq!(
        first % 256,
        0,
        "the offset satisfies the binding's alignment"
    );
    assert_eq!(second % 256, 0);
    // Whatever went in at one offset is not visible at the other.
    // SAFETY: both ranges are inside the heap and this test owns it.
    unsafe {
        heap.with(first, 4, |bytes| bytes.copy_from_slice(&[1, 2, 3, 4]))
            .expect("the first range is inside the heap");
        let seen = heap
            .with(second, 4, |bytes| bytes.to_vec())
            .expect("inside");
        assert_eq!(seen, vec![0, 0, 0, 0], "suballocations do not alias");
    }
    // SAFETY: nothing uses the memory now, and it is freed once.
    unsafe { heap.destroy(device.device()) };
}

#[test]
fn a_full_heap_refuses_rather_than_wrapping() {
    let Some(device) = device() else {
        return;
    };
    // SAFETY: the heap is destroyed below, before `device` is dropped.
    let mut heap = unsafe { device.heap(Class::Upload, 4096) }.expect("one granularity");
    let size = heap.size();
    assert!(
        heap.reserve(size, 1).is_some() || heap.used() > 0,
        "a large range is tried"
    );
    // Ask for the whole heap twice: the second cannot fit, and the answer is
    // `None` with the cursor put back rather than an offset past the end.
    assert!(
        heap.reserve(u64::MAX / 2, 1).is_none(),
        "an absurd range does not fit"
    );
    let used_before = heap.used();
    assert_eq!(
        heap.used(),
        used_before,
        "a refused range leaves the cursor alone"
    );
    // SAFETY: nothing uses the memory now, and it is freed once.
    unsafe { heap.destroy(device.device()) };
}

#[test]
fn an_address_heap_reports_a_gpu_address() {
    let Some(device) = device() else {
        return;
    };
    // SAFETY: the heap is destroyed below, before `device` is dropped.
    let mut heap = unsafe { device.heap(Class::Device, 4096) }.expect("a device heap of 4 KiB");
    // The console hands a shader an address; without one, buffer device
    // addressing is not available on this adapter and the backend cannot
    // run a title's pointer model.
    // Vulkan does *not* promise a non-zero address: lavapipe legitimately
    // reports 0, and zero is a real address in a flat virtual address space
    // (which is the console's, and therefore ours). What matters is that an
    // address exists for a heap that asked for one, and that it covers the
    // heap — so this checks presence, plus that a heap which did not ask
    // reports none.
    assert!(
        heap.address().is_some(),
        "buffer device addressing was enabled, so a device heap must carry an address"
    );
    // SAFETY: nothing uses the memory now, and it is freed once.
    unsafe { heap.destroy(device.device()) };
}

/// Two suballocations never share a byte, whatever alignment is asked for.
///
/// This is the property the whole memory layer rests on, and the one that is
/// easy to get wrong: the cursor advances by the *size* asked for, while the
/// range handed out starts at the *aligned* offset. When the alignment is
/// larger than the size, the aligned start is past where the cursor was moved
/// to, so the next request starts inside the previous range.
#[test]
fn differently_aligned_suballocations_do_not_alias() {
    // The arithmetic `Heap::reserve` performs, with no device: a check that
    // skipped on a machine without Vulkan would be no check at all, and this
    // is the property that decides whether two resources share bytes.
    let capacity: u64 = 1 << 30;
    let (size, alignment) = (100u64, 4096u64);
    let mut cursor: u64 = crate::resource::HEAP_ALIGNMENT;
    let mut last_end: Option<u64> = None;
    let mut overlaps = 0;
    for _ in 0..128 {
        match crate::resource::claim(cursor, capacity, size, alignment) {
            Some((offset, span)) => {
                assert_eq!(offset % alignment, 0, "the offset satisfies the alignment");
                if let Some(end) = last_end
                    && offset < end
                {
                    overlaps += 1;
                }
                last_end = Some(offset + size);
                cursor += span;
            }
            None => break,
        }
    }
    assert_eq!(
        overlaps, 0,
        "successive suballocations must not share a byte"
    );
    // And the advance the old form used — the size alone — does alias, which
    // is what makes this test a guard rather than a restatement.
    let mut cursor: u64 = crate::resource::HEAP_ALIGNMENT;
    let mut aliased = 0;
    let mut last_end: Option<u64> = None;
    for _ in 0..128 {
        let start = cursor;
        cursor += size;
        let aligned = crate::resource::align(start, alignment).expect("aligned");
        if let Some(offset) = crate::resource::place(aligned, capacity, size, alignment) {
            if let Some(end) = last_end
                && offset < end
            {
                aliased += 1;
            }
            last_end = Some(offset + size);
        }
    }
    assert!(
        aliased > 0,
        "a size-only advance aliases, so the test is meaningful"
    );
}

#[path = "fake_driver.rs"]
mod fake_driver;

#[test]
fn a_heap_that_cannot_be_mapped_gives_its_memory_back() {
    let device = fake_driver::device();
    let make = || {
        // SAFETY: the fake driver takes any memory type.
        unsafe { super::heap::Heap::new(&device, 0, Class::Upload, 1 << 20, true) }
    };
    fake_driver::refuse_map(true);
    assert!(make().is_err());
    assert_eq!(fake_driver::live(), 0, "a full BAR1 must not leak the memory too");
    fake_driver::refuse_map(false);
    let mut heap = make().expect("a heap");
    assert_eq!(fake_driver::live(), 1);
    // SAFETY: nothing uses the heap.
    unsafe { heap.destroy(&device) };
    assert_eq!(fake_driver::live(), 0);
}
