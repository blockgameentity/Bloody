use super::super::test_books::{IN_BOOKS, books};
use super::*;

/// The title wrote the pages of a guarded texture through another view
/// of them: the fault at that view is the guard's to see, and the
/// guarded view's next check reports the pages written.
#[test]
pub(super) fn a_write_through_another_view_is_reported_at_the_guarded_one() {
    const SIZE: usize = 2 * BLOCK;
    let (section, guarded, other) = two_views(SIZE);
    let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
    // The first check takes it in (and every view of its pages).
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    // Writing through the other view faults into the handler, which
    // opens that view and the guarded one: the next check sees it.
    // SAFETY: the second view, read-write once the handler has opened it.
    unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
    assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
    assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
    drop_views(section, &[guarded, other], SIZE);
}

/// A view of guarded pages is mapped anew: it is writable, so the
/// guarded view checks its pages again (and guards the new view).
#[test]
fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
    const SIZE: usize = 2 * BLOCK;
    let (section, guarded, other) = two_views(SIZE);
    let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    title_memory_remapped(other, SIZE);
    crate::inplace::title_memory_view(other, SIZE, section, 0);
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
    drop_views(section, &[guarded, other], SIZE);
}

/// A view the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`): a
/// placeholder to the host. It is guarded in the books, on its own and
/// as another view of a guarded page, so that both it and that view come
/// clean; a write told of at it, or through the other view, is reported
/// at both; and made a view of the host's, it and the other view count
/// as written, and it is guarded as any view from then on.
#[test]
fn a_view_in_the_books_alone_is_guarded_there() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile,
        VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const SIZE: usize = 2 * BLOCK;
    books();
    // SAFETY: a fresh placeholder of two blocks, and a pagefile section
    // of two with one view of the host's.
    let (soft, section, real) = unsafe {
        let soft = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            SIZE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(soft, 0);
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            SIZE as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let real = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
        assert_ne!(real, 0);
        (soft, section, real)
    };
    // As the runtime tells of them: the one in the books first known as
    // such, then told of as mapped.
    IN_BOOKS.lock().push((soft, SIZE, 0));
    title_memory_remapped(soft, SIZE);
    crate::inplace::title_memory_view(soft, SIZE, section as usize, 0);
    title_memory_remapped(real, SIZE);
    crate::inplace::title_memory_view(real, SIZE, section as usize, 0);
    let blocks = |at: usize| vec![at / BLOCK, at / BLOCK + 1];
    let block = |at: usize, k: usize| vec![at / BLOCK + k];
    let none = Some(Vec::new());
    // Guarded in the books: told once, then clean, with the host never
    // asked to protect the placeholder (which it refuses).
    assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
    assert_eq!(guard(soft, soft + SIZE), none);
    assert!(
        guards()
            .absent
            .range(soft / BLOCK..soft / BLOCK + 2)
            .next()
            .is_none(),
        "there, as far as the title goes"
    );
    // The view of the host's comes clean beside it.
    assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
    assert_eq!(guard(real, real + SIZE), none);
    assert_eq!(guard(soft, soft + SIZE), none);
    assert!(!writable(real));
    // A write through the view of the host's: reported at both.
    // SAFETY: the view, read-write once the handler has opened it.
    unsafe { ((real + BLOCK + 8) as *mut u8).write_volatile(1) };
    assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 1)));
    assert_eq!(guard(real, real + SIZE), Some(block(real, 1)));
    assert_eq!(guard(soft, soft + SIZE), none);
    assert_eq!(guard(real, real + SIZE), none);
    // A write the runtime tells of at the view in its books (bytes
    // DirectStorage put into the pages): reported at both.
    writing(soft, BLOCK);
    assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
    assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
    assert_eq!(guard(real, real + SIZE), none);
    assert_eq!(guard(soft, soft + SIZE), none);
    // The title's CPU touched it: the runtime maps it, read-write, and
    // tells. Both views count as written, whatever was written.
    // SAFETY: the placeholder takes a view of the section.
    let view = unsafe {
        MapViewOfFile3(
            section,
            GetCurrentProcess(),
            soft as *const _,
            0,
            SIZE,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(view.Value as usize, soft);
    IN_BOOKS.lock().retain(|view| view.0 != soft);
    title_memory_made_real(soft, SIZE);
    assert!(writable(soft));
    assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
    assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
    assert_eq!(guard(real, real + SIZE), none);
    // A view as any other now: read-only by our hand, and a write
    // through it faults and is reported at both.
    assert!(!writable(soft));
    // SAFETY: the view, read-write once the handler has opened it.
    unsafe { ((soft + 8) as *mut u8).write_volatile(2) };
    assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
    assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
    // SAFETY: the bytes went into the section's page.
    assert_eq!(unsafe { ((real + 8) as *const u8).read_volatile() }, 2);
    for at in [soft, real] {
        title_memory_remapped(at, SIZE);
        // SAFETY: our views.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: at as *mut _,
            })
        };
    }
    // SAFETY: the section's last reference.
    unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
}

/// A write of the runtime's own, told at one view of the pages
/// (`writing`): the other views' next checks report the pages written.
#[test]
fn a_write_told_at_one_view_is_reported_at_the_others() {
    const SIZE: usize = 2 * BLOCK;
    let (section, guarded, other) = two_views(SIZE);
    let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    writing(other + BLOCK, BLOCK);
    assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
    assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
    // Half a page and the next: both blocks, not just the first's.
    writing(other + BLOCK / 2, BLOCK);
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    drop_views(section, &[guarded, other], SIZE);
}

/// Both views of the pages are checked, each for a copy of its own
/// (the title shows one physical page at several addresses, and each
/// address has its host copy): a write through either is reported at
/// both, whichever is checked first. Guarding the pages for the first
/// view's check must not note the second view clean, or its copy would
/// keep the bytes from before the write.
#[test]
pub(super) fn a_write_is_reported_at_every_checked_view() {
    const SIZE: usize = 2 * BLOCK;
    let (section, one, two) = two_views(SIZE);
    let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
    assert_eq!(
        guard(one, one + SIZE),
        Some(vec![pages(one, 0), pages(one, 1)])
    );
    assert_eq!(
        guard(two, two + SIZE),
        Some(vec![pages(two, 0), pages(two, 1)]),
        "the second view's first check"
    );
    assert_eq!(
        guard(one, one + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    assert_eq!(
        guard(two, two + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    // SAFETY: the second view, read-write once the handler has opened it.
    unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
    assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
    assert_eq!(
        guard(two, two + SIZE),
        Some(vec![pages(two, 1)]),
        "written through this view, checked second"
    );
    // SAFETY: the first view, as above.
    unsafe { ((one + 8) as *mut u8).write(1) };
    assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
    assert_eq!(
        guard(one, one + SIZE),
        Some(vec![pages(one, 0)]),
        "written through this view, checked second"
    );
    assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
    assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
    drop_views(section, &[one, two], SIZE);
}

/// A write opens the view it goes through and no other: the others stay
/// read-only, are told as written, and take writes of their own.
#[test]
pub(super) fn a_write_opens_the_view_it_goes_through() {
    let (section, one, two) = two_views(BLOCK);
    let page = |view: usize| view / PAGE;
    for view in [one, two] {
        assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
    }
    // SAFETY (all): a view, opened by the handler.
    unsafe { ((two + 8) as *mut u8).write(1) };
    assert!(writable(two) && !writable(one));
    unsafe { ((one + 8) as *mut u8).write(1) };
    assert!(writable(two) && writable(one));
    assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
    assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
    // Written at the view that was left as it was, after the other.
    unsafe { ((two + 8) as *mut u8).write(1) };
    assert_eq!(
        guard(one, one + BLOCK),
        Some(vec![page(one)]),
        "not clean, though never opened"
    );
    assert!(!writable(two) && !writable(one));
    assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    // Of a page that was told at one view, a kernel write to the other
    // finds it open.
    unsafe { ((two + 8) as *mut u8).write(1) };
    assert!(!writable(one));
    writing(one, 8);
    assert!(writable(one));
    drop_views(section, &[one, two], BLOCK);
}

/// A block the title has just written is not made read-only, and is told
/// as written at each asking, at every view of it, until it has rested.
#[test]
pub(super) fn a_block_just_written_rests() {
    let (section, one, two) = two_views(BLOCK);
    let page = one / PAGE;
    let rests = |rests: bool| {
        REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }))
    };
    assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    rests(true);
    assert_eq!(
        guard(one, one + BLOCK),
        Some(Vec::new()),
        "nothing written: as it was"
    );
    // SAFETY (all): a view, opened by the handler.
    unsafe { ((two + 8) as *mut u8).write(1) };
    for _ in 0..3 {
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(writable(two), "no fault for the next write");
        assert!(
            writes(two, two + BLOCK, true).is_some()
                && !published(two, two + BLOCK)
                && !published(one, one + BLOCK)
        );
        unsafe { ((two + 8) as *mut u8).write(1) };
    }
    rests(false);
    assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
    assert!(!writable(two) && !writable(one));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    drop_views(section, &[one, two], BLOCK);
}

/// A block written again soon after it rested ([`hot`]) rests longer: no
/// fault for its writes meanwhile, told as written at each asking, at
/// every view, and guarded again when that is over.
#[test]
fn a_block_written_again_and_again_rests_longer() {
    const KEEP: std::time::Duration = std::time::Duration::from_millis(300);
    let (section, one, two) = two_views(BLOCK);
    let page = |view: usize| view / PAGE;
    HOT_IN_TEST.set(KEEP);
    for view in [one, two, one, two] {
        assert!(writes(view, view + BLOCK, true).is_some());
    }
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    // (Not opened lately as far as the guards know: another test's
    // memory may have been at the address.)
    guards().opened.remove(&(two / BLOCK));
    // SAFETY (all): a view, opened by the handler.
    unsafe { ((two + 8) as *mut u8).write(1) };
    // The first time: guarded again at the next asking (no rest here).
    assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
    assert!(!writable(two));
    // Written again: it rests.
    unsafe { ((two + 8) as *mut u8).write(2) };
    for _ in 0..3 {
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(
            guard(one, one + BLOCK),
            Some(vec![page(one)]),
            "the other view is not clean while it rests"
        );
        assert!(
            writable(two) && !writable(one),
            "no fault for the next write"
        );
        unsafe { ((two + 8) as *mut u8).write(3) };
    }
    std::thread::sleep(KEEP + std::time::Duration::from_millis(50));
    HOT_IN_TEST.set(std::time::Duration::ZERO);
    assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
    assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
    assert!(!writable(two) && !writable(one));
    assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    drop_views(section, &[one, two], BLOCK);
}
