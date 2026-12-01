use super::*;

/// Pages mapped into a placeholder, written and unmapped again, each by a
/// thread of its own as the runtime does it, while others ask about all
/// of it: what was written, and that a page came or went, is told to
/// whoever asks after it, and blocks are known by their bits meanwhile.
#[test]
fn no_mapping_is_lost_between_askers() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const BLOCKS: usize = 12;
    // SAFETY (all): a placeholder and a section of our own, which stay.
    let (at, section) = unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            BLOCKS * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        for block in 0..BLOCKS - 1 {
            VirtualFree(
                (at + block * PAGE) as *mut _,
                PAGE,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
        }
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (BLOCKS * PAGE) as u32,
            std::ptr::null(),
        );
        (at, section as usize)
    };
    let end = at + BLOCKS * PAGE;
    let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
    let number = |written: &[(usize, u64)], block: usize| {
        written
            .iter()
            .find(|w| w.0 == at / PAGE + block)
            .map_or(0, |w| w.1)
    };
    std::thread::scope(|s| {
        let mappers: Vec<_> = (0..4usize)
            .map(|t| {
                let number = &number;
                s.spawn(move || {
                    for round in 0..120 {
                        let block = t * 3 + round % 3;
                        let to = at + block * PAGE;
                        let (before, _) = writes(at, end, true).expect("a view");
                        unsafe {
                            let view = MapViewOfFile3(
                                section as _,
                                GetCurrentProcess(),
                                to as *const _,
                                (block * PAGE) as u64,
                                PAGE,
                                MEM_REPLACE_PLACEHOLDER,
                                PAGE_READWRITE,
                                std::ptr::null_mut(),
                                0,
                            );
                            assert_eq!(view.Value as usize, to);
                            super::title_memory_remapped(to, PAGE);
                            (to as *mut u8).write_volatile(round as u8);
                        }
                        let (mapped, written) = writes(at, end, true).expect("a view");
                        assert!(
                            number(&written, block) > before,
                            "mapped and written: not told"
                        );
                        unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                        let (again, written) = writes(to, to + PAGE, true).expect("a view");
                        assert!(number(&written, block) > mapped, "written again: not told");
                        super::title_memory_unmapping(to, PAGE);
                        unsafe {
                            let view = MEMORY_MAPPED_VIEW_ADDRESS {
                                Value: to as *mut _,
                            };
                            assert_ne!(
                                UnmapViewOfFile2(
                                    GetCurrentProcess(),
                                    view,
                                    MEM_PRESERVE_PLACEHOLDER
                                ),
                                0
                            );
                        }
                        let _ = again;
                    }
                })
            })
            .collect();
        for t in 0..3usize {
            let (stop, by_bits) = (&stop, &by_bits);
            s.spawn(move || {
                let mut k = t;
                while !stop.load(Ordering::Relaxed) {
                    k = (k * 5 + 3) % 64;
                    let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                    by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                    assert!(writes(from, to, true).is_some());
                }
            });
        }
        let failed = mappers
            .into_iter()
            .map(|m| m.join())
            .filter(Result::is_err)
            .count();
        stop.store(true, Ordering::Relaxed);
        assert_eq!(failed, 0);
    });
    assert!(by_bits.into_inner() > 0, "the bits answered none");
    // All unmapped: known whole, and nothing but holes.
    writes(at, end, true).expect("a view");
    assert!(super::published(at, end));
    super::title_memory_unmapping(at, BLOCKS * PAGE);
}

/// The two tests around, with write faults that take no lock.
#[test]
fn bits_and_holes_with_faults_that_take_no_lock() {
    super::UNLOCKED_IN_TEST.set(true);
    bits_go_with_the_guard();
    holes_are_known_until_the_runtime_tells();
    super::UNLOCKED_IN_TEST.set(false);
}

/// A block's bit goes with everything that makes it the title's to write,
/// or forgets it.
#[test]
fn bits_go_with_the_guard() {
    // SAFETY: a view of a section of our own, which stays.
    let at = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (2 * PAGE) as u32,
            std::ptr::null(),
        );
        MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
    };
    let end = at + 2 * PAGE;
    let takes: [&dyn Fn(); 4] = [
        &|| super::title_memory_remapped(at, PAGE),
        // SAFETY: the view.
        &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
        &|| super::writing(at, 1),
        // (Told again, as of a view mapped there next: it is read-only.)
        &|| {
            super::title_memory_unmapping(at, PAGE);
            assert!(!super::published(at, end), "forgotten");
            super::title_memory_remapped(at, PAGE);
            let mut old = 0;
            // SAFETY: the view.
            unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
        },
    ];
    for (i, take) in takes.iter().enumerate() {
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end), "{i}");
        take();
        assert!(!super::published(at, end), "{i}");
        assert!(super::published(at + PAGE, end), "{i}: the other block");
    }
    super::title_memory_unmapping(at, 2 * PAGE);
}

/// A range's bits are all of its blocks', whatever lies beside them.
#[test]
fn bits_of_ranges() {
    static BITS: super::Bits = super::Bits::new();
    let blocks = [
        0usize,
        1,
        63,
        64,
        65,
        127,
        128,
        200,
        65535,
        65536,
        65537,
        1 << 20,
        (1 << 31) - 1,
    ];
    for &b in &blocks {
        assert!(!BITS.all(b, b + 1));
        BITS.set(b);
        assert!(BITS.all(b, b + 1));
    }
    assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
    assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
    for b in 300..700 {
        BITS.set(b);
    }
    assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
    BITS.clear(511);
    assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
    assert!(
        !BITS.all(1 << 40, (1 << 40) + 1),
        "outside the address space"
    );
    // Cleared by ranges, whatever lies beside them; to the end of all.
    BITS.clear_all(310, 400);
    assert!(!BITS.any(310, 400) && BITS.all(300, 310) && BITS.all(400, 511) && BITS.all(512, 700));
    BITS.clear_all(65535, 65536);
    assert!(!BITS.any(65535, 65536) && BITS.all(65536, 65538));
    BITS.clear_all(0, usize::MAX);
    assert!(!BITS.any(0, 1 << 31));
    assert!(!BITS.swap_on(70) && BITS.swap_on(70) && BITS.all(70, 71));
}
