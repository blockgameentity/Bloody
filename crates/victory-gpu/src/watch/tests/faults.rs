use super::*;

/// A view is cut in two by the runtime: until that is done, its pages
/// count as written wherever else they are shown.
#[test]
fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
    const SIZE: usize = 3 * BLOCK;
    let (section, one, two) = two_views(SIZE);
    let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
    assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
    assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
    let changing = title_memory_remapping();
    title_memory_splitting(two, SIZE);
    title_memory_unmapping(two, SIZE);
    for _ in 0..2 {
        assert_eq!(
            guard(one, one + SIZE),
            Some(pages.clone()),
            "written through the part that stays"
        );
    }
    // The first and last page stay mapped.
    for k in [0, 2] {
        title_memory_remapped(two + k * BLOCK, BLOCK);
        crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
    }
    drop(changing);
    assert_eq!(guard(one, one + SIZE), Some(pages));
    assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
    assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
    drop_views(section, &[one, two], SIZE);
}

/// A page shown in more than `MANY_VIEWS` views is guarded at each by
/// itself: the others stay writable, and nothing looks through them all.
#[test]
fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
    let (section, one, two) = two_views(BLOCK);
    let filler = one + (1 << 45);
    for n in 0..MANY_VIEWS {
        crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
    }
    assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
    assert!(writable(two), "another view of it is left alone");
    // SAFETY: the guarded view, opened by the handler.
    unsafe { ((one + 8) as *mut u8).write(1) };
    assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
    title_memory_remapped(filler, MANY_VIEWS * BLOCK);
    drop_views(section, &[one, two], BLOCK);
}

/// A write or mapping that runs past the end of the address space (a
/// title's `fread` with a huge count) covers up to the end; the sum used
/// to overflow. Up there no test has guarded blocks.
#[test]
fn ranges_past_the_address_space_end_do_not_overflow() {
    let top = usize::MAX - 16;
    writing(top, PAGE);
    title_memory_remapped(top, usize::MAX);
}

/// The tests above whose writes fault, with faults that take no lock
/// (`VICTORY_FAULT_UNLOCKED`): every asking says what it said. (Not
/// `what_the_kernel_writes_through_is_not_guarded_for_another_view` nor
/// `a_range_that_begins_in_an_unmapped_block_is_guarded`: run this late,
/// while the tests of many askers change mappings, their first asking
/// meets another test's change at an address used again now and then:
/// 4 and 1 of 100 runs failed so, and with every fault under the lock
/// 2 and 0.)
#[test]
fn faults_that_take_no_lock_tell_the_same() {
    UNLOCKED_IN_TEST.set(true);
    a_write_through_another_view_is_reported_at_the_guarded_one();
    a_write_is_reported_at_every_checked_view();
    a_write_opens_the_view_it_goes_through();
    a_block_just_written_rests();
    what_the_title_puts_in_beside_a_guard_is_told();
    stores_and_copies_of_the_title_leave_the_guard();
    bits_go_at_every_view();
    a_page_of_many_views_is_guarded_one_view_at_a_time();
    UNLOCKED_IN_TEST.set(false);
}

/// A fault that takes no lock opens the view it came through, and tells
/// the page's other views as written: by their bits at once, and at
/// every asking until the next holder of the guards' lock has settled
/// it, which leaves no bit of it behind. Neither view is guarded again
/// before that.
#[test]
fn a_fault_that_takes_no_lock_is_settled_by_the_next_holder() {
    let (section, one, two) = two_views(BLOCK);
    let block = |view: usize| view / BLOCK;
    for view in [one, two, one, two] {
        assert!(writes(view, view + BLOCK, true).is_some());
    }
    assert!(published(one, one + BLOCK) && published(two, two + BLOCK));
    UNLOCKED_IN_TEST.set(true);
    // SAFETY: a view, opened by the handler.
    unsafe { ((two + 8) as *mut u8).write(1) };
    UNLOCKED_IN_TEST.set(false);
    assert!(writable(two) && !writable(one));
    assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
    {
        // Settled by whoever took the lock first: this, or another
        // test's thread.
        let g = guards();
        assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
        assert!(
            !g.protected.contains(block(two))
                && !g.clean.contains(block(two))
                && !g.clean.contains(block(one))
        );
        assert!(g.protected.contains(block(one)) && !PROTECTED.any(block(two), block(two) + 1));
    }
    assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
    assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
    assert!(!writable(two) && !writable(one));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
    drop_views(section, &[one, two], BLOCK);
}

/// A late entry of a fault that found the block already writable must not
/// undo a guard taken since: the block stays read-only with its PROTECTED
/// bit and clean notes, and the title's next write still faults into the
/// handler and is reported at the next asking. The other view the fault
/// told as written keeps its guard notes too.
#[test]
fn a_late_fault_leaves_the_guard_taken_since() {
    let (section, one, two) = two_views(BLOCK);
    let block = |view: usize| view / BLOCK;
    assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
    assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
    assert!(!writable(one) && !writable(two));
    {
        let g = guards();
        assert!(g.protected.contains(block(one)) && g.protected.contains(block(two)));
        assert!(g.clean.contains(block(one)) && g.clean.contains(block(two)));
    }
    assert!(PROTECTED.any(block(one), block(one) + 1) && PROTECTED.any(block(two), block(two) + 1));
    assert!(!OPENING.any(block(two), block(two) + 1) && !unsettled(block(two), block(two) + 1));

    // The entry of a fault that found the block already writable, settled
    // after this guard was taken: its own VirtualProtect did not change
    // the protection, so the memory is still read-only. As `open_unlocked`
    // does, tell the other view as written and mark both views beside a
    // guard, clearing PUBLISHED, before queuing the entry.
    assert!(!OPENING.swap_on(block(two)));
    TOLD.set(block(one));
    BESIDE.set(block(one));
    BESIDE.set(block(two));
    PUBLISHED.clear(block(one));
    PUBLISHED.clear(block(two));
    {
        let mut opened = OPENED.lock();
        opened.push(Opened {
            block: block(two),
            at: std::time::Instant::now(),
            others: vec![block(one)],
            hot: None,
            took: false,
        });
        TO_SETTLE.store(opened.len(), std::sync::atomic::Ordering::SeqCst);
    }
    assert!(unsettled(block(one), block(one) + 1));
    assert!(unsettled(block(two), block(two) + 1));
    assert!(!writable(two));
    {
        // Whoever takes the lock next settles it: only this entry's bits
        // go; the guard taken since keeps its notes at both views.
        let g = guards();
        assert!(g.protected.contains(block(two)) && g.clean.contains(block(two)));
        assert!(g.protected.contains(block(one)) && g.clean.contains(block(one)));
        assert!(
            PROTECTED.any(block(two), block(two) + 1) && PROTECTED.any(block(one), block(one) + 1)
        );
        assert!(!TOLD.any(block(one), block(one) + 1));
        assert!(!unsettled(block(one), block(one) + 1));
        assert!(!OPENING.any(block(two), block(two) + 1) && !unsettled(block(two), block(two) + 1));
    }
    assert!(
        !writable(one) && !writable(two),
        "the guard taken since is still there"
    );

    // The block is still ours: a genuine fault opens it, and the next
    // asking reports it once and then nothing.
    UNLOCKED_IN_TEST.set(true);
    // SAFETY: the guarded view, opened by the handler.
    unsafe { ((two + 16) as *mut u8).write(2) };
    UNLOCKED_IN_TEST.set(false);
    assert!(writable(two));
    {
        let g = guards();
        assert!(!g.protected.contains(block(two)) && !PROTECTED.any(block(two), block(two) + 1));
    }
    assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    drop_views(section, &[one, two], BLOCK);
}

/// What the holders of the lock do with a block a fault is opening
/// without it, before that is settled: it is told as written and left as
/// it is, and another view of its page is not counted read-only for it,
/// nor noted clean or published. Settled, all is as after a fault.
#[test]
fn an_unsettled_block_is_told_and_left_alone() {
    use std::sync::atomic::Ordering::SeqCst;
    let (section, one, two) = two_views(BLOCK);
    let block = |view: usize| view / BLOCK;
    assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
    assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
    // As the fault does it, up to where it changes the protection.
    assert!(!OPENING.swap_on(block(two)));
    for view in [one, two] {
        BESIDE.set(block(view));
        PUBLISHED.clear(block(view));
    }
    TOLD.set(block(one));
    for _ in 0..2 {
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(writes(one, one + BLOCK, true).is_some() && !published(one, one + BLOCK));
        assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK));
        assert!(!writable(two) && !writable(one), "nothing changed");
    }
    assert!(
        !protect_alias(&mut guards(), block(two)),
        "being opened: no guard for another view"
    );
    // The rest of the fault: the view is writable, and the next holder of
    // the lock settles it.
    let mut old = 0;
    // SAFETY: a block we made read-only.
    unsafe {
        windows_sys::Win32::System::Memory::VirtualProtect(
            two as *const _,
            BLOCK,
            PAGE_READWRITE,
            &mut old,
        )
    };
    {
        let mut opened = OPENED.lock();
        opened.push(Opened {
            block: block(two),
            at: std::time::Instant::now(),
            others: vec![block(one)],
            hot: None,
            took: true,
        });
        TO_SETTLE.store(opened.len(), SeqCst);
    }
    assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
    assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
    assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
    assert!(!writable(two) && !writable(one));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
    drop_views(section, &[one, two], BLOCK);
}

/// Threads write the same guarded blocks at once, through both views of
/// their pages, most with faults that take no lock: one opens a block, the
/// others go on behind it, and the asking at each view after the writes
/// tells them.
#[test]
fn faults_at_once_on_one_block_all_go_on() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 100;
    let (section, one, two) = two_views(2 * BLOCK);
    let barrier = std::sync::Barrier::new(THREADS + 1);
    let mut missed = None;
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let barrier = &barrier;
            s.spawn(move || {
                UNLOCKED_IN_TEST.set(t % 4 != 3);
                for round in 0..ROUNDS {
                    barrier.wait();
                    let view = if (round + t) % 3 == 0 { two } else { one };
                    // SAFETY: a word of a view, this thread's own.
                    unsafe {
                        ((view + round % 2 * BLOCK + t * 8) as *mut u64)
                            .write_volatile(round as u64)
                    };
                    barrier.wait();
                }
            });
        }
        let mut last = [[0u64; 2]; 2];
        for round in 0..ROUNDS {
            barrier.wait();
            barrier.wait();
            let k = round % 2;
            for (v, view) in [one, two].into_iter().enumerate() {
                let (now, written) = writes(view, view + 2 * BLOCK, true).expect("a view");
                let number = written
                    .iter()
                    .find(|w| w.0 == view / PAGE + k)
                    .map_or(0, |w| w.1);
                // (Not asserted here: the writers would wait at the
                // barrier for good.)
                if number <= last[v][k] && missed.is_none() {
                    missed = Some(format!(
                        "round {round}, view {v}: {number} is not after {}",
                        last[v][k]
                    ));
                }
                last[v] = [now; 2];
            }
        }
    });
    assert_eq!(missed, None);
    drop_views(section, &[one, two], 2 * BLOCK);
}
