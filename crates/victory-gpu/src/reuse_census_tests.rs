//! What the census calls the same, and what a sample costs.

use super::*;
use crate::descriptor::{View, test_record};
use crate::taint::Bound;

/// Runs until this thread's sampler takes the next event.
fn arm<K>(p: &mut Pairs<K>) {
    p.held = None;
    p.skip = 0;
}

fn counts() -> [u64; 7] {
    [&WALK_PAIRS, &WALK_SAME_ROOTS, &WALK_SAME_ALL, &WALK_ABANDONED, &BIND_PAIRS, &BIND_SAME, &BIND_ABANDONED].map(|n| n.load(Relaxed))
}

/// What the counters gained while `f` ran.
pub(crate) fn gained(f: impl FnOnce()) -> [u64; 7] {
    let before = counts();
    f();
    let after = counts();
    std::array::from_fn(|i| after[i] - before[i])
}

/// Forces the switch (0 = the variable decides, 1 = on, 2 = off).
pub(crate) fn force(to: u8) {
    CENSUS.force.store(to, Relaxed);
}

/// This thread's next walk and next compute bind are sampled.
pub(crate) fn arm_both() {
    WALKS.with_borrow_mut(arm);
    BINDS.with_borrow_mut(arm);
}

/// A 32-byte aligned table of `slots` view records of the buffers `res`.
pub(crate) fn table(slots: usize, res: &[usize]) -> (Vec<u8>, u64) {
    // Readable past slot 256 whatever lies behind it, as far as a walk looks.
    let mut mem = vec![0u8; (slots.max(256) + 3) * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    for i in 0..slots {
        test_record(base + i as u64 * 32, View::Unordered(res[i % res.len()], 0, None));
    }
    (mem, base)
}

#[test]
fn a_sample_is_compared_with_the_next_event_of_its_list_or_given_up() {
    let mut p = Pairs::new();
    assert_eq!(p.event(1, || 'a'), Met::Nothing);
    assert_eq!(p.event(2, || unreachable!("another list's event is not read")), Met::Nothing);
    assert_eq!(p.event(1, || 'b'), Met::Pair('a', 'b'));
    arm(&mut p);
    p.event(1, || 'c');
    for _ in 0..PATIENCE {
        assert_eq!(p.event(2, || unreachable!()), Met::Nothing);
    }
    assert_eq!(p.event(2, || unreachable!()), Met::Abandoned);
    // One event in ~1024 is taken, however the events come.
    let mut made = 0u32;
    for _ in 0..1_000_000 {
        p.event(1, || {
            made += 1;
            'd'
        });
    }
    assert!((1_500..2_500).contains(&made), "{made} keys of 1M events (two a sample)");
}

#[test]
fn a_walk_is_the_same_only_while_all_it_reads_is() {
    let _serial = crate::test_serial::lock();
    let res = [crate::resource::test_buffer(0x1000) as usize, crate::resource::test_buffer(0x2000) as usize];
    let (_mem, base) = table(40, &res);
    let (_mem2, other) = table(40, &res);
    let params = [(0u32, base)];
    let key = walk_key(&params);
    assert_eq!(walk_key(&params), key);
    let elsewhere = walk_key(&[(0, other)]);
    assert!(elsewhere.roots != key.roots && elsewhere.all != key.all);
    // A record rewritten in place, in the head and in the slots past 16: the same roots, not the same walk.
    for slot in [3u64, 20] {
        let at = base + slot * 32;
        // SAFETY: inside the table's memory.
        let old = unsafe { (at as *const [u32; 8]).read_unaligned() };
        test_record(at, View::Constant(0x6000_0000 + slot, 256));
        let now = walk_key(&params);
        assert_eq!(now.roots, key.roots);
        assert_ne!(now.all, key.all, "slot {slot}");
        // SAFETY: as above.
        unsafe { (at as *mut [u32; 8]).write_unaligned(old) };
        assert_eq!(walk_key(&params), key, "slot {slot} put back");
    }
    // Slots past a foreign record are not walked, so they do not count.
    // SAFETY: inside the table's memory.
    unsafe { ((base + 30 * 32) as *mut [u32; 3]).write_unaligned([0xdead_beef, 1, 2]) };
    let cut = walk_key(&params);
    test_record(base + 35 * 32, View::Constant(0x6100_0000, 256));
    assert_eq!(walk_key(&params), cut);
    // A raw root answers by its kind.
    let raw = vec![0u8; 4096];
    let params = [(5u32, raw.as_ptr() as u64)];
    crate::list::root_kinds::note(true, 5, true);
    let uav = walk_key(&params);
    crate::list::root_kinds::note(true, 5, false);
    let srv = walk_key(&params);
    assert!(uav.roots == srv.roots && uav.all != srv.all);
}

/// The readable end moves when memory next to a table is mapped: only what it means for the 256 slots counts.
#[cfg(target_os = "linux")]
#[test]
fn memory_that_grows_past_a_table_leaves_its_walk_the_same() {
    let _serial = crate::test_serial::lock();
    const PAGE: usize = 4096;
    let rw = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: a fresh private mapping of six pages, unmapped below; only its readable pages are read.
    let base = unsafe { libc::mmap(std::ptr::null_mut(), 6 * PAGE, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(base, libc::MAP_FAILED);
    let keys: Vec<_> = [1, 3, 5]
        .map(|pages| {
            // SAFETY: inside the mapping.
            assert_eq!(unsafe { libc::mprotect(base, pages * PAGE, rw) }, 0);
            // Past the life of a snapshot of the process's mappings (`maps`).
            std::thread::sleep(std::time::Duration::from_millis(200));
            let end = crate::maps::readable_end(base as u64).expect("readable");
            assert_eq!(end, base as u64 + (pages * PAGE) as u64);
            test_record(base as u64, View::Constant(0x6000_0000, 256));
            walk_key(&[(0, base as u64)])
        })
        .to_vec();
    // SAFETY: the mapping made above, read no more.
    unsafe { libc::munmap(base, 6 * PAGE) };
    assert_eq!(keys[1], keys[2], "three pages hold all 256 slots");
    assert_ne!(keys[0], keys[1], "one page holds 128");
}

#[test]
fn a_released_entry_makes_the_walk_another() {
    let _serial = crate::test_serial::lock();
    let res = [crate::resource::test_buffer(0x1000) as usize];
    let (_mem, base) = table(1, &res);
    let params = [(0u32, base)];
    let key = walk_key(&params);
    // SAFETY: the table's first record.
    let w = unsafe { (base as *const [u32; 3]).read_unaligned() };
    let entry = crate::descriptor::batch_memo::kind0_entry(&w).expect("a view of a resource object is a kind-0 record");
    crate::descriptor::note_freed(entry);
    let now = walk_key(&params);
    assert!(now.roots == key.roots && now.all != key.all);
}

#[test]
fn the_counters_tell_repeats_from_changes() {
    let _serial = crate::test_serial::lock();
    let (_mem, base) = table(20, &[crate::resource::test_buffer(0x1000) as usize]);
    let params = [(0u32, base)];
    let bind = |f: usize, b| compute_bind(0x9100, f, b);
    let bind_after = |between: &dyn Fn()| {
        BINDS.with_borrow_mut(arm);
        gained(|| {
            bind(1, Bound::Ready);
            between();
            bind(1, Bound::Ready);
        })
    };
    CENSUS.force.store(2, Relaxed);
    WALKS.with_borrow_mut(arm);
    let off = gained(|| (0..2000).for_each(|_| walk(0x9100, &params)));
    CENSUS.force.store(1, Relaxed);
    let same = gained(|| (0..2).for_each(|_| walk(0x9100, &params)));
    WALKS.with_borrow_mut(arm);
    let moved = gained(|| {
        walk(0x9100, &params);
        walk(0x9100, &[(1, base)]);
    });
    let again = bind_after(&|| {});
    let reset_between = bind_after(&|| std::thread::scope(|s| drop(s.spawn(|| reset(0x9100)).join())));
    let graphics_between = bind_after(&|| other_bind(0x9100));
    let other_list = bind_after(&|| other_bind(0x9200));
    BINDS.with_borrow_mut(arm);
    let answered = gained(|| {
        bind(1, Bound::Pending);
        bind(1, Bound::Ready);
    });
    CENSUS.force.store(0, Relaxed);
    assert_eq!(off, [0; 7]);
    assert_eq!(same, [1, 1, 1, 0, 0, 0, 0]);
    assert_eq!(moved, [1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(again, [0, 0, 0, 0, 1, 1, 0]);
    assert_eq!(other_list, [0, 0, 0, 0, 1, 1, 0]);
    for changed in [reset_between, graphics_between, answered] {
        assert_eq!(changed, [0, 0, 0, 0, 1, 0, 0]);
    }
}

/// This thread's CPU time: the machine may be busy.
#[cfg(target_os = "linux")]
fn cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out-pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// ns a dispatch and a bind, census on less census off, for four tables of 20-120 records.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing: prints ns per event"]
fn bench_census() {
    let _serial = crate::test_serial::lock();
    let res: Vec<usize> = (1..9).map(|k| crate::resource::test_buffer(0x1000 * k) as usize).collect();
    let tables: Vec<_> = [20, 40, 120, 12].iter().map(|&n| table(n, &res)).collect();
    let params: Vec<(u32, u64)> = tables.iter().enumerate().map(|(i, t)| (i as u32, t.1)).collect();
    const N: u32 = 2_000_000;
    let ns = |f: &dyn Fn()| {
        let t = cpu_ns();
        (0..N).for_each(|_| f());
        (cpu_ns() - t) as f64 / f64::from(N)
    };
    for round in 0..7 {
        for (name, force) in [("off", 2), ("on", 1)] {
            CENSUS.force.store(force, Relaxed);
            let w = ns(&|| walk(std::hint::black_box(0x9300), &params));
            let b = ns(&|| compute_bind(std::hint::black_box(0x9300), 1, Bound::Ready));
            let g = ns(&|| other_bind(std::hint::black_box(0x9400)));
            println!("round {round} census {name}: walk {w:.1} ns, compute bind {b:.1} ns, graphics bind {g:.1} ns");
        }
    }
    CENSUS.force.store(0, Relaxed);
}
