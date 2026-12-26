//! `VICTORY_DEAD_DISPATCH`: leaving a policy-skipped dispatch out changes no word a dispatch that runs reads.

use super::roots::tests::{RECORDING, WRITTEN};
use super::{List, roots, state};
use crate::object::This;
use crate::taint::{Bound, dead::DEAD};
use victory_vulkan::stream::Command;

const LIVE: &str = "cc155dd9f54e09fe";
const SKIPPED: &str = "2506e7c55e535e91";
const PENDING: &str = "8961485a51d21f55";

/// For each dispatch whose program may run, the words of the slice in force; then the number of dispatches in the stream.
fn run(seed: u64, on: bool) -> (Vec<String>, usize) {
    DEAD.force(Some(on));
    let list = Box::into_raw(super::boxed(1, std::ptr::null(), false));
    let this: This = list.cast_const().cast();
    // The list of an earlier run may have had this address: its roots and its bind go.
    roots::clear_list(this);
    crate::taint::set_pipeline(this as usize, PENDING, &[], Bound::Pending);
    let mut s = seed | 1;
    let mut next = |n: u64| {
        s = s.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (s >> 33) % n
    };
    RECORDING.with(|r| r.set(true));
    WRITTEN.with(|w| w.borrow_mut().clear());
    let (mut read, mut in_force, mut bound) = (Vec::new(), None, Bound::Pending);
    for _ in 0..500 {
        let mut dispatched = false;
        match next(6) {
            0 => {
                let (hash, to) = [(LIVE, Bound::Ready), (SKIPPED, Bound::Policy("ray tracing off")), (PENDING, Bound::Pending)][next(3) as usize];
                bound = to;
                crate::taint::set_pipeline(this as usize, hash, &[], to);
            }
            1 | 2 => roots::set_constants_for(this, true, next(3) as u32, next(4) as u32, &[next(1000) as u32]),
            _ => {
                state::dispatch(this, 1, 2, 3);
                dispatched = true;
            }
        }
        WRITTEN.with(|w| {
            if let Some((_, words, _)) = std::mem::take(&mut *w.borrow_mut()).last() {
                in_force = Some(words.clone());
            }
        });
        if dispatched && !matches!(bound, Bound::Policy(_)) {
            read.push(format!("{in_force:?}"));
        }
    }
    let dispatches = super::vulkan(this).unwrap().stream().commands().iter().filter(|c| matches!(c, Command::Dispatch { .. })).count();
    RECORDING.with(|r| r.set(false));
    WRITTEN.with(|w| w.borrow_mut().clear());
    DEAD.force(None);
    // SAFETY: made by `Box::into_raw` above and used by this thread only.
    drop(unsafe { Box::from_raw(list.cast::<List>()) });
    (read, dispatches)
}

#[test]
fn a_dispatch_that_runs_reads_the_same_words_with_the_dead_ones_left_out() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let mut fewer = 0;
    for seed in 1..=24u64 {
        let (off, on) = (run(seed, false), run(seed, true));
        assert_eq!(off.0, on.0, "seed {seed}");
        fewer += off.1 - on.1;
    }
    assert!(fewer > 0, "no dispatch was left out");
}

#[test]
fn only_a_policy_skip_is_dead_and_a_rebind_revives_the_list() {
    let _serial = crate::test_serial::lock();
    DEAD.force(Some(true));
    let list = 0xdead_1000usize;
    crate::taint::set_pipeline(list, PENDING, &[], Bound::Pending);
    assert!(!crate::taint::dead::dispatch(list), "a pending compile may still run");
    crate::taint::set_pipeline(list, SKIPPED, &[], Bound::Policy("ray tracing off"));
    assert!(crate::taint::dead::dispatch(list));
    assert!(!crate::taint::dead::dispatch(list + 0x10), "another list");
    crate::taint::set_pipeline(list, LIVE, &[], Bound::Ready);
    assert!(!crate::taint::dead::dispatch(list));
    crate::taint::set_pipeline(list, SKIPPED, &[], Bound::Policy("ray tracing off"));
    DEAD.force(Some(false));
    assert!(!crate::taint::dead::dispatch(list));
    DEAD.force(None);
}

/// w381: two lists share a cell of the lock-free summary, the second bind takes it, and the first list's builder kernel was reported lost.
#[test]
fn a_policy_skip_is_known_when_another_list_took_its_cell() {
    let _serial = crate::test_serial::lock();
    let list = 0xdead_2000usize;
    let other = (1..1 << 20).map(|i| list + i * 0x10).find(|&l| crate::taint::dead::same_cell(l, list)).unwrap();
    crate::taint::set_pipeline(list, SKIPPED, &[], Bound::Policy("binary shaders off"));
    crate::taint::set_pipeline(other, LIVE, &[], Bound::Ready);
    assert!(crate::taint::dead::policy_bound(list) && !crate::taint::dead::policy_bound(other));
}

#[test]
fn a_dispatch_counted_in_threads_is_recorded_in_groups() {
    use super::barriers::{dispatch_x, threads::ON};
    use crate::work_books::thread_dims_counts as counts;
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let list = Box::into_raw(super::boxed(1, std::ptr::null(), false));
    let this: This = list.cast_const().cast();
    let recorded = || -> Vec<[u32; 3]> {
        let list = super::vulkan(this).unwrap();
        list.stream().commands().iter().filter_map(|c| if let Command::Dispatch { x, y, z } = c { Some([*x, *y, *z]) } else { None }).collect()
    };
    crate::pipeline::compute::test_seed_threads(LIVE, [8, 8, 1]);
    crate::taint::set_pipeline(this as usize, LIVE, &[], Bound::Ready);
    let before = counts();
    dispatch_x(this, 64, 16, 1, 0x8020);
    assert_eq!(recorded(), [[8, 2, 1]]);
    dispatch_x(this, 3, 2, 1, 0);
    assert_eq!(recorded(), [[8, 2, 1], [3, 2, 1]], "without the flag they are groups");
    dispatch_x(this, 65, 16, 1, 0x20);
    ON.force(Some(false));
    dispatch_x(this, 64, 16, 1, 0x20);
    ON.force(None);
    crate::taint::set_pipeline(this as usize, SKIPPED, &[], Bound::Policy("binary shaders off"));
    dispatch_x(this, 64, 16, 1, 0x20);
    assert_eq!(recorded().len(), 2, "a last group in part, the switch off, a policy skip");
    assert_eq!(counts(), (before.0 + 1, before.1 + 3, before.2 + 2));
    // SAFETY: made by `Box::into_raw` above and used by this thread only.
    drop(unsafe { Box::from_raw(list.cast::<List>()) });
}
