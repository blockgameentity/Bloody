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
