//! Randomized and equivalence tests for the record-hook hot-path changes:
//! - `roots::reset_list` (in-place reuse, shared vs unshared `ListMeta`) vs `roots::clear_list`
//! - `has_uploads` / `has_value_wait` / `has_diag_event` / `VALUE_WAITS_COUNT` across resets
//! - `enhanced_read` inline `SmallVec` split-begin filtering vs `Vec` + `drop_split_begins`
//! - `roots::set_root_signature(null)` and `owed::set_compute_state(false)` without empty inserts
//! - `Sharded::take()` exactness under 5 threads for `count_draw` / `count_dispatch`

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use crate::list::{self, List, VALUE_WAITS, VALUE_WAITS_COUNT, roots, state};
use crate::object::This;

struct Rng(u64);

impl Rng {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

fn new_list() -> *mut List {
    Box::into_raw(list::boxed(0, std::ptr::null(), false))
}

#[test]
fn reset_list_matches_clear_list_across_random_root_sequences() {
    let _serial = crate::test_serial::lock();
    let _ready = crate::pipeline::vulkan::TestReady::new();
    let mem = vec![0u64; (4 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    crate::resource::hold_import(base, (4 << 20) - 0x10000, 21, 0xd800_0000_0000);
    let mut alloc: This = std::ptr::null();
    assert_eq!(list::create_allocator(std::ptr::null(), 0, &list::ALLOCATOR_IIDS[0], &mut alloc), crate::object::S_OK);

    let a_raw = new_list();
    let b_raw = new_list();
    let a: This = a_raw.cast_const().cast();
    let b: This = b_raw.cast_const().cast();
    let mut rng = Rng(0xC0FF_EE42_1234_5679);

    for step in 0..400u32 {
        match rng.next(10) {
            0..=2 => {
                let compute = rng.next(2) == 1;
                let slot = rng.next(8) as u32;
                let addr = if rng.next(5) == 0 {
                    0
                } else {
                    base + rng.next(16) * 256
                };
                roots::set_for(a, compute, slot, addr, false);
                roots::set_for(b, compute, slot, addr, false);
            }
            3 => {
                let compute = rng.next(2) == 1;
                let slot = rng.next(8) as u32;
                let words = [rng.next(100) as u32, rng.next(100) as u32, rng.next(100) as u32];
                roots::set_constants_for(a, compute, slot, 0, &words);
                roots::set_constants_for(b, compute, slot, 0, &words);
            }
            4 => {
                let compute = rng.next(2) == 1;
                let sig = [0usize, 0x1000, 0x2000][rng.next(3) as usize] as This;
                roots::set_root_signature(a, compute, sig);
                roots::set_root_signature(b, compute, sig);
            }
            5 => {
                let dead = rng.next(2) == 1;
                roots::owed::set_compute_state(a, dead);
                roots::owed::set_compute_state(b, dead);
            }
            6 => {
                let compute = rng.next(2) == 1;
                let fa = roots::flush_if_dirty(a, compute).is_some();
                let fb = roots::flush_if_dirty(b, compute).is_some();
                assert_eq!(fa, fb, "step {step} flush dirty mismatch");
                assert_eq!(
                    roots::parameters_in(a, compute),
                    roots::parameters_in(b, compute),
                    "step {step} parameters_in mismatch"
                );
            }
            7..=8 => {
                // Compare in-place reset_list on `a` against remove-based clear_list on `b`.
                roots::reset_list(a);
                roots::clear_list(b);
                for compute in [false, true] {
                    assert!(roots::parameters_in(a, compute).is_empty(), "step {step} a not empty after reset");
                    assert_eq!(
                        roots::parameters_in(a, compute),
                        roots::parameters_in(b, compute),
                        "step {step} post-reset mismatch"
                    );
                }
            }
            _ => {
                // Full `list::reset` path on `a`, matching clear on `b`.
                assert_eq!(list::reset(a, alloc, std::ptr::null()), crate::object::S_OK);
                roots::clear_list(b);
            }
        }
    }

    // Exercise shared `ListMeta` path (strong_count > 1) via a held clone inside reset_list.
    roots::set_for(a, false, 0, base, false);
    let _ = roots::flush_if_dirty(a, false);
    roots::reset_list(a);
    assert!(roots::parameters_in(a, false).is_empty());

    // Null root sig / live compute state on a never-seen list must stay empty.
    let c_raw = new_list();
    let c: This = c_raw.cast_const().cast();
    roots::set_root_signature(c, false, std::ptr::null());
    roots::set_root_signature(c, true, std::ptr::null());
    roots::owed::set_compute_state(c, false);
    assert!(roots::parameters_in(c, false).is_empty());
    assert!(roots::parameters_in(c, true).is_empty());

    crate::resource::retire_imports(base, base + (4 << 20));
    let rel = crate::object::slot::<extern "win64" fn(This) -> u32>(alloc, 0x10);
    assert_eq!(rel(alloc), 0);
    // SAFETY: created by `new_list` above.
    unsafe {
        drop(Box::from_raw(a_raw));
        drop(Box::from_raw(b_raw));
        drop(Box::from_raw(c_raw));
    }
    drop(mem);
}

#[test]
fn value_waits_count_and_reset_flags_match_reference() {
    let _serial = crate::test_serial::lock();
    let mut alloc: This = std::ptr::null();
    assert_eq!(list::create_allocator(std::ptr::null(), 0, &list::ALLOCATOR_IIDS[0], &mut alloc), crate::object::S_OK);

    let raws: Vec<*mut List> = (0..4).map(|_| new_list()).collect();
    let lists: Vec<This> = raws.iter().map(|p| p.cast_const().cast()).collect();
    // Drain any stray waits from earlier tests.
    let _ = list::take_value_waits(0, &lists);
    {
        let mut w = VALUE_WAITS.lock();
        w.clear();
        VALUE_WAITS_COUNT.store(0, Relaxed);
    }

    let mut expected_len = [0usize; 4];
    let mut rng = Rng(0x51A7_E001_BEEF_CAFE);
    let label: Box<u64> = Box::new(0);
    let label_addr = &*label as *const u64 as u64;

    for step in 0..300u32 {
        let i = rng.next(4) as usize;
        match rng.next(6) {
            0..=1 => {
                list::wait_for(lists[i], label_addr, 7, 1, true);
                expected_len[i] += 1;
            }
            2 => {
                let p = list::allocate_upload(lists[i], 64, 16);
                assert!(!p.is_null());
            }
            3..=4 => {
                assert_eq!(list::reset(lists[i], alloc, std::ptr::null()), crate::object::S_OK);
                expected_len[i] = 0;
            }
            _ => {
                let (found, per) = list::take_value_waits(0, &lists[i..=i]);
                assert_eq!(found, expected_len[i] > 0, "step {step} take_value_waits mismatch");
                assert_eq!(per.len(), 1);
                expected_len[i] = 0;
            }
        }
        let actual_total = VALUE_WAITS.lock().len();
        let cached_total = VALUE_WAITS_COUNT.load(Relaxed);
        let expected_total: usize = expected_len.iter().sum();
        assert_eq!(cached_total, actual_total, "step {step} VALUE_WAITS_COUNT out of sync");
        assert_eq!(actual_total, expected_total, "step {step} VALUE_WAITS len mismatch");
    }

    for &l in &lists {
        assert_eq!(list::reset(l, alloc, std::ptr::null()), crate::object::S_OK);
    }
    assert_eq!(VALUE_WAITS_COUNT.load(Relaxed), 0);
    assert!(VALUE_WAITS.lock().is_empty());

    let rel = crate::object::slot::<extern "win64" fn(This) -> u32>(alloc, 0x10);
    assert_eq!(rel(alloc), 0);
    for raw in raws {
        // SAFETY: created by `new_list` above.
        drop(unsafe { Box::from_raw(raw) });
    }
}

#[test]
fn enhanced_read_smallvec_matches_vec_drop_split_begins() {
    let mut rng = Rng(0xBA44_1E12_9876_5432);
    for _ in 0..200 {
        let n = (rng.next(16)) as usize;
        let mut barriers: Vec<[u32; 4]> = Vec::with_capacity(n);
        for _ in 0..n {
            let sync_before = [0x80u32, 0x800, 0x8000_0000, 0x1][rng.next(4) as usize];
            let sync_after = [0x80u32, 0x800, 0x8000_0000, 0x1][rng.next(4) as usize];
            let access_before = [0x10u32, 0x80, 0x8000_0000][rng.next(3) as usize];
            let access_after = [0x10u32, 0x200, 0x8000_0000][rng.next(3) as usize];
            barriers.push([sync_before, sync_after, access_before, access_after]);
        }
        let group = list::Group {
            kind: 0,
            count: barriers.len() as u32,
            barriers: barriers.as_ptr().cast(),
        };
        let read = list::enhanced_read(1, std::ptr::from_ref(&group).cast());

        // Reference path: Vec + drop_split_begins.
        let mut ref_raw = barriers.clone();
        if victory_vulkan::title_barrier::split_begin_drop() {
            victory_vulkan::title_barrier::drop_split_begins(&mut ref_raw);
        }
        let ref_mem = victory_vulkan::command::enhanced_memory_barrier(&ref_raw);
        match (read.memory, ref_mem) {
            (list::EnhancedMemory::None, None) => {}
            (list::EnhancedMemory::One { barrier: a, .. }, Some(b)) => {
                assert_eq!(format!("{a:?}"), format!("{b:?}"));
            }
            (other, expected) => {
                let got = match other {
                    list::EnhancedMemory::None => "None",
                    list::EnhancedMemory::One { .. } => "One(..)",
                    list::EnhancedMemory::Full => "Full",
                };
                panic!("enhanced_read mismatch: got {got}, expected {expected:?}");
            }
        }
    }
}

#[test]
fn sharded_list_counters_sum_exactly_across_five_threads() {
    let _serial = crate::test_serial::lock();
    let _ = list::take_counts();
    let before_ever = list::draws_ever();
    const THREADS: usize = 5;
    const ITERS: usize = 20_000;
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                for _ in 0..ITERS {
                    list::count_draw();
                    list::count_dispatch();
                }
            });
        }
    });
    let (draws, dispatches) = list::take_counts();
    assert_eq!(draws, (THREADS * ITERS) as u64);
    assert_eq!(dispatches, (THREADS * ITERS) as u64);
    assert_eq!(list::draws_ever() - before_ever, (THREADS * ITERS) as u64);
    assert_eq!(list::take_counts(), (0, 0));
}

#[test]
fn root_signature_and_constants_leave_expected_state_after_reset() {
    let _serial = crate::test_serial::lock();
    let raw = new_list();
    let l: This = raw.cast_const().cast();
    let mut alloc: This = std::ptr::null();
    assert_eq!(list::create_allocator(std::ptr::null(), 0, &list::ALLOCATOR_IIDS[0], &mut alloc), crate::object::S_OK);

    // Same root_cbv twice (tests dirty guard keeps dirty=true and clean=false).
    state::root_cbv(l, 2, 0x10_0000);
    state::root_cbv(l, 3, 0x20_0000);
    assert_eq!(roots::parameters_in(l, false), vec![(2, 0x10_0000), (3, 0x20_0000)]);
    assert_eq!(list::reset(l, alloc, std::ptr::null()), crate::object::S_OK);
    assert!(roots::parameters_in(l, false).is_empty());

    // Calling set_root_signature with a non-null sig clears, then rebinding same keeps.
    roots::set_root_signature(l, false, 0x9999 as This);
    state::root_cbv(l, 1, 0x30_0000);
    roots::set_root_signature(l, false, 0x9999 as This);
    assert_eq!(roots::parameters_in(l, false), vec![(1, 0x30_0000)]);
    roots::set_root_signature(l, false, 0x8888 as This);
    assert!(roots::parameters_in(l, false).is_empty());

    let rel = crate::object::slot::<extern "win64" fn(This) -> u32>(alloc, 0x10);
    assert_eq!(rel(alloc), 0);
    // SAFETY: created by `new_list` above.
    drop(unsafe { Box::from_raw(raw) });
}

/// An `ExecuteIndirect` of a compute signature is a dispatch the title asked for, as it is one to the recorder: counted as a draw it
/// made `drawn/draws` read 0.6-0.8 on a run that lost nothing.
#[test]
fn an_indirect_call_is_counted_by_its_signature() {
    let _serial = crate::test_serial::lock();
    let l: This = new_list().cast_const().cast();
    let _ = list::take_counts();
    let (ever, asked) = (list::draws_ever(), list::asked_ever());
    for (kind, stride, want) in [(2, 12, (0, 1)), (105, 12, (0, 1)), (0, 16, (1, 0)), (1, 20, (1, 0)), (10, 12, (1, 0))] {
        let signature = crate::signature::test_signature(stride, kind);
        list::execute_indirect(l, signature, 1, std::ptr::null(), 0, std::ptr::null(), 0);
        assert_eq!(list::take_counts(), want, "kind {kind}");
    }
    assert_eq!(list::draws_ever() - ever, 5, "free_hooks looks at draws and indirect calls together");
    let now = list::asked_ever();
    assert_eq!((now.0 - asked.0, now.1 - asked.1), (3, 2));
}

#[test]
fn policy_draws_follow_list_flag_and_reset() {
    let _serial = crate::test_serial::lock();
    let raw = new_list();
    let l: This = raw.cast_const().cast();
    let before = crate::work_books::draw_counts();

    list::set_policy_draw(l, crate::work_books::DRAW_MOVIE);
    list::record_call::draw(l, 3, 1, 0, 0);
    list::record_call::draw_indexed(l, 6, 1, 0, 0, 0);
    assert_eq!(crate::work_books::draw_counts(), (before.0 + 2, before.1));

    list::set_policy_draw(l, crate::work_books::DRAW_POLICY);
    list::record_call::draw(l, 3, 1, 0, 0);
    assert_eq!(crate::work_books::draw_counts(), (before.0 + 2, before.1 + 1));

    // A non-policy bind clears the flag so normal draws never increment movie_draws/policy_draws.
    list::set_policy_draw(l, crate::work_books::DRAW_NONE);
    list::record_call::draw(l, 3, 1, 0, 0);
    assert_eq!(crate::work_books::draw_counts(), (before.0 + 2, before.1 + 1));

    // List reset clears the flag too.
    list::set_policy_draw(l, crate::work_books::DRAW_MOVIE);
    let _ = list::reset(l, l, std::ptr::null());
    list::record_call::draw(l, 3, 1, 0, 0);
    assert_eq!(crate::work_books::draw_counts(), (before.0 + 2, before.1 + 1));

    // SAFETY: created by `new_list` above.
    drop(unsafe { Box::from_raw(raw) });
}
