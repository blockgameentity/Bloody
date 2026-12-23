use super::*;
use crate::descriptor::{View, test_record};
use crate::taint::extra_compute_uavs_each;

struct Reset(usize);

impl Drop for Reset {
    fn drop(&mut self) {
        FORCE.store(0, Relaxed);
        crate::list::roots::clear_list(self.0 as crate::object::This);
    }
}

fn since(a: [u32; 3]) -> [u32; 3] {
    let b = thread_counts();
    std::array::from_fn(|i| b[i].wrapping_sub(a[i]))
}

/// A long tail (past the 32 records the old memo held) is resolved once; a rewritten record, a cut and a grown table and
/// a freed resource are walked again, always with the per-slot walk's answer.
#[test]
fn a_long_tail_is_answered_from_memory_until_something_changes() {
    let _serial = crate::test_serial::lock();
    const LIST: usize = 0x7a10;
    let _reset = Reset(LIST);
    FORCE.store(1, Relaxed);
    let mut mem = vec![0u8; 260 * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    let buffers: Vec<_> = (0..6).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    let put = |i: u64, b: usize| test_record(base + i * 32, View::Unordered(buffers[b], 0, None));
    (0..200u64).filter(|i| i % 7 != 3).for_each(|i| match i % 3 {
        0 => put(i, i as usize % 6),
        1 => test_record(base + i * 32, View::Shader(buffers[2], None)),
        _ => test_record(base + i * 32, View::Constant(0x6000_0000 + i * 256, 256)),
    });
    crate::list::roots::set_for(LIST as crate::object::This, true, 0, base, true);
    let check = |want: [u32; 3], what: &str| {
        let t = thread_counts();
        let got = crate::taint::walk::extra_compute_uavs(LIST);
        assert_eq!(since(t), want, "{what}: [hit, miss, learned]");
        assert_eq!(got, extra_compute_uavs_each(LIST), "{what}");
        got.len()
    };
    let n = check([0, 1, 0], "first: walked, not learned");
    assert!(n > 32, "{n}");
    check([0, 0, 1], "second");
    check([1, 0, 0], "again");
    put(153, 5);
    check([0, 0, 1], "a record rewritten");
    check([1, 0, 0], "again");
    // SAFETY: inside `mem`.
    unsafe { ((base + 102 * 32) as *mut [u32; 3]).write_unaligned([0xdead_beef, 1, 2]) };
    assert!(check([0, 0, 1], "cut short") < n);
    put(102, 1);
    assert_eq!(check([0, 0, 1], "whole again"), n);
    put(220, 1);
    // The third miss in a row is not learned from: the caller's walk answers.
    assert_eq!(check([0, 1, 0], "longer"), n + 1);
}

/// The free count of an entry a record names moved: the kept answer is not used.
#[test]
fn a_freed_entry_expires_the_tail() {
    let _serial = crate::test_serial::lock();
    const LIST: usize = 0x7a20;
    let _reset = Reset(LIST);
    FORCE.store(1, Relaxed);
    let mut mem = vec![0u8; 60 * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    let b = crate::resource::test_buffer(0x1000) as usize;
    (0..50u64).for_each(|i| test_record(base + i * 32, View::Unordered(b, 0, None)));
    crate::list::roots::set_for(LIST as crate::object::This, true, 0, base, true);
    let walk = || crate::taint::walk::extra_compute_uavs(LIST);
    assert_eq!((walk().len(), walk().len()), (34, 34));
    // Someone else's free of the same entry, as the memo sees it.
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        let t = m.tails.iter_mut().find(|t| t.addr == base).expect("learned");
        assert!(!t.frees.is_empty(), "a resource's view names an entry");
        t.frees[0].1 = t.frees[0].1.wrapping_sub(1);
    });
    let t = thread_counts();
    assert_eq!(walk(), extra_compute_uavs_each(LIST));
    assert_eq!(since(t), [0, 0, 1]);
}

/// ns per dispatch hook of its tables with a long tail, old memo and new, 1 and 5 threads.
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_extra_tail --no-capture`
#[test]
#[ignore = "timing"]
fn bench_extra_tail() {
    use crate::taint::hook_bench::{Mix, QUIET, run};
    let _serial = crate::test_serial::lock();
    QUIET.store(true, Relaxed);
    // Without it the hook has nothing to ask of the tables.
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    const SHAPES: [(&str, &[usize]); 4] =
        [("16+16+12+6 (no tail)", &[16, 16, 12, 6]), ("tail of 24", &[40, 16, 6]), ("tail of 80", &[96, 16, 6]), ("tail of 200", &[216, 16, 6])];
    for threads in [1usize, 5] {
        for (shape, sizes) in SHAPES {
            for (mix, label) in [(Mix::Hit, "one content"), (Mix::Rotate, "eight in turn"), (Mix::Fresh, "4096 in turn")] {
                let mut ns = [Vec::new(), Vec::new()];
                for _ in 0..5 {
                    for (i, force) in [2u8, 1].into_iter().enumerate() {
                        FORCE.store(force, Relaxed);
                        ns[i].push(run("", threads, mix, sizes, |l| crate::taint::on_dispatch(l)));
                    }
                }
                ns.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
                let (old, new) = (ns[0][2], ns[1][2]);
                println!("{threads} thr  {shape:<22} {label:<14} old {old:7.0}  new {new:7.0} ns/hook  x{:.2}", old / new);
            }
        }
    }
    QUIET.store(false, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
    FORCE.store(0, Relaxed);
}
