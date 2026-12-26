use std::cell::Cell;

use super::events::*;
use super::*;

/// A clock the test moves: every field of a reading is `now`, and a reading itself costs `cost`.
pub(super) struct Fake {
    pub(super) cost: Delta,
    idle: Cell<u64>,
}

thread_local! {
    static NOW: Cell<u64> = const { Cell::new(0) };
}

fn work(n: u64) {
    NOW.set(NOW.get() + n);
}

impl Fake {
    pub(super) fn read(&self) -> Option<Reading> {
        // Half of a reading's cost lies before its value, half behind it.
        work(5);
        let r = Reading { v: [NOW.get(); FIELDS], idle_ns: self.idle.get() };
        work(5);
        Some(r)
    }
}

fn fake(every: u32) {
    EVERY.store(every, Relaxed);
    USED.store(EVENTS as u64, Relaxed);
    with(|l| l.source = Source::Fake(Fake { cost: [10; FIELDS], idle: Cell::new(0) }));
}

fn sum(span: usize) -> (u64, u64, u64) {
    let s = &SUMS[span];
    (s.samples.load(Relaxed), s.lost.load(Relaxed), s.sum[WALL].load(Relaxed))
}

#[test]
fn the_switch_is_parsed() {
    for (v, want) in [(None, 0), (Some("0"), 0), (Some("off"), 0), (Some(""), 0), (Some("junk"), 0), (Some("1"), 64), (Some(" on "), 64), (Some("2"), 2), (Some("500"), 500)] {
        assert_eq!(parse_every(v), want, "{v:?}");
    }
}

#[test]
fn a_cpu_list_is_read() {
    assert!(list_holds("0-15\n", 0) && list_holds("0-15\n", 15) && !list_holds("0-15\n", 16));
    assert!(list_holds("0-3,8,10-11", 8) && list_holds("0-3,8,10-11", 11) && !list_holds("0-3,8,10-11", 9));
    assert!(!list_holds("", 0));
}

#[test]
fn events_are_asked_of_the_p_core_pmu() {
    assert_eq!(attr_of(Code::Generic(9), 4), (0, 4 << 32 | 9));
    assert_eq!(attr_of(Code::Raw(0xa6, 0x21, 5), 4), (4, 0x0500_21a6));
    assert_eq!(NAMES[REF], "ref_cycles");
    assert_eq!(CODES[REF - 2], Code::Generic(9));
}

#[test]
fn counter_arithmetic() {
    assert_eq!(counter_value(100, 7, 48), 107);
    // The kernel starts a counter at a negative value and adds it back through the offset.
    assert_eq!(counter_value(1 << 47, (1 << 48) - 5, 48), (1 << 47) - 5);
    assert_eq!(tsc_ns(3_400_000_000 << 10, 1 << 31, 32), 1_700_000_000 << 10, "no overflow in 64 bits");
    let a = Reading { v: [10; FIELDS], idle_ns: 3 };
    let b = Reading { v: [4; FIELDS], idle_ns: 3 };
    assert_eq!(between(&a, &b), Some([-6; FIELDS]));
    assert_eq!(between(&a, &Reading { idle_ns: 4, ..b }), None, "the group stood still in between");
    assert_eq!(median(&[[9; FIELDS], [1; FIELDS], [2; FIELDS]]), [2; FIELDS]);
}

#[test]
fn a_part_holds_its_own_work_only() {
    fake(1);
    for _ in 0..3 {
        let _hook = crate::critpath::record_hook(ev::FAM_RECORD_PIPELINE);
        work(1000);
        crate::critpath::record_part(ev::FAM_PIPELINE_BOOKS);
        work(30);
        assert!(table_begin());
        work(500);
        table_end();
        work(40);
        crate::critpath::record_part(ev::FAM_PIPELINE_KEY);
        work(2000);
        // Named twice in one call, as `execute_indirect` may.
        crate::critpath::record_part(ev::FAM_PIPELINE_BOOKS);
        work(7);
        crate::critpath::record_part(ev::FAM_PIPELINE_KEY);
    }
    assert_eq!(sum(3), (3, 0, 3 * 77));
    assert_eq!(sum(TABLE_STAMP), (3, 0, 1500));
    assert_eq!(sum(1).0 + sum(2).0 + sum(4).0, 0);
}

#[test]
fn title_code_runs_from_hook_to_hook_unless_it_waited() {
    fake(1);
    let hook = || drop(crate::critpath::record_hook(ev::FAM_OTHER_TOPOLOGY));
    hook();
    work(300);
    hook();
    work(9000);
    title_waits();
    hook();
    work(20);
    assert!(table_begin(), "a table stamp ends the stretch too");
    table_end();
    work(100);
    hook();
    assert_eq!(sum(TITLE), (2, 0, 320));
    assert_eq!(SUMS[TITLE].waited.load(Relaxed), 1);
}

#[test]
fn a_sample_the_group_slept_through_is_lost() {
    fake(1);
    let _hook = crate::critpath::record_hook(ev::FAM_RECORD_DISPATCH);
    with(|l| if let Source::Fake(f) = &l.source { f.idle.set(1) });
    crate::critpath::record_part(ev::FAM_DISPATCH_HOOKS);
    drop(_hook);
    assert_eq!(sum(4), (0, 1, 0));
}

#[test]
fn one_span_in_n_is_read_on_average() {
    fake(16);
    for _ in 0..16_000 {
        let _hook = crate::critpath::record_hook(ev::FAM_OTHER_ROOT_ARGUMENT);
        crate::critpath::record_part(ev::FAM_ROOT_STAMP);
    }
    let n = sum(1).0;
    assert!((800..1250).contains(&n), "{n}");
    let c = counts();
    assert!(c.iter().any(|(k, v)| k == "hook_pmc.root_argument.stamp.samples" && *v == n), "{c:?}");
}

#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
mod live;
