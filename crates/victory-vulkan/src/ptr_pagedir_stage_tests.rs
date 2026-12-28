//! The staged directory's pure half: range queues, copy regions and the order of what a
//! prologue records.

use super::*;

/// A [`Record`] that writes down what was recorded.
#[derive(Default)]
struct Log(Vec<String>);

impl Record for Log {
    fn barrier(&mut self, barrier: Barrier) {
        let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = barrier else {
            panic!("a plain memory dependency is all a buffer copy needs: {barrier:?}")
        };
        self.0.push(format!("barrier {src_stage:?}/{src_access:?} -> {dst_stage:?}/{dst_access:?}"));
    }
    fn copy(&mut self, regions: &[vk::BufferCopy]) {
        let r: Vec<String> = regions.iter().map(|r| format!("{:#x}+{:#x}", r.src_offset, r.size)).collect();
        self.0.push(format!("copy {}", r.join(" ")));
    }
}

#[test]
fn a_prologue_is_barrier_copies_barrier_and_nothing_when_idle() {
    let mut log = Log::default();
    assert_eq!(record_copies(&mut log, &[]), 0);
    #[allow(clippy::single_range_in_vec_init)]
    let empty = [5..5];
    assert_eq!(record_copies(&mut log, &empty), 0, "an empty range copies nothing");
    assert!(log.0.is_empty(), "no barrier without a copy: {:?}", log.0);

    let bytes = record_copies(&mut log, &[2..4, 10..11]);
    assert_eq!(bytes, 12);
    assert_eq!(log.0.len(), 3, "{:?}", log.0);
    // Before: earlier commands (reads of the old words, the last copy's writes) -> the copy.
    assert!(log.0[0].starts_with("barrier ALL_COMMANDS/") && log.0[0].contains("-> COPY/TRANSFER_WRITE"), "{}", log.0[0]);
    assert!(log.0[0].contains("TRANSFER_WRITE ->"), "write after write is covered: {}", log.0[0]);
    assert_eq!(log.0[1], "copy 0x8+0x8 0x28+0x4", "only the changed words, same offset on both sides");
    // After: the copy's writes -> every later command's reads (the submission's streams).
    assert_eq!(log.0[2], "barrier COPY/TRANSFER_WRITE -> ALL_COMMANDS/MEMORY_READ");
}

#[test]
fn queues_merge_touching_and_overlapping_ranges_and_stay_sorted() {
    let mut p = Pending::default();
    for r in [10..12, 2..4, 4..6, 20..25, 11..15, 30..31, 24..30] {
        p.add(r);
    }
    assert!(!p.is_empty(0) && !p.is_empty(1));
    assert_eq!(p.take(0), vec![2..6, 10..15, 20..31]);
    assert!(p.is_empty(0), "taken");
    assert_eq!(p.take(1), vec![2..6, 10..15, 20..31], "every queue gets every range");
    assert!(p.take(7).is_empty(), "no such queue");
    p.add(3..3);
    assert!(p.is_empty(0), "an empty range is no work");
}

#[test]
fn a_long_list_collapses_to_one_covering_range() {
    let mut p = Pending::default();
    for k in 0..=MAX_RANGES {
        p.add(3 * k..3 * k + 1);
    }
    assert_eq!(p.take(0), vec![0..3 * MAX_RANGES + 1]);
}

#[test]
fn placement_defaults_to_device_local_except_on_uma() {
    // SAFETY (env): this test is the only one in the binary reading the variable.
    if std::env::var_os("VICTORY_PTR_PAGEDIR_PLACE").is_some() {
        return;
    }
    assert_eq!(placement(false), Placement::Staged);
    assert_eq!(placement(true), Placement::Host, "UMA: device-local host-visible is the same memory");
}

#[test]
fn record_copies_spills_past_inline_capacity_and_sums_bytes() {
    let ranges: Vec<Range<usize>> = (0..24).map(|k| (k * 4)..(k * 4 + 2)).collect();
    let mut log = Log::default();
    let bytes = record_copies(&mut log, &ranges);
    assert_eq!(bytes, 24 * 2 * 4);
    assert_eq!(log.0.len(), 3);
    assert_eq!(log.0[1].split_whitespace().count(), 1 + 24);
}
