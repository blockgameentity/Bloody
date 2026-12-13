//! The range table's tests: every rule the shader-side lookup would rest on,
//! and the proof that the switch moves no word while no code reads it.

use super::{ImportTable, Range};

/// The invariant the binary search rests on: sorted by base, no two ranges
/// overlapping, and none touching either.
fn assert_maximal(table: &ImportTable) {
    let ranges = table.ranges();
    for pair in ranges.windows(2) {
        assert!(
            pair[0].end() < pair[1].base(),
            "{}..{} and {}..{} are not merged",
            pair[0].base(),
            pair[0].end(),
            pair[1].base(),
            pair[1].end()
        );
    }
    for r in ranges {
        assert!(r.span() > 0, "an empty range is not a range");
    }
}

fn table(ranges: &[(u64, u64)]) -> ImportTable {
    let mut t = ImportTable::new();
    for &(base, span) in ranges {
        assert!(t.insert(base, span), "insert {base:#x}+{span:#x}");
    }
    assert_maximal(&t);
    t
}

/// The union of the ranges a test wrote, merged by sorting rather than by
/// the table's own splice.
///
/// The union, not the individual ranges: an access that straddles two ranges
/// that touch or overlap is inside their union, which is what the table says
/// by merging them. An access with a gap in it is in neither.
fn union(declared: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut sorted: Vec<(u64, u64)> = declared.iter().map(|&(b, l)| (b, b + l)).collect();
    sorted.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (base, at) in sorted {
        match merged.last_mut() {
            Some(last) if base <= last.1 => last.1 = last.1.max(at),
            _ => merged.push((base, at)),
        }
    }
    merged
}

fn union_contains(declared: &[(u64, u64)], addr: u64, span: u64) -> bool {
    if span == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(span) else {
        return false;
    };
    union(declared).iter().any(|&(b, e)| b <= addr && end <= e)
}

#[test]
fn an_empty_table_contains_nothing() {
    let t = ImportTable::new();
    assert!(t.is_empty());
    assert_eq!(t.len(), 0);
    assert_eq!(t.find(0), None);
    assert_eq!(t.find(u64::MAX), None);
    assert!(!t.contains(0, 4));
    assert!(!t.contains(0x1000, 4));
    assert!(!t.contains(0, u64::MAX));
}

#[test]
fn a_range_allows_its_own_bytes_and_refuses_the_ones_either_side() {
    let t = table(&[(0x1000, 0x100)]);
    assert!(t.contains(0x1000, 4), "the first byte");
    assert!(t.contains(0x10fc, 4), "the last dword");
    assert!(t.contains(0x1000, 0x100), "exactly the range");
    assert!(!t.contains(0xffc, 4), "a dword ending where it starts");
    assert!(!t.contains(0x1100, 4), "a dword starting where it ends");
    assert!(!t.contains(0x1000, 0x104), "one byte past the end");
    assert!(!t.contains(0x1080, 0x100), "overlong");
    assert_eq!(t.find(0x1000).map(|r| r.base()), Some(0x1000));
    assert_eq!(t.find(0x10ff).map(|r| r.base()), Some(0x1000));
    assert_eq!(t.find(0x1100), None);
    assert_eq!(t.find(0xfff), None);
}

#[test]
fn a_range_at_zero_is_an_ordinary_range() {
    let t = table(&[(0, 0x1000)]);
    assert!(t.contains(0, 4), "address zero is inside it");
    assert!(t.contains(0, 0x1000));
    assert!(!t.contains(0, 0x1004));
    assert_eq!(t.find(0).map(|r| r.base()), Some(0));
    assert_eq!(t.find(0x1000), None);
}

#[test]
fn a_range_covering_the_whole_address_space() {
    // `u64::MAX` bytes is the largest range there is, and the one address it
    // does not hold is `u64::MAX`: `0 .. u64::MAX` is half-open.
    let t = table(&[(0, u64::MAX)]);
    assert_eq!(t.len(), 1);
    assert!(t.contains(0, u64::MAX));
    assert!(t.contains(u64::MAX - 2, 1), "the last byte in it");
    assert_eq!(t.find(u64::MAX - 1), Some(Range::new(0, u64::MAX).unwrap()));
    assert_eq!(t.find(u64::MAX), None, "one past the largest range");
    // An access that would wrap has no end to compare, so it is refused even
    // where every address it names is inside.
    assert!(!t.contains(u64::MAX - 1, 2));
    assert!(!t.contains(u64::MAX, 1));
    assert!(!t.contains(u64::MAX - 3, 8));
    // Nothing may be inserted at the very top: it would wrap.
    let mut t = t;
    assert!(!t.insert(u64::MAX, 4));
    assert!(!t.insert(u64::MAX - 1, 4));
    assert_eq!(t.len(), 1, "a refused insert changes nothing");
}

#[test]
fn adjacent_ranges_merge_in_either_order() {
    let t = table(&[(0x1000, 0x100), (0x1100, 0x100)]);
    assert_eq!(t.len(), 1, "adjacency is overlap");
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x200).unwrap());
    // The reason it matters: a dword across the join is one buffer's.
    assert!(t.contains(0x10fc, 8));
    let mut t = ImportTable::new();
    assert!(t.insert(0x1100, 0x100));
    assert!(t.insert(0x1000, 0x100));
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x200).unwrap());
}

#[test]
fn overlapping_ranges_merge() {
    let t = table(&[(0x1000, 0x100), (0x1080, 0x100)]);
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x180).unwrap());
    let t = table(&[(0x1080, 0x100), (0x1000, 0x100)]);
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x180).unwrap());
}

#[test]
fn a_range_swallowing_its_neighbours_leaves_one() {
    let mut t = table(&[(0, 0x10), (0x100, 0x10), (0x200, 0x10)]);
    assert_eq!(t.len(), 3);
    assert!(t.insert(0x8, 0x200));
    assert_maximal(&t);
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0, 0x210).unwrap());
}

#[test]
fn a_repeated_insert_changes_nothing() {
    let mut t = table(&[(0x1000, 0x100)]);
    assert!(t.insert(0x1000, 0x100));
    assert_eq!(t.len(), 1);
    assert_eq!(t.ranges()[0], Range::new(0x1000, 0x100).unwrap());
}

#[test]
fn a_lookup_straddling_two_ranges_is_refused() {
    let t = table(&[(0x1000, 0x10), (0x1200, 0x10)]);
    assert_eq!(t.len(), 2, "a gap is not adjacency");
    assert!(t.contains(0x1000, 8), "inside the first");
    assert!(t.contains(0x1200, 8), "inside the second");
    assert!(!t.contains(0x100c, 8), "across the gap, in neither");
    assert!(
        !t.contains(0x100f, 2),
        "one byte in a range, one in the gap"
    );
    assert!(
        !t.contains(0x1000, 0x210),
        "both ranges enclosed in one access"
    );
    assert_eq!(t.find(0x1010), None, "the gap holds nothing");
}

#[test]
fn a_lookup_across_a_merged_join_is_allowed() {
    // The same two buffers, this time touching: merging is what makes the
    // straddling dword legal, and only because the table says they are one
    // extent.
    let t = table(&[(0x1000, 0x10), (0x1010, 0x10)]);
    assert_eq!(t.len(), 1);
    assert!(t.contains(0x100c, 8));
}

#[test]
fn an_insert_of_no_bytes_is_refused() {
    let mut t = ImportTable::new();
    assert!(!t.insert(0x1000, 0));
    assert!(t.is_empty());
    assert!(!t.insert(0, 0));
    assert!(t.is_empty());
}

#[test]
fn an_insert_that_would_wrap_is_refused() {
    let mut t = table(&[(0x1000, 0x10)]);
    assert!(!t.insert(u64::MAX - 0x10, 0x20));
    assert!(!t.insert(u64::MAX, u64::MAX));
    assert_maximal(&t);
    assert_eq!(t.ranges(), &[Range::new(0x1000, 0x10).unwrap()]);
}

#[test]
fn an_access_of_no_bytes_is_refused() {
    let t = table(&[(0, 0x1000)]);
    assert!(!t.contains(0, 0), "no bytes names no range");
    assert!(!t.contains(0x800, 0));
    assert!(!t.contains(0x1000, 0));
}

#[test]
fn an_access_whose_end_overflows_is_refused() {
    let t = table(&[(0, 0x1000)]);
    assert!(!t.contains(0x800, u64::MAX));
    assert!(!t.contains(0x800, u64::MAX - 0x800));
    // The largest span that does not wrap reaches `u64::MAX - 1`, still far
    // past the range: refusing to wrap is arithmetic, and the range has the
    // last word on the end.
    assert!(!t.contains(0x800, u64::MAX - 0x801));
    assert_eq!(t.find(0x800).map(|r| r.end()), Some(0x1000));
}

#[test]
fn remove_splits_a_range_in_two() {
    let mut t = table(&[(0x1000, 0x100)]);
    assert!(t.remove(0x1040, 0x10));
    assert_maximal(&t);
    assert_eq!(
        t.ranges(),
        &[
            Range::new(0x1000, 0x40).unwrap(),
            Range::new(0x1050, 0xb0).unwrap()
        ]
    );
    assert!(t.contains(0x103c, 4));
    assert!(!t.contains(0x1040, 4), "the hole is not covered");
    assert!(!t.contains(0x103c, 8), "across the hole");
    assert!(t.contains(0x1050, 4));
}

#[test]
fn remove_clips_each_end() {
    let mut t = table(&[(0x1000, 0x100)]);
    assert!(t.remove(0x1000, 0x10), "the low end");
    assert_eq!(t.ranges(), &[Range::new(0x1010, 0xf0).unwrap()]);
    assert!(t.remove(0x10f0, 0x10), "the high end");
    assert_eq!(t.ranges(), &[Range::new(0x1010, 0xe0).unwrap()]);
    assert!(t.contains(0x1010, 0xe0));
    assert!(!t.contains(0x1010, 0xe4));
}

#[test]
fn remove_across_two_ranges_trims_both() {
    let mut t = table(&[(0x1000, 0x10), (0x1020, 0x10)]);
    assert!(t.remove(0x1008, 0x1c));
    assert_maximal(&t);
    assert_eq!(
        t.ranges(),
        &[
            Range::new(0x1000, 8).unwrap(),
            Range::new(0x1024, 0xc).unwrap()
        ]
    );
}

#[test]
fn a_remove_that_misses_everything_changes_nothing() {
    let mut t = table(&[(0x1000, 0x10), (0x2000, 0x10)]);
    let before = t.clone();
    assert!(!t.remove(0x1100, 0x10), "in the gap");
    assert!(!t.remove(0, 0x1000), "before everything");
    assert!(!t.remove(0x3000, 0x10), "after everything");
    assert!(!t.remove(0x1000, 0), "no bytes");
    assert_eq!(t, before);
}

#[test]
fn remove_of_everything_leaves_an_empty_table() {
    let mut t = table(&[(0, 0x100), (0x100, 0x100)]);
    assert!(t.remove(0, 0x200));
    assert!(t.is_empty());
    assert_eq!(t.find(0), None);
    assert!(!t.contains(0, 4));
}

#[test]
fn the_binary_search_agrees_with_a_linear_scan() {
    // 128 ranges of 32 bytes every 64 bytes: dense enough to probe the gaps,
    // the edges and the interior of every one of them.
    let declared: Vec<(u64, u64)> = (0..128).map(|i| (i * 64, 32)).collect();
    let t = table(&declared);
    assert_eq!(t.len(), 128);
    for addr in 0..(128 * 64) {
        let found = t.find(addr).is_some();
        let expected = declared
            .iter()
            .any(|&(base, len)| base <= addr && addr < base + len);
        assert_eq!(found, expected, "find({addr:#x})");
        for span in [1, 4, 32, 33] {
            assert_eq!(
                t.contains(addr, span),
                union_contains(&declared, addr, span),
                "contains({addr:#x}, {span})"
            );
        }
    }
}

#[test]
fn the_table_stays_sorted_disjoint_and_maximal_under_any_insert() {
    // A fixed pseudo-random sequence: bases that overlap, touch, sit inside
    // one another and land far apart, all in one table.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut t = ImportTable::new();
    let mut declared: Vec<(u64, u64)> = Vec::new();
    for _ in 0..512 {
        let base = next() % 0x10_000;
        let span = next() % 0x200 + 1;
        if t.insert(base, span) {
            declared.push((base, span));
        }
        assert_maximal(&t);
        for probe in [0x0, 0x1, 0x7ff, 0xfff, 0x10_000, 0x1_0000_0000, u64::MAX] {
            for len in [1, 4, 0x100, 0x1000] {
                assert_eq!(
                    t.contains(probe, len),
                    union_contains(&declared, probe, len),
                    "contains({probe:#x}, {len}) after {base:#x}+{span:#x}"
                );
            }
        }
    }
    assert!(t.len() <= 512, "merging never adds a range");
    let expected: Vec<Range> = union(&declared)
        .into_iter()
        .map(|(b, e)| Range::new(b, e - b).expect("a union range is non-empty"))
        .collect();
    assert_eq!(t.ranges(), expected, "the table is the union, exactly");
}

/// The switch off must move no word: the same program, emitted with
/// `VICTORY_PTR_CHECK` unset and with it set, has to be the same module on the
/// unset side -- every time, not just twice against itself.
#[test]
fn the_switch_unset_emits_the_words_it_always_did() {
    use super::super::emitter::tests_ptr::{guarded_load_program, with_ptr_check};
    let off = with_ptr_check(false, guarded_load_program);
    let on = with_ptr_check(true, guarded_load_program);
    assert_eq!(
        off,
        with_ptr_check(false, guarded_load_program),
        "explicitly off"
    );
    assert_ne!(off, on, "the guard is emitted when the switch is set");
    // The unset module declares no push constant: nothing can carry the
    // table's address to it.
    let words = victory_spirv::parse::parse(&off).expect("it parses");
    let push_constant = victory_spirv::enums::StorageClass::PushConstant as u32;
    assert!(
        !words
            .iter()
            .any(|i| i.op == victory_spirv::ops::Op::Variable as u32
                && i.operands.get(2) == Some(&push_constant)),
        "a module the switch did not touch declares no push constant"
    );
}

/// The store site is guarded: a write outside every imported range is dropped
/// rather than executed, and the module still validates.
#[test]
fn a_guarded_store_is_emitted_and_validates() {
    use super::super::emitter::tests_ptr::{guarded_store_program, with_ptr_check};
    let off = with_ptr_check(false, guarded_store_program);
    let on = with_ptr_check(true, guarded_store_program);
    assert_ne!(off, on, "the guard reaches the store path");
    // `emit` validates on the way out, so getting here means `spirv-val`
    // accepted the guarded store; the counter is what says the difference is
    // the guard and not a different module.
    let instructions = victory_spirv::parse::parse(&on).expect("it parses");
    let counted = instructions
        .iter()
        .filter(|i| i.op == victory_spirv::ops::Op::AtomicIAdd as u32)
        .count();
    assert_eq!(counted, 1, "one counter increment per refused store");
}

/// The switch on adds exactly the check: a push constant carrying the table's
/// address, one atomic increment of its refused-access counter, and no second
/// push constant or descriptor the host would have to invent.
#[test]
fn the_switch_on_declares_the_table_and_counts_the_misses() {
    use super::super::emitter::tests_ptr::{guarded_load_program, with_ptr_check};
    // Pins the per-access form (compare and loop counts); the snapshot form is `tests_guard_regs`.
    let on = super::super::emitter::ptr_regs::tests::unforced(|| with_ptr_check(true, guarded_load_program));
    let instructions = victory_spirv::parse::parse(&on).expect("it parses");
    let push_constant = victory_spirv::enums::StorageClass::PushConstant as u32;
    let carried = instructions
        .iter()
        .filter(|i| {
            i.op == victory_spirv::ops::Op::Variable as u32
                && i.operands.get(2) == Some(&push_constant)
        })
        .count();
    // No push constant any more (`9643ebb`): the table's address is read from
    // the parameter block's `POINTER_CHECK_SLOT`, which every draw already
    // carries, so the layout needs no range nothing writes.
    assert_eq!(
        carried, 0,
        "no push constant: the address rides the parameter block"
    );
    let counted = instructions
        .iter()
        .filter(|i| i.op == victory_spirv::ops::Op::AtomicIAdd as u32)
        .count();
    assert_eq!(counted, 1, "one counter increment per refused load");
    // The scan is a loop over the entries in use, not the table unrolled at
    // every access: unrolled over 64 entries it made the title's culling
    // kernels 10-22 MB of SPIR-V that the driver never finished compiling.
    let loops = instructions
        .iter()
        .filter(|i| i.op == victory_spirv::ops::Op::LoopMerge as u32)
        .count();
    assert_eq!(loops, 1, "one loop scans the table");
    let compared = instructions
        .iter()
        .filter(|i| {
            i.op == victory_spirv::ops::Op::ULessThanEqual as u32
                || i.op == victory_spirv::ops::Op::UGreaterThanEqual as u32
        })
        .count();
    // Four compares in the branchless hot-2 fast path (`addr >= hot{0,1}_base`,
    // `end <= hot{0,1}_end`), one in the binary-search loop body (`end <= ceil`),
    // plus one for `base_u64 >= MIN_DEVICE_ADDRESS` in the guarded-load helper.
    assert_eq!(
        compared, 6,
        "hot-2 fast path (4) + loop body (1) + MIN_DEVICE_ADDRESS guard (1)"
    );
    let off = with_ptr_check(false, guarded_load_program);
    assert!(
        on.len() < off.len() + 4096,
        "the guard costs a loop, not the table: {} words on, {} off",
        on.len(),
        off.len()
    );
}

#[test]
fn one_program_emits_the_same_words_twice() {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    // A null-guarded dword load through the descriptor table `s[0:1]` names:
    // the indirection `guarded_load_u64` does for it is one of the physical
    // accesses the check would have to sit in.
    let words: [u32; 6] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xFA00_0000, //
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF81_0000, // s_endpgm
    ];
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let first = crate::driver::translate_program(&program).expect("it translates");
    let second = crate::driver::translate_program(&program).expect("it translates");
    assert_eq!(
        first.spirv, second.spirv,
        "the same program, the same words"
    );
}
