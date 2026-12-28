//! Unit tests for `VICTORY_BARRIER_ENHANCED_RANGES` (`barrier_ranges::enhanced`).

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use super::*;
use crate::barrier_ranges::Access;
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
use crate::stream::Stream;

fn cs_uav() -> Barrier {
    Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE,
    }
}

fn cs_to_ps() -> Barrier {
    Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ,
    }
}

fn global_fence() -> Barrier {
    Barrier::Memory {
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    }
}

fn meta(ranges: &[(u64, u64)], buffer_only: bool) -> EnhancedMeta {
    EnhancedMeta::from_ranges(ranges.to_vec(), buffer_only, false, false).unwrap()
}

fn hint(reads: &[(u64, u64)], writes: &[(u64, u64)], args: Option<(u64, u64)>) -> Command {
    Command::DispatchHint(DispatchHint {
        writes: WriteSet::Known(writes.iter().copied().collect()),
        args,
        args_in_uav: false,
        access: Some(Access::new(reads.to_vec(), writes.to_vec())),
    })
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn dispatch_indirect() -> Command {
    Command::DispatchIndirect { buffer: vk::Buffer::null(), offset: 0 }
}

fn bar(b: Barrier) -> Command {
    Command::Barrier(vec![b])
}

#[test]
fn flag_parsing_is_strict_and_default_off() {
    assert!(!parse_flag(None));
    assert!(!parse_flag(Some("")));
    assert!(!parse_flag(Some("0")));
    assert!(!parse_flag(Some("off")));
    assert!(!parse_flag(Some("false")));
    assert!(parse_flag(Some("1")));
    assert!(parse_flag(Some("on")));
    assert!(parse_flag(Some("true")));
    assert!(parse_flag(Some(" ON ")));
    assert!(parse_flag(Some("True")));
}

#[test]
fn meta_merge_unions_ranges_and_enforces_cap() {
    let a = EnhancedMeta::from_ranges(vec![(0x1000, 0x100)], true, true, false).unwrap();
    let b = EnhancedMeta::from_ranges(vec![(0x1080, 0x100), (0x3000, 0x40)], false, true, true).unwrap();
    let m = a.merge(&b).unwrap();
    assert_eq!(&*m.ranges, &[(0x1000, 0x180), (0x3000, 0x40)]);
    assert!(!m.buffer_only);
    assert!(m.read_only);
    assert!(m.has_zero_sync);

    let many: Vec<Range> = (0..MAX_ENHANCED_INTERVALS as u64)
        .map(|i| (0x10000 + i * 0x100, 0x40))
        .collect();
    let full = EnhancedMeta::from_ranges(many, true, false, false).unwrap();
    let extra = meta(&[(0x90000, 0x40)], true);
    assert!(full.merge(&extra).is_none(), "past cap must fall back to global");
}

#[test]
fn duplicate_rule_drops_redundant_and_respects_intervening_writes_and_scopes() {
    let cmds = vec![
        bar(cs_uav()),                  // ord 0, idx 0: kept (A)
        bar(cs_uav()),                  // ord 1, idx 1: dup of A (same) -> dropped
        bar(cs_uav()),                  // ord 2, idx 2: dup subset of A -> dropped
        hint(&[], &[(0x2000, 0x100)], None),
        dispatch(),                     // writes B (disjoint from A)
        bar(cs_uav()),                  // ord 3, idx 5: A still clean -> dropped
        bar(cs_to_ps()),                // ord 4, idx 6: wider dst_stage than cs_uav -> kept
        hint(&[], &[(0x1050, 0x10)], None),
        dispatch(),                     // writes overlapping slice of A
        bar(cs_uav()),                  // ord 5, idx 9: A was written -> kept
    ];
    let er = vec![
        (0, meta(&[(0x1000, 0x100)], true)),
        (1, meta(&[(0x1000, 0x100)], true)),
        (2, meta(&[(0x1020, 0x40)], true)),
        (3, meta(&[(0x1000, 0x80)], false)), // texture subset also safe for rule (a)
        (4, meta(&[(0x1000, 0x100)], true)),
        (5, meta(&[(0x1000, 0x100)], true)),
    ];
    let p = plan(&cmds, &er, |_, _| true);
    // idx 0 is dropped as empty-before-covering idx 1 (pinning idx 1); idx 2 and 5 are dupes of idx 1.
    assert_eq!(p.dropped, vec![0, 2, 5]);
    assert_eq!(p.stats.dropped_empty_before_covering, 1);
    assert_eq!(p.stats.dropped_dup, 2);
    assert_eq!(p.stats.kept_pinned, 1);
}

#[test]
fn disjoint_before_drops_buffer_and_texture_but_keeps_on_overlap_or_no_fence() {
    // Without a prior covering global fence, cannot drop via (b1).
    let no_fence_cmds = vec![
        hint(&[], &[(0x2000, 0x100)], None),
        dispatch(),
        bar(cs_uav()), // ord 0, idx 2: kept (no global fence)
    ];
    let p0 = plan(&no_fence_cmds, &[(0, meta(&[(0x1000, 0x100)], true))], |_, _| true);
    assert!(p0.dropped.is_empty());
    assert_eq!(p0.stats.kept_no_fence, 1);

    // With a covering global fence before known dispatches:
    let cmds = vec![
        bar(global_fence()),                 // ord 0, idx 0: global fence
        hint(&[], &[(0x2000, 0x100)], None),
        dispatch(),                          // writes B
        bar(cs_uav()),                       // ord 1, idx 3: buf A untouched -> dropped (b1)
        bar(cs_uav()),                       // ord 2, idx 4: tex C untouched -> dropped (b1)
        bar(cs_uav()),                       // ord 3, idx 5: buf B overlaps 1 byte -> kept
    ];
    let er = vec![
        (1, meta(&[(0x1000, 0x100)], true)),
        (2, meta(&[(0x4000, 0x200)], false)),
        (3, meta(&[(0x20ff, 0x10)], true)),
    ];
    let p = plan(&cmds, &er, |_, _| true);
    assert_eq!(p.dropped, vec![3, 4]);
    assert_eq!(p.stats.dropped_disjoint_before, 2);
    assert_eq!(p.stats.kept_overlap_before, 1);
}

#[test]
fn disjoint_after_is_buffer_only_and_pins_covering_barrier() {
    // Buffer A followed by dispatch touching B, then covering barrier q (also ranged on A -> pinned!).
    let cmds = vec![
        bar(cs_uav()),                       // ord 0, idx 0: buffer A -> dropped (b2)
        bar(cs_uav()),                       // ord 1, idx 1: texture C -> KEPT (b2 disabled for textures!)
        hint(&[(0x2000, 0x100)], &[], None),
        dispatch(),                          // reads B (disjoint from A)
        bar(cs_uav()),                       // ord 2, idx 4: covers A (and would be dup of nothing) -> pinned!
    ];
    let er = vec![
        (0, meta(&[(0x1000, 0x100)], true)),
        (1, meta(&[(0x5000, 0x100)], false)),
        (2, meta(&[(0x1000, 0x100)], true)),
    ];
    let p = plan(&cmds, &er, |_, _| true);
    assert_eq!(p.dropped, vec![0]);
    assert_eq!(p.stats.dropped_disjoint_after, 1);
    assert_eq!(p.stats.kept_pinned, 1);

    // Indirect dispatch whose args overlap A must prevent (b2) from dropping barrier on A.
    let ind_cmds = vec![
        bar(cs_uav()),
        hint(&[(0x2000, 0x100)], &[], Some((0x1040, 12))),
        dispatch_indirect(),
        bar(global_fence()),
    ];
    let p_ind = plan(&ind_cmds, &[(0, meta(&[(0x1000, 0x100)], true))], |_, _| true);
    assert!(p_ind.dropped.is_empty());

    // When `p` is immediately followed by a covering barrier `q` with no work in between:
    let empty_cmds = vec![
        bar(cs_uav()),       // ord 0, idx 0: buffer A -> dropped (empty before covering)
        bar(global_fence()), // ord 1, idx 1: covers A
    ];
    let p_empty = plan(&empty_cmds, &[(0, meta(&[(0x1000, 0x100)], true))], |_, _| true);
    assert_eq!(p_empty.dropped, vec![0]);
    assert_eq!(p_empty.stats.dropped_empty_before_covering, 1);

    // Wait: when `p` IS a duplicate of nothing AND `q` is also ranged on A with a dispatch reading A:
    // `p` must be KEPT (RAW hazard on A).
    let raw_cmds = vec![
        bar(cs_uav()),
        hint(&[(0x1020, 0x20)], &[], None),
        dispatch(),
        bar(global_fence()),
    ];
    let p_raw = plan(&raw_cmds, &[(0, meta(&[(0x1000, 0x100)], true))], |_, _| true);
    assert!(p_raw.dropped.is_empty());
}

#[test]
fn bails_on_conditional_and_begin_rendering() {
    let cond = vec![
        Command::BeginConditional { buffer: vk::Buffer::null(), offset: 0, inverted: false },
        bar(cs_uav()),
        bar(cs_uav()),
        Command::EndConditional,
    ];
    let er = vec![
        (0, meta(&[(0x1000, 0x100)], true)),
        (1, meta(&[(0x1000, 0x100)], true)),
    ];
    assert!(plan(&cond, &er, |_, _| true).dropped.is_empty());

    let rend = vec![
        Command::BeginRendering { color: vec![], depth: None, extent: vk::Extent2D::default(), clears: vec![] },
        bar(cs_uav()),
        bar(cs_uav()),
        Command::EndRendering,
    ];
    assert!(plan(&rend, &er, |_, _| true).dropped.is_empty());
}

#[test]
fn stream_coalescing_merges_or_drops_enhanced_meta_and_bisect_keeps_ordinals() {
    let mut s = Stream::new();
    s.barrier_with_enhanced_ranges(vec![cs_uav()], false, Some(meta(&[(0x1000, 0x40)], true)));
    s.barrier_with_enhanced_ranges(vec![cs_uav()], false, Some(meta(&[(0x1040, 0x40)], true)));
    assert_eq!(s.enhanced_ranges().len(), 1);
    assert_eq!(&*s.enhanced_ranges()[0].1.ranges, &[(0x1000, 0x80)]);

    // Coalescing with a global barrier (None) removes metadata conservatively.
    s.barrier_with_enhanced_ranges(vec![global_fence()], false, None);
    assert!(s.enhanced_ranges().is_empty());

    // Starting with a global barrier and coalescing a ranged one stays global.
    s.clear();
    s.barrier_with_enhanced_ranges(vec![global_fence()], false, None);
    s.barrier_with_enhanced_ranges(vec![cs_uav()], false, Some(meta(&[(0x1000, 0x40)], true)));
    assert!(s.enhanced_ranges().is_empty());

    // Skipping ordinal 0 via `enabled_cmd` must keep ordinal 1 and 2 aligned!
    let cmds = vec![
        bar(global_fence()), // ord 0, idx 0: skipped by enabled_cmd
        bar(cs_uav()),       // ord 1, idx 1: buffer A -> dropped (empty before covering idx 2)
        bar(cs_uav()),       // ord 2, idx 2: covers A -> pinned
    ];
    let er = vec![
        (1, meta(&[(0x1000, 0x100)], true)),
        (2, meta(&[(0x1000, 0x100)], true)),
    ];
    let p = plan(&cmds, &er, |_, idx| idx != 0);
    assert_eq!(p.dropped, vec![1]);
    assert_eq!(p.stats.dropped_empty_before_covering, 1);
    assert_eq!(p.stats.kept_pinned, 1);

    // With an intervening read-only dispatch disjoint from A, rule (a) drops idx 3 as dup of idx 1.
    let cmds_dup = vec![
        bar(global_fence()),                 // ord 0, idx 0: skipped
        bar(cs_uav()),                       // ord 1, idx 1: texture A -> kept (no b2 for textures)
        hint(&[(0x2000, 0x100)], &[], None),
        dispatch(),                          // reads B
        bar(cs_uav()),                       // ord 2, idx 4: texture A -> dup of idx 1
    ];
    let er_dup = vec![
        (1, meta(&[(0x1000, 0x100)], false)),
        (2, meta(&[(0x1000, 0x100)], false)),
    ];
    let p_dup = plan(&cmds_dup, &er_dup, |_, idx| idx != 0);
    assert_eq!(p_dup.dropped, vec![4]);
    assert_eq!(p_dup.stats.dropped_dup, 1);
}
