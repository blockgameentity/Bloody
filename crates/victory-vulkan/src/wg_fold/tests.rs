use super::*;

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = vec![(((operands.len() + 1) as u32) << 16) | op];
    v.extend_from_slice(operands);
    v
}

fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// A compute module with `LocalSize`, reading `WorkgroupId` (builtin 26) and, if asked, a second built-in.
fn module(local: [u32; 3], extra: Option<u32>, body: &[Vec<u32>]) -> Vec<u8> {
    module_c(local, extra, &[], body)
}

/// [`module`] with extra global instructions (constants) before the function.
fn module_c(local: [u32; 3], extra: Option<u32>, globals: &[Vec<u32>], body: &[Vec<u32>]) -> Vec<u8> {
    // ids: 1 main, 2 void, 3 fn, 4 uint, 5 uvec3, 6 ptr, 7 wid, 8 extra var, 9.. results
    let mut w = vec![0x0723_0203, 0x0001_0300, 0, 20, 0];
    w.extend(inst(17, &[1])); // OpCapability Shader
    w.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    let mut ep = vec![5, 1];
    ep.extend(string("main"));
    ep.push(7);
    if extra.is_some() {
        ep.push(8);
    }
    w.extend(inst(15, &ep));
    w.extend(inst(16, &[1, 17, local[0], local[1], local[2]]));
    w.extend(inst(71, &[7, 11, 26]));
    if let Some(b) = extra {
        w.extend(inst(71, &[8, 11, b]));
    }
    w.extend(inst(19, &[2]));
    w.extend(inst(33, &[3, 2]));
    w.extend(inst(21, &[4, 32, 0]));
    w.extend(inst(23, &[5, 4, 3]));
    w.extend(inst(32, &[6, 1, 5]));
    w.extend(inst(59, &[6, 7, 1]));
    if extra.is_some() {
        w.extend(inst(59, &[6, 8, 1]));
    }
    for g in globals {
        w.extend_from_slice(g);
    }
    w.extend(inst(54, &[2, 1, 0, 3]));
    w.extend(inst(248, &[10]));
    w.extend(inst(61, &[5, 11, 7]));
    for b in body {
        w.extend_from_slice(b);
    }
    w.extend(inst(253, &[]));
    w.extend(inst(56, &[]));
    w[3] = 40;
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn words(m: &[u8]) -> Vec<u32> {
    m.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Opcodes of the module, in order.
fn ops(m: &[u8]) -> Vec<u32> {
    let w = words(m);
    let mut at = 5;
    let mut out = Vec::new();
    while at < w.len() {
        out.push(w[at] & 0xffff);
        at += (w[at] >> 16) as usize;
    }
    out
}

#[test]
fn eight_threads_fold_to_sixty_four() {
    let m = module([8, 1, 1], None, &[]);
    let f = fold(&m, 64).expect("folds");
    assert_eq!((f.k, f.local), (8, [8, 1, 1]));
    assert_eq!(local_size(&f.spirv), Some([64, 1, 1]));
    let o = ops(&f.spirv);
    // The tail guard is a selection with an early return, and the group id load became a remap.
    assert!(o.contains(&247) && o.contains(&250), "{o:?}");
    assert_eq!(o.iter().filter(|x| **x == 253).count(), 2, "an early return and the end");
    assert!(o.contains(&134) && o.contains(&132), "UDiv and IMul of the group id remap: {o:?}");
    // Every word still parses to the module's end, with the id bound grown.
    let w = words(&f.spirv);
    assert!(w[3] > 40);
    let mut at = 5;
    while at < w.len() {
        at += (w[at] >> 16) as usize;
    }
    assert_eq!(at, w.len());
}

#[test]
fn k_follows_the_threads_and_the_shape() {
    assert_eq!(fold(&module([8, 4, 1], None, &[]), 64).expect("folds").k, 2);
    assert_eq!(fold(&module([32, 1, 1], None, &[]), 128).expect("folds").k, 4);
    assert_eq!(fold(&module([5, 1, 1], None, &[]), 64).expect("folds").k, 13);
    assert_eq!(fold(&module([8, 8, 1], None, &[]), 64).err(), Some("workgroup already wide"));
}

#[test]
fn a_fold_stays_within_the_devices_limits() {
    let k = |local, threads, limits| fold_within(&module(local, None, &[]), threads, false, limits).map(|f| f.k);
    let small = Limits { size_x: 128, invocations: 128, subgroup: 0, shared_memory: 49152 };
    assert_eq!(k([8, 1, 1], 64, small), Ok(8));
    assert_eq!(k([8, 1, 1], 512, small), Ok(16), "128 invocations, not 512");
    assert_eq!(k([4, 8, 1], 512, small), Ok(4), "the invocations of all three axes");
    assert_eq!(k([8, 1, 1], 512, Limits { size_x: 32, ..small }), Ok(4), "the x axis");
    assert_eq!(k([8, 1, 1], 512, Limits { size_x: 8, ..small }), Err("no room to fold"));
    // The RTX 4090's numbers are the constants this had.
    assert_eq!((k([8, 1, 1], 512, Limits::OFFLINE), k([8, 1, 1], 4096, Limits::OFFLINE)), (Ok(64), Ok(128)));
    let mut vk_limits = vk::PhysicalDeviceLimits::default();
    vk_limits.max_compute_work_group_size = [1024; 3];
    vk_limits.max_compute_work_group_invocations = 1024;
    vk_limits.max_compute_shared_memory_size = 49152;
    assert_eq!(Limits::of(&vk_limits, 32), Limits::OFFLINE);
}

#[test]
fn a_subgroup_module_folds_for_the_devices_own_width() {
    let k = |local, subgroup| {
        let m = module_c(local, None, &scope_consts(), &[ballot(20)]);
        fold_within(&m, 128, false, Limits { subgroup, ..Limits::OFFLINE }).map(|f| f.k)
    };
    assert_eq!((k([32, 1, 1], 32), k([64, 1, 1], 64)), (Ok(4), Ok(2)));
    assert_eq!(k([32, 1, 1], 64), Err("a subgroup operation"), "half a wave of a 64-lane device");
}

#[test]
fn a_module_that_sees_other_invocations_is_left_alone() {
    // NumWorkgroups (24), LocalInvocationIndex (29), SubgroupLocalInvocationId (41), loaded.
    for builtin in [24, 29, 41] {
        let body = [inst(61, &[5, 12, 8])];
        let m = module([8, 1, 1], Some(builtin), &body);
        assert!(fold(&m, 64).is_err(), "builtin {builtin}");
    }
    // OpControlBarrier, a subgroup ballot.
    assert_eq!(fold(&module([8, 1, 1], None, &[inst(224, &[4, 4, 0])]), 64).err(), Some("a workgroup barrier"));
    assert_eq!(fold(&module([8, 1, 1], None, &[inst(339, &[4, 13, 4, 4])]), 64).err(), Some("a subgroup operation"));
    // A spin's reads.
    assert!(fold(&module([8, 1, 1], None, &[inst(227, &[4, 13, 7, 4, 0])]), 64).is_err());
}

#[test]
fn the_x_push_sits_in_the_layouts_guard_range() {
    assert_eq!(X_PUSH_OFFSET, crate::command::POINTER_CHECK_OFFSET);
}

#[test]
fn a_big_module_is_not_compiled_twice() {
    let mut m = module([8, 1, 1], None, &[]);
    m.resize(MAX_SPIRV_BYTES + 4, 0);
    assert_eq!(fold(&m, 64).err(), Some("module too large to compile twice"));
}

#[test]
fn defaults_to_sixty_four_threads_with_zero_rollback() {
    assert_eq!(target_from(None), Some(64));
    assert_eq!(target_from(Some("")), Some(64));
    assert_eq!(target_from(Some("1")), Some(64));
    assert_eq!(target_from(Some("0")), None);
    assert_eq!(target_from(Some("128")), Some(128));
    assert_eq!(target_from(Some("1")), Some(64));
    if std::env::var_os("VICTORY_WG_FOLD").is_none() {
        assert_eq!(target(), Some(64));
        assert!(enabled());
    }
}

#[test]
fn folds_thirty_two_and_eight_by_four_by_one_to_sixty_four() {
    let f32 = fold(&module([32, 1, 1], None, &[]), 64).expect("32x1x1 folds");
    assert_eq!((f32.k, f32.local), (2, [32, 1, 1]));
    assert_eq!(local_size(&f32.spirv), Some([64, 1, 1]));

    let f8x4 = fold(&module([8, 4, 1], None, &[]), 64).expect("8x4x1 folds");
    assert_eq!((f8x4.k, f8x4.local), (2, [8, 4, 1]));
    assert_eq!(local_size(&f8x4.spirv), Some([16, 4, 1]));
}

#[test]
fn rejects_core_group_ops() {
    assert_eq!(fold(&module([8, 1, 1], None, &[inst(269, &[4, 13, 4, 0, 4])]), 64).err(), Some("a subgroup operation"));
}


#[test]
fn guard_redirects_entry_phi_parents_without_changing_values() {
    let source = module([8, 1, 1], None, &[
        inst(81, &[4, 12, 11, 0]),
        inst(249, &[13]),
        inst(248, &[13]),
        inst(245, &[4, 14, 12, 10]),
    ]);
    let w = words(&fold(&source, 64).unwrap().spirv);
    let mut label = 0;
    let mut predecessor = 0;
    let mut at = 5;
    while at < w.len() {
        match w[at] & 0xffff {
            248 => label = w[at + 1],
            249 if w[at + 1] == 13 => predecessor = label,
            245 => {
                assert_ne!(predecessor, 10);
                assert_ne!(predecessor, 0);
                assert_eq!(&w[at + 3..at + 5], &[12, predecessor]);
                return;
            }
            _ => {}
        }
        at += (w[at] >> 16) as usize;
    }
    panic!("missing phi");
}

/// Evaluate the emitted guard's scalar data flow through its first branch.
/// Only X is extracted, so vector inputs can hold just their first component.
fn guard_exits(w: &[u32], pushed: u32, grid: u32, group: u32, lane: u32) -> bool {
    let mut reg = vec![0u32; w[3] as usize];
    let mut at = 5;
    while at < w.len() {
        let end = at + (w[at] >> 16) as usize;
        let a = &w[at + 1..end];
        let value = |i: usize| reg[a[i] as usize];
        let result = match w[at] & 0xffff {
            71 if a[1] == 11 => {
                let v = match a[2] {
                    24 => grid,
                    26 => group,
                    27 => lane,
                    _ => unreachable!(),
                };
                reg[a[0] as usize] = v;
                None
            }
            43 => Some(a[2]),
            65 => Some(pushed),
            61 | 81 => Some(value(2)),
            128 => Some(value(2).wrapping_add(value(3))),
            132 => Some(value(2).wrapping_mul(value(3))),
            134 => Some(value(2) / value(3)),
            166 => Some(value(2) | value(3)),
            169 => Some(if value(2) != 0 { value(3) } else { value(4) }),
            170 => Some(u32::from(value(2) == value(3))),
            171 => Some(u32::from(value(2) != value(3))),
            174 => Some(u32::from(value(2) >= value(3))),
            250 => return value(0) != 0,
            _ => None,
        };
        if let Some(v) = result {
            reg[a[1] as usize] = v;
        }
        at = end;
    }
    panic!("missing guard")
}

#[test]
fn indirect_and_direct_guard_cover_each_group_once_even_at_wrap() {
    for local in [[8, 4, 1], [5, 1, 1]] {
        let f = fold_indirect(&module(local, None, &[]), 64).unwrap();
        let w = words(&f.spirv);
        for n in [1u32, 2, 5, 37] {
            for (pushed, grid) in [(0, n), (n, n.div_ceil(f.k))] {
                let mut covered = Vec::new();
                for group in 0..grid {
                    for sub in 0..f.k {
                        if !guard_exits(&w, pushed, grid, group, sub * local[0]) {
                            covered.push(group * f.k + sub);
                        }
                    }
                }
                assert_eq!(covered, (0..n).collect::<Vec<_>>());
            }
        }
        let last = u32::MAX / f.k;
        for group in [last - 1, last, last + 1, u32::MAX - 1] {
            for sub in 0..f.k {
                let x = u64::from(group) * u64::from(f.k) + u64::from(sub);
                assert_eq!(guard_exits(&w, 0, u32::MAX, group, sub * local[0]), x >= u64::from(u32::MAX));
            }
        }
    }
}

/// `VICTORY_FOLD_SPV=<file.spv>` (a translated module from the SPIR-V cache): prints whether it folds to 64 threads
/// directly and with the indirect guard, and why not. `eed314ce` (`CS_Primary_GatherCopy`, 8x4x1, indirect) is the
/// case that asked: it names `SubgroupLocalInvocationId` / `LocalInvocationIndex` in its interface but never loads them.
#[test]
fn a_real_module_from_the_cache_folds_or_says_why() {
    let Some(path) = std::env::var_os("VICTORY_FOLD_SPV") else { return };
    let spirv = std::fs::read(&path).expect("VICTORY_FOLD_SPV");
    for (what, r) in [("direct", fold(&spirv, 64)), ("indirect", fold_indirect(&spirv, 64))] {
        match r {
            Ok(f) => eprintln!("fold {what}: k={} local={:?} -> {:?} ({} -> {} bytes)", f.k, f.local, local_size(&f.spirv), spirv.len(), f.spirv.len()),
            Err(why) => eprintln!("fold {what}: refused: {why}"),
        }
    }
}

/// `uint` constants 20 (Subgroup scope, 3) and 21 (Workgroup scope, 2) for the subgroup tests.
fn scope_consts() -> Vec<Vec<u32>> {
    vec![inst(43, &[4, 20, 3]), inst(43, &[4, 21, 2])]
}

/// `OpGroupNonUniformBallot %uint %13 %scope %4` (an op with a scope operand; types are not checked here).
fn ballot(scope: u32) -> Vec<u32> {
    inst(339, &[4, 13, scope, 4])
}

#[test]
fn a_subgroup_op_folds_only_when_the_group_is_whole_subgroups() {
    let g = scope_consts();
    let mut results = Vec::new();
    for (local, sg, scope) in [
        ([32, 1, 1], 32, 20),
        ([32, 1, 1], 0, 20),
        ([32, 1, 1], 32, 21),
        ([8, 1, 1], 32, 20),
        ([8, 4, 1], 32, 20),
        ([32, 1, 1], 64, 20),
    ] {
        let m = module_c(local, None, &g, &[ballot(scope)]);
        results.push(fold_subgroup(&m, 64, false, sg).map(|f| f.k));
    }
    assert_eq!(
        results,
        [
            Ok(2),
            Err("a subgroup operation"),
            Err("a subgroup operation"),
            Err("a subgroup operation"),
            Err("a subgroup operation"),
            Err("a subgroup operation")
        ]
    );
}

#[test]
fn the_lane_id_builtins_are_read_in_a_subgroup_fold_only() {
    let g = scope_consts();
    for builtin in [36, 41] {
        let body = [inst(61, &[5, 12, 8])];
        let m = module_c([32, 1, 1], Some(builtin), &g, &body);
        assert_eq!(fold_subgroup(&m, 64, false, 32).map(|f| f.k), Ok(2), "builtin {builtin}");
        assert!(fold(&m, 64).is_err(), "builtin {builtin} without the subgroup fold");
        // SubgroupId / NumSubgroups depend on the workgroup's shape: never.
        let _ = builtin;
    }
    for builtin in [38, 40] {
        let m = module_c([32, 1, 1], Some(builtin), &g, &[inst(61, &[5, 12, 8])]);
        assert!(fold_subgroup(&m, 64, false, 32).is_err(), "builtin {builtin}");
    }
}

#[test]
fn the_size_cap_follows_the_default() {
    assert_eq!(max_spirv_bytes(), MAX_SPIRV_BYTES);
}

mod lazy_bind {
    use ash::vk::{self, Handle};

    use super::super::{Binding, Bound};

    const BASE: u64 = 0x10;
    const FOLDED: u64 = 0x20;

    fn binding() -> Binding {
        Binding { indirect: false, k: 2, folded: vk::Pipeline::from_raw(FOLDED) }
    }

    /// A command buffer's compute state, as `bind_pipeline` / `use_folded` / `dispatch` drive it.
    struct Sim {
        bound: Option<Bound>,
        gpu: u64,
        binds: u32,
        lazy: bool,
    }

    impl Sim {
        fn new(lazy: bool) -> Self {
            Self { bound: None, gpu: 0, binds: 0, lazy }
        }

        /// The title's `SetPipelineState` of the base pipeline.
        fn title_bind(&mut self) {
            self.bound = Some(Bound::at_bind(binding(), vk::Pipeline::from_raw(BASE), vk::PipelineLayout::null(), self.lazy));
            if !self.lazy {
                self.gpu = BASE;
                self.binds += 1;
            }
        }

        /// A dispatch: the folded sibling when `folded`, else the base. Returns the pipeline the GPU runs.
        fn dispatch(&mut self, folded: bool) -> u64 {
            let mut b = self.bound.expect("a pipeline");
            if let Some(p) = b.want(folded) {
                self.gpu = p.as_raw();
                self.binds += 1;
            }
            self.bound = Some(b);
            self.gpu
        }
    }

    #[test]
    fn a_dispatch_runs_the_pipeline_it_names_whether_the_bind_was_recorded_or_left() {
        for lazy in [false, true] {
            let mut s = Sim::new(lazy);
            s.title_bind();
            assert_eq!(s.dispatch(true), FOLDED, "lazy={lazy}");
            assert_eq!(s.dispatch(true), FOLDED, "a second folded dispatch needs no bind");
            assert_eq!(s.dispatch(false), BASE, "an unfolded dispatch (X below K) goes back to the base");
            assert_eq!(s.dispatch(true), FOLDED);
            s.title_bind();
            assert_eq!(s.dispatch(false), BASE, "a fresh title bind starts on the base");
        }
    }

    #[test]
    fn lazy_records_one_bind_per_folded_dispatch_where_eager_records_two() {
        let (mut eager, mut lazy) = (Sim::new(false), Sim::new(true));
        for _ in 0..10 {
            for s in [&mut eager, &mut lazy] {
                s.title_bind();
                assert_eq!(s.dispatch(true), FOLDED);
            }
        }
        assert_eq!((eager.binds, lazy.binds), (20, 10));
    }

    #[test]
    fn lazy_never_binds_a_pipeline_that_does_not_run_and_never_more_than_eager() {
        // title binds the base again before every dispatch of a mixed run
        let (mut eager, mut lazy) = (Sim::new(false), Sim::new(true));
        let wants = [true, false, true, true, false, false, true];
        for &w in &wants {
            for s in [&mut eager, &mut lazy] {
                s.title_bind();
                assert_eq!(s.dispatch(w), if w { FOLDED } else { BASE });
            }
        }
        assert!(lazy.binds <= eager.binds, "{} vs {}", lazy.binds, eager.binds);
        assert_eq!(lazy.binds, wants.len() as u32, "exactly one bind per dispatch");
    }

    #[test]
    fn a_dispatch_on_the_base_right_after_a_lazy_bind_binds_it_once() {
        let mut s = Sim::new(true);
        s.title_bind();
        assert_eq!((s.dispatch(false), s.binds), (BASE, 1));
        assert_eq!((s.dispatch(false), s.binds), (BASE, 1), "and not again");
    }

    #[test]
    fn at_bind_starts_on_the_base_not_deferred_unless_asked() {
        let b = Bound::at_bind(binding(), vk::Pipeline::from_raw(BASE), vk::PipelineLayout::null(), false);
        assert_eq!((b.on_folded, b.deferred), (false, false));
        assert!(Bound::at_bind(binding(), vk::Pipeline::from_raw(BASE), vk::PipelineLayout::null(), true).deferred);
    }
}

/// Checks `VkPushConstantRange` validity (`00292`, `00294`, `00297`, `00298`, `00299`)
/// and `vkCmdPushConstants` coverage (`01795`, `01796`) on CPU.
fn push_range_error(ranges: &[vk::PushConstantRange], max_bytes: u32) -> Option<String> {
    let mut seen_stages = vk::ShaderStageFlags::empty();
    for r in ranges {
        if r.size == 0 || r.size % 4 != 0 || r.offset % 4 != 0 {
            return Some(format!("bad range alignment/size: {r:?}"));
        }
        if r.offset.checked_add(r.size).is_none_or(|end| end > max_bytes) {
            return Some(format!("range {r:?} exceeds maxPushConstantsSize {max_bytes}"));
        }
        if seen_stages.intersects(r.stage_flags) {
            return Some(format!("overlapping stage flags in {r:?}"));
        }
        seen_stages |= r.stage_flags;
    }
    None
}

fn push_call_error(
    ranges: &[vk::PushConstantRange],
    stages: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
) -> Option<String> {
    if stages == vk::ShaderStageFlags::empty() || size == 0 || offset % 4 != 0 || size % 4 != 0 {
        return Some(format!("bad push call: {stages:?} {offset}+{size}"));
    }
    let Some(end) = offset.checked_add(size) else {
        return Some(format!("overflow: {offset}+{size}"));
    };
    // VUID-vkCmdPushConstants-offset-01795: every stage bit and byte must be covered.
    let mut bits = stages.as_raw();
    while bits != 0 {
        let bit = vk::ShaderStageFlags::from_raw(bits & bits.wrapping_neg());
        bits &= bits - 1;
        for byte in offset..end {
            let covered = ranges
                .iter()
                .any(|r| r.stage_flags.contains(bit) && byte >= r.offset && byte < r.offset + r.size);
            if !covered {
                return Some(format!("VUID-01795: stage {bit:?} byte {byte} uncovered by {ranges:?}"));
            }
        }
    }
    // VUID-vkCmdPushConstants-offset-01796: overlapping range stages must be subset of call stages.
    for r in ranges {
        let overlaps = offset < r.offset + r.size && r.offset < end;
        if overlaps && !stages.contains(r.stage_flags) {
            return Some(format!("VUID-01796: push {stages:?} misses stages in {r:?}"));
        }
    }
    None
}

#[test]
fn every_push_fits_its_layouts_declared_ranges() {
    use crate::command::{PUSH_CONSTANT_BYTES, QUAD_MASK_OFFSET, QUAD_MASK_STAGES};
    use crate::pipeline::title_push_ranges;

    // Title layout (`Layout::new`) across switch combinations and device limits.
    for (quad_on, fold_on, max_bytes, want_fold) in [
        (false, false, PUSH_CONSTANT_BYTES, false),
        (true, false, PUSH_CONSTANT_BYTES, false),
        (false, true, PUSH_CONSTANT_BYTES, false),
        (true, true, PUSH_CONSTANT_BYTES, false),
        (false, true, 256, true),
        (true, true, 256, true),
    ] {
        let (buf, len, has_fold) = title_push_ranges(quad_on, fold_on, max_bytes);
        let ranges = &buf[..len];
        assert_eq!(has_fold, want_fold, "({quad_on}, {fold_on}, {max_bytes})");
        assert_eq!(push_range_error(ranges, max_bytes), None, "{ranges:?}");
        if quad_on {
            assert_eq!(push_call_error(ranges, QUAD_MASK_STAGES, QUAD_MASK_OFFSET, 4), None);
        }
        if has_fold {
            assert_eq!(push_call_error(ranges, X_PUSH_STAGES, X_PUSH_OFFSET, X_PUSH_SIZE), None);
            // The pre-fix ALL-stage push violates VUID-vkCmdPushConstants-offset-01795.
            assert!(
                push_call_error(ranges, vk::ShaderStageFlags::ALL, X_PUSH_OFFSET, X_PUSH_SIZE)
                    .is_some()
            );
        } else {
            assert!(push_call_error(ranges, X_PUSH_STAGES, X_PUSH_OFFSET, X_PUSH_SIZE).is_some());
        }
    }

    // Internal and gate layouts: (name, stage, declared_size, push_size).
    let (v, f, c) = (
        vk::ShaderStageFlags::VERTEX,
        vk::ShaderStageFlags::FRAGMENT,
        vk::ShaderStageFlags::COMPUTE,
    );
    for (name, stage, declared, push) in [
        ("overlay.rs", v, 8u32, 8u32),
        ("depth_copy.rs", f, 8, 8),
        ("indirect_clamp plain/big_table", c, crate::indirect_clamp::shader::PUSH_BYTES, 64),
        ("indirect_clamp table", c, 248, 248),
        ("detile/serial.rs", c, crate::detile::PUSH_BYTES as u32, 72),
        ("detile/buffers.rs", c, 84, 84),
        ("accel_passes/decode.rs", c, 40, 40),
        ("gates/g26_stencil_copy.rs", f, 4, 4),
        ("gates/g13_draw_cost.rs", v, 4, 4),
        ("gates/g25_barrier_prices.rs", c, 8, 4),
    ] {
        let range = [vk::PushConstantRange::default().stage_flags(stage).offset(0).size(declared)];
        let limit = declared.max(PUSH_CONSTANT_BYTES);
        assert_eq!(push_range_error(&range, limit), None, "{name}");
        assert_eq!(push_call_error(&range, stage, 0, push), None, "{name}");
    }
}
