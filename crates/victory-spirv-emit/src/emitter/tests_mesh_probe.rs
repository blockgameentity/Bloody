//! `VICTORY_MESH_PROBE`: the probed position export validates with
//! `spirv-val` (with and without a parameter block, i.e. with and without the
//! counting atomics) and drops exactly the degenerate vertices.

use victory_shader::native::{HwStage, MeshIo, NativeProgram, RootParam, RootType, StageIo};

use super::sim::{self, Val};

const ENDPGM: u32 = 0xBF81_0000;
const SENDMSG_ALLOC: u32 = 0xBF90_0009;
/// `exp pos0 v0, v1, v2, v3 done` (target 12, en = 0xf).
const EXP_POS0: [u32; 2] = [0xF800_08CF, 0x0302_0100];
const LOCAL_INVOCATION_INDEX: u32 = 29;

fn program(pos: [f32; 4], with_block: bool) -> NativeProgram {
    let mut code = vec![0xBEFC_03FF, (1 << 12) | 4, SENDMSG_ALLOC];
    for (k, v) in pos.iter().enumerate() {
        code.push(0x7E00_02FF | ((k as u32) << 17)); // v_mov_b32 vk, literal
        code.push(v.to_bits());
    }
    code.extend(EXP_POS0);
    code.push(ENDPGM);
    let layout = if with_block {
        vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
    } else {
        vec![]
    };
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout,
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn vec4s(v: &Val, out: &mut Vec<[f32; 4]>) {
    if let Val::Comp(items) = v {
        if let [Val::Float(a), Val::Float(b), Val::Float(c), Val::Float(d)] = items.as_slice() {
            out.push([*a, *b, *c, *d]);
        } else {
            items.iter().for_each(|i| vec4s(i, out));
        }
    }
}

/// The first vertex's exported position under the probe.
fn exported(pos: [f32; 4]) -> [f32; 4] {
    let tr = crate::driver::translate_program(&program(pos, false)).expect("translates");
    assert!(crate::validate::validate(&tr.spirv).reason().is_none(), "invalid SPIR-V");
    let outcome = sim::run_with(&tr.spirv, &[(LOCAL_INVOCATION_INDEX, Val::Int(0))]);
    let mut found = Vec::new();
    outcome.vars.values().for_each(|v| vec4s(v, &mut found));
    found.into_iter().next().expect("a position was exported")
}

#[test]
fn the_probe_drops_degenerate_vertices_and_keeps_the_rest() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "wcull") };
    assert_eq!(exported([0.5, -0.25, 0.5, 1.0]), [0.5, -0.25, 0.5, 1.0]);
    assert_eq!(exported([100.0, 0.0, 0.5, 1.0]), [100.0, 0.0, 0.5, 1.0], "far is only counted under wcull");
    assert!(exported([0.5, 0.5, 0.5, 0.0]).iter().all(|c| c.is_nan()), "w = 0");
    assert!(exported([0.5, 0.5, 0.5, 1e-7]).iter().all(|c| c.is_nan()), "|w| < eps");
    assert!(exported([f32::INFINITY, 0.5, 0.5, 1.0]).iter().all(|c| c.is_nan()), "x not finite");
    assert_eq!(exported([0.5, 0.5, 0.5, -1.0]), [0.5, 0.5, 0.5, -1.0], "behind the eye is the clipper's");
}

#[test]
fn far_vertices_drop_under_wcull_far() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "wcull:far") };
    assert!(exported([100.0, 0.0, 0.5, 1.0]).iter().all(|c| c.is_nan()));
    assert_eq!(exported([10.0, 0.0, 0.5, 1.0]), [10.0, 0.0, 0.5, 1.0]);
}

#[test]
fn the_counting_atomics_validate() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "wcull:far") };
    let tr = victory_shader::emit::with_program("be45bb1201a39982", || {
        crate::driver::translate_program(&program([0.5, 0.5, 0.5, 1.0], true)).expect("translates")
    });
    assert!(crate::validate::validate(&tr.spirv).reason().is_none(), "invalid SPIR-V");
    let words: Vec<u32> = tr.spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    // OpAtomicIAdd (234): one per counter.
    let adds = words.iter().filter(|w| **w & 0xffff == 234).count();
    assert!(adds >= 3, "{adds} OpAtomicIAdd");
}

#[test]
fn off_by_default_the_export_is_unchanged() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var("VICTORY_MESH_PROBE") };
    assert_eq!(exported([0.5, 0.5, 0.5, 0.0]), [0.5, 0.5, 0.5, 0.0]);
}

#[test]
fn off_by_default_the_probe_leaves_a_finite_position_alone() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var("VICTORY_MESH_PROBE") };
    unsafe { std::env::remove_var("VICTORY_MESH_CULL") };
    assert_eq!(exported([0.5, 0.5, 0.5, 0.0]), [0.5, 0.5, 0.5, 0.0], "w = 0 is the clipper's");
    assert_eq!(exported([1e30, -1e30, 0.0, 1.0]), [1e30, -1e30, 0.0, 1.0], "huge but finite is kept");
    assert_eq!(exported([0.0, 0.0, -1.0, 1.0]), [0.0, 0.0, -1.0, 1.0], "the title's own killed vertex is kept");
}

#[test]
fn a_non_finite_position_is_exported_as_nan_by_default() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var("VICTORY_MESH_PROBE") };
    unsafe { std::env::remove_var("VICTORY_MESH_CULL") };
    let all_nan = |p: [f32; 4]| exported(p).iter().all(|c| c.is_nan());
    for k in 0..4 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0xffff_ffff)] {
            let mut p = [0.5, -0.25, 0.5, 1.0];
            p[k] = bad;
            assert!(all_nan(p), "component {k} = {bad:?}");
        }
    }
}

#[test]
fn mesh_cull_off_and_w_modes() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var("VICTORY_MESH_PROBE") };
    unsafe { std::env::set_var("VICTORY_MESH_CULL", "0") };
    assert_eq!(exported([f32::INFINITY, 0.5, 0.5, 1.0])[0], f32::INFINITY, "=0 keeps the title's value");
    unsafe { std::env::set_var("VICTORY_MESH_CULL", "w") };
    assert!(exported([0.0, 0.0, 0.0, 0.0]).iter().all(|c| c.is_nan()), "an unwritten slot");
    assert!(exported([0.5, 0.5, 0.5, 1e-7]).iter().all(|c| c.is_nan()), "|w| < eps");
    assert_eq!(exported([0.5, 0.5, 0.5, -1.0]), [0.5, 0.5, 0.5, -1.0]);
    assert_eq!(exported([100.0, 0.0, 0.5, 1.0]), [100.0, 0.0, 0.5, 1.0], "far is not a cull");
}

#[test]
fn the_cull_form_validates_with_and_without_a_parameter_block() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var("VICTORY_MESH_PROBE") };
    unsafe { std::env::remove_var("VICTORY_MESH_CULL") };
    for with_block in [false, true] {
        let tr = victory_shader::emit::with_program("be45bb1201a39982", || {
            crate::driver::translate_program(&program([0.5, 0.5, 0.5, 1.0], with_block)).expect("translates")
        });
        assert!(crate::validate::validate(&tr.spirv).reason().is_none(), "invalid SPIR-V (block {with_block})");
    }
}

#[test]
fn the_cull_switch_parses() {
    use super::mesh_cull::{Cull, parse};
    assert_eq!(parse(None), Cull::NonFinite);
    assert_eq!(parse(Some("1")), Cull::NonFinite);
    assert_eq!(parse(Some("0")), Cull::Off);
    assert_eq!(parse(Some("w")), Cull::NonFiniteAndW);
}

/// `exp prim v4 done` (target 20, en = 1).
const EXP_PRIM: [u32; 2] = [0xF800_0941, 0x0000_0004];

/// [`program`], with or without the position export, plus a primitive export
/// of `(0, 1, 2)` when `prim`.
fn naninit_program(export: bool, prim: bool, with_block: bool) -> NativeProgram {
    let mut p = program([0.5, -0.25, 0.5, 1.0], with_block);
    let mut words: Vec<u32> = p.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    words.pop(); // s_endpgm
    if !export {
        words.truncate(words.len() - 2);
    }
    if prim {
        words.push(0x7E00_02FF | (4 << 17)); // v_mov_b32 v4, literal
        words.push(1 << 10 | 2 << 20);
        words.extend(EXP_PRIM);
    }
    words.push(ENDPGM);
    p.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    p
}

/// The vertex slots' positions after one invocation `lid` ran (the output
/// array is the variable holding the most `vec4`s).
fn slots(p: &NativeProgram, lid: u32) -> Vec<[f32; 4]> {
    let tr = crate::driver::translate_program(p).expect("translates");
    if let Some(why) = crate::validate::validate(&tr.spirv).reason() {
        panic!("invalid SPIR-V: {why}");
    }
    let outcome = sim::run_with(&tr.spirv, &[(LOCAL_INVOCATION_INDEX, Val::Int(lid))]);
    outcome
        .vars
        .values()
        .map(|v| {
            let mut found = Vec::new();
            vec4s(v, &mut found);
            found
        })
        .max_by_key(Vec::len)
        .unwrap_or_default()
}

#[test]
fn naninit_keeps_an_exported_slot_and_leaves_nan_in_an_unexported_one() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "naninit") };
    // The program allocates 4 vertices and 1 primitive (M0 = 1 << 12 | 4).
    let s = slots(&naninit_program(true, false, false), 0);
    assert_eq!(s[0], [0.5, -0.25, 0.5, 1.0], "the export overwrites its own slot");
    let s = slots(&naninit_program(false, false, false), 2);
    assert!(s[2].iter().all(|c| c.is_nan()), "an allocated slot no export wrote: {:?}", s[2]);
    let s = slots(&naninit_program(false, false, false), 5);
    assert!(s.get(5).is_none_or(|v| !v.iter().any(|c| c.is_nan())), "slot 5 is past the 4 allocated: {:?}", s.get(5));
}

#[test]
fn naninit_with_primitives_and_counters_validates() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "naninit") };
    for (export, prim) in [(true, true), (false, true), (true, false)] {
        let tr = victory_shader::emit::with_program("be45bb1201a39982", || {
            crate::driver::translate_program(&naninit_program(export, prim, true)).expect("translates")
        });
        if let Some(why) = crate::validate::validate(&tr.spirv).reason() {
            panic!("invalid SPIR-V (export {export}, prim {prim}): {why}");
        }
        let words: Vec<u32> = tr.spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let adds = opcodes(&words).filter(|op| *op == 234).count();
        // At the allocation: 2 totals, 8 per subgroup, 1 histogram; per export 3 (reached, total, subgroup);
        // 2 in the pointer guard's refusal branch (count, cursor), which the entry's seed read calls.
        let want = 11 + 3 * usize::from(export) + 3 * usize::from(prim) + 2;
        assert_eq!(adds, want, "OpAtomicIAdd (export {export}, prim {prim})");
    }
}

/// The opcodes of a module's instructions (after the 5-word header).
fn opcodes(words: &[u32]) -> impl Iterator<Item = u32> + '_ {
    let mut at = 5;
    std::iter::from_fn(move || {
        let w = *words.get(at)?;
        at += ((w >> 16) as usize).max(1);
        Some(w & 0xffff)
    })
}

/// The function-control word of every `OpFunction` but the entry point's.
fn helper_controls(spirv: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let mut at = 5;
    let mut out = Vec::new();
    while let Some(&w) = words.get(at) {
        if w & 0xffff == 54 {
            out.push(words[at + 3]);
        }
        at += ((w >> 16) as usize).max(1);
    }
    out.retain(|&c| c != 0);
    out
}

#[test]
fn mesh_guard_helpers_are_inline_by_default_and_dont_inline_under_zero() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "count") };
    let translate = || {
        victory_shader::emit::with_program("be45bb1201a39982", || {
            crate::driver::translate_program(&naninit_program(true, true, true)).expect("translates")
        })
    };
    let inline = helper_controls(&translate().spirv);
    assert!(!inline.is_empty() && inline.iter().all(|&c| c == victory_spirv::enums::function_control::INLINE), "{inline:?}");
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE", "0") };
    let outlined = helper_controls(&translate().spirv);
    assert!(!outlined.is_empty() && outlined.iter().all(|&c| c == victory_spirv::enums::function_control::DONT_INLINE), "{outlined:?}");
}

#[test]
fn compute_guard_helpers_stay_dont_inline_under_mesh() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe {
        std::env::set_var("VICTORY_PTR_CHECK", "1");
        std::env::set_var("VICTORY_GUARD_INLINE", "mesh");
    }
    let c = helper_controls(&super::tests_ptr::guarded_load_program());
    assert!(!c.is_empty() && c.iter().all(|&c| c == victory_spirv::enums::function_control::DONT_INLINE), "{c:?}");
}

#[test]
fn compute_guard_helpers_inline_under_auto_below_the_size_cap() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe {
        std::env::set_var("VICTORY_PTR_CHECK", "1");
        std::env::set_var("VICTORY_GUARD_INLINE", "auto");
    }
    let c = helper_controls(&super::tests_ptr::guarded_load_program());
    assert!(!c.is_empty() && c.iter().all(|&c| c == victory_spirv::enums::function_control::INLINE), "{c:?}");
}

#[test]
fn compute_guard_helpers_inline_under_auto_only_below_the_size_cap() {
    use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
    // SAFETY: nextest runs each test in a process of its own.
    unsafe {
        std::env::set_var("VICTORY_PTR_CHECK", "1");
        std::env::set_var("VICTORY_GUARD_INLINE", "auto");
    }
    let small = super::tests_ptr::guarded_load_program();
    let c = helper_controls(&small);
    assert!(!c.is_empty() && c.iter().all(|&c| c == INLINE), "small compute module under auto: {c:?}");
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE_MAX_KIB", "0") };
    super::switch::off_in_this_test("VICTORY_GUARD_INLINE_BUDGET");
    let big = super::tests_ptr::guarded_load_program();
    let c = helper_controls(&big);
    assert!(!c.is_empty() && c.iter().all(|&c| c == DONT_INLINE), "over the cap: {c:?}");
    assert_eq!(small.len(), big.len(), "only control words change");
    let mut patched = big.clone();
    assert_eq!(super::inline_auto::inline_helpers(&mut patched), c.len());
    assert!(crate::validate::validate(&patched).reason().is_none());
}

#[test]
fn gfx_inline_covers_pixel_and_vertex_modules_only_under_gfx() {
    use super::inline_auto::apply;
    use crate::module::Stage;
    use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_PTR_CHECK", "1") };
    // SAFETY: as above. The base module is emitted outlined (`mesh`); `apply` then rewrites it.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE", "mesh") };
    let base = super::tests_ptr::guarded_load_program();
    let controls = |stage, mode: &str, gfx_cap: Option<&str>| {
        // SAFETY: as above (single-threaded test body).
        unsafe {
            std::env::set_var("VICTORY_GUARD_INLINE", mode);
            match gfx_cap {
                Some(v) => std::env::set_var("VICTORY_GUARD_INLINE_GFX_MAX_KIB", v),
                None => std::env::remove_var("VICTORY_GUARD_INLINE_GFX_MAX_KIB"),
            }
        }
        let mut m = base.clone();
        apply(stage, &mut m);
        assert!(crate::validate::validate(&m).reason().is_none());
        helper_controls(&m)
    };
    for stage in [Stage::Pixel, Stage::Vertex] {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_GUARD_INLINE_GFX_BUDGET", "0") };
        assert!(controls(stage, "auto", None).iter().all(|&c| c == DONT_INLINE), "auto with the budget off leaves {stage:?} alone");
        // SAFETY: as above.
        unsafe { std::env::remove_var("VICTORY_GUARD_INLINE_GFX_BUDGET") };
        let c = controls(stage, "auto", None);
        assert!(!c.is_empty() && c.iter().all(|&c| c == INLINE), "auto inlines {stage:?} under the default budget: {c:?}");
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_GUARD_INLINE_GFX_BUDGET", "0") };
        let c = controls(stage, "gfx", None);
        assert!(!c.is_empty() && c.iter().all(|&c| c == INLINE), "gfx inlines {stage:?}: {c:?}");
        assert!(controls(stage, "gfx", Some("0")).iter().all(|&c| c == DONT_INLINE), "gfx over the cap");
    }
    let c = controls(Stage::Compute, "gfx", None);
    assert!(!c.is_empty() && c.iter().all(|&c| c == INLINE), "gfx keeps auto's compute rule");
}

#[test]
fn auto_inlines_every_guard_helper_but_the_one_search_loop() {
    use super::inline_auto::apply;
    use crate::module::Stage;
    use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_PTR_CHECK", "1") };
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE", "mesh") };
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_SPLIT_SEARCH", "1") };
    use victory_shader::native::{RootParam, RootType};
    let layout = vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }];
    let base = super::tests_ptr::with_ptr_check(true, || super::tests::compute_module_with(
        &[0xBE84_0300, 0xBE85_0380, 0xF40C_0202, 0xFA00_0000, 0xBF8C_C07F, 0xBF81_0000],
        4,
        layout,
    ));
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE", "auto") };
    let mut small = base.clone();
    assert!(!apply(Stage::Compute, &mut small), "a small module is inlined whole");
    let c = helper_controls(&small);
    assert_eq!(c.iter().filter(|&&c| c == DONT_INLINE).count(), 1, "only ptr_check_search stays outlined: {c:?}");
    assert!(c.iter().filter(|&&c| c != DONT_INLINE).all(|&c| c == INLINE));
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE_MAX_KIB", "0") };
    let mut big = base.clone();
    assert!(apply(Stage::Compute, &mut big), "above the cap the loop-only pass is asked for");
    assert_eq!(helper_controls(&big), helper_controls(&base), "and nothing else changed");
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE_ABOVE_LOOPS", "0") };
    assert!(!apply(Stage::Compute, &mut big.clone()), "VICTORY_GUARD_INLINE_ABOVE_LOOPS=0 leaves it");
}

#[test]
fn compute_guard_helpers_inline_by_default_below_the_size_cap() {
    use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
    // SAFETY: nextest runs each test in a process of its own.
    unsafe {
        std::env::set_var("VICTORY_PTR_CHECK", "1");
        std::env::remove_var("VICTORY_GUARD_INLINE");
        std::env::remove_var("VICTORY_GUARD_INLINE_LOOPS");
    }
    assert!(super::inline_auto::is_auto());
    assert_eq!(super::inline_auto::max_bytes(), 256 << 10);
    assert!(super::inline_loops::enabled());
    let c = helper_controls(&super::tests_ptr::guarded_load_program());
    assert!(!c.is_empty() && c.iter().all(|&c| c == INLINE), "small compute module inlines by default: {c:?}");
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_GUARD_INLINE", "0") };
    assert!(!super::inline_loops::enabled());
    let c0 = helper_controls(&super::tests_ptr::guarded_load_program());
    assert!(!c0.is_empty() && c0.iter().all(|&c| c == DONT_INLINE), "=0 outlines: {c0:?}");
}

#[test]
fn the_gfx_budget_defaults_to_150_kinstr_and_zero_or_junk_is_off() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var("VICTORY_GUARD_INLINE_GFX_BUDGET") };
    assert_eq!(super::inline_auto::gfx_budget(), Some(150_000));
    for (v, want) in [("0", None), ("lots", None), ("", None), ("40", Some(40_000)), (" 7 ", Some(7_000))] {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_GUARD_INLINE_GFX_BUDGET", v) };
        assert_eq!(super::inline_auto::gfx_budget(), want, "{v:?}");
    }
}

/// Where [`Counters`] says the counter buffer is.
const COUNTERS: u64 = 0x10_0000;
const HASH: &str = "be45bb1201a39982";

/// The root block with the counter buffer in its slot, and the words added to that buffer.
#[derive(Default)]
struct Counters(std::collections::BTreeMap<u64, u32>);

impl sim::mem::Hooks for Counters {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        let mut block = vec![0; 64];
        block[super::mesh_probe::SLOT as usize] = COUNTERS;
        Some(block)
    }
    fn load(&mut self, address: u64, _: u32) -> u64 {
        u64::from(self.0.get(&address).copied().unwrap_or(0))
    }
    fn store(&mut self, address: u64, _: u32, value: u64) {
        self.0.insert(address, value as u32);
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// Runs [`program`], allocating `(verts, prims)`, as one 64-thread workgroup of 32-lane subgroups:
/// the counters it left by word of its bucket, its allocation and its positions.
#[allow(clippy::type_complexity)] fn run_empty(alloc: (u32, u32), pos: [f32; 4]) -> (Vec<(u64, u32)>, Vec<Option<(u32, u32)>>, Vec<[u32; 4]>) {
    let mut p = program(pos, true);
    p.code[4..8].copy_from_slice(&(alloc.1 << 12 | alloc.0).to_le_bytes());
    let tr = victory_shader::emit::with_program(HASH, || {
        victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&p).expect("translates"))
    });
    if let Some(why) = crate::validate::validate(&tr.spirv).reason() {
        panic!("invalid SPIR-V: {why}");
    }
    let lanes: Vec<_> = (0..64).map(|i| sim::group::builtins(i, [64, 1, 1], [0; 3], 32)).collect();
    let mut memory = Counters::default();
    let run = sim::group::run_group(&tr.spirv, &lanes, 32, 64, &mut memory);
    let base = COUNTERS + u64::from(super::mesh_probe::bucket(HASH) * super::mesh_probe::WORDS) * 4;
    let words = memory.0.iter().filter(|(_, v)| **v != 0).map(|(a, v)| ((a - base) / 4, *v)).collect();
    let positions = run
        .shared
        .values()
        .map(|v| {
            let mut found = Vec::new();
            vec4s(v, &mut found);
            found
        })
        .max_by_key(Vec::len)
        .unwrap_or_default();
    (words, run.mesh, positions.into_iter().map(|p| p.map(f32::to_bits)).collect())
}

#[test]
fn empty_counts_a_workgroup_once_and_changes_no_output() {
    const LIVE: [f32; 4] = [0.5, -0.25, 0.5, 1.0];
    const KILLED: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    // Words: 0 groups, 1 nothing allocated, 2 no triangle possible, 3 vertices, 4 primitives, 5 killed.
    #[allow(clippy::type_complexity)] let cases: [((u32, u32), [f32; 4], &[(u64, u32)]); 6] = [
        ((64, 20), LIVE, &[(0, 1), (3, 64), (4, 20)]),
        ((0, 0), LIVE, &[(0, 1), (1, 1)]),
        ((0, 5), LIVE, &[(0, 1), (1, 1), (4, 5)]),
        ((5, 0), LIVE, &[(0, 1), (1, 1), (3, 5)]),
        ((1, 1), LIVE, &[(0, 1), (2, 1), (3, 1), (4, 1)]),
        ((4, 2), KILLED, &[(0, 1), (3, 4), (4, 2), (5, 4)]),
    ];
    for (alloc, pos, want) in cases {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe { std::env::remove_var("VICTORY_MESH_PROBE") };
        let (none, plain_alloc, plain) = run_empty(alloc, pos);
        assert!(none.is_empty(), "off counts nothing: {none:?}");
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_MESH_PROBE", "empty") };
        let (words, probed_alloc, probed) = run_empty(alloc, pos);
        assert_eq!(words, want, "{alloc:?} {pos:?}");
        assert_eq!(plain_alloc, vec![Some(alloc); 64]);
        assert_eq!(probed_alloc, plain_alloc);
        assert_eq!(probed, plain, "the positions of {alloc:?}");
        assert!(plain.len() >= 64, "the position output was found: {}", plain.len());
    }
}
