//! The discard-only stage and the twin budget of `quad_mask`.

use super::*;
use victory_spirv_emit::disasm::disassemble_spv;

fn validate_vulkan13(spirv: &[u8]) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        panic!("spirv-val not available in PATH");
    };
    child.stdin.take().unwrap().write_all(spirv).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val --target-env vulkan1.3 failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stderr),
        disassemble_spv(spirv).unwrap_or_default()
    );
}

#[test]
fn discard_only_container_translates_and_validates_with_demote_and_kill() {
    let t = victory_spirv_emit::translate(discard_only_container()).expect("empty PS container translates");
    assert_eq!(t.stage, victory_shader::native::HwStage::Ps);
    assert!(t.vertex_inputs.is_empty());
    assert!(t.vertex_outputs.is_empty());
    validate_vulkan13(&t.spirv);

    for demote in [true, false] {
        for pixels in [0u8, 0b0001, 0b0101, 0b1010, 0b1110] {
            let m = super::super::quad_mask_spirv::masked(&t.spirv, pixels, demote)
                .expect("rewrite ok")
                .expect("fragment module rewritten");
            validate_vulkan13(&m);
            let text = disassemble_spv(&m).expect("disassembles");
            assert!(text.contains("BuiltIn FragCoord"), "{text}");
            assert!(!text.contains("EarlyFragmentTests"), "{text}");
            assert!(!text.contains("Output"), "discard-only stage has no color outputs: {text}");
            if demote {
                assert!(text.contains("OpDemoteToHelperInvocation"), "{text}");
                assert!(!text.contains("OpKill"), "{text}");
            } else {
                assert!(text.contains("OpKill"), "{text}");
                assert!(!text.contains("OpDemoteToHelperInvocation"), "{text}");
            }
        }
    }
}

#[test]
fn discard_only_twin_is_shared_and_distinct_per_mask() {
    let a = discard_only_twin(0b0101);
    let b = discard_only_twin(0b0101);
    let c = discard_only_twin(0b1010);
    assert!(Arc::ptr_eq(&a, &b));
    assert_ne!(a.hash(), c.hash());
    assert_eq!(a.stage, "pixel");
    assert_eq!(a.quad_pixels(), Some(0b0101));
    assert_eq!(a.source_hash(), c.source_hash());
    assert!(any_twin(&[a]));
}

#[test]
fn apply_attaches_discard_only_stage_for_depth_only_binds() {
    let vs = crate::pipeline::test_shader_with_hash("vertex", "1122334455667788");
    let ms = crate::pipeline::test_shader_with_hash("mesh", "8877665544332211");
    let mut draw = State::default();
    draw.quad_bits = Some(0b0101);
    if enabled() {
        let v = apply(&[vs.clone()], &draw).expect("depth-only VS gets discard-only PS");
        assert_eq!(v.len(), 2);
        assert!(Arc::ptr_eq(&v[0], &vs));
        assert_eq!(v[1].stage, "pixel");
        assert_eq!(v[1].quad_pixels(), Some(0b0101));

        let m = apply(&[ms.clone()], &draw).expect("depth-only MS gets discard-only PS");
        assert_eq!(m.len(), 2);
        assert!(Arc::ptr_eq(&m[0], &ms));
        assert_eq!(m[1].stage, "pixel");
        assert_eq!(m[1].quad_pixels(), Some(0b0101));
    } else {
        assert!(apply(&[vs], &draw).is_none());
    }
}

#[test]
fn discard_only_container_matches_its_source_hash() {
    let twin = discard_only_twin(0b0011);
    let expected = victory_core::hash::hash(discard_only_container()).to_hex()[..16].to_owned();
    assert_eq!(twin.source_hash(), expected);
    assert_eq!(twin.container(), discard_only_container());
}

#[test]
fn max_twins_env_parsing_supports_default_override_and_unlimited() {
    assert_eq!(parse_max_twins(None), DEFAULT_MAX_TWINS);
    assert_eq!(parse_max_twins(Some("")), DEFAULT_MAX_TWINS);
    assert_eq!(parse_max_twins(Some("bogus")), DEFAULT_MAX_TWINS);
    assert_eq!(parse_max_twins(Some("0")), 0);
    assert_eq!(parse_max_twins(Some(" 64 ")), 64);
}

#[test]
fn budget_caps_new_twins_but_keeps_admitted_ones_alive() {
    let mut budget = TwinBudget::default();
    assert!(budget.try_admit("aaaa000000000001", 0b0001, 2));
    assert!(budget.try_admit("aaaa000000000001", 0b0010, 2));
    assert_eq!(budget.count, 2);

    // Already-admitted twins remain usable even when the budget is full.
    assert!(budget.try_admit("aaaa000000000001", 0b0001, 2));
    assert!(budget.try_admit("aaaa000000000001", 0b0010, 2));
    assert_eq!(budget.count, 2);

    // New mask for the same shader or a new shader is rejected once full.
    assert!(!budget.try_admit("aaaa000000000001", 0b0100, 2));
    assert!(!budget.try_admit("bbbb000000000002", 0b0001, 2));
    assert_eq!(budget.count, 2);

    // Limit 0 means unlimited.
    assert!(budget.try_admit("bbbb000000000002", 0b0001, 0));
    assert!(budget.try_admit("cccc000000000003", 0b1110, 0));
    assert_eq!(budget.count, 4);
}

#[test]
fn apply_over_cap_returns_none_and_increments_capped_counter() {
    let _serial = crate::test_serial::lock();
    let vs = crate::pipeline::test_shader_with_hash("vertex", "1111222233334444");
    let ps1 = crate::pipeline::test_shader_with_hash("pixel", "aaaa111122223333");
    let ps2 = crate::pipeline::test_shader_with_hash("pixel", "bbbb111122223333");
    let mut draw = State::default();
    draw.quad_bits = Some(0b0101);

    let mut budget = TwinBudget::default();
    let capped_before = capped_count();
    fn admit_with(budget: &mut TwinBudget, hash: &str, pixels: u8, limit: usize) -> bool {
        let ok = budget.try_admit(hash, pixels, limit);
        if !ok {
            let _ = count(&CAPPED);
        }
        ok
    }

    // First twin admitted under cap 1.
    let first = apply_inner(&[vs.clone(), ps1.clone()], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
    assert!(first.is_some());
    assert!(any_twin(first.as_deref().unwrap()));
    assert_eq!(capped_count(), capped_before);

    // Re-binding the already-admitted twin still succeeds at cap 1.
    let repeat = apply_inner(&[vs.clone(), ps1], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
    assert!(repeat.is_some());
    assert_eq!(capped_count(), capped_before);

    // Second distinct twin exceeds cap 1 -> returns None (plain fallback) and counts capped.
    let over = apply_inner(&[vs.clone(), ps2], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
    assert!(over.is_none());
    assert_eq!(capped_count(), capped_before + 1);

    // A depth-only bind is outside the budget: its prepass must stay masked.
    let depth = apply_inner(&[vs], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
    assert_eq!(depth.expect("discard-only stage").len(), 2);
    assert_eq!(capped_count(), capped_before + 1);
    // Both pixel twins were wanted, one of them twice.
    assert!(!budget.try_admit("bbbb111122223333", 0b0101, 1));
    assert_eq!(budget.wanted(), 2);
}

#[test]
fn the_default_cap_holds_the_demand_of_a_load() {
    // w411-slim: 814 distinct twins asked for (peak across w400..w424).
    let mut budget = TwinBudget::default();
    for n in 0..814u32 {
        assert!(budget.try_admit(&format!("{n:016x}"), 0b0101, DEFAULT_MAX_TWINS), "twin {n}");
    }
}

#[test]
fn twin_priority_sorts_strictly_after_all_primary_graphics_classes() {
    use crate::pipeline::async_make::{GraphicsClass, graphics_priority};
    use crate::pipeline::async_queue::DEFERRED_TIER;

    let tiny_twin = twin_priority(16);
    let huge_twin = twin_priority(10 * 1024 * 1024);
    assert_eq!(tiny_twin >> 24, DEFERRED_TIER);
    assert_eq!(huge_twin >> 24, DEFERRED_TIER);

    for primary in [
        graphics_priority(GraphicsClass::Lighting(0), 2 * 1024 * 1024),
        graphics_priority(GraphicsClass::Lighting(2), 2 * 1024 * 1024),
        graphics_priority(GraphicsClass::GBuffer, 2 * 1024 * 1024),
        graphics_priority(GraphicsClass::Secondary, 2 * 1024 * 1024),
    ] {
        assert!(
            (primary >> 24) < (tiny_twin >> 24),
            "primary tier {} must beat twin tier {}",
            primary >> 24,
            tiny_twin >> 24
        );
    }
}

#[test]
fn enabled_defaults_on_and_disables_with_zero_off_or_false() {
    assert!(enabled_from(None));
    assert!(enabled_from(Some("")));
    assert!(enabled_from(Some("1")));
    assert!(enabled_from(Some("true")));
    assert!(!enabled_from(Some("0")));
    assert!(!enabled_from(Some(" 0 ")));
    assert!(!enabled_from(Some("off")));
    assert!(!enabled_from(Some("OFF")));
    assert!(!enabled_from(Some("false")));
    assert!(!enabled_from(Some(" False ")));
}
