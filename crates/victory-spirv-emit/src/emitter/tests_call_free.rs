//! [`super`] on real translations: with the byte cap at 0 every module is "a big one", as the title's top compute
//! kernels are.
use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};

use super::super::{tests, tests_ptr};
use super::*;

const SWITCH: &str = "VICTORY_GUARD_INLINE_BUDGET";

fn set(name: &str, value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process; nothing else reads the environment meanwhile.
    unsafe {
        match value {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
    }
}

/// The control words of the module's functions, the entry point's left out.
fn helpers(spirv: &[u8]) -> Vec<u32> {
    let w: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let (mut at, mut out) = (5, Vec::new());
    while at < w.len() {
        if w[at] & 0xffff == 54 && w[at + 3] != 0 {
            out.push(w[at + 3]);
        }
        at += (w[at] >> 16) as usize;
    }
    out
}

/// A table load and a guarded load through it, above the byte cap.
fn big() -> Vec<u8> {
    set("VICTORY_PTR_CHECK", Some("1"));
    set("VICTORY_GUARD_INLINE_MAX_KIB", Some("0"));
    tests_ptr::guarded_load_program()
}

#[test]
fn a_module_above_the_byte_cap_leaves_without_a_call_by_default() {
    set(SWITCH, None);
    let on = big();
    assert!(!helpers(&on).is_empty() && helpers(&on).iter().all(|&c| c == INLINE), "{:?}", helpers(&on));
    assert_eq!(tests::validate(&on), None);
    assert_eq!(on, big(), "two translations, the same bytes");

    // Only control words differ from the rollback.
    for off in ["0", "off", "false"] {
        set(SWITCH, Some(off));
        let old = big();
        assert!(helpers(&old).iter().all(|&c| c == DONT_INLINE), "{off}: {:?}", helpers(&old));
        assert_eq!(old.len(), on.len());
        let changed = old.as_chunks::<4>().0.iter().zip(on.as_chunks::<4>().0.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(changed, helpers(&on).len(), "{off}");
    }
}

#[test]
fn a_module_over_the_budget_and_other_stages_keep_their_calls() {
    set(SWITCH, Some("0"));
    let old = big();
    set(SWITCH, None);
    assert_eq!(budget(), Some(DEFAULT_BUDGET));
    for stage in [Stage::Pixel, Stage::Vertex, Stage::Mesh] {
        assert_eq!(apply(stage, &mut old.clone()), 0, "{stage:?}");
    }
    let mut m = old.clone();
    assert_eq!(apply(Stage::Compute, &mut m), helpers(&old).len());
    assert_eq!(apply(Stage::Compute, &mut m), 0, "a second run has nothing left");

    // A given number is the budget: 1,000 instructions, on whichever side of it this module is.
    set(SWITCH, Some("1"));
    let n = super::super::inline_budget::expanded_raw(&old).unwrap();
    assert_eq!(apply(Stage::Compute, &mut old.clone()) > 0, n <= 1000, "expanded {n}");
    // `VICTORY_GUARD_INLINE` still rules: outlined by request stays outlined.
    set(SWITCH, None);
    set("VICTORY_GUARD_INLINE", Some("0"));
    assert_eq!(apply(Stage::Compute, &mut old.clone()), 0);
}

/// The typed bodies the earlier passes keep out of their copies are released at the end; the search loop an opt-in
/// switch pins is not.
#[test]
fn typed_pins_are_released_and_opt_in_pins_are_kept() {
    set(SWITCH, Some("0"));
    let old = big();
    set(SWITCH, None);
    set("VICTORY_TYPED_COLD_PIN_MIN_KINSTR", Some("0"));
    let mut m = old.clone();
    apply(Stage::Compute, &mut m);
    assert!(helpers(&m).iter().all(|&c| c == INLINE));

    set("VICTORY_GUARD_SPLIT_SEARCH", Some("1"));
    let kept = super::super::inline_auto::pinned_by_switch(&old).len();
    let mut m = old.clone();
    apply(Stage::Compute, &mut m);
    assert_eq!(helpers(&m).iter().filter(|&&c| c == DONT_INLINE).count(), kept);
}
