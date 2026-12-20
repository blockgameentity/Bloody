//! `VICTORY_TYPED_COLD_PIN`: a giant compute module keeps its typed converting bodies `DontInline`, a small
//! one does not, and the pinned module computes the same registers and bytes (only control words differ).
use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};

use super::super::sim;
use super::super::tests::{compute_module_with, validate};
use super::super::{inline_auto, inline_budget, tests_ptr, typed_format, typed_format_outline, typed_pin};
use super::{DATA, ELEMENTS, Host, TABLE, formats, layout, load_op, program_at, store_op, word24};

const OP_NAME: u32 = 5;
const OP_FUNCTION: u32 = 54;

fn module(op: u32) -> Vec<u8> {
    typed_format::force(Some(true));
    typed_format_outline::force(Some(true));
    let m = tests_ptr::with_ptr_check(false, || compute_module_with(&program_at([0x5B, 0x1122_3344, 0x3C00_4000, 0xFFFF_0001], op, 0), 8, layout()));
    typed_format_outline::force(None);
    typed_format::force(None);
    m
}

/// The `OpName`d function's id and control word.
fn control(spirv: &[u8], name: &str) -> Option<(u32, u32)> {
    let word = |i: usize| u32::from_le_bytes(spirv[i..i + 4].try_into().unwrap());
    let (mut at, mut id) = (20, None);
    while at + 4 <= spirv.len() {
        let (n, op) = ((word(at) >> 16) as usize, word(at) & 0xffff);
        if n == 0 {
            break;
        }
        if op == OP_NAME && spirv[at + 8..at + n * 4].starts_with(format!("{name}\0").as_bytes()) {
            id = Some(word(at + 4));
        }
        if op == OP_FUNCTION && Some(word(at + 8)) == id {
            return Some((word(at + 8), word(at + 12)));
        }
        at += n * 4;
    }
    None
}

/// The module as the emitter leaves a compute program: every helper `DontInline` until `inline_auto` decides.
fn dont_inline_helpers(mut spirv: Vec<u8>) -> Vec<u8> {
    let word = |s: &[u8], i: usize| u32::from_le_bytes(s[i..i + 4].try_into().unwrap());
    let mut at = 20;
    while at + 4 <= spirv.len() {
        let (n, op) = ((word(&spirv, at) >> 16) as usize, word(&spirv, at) & 0xffff);
        if n == 0 {
            break;
        }
        if op == OP_FUNCTION && n >= 5 && word(&spirv, at + 12) == INLINE {
            spirv[at + 12..at + 16].copy_from_slice(&DONT_INLINE.to_le_bytes());
        }
        at += n * 4;
    }
    spirv
}

fn host(code: u32, stride: u32, element: [u8; 8]) -> Host {
    let mut h = Host::view(word24(stride, code), element);
    for k in 8..72u64 {
        h.memory.insert(DATA + k, 0xA5);
    }
    h.memory.insert(TABLE + 16, 0);
    h
}

fn set(name: &str, value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process; nothing else reads the environment meanwhile.
    unsafe {
        match value {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
    }
}

#[test]
fn only_a_module_above_the_threshold_pins_its_typed_bodies() {
    for (op, name) in [(load_op(1), "typed_ld"), (store_op(1), "typed_st")] {
        let m = module(op);
        let (id, _) = control(&m, name).unwrap_or_else(|| panic!("no {name} in the module"));
        let small = inline_budget::expanded_raw(&m).unwrap();
        assert!(small < 60_000, "{small}");
        assert!(!inline_auto::pinned_ids(&m).contains(&id), "{name} pinned in a small module");

        set("VICTORY_TYPED_COLD_PIN_MIN_KINSTR", Some("0"));
        assert!(typed_pin::applies(&m));
        assert!(inline_auto::pinned_ids(&m).contains(&id), "{name} not pinned above the threshold");
        // The budget walk counts a pinned body as its call.
        assert!(inline_budget::expanded(&m).unwrap() < inline_budget::expanded_raw(&m).unwrap());

        set("VICTORY_TYPED_COLD_PIN", Some("0"));
        assert!(!inline_auto::pinned_ids(&m).contains(&id), "the switch off still pins");
        assert_eq!(inline_budget::expanded(&m), inline_budget::expanded_raw(&m));
        set("VICTORY_TYPED_COLD_PIN", None);
        set("VICTORY_TYPED_COLD_PIN_MIN_KINSTR", None);
    }
}

#[test]
fn inlining_the_module_leaves_a_pinned_body_a_call_and_computes_the_same_bytes() {
    let all = formats();
    for (op, name) in [(load_op(2), "typed_ld"), (store_op(2), "typed_st")] {
        let m = dont_inline_helpers(module(op));
        assert_eq!(control(&m, name).map(|c| c.1), Some(DONT_INLINE));
        let mut plain = m.clone();
        inline_auto::inline_helpers(&mut plain);
        assert_eq!(control(&plain, name).map(|c| c.1), Some(INLINE));

        set("VICTORY_TYPED_COLD_PIN_MIN_KINSTR", Some("0"));
        let mut pinned = m.clone();
        inline_auto::inline_helpers(&mut pinned);
        set("VICTORY_TYPED_COLD_PIN_MIN_KINSTR", None);
        assert_eq!(control(&pinned, name).map(|c| c.1), Some(DONT_INLINE), "{name} inlined though pinned");
        assert_eq!(validate(&pinned), None);
        assert_ne!(plain, pinned);

        for (_, widths, _, code) in all.iter().chain([&(0, vec![32], super::K::Uint, 0)]) {
            let stride = widths.iter().sum::<u32>().div_ceil(8).max(1);
            for element in ELEMENTS {
                let (mut want, mut got) = (host(*code, stride, element), host(*code, stride, element));
                sim::run_hooked(&plain, &[], &mut want);
                sim::run_hooked(&pinned, &[], &mut got);
                assert_eq!(got.memory, want.memory, "{name} code {code} element {element:02x?}");
            }
        }
    }
}
