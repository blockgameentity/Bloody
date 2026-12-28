//! `VICTORY_SPARSE_DIRECT` (`sparse_direct`): the guard's scan is replaced by a
//! fold into the window. SPIR-V shape tests plus the arithmetic's own proof.

use super::tests_ptr::{guarded_load_program, guarded_store_program};
use victory_shader::emit::{SPARSE_PAD_BYTES, SPARSE_WINDOW_BYTES};

fn words(spirv: &[u8]) -> Vec<u32> {
    spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

/// `(opcode count, function controls)` of a module: OpLoopMerge = 246,
/// OpFunction = 54, OpBitwiseAnd = 199, OpFunctionCall = 57.
fn shape(spirv: &[u8]) -> (std::collections::BTreeMap<u32, usize>, Vec<u32>) {
    let w = words(spirv);
    let (mut at, mut ops, mut ctl) = (5, std::collections::BTreeMap::new(), Vec::new());
    while let Some(&head) = w.get(at) {
        let op = head & 0xffff;
        *ops.entry(op).or_default() += 1;
        if op == 54 {
            ctl.push(w[at + 3]);
        }
        at += ((head >> 16) as usize).max(1);
    }
    (ops, ctl)
}

fn with_direct<T>(value: &str, body: impl FnOnce() -> T) -> T {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_SPARSE_DIRECT", value) };
    let out = body();
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_SPARSE_DIRECT") };
    out
}

#[test]
fn direct_mode_drops_the_table_scan_and_inlines_the_helpers() {
    super::switch::off_in_this_test("VICTORY_LATE_FOLD");
    let plain = super::tests_ptr::with_ptr_check(true, guarded_load_program);
    let direct = with_direct("1", || super::tests_ptr::with_ptr_check(true, guarded_load_program));
    let ((p_ops, _), (d_ops, d_ctl)) = (shape(&plain), shape(&direct));
    assert!(p_ops.get(&246).copied().unwrap_or(0) >= 1, "the plain guard loops over the table");
    assert_eq!(d_ops.get(&246).copied().unwrap_or(0), 0, "no loop in direct mode");
    assert!(d_ops.get(&169).copied().unwrap_or(0) >= 1, "the address is selected into the window");
    assert!(d_ctl.iter().all(|c| c & 2 == 0), "no DontInline helper left: {d_ctl:?}");
    assert!(direct.len() < plain.len(), "{} < {} bytes", direct.len(), plain.len());
}

#[test]
fn direct_stores_and_a_fixed_base_validate_without_a_header_read() {
    let hdr = with_direct("1", || super::tests_ptr::with_ptr_check(true, guarded_store_program));
    let fixed = with_direct("0x8000000000", || super::tests_ptr::with_ptr_check(true, guarded_store_program));
    let (h, f) = (shape(&hdr).0, shape(&fixed).0);
    assert_eq!(h.get(&246).copied().unwrap_or(0), 0);
    assert_eq!(f.get(&246).copied().unwrap_or(0), 0);
    assert!(fixed.len() <= hdr.len(), "a constant base needs no header load");
}

/// The fold, spelled in Rust exactly as the emitter spells it.
#[allow(dead_code)] fn fold(address: u64, k: u64) -> u64 {
    k.wrapping_add(address.wrapping_sub(k) & (SPARSE_WINDOW_BYTES - 1))
}

use super::sparse_direct::{Form, model};

#[test]
fn the_default_form_sends_every_outside_address_to_the_pad_never_to_a_bound_page() {
    let k = 0x7_1234_0000u64; // an arbitrary window base
    let pad = k + SPARSE_WINDOW_BYTES;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..200_000u64 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let wild = if i % 4 == 0 { x } else { x >> (i % 64) };
        let inside = wild.wrapping_sub(k) < SPARSE_WINDOW_BYTES;
        let a = model(Form::Select, wild, k);
        if inside {
            assert_eq!(a, wild, "a window address is unchanged");
        } else {
            assert_eq!(a, pad, "{wild:#x} must go to the pad");
        }
        // Whatever follows (a u32 offset and the widest access) stays in the buffer;
        // every outside address, offset included, is in the never-bound tail.
        if !inside {
            assert!(a + u64::from(u32::MAX) + 64 < k + SPARSE_WINDOW_BYTES + SPARSE_PAD_BYTES);
            assert!(a - k >= SPARSE_WINDOW_BYTES, "not a window page");
        }
    }
    for edge in [0, 1, k - 1, k, k + SPARSE_WINDOW_BYTES - 1, k + SPARSE_WINDOW_BYTES, u64::MAX] {
        let a = model(Form::Select, edge, k);
        let inside = edge.wrapping_sub(k) < SPARSE_WINDOW_BYTES;
        assert!(inside || a == pad);
    }
}

#[test]
fn the_fold_form_stays_in_the_window_and_is_the_identity_inside_it() {
    let k = 0x7_1234_0000u64;
    for a in [0, 1, k - 8, k, k + 4096, k + SPARSE_WINDOW_BYTES + 24, u64::MAX] {
        let f = model(Form::Fold, a, k);
        assert!(f.wrapping_sub(k) < SPARSE_WINDOW_BYTES);
        if a.wrapping_sub(k) < SPARSE_WINDOW_BYTES {
            assert_eq!(f, a);
        }
    }
}

#[test]
fn the_select_form_spells_a_compare_and_a_select_and_fold_a_mask() {
    let sel = with_direct("1", || super::tests_ptr::with_ptr_check(true, guarded_store_program));
    let fold = with_direct("fold", || super::tests_ptr::with_ptr_check(true, guarded_store_program));
    let (s, f) = (shape(&sel).0, shape(&fold).0);
    // OpSelect = 169, OpBitwiseAnd = 199, OpULessThan = 176.
    assert!(s.get(&169).copied().unwrap_or(0) > f.get(&169).copied().unwrap_or(0), "select form selects");
    assert!(s.get(&176).copied().unwrap_or(0) >= 1);
    assert_eq!(s.get(&246).copied().unwrap_or(0), 0);
}

/// Every SSA ID used inside a helper `OpFunction` must be defined in that helper
/// (or global scope), never leaked from `main` — even under `VICTORY_SPARSE_DIRECT=1`.
fn assert_no_cross_fn_ssa_and_valid(spirv: &[u8]) {
    let valid = crate::validate::validate(spirv);
    assert!(valid.reason().is_none(), "spirv-val failed: {:?}", valid.reason());
    let (w, insts) = super::guard_spv::to_words(spirv).expect("spirv words");
    let funcs = super::guard_spv::find_functions(&insts);
    assert!(funcs.len() >= 2, "expected main + at least one helper function, got {}", funcs.len());
    let mut fn_defs: Vec<std::collections::HashSet<u32>> = Vec::new();
    for &(s, e) in &funcs {
        let mut defs = std::collections::HashSet::new();
        for &i in &insts[s + 1..e] {
            if let Some(d) = super::guard_spv::def_id(&w, i) {
                defs.insert(d);
            }
        }
        fn_defs.push(defs);
    }
    for (idx, &(s, e)) in funcs.iter().enumerate() {
        let other_defs: std::collections::HashSet<u32> = fn_defs
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != idx)
            .flat_map(|(_, d)| d.iter().copied())
            .collect();
        for &i in &insts[s + 1..e] {
            let def = super::guard_spv::def_id(&w, i);
            for &op in super::guard_spv::ops_of(&w, i) {
                if Some(op) != def {
                    assert!(!other_defs.contains(&op), "cross-function SSA id %{op} used in fn #{idx} (op {})", i.op);
                }
            }
        }
    }
}

#[test]
fn sparse_direct_helpers_have_no_cross_function_ssa_and_validate() {
    super::switch::off_in_this_test("VICTORY_LATE_FOLD");
    for mode in ["1", "fold", "0x8000000000"] {
        let load = with_direct(mode, || super::tests_ptr::with_ptr_check(true, guarded_load_program));
        assert_no_cross_fn_ssa_and_valid(&load);
        let store = with_direct(mode, || super::tests_ptr::with_ptr_check(true, guarded_store_program));
        assert_no_cross_fn_ssa_and_valid(&store);
    }
}
