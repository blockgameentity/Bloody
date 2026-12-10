//! `VICTORY_SPARSE_DIRECT` (`sparse_direct`): the guard's scan is replaced by a
//! fold into the window. SPIR-V shape tests plus the arithmetic's own proof.

use super::tests_ptr::{guarded_load_program, guarded_store_program};
use victory_shader::emit::{SPARSE_PAD_BYTES, SPARSE_WINDOW_BYTES};

fn words(spirv: &[u8]) -> Vec<u32> {
    spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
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
    let plain = super::tests_ptr::with_ptr_check(true, guarded_load_program);
    let direct = with_direct("1", || super::tests_ptr::with_ptr_check(true, guarded_load_program));
    let ((p_ops, _), (d_ops, d_ctl)) = (shape(&plain), shape(&direct));
    assert!(p_ops.get(&246).copied().unwrap_or(0) >= 1, "the plain guard loops over the table");
    assert_eq!(d_ops.get(&246).copied().unwrap_or(0), 0, "no loop in direct mode");
    assert!(d_ops.get(&199).copied().unwrap_or(0) >= 1, "the fold masks the address");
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
fn fold(address: u64, k: u64) -> u64 {
    k.wrapping_add(address.wrapping_sub(k) & (SPARSE_WINDOW_BYTES - 1))
}

#[test]
fn every_address_folds_inside_the_window_and_a_window_address_is_unchanged() {
    let k = 0x7_1234_0000u64; // an arbitrary, unaligned-to-the-window base
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..200_000u64 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let wild = if i % 4 == 0 { x } else { x >> (i % 64) };
        let f = fold(wild, k);
        assert!(f >= k && f - k < SPARSE_WINDOW_BYTES, "{wild:#x} -> {f:#x}");
        // Whatever a caller adds (a u32 offset plus the widest access) stays in the buffer.
        assert!(f - k + u64::from(u32::MAX) + 64 < SPARSE_WINDOW_BYTES + SPARSE_PAD_BYTES);
        let inside = k + (x % SPARSE_WINDOW_BYTES);
        assert_eq!(fold(inside, k), inside);
    }
    for edge in [0, 1, k - 1, k, k + SPARSE_WINDOW_BYTES - 1, k + SPARSE_WINDOW_BYTES, u64::MAX] {
        let f = fold(edge, k);
        assert!(f >= k && f - k < SPARSE_WINDOW_BYTES);
    }
}
