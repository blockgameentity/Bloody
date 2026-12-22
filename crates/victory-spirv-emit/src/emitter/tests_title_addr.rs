//! `VICTORY_TITLE_ADDR`, on the interpreter: a view slot stamped with a tagged title address, read through the
//! host's table (`victory_vulkan::title_pages`), must read and store exactly what the same slot stamped with
//! the device address does. One case per resolve helper that reads the slot's address.

use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_PAGES_HEADER_AT, TITLE_WINDOW_BASE};
use victory_vulkan::title_pages::{GRANULE, TitleTable, table_for_test};

use super::sim;
use super::tests::compute_module_with;
use super::tests_view_direct::{DATA, HEADER, Mem, calls, layout, module, program};
use super::title_addr;

const PAGES: u64 = 0x7900_0000;
const TITLE: u64 = TITLE_WINDOW_BASE + 0x2_3450_0000;

fn tagged(title: u64) -> u64 {
    TITLE_ADDR_TAG | (title - TITLE_WINDOW_BASE)
}

/// A table with the granule at [`TITLE`] mapped to [`DATA`].
fn table() -> TitleTable {
    let t = table_for_test(PAGES);
    t.publish(&(TITLE..TITLE + GRANULE), DATA, TITLE, 64).expect("published");
    t
}

/// The stores of `m` with the slot holding `view_at`, and `table` published in the header when given.
fn run(m: &[u8], view_at: u64, table: Option<&TitleTable>) -> Vec<(u64, u64)> {
    let mut mem = Mem::new(32, true, true, view_at);
    if let Some(t) = table {
        for (at, w) in t.set_words() {
            mem.set(t.address() + at, 4, u64::from(w));
        }
        mem.set(HEADER + u64::from(TITLE_PAGES_HEADER_AT), 8, t.address());
    }
    sim::run_hooked(m, &[], &mut mem);
    mem.stores.into_iter().filter(|(a, _)| *a != HEADER + 12).collect()
}

/// `make` with the translation switched as given.
fn translating(translate: bool, make: impl FnOnce() -> Vec<u8>) -> Vec<u8> {
    title_addr::force(Some(translate));
    let m = make();
    title_addr::force(None);
    m
}

/// The tagged module reads a tagged slot as the plain one reads the device address; `helper` is the resolve
/// under test.
fn check(helper: &str, make: impl Fn() -> Vec<u8>) {
    let t = table();
    let (plain, m) = (translating(false, &make), translating(true, &make));
    assert!(calls(&m, helper) > 0, "the helper under test: {helper}");
    assert!(calls(&m, "translate_title") > 0, "{helper}");
    let want = run(&plain, DATA, None);
    assert!(!want.is_empty(), "{helper}: the program stores through the view");
    assert_eq!(run(&m, tagged(TITLE), Some(&t)), want, "{helper}");
    // An untagged address passes through the translating module.
    assert_eq!(run(&m, DATA, Some(&t)), want, "{helper}");
    assert_eq!(run(&m, DATA, None), want, "{helper}");
    // Nothing published, an unmapped granule, past the window: what a null view does.
    let null = run(&plain, 0, None);
    assert_ne!(null, want, "{helper}: a null view is told apart");
    assert_eq!(run(&m, tagged(TITLE), None), null, "{helper}");
    assert_eq!(run(&m, tagged(TITLE + GRANULE), Some(&t)), null, "{helper}");
    assert_eq!(run(&m, TITLE_ADDR_TAG | (1 << 40), Some(&t)), null, "{helper}");
}

/// `module`'s program with `VICTORY_VIEW_DIRECT` off and loads bounded by the length or not.
fn guarded(load_bounds: bool, words: &[u32]) -> Vec<u8> {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_VIEW_DIRECT", "0") };
    super::load_bounds::force(Some(load_bounds));
    super::tests_ptr::with_guard(true, false, || compute_module_with(words, 8, layout()))
}

#[test]
fn the_direct_view_resolve() {
    check("resolve_table_view", || module(true, 4, 2, 4));
}

#[test]
fn the_guarded_address_resolve() {
    check("resolve_table_address", || module(false, 4, 2, 4));
}

#[test]
fn the_load_bounds_resolve() {
    check("resolve_table_bounds", || guarded(true, &program(4, 2, 4)));
}

/// `buffer_load_dword ... idxen` then a store of what it read: address and stride in one call.
#[test]
fn the_load_and_stride_resolve() {
    let words = [
        0x7E00_0281,              // v_mov_b32 v0, 1
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0xE030_2000, 0x8002_0400, // buffer_load_dword v4, v0, s[8:11], 0 idxen
        0xBF8C_0000,              // s_waitcnt
        0xE070_2008, 0x8002_0400, // buffer_store_dword v4, v0, s[8:11], 0 idxen offset:8
        0xBF81_0000,              // s_endpgm
    ];
    check("resolve_table_load_stride", || guarded(false, &words));
}

#[test]
fn the_split_store_resolve() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_RESOLVE_WRITE", "1") };
    check("resolve_table_write", || guarded(false, &program(4, 2, 4)));
}

#[test]
fn off_is_the_module_as_before() {
    for direct in [false, true] {
        let off = translating(false, || module(direct, 4, 2, 4));
        assert_eq!(calls(&off, "translate_title"), 0);
        assert_eq!(off, module(direct, 4, 2, 4));
    }
}
