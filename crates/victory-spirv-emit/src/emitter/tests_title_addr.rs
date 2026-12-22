//! `VICTORY_TITLE_ADDR`, on the interpreter: a view slot stamped with a tagged title address, walked through a
//! page table serialised by the host's builder (`victory_vulkan::title_pages`), must read and store exactly
//! what the same slot stamped with the device address does, through both access forms.

use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_PAGES_HEADER_AT};
use victory_vulkan::title_pages::{GRANULE, TitlePages};

use super::sim;
use super::tests_view_direct::{DATA, HEADER, Mem, calls, module, program};
use super::title_addr;

const PAGES: u64 = 0x7900_0000;
const TITLE: u64 = 0x12_3450_0000;

/// The stores of `program` with the slot holding `view_at`, and `table` published in the header when given.
fn run(m: &[u8], view_at: u64, table: Option<&TitlePages>) -> Vec<(u64, u64)> {
    let mut mem = Mem::new(32, true, true, view_at);
    if let Some(t) = table {
        for (i, w) in t.words(PAGES).into_iter().enumerate() {
            if w != 0 {
                mem.set(PAGES + 8 * i as u64, 8, w);
            }
        }
        mem.set(HEADER + u64::from(TITLE_PAGES_HEADER_AT), 8, PAGES);
    }
    sim::run_hooked(m, &[], &mut mem);
    mem.stores
}

fn built(direct: bool, translate: bool) -> Vec<u8> {
    title_addr::force(Some(translate));
    let m = module(direct, 4, 2, 4);
    title_addr::force(None);
    assert!(!program(4, 2, 4).is_empty());
    m
}

#[test]
fn a_tagged_title_address_behaves_as_its_device_address() {
    let mut table = TitlePages::default();
    table.map(TITLE, DATA, GRANULE);
    let tagged = TITLE_ADDR_TAG | TITLE;
    assert_eq!(table.translate(tagged), DATA);
    for direct in [false, true] {
        let m = built(direct, true);
        assert!(calls(&m, "translate_title") > 0, "direct={direct}");
        let plain = built(direct, false);
        let want = run(&plain, DATA, None);
        assert!(!want.is_empty(), "the program stores through the view");
        assert_eq!(run(&m, tagged, Some(&table)), want, "direct={direct}");
        // An untagged address passes through the translating module.
        assert_eq!(run(&m, DATA, Some(&table)), want, "direct={direct}");
        assert_eq!(run(&m, DATA, None), want, "direct={direct}");
        // Nothing published, an unmapped granule, a title past the span: what a null view does.
        let null = run(&plain, 0, None);
        assert_eq!(run(&m, tagged, None), null, "direct={direct}");
        assert_eq!(run(&m, tagged + GRANULE, Some(&table)), null, "direct={direct}");
        assert_eq!(run(&m, TITLE_ADDR_TAG | (1 << 40) | TITLE, Some(&table)), null, "direct={direct}");
    }
}

#[test]
fn off_is_the_module_as_before() {
    for direct in [false, true] {
        let off = built(direct, false);
        assert_eq!(calls(&off, "translate_title"), 0);
        assert_eq!(off, module(direct, 4, 2, 4));
    }
}

/// Loads bounded by the view's length take `resolve_table_bounds`, a helper of its own.
#[test]
fn a_tagged_address_through_the_load_bounds_resolve() {
    let mut table = TitlePages::default();
    table.map(TITLE, DATA, GRANULE);
    let build = |translate: bool| {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe { std::env::set_var("VICTORY_VIEW_DIRECT", "0") };
        super::load_bounds::force(Some(true));
        title_addr::force(Some(translate));
        let layout = super::tests_view_direct::layout();
        let m = super::tests_ptr::with_guard(true, false, || super::tests::compute_module_with(&program(4, 2, 4), 8, layout));
        title_addr::force(None);
        m
    };
    let (plain, m) = (build(false), build(true));
    assert!(calls(&m, "translate_title") > 0);
    assert!(calls(&m, "resolve_table_bounds") > 0, "the helper under test");
    let want = run(&plain, DATA, None);
    assert!(!want.is_empty());
    assert_eq!(run(&m, TITLE_ADDR_TAG | TITLE, Some(&table)), want);
}
