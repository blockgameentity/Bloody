//! `victory_shader::code_patch::taa_width`: the patched program on the console reference against its
//! translation (whole workgroups, 32- and 64-lane hosts). Skips without the archive. The depth
//! pyramid's rule: `tests_pyramid.rs`.

use super::archive;
use super::run::silence_panics;
use super::wg::{self, WgVerdict};
use victory_shader::code_patch;
use victory_shader::native::NativeProgram;

pub(super) fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(name, value) };
}

/// An assertion that prints its reason (the harness silences panics).
pub(super) fn check(ok: bool, why: impl FnOnce() -> String) {
    if !ok {
        println!("{}", why());
        panic!("see above");
    }
}

/// The program `hash` as stored, and with its rule applied (the caller has set the switch). The
/// patched code is the program's own here, so that the reference runs it too.
pub(super) fn both(hash: &str, name: &str) -> Option<[NativeProgram; 2]> {
    let data = archive::open()?;
    silence_panics();
    set("ARCHDIFF_HASH", hash);
    let stock = archive::compute(&data, name, 1).pop().expect("in the archive").program;
    let mut patched = stock.clone();
    code_patch::apply(&mut patched.code);
    check(patched.code != stock.code, || format!("{hash}: no rule applied, key {:#x}", code_patch::code_key(&stock.code)));
    Some([stock, patched])
}

/// The reference and the translation of `program` agree on what they leave behind.
pub(super) fn agrees(program: &NativeProgram, what: &str) {
    for host in [32, 64] {
        for seed in 0..3 {
            let verdict = wg::compare(program, seed, host, None);
            check(matches!(verdict, WgVerdict::Match { .. }), || format!("{what} host {host} seed {seed}: {verdict:?}"));
        }
    }
}

#[test]
fn the_taa_resolve_with_a_wide_reference_frame_matches_the_console() {
    set("VICTORY_OUTPUT", "3440x1440");
    set("ARCHDIFF_IMAGES", "1");
    set("ARCHDIFF_TEXEL", "0.5,0.25,0.125,1");
    let Some([stock, patched]) = both("225f7456a170b50e", "CS_TAA2_Resolve") else { return };
    agrees(&stock, "stock");
    agrees(&patched, "patched");
}
