//! `victory_shader::code_patch::taa_width`: the patched program on the console reference against its
//! translation (whole workgroups, 32- and 64-lane hosts). Skips without the archive. The depth
//! pyramid's rule: `tests_pyramid.rs`.

use std::collections::BTreeSet;

use super::archive;
use super::run::silence_panics;
use super::wg::{self, WgVerdict};
use victory_shader::code_patch;
use victory_shader::ir::Reg;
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

/// The program `hash` as stored, and with its rule applied, which `switch` turns on. The patched
/// code is the program's own here, so that the reference runs it too. The switch is off (`0`) when
/// this returns: the translator applies the rules itself, and with it on "the stock program" would
/// be the stock reference against the patched translation.
pub(super) fn both(hash: &str, name: &str, switch: &str) -> Option<[NativeProgram; 2]> {
    let data = archive::open()?;
    silence_panics();
    set("ARCHDIFF_HASH", hash);
    let stock = archive::compute(&data, name, 1).pop().expect("in the archive").program;
    let mut patched = stock.clone();
    set(switch, "1");
    code_patch::apply(&mut patched.code);
    set(switch, "0");
    check(stock.patched_code() == stock.code, || format!("{hash}: the translator still patches the stock program"));
    check(patched.patched_code() == patched.code, || format!("{hash}: patched twice"));
    check(patched.code != stock.code, || format!("{hash}: no rule applied, key {:#x}", code_patch::code_key(&stock.code)));
    Some([stock, patched])
}

/// The reference and the translation of `program` agree on what they leave behind: images, memory
/// and the registers of `live` at the end (`None`: every one of them).
pub(super) fn agrees(program: &NativeProgram, what: &str, live: Option<&BTreeSet<Reg>>) {
    for host in [32, 64] {
        for seed in 0..3 {
            let verdict = wg::compare(program, seed, host, live);
            check(matches!(verdict, WgVerdict::Match { .. }), || format!("{what} host {host} seed {seed}: {verdict:?}"));
        }
    }
}

#[test]
fn the_taa_resolve_with_a_wide_reference_frame_matches_the_console() {
    set("VICTORY_OUTPUT", "3440x1440");
    set("ARCHDIFF_IMAGES", "1");
    set("ARCHDIFF_TEXEL", "0.5,0.25,0.125,1");
    let Some([stock, patched]) = both("225f7456a170b50e", "CS_TAA2_Resolve", "VICTORY_TAA_WIDTH") else { return };
    agrees(&stock, "stock", None);
    agrees(&patched, "patched", None);
}
