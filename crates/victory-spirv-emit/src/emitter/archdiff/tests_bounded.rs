//! `VICTORY_VIEW_BOUNDED_LOADS` on the title's own scalar-buffer readers (vodka's
//! `BOUNDED_SCALAR_READS`): `PS_GaussianSeparable{Horizontal,Vertical}RGBA` read their weights with
//! `s_buffer_load_dword{,x2}` through table V#s, one at an offset loaded from the CBV itself.
//! With the switch every one of those loads goes through the bounded resolve (zero past the view's
//! stamped length, as past `num_records` on the console), the module is valid, and the per-lane
//! differential still matches; with it off the module has no bounded resolve at all.

use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::{archive, run};

const PROGRAMS: [&str; 2] = ["fdf8e3c65718362c", "8abddb04204f3383"];

/// Calls of the function named `resolve_table_bounded` in `module`.
fn bounded_calls(module: &[u8]) -> usize {
    let list = parse(module).expect("it parses");
    let name = victory_spirv::module::literal_string("resolve_table_bounded");
    // Every function of that name: `VICTORY_GUARD_INLINE_LOOPS` adds `Inline` copies under it.
    let ids: Vec<u32> =
        list.iter().filter(|i| i.op == Op::Name as u32 && i.operands()[1..] == name[..]).map(|i| i.operands()[0]).collect();
    list.iter().filter(|i| i.op == Op::FunctionCall as u32 && ids.contains(&i.operands()[2])).count()
}

fn with_switch<T>(on: bool, body: impl FnOnce() -> T) -> T {
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        if on {
            std::env::set_var("VICTORY_VIEW_BOUNDED_LOADS", "1");
        } else {
            std::env::remove_var("VICTORY_VIEW_BOUNDED_LOADS");
        }
    }
    // The per-dword checks (`VICTORY_LOAD_BOUNDS`, `VICTORY_SMEM_BOUNDS`) and `VICTORY_VIEW_DIRECT`'s
    // inline bound would replace the helper this counts.
    crate::emitter::view_direct::force(Some(false));
    crate::emitter::load_bounds::force(Some(false));
    crate::emitter::smem_bounds::force(Some(crate::emitter::smem_bounds::SmemMode::Off));
    body()
}

#[test]
fn the_gaussian_weight_reads_are_bounded_only_with_the_switch() {
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("ARCHDIFF_STAGE", "ps");
        std::env::set_var("ARCHDIFF_HASH", PROGRAMS.join(","));
    }
    let entries = archive::compute(&data, "", 4);
    assert_eq!(entries.len(), 2, "both programs are in the archive");
    for e in &entries {
        let scalar_buffer_loads = victory_shader::gfx10::decode(&e.program.code)
            .unwrap()
            .iter()
            .filter(|i| i.name().is_some_and(|n| n.starts_with("s_buffer_load")))
            .count();
        assert_eq!(scalar_buffer_loads, 4, "{}", e.name);
        let translate = |on: bool, inline_expand: bool| {
            with_switch(on, || {
                let flag = ["VICTORY", "INLINE", "EXPAND"].join("_");
                unsafe {
                    if inline_expand {
                        std::env::remove_var(&flag);
                    } else {
                        std::env::set_var(&flag, "0");
                    }
                }
                let out = crate::driver::translate_program(&e.program).expect("it translates").spirv;
                unsafe { std::env::remove_var(&flag) };
                out
            })
        };
        let (off, on, on_outlined) = (translate(false, true), translate(true, true), translate(true, false));
        if let Some(error) = crate::emitter::tests::validate(&on) {
            panic!("{}: the bounded module is not valid SPIR-V: {error}", e.name);
        }
        assert_eq!(bounded_calls(&off), 0, "{}", e.name);
        assert!(bounded_calls(&on) >= 1, "{}: {} bounded resolves", e.name, bounded_calls(&on));
        assert!(
            bounded_calls(&on_outlined) >= scalar_buffer_loads,
            "{}: {} bounded resolves without inline_expand",
            e.name,
            bounded_calls(&on_outlined)
        );
        for lane in [0, 5] {
            let verdict = with_switch(true, || run::compare(&e.program, 7, lane));
            assert!(matches!(verdict, run::Verdict::Match { .. }), "{} lane {lane}: {verdict:?}", e.name);
        }
        println!("{} {}: {} s_buffer_load, {} bounded resolves", e.hash, e.name, scalar_buffer_loads, bounded_calls(&on));
    }
}

/// Why the default (`smem_bounds::SmemMode::Whole`) is the console's answer for these two: it differs
/// from the per-dword rule only where one load straddles the view's end. Of the four loads three are
/// single dwords, and the pair reads at `i << 3` from a view of 8-byte elements, so the end falls
/// between two pairs, never inside one.
#[test]
fn no_gaussian_weight_read_can_straddle_the_end_of_its_view() {
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("ARCHDIFF_STAGE", "ps");
        std::env::set_var("ARCHDIFF_HASH", PROGRAMS.join(","));
    }
    let entries = archive::compute(&data, "", 4);
    assert_eq!(entries.len(), 2, "both programs are in the archive");
    for e in &entries {
        let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
        let text: Vec<String> = list.iter().map(|i| i.text(e.program.wave64)).collect();
        let pairs: Vec<usize> = (0..text.len()).filter(|&k| text[k].starts_with("s_buffer_load_dwordx")).collect();
        assert_eq!(pairs.len(), 1, "{}: {pairs:?}", e.name);
        let pair = &text[pairs[0]];
        assert!(pair.starts_with("s_buffer_load_dwordx2 "), "{}: {pair}", e.name);
        let offset = pair.rsplit(',').next().unwrap().trim();
        let made = text[..pairs[0]].iter().rev().find(|t| {
            t.split_once(' ').is_some_and(|(_, ops)| ops.trim().split(',').next() == Some(offset))
        });
        let made = made.unwrap_or_else(|| panic!("{}: nothing writes {offset}", e.name));
        assert!(made.starts_with("s_lshl_b32 ") && made.trim_end().ends_with(", 3"), "{}: {made}", e.name);
    }
}
