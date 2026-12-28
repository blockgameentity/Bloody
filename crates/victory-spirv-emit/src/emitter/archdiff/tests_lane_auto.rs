//! `VICTORY_LANE_UNIFORM=auto`, `VICTORY_INLOOP_RESOLVE_LCA=auto`, `VICTORY_LANE_FF1_REUSE=auto` (`emitter/lane_auto.rs`)
//! on two programs of the archive: the compacted append of `3971f541` translates as with `=1`, and `8301c3da`, where one
//! exchange goes, as with `=0`. (A hand-made native program does not get the shape: its EXEC is still in a variable where the
//! passes ask.) Hand-made modules: `lane_auto_tests.rs`; what `auto` changes in the whole archive: `tests_switch_census.rs`.

use super::archive;
use super::tests_wave_split::shape;

fn set(value: &str) {
    for name in ["VICTORY_LANE_UNIFORM", "VICTORY_INLOOP_RESOLVE_LCA", "VICTORY_LANE_FF1_REUSE"] {
        // SAFETY: nextest runs each test in its own process; no translation runs while the switches change.
        unsafe { std::env::set_var(name, value) };
    }
}

#[test]
fn auto_applies_to_the_program_of_many_mask_questions_only() {
    let Some(data) = archive::open() else { return };
    // SAFETY: as above.
    // The default VICTORY_LDS_NO_SKIP leaves these switches nothing to save here (26 barriers a side).
    unsafe {
        std::env::set_var("ARCHDIFF_HASH", "3971f541,8301c3da");
        std::env::set_var("VICTORY_LDS_NO_SKIP", "0");
        std::env::set_var("VICTORY_PTR_GUARD_HOIST", "0");
    }
    let programs = archive::compute(&data, "", usize::MAX);
    assert_eq!(programs.len(), 2, "both are in the archive");
    for e in &programs {
        let side = |value: &str| {
            set(value);
            victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&e.program)).expect("translates").spirv
        };
        let (off, on, auto) = (side("0"), side("1"), side("auto"));
        println!("{}: barriers {} -> {}, auto {}", e.hash, shape(&off).barrier, shape(&on).barrier, shape(&auto).barrier);
        assert!(shape(&on).barrier < shape(&off).barrier, "{}: the switches change it", e.hash);
        let matches = e.hash.starts_with("3971f541");
        assert!(auto == if matches { on } else { off }, "{}: auto", e.hash);
    }
}
