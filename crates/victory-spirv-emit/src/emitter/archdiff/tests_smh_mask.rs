//! `PS_SmhLocalShadow` (5a0f06bd2a3a5098, the hair local-light shadow caster): the 2x2 kill mask.
//!
//! The program computes `place = ((y & 1) << 1) | (x & 1)`, loads word `+0x8c` of the draw's 336-byte record
//! (SRV at table 0 `+0xa20`, element `s13`) and kills the fragment (`v_cmpx_eq exec, 0, (word >> 24) & (1 << place)`)
//! unless the mask has that bit. The live record words of `p1-hair` (frame 10209, 27 records) all read
//! `0x0f4500ff`, i.e. mask 0xf: keep every pixel. Run as one whole wave (pixel program as compute, position
//! (0, 0) so `place` = 0) with the record laid over the table, the reference and the translation must agree on
//! which lanes survive to the `mrtz` select (instruction 52): the register `v0` is written under the live exec,
//! so a killed lane leaves it unwritten on both sides. `docs/status/hair-p1-2026-12-20.md`. Skips without the archive.

use std::collections::BTreeSet;

use victory_shader::ir::Reg;

use super::archive;
use super::wg::{self, WgVerdict};

const HASH: &str = "5a0f06bd2a3a5098";

#[test]
fn the_hair_local_shadow_kill_mask_is_translated_as_on_the_console() {
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process; single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_STAGE", "ps");
        std::env::set_var("ARCHDIFF_PS_AS_CS", "1");
        std::env::set_var("ARCHDIFF_PS_THREADS", "64");
        std::env::set_var("ARCHDIFF_NO_UB", "1");
        std::env::set_var("ARCHDIFF_MAX_BYTES", "2000");
        std::env::set_var("ARCHDIFF_HASH", HASH);
        std::env::set_var("ARCHDIFF_SGPR", "13:0");
    }
    let Some(e) = archive::compute(&data, "", 1).into_iter().next() else { return };
    let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
    assert_eq!((list[52].name(), list[52].offset), (Some("v_cndmask_b32"), 0x11c), "the cut moved: the mrtz select");
    let program = archive::end_after(&e.program, &list, 52);
    let live: BTreeSet<Reg> = [Reg::V(0), Reg::V(4)].into_iter().collect();
    // At pixel (0, 0) bit 0 decides: 0xf and 0x5 keep the wave, 0, 0xa, 0xe kill it (and nothing is written).
    for (mask, kept) in [(0xfu32, true), (0x5, true), (0xa, false), (0xe, false), (0x0, false)] {
        // SAFETY: as above.
        unsafe { std::env::set_var("ARCHDIFF_CB", format!("8:a20:8c:{:#x}", mask << 24)) };
        for seed in 1..=4u64 {
            match wg::compare(&program, seed, 32, Some(&live)) {
                WgVerdict::Match { registers, .. } => {
                    assert_eq!(registers > 0, kept, "mask {mask:#x} seed {seed}: registers compared {registers}");
                }
                other => panic!("mask {mask:#x} seed {seed}: {other:?}"),
            }
        }
    }
}
