//! The three indirect-light-probe shaders that hit `VICTORY_LOOP_LIMIT` live (b24, `VICTORY_LOOP_LIMIT_COUNT=1`):
//! `CS_Primary_Shade` 394150c6b4014d69, `CS_Primary_ShadeVerify` d90c6caae6235525,
//! `CS_IrradianceCache_ShadeVerify` 3f1976106a301b9e.
//!
//! All three run the shadow-cascade search of `PS_AlphaPrepass` (`tests_cascade_oob`) a dozen times:
//! `do { i++; p = cb[0x634 + 16 i] * pos; out = any |p| > 1; go = out && (cb[0x730] - 1) >u i } while (any go)`,
//! the constant buffer a V# loaded from table slot `+0x280`. A count of 0 never ends the unsigned
//! compare; on the console an unbound (null V#) slot reads 0, so `p = 0`, every lane is in range at the
//! first record and the loop ends. With `VICTORY_UNTAGGED=table` (default) a slot without the view tag
//! is read as the table's own bytes: the "count" is a descriptor word (stamp tag `0x45495676`, ~1.2
//! billion trips) and `p` is stamped addresses read as floats, so a lane outside every cascade runs to
//! the loop limit. `VICTORY_UNTAGGED=auto` reads such a slot as null (zero), the console's answer.
//!
//! `cargo nextest run -p victory-spirv-emit untagged_probe --run-ignored all --no-capture`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::archive;
use crate::emitter::untagged::{Mode, force};

const HASHES: &str = "394150c6b4014d69,d90c6caae6235525,3f1976106a301b9e";

fn module(program: &victory_shader::native::NativeProgram, mode: Mode) -> Vec<u8> {
    force(Some(mode));
    let m = victory_shader::emit::with_host_max_wave(32, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
    });
    force(None);
    m.expect("no panic").expect("translates").0
}

#[test]
#[ignore = "needs the archive"]
fn untagged_probe_cascade_loops_read_null_under_auto() {
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_HASH", HASHES) };
    let entries = archive::compute(&data, "", 8);
    assert_eq!(entries.len(), 3, "{:?}", entries.iter().map(|e| &e.hash).collect::<Vec<_>>());
    for e in &entries {
        let (table, auto, zero) = (module(&e.program, Mode::Table), module(&e.program, Mode::Auto), module(&e.program, Mode::Zero));
        println!("{} {}: table {} B, auto {} B, zero {} B", e.hash, e.name, table.len(), auto.len(), zero.len());
        assert_ne!(table, zero, "{}: no untagged-sensitive access", e.hash);
        assert_eq!(auto, zero, "{}: auto kept the table base (an access is not through a descriptor-table root)", e.hash);
    }
}
