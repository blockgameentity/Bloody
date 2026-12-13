//! The prelude of `ptfx_CS_lightAtlas_Sprite` (5b5e531f) the fake memory has to pass for a lane
//! to reach the light loops: table1 (`s[68:69]`) words the first 0x300 bytes of the console code
//! read (`LA_PRE=1`, see `tests_lightatlas`). Offsets are table1 descriptor offsets; `at(off)` is
//! the data base the descriptor at `off` names. Knobs: `LA_S42` (cell flags, default 0 =
//! `s[20:21]` true), `LA_COUNT` (sprites, 1000), `LA_TYPE` (record type 0..6, 1), `LA_K` (typed
//! value 3 = 64 lanes per sprite; 2 = 16 lanes: the upper half has no lane), `LA_S76` (1).

use super::fake::Mem;
use super::tests_lightatlas::{env, put};

pub(super) fn prelude(p1: u64, _seed: u64) {
    let at = |off: u64| Mem::data_base(p1, off / 16 + 1);
    let k: u32 = env("LA_K", 3);
    let ty: u32 = env("LA_TYPE", 1);
    // s16 base (word 3), s42 (word 4), count (word 9) of the 0x1c0 buffer.
    let flags: u32 = env("LA_S42", 0);
    put(
        at(0x1c0),
        (0..16u32).map(|w| match w {
            4 => flags,
            9 => env("LA_COUNT", 1000),
            _ => 0,
        }),
    );
    put(at(0x280), (0..4u32).map(|w| if w == 1 { env("LA_S76", 1) } else { 0 }));
    // s5 = word 175 of 0x220: row 0 of the 0xe0 table: s8 = 3, s9 = 0.
    put(at(0x220) + 0x2bc, std::iter::once(0));
    put(at(0xe0), [3u32, 0, 0, 0].into_iter());
    // Typed lookups (0x40: shift per index, 0x20: offset per type).
    put(at(0x40), std::iter::repeat_n(k, 16));
    put(at(0x20), std::iter::repeat_n(0, 16));
    // Record flags (offset 84 of every 164-byte record): bit 29 set, type in bits 24..28.
    put(at(0x120), (0..4096u32).map(|_| 0x2000_0000 | (ty << 24)));
}
