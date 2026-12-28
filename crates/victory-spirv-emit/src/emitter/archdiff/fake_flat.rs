//! The guard's flat page table for the archdiff memories, with `VICTORY_GUARD_FLAT=1` (set `VICTORY_GUARD_TABLE_REGS=1` too for
//! the form a run translates): every page past the first is admitted, below 64 GiB by its word and above by the window.
//! `ARCHDIFF_FLAT_HOLES=<n>`: one page in `n` below 64 GiB is refused, one word in `n` ends 256 bytes into its page, and no
//! address above is admitted for an odd `n`: what a refused load gives is then compared too.

use std::sync::OnceLock;

use victory_shader::guard_flat::{AT, PAGES, TOP_HIGH, WINDOW_AT};

use super::run::GUARD_HEADER;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_GUARD_FLAT").is_ok_and(|v| v == "1"))
}

fn holes() -> u64 {
    static HOLES: OnceLock<u64> = OnceLock::new();
    *HOLES.get_or_init(|| std::env::var("ARCHDIFF_FLAT_HOLES").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The word of page `page`.
fn word(page: u64) -> u32 {
    let mix = page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
    match holes() {
        _ if page == 0 => 0,
        0 => i32::MAX as u32,
        n if mix.is_multiple_of(n) => 0,
        n if mix % n == 1 => 256,
        _ => i32::MAX as u32,
    }
}

/// The byte of the header, the zeros or the table at `address`.
pub fn byte(address: u64) -> Option<u8> {
    let at = address.checked_sub(GUARD_HEADER).filter(|&a| on() && a < (AT + PAGES * 4) as u64)?;
    let window = WINDOW_AT as u64..WINDOW_AT as u64 + 8;
    Some(if at >= AT as u64 {
        let k = at - AT as u64;
        (word(k / 4) >> (8 * (k % 4))) as u8
    } else if window.contains(&at) && holes() % 2 == 0 {
        let all = u64::from(TOP_HIGH) << 32 | u64::from(u32::MAX - TOP_HIGH);
        (all >> (8 * (at - window.start))) as u8
    } else {
        0
    })
}
