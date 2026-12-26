//! Which evicted tables are asked for again ([`super`]).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::*};

/// `VICTORY_TABLE_STORE_GHOST=1` (diagnostic, off): remembers, in a 4 MiB Bloom bit set, every table whose slot
/// another table took, and counts the misses that ask for one of them again (`ghost_hit`, over `ghost_set` evictions).
/// A `ghost_hit` near zero says the evicted entries were dead (the address space moved on: more slots would buy
/// nothing); near `ghost_set` says capacity or the replacement choice costs a restamp each. One false yes per
/// ~100 misses is the filter's own noise.
const GHOST_BITS_LOG2: u32 = 25;
pub(super) static GHOST_SET: crate::sharded::Sharded = crate::sharded::Sharded::new();
pub(super) static GHOST_HIT: crate::sharded::Sharded = crate::sharded::Sharded::new();

pub(super) struct Ghost(Box<[AtomicU64]>);

impl Ghost {
    pub(super) fn new() -> Ghost {
        Ghost((0..1usize << (GHOST_BITS_LOG2 - 6)).map(|_| AtomicU64::new(0)).collect())
    }

    fn pos(table: u64) -> (usize, u64) {
        let bit = ((table >> 5).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) >> (64 - GHOST_BITS_LOG2)) as usize;
        (bit >> 6, 1u64 << (bit & 63))
    }

    pub(super) fn insert(&self, table: u64) {
        let (w, m) = Ghost::pos(table);
        self.0[w].fetch_or(m, Relaxed);
    }

    /// Whether `table` was inserted and not taken since; takes it.
    pub(super) fn take(&self, table: u64) -> bool {
        let (w, m) = Ghost::pos(table);
        self.0[w].load(Relaxed) & m != 0 && self.0[w].fetch_and(!m, Relaxed) & m != 0
    }
}

static GHOST_STATE: AtomicU8 = AtomicU8::new(0);
static GHOST_DATA: std::sync::OnceLock<Ghost> = std::sync::OnceLock::new();

#[inline]
pub(super) fn ghost() -> Option<&'static Ghost> {
    match GHOST_STATE.load(Acquire) {
        1 => None,
        2 => GHOST_DATA.get(),
        _ => init_ghost(),
    }
}

#[cold]
fn init_ghost() -> Option<&'static Ghost> {
    if std::env::var("VICTORY_TABLE_STORE_GHOST").is_ok_and(|v| v.trim() == "1") {
        let g = GHOST_DATA.get_or_init(Ghost::new);
        GHOST_STATE.store(2, Release);
        Some(g)
    } else {
        GHOST_STATE.store(1, Release);
        None
    }
}
