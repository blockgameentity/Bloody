//! Which ranges the CPU writes, from what the tile books already know: such a range gets no shadow.
//!
//! A shadow is for bytes only the GPU writes (GatherCopy's UAVs, `fa264909`'s views). A range the title's CPU
//! threads write is a bad shadow in the best case (the first store sends it home with a full readback and a ban)
//! and a stall in the worst: w131 side 3 shadowed `0xf5200000`, 174 MiB of GPU command chunks and root tables a
//! job thread was writing, and the title's hang watchdog ended the run (`home.rs`).
//!
//! The books: `exclude_host_range` marks every root table's granules and every texture source (never tiles),
//! the tile promoter marks pages the CPU wrote (host-banned, or cooling after a strike); seam pages (the
//! unaligned first/last page of a view, shared with CPU neighbours *by design*) are exempt in the books and
//! allowed here by [`EDGE_SLACK`]. A range with more such granules than `EDGE_SLACK + granules / SHARE` is
//! CPU-written. `VICTORY_VRAM_SHADOW_CPU_SCREEN=0` turns the screen off (the old selection).

/// Granules at a range's two ends that may be the CPU's (the pages the unaligned edges sit on).
pub(super) const EDGE_SLACK: u64 = 2;
/// One granule in this many may be the CPU's before the range counts as CPU-written.
pub(super) const SHARE: u64 = 16;

/// Whether the screen is on (default; `VICTORY_VRAM_SHADOW_CPU_SCREEN=0` = off).
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("VICTORY_VRAM_SHADOW_CPU_SCREEN").is_none_or(|v| v != "0"))
}

/// Whether a host-banned edge granule of a range (shared with the CPU neighbour of an unaligned end) lets a shadow go on (default;
/// `VICTORY_VRAM_SHADOW_EDGE_BAN=0` = any banned granule refuses the range as `Excluded`, the old rule).
pub(super) fn edge_ban_ok() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("VICTORY_VRAM_SHADOW_EDGE_BAN").is_none_or(|v| v != "0"))
}

/// Whether a host ban keeps `[start, start + len)` from a shadow. A large or medium plan (it traps whole pages) tolerates a banned
/// first or last granule that reaches outside the range; a small plan, whose every byte is an edge, and any interior granule do not.
pub(super) fn banned(start: u64, len: u64, small: bool) -> bool {
    if super::no_hitch::blocked(start, len, true) {
        return true;
    }
    use crate::phys::vram_tiles::{Exclusion, range_exclusion};
    match range_exclusion(start, len, !small && edge_ban_ok()) {
        Exclusion::Clear => false,
        Exclusion::Banned(_) => true,
        Exclusion::EdgeOnly(n) => {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            super::C_EDGE_BAN.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                tracing::info!(start = format_args!("{start:#x}"), len, edges = n, "VICTORY_VRAM_SHADOW: a host-banned edge granule is the neighbour's, not the range's; the shadow goes on");
            }
            false
        }
    }
}

/// Side-effect-free check for diagnostics: does not increment counters or log.
pub(super) fn would_ban(start: u64, len: u64, small: bool) -> bool {
    if super::no_hitch::blocked(start, len, false) {
        return true;
    }
    use crate::phys::vram_tiles::{Exclusion, range_exclusion};
    matches!(range_exclusion(start, len, !small && edge_ban_ok()), Exclusion::Banned(_))
}

/// Whether a range of `granules` 64 KiB pages with `excluded` (root tables, texture sources) and `hostile`
/// (host-banned or cooling) pages among them is written by the CPU.
pub(super) fn cpu_written(granules: u64, excluded: u64, hostile: u64) -> bool {
    excluded.saturating_add(hostile) > EDGE_SLACK + granules / SHARE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_unaligned_ends_of_a_gpu_buffer_are_not_a_reason() {
        // GatherCopy's 6 MiB UAV: 96 granules, its first and last page shared with CPU constants.
        assert!(!cpu_written(97, 0, 2));
        assert!(!cpu_written(97, 1, 1));
        assert!(!cpu_written(97, 0, 0));
    }

    #[test]
    fn a_range_full_of_root_tables_or_cooling_pages_is_the_cpus() {
        // w131's 174 MiB command-chunk span: 2784 granules; a table in a third of them is far over 2 + 174.
        assert!(cpu_written(2784, 900, 0));
        assert!(cpu_written(2784, 0, 400));
        assert!(!cpu_written(96, 8, 0), "8 of 96 is the limit: 2 + 96/16");
        assert!(cpu_written(96, 9, 0));
        assert!(!cpu_written(96, 4, 4));
    }

    #[test]
    fn a_tiny_range_tolerates_only_its_two_ends() {
        assert!(!cpu_written(4, 2, 0));
        assert!(cpu_written(4, 2, 1));
    }
}
