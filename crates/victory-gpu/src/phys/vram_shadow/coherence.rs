//! The coherence rules of a shadow, as pure functions the lifecycle (`life.rs`) calls and the
//! reference model (`model.rs`) simulates: who may touch which bytes when, what a demotion copies
//! back and what it does to the range afterwards.
//!
//! **One copy at a time.** While a shadow is `Live`, the shadow holds the truth for every byte of its
//! range. The title's pages behind the trapped interior are stale and `PROT_NONE`: a CPU touch
//! faults, and the answer is always the same: the shadow goes home (retract the window so no new
//! stamp names it, wait for the GPU, read the shadow back into the backing, unprotect, retire the
//! buffer) and the access retries on plain memory. The edge bytes (under 4 KiB at each end of the
//! range, on a page the CPU writes next to the view) cannot be trapped, so the host copy of them is
//! compared with the one taken at creation once a tick; a difference means the CPU wrote view bytes
//! and sends the shadow home with the CPU's bytes kept.

/// Where a shadow is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    /// Pages trapped, bytes being copied in, window not published: a fault aborts it (`home.rs`), it never waits.
    Creating,
    /// The window is published; the shadow is the truth.
    Live,
    /// The window is retracted; the readback is in flight.
    Demoting,
    /// Home (or discarded). Nothing refers to it.
    Gone,
}

/// Why a shadow goes home.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cause {
    /// The CPU touched a trapped page (`write`: a store; `ours`: our code, not the title's).
    Cpu { write: bool, ours: bool },
    /// The edge bytes in the host differ from the creation-time copy: the CPU wrote view bytes.
    EdgeWrite,
    /// A view or a root names bytes both inside and outside the range: no single address serves it.
    Straddle,
    /// The title mapped other pages here (the bytes are gone) or freed the backing.
    Remap,
}

/// What a demotion does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Demotion {
    /// The shadow's bytes are copied into the backing (the pages still hold the title's bytes).
    pub readback: bool,
    /// Edge bytes the CPU changed keep the CPU's value (the readback skips them).
    pub keep_cpu_edges: bool,
    /// The same range is never shadowed again (the access pattern shows the CPU needs it).
    pub ban: bool,
}

pub(super) fn demotion(cause: Cause) -> Demotion {
    match cause {
        // The bytes are other pages now: copying would write into someone else's pages.
        Cause::Remap => Demotion { readback: false, keep_cpu_edges: false, ban: false },
        // A store from the CPU needs the shadow's bytes in place first (a partial store must land on
        // the GPU's result, not on stale bytes), and a title that stores here will again.
        Cause::Cpu { write: true, .. } => Demotion { readback: true, keep_cpu_edges: true, ban: true },
        // A load of GPU results: they come home, and the range gets another try after a cooldown
        // when the reader was our own telemetry (`ours`): it is not the title's access pattern.
        Cause::Cpu { write: false, ours } => Demotion { readback: true, keep_cpu_edges: true, ban: !ours },
        Cause::EdgeWrite => Demotion { readback: true, keep_cpu_edges: true, ban: true },
        Cause::Straddle => Demotion { readback: true, keep_cpu_edges: true, ban: false },
    }
}

/// Whether the host's edge bytes differ from the copy taken when the shadow was made.
pub(super) fn edges_changed(baseline: &[u8], host_now: &[u8]) -> bool {
    baseline.len() != host_now.len() || baseline != host_now
}

/// The bytes a readback writes into the backing for the range `[start, start + shadow.len())`:
/// the shadow's, except edge bytes (offsets into the range) the CPU changed since creation.
/// `edges` = `(offset, baseline, host_now)` for each edge.
pub(super) fn readback_bytes(shadow: &[u8], keep_cpu_edges: bool, edges: &[(usize, &[u8], &[u8])]) -> Vec<u8> {
    let mut out = shadow.to_vec();
    if keep_cpu_edges {
        for &(off, base, now) in edges {
            for (i, (&b, &n)) in base.iter().zip(now).enumerate() {
                if b != n {
                    out[off + i] = n;
                }
            }
        }
    }
    out
}

/// The bytes written over a range's edge in the host once the shadow holds them (the host copy is dead
/// data; a poison no store of the title matches makes the next edge check see every store, a memset of
/// zeros over zeros included). Never a constant: a CPU store of one byte matches by chance 1 in 256.
pub(super) fn poison_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| 0xe0 | (((i * 5 + 3) as u8) & 0x1f)).collect()
}

/// Whether a shadow may be made now: nothing recorded and not yet finished may name the range by its
/// host address, or that command's writes land in the stale copy (`Mover::wait_gpu` makes the part
/// that was submitted true; lists recorded but not submitted remain the residual hazard the model
/// shows).
pub(super) fn may_create(gpu_idle: bool, banned: bool, overlaps_live: bool) -> bool {
    gpu_idle && !banned && !overlaps_live
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_store_brings_the_bytes_home_first_and_bans_the_range() {
        let d = demotion(Cause::Cpu { write: true, ours: false });
        assert!(d.readback && d.ban && d.keep_cpu_edges);
        let d = demotion(Cause::Cpu { write: false, ours: true });
        assert!(d.readback && !d.ban, "our own telemetry read is not the title's pattern");
        assert!(demotion(Cause::Cpu { write: false, ours: false }).ban);
    }

    #[test]
    fn a_remap_never_copies_into_the_new_pages() {
        let d = demotion(Cause::Remap);
        assert!(!d.readback && !d.ban);
    }

    #[test]
    fn a_straddling_view_is_not_a_reason_to_ban() {
        let d = demotion(Cause::Straddle);
        assert!(d.readback && !d.ban);
    }

    #[test]
    fn edges_are_compared_whole() {
        assert!(!edges_changed(&[1, 2, 3], &[1, 2, 3]));
        assert!(edges_changed(&[1, 2, 3], &[1, 9, 3]));
        assert!(edges_changed(&[1, 2], &[1, 2, 3]));
        assert!(!edges_changed(&[], &[]));
    }

    #[test]
    fn the_readback_keeps_only_the_bytes_the_cpu_changed_on_the_edges() {
        let shadow = vec![10u8; 8];
        // Edge at offset 0 (3 bytes): the CPU changed the middle one; edge at offset 5 untouched.
        let out = readback_bytes(&shadow, true, &[(0, &[1, 2, 3], &[1, 99, 3]), (5, &[4, 5, 6], &[4, 5, 6])]);
        assert_eq!(out, vec![10, 99, 10, 10, 10, 10, 10, 10]);
        let out = readback_bytes(&shadow, false, &[(0, &[1, 2, 3], &[1, 99, 3])]);
        assert_eq!(out, shadow);
    }

    #[test]
    fn creation_needs_an_idle_gpu_a_free_range_and_no_ban() {
        assert!(may_create(true, false, false));
        assert!(!may_create(false, false, false));
        assert!(!may_create(true, true, false));
        assert!(!may_create(true, false, true));
    }
}
