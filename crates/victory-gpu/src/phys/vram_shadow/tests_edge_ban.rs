//! w226/w228: the hair solver's 12,600,000-byte range `0x7355100000` was refused for the whole run as `Excluded` because its tail
//! granule `0x7355d00000` (64 KiB, shared with the title's CPU-written 27,440-byte constants at `0x7355d0ae80`) was host-banned.
//! w227 had the same granule cooling, not banned, and shadowed the range. These tests replay both sequences against the pure
//! ban census and the byte model: ban, then shadow attempt, then the neighbour's CPU writes.

use super::model::{BASE, World};
use super::screen::cpu_written;
use crate::phys::vram_tiles::{Exclusion, exclusion_with};

const G: u64 = 0x10000;
/// The hair range of w226/w228 and its tail granule.
const HAIR: u64 = 0x73_5510_0000;
const HAIR_LEN: u64 = 12_600_000;
const TAIL: u64 = 0x73_55d0_0000;

fn banned_only(set: &'static [u64]) -> impl FnMut(u64) -> bool {
    move |va| set.contains(&va)
}

#[test]
fn the_tail_granule_of_the_hair_range_is_the_last_granule_and_reaches_outside_it() {
    assert_eq!((HAIR + HAIR_LEN) & !(G - 1), TAIL);
    assert!(HAIR + HAIR_LEN < TAIL + G && HAIR + HAIR_LEN > TAIL);
    // The CPU neighbour (the 27,440-byte constants view) starts in the same granule, past the range's end.
    assert!(0x73_55d0_ae80 > HAIR + HAIR_LEN && 0x73_55d0_ae80 < TAIL + G);
}

#[test]
fn a_banned_tail_granule_alone_is_an_edge_and_the_old_rule_refused_it() {
    // w226 / w228: first_gap = the tail granule, "host_banned".
    assert_eq!(exclusion_with(HAIR, HAIR_LEN, false, banned_only(&[TAIL])), Exclusion::Banned(TAIL), "VICTORY_VRAM_SHADOW_EDGE_BAN=0 = the old rule");
    assert_eq!(exclusion_with(HAIR, HAIR_LEN, true, banned_only(&[TAIL])), Exclusion::EdgeOnly(1));
    // w227: the same granule cooling (not in the ban set).
    assert_eq!(exclusion_with(HAIR, HAIR_LEN, true, |_| false), Exclusion::Clear);
    assert_eq!(exclusion_with(HAIR, HAIR_LEN, false, |_| false), Exclusion::Clear);
}

#[test]
fn only_the_first_and_last_granule_and_only_when_they_reach_outside_are_edges() {
    // The head granule of an unaligned start is an edge too, both ends together are two.
    let head = HAIR + 0x500 & !(G - 1);
    assert_eq!(exclusion_with(HAIR + 0x500, HAIR_LEN, true, banned_only(&[0x73_5510_0000, TAIL])), Exclusion::EdgeOnly(2));
    assert_eq!(head, HAIR);
    // An interior granule is the range's own: refused (a CPU writer in the middle, or a texture source).
    assert_eq!(exclusion_with(HAIR, HAIR_LEN, true, banned_only(&[TAIL, HAIR + 40 * G])), Exclusion::Banned(HAIR + 40 * G));
    // A granule the range covers entirely is not shared, even at an end: a 64 KiB-aligned start and length.
    assert_eq!(exclusion_with(HAIR, 4 * G, true, banned_only(&[HAIR])), Exclusion::Banned(HAIR));
    assert_eq!(exclusion_with(HAIR, 4 * G, true, banned_only(&[HAIR + 3 * G])), Exclusion::Banned(HAIR + 3 * G));
    // The second-to-last granule is interior.
    assert_eq!(exclusion_with(HAIR, HAIR_LEN, true, banned_only(&[TAIL - G])), Exclusion::Banned(TAIL - G));
    // A range inside one granule: the granule is both ends and shared.
    assert_eq!(exclusion_with(HAIR + 0x100, 0x2000, true, banned_only(&[HAIR])), Exclusion::EdgeOnly(1));
}

#[test]
fn the_cpu_screen_still_passes_a_range_with_one_hostile_edge_granule() {
    // 192 whole granules + the tail = 193; the tail hostile (banned counts as hostile in `cpu_census`): 1 <= 2 + 193 / 16.
    assert!(!cpu_written(193, 0, 1));
    assert!(!cpu_written(193, 0, 2));
    assert!(cpu_written(193, 0, 15), "a range the CPU really writes is still the CPU's");
}

/// The byte model: the hair layout scaled into the model's 256 KiB (range = 3 granules + 0x42c0, neighbour constants 0xae80 into the
/// last granule), the neighbour written every frame like the title's per-frame hair constants, the GPU writing the range.
#[test]
fn the_shadow_made_after_the_ban_stays_coherent_while_the_cpu_writes_the_neighbour_of_the_tail_granule() {
    let (start, len) = (BASE, 3 * G + 0x42c0);
    let tail = BASE + 3 * G;
    let neighbour = tail + 0xae80;
    let mut w = World::new();
    // ban -> attempt (the w226 sequence): the old rule refuses, the new one lets the creation through.
    assert!(matches!(exclusion_with(start, len, false, |va| va == tail), Exclusion::Banned(_)));
    assert_eq!(exclusion_with(start, len, true, |va| va == tail), Exclusion::EdgeOnly(1));
    assert!(w.create(start, len, false));
    for i in 0..60u8 {
        w.cpu_write(neighbour, &[i; 32]);
        w.cpu_write(neighbour + 0x1000, &[i.wrapping_mul(3); 16]);
        w.gpu_write(start + 0x2000, &[i; 8]);
        w.gpu_write(start + len - 0x2c0 - 16, &[i; 8]); // in the last whole page
        w.tick();
    }
    assert!(w.live(), "the neighbour's writes are outside the range: no fault, no edge change");
    assert_eq!((w.faults, w.demotions.len()), (0, 0));
    w.assert_coherent("hair tail ban");
}

#[test]
fn a_cpu_write_to_the_range_itself_still_sends_the_shadow_home() {
    let (start, len) = (BASE, 3 * G + 0x42c0);
    let mut w = World::new();
    assert!(w.create(start, len, false));
    w.gpu_write(start + 0x4000, &[9; 8]);
    w.cpu_write(start + G + 0x10, &[7; 4]); // an interior page: faults, goes home with its bytes
    assert!(!w.live());
    w.assert_coherent("cpu write inside");
}
