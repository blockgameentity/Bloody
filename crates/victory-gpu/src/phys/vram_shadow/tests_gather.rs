//! The exact shape of `CS_Primary_GatherCopy`'s skewed UAV (w136): 6 MiB at `0x73760bdf00`, page offset `0xdf00`
//! in its 64 KiB granule, the CPU writing the `0xdf00` bytes in front of it, in the same granule and 4 KiB page.

use super::coherence::Cause;
use super::model::{BASE, World};
use super::plan::{PAGE, Plan};
use victory_devmem::GRANULE;

const MIB: u64 = 1 << 20;

#[test]
fn the_6_mib_uav_at_page_offset_0xdf00_has_two_short_edges_and_traps_every_whole_page_between() {
    let (start, len) = (0x73_760b_df00u64, 6 * MIB);
    // The creation's own limits: `Plan::of(.., min_bytes 256 KiB, max_bytes 64 MiB, MIN_PAGES 4)`.
    let p = Plan::of(start, len, 256 << 10, 64 * MIB, 4).unwrap();
    assert_eq!((p.lo, p.hi), (0x73_760b_e000, 0x73_766b_d000));
    assert_eq!(p.edges(), vec![(start, 0x100), (0x73_766b_d000, 0xf00)], "256 B in front, 3840 B behind");
    assert_eq!((p.hi - p.lo) / PAGE, 1535, "whole 4 KiB pages trapped");
    // Every byte the CPU writes before the view (the whole of its granule's head) is outside the plan.
    let head = start & !(GRANULE - 1);
    assert_eq!(start - head, 0xdf00);
    assert!(!p.traps(head) && !p.traps(start - 1) && !p.traps(start) && p.traps(p.lo));
    assert_eq!(p.cover(start - 1, 1), super::plan::Cover::Outside);
    assert_eq!(p.cover(start, 1), super::plan::Cover::Inside);
    // The descriptor's view is exactly the range: it is `Inside`, so the shadow answers it (no straddle).
    assert_eq!(p.cover(start, len), super::plan::Cover::Inside);
}

/// The same geometry inside the model's 256 KiB (`start = BASE + 0xdf00`, 192 KiB long: an edge at each end).
const S: u64 = BASE + 0xdf00;
const LEN: u64 = 0x30000;

#[test]
fn cpu_writes_in_front_of_the_view_never_fault_the_shadow_and_the_gpu_ping_pongs_through_it() {
    let mut w = World::new();
    assert!(w.create(S, LEN, false));
    // The title's CPU writes everything before the view every frame: whole 4 KiB pages, then the bytes of the
    // edge's own page that precede the view.
    for frame in 0..8u8 {
        for page in 0..0xe {
            w.cpu_write(BASE + page * PAGE + 0x10, &[frame; 8]);
        }
        w.cpu_write(S - 0x40, &[frame ^ 0x55; 0x40]);
        // One frame of GatherCopy: scatter into the view, then read it back (the other parity of the ping-pong).
        for i in 0..64u64 {
            w.gpu_write(S + 0x4000 + i * 0x7f, &[frame, i as u8]);
        }
        w.execute_all();
        assert_eq!(w.gpu_read(S + 0x4000, 2), vec![frame, 0]);
        w.tick();
    }
    assert_eq!(w.faults, 0, "nothing the CPU wrote is trapped");
    assert!(w.live() && w.demotions.is_empty());
    w.assert_coherent("cpu writes before the view");
}

#[test]
fn a_cpu_store_into_the_256_byte_edge_sends_the_shadow_home_and_keeps_the_cpus_bytes_and_the_gpus() {
    let mut w = World::new();
    assert!(w.create(S, LEN, false));
    w.gpu_write(S + 0x8000, &[0xaa; 16]);
    w.gpu_write(S + 0x20, &[0xbb; 4]);
    w.execute_all();
    w.cpu_write(S + 0x10, &[0xcc; 4]);
    w.tick();
    assert_eq!(w.demotions, vec![Cause::EdgeWrite]);
    assert!(!w.live());
    assert_eq!(w.cpu_read(S + 0x10, 4), vec![0xcc; 4], "the CPU's store survives");
    assert_eq!(w.cpu_read(S + 0x20, 4), vec![0xbb; 4], "and so do the GPU's bytes next to it");
    assert_eq!(w.cpu_read(S + 0x8000, 16), vec![0xaa; 16]);
    w.assert_coherent("edge store");
}

#[test]
fn a_candidate_noted_by_one_thread_in_two_frames_has_two_hits_and_two_threads_in_one_frame_one() {
    use super::Cand;
    let fresh = || Cand { hits: 0, first: std::time::Instant::now(), frame: u64::MAX - 1, said: false };
    // By frame: GatherCopy is recorded by one job thread every frame.
    let mut c = fresh();
    c.hit(100);
    c.hit(100);
    assert_eq!(c.hits, 1, "a second thread in the same frame is the same hit");
    c.hit(101);
    assert_eq!(c.hits, 2, "the next frame is the second hit: `_MIN_HITS` 2 is reached");
    // By thread (`VICTORY_VRAM_SHADOW_HITS=thread`, frame u64::MAX): every thread's first sighting counts.
    let mut t = fresh();
    t.hit(u64::MAX);
    t.hit(u64::MAX);
    assert_eq!(t.hits, 2);
}

#[test]
fn the_screen_lets_a_gpu_buffer_pass_whose_first_page_is_the_only_page_the_cpu_struck() {
    use super::screen::cpu_written;
    // 98 granules touched by the 6 MiB view: the first struck by the title's CPU, 96 only collateral (not counted).
    assert!(!cpu_written(98, 0, 1));
    // The old census counted the collateral too (`VICTORY_VRAM_SHADOW_SCREEN_STRUCK=0`): refused.
    assert!(cpu_written(98, 0, 98));
}
