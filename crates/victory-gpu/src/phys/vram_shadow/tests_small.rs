//! The reference model's scenarios for small shadows (`VICTORY_VRAM_SHADOW_SMALL`): a range under one
//! 4 KiB page of CPU-written neighbours, nothing trapped, the host copy kept readable and refreshed.

use super::coherence::Cause;
use super::model::{BASE, World};

/// `fa264909`'s 3072-byte UAV, 0xf150 into its 64 KiB page, with constants on both sides.
const S: u64 = BASE + 0xf150;
const LEN: u64 = 3072;

fn world() -> World {
    let mut w = World::new();
    assert!(w.create_small(S, LEN));
    w
}

#[test]
fn the_cpu_writes_the_neighbours_every_frame_without_a_fault_or_a_demotion() {
    let mut w = world();
    for i in 0..50u8 {
        w.cpu_write(S - 0x20, &[i; 16]); // the constants before it
        w.cpu_write(S + LEN + 0x10, &[i; 16]); // and after it
        w.gpu_write(S + 0x100, &[i; 8]);
        w.tick();
        w.refresh();
    }
    assert_eq!((w.faults, w.demotions.len()), (0, 0));
    assert!(w.live());
    w.assert_coherent("scenario");
}

#[test]
fn the_gpu_reads_its_own_writes_from_the_shadow_and_the_host_copy_follows_at_the_refresh() {
    let mut w = world();
    w.gpu_write(S + 0x40, &[1, 2, 3, 4]);
    assert_eq!(w.gpu_read(S + 0x40, 4), vec![1, 2, 3, 4]);
    let stale = w.cpu_read(S + 0x40, 4);
    assert_ne!(stale, vec![1, 2, 3, 4], "before the refresh the CPU sees the creation-time bytes");
    assert!(w.reads_edge(S + 0x40, 4));
    w.refresh();
    assert_eq!(w.cpu_read(S + 0x40, 4), vec![1, 2, 3, 4], "after it, the GPU's bytes (no poison, ever)");
    assert!(w.live() && w.faults == 0);
    w.assert_coherent("scenario");
}

#[test]
fn a_cpu_store_into_the_range_is_caught_at_the_tick_and_keeps_the_cpus_byte() {
    let mut w = world();
    w.gpu_write(S + 0x10, &[5; 4]);
    w.gpu_write(S + 0x800, &[6; 4]);
    w.execute_all();
    w.refresh();
    w.gpu_write(S + 0x900, &[8; 4]); // after the refresh: only the shadow has it
    w.execute_all();
    w.cpu_write(S + 0x80, &[0xee]);
    assert!(w.live() && w.faults == 0, "nothing was trapped");
    w.tick();
    assert_eq!(w.demotions, vec![Cause::EdgeWrite]);
    assert_eq!(w.cpu_read(S + 0x80, 1), vec![0xee], "the CPU's byte survived");
    assert_eq!(w.cpu_read(S + 0x10, 4), vec![5; 4]);
    assert_eq!(w.cpu_read(S + 0x800, 4), vec![6; 4]);
    assert_eq!(w.cpu_read(S + 0x900, 4), vec![8; 4], "the GPU's later result came home");
    w.assert_coherent("scenario");
    assert!(!w.create_small(S, LEN), "a title that stores into it is banned from shadows");
}

#[test]
fn a_view_over_the_neighbours_too_sends_the_shadow_home_without_a_ban() {
    let mut w = world();
    w.gpu_write(S + 0x20, &[9; 8]);
    w.gpu_write(S - 0x40, &[7; 0x60]); // a view of the whole constants page straddles the range
    assert!(!w.live());
    assert_eq!(w.demotions, vec![Cause::Straddle]);
    w.assert_coherent("scenario");
    assert_eq!(w.cpu_read(S + 0x20, 8), vec![9; 8]);
    w.execute_all();
    assert!(w.create_small(S, LEN), "a straddle is not a ban");
}

#[test]
fn a_remap_drops_a_small_shadow_without_a_copy() {
    let mut w = world();
    w.gpu_write(S + 0x40, &[1; 4]);
    w.execute_all();
    w.remap();
    assert!(!w.live());
    w.assert_coherent("scenario");
}

/// w132/w133: `check_view` looked a shadow up with `if let Some(sh) = REG.lock()...` and demoted it inside the
/// body, with `REG` still held; the demotion's unlist took `REG` again and the thread parked on itself. The
/// lookup must hand back the shadow with `REG` free.
#[test]
fn looking_a_shadow_up_leaves_the_registry_free_for_its_demotion() {
    let _ = super::shadow(u64::MAX);
    let held = super::REG.try_lock();
    assert!(held.is_some(), "REG is free after a lookup");
}
