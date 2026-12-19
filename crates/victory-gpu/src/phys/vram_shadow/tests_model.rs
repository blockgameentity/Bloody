//! The reference model's scenarios (`model.rs`): address -> copy over time with record, submit,
//! execute and CPU events.

use super::coherence::Cause;
use super::model::{BASE, N, World};

const S: u64 = BASE + 0x1500;
const LEN: u64 = 0x10000;
const E: u64 = S + LEN;

fn world() -> World {
    let mut w = World::new();
    assert!(w.create(S, LEN, false));
    w
}

#[test]
fn gpu_results_are_read_by_the_gpu_from_the_shadow_and_by_the_cpu_after_a_demotion() {
    let mut w = world();
    w.gpu_write(S + 0x3000, &[1, 2, 3, 4]);
    assert_eq!(w.gpu_read(S + 0x3000, 4), vec![1, 2, 3, 4]);
    // The host copy is stale until the CPU asks.
    assert_ne!(&w.host[0x4500..0x4504], &[1, 2, 3, 4]);
    assert_eq!(w.cpu_read(S + 0x3000, 4), vec![1, 2, 3, 4]);
    assert_eq!((w.faults, w.demotions.len()), (1, 1));
    assert!(!w.live());
    w.assert_coherent("scenario");
}

#[test]
fn placement_is_byte_exact_at_both_ends() {
    let mut w = world();
    for (a, v) in [(S - 1, 0xa1u8), (S, 0xa2), (E - 1, 0xa3), (E, 0xa4)] {
        w.gpu_write(a, &[v]);
    }
    w.execute_all();
    let at = |a: u64| (a - BASE) as usize;
    assert_eq!((w.host[at(S - 1)], w.host[at(E)]), (0xa1, 0xa4), "outside the range: host");
    assert_ne!((w.host[at(S)], w.host[at(E - 1)]), (0xa2, 0xa3), "inside: the shadow, not the host");
    w.assert_coherent("scenario");
    assert!(w.live(), "no CPU access, no demotion");
}

#[test]
fn a_store_that_straddles_the_range_sends_it_home_first() {
    let mut w = world();
    w.gpu_write(S + 0x20, &[9; 8]);
    w.gpu_write(S - 4, &[7; 8]);
    assert!(!w.live());
    assert_eq!(w.demotions, vec![Cause::Straddle]);
    w.assert_coherent("scenario");
    assert_eq!(w.cpu_read(S - 4, 8), vec![7; 8]);
    assert_eq!(w.cpu_read(S + 0x20, 8), vec![9; 8], "the earlier store came home");
}

#[test]
fn a_neighbour_on_the_edge_page_is_written_without_a_fault() {
    let mut w = world();
    // Bytes just before the range share its first page; the CPU writes them every frame.
    for i in 0..20u8 {
        w.cpu_write(S - 0x100 + u64::from(i) * 4, &[i; 4]);
        w.tick();
    }
    assert_eq!(w.faults, 0);
    assert!(w.live() && w.demotions.is_empty());
    w.assert_coherent("scenario");
}

#[test]
fn a_cpu_store_into_an_edge_is_caught_at_the_tick_and_keeps_the_cpus_byte() {
    let mut w = world();
    w.gpu_write(S + 0x10, &[5, 5, 5, 5]); // GPU result on the head edge
    w.gpu_write(S + 0x5000, &[6; 4]);
    w.execute_all();
    // The CPU stores one byte of the view on the edge page: no trap there.
    w.cpu_write(S + 0x80, &[0xee]);
    assert!(w.live() && w.faults == 0);
    w.tick();
    assert_eq!(w.demotions, vec![Cause::EdgeWrite]);
    assert_eq!(w.cpu_read(S + 0x80, 1), vec![0xee], "the CPU's byte survived");
    assert_eq!(w.cpu_read(S + 0x10, 4), vec![5; 4], "the GPU's edge bytes the CPU did not change came home");
    assert_eq!(w.cpu_read(S + 0x5000, 4), vec![6; 4]);
    w.assert_coherent("scenario");
}

#[test]
fn a_banned_range_is_not_shadowed_again_but_a_straddle_is_not_a_ban() {
    let mut w = world();
    w.cpu_write(S + 0x4000, &[1]);
    assert!(!w.create(S, LEN, false), "the title stores into it: banned");
    let mut w = world();
    w.gpu_write(S - 4, &[1; 8]);
    w.execute_all();
    assert!(w.create(S, LEN, false), "a straddling view is cause to go home, not to stay home");
}

#[test]
fn a_remap_drops_the_shadow_without_copying_into_the_new_pages() {
    let mut w = world();
    w.gpu_write(S + 0x3000, &[1, 2, 3, 4]);
    w.execute_all();
    w.host[0x4500..0x4504].copy_from_slice(&[0xcc; 4]); // the new pages' bytes
    w.truth[0x4500..0x4504].copy_from_slice(&[0xcc; 4]);
    w.remap();
    assert_eq!(&w.host[0x4500..0x4504], &[0xcc ^ 0x55; 4], "no copy into the new pages");
    w.assert_coherent("scenario");
}

#[test]
fn a_write_through_the_backing_reaches_both_copies() {
    let mut w = world();
    w.backing_write(S + 0x2000, &[8, 8, 8, 8]);
    assert_eq!(w.gpu_read(S + 0x2000, 4), vec![8; 4]);
    w.backing_write(S - 8, &[3; 16]);
    w.assert_coherent("");
    assert!(w.live(), "a write by our own loader is no CPU fault");
    assert_eq!(w.cpu_read(S - 8, 16), vec![3; 16]);
}

/// Why creation waits for an idle GPU: a store recorded with the host address and executed after the
/// shadow copied the range lands in the stale copy, and the readback then overwrites it.
#[test]
fn creating_with_work_in_flight_loses_a_store_and_the_idle_rule_refuses_it() {
    let mut w = World::new();
    w.gpu_write(S + 0x3000, &[0x77; 4]); // recorded with the host placement
    assert!(!w.create(S, LEN, false), "not idle: refused");
    assert!(w.create(S, LEN, true), "forced, as a racing recorder would");
    w.execute_all(); // the store lands in host, the shadow copy is already taken
    assert_eq!(w.cpu_read(S + 0x3000, 4).len(), 4);
    assert_ne!(w.cpu_read(S + 0x3000, 4), vec![0x77; 4], "the store was lost: this is the residual hazard");
    // Idle first, as the lifecycle does (`Mover::wait_gpu`): nothing is lost.
    let mut w = World::new();
    w.gpu_write(S + 0x3000, &[0x77; 4]);
    w.execute_all();
    assert!(w.create(S, LEN, false));
    assert_eq!(w.cpu_read(S + 0x3000, 4), vec![0x77; 4]);
    w.assert_coherent("");
}

/// A deterministic mix of GPU stores and loads, CPU accesses on both sides of the edges, loader
/// writes, ticks and remaps: every read returns the truth, and host plus shadow always agree with it.
#[test]
fn random_programs_never_show_two_values() {
    for seed in 1..=300u64 {
        let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = move |m: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % m
        };
        let mut w = World::new();
        for step in 0..120 {
            // Addresses cluster at the range's ends, where the rules differ.
            let near = |n: u64| match n % 5 {
                0 => S - 64 + n % 128,
                1 => E - 64 + n % 128,
                2 => S + 0x1000 + n % 0x800,
                _ => S + n % LEN,
            };
            let len = 1 + next(40) as usize;
            let a = near(next(1 << 20)).min(BASE + N as u64 - 64);
            let bytes: Vec<u8> = (0..len).map(|_| next(200) as u8).collect();
            match next(10) {
                0 | 1 => w.gpu_write(a, &bytes),
                2 => assert_eq!(w.gpu_read(a, len), w.truth[(a - BASE) as usize..][..len], "seed {seed} step {step}: gpu read"),
                3 => {
                    w.cpu_write(a, &bytes);
                    w.tick(); // a CPU store is noticed before the next GPU access
                }
                4 if !w.reads_edge(a, len) => assert_eq!(w.cpu_read(a, len), w.truth[(a - BASE) as usize..][..len], "seed {seed} step {step}: cpu read"),
                4 => {}
                5 => w.backing_write(a, &bytes),
                6 => {
                    w.execute_all();
                    w.create(S, LEN, false);
                }
                7 => w.tick(),
                8 if next(8) == 0 => w.remap(),
                _ => w.execute_all(),
            }
            w.assert_coherent(&format!("seed {seed} step {step}"));
        }
    }
}

/// The documented hole: a CPU *read* of an edge byte (under a page, so nothing can trap it) sees the
/// poison, not the GPU's value. A read of the trapped interior demotes first and is exact.
#[test]
fn a_cpu_read_of_an_edge_byte_sees_the_poison_but_the_interior_is_exact() {
    let mut w = World::new();
    assert!(w.create(S, LEN, false));
    assert!(w.reads_edge(S, 4));
    assert_ne!(w.cpu_read(S, 4), w.truth[(S - BASE) as usize..][..4], "the hole exists, so the docs must keep saying so");
    let mut w = World::new();
    assert!(w.create(S, LEN, false));
    assert!(!w.reads_edge(S + 0x1800, 4));
    assert_eq!(w.cpu_read(S + 0x1800, 4), w.truth[(S + 0x1800 - BASE) as usize..][..4]);
}

/// `bans.rs`: a ban ends, and the second shadow of a range that the CPU stored into is as coherent as the first
/// (the model has no clock: `lift_bans` is the cool-down being over).
#[test]
fn a_range_shadowed_again_after_its_ban_ended_is_coherent_through_a_second_cpu_store() {
    let mut w = world();
    w.gpu_write(S + 0x3000, &[1, 2, 3, 4]);
    w.cpu_write(S + 0x4000, &[0xaa]);
    assert!(!w.live());
    assert!(!w.create(S, LEN, false), "banned while the cool-down runs");
    w.lift_bans();
    w.execute_all();
    assert!(w.create(S, LEN, false), "the title has put the memory to rest: the range may be shadowed again");
    w.assert_coherent("second shadow");
    w.gpu_write(S + 0x6000, &[9, 8, 7, 6]);
    assert_eq!(w.gpu_read(S + 0x6000, 4), vec![9, 8, 7, 6]);
    assert_eq!(w.cpu_read(S + 0x3000, 4), vec![1, 2, 3, 4], "the first life's GPU bytes came home and survived the second");
    assert_eq!(w.cpu_read(S + 0x4000, 1), vec![0xaa], "and the CPU's byte too");
    w.cpu_write(S + 0x7000, &[0xbb]);
    assert_eq!(w.demotions.len(), 2);
    assert_eq!(w.cpu_read(S + 0x6000, 4), vec![9, 8, 7, 6], "the second life's GPU bytes came home");
    assert_eq!(w.cpu_read(S + 0x7000, 1), vec![0xbb]);
    w.assert_coherent("scenario");
}
