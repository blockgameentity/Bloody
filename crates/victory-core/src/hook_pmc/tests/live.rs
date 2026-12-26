//! On the machine's own counters. Skipped where the kernel or the CPU has none for us.

use std::hint::black_box;

use super::super::group::{Group, Refused, tsc_hz};
use super::*;

fn pin(cpu: usize) {
    // SAFETY: a zeroed set is a valid empty one; the call reads it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, size_of_val(&set), &raw const set);
    }
}

/// A group on a P core, or `None` with the reason printed.
fn group(rdpmc: bool) -> Option<Group> {
    let topo = crate::topology::host();
    if topo.e_cores.is_empty() {
        println!("SKIPPED: not a hybrid CPU");
        return None;
    }
    pin(topo.p_cores[2]);
    match Group::open(EVENTS, rdpmc) {
        Ok(g) => {
            println!("{} events, rdpmc {}, a reading costs {:?}", g.events(), g.uses_rdpmc(), g.cost);
            Some(g)
        }
        Err(Refused::Later) => {
            println!("SKIPPED: could not stay on a P core");
            None
        }
        Err(Refused::Never(why)) => {
            println!("SKIPPED: {why}");
            None
        }
    }
}

fn at(name: &str) -> usize {
    NAMES.iter().position(|n| *n == name).unwrap()
}

/// The best of a few tries: other work on the machine can take the group off the CPU.
fn measure(g: &Group, mut f: impl FnMut()) -> Delta {
    for _ in 0..50 {
        let a = g.read();
        f();
        let b = g.read();
        if let (Some(a), Some(b)) = (a, b)
            && let Some(mut d) = between(&a, &b)
        {
            sub(&mut d, &g.cost);
            for (n, v) in NAMES.iter().zip(d).take(2 + g.events()) {
                println!("  {n:<22} {v}");
            }
            return d;
        }
    }
    panic!("the group never counted a whole stretch");
}

/// One cycle through every line of 64 MiB in random order.
fn ring() -> Vec<[u32; 16]> {
    let n = (64 << 20) / 64;
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for i in (1..n).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        order.swap(i, (seed % (i as u64 + 1)) as usize);
    }
    let mut lines = vec![[0u32; 16]; n];
    // 4 KiB pages: huge ones would hide the walks.
    // SAFETY: advice on our own mapping; an unaligned head is left out.
    unsafe {
        let from = (lines.as_ptr() as usize).next_multiple_of(4096);
        libc::madvise(from as *mut _, (64 << 20) - 8192, libc::MADV_NOHUGEPAGE);
    }
    for w in 0..n {
        lines[order[w] as usize][0] = order[(w + 1) % n];
    }
    lines
}

const STEPS: i64 = 100_000;

fn chase_and_spin(g: &Group) {
    let lines = ring();
    println!("chase:");
    let mut p = 0u32;
    let chase = measure(g, || {
        for _ in 0..STEPS {
            p = lines[p as usize][0];
        }
        black_box(p);
    });
    println!("spin:");
    let spin = measure(g, || {
        let mut x = 1u64;
        for _ in 0..STEPS * 10 {
            // SAFETY: arithmetic on one register.
            unsafe { std::arch::asm!("lea {x}, [{x} + {x} * 2 + 1]", x = inout(reg) x, options(pure, nomem, nostack)) };
        }
        black_box(x);
    });
    // A user-mode cycle rate no machine leaves: the two clocks and the unit of ref_cycles hold together.
    let ghz = |d: &Delta| d[at("cycles")] as f64 / (d[REF] as f64 * 1e9 / tsc_hz() as f64);
    for d in [&chase, &spin] {
        assert!((0.4..7.0).contains(&ghz(d)), "{} GHz", ghz(d));
        assert!(d[WALL] > 0 && d[ON_CPU] > 0 && d[ON_CPU] <= d[WALL] + d[WALL] / 20 + 1000, "{d:?}");
        assert!(d[at("core_cycles")] <= d[at("cycles")] * 11 / 10);
    }
    assert!(chase[at("instructions")] >= STEPS && spin[at("instructions")] >= STEPS * 10);
    if g.events() < EVENTS {
        println!("only {} events: the misses are not checked", g.events());
        return;
    }
    // 64 MiB against 2 MiB of L2, 33 of L3 and 8 MiB of second-level TLB reach.
    assert!(chase[at("l2_miss")] > STEPS * 7 / 10, "{chase:?}");
    assert!(chase[at("l3_miss")] > STEPS / 5, "{chase:?}");
    assert!(chase[at("walks")] > STEPS / 2, "{chase:?}");
    assert!(chase[at("walk_cycles")] > STEPS && chase[at("load_stall_cycles")] > chase[at("cycles")] / 2, "{chase:?}");
    for e in ["l2_miss", "l3_miss", "walks"] {
        assert!(spin[at(e)] < STEPS / 100, "{e}: {spin:?}");
    }
    assert!(spin[at("load_stall_cycles")] < spin[at("cycles")] / 20, "{spin:?}");
}

#[test]
fn a_pointer_chase_misses_and_a_register_spin_does_not() {
    if let Some(g) = group(true) {
        chase_and_spin(&g);
    }
}

#[test]
fn the_read_call_says_the_same() {
    if let Some(g) = group(false) {
        assert!(!g.uses_rdpmc());
        chase_and_spin(&g);
    }
}

#[test]
fn time_off_the_cpu_is_wall_only() {
    for rdpmc in [true, false] {
        let Some(g) = group(rdpmc) else { return };
        let d = measure(&g, || std::thread::sleep(std::time::Duration::from_millis(20)));
        assert!(d[WALL] >= 19_000_000 && d[ON_CPU] < 5_000_000 && d[ON_CPU] >= 0, "{d:?}");
    }
}

#[test]
fn a_trip_to_an_e_core_is_seen() {
    for rdpmc in [true, false] {
        let Some(g) = group(rdpmc) else { return };
        let topo = crate::topology::host();
        let spin = || (0..200_000u64).for_each(|i| _ = black_box(i));
        let a = g.read().expect("counting on the P core");
        pin(topo.e_cores[0]);
        spin();
        let there = g.read();
        pin(topo.p_cores[2]);
        spin();
        let back = g.read().expect("counting again");
        assert!(there.is_none_or(|t| between(&a, &t).is_none()), "read on the E core");
        assert!(between(&a, &back).is_none(), "{a:?} {back:?}");
    }
}

#[test]
fn the_hooks_measure_through_the_real_group() {
    if group(true).is_none() {
        return;
    }
    EVERY.store(1, Relaxed);
    let lines = ring();
    let mut p = 0u32;
    for _ in 0..2000 {
        let _hook = crate::critpath::record_hook(ev::FAM_RECORD_PIPELINE);
        crate::critpath::record_part(ev::FAM_PIPELINE_BOOKS);
        for _ in 0..50 {
            p = lines[p as usize][0];
        }
        crate::critpath::record_part(ev::FAM_PIPELINE_KEY);
    }
    black_box(p);
    let c = counts();
    let get = |k: &str| c.iter().find(|(n, _)| n == &format!("hook_pmc.set_pipeline.key.{k}")).map_or(0, |x| x.1);
    c.iter().filter(|(n, _)| n.contains("set_pipeline")).for_each(|(n, v)| println!("  {n} {v}"));
    let n = get("samples");
    assert!(n > 1000, "{n} samples, {} lost", get("lost"));
    if USED.load(Relaxed) as usize == EVENTS {
        let misses = get("l2_miss") as f64 / n as f64;
        assert!((30.0..56.0).contains(&misses), "{misses} L2 misses in 50 steps");
    }
}
