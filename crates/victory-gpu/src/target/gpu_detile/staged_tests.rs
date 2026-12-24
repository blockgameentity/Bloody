use std::cell::Cell;
use std::collections::HashMap;

use super::*;

#[test]
fn switches_and_limits_come_from_the_environment() {
    let with = |pairs: &[(&str, &str)]| {
        let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Config::from_env(|k| map.get(k).cloned())
    };
    assert_eq!(with(&[]), Config { on: true, max_block: 4 << 20, cap: 64 << 20 });
    assert!(!with(&[("VICTORY_DETILE_STAGE", "0")]).on);
    let c = with(&[("VICTORY_DETILE_STAGE_MAX_KIB", "1"), ("VICTORY_DETILE_STAGE_MIB", "16")]);
    assert_eq!((c.max_block, c.cap), (MIN_BLOCK, 16 << 20));
}

#[test]
fn a_block_is_the_next_power_of_two_up_to_the_largest() {
    assert_eq!(class_of(1, 8 << 20), Some((0, 64 << 10)));
    assert_eq!(class_of(64 << 10, 8 << 20), Some((0, 64 << 10)));
    assert_eq!(class_of((64 << 10) + 1, 8 << 20), Some((1, 128 << 10)));
    assert_eq!(class_of(8 << 20, 8 << 20), Some((7, 8 << 20)));
    assert_eq!(class_of((8 << 20) + 1, 8 << 20), None);
    assert_eq!(class_of(u64::MAX, 8 << 20), None);
}

#[test]
fn the_pool_stays_under_its_cap_reuses_blocks_and_drops_other_sizes_for_room() {
    let cap = 4 * MIN_BLOCK;
    let mut pool: Pool<u32> = Pool::new();
    let mut gone = Vec::new();
    // Two small blocks and one double one fill the cap; a lent block is never taken back.
    assert_eq!(pool.take(0, MIN_BLOCK, cap, &mut gone), Ok(None));
    assert_eq!(pool.take(0, MIN_BLOCK, cap, &mut gone), Ok(None));
    assert_eq!(pool.take(1, 2 * MIN_BLOCK, cap, &mut gone), Ok(None));
    assert_eq!((pool.held, pool.take(0, MIN_BLOCK, cap, &mut gone)), (cap, Err(())));
    // A returned block serves the next job of its size without growth.
    pool.put(0, 7);
    assert_eq!(pool.take(0, MIN_BLOCK, cap, &mut gone), Ok(Some(7)));
    // Another size: free blocks are dropped, largest first, until it fits.
    pool.put(0, 1);
    pool.put(0, 2);
    pool.put(1, 3);
    assert_eq!(pool.take(2, 4 * MIN_BLOCK, cap, &mut gone), Ok(None));
    assert_eq!(gone, vec![3, 2, 1]);
    assert_eq!(pool.held, cap);
    // An allocation that failed gives its room back.
    pool.forget(4 * MIN_BLOCK);
    assert_eq!(pool.held, 0);
}

fn counter(name: &str) -> u64 {
    fields().iter().find(|(n, _)| *n == name).map_or_else(|| panic!("{name}"), |&(_, v)| v)
}

#[test]
fn leases_from_many_threads_never_pass_the_cap_and_are_counted() {
    static SHARED: Mutex<Pool<u64>> = Mutex::new(Pool::new());
    const CAP: u64 = 16 * MIN_BLOCK;
    let (made0, refused0, evicted0) = (counter("detile_stage.blocks_made"), counter("detile_stage.refused_cap"), counter("detile_stage.blocks_evicted"));

    // A failed allocation gives its room back and is not counted as a block.
    assert!(lease(&SHARED, 0, MIN_BLOCK, CAP, || Err("no".into())).is_none());
    assert_eq!((SHARED.lock().held, counter("detile_stage.blocks_made")), (0, made0));
    // Lent blocks fill the cap: the next one is refused, a dropped one is lent again.
    let lent: Vec<_> = (0..16).map(|i| lease(&SHARED, 0, MIN_BLOCK, CAP, || Ok(i)).unwrap()).collect();
    assert!(lease(&SHARED, 0, MIN_BLOCK, CAP, || Ok(99)).is_none());
    assert_eq!(counter("detile_stage.refused_cap"), refused0 + 1);
    drop(lent);
    assert_eq!(lease(&SHARED, 0, MIN_BLOCK, CAP, || panic!("a free block")).map(|l| l.block.is_some()), Some(true));
    // Another size evicts free blocks.
    assert!(lease(&SHARED, 3, 8 * MIN_BLOCK, CAP, || Ok(100)).is_some());
    assert_eq!(counter("detile_stage.blocks_evicted"), evicted0 + 8);

    let threads: Vec<_> = (0..8u64)
        .map(|t| {
            std::thread::spawn(move || {
                let mut held = std::collections::VecDeque::new();
                for i in 0..5000u64 {
                    let class = ((i * 7 + t * 3) % 4) as usize;
                    held.extend(lease(&SHARED, class, MIN_BLOCK << class, CAP, || Ok(i)));
                    assert!(SHARED.lock().held <= CAP);
                    if held.len() > (i % 3) as usize {
                        held.pop_front();
                    }
                }
            })
        })
        .collect();
    threads.into_iter().for_each(|t| t.join().unwrap());
    // Everything is back: what is held is what lies free.
    let p = SHARED.lock();
    let free: u64 = p.free.iter().enumerate().map(|(c, v)| (MIN_BLOCK << c) * v.len() as u64).sum();
    assert_eq!(free, p.held);
    assert!(counter("detile_stage.held_peak_bytes") <= CAP);
}

struct Fake {
    imported: Vec<(u64, u64)>,
    physical: Vec<(u64, u64)>,
    tiled: Vec<(u64, u64)>,
    readable: (u64, u64),
    asked_readable: Cell<u32>,
}

fn hit(ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    ranges.iter().any(|&(a, b)| a < end && b > start)
}

impl Memory for Fake {
    fn imported(&self, start: u64, end: u64) -> bool {
        hit(&self.imported, start, end)
    }
    fn physical(&self, start: u64, end: u64) -> bool {
        hit(&self.physical, start, end)
    }
    fn tiled(&self, start: u64, len: u64) -> bool {
        hit(&self.tiled, start, start + len)
    }
    fn readable_end(&self, start: u64) -> Option<u64> {
        self.asked_readable.set(self.asked_readable.get() + 1);
        (self.readable.0..self.readable.1).contains(&start).then_some(self.readable.1)
    }
}

#[test]
fn only_private_readable_memory_nothing_covers_is_copied() {
    let memory = Fake {
        imported: vec![(0x30_0000, 0x31_0000)],
        physical: vec![(0x50_0000, 0x51_0000)],
        tiled: vec![(0x70_0000, 0x71_0000)],
        readable: (0x10_0000, 0x80_0000),
        asked_readable: Cell::new(0),
    };
    assert!(eligible(&memory, 0x10_0000, 0x1_0000));
    // Any byte shared with an import, a physical page or a tile refuses, however small the overlap.
    for start in [0x30_0000u64, 0x50_0000, 0x70_0000] {
        assert!(!eligible(&memory, start - 0x1000, 0x1001), "{start:#x}");
        assert!(!eligible(&memory, start + 0xffff, 0x10), "{start:#x}");
        assert!(eligible(&memory, start + 0x1_0000, 0x10), "{start:#x}");
        assert!(eligible(&memory, start - 0x1000, 0x1000), "{start:#x}");
    }
    // Past the readable end, unmapped, or wrapping.
    assert!(!eligible(&memory, 0x7f_f000, 0x1001));
    assert!(!eligible(&memory, 0x90_0000, 0x10));
    assert!(!eligible(&memory, u64::MAX - 4, 16));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "staged_bench.rs"]
mod bench;
