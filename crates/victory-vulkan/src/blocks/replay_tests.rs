//! What block size and placement order cost over a run's worth of images, without a device: the real
//! [`Pool`], driven by a made-up make/free sequence with the counts of w323 (2026-12-26): ~120k images
//! made and ~51k live at the end, 5.0 GiB used after the load and 5.7 at the end, sweeps of the
//! read-only cap that free the *largest* cold textures 256-1024 at a time, and small ones coming and
//! going. The sizes and the order are a model; the totals are the run's.

use std::collections::BTreeMap;

use ash::vk;

use super::policy::{Order, Policy};
use super::*;

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }

    /// A texture with its mip chain: BC1/BC7 of 128 to 4096 texels, most of them one size class.
    fn size(&mut self) -> u64 {
        match self.below(10_000) {
            0..=7_899 => 40 * KIB,
            7_900..=8_699 => 86 * KIB,
            8_700..=9_199 => 171 * KIB,
            9_200..=9_699 => 342 * KIB,
            9_700..=9_849 => 683 * KIB,
            9_850..=9_959 => 1366 * KIB,
            9_960..=9_984 => 2731 * KIB,
            9_985..=9_996 => 5462 * KIB,
            9_997..=9_998 => 10_923 * KIB,
            _ => 21_846 * KIB,
        }
    }
}

#[derive(Clone, Copy)]
enum Op {
    Make(u64, u64),
    Free(u64),
}

/// The run: the load, then streaming with four sweeps. Independent of the policy, so every policy sees
/// the same images in the same order.
fn sequence(seed: u64) -> (Vec<Op>, usize) {
    let mut rng = Rng(seed);
    let mut ops = Vec::new();
    let mut live: BTreeMap<u64, u64> = BTreeMap::new();
    let mut id = 0;
    let mut make = |rng: &mut Rng, live: &mut BTreeMap<u64, u64>, ops: &mut Vec<Op>| {
        let size = rng.size();
        live.insert(id, size);
        ops.push(Op::Make(id, size));
        id += 1;
    };
    for _ in 0..44_000 {
        make(&mut rng, &mut live, &mut ops);
    }
    let loaded = ops.len();
    for round in 0..76u64 {
        for _ in 0..1000 {
            make(&mut rng, &mut live, &mut ops);
        }
        // Half of the leavers were made together (a place left behind), half are any image.
        let ids: Vec<u64> = live.keys().copied().collect();
        let from = rng.below(ids.len() as u64 - 600) as usize;
        let mut gone: Vec<u64> = ids[from..from + 430].to_vec();
        gone.extend((0..430).map(|_| ids[rng.below(ids.len() as u64) as usize]));
        if round % 19 == 9 {
            // A sweep: of the cold ones (here every third image) the largest first.
            let mut cold: Vec<(u64, u64)> =
                live.iter().filter(|(id, _)| *id % 3 == round % 3).map(|(id, size)| (*size, *id)).collect();
            cold.sort_unstable_by(|a, b| b.cmp(a));
            gone.extend(cold.iter().take(570).map(|(_, id)| *id));
        }
        for id in gone {
            if live.remove(&id).is_some() {
                ops.push(Op::Free(id));
            }
        }
    }
    (ops, loaded)
}

#[derive(Debug)]
struct Cost {
    made: u64,
    most_blocks: usize,
    /// Free bytes inside blocks after the load: the mean, the most and at the end.
    dead_mean: u64,
    dead_max: u64,
    dead_end: u64,
    used_end: u64,
}

fn replay(ops: &[Op], loaded: usize, policy: Policy) -> Cost {
    let mut pool = Pool::default();
    let mut at: BTreeMap<u64, Placed> = BTreeMap::new();
    let (mut reserved, mut used) = (0u64, 0u64);
    let (mut sum, mut samples, mut dead_max, mut most_blocks) = (0u64, 0u64, 0, 0);
    for (n, op) in ops.iter().enumerate() {
        match *op {
            Op::Make(id, size) => {
                let request = Request {
                    size,
                    alignment: CLASS,
                    granularity: 1024,
                    kind: Kind::Optimal,
                    prefers_dedicated: false,
                    dedicated_allocation: false,
                };
                let want = size_class(size, CLASS);
                let found = try_place_existing(&mut pool, 0, want, &request, policy.order);
                let placed = found.unwrap_or_else(|| {
                    let size = policy.block_size(pool.reserved(0), want);
                    let key = pool.insert(0, Block::new(vk::DeviceMemory::null(), size));
                    reserved += size;
                    place_in(&mut pool, key, want, &request).expect("a new block holds its first image")
                });
                used += want;
                at.insert(id, placed);
            }
            Op::Free(id) => {
                let placed = at.remove(&id).expect("live");
                used -= placed.size;
                if let Some(block) = pool.give_back(&placed).expect("a live range") {
                    reserved -= block.size;
                }
            }
        }
        if n >= loaded {
            let dead = reserved - used;
            sum += dead;
            samples += 1;
            dead_max = dead_max.max(dead);
        }
        most_blocks = most_blocks.max(pool.blocks.len());
    }
    assert_eq!(reserved, pool.bytes());
    Cost {
        made: pool.next_id,
        most_blocks,
        dead_mean: sum / samples,
        dead_max,
        dead_end: reserved - used,
        used_end: used,
    }
}

fn with(small: u64, after: u64, order: Order) -> Policy {
    Policy { small: small * MIB, after: after * MIB, order }
}

/// `--no-capture` prints the table the default was chosen from.
#[test]
fn the_default_holds_less_dead_space_for_at_most_twice_the_allocations() {
    for seed in [0x9e37_79b9_7f4a_7c15u64, 0x2545_f491_4f6c_dd1d] {
        let (ops, loaded) = sequence(seed);
        let run = |name: &str, policy: Policy| {
            let c = replay(&ops, loaded, policy);
            println!(
                "{name:<24} made {:3} most {:3} | dead MiB mean {:4} max {:4} end {:4} | used {} MiB",
                c.made, c.most_blocks, c.dead_mean / MIB, c.dead_max / MIB, c.dead_end / MIB, c.used_end / MIB
            );
            c
        };
        let old = run("256 tightest (old)", Policy::OLD);
        run("256 oldest", with(256, 0, Order::Oldest));
        for (small, after) in [(128, 4096), (64, 4096), (64, 3072), (64, 2048)] {
            run(&format!("{small} after {after} tightest"), with(small, after, Order::Tightest));
            run(&format!("{small} after {after} oldest"), with(small, after, Order::Oldest));
        }
        let new = run("default", Policy::DEFAULT);
        assert!(new.made <= 2 * old.made && new.most_blocks <= 2 * old.most_blocks, "{new:?} against {old:?}");
        assert!(new.dead_mean < old.dead_mean && new.dead_max < old.dead_max, "{new:?} against {old:?}");
        assert!(new.dead_end <= old.dead_end, "{new:?} against {old:?}");
    }
}

#[test]
fn the_switches_are_read_and_a_small_block_still_holds_the_largest_shared_image() {
    let parse = Policy::parse;
    assert_eq!(parse(None, None, None), Policy::DEFAULT);
    assert_eq!(parse(Some("0"), None, None).block_size(u64::MAX, CLASS), BLOCK);
    assert_eq!(parse(Some("16"), None, None).small, DEDICATED_ABOVE, "never under one 64 MiB image");
    assert_eq!(parse(Some("4096"), None, None).small, BLOCK);
    assert_eq!(parse(Some("x"), Some("x"), Some("x")), Policy::DEFAULT);
    let p = parse(Some("128"), Some("1024"), Some("oldest"));
    assert_eq!(p, with(128, 1024, Order::Oldest));
    assert_eq!(p.block_size(1024 * MIB - 1, CLASS), BLOCK);
    assert_eq!(p.block_size(1024 * MIB, CLASS), 128 * MIB);
    assert_eq!(p.block_size(1024 * MIB, BLOCK), BLOCK, "a request larger than the block");
}
