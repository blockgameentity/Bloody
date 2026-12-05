//! The placement rules of [`super::image_alloc`], on a CPU alone (`PLAN.md`
//! §10, P4).
//!
//! No device, no driver and no `vk::` type is in reach here: a block is a
//! number of bytes, a request is four integers plus a flag, and every rule
//! the allocator claims is one assertion. The seeded loop allocates and frees
//! thousands of ranges with a xorshift of our own (`rng` below) and checks the
//! three things that would corrupt a title's memory if they broke: an offset
//! that satisfies its alignment, no two live ranges sharing a byte, and the
//! pool's own sums.

use std::collections::BTreeMap;

use super::image_alloc::{
    Arena, BLOCK, CLASS, Config, DEDICATED_ABOVE, Placement, Pool, Request, align, size_class,
};

/// xorshift64*: a seeded generator small enough to read, so a failing seed is
/// reproducible from the test's own output.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A value in `0..n` (`0` for `n == 0`).
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
}

/// A request that shares a block.
fn request(size: u64, alignment: u64, memory_type: u32) -> Request {
    Request::new(size, alignment, memory_type)
}

/// A pool of blocks of 8 classes: small enough that a test can fill one.
fn small_pool() -> Pool {
    Pool::new(Config::with_block(8 * CLASS))
}

#[test]
fn an_exact_fit_uses_the_whole_block_and_the_next_request_opens_one() {
    let mut arena = Arena::new(4 * CLASS);
    assert_eq!(arena.allocate(4 * CLASS, CLASS), Some(0), "the whole of it");
    assert_eq!(arena.free_bytes(), 0);
    assert_eq!(arena.holes(), 0, "nothing is left over");
    assert_eq!(
        arena.allocate(1, 1),
        None,
        "a full block holds nothing more"
    );

    let mut pool = small_pool();
    let first = pool.allocate(&request(8 * CLASS, CLASS, 0));
    assert_eq!(first.size(), 8 * CLASS, "the class a block holds exactly");
    let report = pool.report();
    assert_eq!(report.blocks.len(), 1);
    assert_eq!(
        (report.bytes, report.used, report.free),
        (8 * CLASS, 8 * CLASS, 0)
    );
    assert_eq!((report.holes, report.fragmented_per_mille), (0, 0));
    let second = pool.allocate(&request(CLASS, 1, 0));
    assert_eq!(second.block(), Some(1), "no room, so a second block");
    assert_eq!(pool.report().bytes, 16 * CLASS);
}

#[test]
fn a_zero_size_request_is_one_byte_class_and_never_aliases() {
    assert_eq!(size_class(0, CLASS), CLASS);
    assert_eq!(size_class(0, 0), 1, "a class of zero is one byte");
    let mut arena = Arena::new(16);
    assert_eq!(arena.allocate(0, 0), Some(0));
    assert_eq!(
        arena.allocate(0, 0),
        Some(1),
        "one byte, not the same offset"
    );
    assert_eq!(arena.used(), 2, "each took a byte");
    assert_eq!(
        arena.allocate(1, u64::MAX),
        None,
        "an alignment of its own size fits nowhere"
    );

    let mut pool = small_pool();
    let a = pool.allocate(&request(0, 0, 0));
    let b = pool.allocate(&request(0, 0, 0));
    assert_eq!((a.size(), b.size()), (CLASS, CLASS));
    assert_ne!(a, b, "a zero-byte image is not another image's range");
    assert_eq!(pool.report().used, 2 * CLASS);
}

#[test]
fn an_image_above_the_dedicated_line_gets_its_own_block() {
    let mut pool = Pool::new(Config::default());
    // The line itself shares a block, one byte more does not.
    let at = pool.allocate(&request(DEDICATED_ABOVE, 1, 0));
    assert!(at.block().is_some(), "64 MiB still shares");
    let above = pool.allocate(&request(DEDICATED_ABOVE + 1, 1, 0));
    assert_eq!(
        above.block(),
        None,
        "one byte over the line owns its memory"
    );
    assert_eq!(above.size(), DEDICATED_ABOVE + 1);
    assert_eq!(above.memory_type(), 0);
    assert!(above.reservation().is_some(), "and it has an identity");
    assert_ne!(above.reservation(), at.block(), "and it is no block's");
    let huge = pool.allocate(&request(2 * BLOCK, 1, 0));
    assert_eq!(huge.block(), None, "a 512 MiB image owns its memory");
    let asked = pool.allocate(&request(CLASS, 1, 0).dedicated());
    assert_eq!(
        (asked.block(), asked.size()),
        (None, CLASS),
        "the caller asked"
    );
    let report = pool.report();
    assert_eq!(report.dedicated_count, 3);
    assert_eq!(
        report.dedicated_bytes,
        DEDICATED_ABOVE + 1 + 2 * BLOCK + CLASS
    );
    assert_eq!(report.blocks.len(), 1, "only the 64 MiB image shares");
    assert_eq!(report.bytes, BLOCK, "a block, not one allocation per image");
    assert!(pool.free(above), "an own allocation goes back too");
    assert_eq!(pool.report().dedicated_count, 2);
    assert!(!pool.free(above), "and a second free of it is refused");
}

#[test]
fn an_alignment_past_the_block_granularity_is_honoured() {
    assert_eq!(align(0, 0), Some(0), "no requirement is one byte");
    assert_eq!(align(5, 1), Some(5));
    assert_eq!(align(5, 4), Some(8), "and rounds up");
    assert_eq!(align(u64::MAX, 4), None, "no wrapping placement");
    // 3 classes is not a power of two, and larger than the class: the head it
    // leaves stays free and the next range lands on the next boundary.
    let mut arena = Arena::new(16 * CLASS);
    assert_eq!(arena.allocate(CLASS, 3 * CLASS), Some(0));
    assert_eq!(arena.allocate(CLASS, 3 * CLASS), Some(3 * CLASS));
    assert_eq!(arena.allocate(CLASS, 3 * CLASS), Some(6 * CLASS));
    assert_eq!(arena.holes(), 3, "each head stays a hole of its own");
    assert_eq!(arena.largest_free(), 9 * CLASS, "the tail is one hole");
    // A pool grows a block past its own size rather than refusing the first
    // request, so no alignment can make the allocator fail.
    let mut pool = small_pool();
    let wide = pool.allocate(&request(CLASS, 5 * CLASS, 0));
    assert_eq!(wide.block(), Some(0));
    assert_eq!(wide.size(), CLASS);
    assert_eq!(
        pool.report().bytes,
        8 * CLASS,
        "the block held its own size"
    );
    let second = pool.allocate(&request(CLASS, 5 * CLASS, 0));
    assert_eq!(
        second.block(),
        Some(0),
        "the next aligned hole, not a new block"
    );
    assert_eq!(pool.report().used, 2 * CLASS);
    assert_ne!(second, wide, "the same alignment, a different offset");
}

#[test]
fn thousands_of_seeded_allocs_and_frees_keep_every_range_separate() {
    let mut pool = Pool::new(Config::default());
    let mut rng = Rng::new(0x5EED_1234);
    // (block, offset) -> end, so an overlap is one neighbour query away.
    let mut live: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    let mut frees: Vec<Placement> = Vec::new();
    let mut checksum: u64 = 0;
    let mut allocated: u64 = 0;
    for step in 0..4000u64 {
        // A third of the steps give something back, once there is anything.
        if !frees.is_empty() && rng.below(3) == 0 {
            let at = rng.below(frees.len() as u64) as usize;
            let placement = frees.swap_remove(at);
            assert!(pool.free(placement), "step {step}: a live range frees");
            allocated -= placement.size();
            if let Placement::Shared {
                block,
                offset,
                size,
                ..
            } = placement
            {
                assert_eq!(live.remove(&(block, offset)), Some(offset + size));
            }
            continue;
        }
        let classes = 1 + rng.below(8);
        let alignment = 1u64 << rng.below(17); // 1 .. 64 KiB
        let size = rng.below(classes * CLASS) + 1;
        let memory_type = rng.below(3) as u32;
        let request = request(size, alignment, memory_type);
        let placement = pool.allocate(&request);
        checksum = checksum
            .wrapping_mul(31)
            .wrapping_add(placement.size())
            .wrapping_add(placement.memory_type() as u64);
        match placement {
            Placement::Dedicated { .. } => {
                unreachable!("no request above is over the dedicated line")
            }
            Placement::Shared {
                block,
                offset,
                size,
                ..
            } => {
                assert_eq!(
                    offset % alignment.max(1),
                    0,
                    "step {step}: offset {offset} is not {alignment} aligned"
                );
                assert_eq!(size, request.class(Config::default()));
                let end = offset + size;
                if let Some((&(before_block, _), &before_end)) =
                    live.range(..(block, offset)).next_back()
                {
                    assert!(
                        before_block != block || before_end <= offset,
                        "step {step}: overlaps the range before"
                    );
                }
                if let Some((&(after_block, after), _)) = live.range((block, offset)..).next() {
                    assert!(
                        after_block != block || end <= after,
                        "step {step}: overlaps the range after"
                    );
                }
                assert_eq!(
                    live.insert((block, offset), end),
                    None,
                    "step {step}: aliased"
                );
            }
        }
        allocated += placement.size();
        frees.push(placement);
    }
    // The pool's own sums are the ones a leak would move.
    let report = pool.report();
    assert_eq!(report.used, allocated, "every live byte is accounted for");
    assert_eq!(report.bytes - report.used, report.free);
    assert_eq!(
        report.holes,
        report.blocks.iter().map(|block| block.holes).sum::<usize>()
    );
    assert!(
        report.fragmented_per_mille <= 1000,
        "a per-mille, not a ratio"
    );
    assert_eq!(report.dedicated_count, 0, "nothing here is dedicated");
    assert!(checksum != 0, "the run produced placements");
    // The same seed places the same bytes: the report is deterministic.
    let mut again = Pool::new(Config::default());
    let mut rng = Rng::new(0x5EED_1234);
    let mut replay: u64 = 0;
    let mut held: Vec<Placement> = Vec::new();
    for _ in 0..4000u64 {
        if !held.is_empty() && rng.below(3) == 0 {
            let at = rng.below(held.len() as u64) as usize;
            again.free(held.swap_remove(at));
            continue;
        }
        let classes = 1 + rng.below(8);
        let alignment = 1u64 << rng.below(17);
        let size = rng.below(classes * CLASS) + 1;
        let memory_type = rng.below(3) as u32;
        let placement = again.allocate(&request(size, alignment, memory_type));
        replay = replay
            .wrapping_mul(31)
            .wrapping_add(placement.size())
            .wrapping_add(placement.memory_type() as u64);
        held.push(placement);
    }
    assert_eq!(
        replay, checksum,
        "the checksum is the seed's, not the run's"
    );
    for placement in held {
        assert!(again.free(placement));
    }
    let empty = again.report();
    assert_eq!(
        (empty.blocks.len(), empty.bytes, empty.free),
        (0, 0, 0),
        "every block went back when its last range did"
    );
    assert_eq!(empty.dedicated_count, 0);
    assert_eq!(empty.fragmented_per_mille, 0);
}

#[test]
fn a_free_alternating_block_is_reused_and_fragmentation_is_bounded() {
    // 32 one-class images in an 8 class block: a second block is opened only
    // when the first one really has no hole, and the holes that frees leave
    // are reused rather than grown over.
    let mut pool = small_pool();
    let mut held = Vec::new();
    for _ in 0..8 {
        held.push(pool.allocate(&request(CLASS, CLASS, 0)));
    }
    let full = pool.report();
    assert_eq!((full.blocks.len(), full.free, full.holes), (1, 0, 0));
    let ninth = pool.allocate(&request(CLASS, CLASS, 0));
    assert_eq!(ninth.block(), Some(1), "a full block is not a fit");
    assert!(pool.free(ninth));
    assert_eq!(
        pool.report().blocks.len(),
        1,
        "an empty block goes back at once"
    );
    // Every other one freed: four one-class holes, and the free bytes are all
    // of them, so best fit reuses them before another block is opened.
    for placement in held.iter().skip(1).step_by(2) {
        assert!(pool.free(*placement));
    }
    assert!(
        !pool.free(held[1]),
        "a second free of a live range is refused"
    );
    let report = pool.report();
    assert_eq!(
        (report.blocks.len(), report.holes, report.largest_free),
        (1, 4, CLASS)
    );
    assert_eq!(report.free, 4 * CLASS);
    assert_eq!(
        report.fragmented_per_mille, 750,
        "four holes of one class: three of the four free classes are not one range"
    );
    let mut again = Vec::new();
    for _ in 0..4 {
        again.push(pool.allocate(&request(CLASS, 1, 0)));
    }
    let reused = pool.report();
    assert_eq!(
        reused.blocks.len(),
        1,
        "the holes were reused, not grown over"
    );
    assert_eq!(reused.free, 0);
    assert_eq!(reused.holes, 0);
    for (index, placement) in held.into_iter().enumerate() {
        // The odd ones went back above.
        if index % 2 == 1 {
            continue;
        }
        assert!(pool.free(placement), "range {index}");
    }
    for placement in again {
        assert!(pool.free(placement));
    }
    assert_eq!(pool.report().bytes, 0);
}

#[test]
fn a_configuration_that_would_divide_by_zero_is_normalised() {
    let pool = Pool::new(Config {
        block: 0,
        class: 0,
        dedicated_above: 0,
    });
    assert_eq!(pool.config().class, 1, "a class of zero is one byte");
    assert_eq!(pool.config().block, 1, "and a block at least a class");
    let mut pool = pool;
    // Nothing shares: every request is above a dedicated line of zero.
    let placement = pool.allocate(&request(1, 1, 0));
    assert_eq!(placement.block(), None);
    assert_eq!(pool.report().bytes, 0);
    let mut sharing = Pool::new(Config::with_block(0));
    let small = sharing.allocate(&request(CLASS, CLASS, 0));
    assert_eq!(
        small.block(),
        Some(0),
        "a block of zero still holds one class"
    );
    assert_eq!(sharing.report().bytes, CLASS);
}
