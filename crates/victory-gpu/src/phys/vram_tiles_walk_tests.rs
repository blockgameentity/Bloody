use std::collections::BTreeMap;
use std::time::Instant;

use super::*;

const P: u64 = GRANULE;
const BASE: u64 = 1 << 36;

/// The books of a test: `start -> (end, serves)`; `serves` = a memfd run the walk can promote.
struct Books(parking_lot::RwLock<BTreeMap<u64, (u64, bool)>>);

fn books(map: BTreeMap<u64, (u64, bool)>) -> Books {
    Books(parking_lot::RwLock::new(map))
}

impl Books {
    fn run_at(&self, at: u64) -> Option<(u64, bool)> {
        let map = self.0.read();
        let (_, &(end, serves)) = map.range(..=at).next_back()?;
        (at < end).then_some((end, serves))
    }

    fn next(&self, at: u64) -> NextRun {
        self.0.read().range(at + 1..).next().map_or(NextRun::Never, |(&s, _)| NextRun::At(s))
    }
}

/// What `ensure_span` does per granule: `Some(run_end)` for a serving run (the walk would promote
/// it and move to its end), else a hole or a run it cannot serve.
fn walk(books: &Books, start: u64, end_page: u64, jump: bool, asks: &mut u64) -> Vec<u64> {
    let mut visited = Vec::new();
    let mut at = start & !(P - 1);
    while at < end_page {
        *asks += 1;
        match books.run_at(at) {
            Some((end, true)) if end >= at + P => {
                visited.push(at);
                at = (end & !(P - 1)).max(at + P);
            }
            other => {
                at = if jump {
                    resume(at, other.map(|(end, _)| end), || books.next(at), end_page)
                } else {
                    at + P
                };
            }
        }
    }
    visited
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

fn random_books(rng: &mut XorShift, runs: u64, span_granules: u64) -> Books {
    let mut map = BTreeMap::new();
    let mut at = BASE;
    for _ in 0..runs {
        at += (1 + rng.next(span_granules)) * P + rng.next(4) * 4096;
        let len = (1 + rng.next(8)) * P - rng.next(3) * 4096;
        map.insert(at, (at + len, rng.next(4) != 0));
        at += len;
    }
    books(map)
}

/// Crossing holes in one jump visits exactly the runs the granule-by-granule walk visits, over
/// random books with unaligned run starts, runs shorter than a granule and runs it cannot serve.
#[test]
fn jumping_visits_the_same_runs_as_stepping() {
    let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
    for round in 0..300 {
        let (runs, spread) = (1 + rng.next(60), 1 + rng.next(400));
        let books = random_books(&mut rng, runs, spread);
        let start = BASE + rng.next(64) * P;
        let end = start + (1 + rng.next(2000)) * P;
        let (mut old_asks, mut new_asks) = (0, 0);
        let stepped = walk(&books, start, end, false, &mut old_asks);
        let jumped = walk(&books, start, end, true, &mut new_asks);
        assert_eq!(jumped, stepped, "round {round}");
        assert!(new_asks <= old_asks, "round {round}: {new_asks} > {old_asks}");
    }
}

#[test]
fn a_hole_with_no_run_after_it_ends_the_walk() {
    let books = books(BTreeMap::from([(BASE, (BASE + 2 * P, true))]));
    let mut asks = 0;
    let end = BASE + 8192 * P;
    assert_eq!(walk(&books, BASE, end, true, &mut asks), [BASE]);
    // The run, then one ask that finds nothing after it.
    assert_eq!(asks, 2);
}

#[test]
fn an_unknown_next_run_steps_one_granule() {
    assert_eq!(resume(BASE, None, || NextRun::Unknown, BASE + 10 * P), BASE + P);
    assert_eq!(resume(BASE, None, || NextRun::At(BASE + 5 * P + 4096), BASE + 10 * P), BASE + 5 * P);
    assert_eq!(resume(BASE, Some(BASE + 3 * P - 1), || unreachable!(), BASE + 10 * P), BASE + 3 * P);
    // Never less than one granule on, even when the next run starts inside this one.
    assert_eq!(resume(BASE, None, || NextRun::At(BASE + 100), BASE + 10 * P), BASE + P);
}

/// A view of 512 MiB (the `MAX_ENSURE_SPAN` of one request) over an arena that holds a few runs:
/// the books asks and the time of one walk, stepping against jumping. Run with
/// `cargo nextest run --release --no-capture -p victory-gpu hole_walk_cost -- --ignored`.
#[test]
#[ignore = "timing"]
fn hole_walk_cost() {
    let mut rng = XorShift(7);
    // 20k runs: the size of the title's books at a world load.
    let books = random_books(&mut rng, 20_000, 3000);
    for (name, jump) in [("granule steps", false), ("jumps", true)] {
        let began = Instant::now();
        let (mut asks, mut visited) = (0u64, 0usize);
        let walks = 200u64;
        for i in 0..walks {
            let start = BASE + (i * 64 + 3) * P;
            visited += walk(&books, start, start + (512 << 20), jump, &mut asks).len();
        }
        let each = began.elapsed() / walks as u32;
        eprintln!("{name}: {each:?} per 512 MiB walk, {} asks per walk, {visited} runs visited", asks / walks);
    }
}
