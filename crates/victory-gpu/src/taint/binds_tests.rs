use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::binds::{self, Binds};
use super::book::{Book, Bound};
use super::quick::Quick;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

const BOUNDS: [Bound; 4] = [Bound::Ready, Bound::Pending, Bound::Policy("ray tracing off"), Bound::Policy("binary shaders off")];

/// Random binds over lists that share shards and cells: the book answers for each list as a plain map of its last bind.
#[test]
fn the_book_answers_each_lists_last_bind() {
    let _serial = crate::test_serial::lock();
    let quick: &'static Quick = Box::leak(Box::new(Quick::new()));
    let shared: Arc<Binds> = Arc::default();
    let mut book = Book::default().with_binds(Arc::clone(&shared)).with_quick(quick);
    let hashes: Vec<Arc<str>> = (0..5).map(|i| format!("b1d5000000000{i:03}").into()).collect();
    let mut model: HashMap<usize, (Arc<str>, Bound, bool)> = HashMap::new();
    let mut rng = Rng(0xb1d5);
    for _ in 0..20_000 {
        let list = 0x10_0000 + rng.below(1500) as usize * 0x10;
        let hash = &hashes[rng.below(5) as usize];
        let (bound, adds) = (BOUNDS[rng.below(4) as usize], rng.below(2) == 0);
        shared.set(list, hash, bound, adds, Some(quick));
        model.insert(list, (Arc::clone(hash), bound, adds));
        assert_eq!(quick.is_ready(list), bound == Bound::Ready);
        assert_eq!(quick.is_dead(list), matches!(bound, Bound::Policy(_)));

        let other = 0x10_0000 + rng.below(1500) as usize * 0x10;
        let want = model.get(&other);
        assert_eq!(book.bound_name(other), want.map(|(h, ..)| victory_shaders::names::label(h)));
        assert_eq!(book.clears(other), want.is_none_or(|w| !w.2));
        assert_eq!(book.policy_skipped(other), want.is_some_and(|w| matches!(w.1, Bound::Policy(_))));
        let why = want.and_then(|w| match w.1 {
            Bound::Ready => None,
            Bound::Pending => Some(None),
            Bound::Policy(why) => Some(Some(why)),
        });
        assert_eq!(book.dropped(other).map(|d| d.1), why);
        assert_eq!(book.drop_facts(other).expect("an indexed book").map(|f| f.policy), why);
        if quick.is_ready(other) {
            assert_eq!(want.map(|w| w.1), Some(Bound::Ready));
        }
        if quick.is_dead(other) || quick.policy_of(other).is_some() {
            assert!(want.is_some_and(|w| matches!(w.1, Bound::Policy(_))));
        }
    }
}

/// Lists that share a cell of the summary share the lock its writers hold.
#[test]
fn colliding_lists_share_a_shard() {
    let mut shard_of_cell: HashMap<usize, usize> = HashMap::new();
    let mut shards = std::collections::HashSet::new();
    for i in 1..50_000usize {
        let (cell, shard) = (Quick::cell(i * 0x10), binds::shard_of(i * 0x10));
        assert_eq!(*shard_of_cell.entry(cell).or_insert(shard), shard);
        shards.insert(shard);
    }
    assert_eq!(shards.len(), 64);
}

/// Five recording threads, each with lists of its own (they collide in the summary across threads), bind without the book's lock
/// while their dispatches write policy facts under it: no thread is told another list's state.
#[test]
fn threads_that_bind_and_drop_at_once_see_their_own_lists() {
    let _serial = crate::test_serial::lock();
    let quick: &'static Quick = Box::leak(Box::new(Quick::new()));
    let shared: Arc<Binds> = Arc::default();
    let book = Arc::new(parking_lot::Mutex::new(Book::default().with_binds(Arc::clone(&shared)).with_quick(quick)));
    let threads: Vec<_> = (0..5usize)
        .map(|t| {
            let (book, shared) = (Arc::clone(&book), Arc::clone(&shared));
            std::thread::spawn(move || {
                let hash: Arc<str> = format!("b1d600000000000{t}").into();
                let mut rng = Rng(0x5eed + t as u64);
                for _ in 0..20_000 {
                    let list = 0x20_0000 + (rng.below(1000) as usize * 5 + t) * 0x10;
                    let bound = BOUNDS[rng.below(4) as usize];
                    shared.set(list, &hash, bound, false, Some(quick));
                    let policy = match bound {
                        Bound::Policy(why) => Some(why),
                        _ => None,
                    };
                    assert!(!quick.is_ready(list) || bound == Bound::Ready);
                    assert!(!quick.is_dead(list) || policy.is_some());
                    let facts = book.lock().drop_facts(list).expect("an indexed book");
                    assert_eq!(facts.is_some(), bound != Bound::Ready);
                    assert_eq!(facts.and_then(|f| f.policy), policy);
                    if let Some(p) = quick.policy_of(list) {
                        assert_eq!(Some(p.policy), policy);
                    }
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}

/// A bind is filed while another thread holds the book, and the book finds it; `VICTORY_TAINT_BIND_SHARDS=0` files the same.
#[test]
fn a_bind_does_not_wait_for_the_book() {
    let _serial = crate::test_serial::lock();
    let hash: Arc<str> = "b1d7000000000001".into();
    let list = 0xb1d7_0000usize;
    binds::SHARDED.force.store(1, Relaxed);
    let mut book = super::book_lock();
    let (tx, rx) = std::sync::mpsc::channel();
    let bind = {
        let hash = Arc::clone(&hash);
        std::thread::spawn(move || {
            binds::file(list, &hash, Bound::Pending, false);
            tx.send(()).unwrap();
        })
    };
    let filed = rx.recv_timeout(std::time::Duration::from_secs(20)).is_ok();
    let found = book.dropped_info(list).is_some();
    drop(book);
    bind.join().unwrap();
    assert!(filed && found, "filed {filed}, found {found}");

    binds::SHARDED.force.store(2, Relaxed);
    binds::file(list + 0x10, &hash, Bound::Pending, true);
    binds::SHARDED.force.store(0, Relaxed);
    let b = super::book_lock();
    assert_eq!(b.dropped(list), b.dropped(list + 0x10));
    assert!(b.clears(list) && !b.clears(list + 0x10));
}
