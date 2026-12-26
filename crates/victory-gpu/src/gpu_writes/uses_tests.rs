use super::*;

const HEAP: (u64, u64) = (0xf470_0000, 0xf6d0_0000);
const POOL: (u64, u64) = (0xf520_0000, 182_452_224);
const TABLE: u64 = 0xf534_0000;

const GFX: QueueLane = QueueLane::Graphics;
const COMPUTE: QueueLane = QueueLane::Compute;

fn set(of: &[(u64, u64, How)]) -> Set {
    let mut s = Set::default();
    of.iter().for_each(|w| s.add(w.0, w.1, w.2));
    s
}

/// A root table in readable memory (what it holds is `ranges`' to say).
fn slots() -> Vec<[u64; 4]> {
    vec![[0; 4]; 64]
}

fn gathered(p: &Program, roots: &[(u32, u64)], range: (u64, u64), how: How) -> Vec<(u64, u64, How)> {
    let mut out = Vec::new();
    gather(p, roots, HEAP, |_| SmallVec::from_slice(&[range]), |_| how, |w, _| out.push(w));
    out
}

#[test]
fn a_view_counts_when_a_program_writes_through_it() {
    let mem = slots();
    let roots = [(0, mem.as_ptr() as u64)];
    let named = Program { tables: vec![(0, 34)], ..Program::default() };
    assert_eq!(gathered(&named, &roots, POOL, How::Dwords), [(POOL.0, POOL.1, How::Dwords)]);
    // The view lies in the table, and the program names no unordered view: nothing is written.
    assert!(gathered(&Program::default(), &roots, POOL, How::Any).is_empty());
    // It names one through a root that is not set, or one that misses the heap.
    assert!(gathered(&named, &[(1, roots[0].1)], POOL, How::Any).is_empty());
    assert!(gathered(&named, &roots, (0x1_0000_0000, 1 << 24), How::Any).is_empty());
    // Named and never stored to: gathered for the census, and left out of the set.
    let never = gathered(&named, &roots, POOL, How::Never);
    assert_eq!(set(&never), Set::default());
}

#[test]
fn a_program_that_may_write_anywhere_takes_the_whole_heap() {
    assert_eq!(gathered(&Program::open(), &[], POOL, How::Never), [(HEAP.0, HEAP.1 - HEAP.0, How::Any)]);
    let root = Program { roots: vec![3], ..Program::default() };
    assert_eq!(gathered(&root, &[(3, TABLE)], POOL, How::Never), [(TABLE, HEAP.1 - TABLE, How::Any)], "an address has no end");
    assert!(gathered(&root, &[(3, HEAP.1)], POOL, How::Never).is_empty());
}

#[test]
fn a_set_keeps_the_widest_and_the_worst() {
    let mut s = set(&[(100, 50, How::Dwords), (100, 50, How::Dwords), (110, 10, How::Dwords), (0, 0, How::Any), (5, 5, How::Never)]);
    assert_eq!(s.0.len(), 1);
    s.join(&set(&[(110, 10, How::Any)]));
    assert_eq!(s.0.len(), 2, "a worse write inside stays apart");
    s.join(&set(&[(90, 100, How::Any)]));
    assert_eq!(s.0[..], [Write { start: 90, end: 190, how: How::Any }]);
    for i in 0..MOST as u64 + 10 {
        s.add(1000 + i * 100, 10, How::Dwords);
    }
    assert!(s.0.len() <= MOST);
    for i in 0..MOST as u64 + 10 {
        let at = 1000 + i * 100;
        assert!(s.0.iter().any(|w| w.start <= at && w.end >= at + 10), "write {i} is covered");
    }
}

fn running(lane: QueueLane, value: u64, frame: u64, w: (u64, u64, How)) -> Running {
    Running { lane, value, frame, set: set(&[w]) }
}

#[test]
fn a_running_writer_counts_until_its_own_lane_is_past_it() {
    let w = (TABLE, 64, How::Any);
    let mut r = vec![running(GFX, 7, 10, w), running(COMPUTE, 3, 10, (TABLE + 128, 64, How::Any))];
    let own = Set::default();
    // Lanes that say nothing keep all.
    let now = Window::of(&own, &mut r, |_| None, false);
    assert_eq!((now.hit(TABLE, 32, None), now.hit(TABLE + 128, 32, None), now.hit(TABLE + 64, 64, None)), (Hit::Any, Hit::Any, Hit::No));
    // Compute at 9 says nothing of graphics 7.
    let now = Window::of(&own, &mut r, |l| Some(if l == COMPUTE { 9 } else { 6 }), false);
    assert_eq!((now.hit(TABLE, 32, None), now.hit(TABLE + 128, 32, None)), (Hit::Any, Hit::No));
    assert_eq!(r.len(), 1, "the finished one is dropped");
    let now = Window::of(&own, &mut r, |_| Some(7), false);
    assert_eq!(now.hit(TABLE, 32, None), Hit::No);
    assert!(r.is_empty());
}

#[test]
fn a_later_fill_outdates_a_running_writer_and_never_the_submission_itself() {
    let pool = (POOL.0, POOL.1, How::Any);
    let mut r = vec![running(GFX, 7, 10, pool), running(GFX, 8, 12, pool)];
    let now = Window::of(&Set::default(), &mut r, |_| Some(0), false);
    assert_eq!(now.hit(TABLE, 64, Some(13)), Hit::No);
    assert_eq!(now.hit(TABLE, 64, Some(12)), Hit::Any, "the same frame: the order is not known");
    assert_eq!(now.hit(TABLE, 64, None), Hit::Any, "constants have no fill");
    let now = Window::of(&set(&[pool]), &mut r, |_| Some(0), false);
    assert_eq!(now.hit(TABLE, 64, Some(99)), Hit::Any);
}

#[test]
fn single_dwords_spare_tables_and_only_with_the_switch() {
    let own = [(POOL.0, POOL.1, How::Dwords)];
    assert_eq!(window(&own, false).hit(TABLE, 64, Some(5)), Hit::Any);
    assert_eq!(window(&own, true).hit(TABLE, 64, Some(5)), Hit::Dwords);
    assert_eq!(window(&own, true).hit(TABLE, 64, None), Hit::Any, "constants");
    let both = [own[0], (TABLE + 32, 16, How::Any)];
    assert_eq!(window(&both, true).hit(TABLE, 64, Some(5)), Hit::Any, "the worst of all writers");
}

#[test]
fn a_list_hands_its_writes_to_the_submission_and_loses_them_at_its_reset() {
    let (a, b) = (0x7001_0000usize, 0x7002_0000usize);
    let put = |l, w: (u64, u64)| with_list(l, |l| l.set.add(w.0, w.1, How::Any));
    put(a, (TABLE, 32));
    put(b, (TABLE + 64, 32));
    let of = |lists: &[usize]| {
        let mut out = Set::default();
        lists.iter().for_each(|&l| with_list(l, |l| out.join(&l.set)));
        out
    };
    assert_eq!(of(&[a, b]).0.len(), 2);
    assert_eq!(of(&[a]).0.len(), 1, "read, not taken: a list may be submitted twice");
    with_list(a, |l| *l = List::default());
    assert_eq!(of(&[a, b]), set(&[(TABLE + 64, 32, How::Any)]));
}

#[test]
fn a_list_that_told_no_program_may_write_anywhere() {
    let list = 0x7003_0000usize;
    work_with(list, true, HEAP);
    assert_eq!(with_list(list, |l| l.set.clone()), set(&[(HEAP.0, HEAP.1 - HEAP.0, How::Any)]));
}
