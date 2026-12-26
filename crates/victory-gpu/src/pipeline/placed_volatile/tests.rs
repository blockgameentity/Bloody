use super::*;

/// Runs `f` under the ordered (`true`) or the old rules on this thread.
fn with_rules<R>(on: bool, f: impl FnOnce() -> R) -> R {
    TEST_ORDERED.with(|t| t.set(Some(on)));
    let r = f();
    TEST_ORDERED.with(|t| t.set(None));
    r
}

#[test]
fn the_same_bytes_hash_alike_and_a_rewrite_does_not() {
    let a = vec![0u8; 4096];
    let mut b = a.clone();
    assert_eq!(hash(&a), hash(&b));
    b[4000] = 1;
    assert_ne!(hash(&a), hash(&b));
}

/// What one simulated thread does next.
#[derive(Clone, Copy, Debug)]
enum Step {
    Idle,
    /// `before` ran. `remake`: writes the image even if there is one.
    Took { seen: Option<u64>, hash: u64, frame: u64, remake: bool },
    /// The upload read `bytes` of title memory.
    Read { seen: Option<u64>, hash: u64, frame: u64, bytes: u64 },
    /// The image holds them.
    Wrote { seen: Option<u64>, hash: u64, frame: u64 },
    Due(Due),
    Hashed(Due, u64),
    Retiring(Option<u64>),
    Forgot,
}

const A: u64 = 0x5000_0000;

/// One texture, its image, and threads whose steps interleave as the test says. A memory state
/// is a number that only grows and is its own hash.
struct Sim {
    ordered: bool,
    book: Book,
    memory: u64,
    frame: u64,
    image: Option<u64>,
    threads: [Step; 3],
    remakes: u32,
}

impl Sim {
    fn new(ordered: bool) -> Sim {
        Sim { ordered, book: Book::new(), memory: 1, frame: 1, image: None, threads: [Step::Idle; 3], remakes: 0 }
    }

    fn take(&mut self, remake: bool) -> Step {
        self.remakes += u32::from(remake);
        Step::Took { seen: self.book.get(A).map(|r| r.id), hash: self.memory, frame: self.frame, remake }
    }

    fn commit(&mut self, seen: Option<u64>, hash: u64, frame: u64, uploaded: bool) {
        // The old order hashed here, not before the upload.
        let (hash, frame) = if self.ordered { (hash, frame) } else { (self.memory, self.frame) };
        self.book.commit(self.ordered, A, seen, hash, frame, uploaded, None);
    }

    /// A bind of the texture: `status`, or a make when there is no image.
    fn bind(&mut self) -> Step {
        if self.image.is_none() {
            return self.take(false);
        }
        match self.book.status(A, self.frame) {
            Status::Same => Step::Idle,
            Status::Dirty => self.take(true),
            Status::Due(due) if self.ordered || self.book.claim(A, self.frame) => Step::Due(due),
            Status::Due(_) => Step::Idle,
        }
    }

    fn retire(&self) -> Step {
        Step::Retiring(self.book.get(A).map(|r| r.id))
    }

    fn step(&mut self, i: usize) {
        self.threads[i] = match self.threads[i] {
            Step::Idle => Step::Idle,
            Step::Took { seen, hash, frame, remake } => {
                if !remake && self.image.is_some() {
                    self.commit(seen, hash, frame, false);
                    Step::Idle
                } else {
                    Step::Read { seen, hash, frame, bytes: self.memory }
                }
            }
            Step::Read { seen, hash, frame, bytes } => {
                self.image = Some(bytes);
                Step::Wrote { seen, hash, frame }
            }
            Step::Wrote { seen, hash, frame } => {
                self.commit(seen, hash, frame, true);
                Step::Idle
            }
            Step::Due(due) => Step::Hashed(due, self.memory),
            Step::Hashed(due, now) => match self.book.publish(self.ordered, A, due, now) {
                Outcome::Same => Step::Idle,
                Outcome::Rewritten | Outcome::Known => self.take(true),
            },
            Step::Retiring(seen) => {
                self.book.forget(self.ordered, A, seen);
                Step::Forgot
            }
            Step::Forgot => {
                self.image = None;
                Step::Idle
            }
        };
    }

    fn drain(&mut self) {
        for i in 0..self.threads.len() {
            for _ in 0..32 {
                self.step(i);
            }
            assert!(matches!(self.threads[i], Step::Idle), "thread {i} never ends: {:?}", self.threads[i]);
        }
    }

    /// Every thread ends, a frame passes and the texture is bound once: whether its image still
    /// does not show its memory.
    fn ends_stale(&mut self) -> bool {
        self.drain();
        self.frame += 1;
        self.threads[0] = self.bind();
        self.drain();
        self.image.is_some_and(|shown| shown != self.memory)
    }
}

/// Fault 1: the CPU rewrites the memory after the upload read it and before the image is noted.
#[test]
fn a_rewrite_during_the_upload_is_seen_at_the_next_check() {
    let run = |ordered| {
        let mut s = Sim::new(ordered);
        s.threads[0] = s.bind();
        s.step(0);
        assert!(matches!(s.threads[0], Step::Read { bytes: 1, .. }));
        s.memory = 2;
        s.ends_stale()
    };
    assert!(run(false), "the old order keeps the stale image");
    assert!(!run(true));
}

/// Fault 1, a second way: a new view of an existing image is not a new image.
#[test]
fn a_reused_image_keeps_the_hash_it_was_uploaded_with() {
    let run = |ordered| {
        let mut s = Sim::new(ordered);
        s.threads[0] = s.bind();
        s.drain();
        s.memory = 2;
        s.threads[1] = s.take(false);
        s.ends_stale()
    };
    assert!(run(false), "the old order notes the new bytes against the old image");
    assert!(!run(true));
}

#[test]
fn the_ordered_rules_are_the_default() {
    assert!(ordered_from(None));
    assert!(ordered_from(Some("1")));
    assert!(!ordered_from(Some("0")));
}

/// Fault 1 on real memory: the upload (here nothing) read the old bytes, then the title rewrites
/// them, then the image is noted.
#[test]
fn a_rewrite_between_the_upload_and_the_note_is_found_in_real_memory() {
    let _serial = crate::test_serial::lock();
    let desc = ResourceDesc::sampled(71, 256, 256);
    let size = crate::resource::texture_layout(&desc).expect("BC1 layout").size as usize;
    // `None`: no override, what a run without the switch gets.
    for rules in [Some(false), None] {
        TEST_ORDERED.with(|t| t.set(rules));
        let mut memory = vec![0u8; size];
        let addr = memory.as_mut_ptr() as u64;
        let before = before(addr, &desc);
        // SAFETY: `memory` lives to the end of this pass and nothing else borrows it.
        unsafe { std::ptr::write_volatile((addr as *mut u8).add(100), 1) };
        made(addr, &desc, &before, true);
        crate::frame::test_advance();
        let Status::Due(due) = status(addr, &desc) else { panic!("a new frame asks for a check") };
        compare(addr, &desc, due);
        assert_eq!(status(addr, &desc) == Status::Dirty, rules.is_none());
        forget(addr, seen(addr));
        drop(memory);
    }
    TEST_ORDERED.with(|t| t.set(None));
}

/// Fault 4: a second address is handed an image filled before the CPU rewrote the shared pages.
#[test]
fn an_image_reused_from_another_address_is_held_to_its_own_bytes() {
    let run = |ordered, record: Option<u64>, shown| {
        let mut b = Book::new();
        if let Some(h) = record {
            b.commit(ordered, A, None, h, 1, true, None);
        }
        let seen = b.get(A).map(|r| r.id);
        // The memory hashes to 2 now.
        b.commit(ordered, A, seen, 2, 1, false, shown);
        b.status(A, 1)
    };
    assert_eq!(run(false, None, Some(1)), Status::Same, "the old order takes it for the new bytes");
    assert_eq!(run(true, None, Some(1)), Status::Dirty);
    // A record left by an image that was evicted says nothing about this one.
    assert_eq!(run(true, Some(2), Some(1)), Status::Dirty);
    // Current, or nothing known: no remake.
    assert_eq!(run(true, None, Some(2)), Status::Same);
    assert_eq!(run(true, None, None), Status::Same);
}

/// Two uploads of different bytes at once: which one the image ends up with is not known.
#[test]
fn two_uploads_of_different_bytes_leave_the_record_dirty() {
    let mut s = Sim::new(true);
    s.threads[0] = s.bind();
    s.step(0);
    s.memory = 2;
    s.threads[1] = s.bind();
    s.step(1);
    // Thread 1's newer bytes go in first and thread 0's older ones over them; 0 is noted first.
    s.step(1);
    s.step(0);
    s.step(0);
    s.step(1);
    assert_eq!(s.image, Some(1));
    assert_eq!(s.book.status(A, s.frame), Status::Dirty);
    assert!(!s.ends_stale());
}

/// Fault 2: the texture is made again between the removal of its slots and `forget`.
#[test]
fn forget_leaves_a_record_made_since() {
    let run = |ordered| {
        let mut b = Book::new();
        b.commit(ordered, A, None, 1, 1, true, None);
        let seen = b.get(A).map(|r| r.id);
        b.commit(ordered, A, seen, 2, 1, true, None);
        b.forget(ordered, A, seen);
        b.status(A, 2)
    };
    assert_eq!(run(false), Status::Same, "the old order never checks it again");
    assert!(matches!(run(true), Status::Due(_)));
    // The record the caller did see goes.
    let mut b = Book::new();
    b.commit(true, A, None, 1, 1, true, None);
    let seen = b.get(A).map(|r| r.id);
    assert!(b.forget(true, A, seen));
    assert!(!b.forget(true, A, seen));
    assert!(b.get(A).is_none());
}

/// Fault 3: a second thread asks while the first still hashes.
#[test]
fn a_frame_is_checked_only_after_the_comparison() {
    let run = |ordered| {
        let mut s = Sim::new(ordered);
        s.threads[0] = s.bind();
        s.drain();
        (s.memory, s.frame) = (2, 2);
        s.threads[0] = s.bind();
        assert!(matches!(s.threads[0], Step::Due(_)));
        s.threads[1] = s.bind();
        let told_same = matches!(s.threads[1], Step::Idle);
        s.step(0);
        s.step(0);
        // After the verdict, before the image is made again.
        s.threads[2] = s.bind();
        (told_same, matches!(s.threads[2], Step::Idle))
    };
    assert_eq!(run(false), (true, true), "the old order says unchanged both times");
    assert_eq!(run(true), (false, false));
}

/// Fault 3, the failed span: memory that cannot be read now is asked about again this frame.
#[test]
fn an_unreadable_texture_does_not_use_up_the_frames_check() {
    let _serial = crate::test_serial::lock();
    let desc = ResourceDesc::sampled(71, 256, 256);
    let addr = 0xDEAD_BEEF_0000u64;
    for on in [false, true] {
        with_rules(on, || {
            assert!(span(addr, &desc).is_none());
            if SEEN.write().commit(on, addr, None, 1, crate::frame::current(), true, None) {
                SEEN_COUNT.fetch_add(1, Ordering::Release);
            }
            crate::frame::test_advance();
            let Status::Due(due) = status(addr, &desc) else { panic!("a new frame asks for a check") };
            assert!(!compare(addr, &desc, due));
            assert_eq!(matches!(status(addr, &desc), Status::Due(_)), on);
            forget(addr, seen(addr));
        });
    }
}

fn with_unread<R>(on: bool, f: impl FnOnce() -> R) -> R {
    TEST_UNREAD.with(|t| t.set(Some(on)));
    let r = with_rules(true, f);
    TEST_UNREAD.with(|t| t.set(None));
    r
}

/// Fault 5: the image is filled while the CPU cannot read the memory (a page in a VRAM tile, which the
/// GPU detile reads itself). The page comes home, the CPU rewrites it: that must be found.
#[test]
fn an_image_filled_from_unreadable_memory_is_compared_once_it_can_be_read() {
    let _serial = crate::test_serial::lock();
    let desc = ResourceDesc::sampled(71, 256, 256);
    let size = crate::resource::texture_layout(&desc).expect("BC1 layout").size as usize;
    let mut memory = vec![0u8; size];
    let addr = memory.as_mut_ptr() as u64;
    let start = SEEN_COUNT.load(Ordering::Acquire);
    with_unread(false, || {
        made(addr, &desc, &Before { seen: seen(addr), bytes: None }, true);
        crate::frame::test_advance();
        assert_eq!(status(addr, &desc), Status::Same, "the fault: no record, so no later rewrite is seen");
    });
    with_unread(true, || {
        // What `before` answers for a protected page.
        made(addr, &desc, &Before { seen: seen(addr), bytes: None }, true);
        assert_eq!(status(addr, &desc), Status::Same, "not asked again in the frame it was made");
        // SAFETY: `memory` lives to the end of the test and nothing else borrows it.
        unsafe { std::ptr::write_volatile((addr as *mut u8).add(100), 1) };
        crate::frame::test_advance();
        let Status::Due(due) = status(addr, &desc) else { panic!("an image nobody could check is never compared") };
        compare(addr, &desc, due);
        assert_eq!(status(addr, &desc), Status::Dirty);
        // Made again from readable memory: an ordinary record, no second remake.
        made(addr, &desc, &before(addr, &desc), true);
        crate::frame::test_advance();
        let Status::Due(due) = status(addr, &desc) else { panic!("a new frame asks for a check") };
        compare(addr, &desc, due);
        assert_eq!(status(addr, &desc), Status::Same);
        forget(addr, seen(addr));
    });
    assert_eq!(SEEN_COUNT.load(Ordering::Acquire), start);
}

/// While the page stays away it costs one question a frame and no remake.
#[test]
fn an_image_of_memory_that_stays_unreadable_is_asked_about_once_a_frame() {
    let _serial = crate::test_serial::lock();
    let desc = ResourceDesc::sampled(71, 256, 256);
    let addr = 0xDEAD_BEEF_0000u64;
    with_unread(true, || {
        made(addr, &desc, &before(addr, &desc), true);
        for _ in 0..3 {
            crate::frame::test_advance();
            let Status::Due(due) = status(addr, &desc) else { panic!("a new frame asks for a check") };
            assert!(!compare(addr, &desc, due));
            assert_eq!(status(addr, &desc), Status::Same);
        }
        forget(addr, seen(addr));
    });
}

#[test]
fn seen_count_stays_in_sync_across_forget() {
    let _serial = crate::test_serial::lock();
    let desc = ResourceDesc::sampled(71, 256, 256);
    let size = crate::resource::texture_layout(&desc).expect("BC1 layout").size;
    let memory = vec![0u8; size as usize];
    let addr = memory.as_ptr() as u64;
    let count = || SEEN_COUNT.load(Ordering::Acquire);
    let start = count();
    for on in [false, true] {
        with_rules(on, || {
            // Noting it again must not double-count.
            for _ in 0..2 {
                made(addr, &desc, &before(addr, &desc), true);
                assert_eq!(count(), start + 1);
            }
            let id = seen(addr);
            forget(addr, id);
            assert_eq!(count(), start);
            forget(addr, id);
            assert_eq!(count(), start);
        });
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) % n
    }
}

/// Steps of three threads, rewrites and frames in random order; every 24 steps all threads end
/// and the image must show the memory after one more bind.
#[test]
fn no_random_interleaving_leaves_an_image_stale() {
    let stale = |ordered| {
        let mut stale = 0u32;
        for seed in 1..=2000u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut s = Sim::new(ordered);
            for n in 1..=240 {
                match rng.below(10) {
                    0 | 1 => s.memory += 1,
                    2 => s.frame += 1,
                    _ => {
                        let i = rng.below(3) as usize;
                        if matches!(s.threads[i], Step::Idle) {
                            s.threads[i] = match rng.below(12) {
                                0 => s.retire(),
                                1 | 2 => s.take(false),
                                _ => s.bind(),
                            };
                        } else {
                            s.step(i);
                        }
                    }
                }
                if n % 24 == 0 && s.ends_stale() {
                    assert!(!ordered, "seed {seed} step {n}: image {:?}, memory {}", s.image, s.memory);
                    stale += 1;
                }
            }
        }
        stale
    };
    assert_eq!(stale(true), 0);
    assert!(stale(false) > 0, "the schedules reach the old order's faults");
}

/// With one operation at a time the two orders agree: the same images, the same remakes.
#[test]
fn without_overlap_both_orders_answer_alike() {
    for seed in 1..=500u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (mut old, mut new) = (Sim::new(false), Sim::new(true));
        for n in 0..200 {
            let op = rng.below(10);
            for s in [&mut old, &mut new] {
                match op {
                    0..=2 => s.memory += 1,
                    3 | 4 => s.frame += 1,
                    5 => s.threads[0] = s.retire(),
                    _ => s.threads[0] = s.bind(),
                }
                s.drain();
            }
            assert_eq!((old.image, old.remakes), (new.image, new.remakes), "seed {seed} step {n} op {op}");
        }
    }
}
