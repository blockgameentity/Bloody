//! The readiness rules of `prep`, without a device: claims, the slot queue,
//! and the stale check.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::time::Duration;

use parking_lot::Mutex;

use super::queue::Slots;
use super::{Claimed, Claims, hash_of};

const LONG: Duration = Duration::from_secs(10);

/// A stand-in for `TARGETS`: an image goes in before its upload ends
/// (`done`), as `image_or_reuse` puts it in before `make` uploads.
type Images = Mutex<HashMap<usize, Arc<AtomicBool>>>;

/// The maker side of `sampled::make`: claim, insert unfinished, finish, release.
fn make(claims: &Claims<usize>, images: &Images, key: usize, upload: Duration) -> bool {
    std::thread::sleep(upload / 2);
    let Some(_held) = claims.try_claim(key) else { return false };
    let done = Arc::new(AtomicBool::new(false));
    images.lock().insert(key, Arc::clone(&done));
    std::thread::sleep(upload);
    done.store(true, SeqCst);
    true
}

/// The stamp side of `sampled_view`: settle, look, check nobody began meanwhile.
fn stamp(claims: &Claims<usize>, images: &Images, key: usize, work: Duration) -> Option<bool> {
    loop {
        claims.wait_free(key, LONG).expect("within the bound");
        // Between the wait and the look a worker may claim and put its image in.
        std::thread::sleep(work);
        let found = images.lock().get(&key).cloned();
        match found {
            Some(done) if !claims.held_by_other(key) => return Some(done.load(SeqCst)),
            Some(_) => continue,
            None => match claims.claim(key, LONG) {
                Claimed::Waited => continue,
                Claimed::Mine(_held) => {
                    images.lock().insert(key, Arc::new(AtomicBool::new(true)));
                    return Some(true);
                }
                Claimed::Unclaimed => return None,
            },
        }
    }
}

/// However a stamp and a worker interleave, the stamp never gets an image
/// whose upload has not ended.
#[test]
fn a_stamp_never_sees_an_unfinished_image() {
    for round in 0..200usize {
        let claims = Claims::new();
        let images: Images = Mutex::new(HashMap::new());
        let key = 0x1000 + round;
        let (claims_ref, images_ref) = (&claims, &images);
        let seen = std::thread::scope(|s| {
            let worker = s.spawn(|| make(claims_ref, images_ref, key, Duration::from_micros((round % 7) as u64 * 50)));
            let stamps: Vec<_> = (0..3u64)
                .map(|i| s.spawn(move || stamp(claims_ref, images_ref, key, Duration::from_micros((round as u64 * 13 + i * 29) % 120))))
                .collect();
            let _ = worker.join();
            stamps.into_iter().map(|t| t.join().unwrap()).collect::<Vec<_>>()
        });
        assert!(seen.iter().all(|s| *s == Some(true)), "round {round}: {seen:?}");
        assert_eq!(claims.n.load(SeqCst), 0, "every claim released");
    }
}

/// A claimed key makes the second claimer wait, then look again; the same
/// thread claiming twice is not made to wait for itself.
#[test]
fn claim_waits_for_another_maker_and_not_for_itself() {
    let claims = Claims::new();
    let guard = claims.try_claim(7usize).expect("free");
    assert!(claims.try_claim(7).is_none(), "taken");
    assert!(matches!(claims.claim(7, LONG), Claimed::Unclaimed), "re-entrant claim does not wait");
    assert!(!claims.held_by_other(7));
    let waited = AtomicU32::new(0);
    std::thread::scope(|s| {
        let t = s.spawn(|| {
            assert!(claims.held_by_other(7));
            let r = matches!(claims.claim(7, LONG), Claimed::Waited);
            waited.store(1, SeqCst);
            r
        });
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(waited.load(SeqCst), 0, "still waiting while held");
        drop(guard);
        assert!(t.join().unwrap(), "woken as Waited");
    });
    assert!(matches!(claims.claim(7, LONG), Claimed::Mine(_)));
}

/// Past the bound a waiter goes on (`None` / `Unclaimed`) instead of hanging.
#[test]
fn the_wait_is_bounded() {
    let claims = Claims::new();
    let _held = claims.try_claim(1usize).unwrap();
    std::thread::scope(|s| {
        s.spawn(|| {
            let short = Duration::from_millis(30);
            assert_eq!(claims.wait_free(1, short), None);
            assert!(matches!(claims.claim(1, short), Claimed::Unclaimed));
            assert_eq!(claims.wait_free(2, short), Some(Duration::ZERO), "another key is free");
        });
    });
}

/// A release waits for a worker's make, then no new claim starts on the key
/// until it is dead.
#[test]
fn a_dying_key_waits_for_its_maker_and_refuses_new_ones() {
    let claims = Claims::new();
    let images: Images = Mutex::new(HashMap::new());
    std::thread::scope(|s| {
        let worker = s.spawn(|| make(&claims, &images, 9, Duration::from_millis(40)));
        // On a busy machine the maker can be done before this thread looks: then its image is there.
        while claims.n.load(SeqCst) == 0 && !images.lock().contains_key(&9) {
            std::thread::yield_now();
        }
        assert!(claims.dying(9, LONG), "the maker finished within the bound");
        assert!(images.lock()[&9].load(SeqCst), "dying returned after the upload");
        assert!(worker.join().unwrap());
    });
    assert!(claims.try_claim(9).is_none(), "no worker starts on a dying key");
    assert!(matches!(claims.claim(9, LONG), Claimed::Unclaimed));
    claims.dead(9);
    assert!(claims.try_claim(9).is_some());
}

#[test]
fn slots_are_newest_first_and_bounded() {
    let mut q = Slots::new(3);
    for slot in [10, 20, 20, 30] {
        assert_eq!(q.push(slot, false), 0);
    }
    assert_eq!(q.push(40, false), 1, "the oldest goes");
    assert_eq!(q.pop(), Some(40));
    assert_eq!(q.pop(), Some(30));
    assert_eq!(q.pop(), Some(20));
    assert_eq!(q.pop(), None);
}

/// The stale check is the hash of the same span: equal bytes judge fresh, one
/// changed byte anywhere (first, middle, last) judges stale.
#[test]
fn one_changed_byte_makes_a_prepared_image_stale() {
    let mut bytes: Vec<u8> = (0..(4usize << 20)).map(|i| (i * 31 ^ (i >> 11)) as u8).collect();
    let then = hash_of(&bytes);
    assert_eq!(hash_of(&bytes.clone()), then);
    for at in [0, bytes.len() / 2, bytes.len() - 1] {
        bytes[at] ^= 1;
        assert_ne!(hash_of(&bytes), then, "byte {at}");
        bytes[at] ^= 1;
    }
}

#[test]
fn finished_between_miss_and_claim_retries_without_owning_the_image() {
    use super::{CLAIMS, Claim, claim_after_miss};
    if !super::claims_on() {
        return;
    }
    let images = Images::default();
    let key = std::ptr::from_ref(&images) as usize;
    assert!(!images.lock().contains_key(&key));
    assert!(make(&CLAIMS, &images, key, Duration::ZERO));
    let claim = claim_after_miss(key, || {
        assert!(CLAIMS.try_claim(key).is_none(), "must recheck under the claim");
        images.lock().contains_key(&key)
    });
    assert!(matches!(claim, Claim::Waited));
    assert!(CLAIMS.try_claim(key).is_some(), "retry released the claim");

    // Retirement before retry must allow a new maker to take ownership.
    images.lock().remove(&key);
    let next = claim_after_miss(key, || images.lock().contains_key(&key));
    assert!(matches!(next, Claim::Mine(_)));
    assert!(CLAIMS.try_claim(key).is_none());
}
