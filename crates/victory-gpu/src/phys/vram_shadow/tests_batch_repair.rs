//! Where `VICTORY_SHADOW_BATCH` meets `VICTORY_SHADOW_LARGE_REPAIR`: several moves let go under one [`Moving`] time, some of them of large ranges.
use super::*;

const LEN: u64 = 1 << 20;

/// The worker takes nothing, and nothing is armed or watched as large, as after a quiet time.
struct Alone(#[allow(dead_code)] parking_lot::MutexGuard<'static, ()>, #[allow(dead_code)] super::super::large_move::tests::Off);

impl Alone {
    fn new() -> Alone {
        let serial = crate::test_serial::lock();
        super::super::life::TEST_NO_TICKS.store(true, Relaxed);
        lapse();
        Alone(serial, super::super::large_move::tests::Off::new(false))
    }
}

impl Drop for Alone {
    fn drop(&mut self) {
        super::super::life::TEST_NO_TICKS.store(false, Relaxed);
    }
}

/// Nobody has asked for tables for a while: the worker was busy for longer than [`AFTER_MS`].
fn lapse() {
    let _one = WRITE.lock();
    UNTIL.store(0, Relaxed);
}

/// The large range entered the watch `since` ms ago and was asked for `last` ms ago.
fn aged(start: u64, since: u64, last: u64) {
    look_at_large(start, LEN);
    let _one = WRITE.lock();
    let (now, old) = (super::super::bans::now_ms(), WATCH.load());
    let large = old.large.iter().map(|w| if w.start == start { Watched { since: now.saturating_sub(since), last: now.saturating_sub(last), ..*w } } else { *w }).collect();
    WATCH.store(std::sync::Arc::new(Watch::of(old.ranges.clone(), large)));
}

/// The clock of the books starts with the process.
fn old_enough() {
    while super::super::bans::now_ms() < 2 * AFTER_MS + 1_500 {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[test]
fn a_forced_member_does_not_let_the_next_one_go_unseen() {
    let _alone = Alone::new();
    old_enough();
    let at = 0x6ca0_0000_0000;
    aged(at, 3_000, 2_500);
    // Looked at without a break until the worker was busy.
    SINCE.store(super::super::bans::now_ms() - 3_000, Relaxed);
    lapse();
    assert!(begin(at, LEN).is_none(), "nobody looked at the lists of the last half second");
    // Its neighbour in the batch goes ahead unseen (`large_move::GIVE_UP`).
    let forced = begin_unseen();
    assert!(begin(at, LEN).is_none(), "the neighbour's move says nothing about the lists recorded before it");
    drop(forced);
}

#[test]
fn a_member_stays_watched_when_another_range_enters_the_watch() {
    let _alone = Alone::new();
    old_enough();
    let (a, b) = (0x6cb0_0000_0000, 0x6cb0_1000_0000);
    // A slow tick: the range was asked for long ago, and small ranges kept the trace armed meanwhile.
    aged(a, 2 * AFTER_MS + 1_200, 2 * AFTER_MS + 200);
    SINCE.store(0, Relaxed);
    let moving = begin(a, LEN).expect("its lists were looked at all the time");
    // The next one of the batch only starts its look.
    look_at_large(b, LEN);
    assert!(watching().holds(a + 64, 4096), "a list recorded before the publish is noted, or it writes the host copy after it");
    drop(moving);
}
