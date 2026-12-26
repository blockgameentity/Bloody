//! A list recorded before a large range moved and issued after it.
use super::*;

const LEN: u64 = 1 << 20;

fn wait_looked() {
    std::thread::sleep(Duration::from_millis(1_060));
}

fn is_wait(s: Step) -> bool {
    matches!(s, Step::Wait)
}

#[test]
fn a_large_range_moves_only_after_its_lists_were_looked_at_and_the_trace_ends_after_it() {
    let _serial = crate::test_serial::lock();
    let _on = Off::new(false);
    let at = 0x6b00_0000_0000;
    assert!(watches(LEN) && !watches(counters::LONGEST - 1));
    assert!(unwatched(LEN), "no creation without a look");
    assert!(is_wait(step(at, LEN)));
    assert!(counters::armed() && counters::watching().holds(at + 4096, 512 << 10), "a long view inside it");
    assert!(!counters::watching().holds(at + LEN - 4, 8), "not one across its end");
    wait_looked();
    let Step::Move(moving) = step(at, LEN) else { panic!("looked at for long enough") };
    assert!(!unwatched(LEN));
    ended(at, LEN, true);
    drop(moving);
    assert!(unwatched(LEN) && counters::armed(), "lists recorded before are still to come");
    std::thread::sleep(Duration::from_millis(2_100));
    // Other tests' ranges may keep it armed for longer; this one does not.
    assert!(LOOKING.lock().iter().all(|l| l.range != (at, LEN)));
}

#[test]
fn a_loss_puts_the_move_off_and_not_for_good() {
    let _serial = crate::test_serial::lock();
    let _on = Off::new(false);
    let at = 0x6b10_0000_0000;
    assert!(is_wait(step(at, LEN)));
    wait_looked();
    counters::lost(Some((at + 64, 4)));
    assert!(is_wait(step(at, LEN)));
    wait_looked();
    assert!(matches!(step(at, LEN), Step::Move(_)));

    let at = 0x6b20_0000_0000;
    LOOKING.lock().push(Look { range: (at, LEN), since: Instant::now().checked_sub(GIVE_UP).unwrap() });
    let before = FORCED.load(Relaxed);
    assert!(matches!(step(at, LEN), Step::Move(_)));
    assert_eq!(FORCED.load(Relaxed), before + 1, "and it is counted");
}

#[test]
fn a_range_refused_again_and_again_is_tried_ever_less_often() {
    let mut t = Tries::default();
    let r = (0x6b30_0000_0000, LEN);
    let (mut now, mut looks) = (0, 0);
    // Half an hour of a range that is ripe every second.
    while now < 1_800_000 {
        if !t.waits(r, now) {
            looks += 1;
            t.refused(r, now);
        }
        now += 1_000;
    }
    assert!((4..=6).contains(&looks), "{looks}");
    for i in 0..2 * TRIES_MOST as u64 {
        t.refused((i, LEN), now);
    }
    assert_eq!(t.0.len(), TRIES_MOST);
}

#[test]
fn an_obstructed_range_arms_nothing() {
    let _serial = crate::test_serial::lock();
    let _on = Off::new(false);
    let at = 0x6b40_0000_0000;
    super::super::REG.lock().banned.add(at, at + LEN, super::super::bans::Kind::Hard, super::super::bans::now_ms());
    assert!(matches!(step(at, LEN), Step::Refuse));
    assert!(!counters::watching().holds(at, 4));
    assert!(matches!(super::super::life::create(at, LEN, super::super::life::By::Lists), Err(super::super::life::Why::Banned)));
}

#[test]
fn with_the_switch_off_it_moves_at_once_as_before() {
    let _off = Off::new(true);
    assert!(!watches(LEN) && !unwatched(LEN) && !sealed(0x6b50_0000_0000, LEN));
}

#[test]
fn a_range_that_waits_for_its_look_is_handed_out_every_tick() {
    let _serial = crate::test_serial::lock();
    let _on = Off::new(false);
    let _quiet = Quiet::new();
    let r = (0x6b60_0000_0000, LEN);
    super::super::notes::keep(r.0, r.1);
    for _ in 0..2 {
        assert!(super::super::ripe().contains(&(r.0, r.1, false)));
        super::super::notes::keep(r.0, r.1);
    }
    super::super::ripe();
    assert!(!super::super::ripe().contains(&(r.0, r.1, false)), "handed out once each time");
}

/// The worker takes nothing meanwhile.
struct Quiet;

impl Quiet {
    fn new() -> Quiet {
        super::super::life::TEST_NO_TICKS.store(true, std::sync::atomic::Ordering::SeqCst);
        Quiet
    }
}

impl Drop for Quiet {
    fn drop(&mut self) {
        super::super::life::TEST_NO_TICKS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The switch off (or on) on this thread, until dropped.
pub(crate) struct Off;

impl Off {
    pub(crate) fn new(off: bool) -> Off {
        TEST_OFF.with(|t| t.set(Some(off)));
        Off
    }
}

impl Drop for Off {
    fn drop(&mut self) {
        TEST_OFF.with(|t| t.set(None));
    }
}

/// The worker's way with `[at, at + LEN)`: looked at, then moved, its shadow at `device` in `buffer`. Off: moved at once.
pub(crate) fn begin_look(at: u64, len: u64) {
    if watches(len) {
        assert!(is_wait(step(at, len)));
    }
}

pub(crate) fn finish_move(at: u64, len: u64, buffer: u64, device: u64) {
    let moving = watches(len).then(|| {
        wait_looked();
        let Step::Move(m) = step(at, len) else { panic!("looked at") };
        m
    });
    *stand_in::SHADOW.lock() = Some(((at, len), buffer, device));
    crate::resource::devmem_publish(at, len, buffer, device, 0);
    if moving.is_some() {
        ended(at, len, true);
    }
}
