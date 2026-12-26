//! How long the tables of every dispatch are looked at (`counters::armed`) for ranges that never get a shadow. w332: 4 counters of 20 bytes,
//! refused as `Excluded` every 1.7 s, and ranges written in one frame only kept the trace armed to the end of the run (15 us a dispatch).
//!
//! Real time, real worker; one process a run, so the switches are the environment's:
//! `VICTORY_SHADOW_CANDS_EXPIRE=1 cargo nextest run -p victory-gpu --lib tests_arming --run-ignored all --no-capture`

use super::plan::Plan;
use super::{CANDS, Cand, PUBLISHED, REG, counters, publish, range_cfg};

/// A program on the counters' list.
const LISTED: &str = "151fe94a551b2bbe";
const REFUSED: [u64; 4] = [0x7e61_0000_0000, 0x7e61_0001_0000, 0x7e61_0002_0000, 0x7e61_0003_0000];

fn runs() -> bool {
    let cfg = range_cfg();
    counters::enabled() && !cfg.steady && cfg.hits_by_frame && super::scratch::enabled()
}

/// The table as every plain run has it after some seconds: full of ranges seen once.
fn fill_table() {
    let mut c = CANDS.lock();
    for i in 0..=4096u64 {
        let mut e = Cand::new(false);
        e.hit(0);
        c.seen.insert((0x7e62_0000_0000 + i * 0x1000, 32), e);
    }
}

/// Frames of 10 ms for `secs`; the share of the frames past `from` seconds in which tables were looked at.
fn armed_share(secs: u64, from: u64, mut frame: impl FnMut(u64)) -> f64 {
    let t = std::time::Instant::now();
    let (mut all, mut armed, mut n) = (0u32, 0u32, 0);
    while t.elapsed().as_secs() < secs {
        crate::frame::test_advance();
        frame(n);
        n += 1;
        if t.elapsed().as_secs() >= from {
            all += 1;
            armed += u32::from(counters::armed());
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    f64::from(armed) / f64::from(all)
}

fn note(ranges: &[(u64, u64)]) {
    let program = std::sync::Arc::<str>::from(LISTED);
    super::note_dispatch_now(0x5c4a_9201, ranges, Some(Some(&program)));
}

/// Something else lives over the second half of each range.
fn obstruct() {
    let _reg = REG.lock();
    let mut snap = PUBLISHED.load().as_ref().clone();
    for (i, r) in REFUSED.into_iter().enumerate() {
        snap = snap.with(Plan::small(r + 32, 32, 4, 1024).unwrap(), u64::MAX - i as u64).unwrap();
    }
    publish(snap);
}

#[test]
#[ignore = "15 to 30 s of real time"]
fn a_range_that_is_refused_again_and_again_does_not_keep_the_trace_armed() {
    if !runs() {
        return; // switches of the environment
    }
    obstruct();
    fill_table();
    let ranges = REFUSED.map(|r| (r, 64));
    // What is seen once goes after 8 s, with its switch.
    let share = armed_share(15, 10, |_| note(&ranges));
    println!("refused ranges, table full at the start: armed {:.0} % of the frames", share * 100.0);
    *CANDS.lock() = Default::default();
    let share = armed_share(12, 5, |_| note(&ranges));
    println!("refused ranges, table with room: armed {:.0} % of the frames", share * 100.0);
    assert!(share < 0.05 || !super::cands::on());
}

#[test]
#[ignore = "15 to 30 s of real time"]
fn ranges_written_in_one_frame_only_do_not_keep_the_trace_armed_with_expiry() {
    if !runs() {
        return; // switches of the environment
    }
    fill_table();
    let share = armed_share(15, 10, |n| note(&[(0x7e63_0000_0000 + n * 0x1000, 32)]));
    println!("one-frame ranges, table full at the start: armed {:.0} % of the frames", share * 100.0);
    assert!(share < 0.05 || !super::cands::on());
}

#[test]
#[ignore = "4 s of real time"]
fn a_range_that_can_be_made_is_looked_at_long_enough_to_move() {
    if !runs() {
        return; // switches of the environment
    }
    let r = (0x7e64_0000_0000u64, 32u64);
    let mut moved = false;
    armed_share(4, 0, |_| {
        note(&[r]);
        moved |= counters::may_move(r.0, r.1);
    });
    // The worker tried it (there is no physical memory here): not put off for want of lists that were looked at.
    let tried = super::verdict::tried_not_physical();
    assert!(moved && tried > 0, "{moved} {tried}");
}
