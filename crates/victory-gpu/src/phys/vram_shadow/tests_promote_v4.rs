//! Unit and stress tests for `VICTORY_PROMOTE_V4` (`promote_v4.rs`).

use std::time::{Duration, Instant};

use super::*;
use crate::phys::vram_shadow::coherence::{Cause, demotion, edges_changed, may_create, poison_bytes, readback_bytes};
use crate::phys::vram_shadow::plan::{Cover, Plan};
use crate::phys::vram_shadow::{Cand, Cands, cands, cands_large, counters, large_move, knobs, quiet, steady};

struct V4Guard;

impl V4Guard {
    fn on() -> Self {
        set_test_override(Some(true));
        set_test_steady_small(Some(false));
        set_test_steady_trapped(Some(false));
        reset_global_pacer();
        Self
    }

    fn off() -> Self {
        set_test_override(Some(false));
        set_test_steady_small(None);
        set_test_steady_trapped(None);
        reset_global_pacer();
        Self
    }
}

impl Drop for V4Guard {
    fn drop(&mut self) {
        set_test_override(None);
        set_test_steady_small(None);
        set_test_steady_trapped(None);
        reset_global_pacer();
    }
}

#[test]
fn parses_switch_values_trimmed_ascii_case_insensitive() {
    for on in ["1", " 1 ", "on", "ON", "On", " true ", "TRUE", "TrUe"] {
        assert!(parse_enabled(Some(on)), "expected on for {on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("yes"), Some("2")] {
        assert!(!parse_enabled(off), "expected off for {off:?}");
    }
}

#[test]
fn default_off_preserves_legacy_limits_and_knobs() {
    let _serial = crate::test_serial::lock();
    let _off = V4Guard::off();
    assert!(!enabled());
    assert!(!steady_trapped_enabled());
    assert!(pace_batch(10, &[(0x1000, 0x1000_0000)]).is_none());
    assert_eq!(max_cands(cands::MAX), cands::MAX);
    assert_eq!(max_large(1024), 1024);
    assert_eq!(watch_most(512), 512);
    assert_eq!(large_most(128), 128);
    assert_eq!(large_tries_most(256), 256);
    assert_eq!(late_hits(8, true), 8);
    assert_eq!(knobs::delay_ms(), knobs::knob("VICTORY_VRAM_SHADOW_DELAY_MS", 1500));
}

#[test]
fn v4_accelerates_admission_and_headroom_without_exceeding_budget() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    assert!(enabled());
    assert!(cands::on());
    assert!(quiet::enabled());
    assert!(!steady_trapped_enabled(), "steady trapped must be explicitly opted in");
    assert!(!steady::enabled(), "V4 alone must not activate unbatched steady trapped promotion");
    assert_eq!(max_cands(cands::MAX), MAX_CANDS);
    assert_eq!(max_large(1024), MAX_LARGE);
    assert_eq!(watch_most(512), WATCH_MOST);
    assert_eq!(large_most(128), LARGE_MOST);
    assert_eq!(large_tries_most(256), LARGE_TRIES_MOST);
    assert_eq!(late_hits(8, true), LATE_HITS_WATCHED);
    assert_eq!(late_hits(8, false), 8, "unwatched large ranges keep conservative 8-frame threshold");
    if crate::phys::vram_shadow::raybin::var("VICTORY_VRAM_SHADOW_DELAY_MS").is_none() {
        assert_eq!(knobs::delay_ms(), DELAY_MS);
    }
    if crate::phys::vram_shadow::raybin::var("VICTORY_VRAM_SHADOW_SMALL_CAP").is_none() {
        assert_eq!(knobs::small_cap(), SMALL_CAP);
    }
    // 6 GiB GTX 1060 shadow budget = 384 MiB (from `budget.rs`), RTX 4090 = 1024 MiB.
    let gtx1060_budget = 384u64 << 20;
    assert!(fits_budget(300 << 20, 64 << 20, gtx1060_budget));
    assert!(!fits_budget(350 << 20, 64 << 20, gtx1060_budget));
    assert!(!fits_budget(u64::MAX - 10, 20, gtx1060_budget));
    assert!(!fits_budget(1, 1, 0), "UMA / zero budget refuses everything");
}

#[test]
fn cands_table_absorbs_burst_beyond_legacy_cap_and_expires_transients() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    cands_large::TEST_OFF.with(|c| c.set(true));
    let mut c = Cands::default();
    // Fill past legacy MAX (4096) with 1-frame transient ranges.
    let target = (0x73_0000_0000u64, 0x1000u64);
    for i in 0..(cands::MAX as u64 + 500) {
        let r = (0x10_0000 + i * 0x1000, 0x1000);
        assert!(c.takes(r), "V4 headroom should admit entry {i}");
        c.enter(r, || Cand::new(false)).hit(1);
    }
    // A range already in the table keeps counting even when completely full.
    for i in (cands::MAX as u64 + 500)..=(MAX_CANDS as u64) {
        let r = (0x10_0000 + i * 0x1000, 0x1000);
        c.enter(r, || Cand::new(false)).hit(1);
    }
    c.seen.insert(target, Cand::new(false));
    c.seen.get_mut(&target).unwrap().hit(1);
    assert!(c.takes(target), "existing unripe range stays countable under V4");
    c.seen.get_mut(&target).unwrap().hit(2);
    assert_eq!(c.seen[&target].hits, 2);
    // Fast expiry clears unripe transients older than UNRIPE_IDLE while keeping ripe target.
    c.seen.iter_mut().filter(|(k, _)| **k != target).for_each(|(_, e)| {
        e.last = Instant::now().checked_sub(UNRIPE_IDLE + Duration::from_millis(50)).unwrap();
    });
    c.expire(2, Duration::from_secs(60));
    assert_eq!(c.seen.len(), 1);
    assert!(c.seen.contains_key(&target));
    cands_large::TEST_OFF.with(|c| c.set(false));
}

#[test]
fn late_large_candidate_ripens_in_three_frames_when_watched_and_respects_headroom() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    let _lm = large_move::tests::Off::new(false);
    let mut c = Cands::default();
    let ring = (0x70_92e0_0000u64, 50 << 20);
    // Fill small table past legacy cap so subsequent large ranges are marked `late`.
    for i in 0..=(cands::MAX as u64) {
        c.enter((0x10_0000 + i * 0x1000, 0x1000), || Cand::new(false)).hit(1);
    }
    for f in 1..=LATE_HITS_WATCHED {
        c.enter(ring, || Cand::new(false)).hit(u64::from(f));
    }
    let e = &c.seen[&ring];
    assert!(e.hits >= e.need(2), "watched late large range should ripen in {LATE_HITS_WATCHED} frames");
    // Headroom holds >1024 large candidates up to MAX_LARGE.
    for i in 0..1200u64 {
        let r = ((i + 1) << 32, 1 << 20);
        assert!(c.takes_large(r), "large candidate {i} should fit in MAX_LARGE={MAX_LARGE}");
        c.enter(r, || Cand::new(false)).hit(1);
    }
    assert!(c.large >= 1200);
}

#[test]
fn steady_v4_promotes_only_trapped_page_coherent_ranges_unless_opted_in() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    let small = (0x73_1000_0000u64, 4096u64);
    let aligned_16k = (0x73_1010_0000u64, 16 << 10);
    let unaligned_16k = (0x73_1020_0500u64, 16 << 10);
    let unaligned_64k = (0x73_1028_0500u64, 64 << 10);
    let medium_64k = (0x73_1030_0000u64, 64 << 10);
    let too_long = (0x73_1040_0000u64, counters::LONGEST);
    assert!(!is_trapped_eligible(small.0, small.1));
    assert!(is_trapped_eligible(aligned_16k.0, aligned_16k.1));
    assert!(!is_trapped_eligible(unaligned_16k.0, unaligned_16k.1), "only 3 whole pages inside");
    assert!(is_trapped_eligible(medium_64k.0, medium_64k.1));
    // Under V4 alone, steady promotion is completely off.
    assert!(!steady::v4_allows_range(aligned_16k.0, aligned_16k.1));
    assert!(!steady::v4_allows_range(medium_64k.0, medium_64k.1));
    // Opting in to VICTORY_PROMOTE_V4_STEADY_TRAPPED enforces strict alignment + < LONGEST invariants.
    set_test_steady_trapped(Some(true));
    assert!(steady::enabled());
    assert!(!steady::v4_allows_range(small.0, small.1));
    assert!(!steady::v4_allows_range(unaligned_16k.0, unaligned_16k.1));
    assert!(!steady::v4_allows_range(unaligned_64k.0, unaligned_64k.1), "sub-page edges disallowed");
    assert!(!steady::v4_allows_range(too_long.0, too_long.1), "must stay < counters::LONGEST");
    assert!(steady::v4_allows_range(aligned_16k.0, aligned_16k.1));
    assert!(steady::v4_allows_range(medium_64k.0, medium_64k.1));
    // Hardened 60-frame window (vs legacy 90).
    let mut s = steady::test_seen(10);
    for f in 11..(10 + STEADY_WINDOW - 1) {
        s.hit(f);
    }
    assert!(!s.is_steady_for_test());
    s.hit(10 + STEADY_WINDOW - 1);
    assert!(s.is_steady_for_test(), "steady after {STEADY_WINDOW} frames under V4");
    // Explicit opt-in allows small untrapped steady ranges too.
    set_test_steady_small(Some(true));
    assert!(steady::v4_allows_range(small.0, small.1));
}

#[test]
fn promoted_buffer_coherency_cpu_write_demotes_and_bans_without_stale_loss() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    // A promoted trapped-page buffer that is later written by the CPU must demote cleanly,
    // copy back GPU bytes, keep CPU edge writes intact, and ban so it stops thrashing.
    let plan = Plan::of(0x73_5000_0000, 64 << 10, 16 << 10, 64 << 20, 4).unwrap();
    assert!(!plan.is_small());
    assert_eq!(plan.interior(), (0x73_5000_0000, 64 << 10));
    assert!(plan.traps(0x73_5000_1234));
    assert_eq!(plan.cover(0x73_5000_1000, 4096), Cover::Inside);
    assert_eq!(plan.cover(0x73_4fff_f800, 4096), Cover::Straddles);
    let act = demotion(Cause::Cpu { write: true, ours: false });
    assert!(act.readback && act.keep_cpu_edges && act.ban);
    assert!(!may_create(true, true, false), "banned range must not immediately re-promote");
    // Unaligned edge write detection + readback merges GPU interior with CPU edge write.
    let base = poison_bytes(8);
    let mut host_now = base.clone();
    host_now[2] = 0xAA;
    host_now[3] = 0x55;
    assert!(edges_changed(&base, &host_now));
    let shadow_bytes = vec![0x11u8; 16];
    let merged = readback_bytes(&shadow_bytes, true, &[(0, &base, &host_now)]);
    assert_eq!(merged[2], 0xAA);
    assert_eq!(merged[3], 0x55);
    assert_eq!(merged[8], 0x11);
    let edge = demotion(Cause::EdgeWrite);
    assert!(edge.readback && edge.keep_cpu_edges && edge.ban);
    // Straddling view also reads back cleanly without banning.
    let straddle = demotion(Cause::Straddle);
    assert!(straddle.readback && straddle.keep_cpu_edges && !straddle.ban);
}

#[test]
fn stress_many_concurrent_candidate_and_watch_updates_remain_bounded() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    let threads = 4;
    let per_thread = 1500u64;
    let cands = std::sync::Arc::new(parking_lot::Mutex::new(Cands::default()));
    let mut handles = Vec::new();
    for t in 0..threads {
        let cands = cands.clone();
        handles.push(std::thread::spawn(move || {
            set_test_override(Some(true));
            for i in 0..per_thread {
                let r = (0x73_8000_0000 + (t * 0x1000_0000) + i * 0x1000, 0x1000);
                let mut g = cands.lock();
                if g.takes(r) {
                    g.enter(r, || Cand::new(false)).hit(i % 4 + 1);
                }
                if i % 300 == 0 {
                    g.expire(2, UNRIPE_IDLE);
                }
            }
            set_test_override(None);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let final_len = cands.lock().seen.len();
    assert!(final_len <= MAX_CANDS + 2, "table stayed bounded: {final_len}");
    // Verify all promote_v4 diagnostic counters are exported and watch table stays bounded.
    let mut out = Vec::new();
    cands::counts(&mut out);
    for key in [
        "promote_v4.on",
        "promote_v4.uma_gated",
        "promote_v4.cands_expire_enabled",
        "promote_v4.cands_fast_expired",
        "promote_v4.cands_headroom_taken",
        "promote_v4.large_late_fast_hits",
        "promote_v4.large_headroom_taken",
        "promote_v4.watch_headroom_used",
        "promote_v4.large_watch_headroom_used",
        "promote_v4.steady_trapped_on",
        "promote_v4.steady_trapped_admitted",
        "promote_v4.steady_small_skipped",
        "promote_v4.steady_fast_window",
        "promote_v4.budget_refused",
        "promote_v4.paced_deferred",
        "promote_v4.paced_large_cooloff",
        "promote_v4.paced_batches_skipped",
        "promote_v4.paced_batches_admitted",
        "promote_v4.paced_tiny_deferred",
        "promote_v4.paced_tiny_flushed",
        "promote_v4.paced_cooloff_skipped",
        "promote_v4.paced_ledger_refused",
        "promote_v4.paced_wall_flushed",
        "promote_v4.paced_tiny_skipped",
        "promote_v4.paced_prio_admitted",
        "promote_v4.paced_cap_bytes",
        "promote_v4.paced_live_bytes",
        "promote_v4.paced_retire_backlog_bytes",
        "promote_v4.publish_skipped_dead",
        "promote_v4.delay_ms",
        "promote_v4.small_cap",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
    let _ = counters::LONGEST;
}

#[test]
fn pacer_coalesces_burst_reducing_wait_idle_calls_over_four_x_vs_trickle() {
    let pacer = Pacer::new();
    let mib = 1u64 << 20;
    let budget = 1024 * mib;
    // Simulate a 240-shadow burst of 2 MiB shadows arriving as pending ranges.
    let mut pending: Vec<(u64, u64)> = (0..240u64).map(|i| (i * 4 * mib, i * 4 * mib + 2 * mib)).collect();
    let mut frame = 1u64;
    let mut coalesced_wait_idles = 0usize;
    let mut admitted_total = 0usize;
    while !pending.is_empty() {
        let flags = pacer.admit_batch_with_ledger(frame, &pending, 0, budget);
        let admitted = flags.iter().filter(|&&ok| ok).count();
        if admitted > 0 {
            coalesced_wait_idles += 1;
            admitted_total += admitted;
            let mut it = flags.into_iter();
            pending.retain(|_| !it.next().unwrap());
            // Immediately retrying on the very next frame must skip due to inter-batch cooldown.
            if !pending.is_empty() {
                let skip = pacer.admit_batch_with_ledger(frame + 1, &pending, 0, budget);
                assert!(skip.iter().all(|&ok| !ok), "must cool off for {INTER_BATCH_COOLOFF_FRAMES} frames");
            }
            frame += INTER_BATCH_COOLOFF_FRAMES;
        } else {
            frame += 1;
        }
    }
    assert_eq!(admitted_total, 240);
    // Trickle-of-2 would perform 240 / 2 = 120 separate wait_idle() calls.
    let trickle_wait_idles = 240 / 2;
    assert_eq!(coalesced_wait_idles, 8, "240 × 2 MiB shadows coalesce into 8 batches of 32");
    assert!(
        coalesced_wait_idles * 4 <= trickle_wait_idles,
        "expected >= 4× fewer wait_idle calls: {coalesced_wait_idles} vs {trickle_wait_idles}"
    );
}

#[test]
fn pacer_holds_tiny_batches_flushes_after_wait_and_enforces_ledger_cap() {
    let pacer = Pacer::new();
    let mib = 1u64 << 20;
    let budget = 1024 * mib;
    // Tiny batch (2 × 1 MiB) is deferred until MAX_COALESCE_WAIT_FRAMES elapses.
    let tiny = [(0, mib), (0, mib)];
    assert_eq!(pacer.admit_batch_with_ledger(10, &tiny, 0, budget), vec![false, false]);
    assert_eq!(pacer.admit_batch_with_ledger(10 + MAX_COALESCE_WAIT_FRAMES - 1, &tiny, 0, budget), vec![false, false]);
    assert_eq!(pacer.admit_batch_with_ledger(10 + MAX_COALESCE_WAIT_FRAMES, &tiny, 0, budget), vec![true, true]);
    // Immediately following batch is blocked by INTER_BATCH_COOLOFF_FRAMES.
    let big = [(0, 20 * mib)];
    assert_eq!(pacer.admit_batch_with_ledger(10 + MAX_COALESCE_WAIT_FRAMES + 1, &big, 0, budget), vec![false]);
    // After cooldown, a >= MIN_BATCH_BYTES (16 MiB) batch flushes immediately even with 1 shadow.
    let after = 10 + MAX_COALESCE_WAIT_FRAMES + INTER_BATCH_COOLOFF_FRAMES;
    assert_eq!(pacer.admit_batch_with_ledger(after, &big, 0, budget), vec![true]);
    // Ledger cap strictly prevents phys_vram_shadow_device ballooning past budget().
    let after2 = after + INTER_BATCH_COOLOFF_FRAMES;
    let burst = [(0, 12 * mib), (0, 12 * mib), (0, 12 * mib)];
    assert_eq!(pacer.admit_batch_with_ledger(after2, &burst, 1000 * mib, budget), vec![true, true, false]);
    // Already over budget (e.g. deferred retire queue backed up) -> refuses everything.
    let after3 = after2 + INTER_BATCH_COOLOFF_FRAMES;
    assert_eq!(pacer.admit_batch_with_ledger(after3, &burst, budget, budget), vec![false, false, false]);
    // Frame rollback resets cooldown state instead of deadlocking.
    assert_eq!(pacer.admit_batch_with_ledger(5, &[(0, 20 * mib)], 0, budget), vec![true]);
    // Lone oversized shadow (> MAX_BATCH_BYTES) proceeds alone when under budget, deferring follow-up.
    let after4 = 5 + INTER_BATCH_COOLOFF_FRAMES;
    assert_eq!(pacer.admit_batch_with_ledger(after4, &[(0, 72 * mib), (0, mib)], 0, budget), vec![true, false]);
}

#[test]
fn pacer_concurrency_stress_keeps_every_batch_strictly_bounded() {
    let pacer = std::sync::Arc::new(Pacer::new());
    let mib = 1u64 << 20;
    let budget = 1024 * mib;
    for step in 0..20u64 {
        let frame = 1 + step * INTER_BATCH_COOLOFF_FRAMES;
        let total_admitted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let total_bytes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let (p, n, b) = (pacer.clone(), total_admitted.clone(), total_bytes.clone());
                s.spawn(move || {
                    let len = if t % 3 == 0 { 12 * mib } else { 2 * mib };
                    let batch = vec![(0, len); 8];
                    let flags = p.admit_batch_with_ledger(frame, &batch, 0, budget);
                    for ok in flags {
                        if ok {
                            n.fetch_add(1, Relaxed);
                            b.fetch_add(len, Relaxed);
                        }
                    }
                });
            }
        });
        assert!(total_admitted.load(Relaxed) <= MAX_BATCH_SHADOWS, "frame {frame} exceeded count cap");
        assert!(total_bytes.load(Relaxed) <= MAX_BATCH_BYTES, "frame {frame} exceeded byte cap");
        let (f, last, count, bytes, _) = pacer.snapshot();
        assert_eq!(f, frame);
        assert_eq!(last, Some(frame));
        assert_eq!((count, bytes), (total_admitted.load(Relaxed), total_bytes.load(Relaxed)));
    }
}

struct FakeMember {
    start: u64,
    len: u64,
    gate: parking_lot::Mutex<crate::phys::vram_shadow::coherence::State>,
    filled: std::sync::atomic::AtomicBool,
    published: std::sync::atomic::AtomicBool,
    retracted: std::sync::atomic::AtomicBool,
    made: std::sync::atomic::AtomicBool,
    die_before_publish: bool,
    died: std::sync::atomic::AtomicBool,
}

impl FakeMember {
    fn new(start: u64, len: u64, die_before_publish: bool) -> Self {
        Self {
            start,
            len,
            gate: parking_lot::Mutex::new(crate::phys::vram_shadow::coherence::State::Creating),
            filled: false.into(),
            published: false.into(),
            retracted: false.into(),
            made: false.into(),
            die_before_publish,
            died: false.into(),
        }
    }
}

impl crate::phys::vram_shadow::making::Member for FakeMember {
    fn gate(&self) -> &parking_lot::Mutex<crate::phys::vram_shadow::coherence::State> { &self.gate }
    fn range(&self) -> (u64, u64) { (self.start, self.start + self.len) }
    fn aborted(&self) -> bool { false }
    fn fill(&self) -> Result<(), crate::phys::vram_shadow::life::Why> {
        self.filled.store(true, Relaxed);
        Ok(())
    }
    fn go_live(&self) -> Result<(), crate::phys::vram_shadow::life::Why> {
        if self.die_before_publish {
            // Simulate demote running right after `drop(gates)` before `publish()`
            // without re-entering `self.gate` (which `settle()` holds during `go_live()`).
            self.died.store(true, Relaxed);
        }
        Ok(())
    }
    fn give_up(&self, gate: &mut crate::phys::vram_shadow::coherence::State, why: crate::phys::vram_shadow::life::Why) -> crate::phys::vram_shadow::life::Why {
        *gate = crate::phys::vram_shadow::coherence::State::Gone;
        why
    }
    fn publish(&self) { self.published.store(true, Relaxed); }
    fn is_live(&self) -> bool {
        if self.died.load(Relaxed) {
            return false;
        }
        *self.gate.lock() == crate::phys::vram_shadow::coherence::State::Live
    }
    fn retract(&self) { self.retracted.store(true, Relaxed); }
    fn made(&self) { self.made.store(true, Relaxed); }
}

#[test]
fn making_settle_coalesces_batches_skips_idle_on_cooloff_and_never_publishes_dead_shadow() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    crate::frame::test_advance();
    let mib = 1u64 << 20;
    let members = vec![
        FakeMember::new(0x70_4000_0000, 12 * mib, false),
        FakeMember::new(0x70_4100_0000, 12 * mib, false),
        FakeMember::new(0x70_4200_0000, 12 * mib, false),
    ];
    let idle_calls = std::sync::atomic::AtomicU32::new(0);
    // 3 × 12 MiB = 36 MiB (>= MIN_BATCH_BYTES, <= MAX_BATCH_BYTES) -> all 3 coalesce into ONE wait_idle().
    let done = crate::phys::vram_shadow::making::settle(&members, false, Duration::from_millis(50), Duration::MAX, |_, seal| {
        idle_calls.fetch_add(1, Relaxed);
        seal()
    });
    assert!(!done.broke && idle_calls.load(Relaxed) == 1);
    for m in &members {
        assert!(m.filled.load(Relaxed) && m.published.load(Relaxed) && m.made.load(Relaxed));
    }
    // Second burst within INTER_BATCH_COOLOFF_FRAMES skips GPU idle entirely.
    let retry = vec![FakeMember::new(0x70_4300_0000, 20 * mib, false)];
    let skipped = crate::phys::vram_shadow::making::settle(&retry, false, Duration::from_millis(50), Duration::MAX, |_, _| {
        panic!("idle must not run during inter-batch cooldown");
    });
    assert!(matches!(skipped.results[0], Err(crate::phys::vram_shadow::life::Why::Later)));
    assert_eq!(*retry[0].gate.lock(), crate::phys::vram_shadow::coherence::State::Gone);
    // Dead shadow before publish() must never insert a stale GPU VA into IMPORTS.
    for _ in 0..INTER_BATCH_COOLOFF_FRAMES {
        crate::frame::test_advance();
    }
    let dead = vec![FakeMember::new(0x70_4400_0000, 20 * mib, true)];
    let _ = crate::phys::vram_shadow::making::settle(&dead, false, Duration::from_millis(50), Duration::MAX, |_, seal| seal());
    assert!(!dead[0].published.load(Relaxed), "dead shadow must not be published");
    assert!(!dead[0].made.load(Relaxed), "dead shadow must not count as made");
}

#[test]
fn shadow_cap_strictly_bounded_and_wall_clock_prevents_boot_orphan_spin() {
    let _serial = crate::test_serial::lock();
    let _on = V4Guard::on();
    let mib = 1u64 << 20;
    assert_eq!(MAX_SHADOW_CAP_BYTES, 1024 * mib);
    assert!(shadow_cap_bytes() <= MAX_SHADOW_CAP_BYTES);
    let pacer = Pacer::new();
    let t0 = Instant::now();
    // Simulate r200-w9-clean-19: live shadows are only 85 MiB (even if retiring orphans hit 3.17 GiB),
    // and FPS is ~3 fps so 24 frames would take ~8 s. Wall cap flushes after MAX_COOLOFF_WALL.
    let batch1 = [(0, 20 * mib), (0, 20 * mib)];
    assert_eq!(pacer.admit_batch_at(10, &batch1, 85 * mib, MAX_SHADOW_CAP_BYTES, Some(t0)), vec![true, true]);
    // Immediately after (< MAX_COOLOFF_WALL and < INTER_BATCH_COOLOFF_FRAMES): still cools off.
    let batch2 = [(0, 16 * mib), (0, 16 * mib)];
    assert_eq!(
        pacer.admit_batch_at(11, &batch2, 125 * mib, MAX_SHADOW_CAP_BYTES, Some(t0 + Duration::from_millis(100))),
        vec![false, false]
    );
    // At 3 fps, frame only advanced by 1 after MAX_COOLOFF_WALL -> flushes instead of spinning!
    assert_eq!(
        pacer.admit_batch_at(11, &batch2, 125 * mib, MAX_SHADOW_CAP_BYTES, Some(t0 + MAX_COOLOFF_WALL)),
        vec![true, true]
    );
    // Tiny batch also flushes after MAX_COALESCE_WALL even if frame counter barely moves.
    let t_tiny = t0 + MAX_COOLOFF_WALL * 2;
    let tiny = [(0, mib)];
    assert_eq!(pacer.admit_batch_at(12, &tiny, 157 * mib, MAX_SHADOW_CAP_BYTES, Some(t_tiny)), vec![false]);
    assert_eq!(
        pacer.admit_batch_at(12, &tiny, 157 * mib, MAX_SHADOW_CAP_BYTES, Some(t_tiny + MAX_COALESCE_WALL)),
        vec![true]
    );
    // Strict shadow-only cap still refuses once LIVE bytes would exceed 1.0 GiB (or 384 MiB on 6 GiB card).
    let t_cap = t_tiny + MAX_COALESCE_WALL + MAX_COOLOFF_WALL;
    let cap_burst = [(0, 24 * mib), (0, 24 * mib)];
    assert_eq!(
        pacer.admit_batch_at(13, &cap_burst, MAX_SHADOW_CAP_BYTES - 30 * mib, MAX_SHADOW_CAP_BYTES, Some(t_cap)),
        vec![true, false]
    );
    let gtx1060 = 384 * mib;
    assert_eq!(
        pacer.admit_batch_at(14, &cap_burst, gtx1060 - 24 * mib, gtx1060, Some(t_cap + MAX_COOLOFF_WALL)),
        vec![true, false]
    );
}

#[test]
fn pacer_prioritizes_large_and_medium_shadows_over_tiny_boot_junk() {
    let pacer = Pacer::new();
    let mib = 1u64 << 20;
    let kib = 1u64 << 10;
    // 40 tiny 8 KiB junk entries arrive FIRST (matching batch.rs smallest-first sort),
    // followed by 4 medium 128 KiB entries and 4 large 4 MiB entries.
    let mut ranges = Vec::new();
    for i in 0..40u64 {
        ranges.push((i * 0x1000, i * 0x1000 + 8 * kib));
    }
    for i in 0..4u64 {
        ranges.push((0x100_0000 + i * 0x4_0000, 0x100_0000 + i * 0x4_0000 + 128 * kib));
    }
    for i in 0..4u64 {
        ranges.push((0x1000_0000 + i * 0x100_0000, 0x1000_0000 + i * 0x100_0000 + 4 * mib));
    }
    let flags = pacer.admit_batch_with_ledger(1, &ranges, 0, MAX_SHADOW_CAP_BYTES);
    assert_eq!(flags.iter().filter(|&&ok| ok).count(), MAX_BATCH_SHADOWS);
    // Every single large (44..48) and medium (40..44) range must be admitted ahead of tiny junk!
    assert!(flags[44..48].iter().all(|&ok| ok), "all >= 1 MiB shadows must be admitted first");
    assert!(flags[40..44].iter().all(|&ok| ok), "all >= 64 KiB shadows must be admitted before tiny junk");
    assert_eq!(flags[0..40].iter().filter(|&&ok| ok).count(), MAX_BATCH_SHADOWS - 8);
}
