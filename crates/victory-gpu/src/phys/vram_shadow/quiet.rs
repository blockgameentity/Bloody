//! `VICTORY_SHADOW_NOTE_QUIET=1` (off by default, runtime): a dispatch whose shadow note is known to do nothing does not make it.
//!
//! `note_repeat` leaves two parts of [`super::note_dispatch`] to run on every dispatch. The skinning ring's loop asks a shared lock and the
//! published shadows for each range, only to count. And a list with one range small enough for the lists of programs is never remembered,
//! because its answer also depends on the bound program: a published-shadow lookup a small range, the list's program under its lock, and
//! a search of three name lists (w314: `t.ch.shadow` 1.03 us a dispatch, 321 shadows made in the run).
//!
//! Here the whole note is remembered per thread, by its ranges *and the bound program's hash*, once it was seen to do nothing. What
//! can change that answer, and so ends it:
//!
//! * another program on the list, or other ranges: another key;
//! * a shadow made or gone ([`super::publish`]: a served range is not proposed, one that went home is again): `pubs`;
//! * a range entering the skinning ring (`ring::version`): `ring`;
//! * a new frame, when a range is a candidate (its hits are counted in frames), and a clear of this thread's `SEEN`: `frame`, `clears`.
//!   A list with no candidate at all has neither in its answer and is remembered across frames ([`Quiet::Always`]).
//!
//! A note that counted, marked or proposed anything, and one during which any of these moved, is not remembered.
//!
//! **What a wrong answer could cost.** This note only proposes ranges for shadows, and counts. No barrier, taint, tile demotion or stamp
//! reads it: `taint::Roots` goes to those untouched, `skin_alloc::keep_ring_host` runs before the memo on every call, and
//! `written::note` (the live tile check) is not behind it.
//!
//! Counters `vram_shadow.quiet.{always,frame,miss}`: skipped by an answer for good, by one of this frame, noted. The skips are in
//! `note_repeat.skipped` too (same memo type).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::phys::note_repeat::Repeat;

/// The in-run A/B may flip it between lists: a remembered note answers only for the state it was made in ([`State`]),
/// and the other way makes the note.
pub(super) fn enabled() -> bool {
    use victory_core::ab::live::{Live, get};
    if let Some(on) = get(Live::ShadowNoteQuiet) {
        return on;
    }
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    match *ENV.get_or_init(|| std::env::var_os("VICTORY_SHADOW_NOTE_QUIET").map(|v| v == "1")) {
        Some(v) => v,
        None => super::knobs::promote_v4::enabled(),
    }
}

/// How long "this note does nothing" holds; the smaller of two parts is the whole's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Quiet {
    /// It did something, or cannot tell.
    No,
    /// Until the next frame.
    Frame,
    /// Until a shadow or the ring changes.
    Always,
}

/// What the answer depends on beside the ranges and the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct State {
    pub(crate) pubs: u64,
    pub(crate) ring: u64,
    pub(crate) frame: u64,
    pub(crate) clears: u64,
    /// No publish of shadows is under way.
    pub(crate) settled: bool,
}

impl State {
    pub(crate) fn now() -> Self {
        let pubs = super::pub_seq();
        Self {
            pubs,
            ring: crate::phys::vram_tiles::written::ring::version(),
            frame: crate::frame::current(),
            clears: super::SEEN_CLEARS.with(Cell::get),
            settled: super::pub_done_seq() == pubs,
        }
    }

    fn always(&self) -> u64 {
        Repeat::key(&[(self.pubs, self.ring)])
    }

    fn framed(&self) -> u64 {
        Repeat::key(&[(self.pubs, self.ring), (self.frame, self.clears)])
    }
}

const BANKS: usize = 4;

struct Memo {
    banks: [Repeat; BANKS],
    /// Calls not yet in the shared counters, in the order of [`COUNTS`].
    tally: [Cell<u32>; 3],
}

static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Memo {
    const fn new() -> Self {
        Self { banks: [const { Repeat::new() }; BANKS], tally: [const { Cell::new(0) }; 3] }
    }

    fn bank(&self, key: u64) -> &Repeat {
        &self.banks[(key >> 16) as usize % BANKS]
    }

    fn count(&self, i: usize) {
        let n = self.tally[i].get() + 1;
        self.tally[i].set(if n < 256 { n } else { 0 });
        if n >= 256 {
            COUNTS[i].fetch_add(u64::from(n), Relaxed);
        }
    }

    /// Whether the note of `key` is known to do nothing in `now`.
    fn known(&self, key: u64, now: &State) -> bool {
        let bank = self.bank(key);
        let hit = if bank.seen(key, now.always()) {
            0
        } else if bank.seen(key, now.framed()) {
            1
        } else {
            2
        };
        self.count(hit);
        hit != 2
    }

    /// The note of `key` ran from `before` to `after` and said `quiet`.
    fn learn(&self, key: u64, before: &State, after: &State, quiet: Quiet) {
        if quiet == Quiet::No || !before.settled || before != after {
            return;
        }
        self.bank(key).remember(key, if quiet == Quiet::Always { before.always() } else { before.framed() });
    }
}

thread_local! {
    static MEMO: Memo = const { Memo::new() };
}

/// The key of a note: its ranges and the program bound on the list (0 = none known).
fn key_of(ranges: &[(u64, u64)], program: Option<u64>) -> u64 {
    Repeat::key(&[(Repeat::key(ranges), program.unwrap_or(0))])
}

pub(crate) fn program_word(hash: &str) -> u64 {
    let mut h = hash.len() as u64;
    for c in hash.as_bytes().chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = Repeat::key(&[(h, u64::from_le_bytes(w))]);
    }
    h
}

/// Runs `note` for a dispatch of `list` that writes `ranges`, unless it is known to do nothing.
/// The bound program is read once and passed to `note`, so key and body always see the same program.
pub(super) fn through(list: usize, ranges: &[(u64, u64)], note: impl FnOnce(Option<&std::sync::Arc<str>>) -> Quiet) {
    let program = crate::indirect_audit::with_compute_shader_arc(list, |h, _| std::sync::Arc::clone(h));
    let key = key_of(ranges, program.as_deref().map(program_word));
    let before = State::now();
    if MEMO.with(|m| m.known(key, &before)) {
        return;
    }
    let quiet = note(program.as_ref());
    MEMO.with(|m| m.learn(key, &before, &State::now(), quiet));
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in ["always", "frame", "miss"].iter().zip(&COUNTS) {
        out.push((format!("vram_shadow.quiet.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: State = State { pubs: 4, ring: 1, frame: 100, clears: 0, settled: true };
    const K: u64 = 0x1234_5679;

    fn learned(quiet: Quiet) -> Memo {
        let m = Memo::new();
        assert!(!m.known(K, &S));
        m.learn(K, &S, &S, quiet);
        m
    }

    #[test]
    fn an_answer_ends_with_each_thing_it_depends_on() {
        for quiet in [Quiet::Frame, Quiet::Always] {
            let m = learned(quiet);
            assert!(m.known(K, &S));
            assert!(!m.known(K, &State { pubs: 5, ..S }), "{quiet:?}: a shadow came or went");
            assert!(!m.known(K, &State { ring: 2, ..S }), "{quiet:?}: the ring grew");
            let always = quiet == Quiet::Always;
            assert_eq!(m.known(K, &State { frame: 101, ..S }), always, "{quiet:?}: a new frame");
            assert_eq!(m.known(K, &State { clears: 1, ..S }), always, "{quiet:?}: SEEN was cleared");
        }
    }

    #[test]
    fn a_note_that_did_something_or_met_a_change_is_made_again() {
        assert!(!learned(Quiet::No).known(K, &S));
        for after in [State { pubs: 5, ..S }, State { ring: 2, ..S }, State { frame: 101, ..S }, State { clears: 1, ..S }] {
            let m = Memo::new();
            m.learn(K, &S, &after, Quiet::Always);
            assert!(!m.known(K, &S) && !m.known(K, &after), "{after:?}");
        }
        let m = Memo::new();
        let busy = State { settled: false, ..S };
        m.learn(K, &busy, &busy, Quiet::Always);
        assert!(!m.known(K, &S), "a publish was under way");
        assert_eq!(Quiet::Always.min(Quiet::Frame).min(Quiet::No), Quiet::No);
    }

    #[test]
    fn the_program_and_the_ranges_are_the_key() {
        let r = [(0x10000u64, 64u64), (0x20000, 128)];
        let (a, b) = (program_word("151fe94a551b2bbe"), program_word("151fe94a551b2bbf"));
        assert_ne!(a, b);
        assert_ne!(key_of(&r, Some(a)), key_of(&r, Some(b)));
        assert_ne!(key_of(&r, Some(a)), key_of(&r, None));
        assert_ne!(key_of(&r, Some(a)), key_of(&r[..1], Some(a)));
    }

    #[test]
    fn the_live_state_follows_a_publish_of_shadows_and_the_frame() {
        let a = State::now();
        {
            let _reg = super::super::REG.lock();
            super::super::publish(super::super::Snapshot::default());
        }
        let b = State::now();
        assert!(b.pubs != a.pubs && b.settled);
        crate::frame::test_advance();
        assert_ne!(State::now().frame, b.frame);
        super::super::SEEN_CLEARS.with(|c| c.set(c.get() + 1));
        assert_ne!(State::now().clears, b.clears);
    }

    /// The whole note, through the memo: runs it and says whether it ran.
    fn noted(list: usize, ranges: &[(u64, u64)]) -> bool {
        let mut ran = false;
        through(list, ranges, |program| {
            ran = true;
            super::super::note_dispatch_now(list, ranges, Some(program))
        });
        ran
    }

    #[test]
    fn a_small_range_is_skipped_for_an_unlisted_program_and_still_proposed_by_a_listed_one() {
        let cfg = super::super::range_cfg();
        if !super::super::counters::enabled() || cfg.steady || !cfg.hits_by_frame || !super::super::scratch::enabled() {
            return; // switches of the environment
        }
        let list = 0x5c4a_9101;
        let r = [(0x7e50_0000_0000u64, 64u64)];
        let proposed = || super::super::CANDS.lock().seen.get(&r[0]).map_or(0, |c| c.hits);
        crate::indirect_audit::note_compute_pipeline(list, "0000000000000001", true);
        assert!(noted(list, &r));
        assert!(!noted(list, &r));
        crate::frame::test_advance();
        assert!(!noted(list, &r), "no part of the answer is the frame's");
        assert_eq!(proposed(), 0);

        // The same list and ranges under a listed program: noted, and counted once in every frame.
        crate::indirect_audit::note_compute_pipeline(list, "151fe94a551b2bbe", true);
        assert!(noted(list, &r), "the program is another");
        assert_eq!(proposed(), 1);
        assert!(noted(list, &r), "the first note proposed it: only the second one finds nothing to do");
        assert!(!noted(list, &r));
        crate::frame::test_advance();
        assert!(noted(list, &r), "a candidate's hits are frames");
        assert_eq!(proposed(), 2);
    }

    #[test]
    fn the_light_bounds_are_a_small_range_of_their_reset_program_alone() {
        let cfg = super::super::range_cfg();
        if !super::super::counters::enabled() || cfg.steady || !cfg.hits_by_frame || !super::super::scratch::enabled() {
            return; // switches of the environment
        }
        assert_eq!((cfg.small_max, cfg.wide_max), (1024, 32 << 10));
        let list = 0x5c4a_9103;
        let proposed = |r: (u64, u64)| super::super::CANDS.lock().seen.get(&r).map_or(0, |c| c.hits);
        let r = [(0x7e50_0000_3000u64, 3072u64)];
        // On the list of the small ranges, not on that of the wide ones.
        crate::indirect_audit::note_compute_pipeline(list, "151fe94a551b2bbe", true);
        assert!(noted(list, &r));
        assert_eq!(proposed(r[0]), 0);
        crate::indirect_audit::note_compute_pipeline(list, "d840c79500000000", true);
        assert!(noted(list, &r));
        assert_eq!(proposed(r[0]), 1);
        // Neither its shorter nor its longer ranges: it is on no other list.
        for (i, len) in [64u64, 1024, 4100, 65_536].into_iter().enumerate() {
            let r = [(0x7e50_0010_0000 + ((i as u64) << 20), len)];
            noted(list, &r);
            assert_eq!(proposed(r[0]), 0, "{len}");
        }
        // The worker takes it as a small one: nothing trapped.
        assert!(super::super::CANDS.lock().seen[&r[0]].wide);
    }

    #[test]
    fn a_wide_range_needs_its_own_program_and_no_reader_on_the_cpu() {
        use super::super::admit::{Kernel, Made};
        use super::super::{counters, wide};
        let cfg = super::super::range_cfg();
        if !counters::enabled() || cfg.steady || !cfg.hits_by_frame || !super::super::scratch::enabled() {
            return; // switches of the environment
        }
        let of = |small, medium, wide| Kernel { small, medium, read_back: false, wide };
        assert_eq!(cfg.admits(&of(true, true, 0), 1024), Some(Made::Small));
        assert_eq!(cfg.admits(&of(true, false, 0), 1028), None);
        assert_eq!(cfg.admits(&of(false, false, 16 << 10), 1024), None, "a counter is the counters' list's");
        assert_eq!(cfg.admits(&of(false, false, 16 << 10), 16 << 10), Some(Made::Wide));
        assert_eq!(cfg.admits(&of(true, true, 0), 16 << 10), Some(Made::Medium), "the medium programs keep their 16 to 32 KiB ranges");
        assert_eq!(cfg.admits(&of(false, false, 16 << 10), 28_800), None);
        assert_eq!(cfg.admits(&of(false, true, 4 << 10), 65_540), Some(Made::Medium));

        // The same range from a read-back program first: refused for its own program too.
        let list = 0x5c4a_9104;
        let r = [(0x7e50_0200_0000u64, 2048u64)];
        let hits = || super::super::CANDS.lock().seen.get(&r[0]).map_or(0, |c| c.hits);
        crate::indirect_audit::note_compute_pipeline(list, "065f7f6b00000000", true);
        noted(list, &r);
        crate::indirect_audit::note_compute_pipeline(list, "1436802b00000000", true);
        noted(list, &r);
        assert!(hits() == 0 && wide::refused(r[0].0, r[0].1));
    }

    /// Runs its body only with `VICTORY_VRAM_SHADOW_ATOMICS=1`.
    #[test]
    fn a_long_counter_moves_past_one_stray_sighting_and_not_past_a_reader_on_the_cpu() {
        use super::super::wide;
        let cfg = super::super::range_cfg();
        if !wide::atomics() || !super::super::counters::enabled() || cfg.steady || !cfg.hits_by_frame || !super::super::scratch::enabled() {
            return; // switches of the environment
        }
        let list = 0x5c4a_9105;
        let hits = |r: (u64, u64)| super::super::CANDS.lock().seen.get(&r).map_or(0, |c| c.hits);
        let run = |hash: &str, r: (u64, u64)| {
            crate::indirect_audit::note_compute_pipeline(list, hash, true);
            noted(list, &[r])
        };
        // The sprite counters, seen once under a read-back program whose table ends before the 16 slots that are walked.
        let r = (0x7e50_0300_0000u64, 12_288u64);
        run("368deae400000000", r);
        for n in 1..=8 {
            run("8301c3da00000000", r);
            assert_eq!(hits(r), n);
            crate::frame::test_advance();
        }
        assert!(!wide::refused(r.0, r.1));
        // Not the block after it, which is longer.
        let long = (0x7e50_0310_0000u64, 14_336u64);
        run("8301c3da00000000", long);
        run("2f30272900000000", long);
        assert_eq!(hits(long), 0);
        // A real one, every third frame: the memo of quiet notes does not swallow its later frames.
        let r = (0x7e50_0320_0000u64, 2048u64);
        for _ in 0..4 {
            assert!(run("d9653f9c00000000", r));
            for _ in 0..3 {
                crate::frame::test_advance();
            }
        }
        run("2f30272900000000", r);
        assert!(hits(r) == 0 && wide::refused(r.0, r.1));
    }

    #[test]
    fn a_program_change_between_lookup_and_note_cannot_be_cached() {
        let cfg = super::super::range_cfg();
        if !super::super::counters::enabled() || cfg.steady || !cfg.hits_by_frame || !super::super::scratch::enabled() {
            return; // switches of the environment
        }
        let list = 0x5c4a_9102;
        let r1 = [(0x7e50_0000_1000u64, 64u64)];
        let r2 = [(0x7e50_0000_2000u64, 64u64)];
        let proposed = |r: (u64, u64)| super::super::CANDS.lock().seen.get(&r).map_or(0, |c| c.hits);

        // Lookup sees the listed program, then the list is rebound to an unlisted one before the note runs.
        // Without threading the fetched program, the note would see the unlisted program, return Quiet::Always,
        // and cache it under the listed program's key.
        crate::indirect_audit::note_compute_pipeline(list, "151fe94a551b2bbe", true);
        let mut saw_listed = false;
        through(list, &r1, |program| {
            saw_listed = program.map(std::sync::Arc::as_ref) == Some("151fe94a551b2bbe");
            crate::indirect_audit::note_compute_pipeline(list, "0000000000000001", true);
            super::super::note_dispatch_now(list, &r1, Some(program))
        });
        assert!(saw_listed);
        assert_eq!(proposed(r1[0]), 1, "note must use the program fetched for the key");

        crate::indirect_audit::note_compute_pipeline(list, "151fe94a551b2bbe", true);
        assert!(noted(list, &r1), "the listed program must not be cached as quiet");

        // Reverse: lookup sees the unlisted program, then the list is rebound to the listed one before the note runs.
        // The unlisted program's memo entry must not suppress the listed program afterwards.
        crate::indirect_audit::note_compute_pipeline(list, "0000000000000001", true);
        let mut saw_unlisted = false;
        through(list, &r2, |program| {
            saw_unlisted = program.map(std::sync::Arc::as_ref) == Some("0000000000000001");
            crate::indirect_audit::note_compute_pipeline(list, "151fe94a551b2bbe", true);
            super::super::note_dispatch_now(list, &r2, Some(program))
        });
        assert!(saw_unlisted);
        assert_eq!(proposed(r2[0]), 0, "note must use the unlisted program fetched for the key");
        assert!(noted(list, &r2), "rebound listed program must still run and propose");
        assert_eq!(proposed(r2[0]), 1);
    }
}
