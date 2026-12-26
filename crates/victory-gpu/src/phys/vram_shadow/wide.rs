//! Small shadows longer than the 1 KiB of the counters, for the few programs that name them (`VICTORY_VRAM_SHADOW_WIDE_KERNELS`).
//!
//! `steady.rs` moved every range the GPU writes each frame, whoever wrote it; most of what it gained (w303..w326) sits in the ranges of a handful of
//! programs. Here a range is admitted by its *writer*: `hash[:KiB]`, each program with the length of its longest range of that kind
//! (`_WIDE_MAX_KIB` where none is given, never above [`super::steady::SMALL_MAX`]). Everything else is the ordinary small shadow: nothing trapped,
//! compared with the host copy and refreshed once a tick, watched for a second before the move, its lists repaired. Two things are stricter:
//!
//! * the move is sealed (`seal.rs`): some of these tables live from frame to frame, so a write lost at the move would stay lost;
//! * a range any read-back program (`steady::reads_back`) was seen to write is never admitted: the CPU would read up to a tick old bytes.
//!
//! `VICTORY_VRAM_SHADOW_WIDE_MORE=1` (off) adds [`MORE`]: programs whose ranges gain little or stand beside ranges the CPU reads.
//!
//! `VICTORY_VRAM_SHADOW_ATOMICS=1` (off) adds [`ATOMICS`], the counters longer than 1 KiB, and counts read-back sightings (`read_back.rs`).
//!
//! Counters `vram_shadow.wide.{read_back,sighted_once,refused,broke}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::raybin::var;
use super::read_back::Book;

/// Shadow mask vtable offsets, precision volume, and the particle lists that lie between the read-back statistics of the particle system.
const MORE: &str = "92392312:16,9dbcf498:16,a0cd7031:4,a1272cea:16,af31d0ca:16";
/// The programs that add to counters in blocks longer than 1 KiB, each with a limit under its next longer range (result-271.md).
///
/// `8301c3da` PreRenderSprite: 6,144 and 12,288 bytes, three atomics a wave in 52 dispatches a frame. `2f302729`, `88fdebee`, `7428c920`: the
/// 2,048 bytes of particle counts, one add a wave in 136 dispatches (the 14,336 bytes `2f302729` also adds to are read by the CPU: over the
/// limit). The emit counts beside them (2,048 bytes, `5ead1561` and three more) are left out: in video memory in w308, their writers were no faster.
const ATOMICS: &str = "8301c3da:12,2f302729:2,88fdebee:2,7428c920:2";
/// A range that broke the seal this often is not tried again.
const BREAKS: u32 = 2;

static READ_BACK: Mutex<Book> = Mutex::new(Book::new());
static BROKE: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// `(prefix, longest range in bytes)`, sorted; a prefix named twice keeps the longer one.
fn parse(list: &str, default_kib: u64) -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = list
        .split(',')
        .filter_map(|e| {
            let (hash, kib) = match e.trim().split_once(':') {
                Some((h, k)) => (h, k.trim().parse().ok()?),
                None => (e.trim(), default_kib),
            };
            let hash = hash.trim().to_ascii_lowercase();
            (!hash.is_empty() && kib > 0).then(|| (hash, u64::min(kib << 10, super::steady::SMALL_MAX)))
        })
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    v.dedup_by(|b, a| a.0 == b.0);
    v
}

fn on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// `VICTORY_VRAM_SHADOW_ATOMICS`.
pub(super) fn atomics() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| on("VICTORY_VRAM_SHADOW_ATOMICS"))
}

/// The list with what the switches add; an empty one stays empty (no wide range at all).
fn joined(mut list: String, more: bool, atomics: bool) -> String {
    if !list.trim().is_empty() {
        for (_, l) in [(more, MORE), (atomics, ATOMICS)].into_iter().filter(|(on, _)| *on) {
            list = format!("{list},{l}");
        }
    }
    list
}

fn list() -> &'static [(String, u64)] {
    static V: OnceLock<Vec<(String, u64)>> = OnceLock::new();
    V.get_or_init(|| {
        let s = joined(var("VICTORY_VRAM_SHADOW_WIDE_KERNELS").unwrap_or_default(), on("VICTORY_VRAM_SHADOW_WIDE_MORE"), atomics());
        parse(&s, super::knob("VICTORY_VRAM_SHADOW_WIDE_MAX_KIB", 4))
    })
}

fn max_in(list: &[(String, u64)], hash: &str) -> u64 {
    list.iter().filter(|(p, _)| hash.starts_with(p.as_str())).map(|(_, n)| *n).max().unwrap_or(0)
}

/// The longest small range of this program; 0: none but the counters'.
pub(super) fn max_of(hash: &str) -> u64 {
    max_in(list(), hash)
}

/// The longest of any program; 0 without a list.
pub(super) fn cap() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| list().iter().map(|(_, n)| *n).max().unwrap_or(0))
}

/// A program whose output the CPU reads writes `[start, start + len)` in `frame` (`u64::MAX`: not known). Whether the next frame's note still
/// matters: the range is not settled yet.
pub(super) fn note_read_back(start: u64, len: u64, frame: u64) -> bool {
    READ_BACK.lock().note(start, start + len, frame, atomics())
}

/// Whether the wide range must stay where it is: the CPU reads bytes of it, or its move cannot be sealed.
pub(super) fn refused(start: u64, len: u64) -> bool {
    let no = READ_BACK.lock().holds(start, start + len) || gave_up(start);
    REFUSED.fetch_add(u64::from(no), Relaxed);
    no
}

/// Whether the seal of the range broke too often to be tried again.
pub(super) fn gave_up(start: u64) -> bool {
    BROKE.lock().iter().any(|&(s, n)| s == start && n >= BREAKS)
}

/// Tests: both books empty (they are bounded, and a full one refuses every range).
#[cfg(test)]
pub(super) fn test_reset() {
    *READ_BACK.lock() = Book::new();
    BROKE.lock().clear();
}

/// The seal of a move broke.
pub(super) fn broke(start: u64) {
    let mut b = BROKE.lock();
    match b.iter_mut().find(|(s, _)| *s == start) {
        Some((_, n)) => *n += 1,
        None => b.push((start, 1)),
    }
}

/// Whether the move of a watched range is sealed (`VICTORY_SHADOW_SEAL`: the wide ones, `all`, `0` = none).
pub(super) fn sealed(wide: bool) -> bool {
    static V: OnceLock<(bool, bool)> = OnceLock::new();
    let (all, on) = *V.get_or_init(|| {
        let v = std::env::var("VICTORY_SHADOW_SEAL").unwrap_or_default();
        (v.trim() == "all", v.trim() != "0")
    });
    all || on && wide
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    let (settled, once) = READ_BACK.lock().counts();
    for (n, v) in [("read_back", settled), ("sighted_once", once), ("refused", REFUSED.load(Relaxed)), ("broke", BROKE.lock().iter().map(|(_, n)| u64::from(*n)).sum())] {
        out.push((format!("vram_shadow.wide.{n}"), v));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_has_its_own_longest_range() {
        let l = parse(" D840C795 ,1436802b:16,e6885664:64,bad:x,:4,1436802b:8", 4);
        assert_eq!(l, [("1436802b".to_string(), 16 << 10), ("d840c795".into(), 4 << 10), ("e6885664".into(), 32 << 10)]);
        assert_eq!(max_in(&l, "1436802b00000000"), 16 << 10);
        assert_eq!(max_in(&l, "d840c79500000000"), 4 << 10);
        assert_eq!(max_in(&l, "0000000000000001"), 0);
    }

    #[test]
    fn no_listed_program_is_a_read_back_one() {
        for l in [super::super::counters::WIDE_KERNELS, MORE, ATOMICS] {
            let l = parse(l, 4);
            assert!(!l.is_empty() && l.iter().all(|(h, n)| h.len() == 8 && !super::super::steady::reads_back(h) && *n <= 32 << 10));
        }
    }

    #[test]
    fn the_counters_come_with_their_switch_and_stop_short_of_what_the_cpu_reads() {
        let base = super::super::counters::WIDE_KERNELS;
        let of = |more, atomics| parse(&joined(base.to_owned(), more, atomics), 4);
        assert_eq!(of(false, false), parse(base, 4));
        let l = of(false, true);
        for (hash, own, next) in [
            ("8301c3da", 12_288, 55_808),
            ("2f302729", 2048, 14_336),
            ("88fdebee", 2048, 409_600),
            ("7428c920", 2048, 4_915_200),
        ] {
            assert_eq!(max_in(&of(false, false), hash), 0);
            assert!((own..next).contains(&max_in(&l, hash)), "{hash}");
        }
        assert_eq!(l.len(), of(false, false).len() + 4);
        // The other programs keep their limits, and an emptied list stays empty.
        assert_eq!(max_in(&l, "d840c795"), 4 << 10);
        assert!(joined(String::new(), true, true).is_empty());
    }

    #[test]
    fn what_the_cpu_reads_and_what_broke_the_seal_twice_stay() {
        let (r, n) = (0x7e60_0000_0000u64, 2048u64);
        assert!(!note_read_back(r + 1024, n, u64::MAX));
        assert!(refused(r, n), "it overlaps one");
        assert!(!refused(r - 1024, n), "it ends where that one starts");
        let b = 0x7e60_0010_0000;
        broke(b);
        assert!(!refused(b, n));
        broke(b);
        assert!(refused(b, n));
    }
}
