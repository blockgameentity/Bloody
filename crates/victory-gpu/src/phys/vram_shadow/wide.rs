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
//! Counters `vram_shadow.wide.{read_back,refused,broke}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::raybin::var;

/// Shadow mask vtable offsets, precision volume, and the particle lists that lie between the read-back statistics of the particle system.
const MORE: &str = "92392312:16,9dbcf498:16,a0cd7031:4,a1272cea:16,af31d0ca:16";
/// Read-back ranges kept; past it no wide range is admitted at all.
const BOOK_MOST: usize = 256;
/// A range that broke the seal this often is not tried again.
const BREAKS: u32 = 2;

static READ_BACK: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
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

fn list() -> &'static [(String, u64)] {
    static V: OnceLock<Vec<(String, u64)>> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = var("VICTORY_VRAM_SHADOW_WIDE_KERNELS").unwrap_or_default();
        if !s.trim().is_empty() && std::env::var_os("VICTORY_VRAM_SHADOW_WIDE_MORE").is_some_and(|v| v == "1") {
            s = format!("{s},{MORE}");
        }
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

/// A program whose output the CPU reads writes `[start, start + len)`.
pub(super) fn note_read_back(start: u64, len: u64) {
    let mut b = READ_BACK.lock();
    if b.len() <= BOOK_MOST && !b.contains(&(start, start + len)) {
        b.push((start, start + len));
    }
}

/// Whether the wide range must stay where it is: the CPU reads bytes of it, or its move cannot be sealed.
pub(super) fn refused(start: u64, len: u64) -> bool {
    let no = {
        let b = READ_BACK.lock();
        b.len() > BOOK_MOST || b.iter().any(|&(s, e)| s < start + len && start < e)
    } || BROKE.lock().iter().any(|&(s, n)| s == start && n >= BREAKS);
    REFUSED.fetch_add(u64::from(no), Relaxed);
    no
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
    for (n, v) in [("read_back", READ_BACK.lock().len() as u64), ("refused", REFUSED.load(Relaxed)), ("broke", BROKE.lock().iter().map(|(_, n)| u64::from(*n)).sum())] {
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
        for l in [super::super::counters::WIDE_KERNELS, MORE] {
            let l = parse(l, 4);
            assert!(!l.is_empty() && l.iter().all(|(h, n)| h.len() == 8 && !super::super::steady::reads_back(h) && *n <= 32 << 10));
        }
    }

    #[test]
    fn what_the_cpu_reads_and_what_broke_the_seal_twice_stay() {
        let (r, n) = (0x7e60_0000_0000u64, 2048u64);
        note_read_back(r + 1024, n);
        assert!(refused(r, n), "it overlaps one");
        assert!(!refused(r - 1024, n), "it ends where that one starts");
        let b = 0x7e60_0010_0000;
        broke(b);
        assert!(!refused(b, n));
        broke(b);
        assert!(refused(b, n));
    }
}
