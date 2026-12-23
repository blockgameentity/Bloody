use super::*;
use victory_devmem::vram_tiles::TileRegistry;

const G: u64 = GRANULE;
const WIN: u64 = 16 * G;

#[test]
fn only_the_cpu_and_the_texture_maker_start_a_quarantine() {
    assert!(causes_quarantine(DemotePolicy::FaultCooldown));
    assert!(causes_quarantine(DemotePolicy::MixedCooldown));
    assert!(causes_quarantine(DemotePolicy::TextureCooldown(2)));
    for p in [DemotePolicy::NoBan, DemotePolicy::Written, DemotePolicy::MarkHost, DemotePolicy::MixedHold(9)] {
        assert!(!causes_quarantine(p), "collateral and read-backs are not causes");
    }
}

#[test]
fn aliases_name_their_windows_once() {
    let a = [5 * WIN + 3 * G, 5 * WIN + 4 * G, 2 * WIN, 5 * WIN];
    assert_eq!(windows_of(&a, WIN), vec![2 * WIN, 5 * WIN]);
    assert!(windows_of(&[], WIN).is_empty());
}

#[test]
fn a_quarantine_ends_on_the_grid_and_never_early() {
    assert_eq!(until(100, 1200), 1344, "1300 up to a multiple of 64");
    assert_eq!(until(0, 64), 64);
    assert_eq!(until(1, 63), 64);
    assert!(until(12345, 700) >= 12345 + 700);
    assert_eq!(until(u64::MAX - 3, 1200), u64::MAX, "saturates");
}

#[test]
fn the_keys_of_a_window_are_its_backed_granules() {
    // Granules 3 and 4 of window 1 have no run (a hole); two granules show the same backing page.
    let key_of = |va: u64| {
        let g = va / G;
        match g {
            19 | 20 => None,
            21 | 22 => Some((7, 100)),
            _ => Some((7, g)),
        }
    };
    let keys = keys_of(&[WIN], WIN, key_of);
    assert_eq!(keys.len(), 16 - 2 - 1, "two holes, two granules of one page");
    assert!(keys.contains(&(7, 100)) && !keys.contains(&(7, 19)) && keys.windows(2).all(|w| w[0] < w[1]));
}

/// The title writes every promoted page of a ring each frame (as it goes: a fault a frame after the making);
/// the promoter promotes `per_frame` pages a frame in address order. A fault demotes with the real fault cooldown
/// (30 frames, 3 strikes). `quarantine`: the window of a fault is held for 1200 frames the frame after (the
/// promoter's `apply`); `fast_ban`: a tile that faults at most 8 frames after its making is banned at that fault.
/// Returns (faults, pages promoted, pages banned, live tiles at the end).
fn simulate(quarantine: bool, fast_ban: bool, pages: u64, per_frame: u64, run_frames: u64) -> (u64, u64, u64, u64) {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let (mut faults, mut promoted) = (0u64, 0u64);
    let mut born: std::collections::HashMap<u64, u64> = Default::default();
    let mut queued: Vec<u64> = Vec::new(); // window starts, in pages
    let win_pages = WIN / G;
    for frame in 0..run_frames {
        // The promoter: apply the queued quarantine, then promote.
        for w in std::mem::take(&mut queued) {
            let keys: Vec<PageKey> = (w..w + win_pages).map(|p| (1, p)).collect();
            reg.hold_pages(&keys, until(frame, 1200));
        }
        let mut left = per_frame;
        for p in 0..pages {
            if left == 0 {
                break;
            }
            let key = (1, p);
            if reg.get(key).is_some() || reg.is_host_or_cooling(key, frame) {
                continue;
            }
            reg.insert_tile(key, 0, &[p * G], false);
            born.insert(p, frame);
            promoted += 1;
            left -= 1;
        }
        // The title: writes every live tile.
        for p in 0..pages {
            let key = (1, p);
            if reg.get(key).is_some() {
                faults += 1;
                let strikes = if fast_ban && frame - born[&p] < 8 { 0 } else { 3 };
                reg.demote_page_cooldown(key, frame, 30, strikes, false).unwrap();
                if quarantine {
                    let w = p / win_pages * win_pages;
                    if !queued.contains(&w) {
                        queued.push(w);
                    }
                }
            }
        }
    }
    let banned = (0..pages).filter(|&p| reg.is_host((1, p))).count() as u64;
    let live = (0..pages).filter(|&p| reg.get((1, p)).is_some()).count() as u64;
    (faults, promoted, banned, live)
}

#[test]
fn the_faults_of_a_ring_the_title_writes_every_frame_fall_with_quarantine_and_fast_ban() {
    // 256 pages (16 windows), 4 promoted a frame; a long run (~10 min at 8 fps) and a window of the first 1500 frames.
    let run = |q, f, frames| simulate(q, f, 256, 4, frames);
    let (plain, quarantine, ban, both) = (run(false, false, 6000), run(true, false, 1500), run(false, true, 6000), run(true, true, 6000));
    eprintln!("faults/promoted/banned/live: plain {plain:?}, quarantine (1500 frames) {quarantine:?}, ban {ban:?}, both {both:?}");
    // The old policy: every page faults four times (three cooldowns, then the ban) inside ~210 frames and ends banned.
    assert_eq!((plain.0, plain.2), (4 * 256, 256));
    // Quarantine alone: the same four faults a page, but the siblings of a fault wait, so a 1500-frame window sees
    // far fewer of them (the title's thread stalls on fewer faults a second).
    assert!(quarantine.0 * 3 <= plain.0, "{quarantine:?} against {plain:?}");
    // Fast ban alone: one fault a page, then it is banned.
    assert_eq!((ban.0, ban.2, ban.3), (256, 256, 0));
    // Both: one fault a page, and the banned ring is never promoted again.
    assert_eq!((both.0, both.1, both.2, both.3), (256, 256, 256, 0));
}

#[test]
fn a_page_written_once_in_a_while_keeps_its_strikes_and_is_not_banned_by_the_fast_rule() {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    // A tile made at frame 0 and faulted at frame 500: age 500, not fast, strike 1 (a cooldown, no ban).
    reg.insert_tile((1, 0), 0, &[0], false);
    reg.demote_page_cooldown((1, 0), 500, 30, 3, false).unwrap();
    assert!(!reg.is_host((1, 0)));
    assert_eq!(reg.cooldown_until((1, 0)), Some(530));
    // Zero strikes allowed is a ban at the first fault.
    reg.insert_tile((1, 1), 0, &[G], false);
    reg.demote_page_cooldown((1, 1), 3, 30, 0, false).unwrap();
    assert!(reg.is_host((1, 1)));
}

#[test]
fn pages_the_cpu_leaves_alone_are_promoted_through_a_quarantine_elsewhere() {
    // A quarantined window next to untouched ones: their pages keep being promoted.
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let keys: Vec<PageKey> = (0..16).map(|p| (1, p)).collect();
    reg.hold_pages(&keys, until(10, 1200));
    assert!((0..16).all(|p| reg.is_host_or_cooling((1, p), 1000)));
    assert!((16..32).all(|p| !reg.is_host_or_cooling((1, p), 1000)));
    assert!((0..16).all(|p| !reg.is_host_or_cooling((1, p), until(10, 1200))), "and it ends");
}

/// What `apply` costs the promoter: 4,096 queued windows (the queue's cap, 4 GiB of address space) against a
/// registry with 60,000 live tiles. Printed, asserted generously.
#[test]
fn bench_the_cost_of_applying_a_full_quarantine_queue() {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    for p in 0..60_000u64 {
        reg.insert_tile((1, p * 3), 0, &[p * 3 * G], false); // every third page of backing 1 is a tile
    }
    let windows: Vec<u64> = (0..QUEUE_MAX as u64).map(|w| w * WIN).collect();
    let started = std::time::Instant::now();
    let keys = keys_of(&windows, WIN, |va| Some((1, va / G)));
    let t_keys = started.elapsed();
    let started = std::time::Instant::now();
    let held = reg.hold_pages(&keys, until(100, 1200));
    let t_hold = started.elapsed();
    eprintln!("quarantine apply: {} windows, {} keys in {t_keys:?}, {held} pages held in {t_hold:?}", windows.len(), keys.len());
    assert_eq!(keys.len(), QUEUE_MAX * 16);
    assert_eq!(held, QUEUE_MAX * 16 - (QUEUE_MAX * 16).div_ceil(3), "all but the live tiles (every third page) are held");
    assert!(t_keys + t_hold < std::time::Duration::from_millis(500));
}

#[test]
fn the_fast_ban_needs_no_hot_first_promotion() {
    // `VICTORY_VRAM_PROMOTE_HOT` is not set here, as in w208 (`fast_banned` 0 with 2,171 demote answers).
    assert!(!enabled(), "no hot-first promotion in this process");
    let before = FAST_BANNED.load(Relaxed);
    assert!(fast_ban(0) && fast_ban(fast_ban_frames() - 1), "a page the CPU faults right after its making is banned");
    assert!(!fast_ban(fast_ban_frames()) && !fast_ban(5000), "a page written once in a while keeps its strikes");
    assert_eq!(FAST_BANNED.load(Relaxed), before + 2);
}

#[test]
fn a_fixed_length_holds_every_window_alike_and_remembers_none() {
    let mut book = BTreeMap::new();
    assert_eq!(plan(&mut book, &[WIN, 3 * WIN], 100, 1200, 1200), BTreeMap::from([(1344, vec![WIN, 3 * WIN])]));
    assert!(book.is_empty());
}

#[test]
fn a_window_starts_short_and_only_one_that_relapses_reaches_the_full_length() {
    let mut book = BTreeMap::new();
    let first = plan(&mut book, &[WIN, 3 * WIN], 100, FIRST_FRAMES, 1200);
    assert_eq!(first, BTreeMap::from([(until(100, FIRST_FRAMES), vec![WIN, 3 * WIN])]));
    // WIN faults again as soon as it is free, over and over; the other window never does.
    let mut now = until(100, FIRST_FRAMES);
    for _ in 0..6 {
        now = *plan(&mut book, &[WIN], now + 1, FIRST_FRAMES, 1200).first_key_value().unwrap().0;
    }
    let ends = plan(&mut book, &[WIN, 3 * WIN], now + 1, FIRST_FRAMES, 1200);
    let end_of = |w| *ends.iter().find(|(_, ws)| ws.contains(&w)).unwrap().0;
    assert_eq!(end_of(WIN), until(now + 1, 1200), "the old length");
    assert_eq!(end_of(3 * WIN), until(now + 1, FIRST_FRAMES), "well for long: a first quarantine again");
}

#[test]
fn a_full_book_forgets_and_never_holds_longer() {
    let mut book: BTreeMap<u64, Episode> =
        (0..WINDOWS_MAX as u64).map(|w| (w * WIN, Episode { last: 0, until: 50, repeats: 9 })).collect();
    let ends = plan(&mut book, &[WIN], 100, FIRST_FRAMES, 1200);
    assert_eq!(ends.keys().copied().collect::<Vec<_>>(), vec![until(100, FIRST_FRAMES)]);
    assert_eq!(book.len(), 1);
}
