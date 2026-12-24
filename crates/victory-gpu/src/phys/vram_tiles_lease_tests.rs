use super::sweep::Swept;
use super::*;
use victory_devmem::vram_tiles::TileRegistry;

type Reg = TileRegistry<u32>;
const P: u64 = GRANULE;
const L: (u64, bool) = (64, true);
const CAP: usize = 1 << 16;

fn va(p: u64) -> u64 {
    0x7000_0000 + p * P
}

fn key_of(a: u64) -> Option<PageKey> {
    Some((1, (a - 0x7000_0000) / P))
}

fn keys(r: std::ops::Range<u64>) -> Vec<PageKey> {
    r.map(|p| (1, p)).collect()
}

/// A fallback of pages `r`: booked, quarantined, its tiles (and the joined ones) demoted. Returns the joined pages.
fn fall(l: &Leases, reg: &mut Reg, r: std::ops::Range<u64>, until: u64, root: bool, now: u64) -> Vec<PageKey> {
    let mut k = keys(r.clone());
    let joined = l.admit(va(r.start), (r.end - r.start) * P, &k, until, root, now, L);
    k.extend(&joined);
    reg.quarantine_pages(&k, until, now, now, CAP);
    for k in k {
        reg.demote_page_hold(k, until);
    }
    joined
}

fn tiles(reg: &mut Reg, r: std::ops::Range<u64>) {
    for p in r {
        reg.insert_tile((1, p), 0, &[va(p)], false);
    }
}

fn touch(l: &Leases, r: std::ops::Range<u64>, now: u64) {
    l.touch(va(r.start), (r.end - r.start) * P, now);
}

fn cools(reg: &Reg, p: u64, now: u64) -> bool {
    reg.is_host_or_cooling((1, p), now)
}

#[test]
fn a_view_nobody_uses_gives_its_pages_back_and_a_used_one_keeps_them() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    tiles(&mut reg, 0..20);
    fall(&l, &mut reg, 0..8, 1000, true, 100);
    fall(&l, &mut reg, 10..18, 1000, true, 100);
    assert_eq!(l.len(), 2);
    touch(&l, 10..18, 150);
    assert_eq!(l.sweep(&mut reg, 160, 64, CAP, key_of), Swept::default(), "both leases run");
    let s = l.sweep(&mut reg, 170, 64, CAP, key_of);
    assert_eq!((s.dropped, s.freed), (1, 8));
    assert!((0..8).all(|p| !cools(&reg, p, 170)) && (10..18).all(|p| cools(&reg, p, 170)));
    // A view that only starts in the same page or is one page longer is another view.
    touch(&l, 10..17, 200);
    assert_eq!(l.sweep(&mut reg, 230, 64, CAP, key_of).dropped, 1);
}

#[test]
fn a_page_two_views_share_stays_until_the_last_of_them_is_gone() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    fall(&l, &mut reg, 0..5, 1000, true, 100);
    // Held for longer, by a view that goes first: page 4 falls back to what the other one needs.
    fall(&l, &mut reg, 4..9, 2000, true, 110);
    for now in [150, 200] {
        touch(&l, 0..5, now);
    }
    let s = l.sweep(&mut reg, 200, 64, CAP, key_of);
    assert_eq!((s.dropped, s.freed), (1, 4), "pages 5..9");
    assert!(cools(&reg, 4, 999) && !cools(&reg, 4, 1000) && !cools(&reg, 5, 200));
    assert_eq!(l.sweep(&mut reg, 300, 64, CAP, key_of).freed, 5);
}

#[test]
fn a_collateral_view_goes_with_its_root_even_while_it_is_used() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    // The root 0..3; 2..6 is mixed because of page 2, 5..9 because of page 5.
    fall(&l, &mut reg, 0..3, 1000, true, 100);
    fall(&l, &mut reg, 2..6, 1000, false, 110);
    fall(&l, &mut reg, 5..9, 1000, false, 120);
    for now in [150, 180] {
        touch(&l, 0..3, now.min(150));
        touch(&l, 2..6, now);
        touch(&l, 5..9, now);
    }
    assert_eq!(l.sweep(&mut reg, 200, 64, CAP, key_of), Swept::default(), "the root is used");
    touch(&l, 5..9, 220);
    touch(&l, 2..6, 220);
    let s = l.sweep(&mut reg, 220, 64, CAP, key_of);
    assert_eq!((s.dropped, s.unrooted, s.freed), (1, 2, 9), "nothing blocks the chain any more");
}

#[test]
fn a_strike_of_the_cpu_outlasts_the_lease_and_roots_the_views_over_it() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    tiles(&mut reg, 0..6);
    reg.demote_page_cooldown((1, 0), 100, 600, 3, false);
    fall(&l, &mut reg, 0..3, 1000, true, 100);
    fall(&l, &mut reg, 0..6, 1000, false, 100);
    touch(&l, 0..6, 180);
    let s = l.sweep(&mut reg, 200, 64, CAP, key_of);
    assert_eq!((s.dropped, s.unrooted, s.freed), (1, 0, 0), "the longer view is still over the struck page");
    let s = l.sweep(&mut reg, 260, 64, CAP, key_of);
    assert_eq!((s.dropped, s.freed), (1, 5));
    assert!(cools(&reg, 0, 699) && !cools(&reg, 0, 700), "the strike's own 600 frames");
}

#[test]
fn a_dropped_view_that_comes_back_in_its_hold_gets_a_longer_lease() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    let mut now = 100;
    let mut idle = Vec::new();
    for _ in 0..7 {
        fall(&l, &mut reg, 0..4, 100_000, true, now);
        let from = now;
        while l.sweep(&mut reg, now, 64, CAP, key_of).dropped == 0 {
            now += 1;
        }
        idle.push(now - from);
    }
    assert_eq!(idle, [65, 129, 257, 513, 1025, 1025, 1025]);
}

#[test]
fn a_used_view_that_can_never_be_whole_is_held_on_and_let_go_when_the_ban_ends_or_it_does() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    reg.mark_host((1, 0));
    fall(&l, &mut reg, 0..4, 160, true, 100);
    fall(&l, &mut reg, 3..8, 160, false, 100);
    for now in (100..3000).step_by(16) {
        touch(&l, 0..4, now);
        touch(&l, 3..8, now);
        l.sweep(&mut reg, now, 64, CAP, key_of);
        reg.sweep_quarantine(now);
        reg.has_expired_cooldown(now);
        assert!((1..8).all(|p| cools(&reg, p, now)), "frame {now}");
    }
    let mut now = 3000;
    while (1..8).any(|p| cools(&reg, p, now)) {
        l.sweep(&mut reg, now, 64, CAP, key_of);
        now += 16;
    }
    assert!(now <= 3000 + 96, "not used: {now}");
}

#[test]
fn a_fallback_takes_the_used_views_over_its_pages_along_and_leaves_the_others() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    // Three views fell back once; their holds are over and all are tiles again.
    fall(&l, &mut reg, 0..4, 128, true, 100);
    fall(&l, &mut reg, 3..8, 128, false, 100);
    fall(&l, &mut reg, 7..12, 128, false, 100);
    fall(&l, &mut reg, 11..16, 128, false, 100);
    fall(&l, &mut reg, 20..24, 128, false, 100);
    reg.sweep_quarantine(1000);
    reg.has_expired_cooldown(1000);
    tiles(&mut reg, 0..24);
    for r in [3..8, 7..12, 20..24] {
        touch(&l, r, 990);
    }
    let joined = fall(&l, &mut reg, 0..4, 1200, true, 1000);
    assert_eq!(joined, keys(4..12), "the chain, not the unused 11..16 nor the unconnected 20..24");
    assert!((0..12).all(|p| cools(&reg, p, 1199)) && (12..24).all(|p| !cools(&reg, p, 1000)));
    // Joined views are held for the root's sake: they go when it does.
    for r in [3..8, 7..12] {
        touch(&l, r, 1070);
    }
    let s = l.sweep(&mut reg, 1070, 64, CAP, key_of);
    assert_eq!((s.dropped, s.unrooted, s.freed), (1, 2, 12));
}

#[test]
fn the_book_is_bounded_and_touch_is_free_when_it_is_empty() {
    let l = Leases::new();
    l.touch(va(0), P, 5);
    assert_eq!(l.seats[pair_of(id_of(va(0), va(1)))].seen.load(Relaxed), 0);
    for i in 0..3 * SLOTS as u64 {
        l.admit(va(i * 8), 8 * P, &keys(i * 8..i * 8 + 8), 1000, true, 10, L);
    }
    assert!(l.len() <= SLOTS);
    assert_eq!(l.book.lock().pages, l.len() * 8);
    let big: Vec<PageKey> = keys(0..MAX_VIEW_PAGES as u64 + 1);
    let had = l.len();
    assert!(l.admit(va(0), big.len() as u64 * P, &big, 1000, true, 10, L).is_empty());
    assert!(l.len() <= had, "too big: held as without leases");
    let mut reg = Reg::default();
    l.sweep(&mut reg, 1_000_000, 64, CAP, key_of);
    l.sweep(&mut reg, 1_000_000, 64, CAP, key_of);
    assert_eq!((l.len(), l.book.lock().pages), (0, 0), "forgotten after their holds and the history");
}

/// What one `REG` scope of a sweep costs with w241's book (640 views in one chain, 39k pages), when nothing, everything of its pages, or holds
/// end, against the rule it must meet: no step does more than its pages, and all steps together do all of it.
#[test]
fn bench_steps_and_touch() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    for i in 0..640u64 {
        fall(&l, &mut reg, i * 60..i * 60 + 61, 1000, i % 3 == 0, 100);
    }
    for (what, now, used) in [("idle", 120, true), ("holds ending", 940, true), ("again", 950, true), ("all dropped", 2990, false)] {
        if used {
            (0..640).for_each(|i| touch(&l, i * 60..i * 60 + 61, now));
        }
        let (mut us, mut out) = (Vec::new(), Swept::default());
        loop {
            let t = std::time::Instant::now();
            let more = l.step(&mut reg, now, 1024, CAP, &key_of, &mut out);
            us.push(t.elapsed().as_micros());
            if !more {
                break;
            }
        }
        let (n, all) = (us.len(), us.iter().sum::<u128>());
        us.sort_unstable();
        eprintln!("sweep, {what:<13} {n:3} steps, {all:5} us in all, a step p50 {:3} p99 {:3} max {:3} us; {out:?}", us[n / 2], us[n * 99 / 100], us[n - 1]);
        assert!(n <= 4 * 39_000 / sweep::STEP_PAGES);
    }
    let t = std::time::Instant::now();
    (0..100_000u64).for_each(|i| touch(&l, i % 640 * 60..i % 640 * 60 + 61, 3000 + i / 640));
    eprintln!("touch {} ns", t.elapsed().as_nanos() / 100_000);
}

#[path = "vram_tiles_lease_sim.rs"]
mod sim;

#[test]
fn held_pages_are_the_pages_of_held_views_only() {
    let (l, mut reg) = (Leases::new(), Reg::default());
    assert!(l.held_pages(5, 100).is_empty());
    fall(&l, &mut reg, 0..12, 1000, true, 100);
    fall(&l, &mut reg, 40..52, 110, true, 100);
    for now in [200, 201, 202, 203] {
        let got = l.held_pages(now, 100);
        assert!(!got.is_empty() && got.iter().all(|&a| (va(0)..va(12)).contains(&a)), "{got:?}");
    }
    assert_eq!(l.held_pages(200, 2).len(), 2);
}
