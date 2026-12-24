use super::*;
use crate::phys::PhysRun;

const G: u64 = GRANULE;
const VA: u64 = 0x40_0000_0000;

fn run(va: u64, pages: u64, backing: u64, first: u64, fd: i32) -> PhysRun {
    PhysRun { va, offset: first * G, len: pages * G, backing, fd, size: 1 << 40, keep: std::sync::Arc::new(()) }
}

/// Pages 0..8 of backing 1 at `VA`, page `i` at `VA + i * G`.
fn view(n: u64) -> Vec<(u64, Option<PageKey>)> {
    (0..n).map(|i| (VA + i * G, Some((1, i)))).collect()
}

#[test]
fn the_pages_of_a_view_follow_its_runs() {
    let runs = [run(VA, 2, 1, 5, 3), run(VA + 2 * G, 1, 9, 0, 3), run(VA + 4 * G, 1, 2, 7, -1)];
    let at = |va: u64| runs.iter().find(|r| r.va <= va && va < r.va + r.len).cloned();
    let keys: Vec<_> = pages(VA + 100, 5 * G, at).into_iter().map(|p| p.1).collect();
    // Two pages of one run, another backing, a hole, a run with no descriptor, and the page the tail reaches into.
    assert_eq!(keys, [Some((1, 5)), Some((1, 6)), Some((9, 0)), None, None, None]);
    assert_eq!(pages(VA, G, at).len(), 1);
    assert!(pages(VA, 0, at).is_empty());
}

#[test]
fn one_page_the_promoter_refuses_dooms_the_gap_and_a_free_gap_is_promoted() {
    let no = |_| false;
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let v = view(8);
    assert!(!gap_refused(&reg, &v, 10, no), "nothing in the way: promote");
    reg.insert_tile((1, 3), 0, &[VA + 3 * G], false);
    assert!(!gap_refused(&reg, &v, 10, no));
    // Cooling until frame 40, then free again.
    reg.demote_page_hold((1, 3), 40);
    assert!(gap_refused(&reg, &v, 10, no) && !gap_refused(&reg, &v, 40, no));
    // Other places that say no; only a page that is no tile yet is asked about.
    assert!(gap_refused(&reg, &v, 40, |va| va == VA + 7 * G));
    reg.insert_tile((1, 7), 0, &[VA + 7 * G], false);
    assert!(!gap_refused(&reg, &v, 40, |va| va == VA + 7 * G));
    let banned = (1, 0);
    reg.mark_host(banned);
    assert!(gap_refused(&reg, &v, 40, no) && !gap_refused(&reg, &v[1..], 40, no));
    reg.exclude_va_range(VA + 5 * G, G);
    assert!(gap_refused(&reg, &v[1..], 40, no) && !gap_refused(&reg, &v[1..5], 40, no));
    assert!(gap_refused(&reg, &[(VA + 90 * G, None)], 40, no), "no backing");
}

/// Exactly what the promoter's scan would take is what the check lets through: same predicates on random books.
#[test]
fn the_check_agrees_with_what_a_promotion_would_leave_uncovered() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let (mut closed, mut stayed) = (0, 0);
    for _ in 0..500 {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        for i in 0..8 {
            match rnd(14) {
                0 => reg.mark_host((1, i)),
                1 => drop(reg.exclude_va_range(VA + i * G, G)),
                2 | 3 => {
                    reg.insert_tile((1, i), 0, &[VA + i * G], false);
                    reg.demote_page_hold((1, i), 5 + rnd(10));
                }
                4..=7 => drop(reg.insert_tile((1, i), 0, &[VA + i * G], false)),
                _ => {}
            }
        }
        let doomed = gap_refused(&reg, &view(8), 10, |_| false);
        for i in 0..8 {
            if reg.owner(VA + i * G).is_none() && !reg.is_host_or_cooling((1, i), 10) && !reg.is_va_excluded(VA + i * G) {
                reg.insert_tile((1, i), 0, &[VA + i * G], false);
            }
        }
        let whole = (0..8).all(|i| reg.owner(VA + i * G).is_some());
        assert_eq!(doomed, !whole);
        if whole { closed += 1 } else { stayed += 1 }
    }
    assert!(closed > 50 && stayed > 50, "{closed} {stayed}");
}

#[test]
fn a_cooling_view_is_told_by_its_most_lasting_page() {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let tally = |reg: &TileRegistry<u32>, now: u64| {
        let mut t = Tally::default();
        for (va, key) in view(8) {
            t[page_state(reg, va, key, now) as usize] += 1;
        }
        t
    };
    let name = |t: &Tally| VERDICT_NAMES[verdict(t)];
    for i in 0..4 {
        reg.insert_tile((1, i), 0, &[VA + i * G], false);
    }
    // Page 0 stays a tile; 1 is held; 2 quarantined.
    reg.demote_page_hold((1, 1), 100);
    reg.demote_page_hold((1, 2), 100);
    reg.quarantine_pages(&[(1, 2)], 100, 0, 10, 64);
    let t = tally(&reg, 10);
    assert_eq!((t[Page::Tile as usize], t[Page::Held as usize], t[Page::Quarantine as usize], t[Page::Open as usize]), (2, 1, 1, 4));
    assert_eq!(name(&t), "collateral");
    // The CPU wrote page 3.
    reg.demote_page_cooldown((1, 3), 10, 30, 3, false);
    reg.mark_cpu_struck((1, 3));
    let t = tally(&reg, 11);
    assert_eq!((t[Page::Cpu as usize], name(&t)), (1, "cpu"));
    reg.mark_host((1, 5));
    assert_eq!(name(&tally(&reg, 11)), "banned");
    reg.exclude_va_range(VA + 6 * G, G);
    let t = tally(&reg, 11);
    assert_eq!((t[Page::Never as usize], name(&t)), (1, "never"));
    assert_eq!(t.iter().sum::<u64>(), 8, "every page once");
}

#[test]
fn coverable_seam_edge_is_exempted_while_interior_or_uncoverable_edges_remain_doomed() {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let start = VA + 0x200;
    let len = 3 * G + 0x200; // pages 0, 1, 2, 3; 0 and 3 are seam edges
    let align_pages: Vec<(u64, Option<(PageKey, bool)>)> = (0..4).map(|i| (VA + i * G, Some(((1, i), true)))).collect();

    // Cool seam edge page 0 until frame 40, while interior pages 1..3 are open: seam exemption saves the view.
    reg.insert_tile((1, 0), 0, &[VA], false);
    reg.demote_page_hold((1, 0), 40);
    let seam_ok = |r: &TileRegistry<u32>, va: u64, k: PageKey, aligned: bool| {
        crate::phys::vram_tiles::seam::coverable_edge(
            start,
            len,
            va,
            aligned,
            false,
            r.is_va_excluded(va),
            r.is_view_rejected(k),
            false,
        )
    };
    let no = |_: u64| false;
    let (refused, edges, new_edges) = check_gap_chunk(&reg, &align_pages, 10, &no, &seam_ok);
    assert!(!refused);
    assert_eq!((edges, new_edges), (1, 1));

    // Cooling an interior page (page 2) is NOT a seam edge -> doomed.
    reg.insert_tile((1, 2), 0, &[VA + 2 * G], false);
    reg.demote_page_hold((1, 2), 40);
    let (refused, _, _) = check_gap_chunk(&reg, &align_pages, 10, &no, &seam_ok);
    assert!(refused, "interior cooling page must still fail precheck");

    // Unaligned backing offset or excluded/elsewhere-blocked seam edge -> doomed.
    let mut reg2: TileRegistry<u32> = TileRegistry::default();
    reg2.insert_tile((1, 0), 0, &[VA], false);
    reg2.demote_page_hold((1, 0), 40);
    let mut unaligned = align_pages.clone();
    unaligned[0] = (VA, Some(((1, 0), false)));
    assert!(check_gap_chunk(&reg2, &unaligned, 10, &no, &seam_ok).0);
    assert!(check_gap_chunk(&reg2, &align_pages, 10, &|va| va == VA, &seam_ok).0);
}

