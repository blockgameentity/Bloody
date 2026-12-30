//! `Queue::take_chosen` / `give_back` and the short, hot-first drains (`vram_tiles_hot_order`).
use super::super::hot::Piece;
use super::super::hot::order::{Selection, select};
use super::super::pace::govern::{Governor, Limits};
use super::*;
use victory_devmem::GRANULE;

const W: u64 = 8 << 20;
const PIECE: u64 = 64 << 20;

fn pending(q: &Queue) -> Vec<(u64, u64)> {
    q.pending.iter().map(|(&a, &b)| (a, b)).collect()
}

fn choose(ranges: &[(u64, u64)], hot: &[u64], cursor: u64, cold_turn: bool) -> Selection {
    select(ranges.iter().copied(), |w| u32::from(hot.contains(&w)), PIECE, cursor, cold_turn)
}

fn spans(s: &Selection) -> Vec<(u64, u64)> {
    s.take.iter().map(|p| (p.lo, p.hi)).collect()
}

#[test]
fn a_range_is_cut_only_where_hot_meets_cold() {
    // Windows 2 and 3 are hot; the range begins and ends inside windows.
    let r = (W / 2, 5 * W + W / 4);
    let s = choose(&[r], &[2, 3], 0, false);
    assert_eq!(spans(&s), [(2 * W, 4 * W)], "one piece, no cold one while something is hot");
    assert_eq!((s.hot_backlog, s.cold_backlog), (256, 192 + 160));
    let s = choose(&[r], &[2, 3], 0, true);
    assert_eq!(spans(&s), [(2 * W, 4 * W), (W / 2, 2 * W)], "a cold turn takes some along");
}

#[test]
fn a_view_that_heats_all_its_windows_is_taken_whole() {
    // 30 MiB from the middle of a window: hot windows 4..=8.
    let (lo, hi) = (4 * W + W / 2, 4 * W + W / 2 + (30 << 20));
    let s = choose(&[(0, 20 * W)], &[4, 5, 6, 7, 8], 0, false);
    assert!(s.take.iter().any(|p| p.lo <= lo && p.hi >= hi), "{:x?}", s.take);
}

#[test]
fn hot_pieces_go_by_heat_up_to_the_cap() {
    let ranges = [(0, W), (2 * W, 3 * W), (4 * W, 5 * W), (6 * W, 7 * W), (8 * W, 9 * W), (10 * W, 11 * W)];
    let s = select(ranges.into_iter(), |w| 1 + w as u32, PIECE, 0, false);
    assert_eq!(spans(&s), [(10 * W, 11 * W), (8 * W, 9 * W), (6 * W, 7 * W), (4 * W, 5 * W)], "512 tiles, the hottest first");
}

/// Whatever is cold is reached by a sweep: a range that is asked for again and again at the lowest address does not hold up the others.
#[test]
fn the_cold_sweep_reaches_every_range_although_low_ones_come_back() {
    let mut q = Queue::default();
    q.pending.insert(0, 4 * W);
    q.pending.insert(40 * W, 48 * W);
    q.pending.insert(90 * W, 90 * W + GRANULE);
    let (mut cursor, mut seen_top, mut now) = (0, false, Instant::now());
    for _ in 0..8 {
        let taken = q.take_chosen(|p| {
            let s = select(p.iter().map(|(&a, &b)| (a, b)), |_| 0, PIECE, cursor, false);
            cursor = s.cursor;
            s.take
        });
        assert!(!taken.is_empty(), "a queue that holds something gives something");
        assert!(taken.iter().map(|p| (p.hi - p.lo) / GRANULE).sum::<u64>() <= 256);
        seen_top |= taken.iter().any(|p| p.lo == 90 * W);
        let batch: Vec<_> = taken.iter().map(|p| (p.lo, p.hi - p.lo)).collect();
        q.finish(&batch, now);
        now += RETRY_AFTER;
        q.push(0, 4 * W, now);
    }
    assert!(seen_top);
    assert!(q.pending.keys().all(|&lo| lo < 4 * W), "only what is asked for again is left: {:x?}", q.pending);
}

#[test]
fn a_cursor_inside_a_range_goes_on_there_and_wraps_to_its_beginning() {
    let r = [(0, 4 * W)];
    let s = choose(&r, &[], 3 * W, false);
    assert_eq!(spans(&s), [(3 * W, 4 * W), (0, W * 2)][..1], "what is left of the cap does not hold the next 16 MiB");
    let s = choose(&r, &[], 4 * W, false);
    assert_eq!(spans(&s), [(0, 2 * W)]);
}

#[test]
fn chosen_parts_fly_and_the_rest_stays_pending() {
    let mut q = Queue::default();
    q.pending.insert(0, 6 * W);
    q.pending.insert(9 * W, 10 * W);
    let part = |lo, hi| Piece { lo, hi, heat: 1 };
    let taken = q.take_chosen(|_| vec![part(4 * W, 5 * W), part(W, 2 * W), part(9 * W, 10 * W)]);
    assert_eq!(taken.len(), 3);
    assert_eq!(pending(&q), [(0, W), (2 * W, 4 * W), (5 * W, 6 * W)]);
    let now = Instant::now();
    assert_eq!(q.state_at(W, now), AskState::InFlight);
    assert_eq!(q.state_at(2 * W, now), AskState::Pending);
    // Asking for what flies queues nothing.
    assert_eq!(q.push(W, W, now), Asked::default());
}

#[test]
fn a_drain_that_ran_out_of_time_gives_its_rest_back() {
    let mut q = Queue::default();
    q.pending.insert(0, 6 * W);
    let part = |lo, hi| Piece { lo, hi, heat: 1 };
    q.take_chosen(|_| vec![part(4 * W, 5 * W), part(W, 2 * W)]);
    let now = Instant::now();
    q.finish_with(&[(4 * W, W)], &[false], now, Duration::ZERO);
    assert_eq!(q.give_back(&[(W, W)]), 0);
    assert_eq!(pending(&q), [(0, 4 * W), (5 * W, 6 * W)], "joined again");
    assert_eq!(q.state_at(W, now), AskState::Pending);
    assert_eq!(q.state_at(4 * W, now), AskState::Quiet);
}

/// The worker against a virtual clock. 256 MiB of cold ranges are pending; every 300 ms the title asks for 8 MiB more of them and for a 4 MiB
/// view, which the GPU then reads from host memory each frame until it is a tile *and* its drain ended (its descriptors are stamped again
/// there). That is 640 tiles a second against the ~440 the flat price allows. Returns the mean and the longest wait of a view, and the cold
/// tiles made a second. A tile takes 270 us of work (w240: 13.7 s for 50.5k).
fn waits(new: bool) -> (Duration, Duration, u64) {
    const WORK_US: u64 = 270;
    const VIEW: u64 = 4 << 20;
    let l = Limits { floor: 500, ceil: 2000, faults_s: 100 };
    let run = Duration::from_secs(28);
    let start = Instant::now();
    let mut q = Queue::default();
    // Cold range `j` and view `i` lie in windows of their own, high and low addresses in turn.
    let cold = |j: u64| (j * 53 % 512) * 4 * W;
    for j in 0..32 {
        q.push(cold(j), W, start);
    }
    let view = |i: u64| ((i * 37 % 96) * 4 + 3) * W;
    let views = run.as_millis() as u64 / 300;
    assert!(views < 96, "no view is asked for twice");
    let (mut asked, mut at, mut cursor, mut drains) = (0u64, Duration::ZERO, 0, 0u64);
    let (mut g, mut waited, mut cold_tiles) = (Governor::new(), Vec::new(), 0u64);
    let ask = |q: &mut Queue, asked: &mut u64, at: Duration| {
        while *asked < views && Duration::from_millis(*asked * 300) <= at {
            q.push(view(*asked), VIEW, start + at);
            q.push(cold(32 + *asked), W, start + at);
            *asked += 1;
        }
    };
    while at < run {
        ask(&mut q, &mut asked, at);
        let batch: Vec<(u64, u64, bool)> = if new {
            let turn = drains % 4 == 3;
            let taken = q.take_chosen(|p| {
                let s = select(p.iter().map(|(&a, &b)| (a, b)), |w| u32::from(w % 4 == 3), PIECE, cursor, turn);
                cursor = s.cursor;
                s.take
            });
            taken.iter().map(|p| (p.lo, p.hi - p.lo, p.heat > 0)).collect()
        } else {
            q.take().into_iter().map(|(a, n)| (a, n, false)).collect()
        };
        drains += 1;
        if batch.is_empty() {
            at += Duration::from_millis(10);
            continue;
        }
        let (began, mut done) = (at, 0);
        for (i, &(lo, n, hot)) in batch.iter().enumerate() {
            if new && i != 0 && super::super::hot::order::overdue(at - began) {
                break;
            }
            let tiles = n / GRANULE;
            if (lo / W) % 4 != 3 {
                cold_tiles += tiles;
            }
            let us = match (new, hot) {
                (false, _) => 2000 + WORK_US,
                (true, false) => 2000,
                (true, true) => {
                    g.step(start + at, 0, l);
                    g.price.max(WORK_US)
                }
            };
            at += Duration::from_micros(tiles * us);
            // Requests go on while the worker walks.
            ask(&mut q, &mut asked, at);
            done = i + 1;
        }
        let ranges: Vec<_> = batch.iter().map(|&(a, n, _)| (a, n)).collect();
        q.finish(&ranges[..done], start + at);
        q.give_back(&ranges[done..]);
        for i in 0..asked {
            let lo = view(i);
            if ranges[..done].iter().any(|&(a, n)| a <= lo && lo + VIEW <= a + n) {
                waited.push(at.saturating_sub(Duration::from_millis(i * 300)));
            }
        }
    }
    assert!(waited.len() as u64 >= views - 4 || !new, "{} of {views} views were served", waited.len());
    // A view never served waited to the end of the run.
    waited.resize(waited.len().max(views as usize), run);
    let cold_rate = cold_tiles * 1000 / at.as_millis() as u64;
    (waited.iter().sum::<Duration>() / waited.len() as u32, *waited.iter().max().unwrap(), cold_rate)
}

#[test]
fn views_the_gpu_reads_no_longer_wait_for_the_whole_queue() {
    let (old_mean, old_max, old_cold) = waits(false);
    let (new_mean, new_max, new_cold) = waits(true);
    println!("old: mean {old_mean:?} max {old_max:?} cold {old_cold}/s; new: mean {new_mean:?} max {new_max:?} cold {new_cold}/s");
    assert!(old_mean > Duration::from_secs(5), "the model shows the wait of w240: {old_mean:?}");
    assert!(new_mean * 10 < old_mean, "{new_mean:?} against {old_mean:?}");
    assert!(new_max < Duration::from_millis(1500), "{new_max:?}");
    assert!(new_cold * 10 >= old_cold * 8, "cold ranges are not starved: {new_cold} against {old_cold}");
}

/// The whole path with the shipped switches: a sighting of the census is what puts a range first.
#[test]
fn a_census_sighting_moves_a_range_to_the_front() {
    let mut q = Queue::default();
    q.pending.insert(0, 4 * W);
    q.pending.insert(700 * W, 701 * W);
    super::super::hot::note_host_view(700 * W + 64, 4096);
    let taken = q.take_chosen(super::super::hot::order::pick);
    assert_eq!(taken.iter().map(|p| (p.lo, p.hi, p.heat > 0)).collect::<Vec<_>>(), [(700 * W, 701 * W, true)]);
    let taken = q.take_chosen(super::super::hot::order::pick);
    assert_eq!(taken.iter().map(|p| (p.lo, p.hi, p.heat > 0)).collect::<Vec<_>>(), [(0, 2 * W, false)]);
}

#[test]
fn select_with_budget_scales_cold_batch_up_when_slabs_have_room() {
    let ranges = [(0, 8 * W)];
    let count = |s: &Selection| s.take.iter().map(|p| (p.hi - p.lo) / GRANULE).sum::<u64>();
    let default_sel = super::super::hot::order::select_with_budget(ranges.into_iter(), |_| 0, PIECE, 0, true, 256);
    assert_eq!(count(&default_sel), 256);
    let large_sel = super::super::hot::order::select_with_budget(ranges.into_iter(), |_| 0, PIECE, 0, true, 1024);
    assert_eq!(count(&large_sel), 1024);
    assert_eq!(large_sel.cursor, 1024 * GRANULE);
}

#[test]
fn switched_off_no_drain_is_ordered() {
    // SAFETY: a process of its own under nextest; nothing else reads the environment yet.
    unsafe { std::env::set_var("VICTORY_PROMOTE_ORDER", "0") };
    assert!(!super::super::hot::order::enabled());
}

#[test]
fn cold_sweep_chunks_into_interruptible_pieces_and_defers_for_clean_hot_backlog() {
    use super::super::hot::order::{SelectOpts, select_with_options};
    let opts = SelectOpts {
        hot_budget: 256, // 2 windows (16 MiB)
        cold_piece_tiles: 128, // 8 MiB chunks
        split_taint_runs: true,
        defer_cold_for_clean_hot: true,
        cold_starve_guard_tiles: 128,
    };
    // 3 clean hot windows (0, 1, 2) plus a 64 MiB (1024-tile) cold range at 10*W..18*W.
    let pending = [(0, 3 * W), (10 * W, 18 * W)];
    let sel = select_with_options(
        pending.into_iter(),
        |w| if w < 3 { 10 } else { 0 },
        16 << 20,
        0,
        true, // cold_turn!
        1024,
        opts,
        |_, _| false,
    );
    // Clean hot fills 256 tiles (2 windows), and cold_turn is guarded to 128 tiles (1 chunk) instead of 1024.
    let hot_tiles: u64 = sel.take.iter().filter(|p| p.heat > 0).map(|p| (p.hi - p.lo) / GRANULE).sum();
    let cold_chunks: Vec<_> = sel.take.iter().filter(|p| p.heat == 0).collect();
    assert_eq!(hot_tiles, 256);
    assert_eq!(cold_chunks.len(), 1);
    assert_eq!((cold_chunks[0].hi - cold_chunks[0].lo) / GRANULE, 128);
    assert_eq!(sel.cursor, 10 * W + W);

    // Once no clean hot backlog remains, full 1024-tile cold sweep runs split into 8 x 128-tile chunks.
    let sel2 = select_with_options(
        [(10 * W, 18 * W)].into_iter(),
        |_| 0,
        16 << 20,
        0,
        true,
        1024,
        opts,
        |_, _| false,
    );
    assert_eq!(sel2.take.len(), 8);
    assert!(sel2.take.iter().all(|p| (p.hi - p.lo) / GRANULE == 128));
    assert_eq!(sel2.cursor, 18 * W);
    assert!(sel2.take.windows(2).all(|w| w[0].hi == w[1].lo));
}

#[test]
fn split_taint_runs_keeps_clean_hot_window_ahead_of_adjacent_tainted_window() {
    use super::super::hot::order::{SelectOpts, select_with_options};
    let opts = SelectOpts {
        hot_budget: 128, // 1 window (8 MiB)
        cold_piece_tiles: 128,
        split_taint_runs: true,
        defer_cold_for_clean_hot: true,
        cold_starve_guard_tiles: 128,
    };
    // Adjacent hot windows 0 (tainted, heat 100) and 1 (clean, heat 5) in ONE pending range [0, 2*W).
    let sel = select_with_options(
        [(0, 2 * W)].into_iter(),
        |w| if w == 0 { 100 } else { 5 },
        16 << 20,
        0,
        false,
        1024,
        opts,
        |lo, _hi| lo < W,
    );
    // Clean window 1 must be split off and selected FIRST, never dragged down by window 0.
    assert_eq!(sel.take, vec![Piece { lo: W, hi: 2 * W, heat: 5 }]);
}

#[test]
fn tainted_hot_backlog_does_not_defer_cold_turn() {
    use super::super::hot::order::{SelectOpts, select_with_options};
    let opts = SelectOpts {
        hot_budget: 128,
        cold_piece_tiles: 128,
        split_taint_runs: true,
        defer_cold_for_clean_hot: true,
        cold_starve_guard_tiles: 128,
    };
    // Only tainted hot windows remain beyond hot_budget -> cold_turn takes full 512 tiles (4 x 128 chunks).
    let sel = select_with_options(
        [(0, 2 * W), (10 * W, 18 * W)].into_iter(),
        |w| if w < 2 { 50 } else { 0 },
        16 << 20,
        0,
        true,
        512,
        opts,
        |lo, _hi| lo < 2 * W,
    );
    let cold_tiles: u64 = sel.take.iter().filter(|p| p.heat == 0).map(|p| (p.hi - p.lo) / GRANULE).sum();
    assert_eq!(cold_tiles, 512);
}
