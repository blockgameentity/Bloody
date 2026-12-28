use super::*;

const L: Limits = Limits { floor: 500, ceil: 2000, faults_s: 100 };
const MS: fn(u64) -> Duration = Duration::from_millis;

#[test]
fn the_price_starts_at_the_floor_and_doubles_only_while_the_title_faults() {
    let (mut g, t) = (Governor::new(), Instant::now());
    g.step(t, 0, L);
    assert_eq!(g.price, 500);
    g.step(t + MS(499), 1_000, L);
    assert_eq!(g.price, 500, "looked at once a window");
    g.step(t + MS(500), 100, L);
    assert_eq!(g.price, 1000, "200 faults a second");
    g.step(t + MS(1000), 200, L);
    g.step(t + MS(1500), 300, L);
    assert_eq!(g.price, 2000, "never past the old price");
    g.step(t + MS(2000), 335, L);
    assert_eq!(g.price, 2000, "70 a second: neither too many nor few enough");
    g.step(t + MS(2500), 345, L);
    assert_eq!(g.price, 1000);
    g.step(t + MS(9000), 345, L);
    assert_eq!(g.price, 500, "a quiet stretch counts for all its windows, down to the floor");
}

#[test]
fn a_floor_of_zero_can_still_be_raised() {
    let l = Limits { floor: 0, ..L };
    let (mut g, t) = (Governor::new(), Instant::now());
    g.step(t, 0, l);
    assert_eq!(g.price, 0);
    g.step(t + MS(500), 1000, l);
    assert_eq!(g.price, 125);
}

/// A closed loop: every eighth tile is one the CPU writes (w240: 6.3k fault demotions for 54k tiles). Left at the floor price that
/// would be 250 faults a second; the governor holds it near its limit, and lets go when the churn ends.
#[test]
fn the_governor_holds_the_fault_rate_it_causes() {
    let (mut g, start) = (Governor::new(), Instant::now());
    let (mut at, mut tiles) = (Duration::ZERO, 0u64);
    let mut late = 0;
    while at < MS(30_000) {
        g.step(start + at, tiles / 8, L);
        if at < MS(10_000) {
            late = tiles;
        }
        tiles += 5;
        at += Duration::from_micros(5 * g.price);
    }
    let rate = (tiles - late) / 8 / 20;
    assert!((50..=160).contains(&rate), "{rate} faults a second");
    let mut quiet = at;
    while quiet < at + MS(3_000) {
        quiet += MS(100);
        g.step(start + quiet, tiles / 8, L);
    }
    assert_eq!(g.price, L.floor);
}

#[test]
fn a_hot_tile_is_charged_its_price_and_a_cold_one_the_old() {
    assert_eq!(priced(MS(8), 500, 2000), MS(2));
    assert_eq!(priced(MS(8), 2000, 2000), MS(8));
    assert_eq!(priced(MS(8), 500, 0), MS(4_000), "a ceiling of zero never divides (and never owes: `pace_window` is zero then)");
    std::thread::spawn(|| {
        assert_eq!(charge(MS(8)), MS(8), "a thread that walks no hot piece");
    })
    .join()
    .unwrap();
}

#[test]
fn work_counts_towards_the_price_and_a_contended_protect_costs_a_rest() {
    assert_eq!(settled(MS(10), MS(3), 0), (MS(7), Duration::ZERO));
    assert_eq!(settled(MS(10), MS(30), 0), (Duration::ZERO, Duration::ZERO), "no credit is carried over");
    assert_eq!(settled(MS(1), MS(9), 2_000), (Duration::ZERO, Duration::ZERO), "an ordinary protect");
    assert_eq!(settled(MS(1), MS(9), 8_000), (Duration::ZERO, MS(8)));
    assert_eq!(settled(MS(10), MS(9), 8_000), (MS(1), MS(7)), "the sleep it owes is part of the rest");
    assert_eq!(settled(MS(0), MS(200), 148_000), (Duration::ZERO, MS(20)), "capped");
}

/// nextest gives every test a process of its own, so the switch is read here first.
#[test]
fn switched_off_every_tile_costs_the_flat_price() {
    // SAFETY: no other thread of this process reads the environment yet.
    unsafe { std::env::set_var("VICTORY_PROMOTE_GOVERN", "0") };
    set_hot(true);
    note_protect(50_000);
    assert_eq!(charge(MS(8)), MS(8));
    assert_eq!(settle(MS(8), MS(5)), MS(8), "no credit for the work and no relief");
}

#[test]
fn a_hot_piece_of_the_worker_starts_at_the_floor_price() {
    set_hot(true);
    assert_eq!(charge(MS(8)), MS(2));
    set_hot(false);
    assert_eq!(charge(MS(8)), MS(8));
}

#[test]
fn a_protect_wait_is_settled_once_by_the_thread_that_waited() {
    std::thread::spawn(|| {
        note_protect(3_000);
        note_protect(2_000);
        assert_eq!(settle(Duration::ZERO, MS(6)), super::super::super::smooth::relief(5_000));
        assert_eq!(settle(Duration::ZERO, MS(6)), Duration::ZERO);
    })
    .join()
    .unwrap();
}
