use super::*;

#[test]
fn the_spec_is_a_time_and_an_optional_length() {
    assert_eq!(parse("t:60"), Some((60.0, None)));
    assert_eq!(parse(" t:45.5:20 "), Some((45.5, Some(20.0))));
    for bad in ["60", "t:", "t:x", "t:-1", "t:60:0", "t:60:20:1", "f:60", "t:60:x"] {
        assert_eq!(parse(bad), None, "{bad}");
    }
}

/// Drives presents every `dt` seconds, each frame calling `draws` draws and one dispatch.
struct Run {
    phases: Phases,
    now: f64,
    totals: Counts,
    lines: Vec<String>,
}

impl Run {
    fn new(after_s: f64, length_s: Option<f64>) -> Run {
        let cfg = Config { after_s, length_s, min_draws: 200 };
        Run { phases: Phases::new(cfg), now: 0.0, totals: [0; KINDS], lines: Vec::new() }
    }

    fn frame(&mut self, dt: f64, draws: u64) {
        self.now += dt;
        self.totals[Kind::Draw as usize] += draws;
        self.totals[Kind::Dispatch as usize] += 1;
        self.lines.extend(self.phases.present(self.now, 1000.0 + self.now, self.totals));
    }

    fn said(&self, what: &str) -> Vec<&String> {
        self.lines.iter().filter(|l| l.contains(what)).collect()
    }
}

#[test]
fn the_window_begins_at_a_present_past_the_time_once_the_world_is_drawn() {
    let mut run = Run::new(5.0, Some(8.0));
    while run.now < 4.85 {
        run.frame(0.1, 1000);
    }
    assert_eq!(run.phases.mode, WAITING);
    assert!(run.lines.is_empty());
    // Past the time, a menu frame: wait, and say so once.
    run.frame(0.2, 10);
    run.frame(0.1, 10);
    assert_eq!(run.phases.mode, WAITING);
    assert_eq!(run.said("waiting for the world").len(), 1);
    run.frame(0.1, 300);
    assert_eq!(run.phases.mode, WINDOW);
    assert_eq!(run.said("window begins unix=1005.").len(), 1);
    let normal = run.said("free hooks: normal ");
    assert!(normal.len() == 1 && normal[0].contains("fps="), "{normal:?}");
}

#[test]
fn the_window_reports_frames_past_the_settle_and_ends_once() {
    let mut run = Run::new(1.0, Some(8.0));
    while run.phases.mode == WAITING {
        run.frame(0.1, 1000);
    }
    // 2 s settle, at 100 ms; then the window's own frames at 10 ms.
    for _ in 0..20 {
        run.frame(0.1, 1000);
    }
    for _ in 0..700 {
        run.frame(0.01, 1000);
    }
    assert_eq!(run.phases.mode, DONE);
    assert_eq!(run.said("window done unix=").len(), 1);
    let last = *run.said("free hooks: window frames=").last().unwrap();
    assert!(last.contains("fps=100.00") && last.contains("p50=10.00"), "{last}");
    assert!(last.contains(" draws=1000.0 ") && last.contains(" dispatches=1.0 "), "{last}");
    let said = run.lines.len();
    run.frame(0.01, 1000);
    assert_eq!(run.lines.len(), said, "nothing after the end");
    assert_eq!(run.phases.mode, DONE, "rendering does not resume");
}

#[test]
fn without_a_length_the_window_runs_on() {
    let mut run = Run::new(0.0, None);
    for _ in 0..1000 {
        run.frame(0.02, 500);
    }
    assert_eq!(run.phases.mode, WINDOW);
    assert!(run.said("window done").is_empty());
    assert!(run.said("free hooks: window frames=").len() >= 8);
}

#[test]
fn counts_reach_the_totals_when_flushed() {
    let before = totals()[Kind::Barrier as usize];
    note(Kind::Barrier);
    note(Kind::Barrier);
    assert_eq!(totals()[Kind::Barrier as usize], before);
    flush_counts();
    assert_eq!(totals()[Kind::Barrier as usize], before + 2);
}
