use super::*;

fn field(name: &str) -> u64 {
    let mut out = Vec::new();
    fields(&mut out);
    out.iter().find(|(k, _)| k == name).map(|(_, v)| *v).unwrap_or_else(|| panic!("no counter {name}"))
}

fn one_call(work: std::time::Duration) {
    let _call = begin();
    mark(Phase::Sig);
    std::thread::sleep(work);
    mark(Phase::KeepWhole);
}

#[test]
fn parse_reads_the_switch() {
    assert!(parse(None) == Mode::Sampled);
    assert!(parse(Some("0")) == Mode::Off);
    assert!(parse(Some("off")) == Mode::Off);
    assert!(parse(Some("all")) == Mode::All);
    assert!(parse(Some("1")) == Mode::Sampled);
}

#[test]
fn every_call_is_timed_and_a_slow_one_is_counted_as_a_stall() {
    // One process per test (nextest): the switch is read once, before any call.
    // SAFETY: first thing in a single-threaded test process.
    unsafe { std::env::set_var("VICTORY_EI_PHASES", "all") };
    for _ in 0..40 {
        one_call(std::time::Duration::from_micros(10));
    }
    one_call(std::time::Duration::from_millis(12));
    flush_here();
    assert_eq!(field("t.ei.hook.calls"), 41);
    assert_eq!(field("t.ei.hook.over_10ms"), 1);
    assert_eq!(field("t.ei.hook.over_100ms"), 0);
    assert!(field("t.ei.hook.max_us") >= 12_000);
    // `all`: every call is phased, unscaled; the sleep lands in the phase named by the mark after it.
    assert_eq!(field("t.ei.keep_whole.count"), 41);
    assert_eq!(field("t.ei.sig.count"), 41);
    assert!(field("t.ei.keep_whole.sum_us") >= 12_000);
    assert!(field("t.ei.keep_whole.max_us") >= 12_000);
    assert_eq!(field("t.ei.keep_whole.over_1ms"), 1);
    assert!(field("t.ei.sig.sum_us") < field("t.ei.keep_whole.sum_us"), "the work is in keep_whole, not sig");
    assert_eq!(field("t.ei.record.count"), 0);
}

#[test]
fn sampling_times_one_call_in_sixteen_and_scales_it() {
    for _ in 0..1600 {
        one_call(std::time::Duration::ZERO);
    }
    flush_here();
    assert_eq!(field("t.ei.hook.calls"), 1600, "the hook row is exact");
    assert_eq!(field("t.ei.keep_whole.count"), 1600, "100 sampled calls x the weight 16");
    assert_eq!(field("t.ei.sig.count"), 1600);
}

#[test]
fn a_hook_with_the_switch_off_records_nothing() {
    // SAFETY: first thing in a single-threaded test process.
    unsafe { std::env::set_var("VICTORY_EI_PHASES", "0") };
    for _ in 0..300 {
        one_call(std::time::Duration::ZERO);
    }
    flush_here();
    assert_eq!(field("t.ei.hook.calls"), 0);
    assert_eq!(field("t.ei.keep_whole.count"), 0);
}

#[test]
fn the_flush_sub_phases_are_rows_of_their_own() {
    for _ in 0..1600 {
        let _call = begin();
        mark(Phase::FlushLists);
        mark(Phase::FlushWords);
        mark(Phase::FlushSlice);
        mark(Phase::FlushBind);
        mark(Phase::Flush);
    }
    flush_here();
    for name in ["flush_lists", "flush_words", "flush_slice", "flush_bind", "flush"] {
        assert_eq!(field(&format!("t.ei.{name}.count")), 1600, "{name}: 100 sampled calls x 16");
    }
}
