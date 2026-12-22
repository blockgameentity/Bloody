use super::*;

#[test]
fn progress_parses_bound_imports_and_tls() {
    let mut tail = VecDeque::new();
    tail.push_back("bound          game.exe: 378 hle, 0 host, 12 title, 0 missing".into());
    tail.push_back("tls callback 0 returned".into());
    let p = Progress::from_output(&tail, None, None, Duration::from_millis(180), true);
    assert_eq!(p.imports_bound, 390);
    assert_eq!(p.tls_callbacks, 1);
    assert_eq!(p.time_to_fault_ms, Some(180));
}

/// `VICTORY_RANGE_PROBE` unset has to leave `report.txt`/`report.json`
/// byte-identical: no heading, no table, no JSON field where there was
/// none. The switch names a file, so "unset" is "no such file to render".
#[test]
fn an_unset_range_probe_switch_leaves_the_report_byte_identical() {
    let mut plain = Report::empty_for_tests();
    let mut unasked = Report::empty_for_tests();
    unasked.range_probe =
        crate::report_range_probe::RangeProbe::load(Path::new("/nonexistent/range-probe.txt"));
    assert!(unasked.range_probe.is_none());
    let (a, b) = (plain.lines(), unasked.lines());
    assert_eq!(a, b);
    assert_eq!(plain.json(&a, &[], &[]), unasked.json(&b, &[], &[]));
    assert!(!b.iter().any(|l| l.contains("range probe")), "{b:?}");

    // Asked for, the same report gains exactly the section and nothing else.
    plain.range_probe = Some(crate::report_range_probe::RangeProbe::parse(
        "0|PS_A|8|8|26\n",
    ));
    let on = plain.lines();
    // A heading, the table's header and its one row: the section and
    // nothing else.
    assert_eq!(on.len(), a.len() + 3, "{on:?}");
    assert!(on.iter().any(|l| l.contains("range probe")), "{on:?}");
    // The row admits the gap rather than printing a number nothing measured.
    assert!(
        on.iter()
            .any(|l| l.contains("PS_A") && l.contains("not probed")),
        "{on:?}"
    );
    assert!(plain.json(&on, &[], &[]).contains("\"range_probe\":{"));
}

/// `--trace-dt` unset has to leave `report.txt`/`report.json`
/// byte-identical: the switch names a file, so unset is "no such file to
/// render", exactly as the range probe's does.
#[test]
fn an_unset_trace_dt_leaves_the_report_byte_identical() {
    let mut plain = Report::empty_for_tests();
    let mut unasked = Report::empty_for_tests();
    unasked.trace_dt =
        crate::report_trace_dt::TraceDt::load(Path::new("/nonexistent/trace-dt.txt"));
    assert!(unasked.trace_dt.is_none());
    let (a, b) = (plain.lines(), unasked.lines());
    assert_eq!(a, b);
    assert_eq!(plain.json(&a, &[], &[]), unasked.json(&b, &[], &[]));
    assert!(!b.iter().any(|l| l.contains("trace dt")), "{b:?}");

    // Asked for and present, the same report gains exactly the section.
    plain.trace_dt = Some(crate::report_trace_dt::TraceDt::parse("0 16666667\n"));
    let on = plain.lines();
    assert_eq!(on.len(), a.len() + 2, "{on:?}");
    assert!(on.iter().any(|l| l.contains("1 frames")), "{on:?}");
    let json = plain.json(&on, &[], &[]);
    assert!(json.contains("\"trace_dt\":{"), "{json}");
}

#[test]
fn strip_ansi_removes_sgr_sequences() {
    assert_eq!(
        strip_ansi("the title called _exit \x1b[3mcode\x1b[0m=-1"),
        "the title called _exit code=-1"
    );
}

/// The milestone's VUID answer must not count the known-gap warning: only
/// a `Validation Error` line is a validation error, as `--fail-on-vuid`
/// already counts them.
#[test]
fn the_vuid_milestone_ignores_the_known_gap_warning() {
    let mut report = Report::empty_for_tests();
    report.tail.push_back(
        "WARN victory_vulkan::device::create: every VUID-VkShaderModuleCreateInfo-pCode-08742 is expected"
            .into(),
    );
    assert_eq!(report.first_validation_error(), "never");
    assert_eq!(report.validation_errors(), 0);
    report
        .tail
        .push_back("Validation Error: [ VUID-vkCmdDraw-None-08114 ]".into());
    assert_eq!(report.first_validation_error(), "yes");
    assert_eq!(report.validation_errors(), 1);
}

#[test]
fn pss_and_rss_both_appear_in_lines_and_json() {
    let mut report = Report::empty_for_tests();
    report.rss_start = 100 << 20;
    report.rss_end = 200 << 20;
    report.rss_peak = 300 << 20;
    report.pss_start = 50 << 20;
    report.pss_end = 120 << 20;
    report.pss_peak = 150 << 20;
    let lines = report.lines();
    assert!(
        lines
            .iter()
            .any(|l| l == "rss           100 MiB at start, 200 MiB at end, 300 MiB peak"),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l == "pss           50 MiB at start, 120 MiB at end, 150 MiB peak"),
        "{lines:?}"
    );
    let json = report.json(&lines, &[], &[]);
    assert!(
        json.contains("\"rss_start\":104857600,\"rss_end\":209715200,\"rss_peak\":314572800,"),
        "{json}"
    );
    assert!(
        json.contains("\"pss_start\":52428800,\"pss_end\":125829120,\"pss_peak\":157286400,"),
        "{json}"
    );
}
