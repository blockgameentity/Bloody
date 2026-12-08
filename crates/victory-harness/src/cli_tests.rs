use super::*;

#[test]
fn watch_spec_parses_absolute_and_rva() {
    assert_eq!(
        WatchSpec::parse("0x1471c1560").unwrap(),
        WatchSpec::Absolute(0x1471c1560)
    );
    assert_eq!(WatchSpec::parse("+0x1234").unwrap(), WatchSpec::Rva(0x1234));
    assert_eq!(
        WatchSpec::Rva(0x100).resolve(Some(0x140000000)),
        Some(0x140000100)
    );
    assert_eq!(WatchSpec::Rva(0x100).resolve(None), None);
}

#[test]
fn a_window_run_is_one_at_a_time() {
    let args = |extra: &[&str]| {
        extra
            .iter()
            .chain(["--", "true"].iter())
            .map(std::ffi::OsString::from)
            .collect::<Vec<_>>()
            .into_iter()
    };
    assert!(parse(args(&["--window"])).unwrap().window);
    assert!(!parse(args(&[])).unwrap().window);
    assert!(parse(args(&["--window", "--parallel", "1"])).is_ok());
    let refused = parse(args(&["--window", "--parallel", "2"])).err().unwrap();
    assert!(refused.to_string().contains("one at a time"), "{refused}");
}

#[test]
fn bisect_modes_parse_and_cannot_be_combined() {
    let args = |mode: &str| {
        vec![
            std::ffi::OsString::from(if mode == "--bisect" { "HEAD~1" } else { mode }),
            std::ffi::OsString::from("--"),
            std::ffi::OsString::from("true"),
        ]
    };
    assert_eq!(
        parse(
            [
                std::ffi::OsString::from("--bisect"),
                std::ffi::OsString::from("HEAD~1"),
                std::ffi::OsString::from("--"),
                std::ffi::OsString::from("true")
            ]
            .into_iter()
        )
        .unwrap()
        .bisect
        .as_deref(),
        Some("HEAD~1")
    );
    assert!(parse(args("--bisect-gpu").into_iter()).unwrap().bisect_gpu);
    assert!(parse(args("--bisect-world").into_iter()).unwrap().bisect_world);
    let combined = vec![
        std::ffi::OsString::from("--bisect-gpu"),
        std::ffi::OsString::from("--bisect-world"),
        std::ffi::OsString::from("--"),
        std::ffi::OsString::from("true"),
    ];
    assert!(parse(combined.into_iter()).is_err());
}

#[test]
fn stop_on_world_parses_positive_frame_count() {
    let opts = parse(
        ["--stop-on-world", "30", "--", "true"]
            .into_iter()
            .map(std::ffi::OsString::from),
    )
    .unwrap();
    assert_eq!(opts.stop_on_world, Some(30));
    assert!(
        parse(
            ["--stop-on-world", "0", "--", "true"]
                .into_iter()
                .map(std::ffi::OsString::from),
        )
        .is_err()
    );
}

#[test]
fn duration_of_accepts_fractions_and_rejects_negatives() {
    assert_eq!(
        duration_of("--stall", "0.25").unwrap(),
        Duration::from_millis(250)
    );
    assert!(duration_of("--stall", "-1").is_err());
    assert!(duration_of("--stall", "nan").is_err());
}

#[test]
fn warm_seed_golden_and_speed_flags_parse() {
    let args = [
        "--warm-from",
        "/tmp/prev-soak",
        "--warm-all-used",
        "--seed-data",
        "/tmp/seed",
        "--golden",
        "/tmp/ref.png",
        "--speed",
        "2",
        "--",
        "true",
    ]
    .into_iter()
    .map(std::ffi::OsString::from);
    let opts = parse(args).unwrap();
    assert_eq!(
        opts.warm_from.as_deref(),
        Some(std::path::Path::new("/tmp/prev-soak"))
    );
    assert_eq!(
        opts.seed_data.as_deref(),
        Some(std::path::Path::new("/tmp/seed"))
    );
    assert_eq!(
        opts.golden.as_deref(),
        Some(std::path::Path::new("/tmp/ref.png"))
    );
    assert_eq!(opts.screenshot.as_deref(), Some("last"));
    assert_eq!(opts.speed_setting().as_deref(), Some("2"));
    assert!(opts.warm_all_used);
}
