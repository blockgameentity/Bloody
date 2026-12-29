//! Active override & validation-layer banner for `victory-soak` reports.
//!
//! Comparing a run with `VICTORY_FRAGMENT_TEST`, `VICTORY_CLEAR_TEST`, or
//! `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` against a plain run without
//! noticing the env diff wastes hours. This module collects every active probe
//! or Vulkan layer override so `report.txt` and `report.json` state them up
//! front.

use crate::cli::Options;

/// Harness-internal `VICTORY_*` vars that are always set by `victory-soak`
/// itself and do not represent a user-supplied probe or override.
const INTERNAL_VARS: &[&str] = &[
    "VICTORY_HEADLESS",
    "VICTORY_LOG_FILE",
    "VICTORY_SCREENSHOT",
    "VICTORY_SCREENSHOT_DIR",
    "VICTORY_SEH_TRACE",
    "VICTORY_SKIP_MOVIE",
    "VICTORY_SPEED",
    "VICTORY_TRACE_FILE",
    "VICTORY_COUNTERS",
    "VICTORY_WINDOW_STATS",
    "VICTORY_WINDOW_CAPTURE",
    "VICTORY_FRAME_DUMP",
    // Stated by `trace_dt_entry` instead: the value is the per-run path the
    // harness handed the child, not a switch a user set.
    "VICTORY_TRACE_DT",
    // Stated by `probe_entry` instead: the raw value is a path, and the banner
    // names the switch rather than a temporary file.
    "VICTORY_RANGE_PROBE",
    // The `caps_mask_entry` canonical form is what the banner states.
    "VICTORY_CAPS_MASK",
];

/// Non-`VICTORY_*` environment variables that materially alter GPU execution.
const VULKAN_VARS: &[&str] = &[
    "VK_INSTANCE_LAYERS",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "VK_LAYER_PATH",
];

/// Collects sorted `KEY=VALUE` entries describing active probes, Vulkan layers,
/// and non-default harness overrides for the child process.
pub fn collect(options: &Options) -> Vec<String> {
    collect_from(options, std::env::vars())
}

/// Include the trace path chosen for this run by the harness.
pub fn for_run(options: &Options, trace: Option<&std::path::Path>) -> Vec<String> {
    let mut entries = collect(options);
    entries.extend(trace_dt_entry(trace));
    entries.sort();
    entries.dedup();
    entries
}

/// Pure testable implementation of [`collect`].
pub fn collect_from(
    options: &Options,
    env: impl IntoIterator<Item = (String, String)>,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut probe: Option<String> = None;
    let mut caps_mask: Option<String> = None;
    for (k, v) in env {
        if k == crate::report_range_probe::SWITCH {
            probe = Some(v);
            continue;
        }
        // Stated by `caps_mask_entry` instead: the value as typed is not the
        // value the run used.
        if k == "VICTORY_CAPS_MASK" {
            caps_mask = Some(v);
            continue;
        }
        if v.is_empty() {
            continue;
        }
        let keep = (k.starts_with("VICTORY_") && !INTERNAL_VARS.contains(&k.as_str()))
            || VULKAN_VARS.contains(&k.as_str());
        if keep {
            out.push(format!("{k}={v}"));
        }
    }
    if let Some(entry) = probe_entry(probe.as_deref()) {
        out.push(entry);
    }
    if let Some((asked, got)) = options.rss_clamped {
        out.push(format!("--max-rss={asked}->clamped {got} (MemTotal-8GiB)"));
    }
    if let Some(speed) = options.speed_setting() {
        out.push(format!("--speed={speed}"));
    }
    if let Some(pick) = &options.frame_capture {
        out.push(format!("--capture={pick}"));
    }
    if let Some(ms) = options.frame_step {
        out.push(format!("--frame-step={ms}"));
    }
    if let Some(at) = crate::world_clock::dump_at_env(options) {
        out.push(format!("--dump-at={at}"));
    }
    if let Some(shots) = &options.shots {
        out.push(format!("--shots={shots}"));
    }
    // The parent's own glibc arena cap is inherited by every child, so a run
    // that set it is not a plain run (PLAN §16 P10).
    let arena = std::env::var("VICTORY_ARENA_MAX").ok();
    if let Some(entry) = arena_entry(arena.as_deref()) {
        out.push(entry);
    }
    let top_pad = std::env::var("VICTORY_ARENA_TOP_PAD_MIB").ok();
    if let Some(entry) = arena_top_pad_entry(top_pad.as_deref()) {
        out.push(entry);
    }
    // The mask is stated as the canonical value, not as typed: two runs that
    // asked for the same fallbacks print one banner line.
    if let Some(entry) = caps_mask_entry(caps_mask.as_deref()) {
        out.push(entry);
    }
    if options.skip_movie.as_deref() != Some("all") {
        let val = options.skip_movie.as_deref().unwrap_or("none");
        out.push(format!("--skip-movie={val}"));
    }
    if let Some(patch) = options.patch.as_deref() {
        out.push(format!("--patch={patch}"));
    }
    if let Some(hle_ret) = options.hle_ret.as_deref() {
        out.push(format!("--hle-ret={hle_ret}"));
    }
    if let Some(brk) = options.break_rva.as_deref() {
        out.push(format!("--break={brk}"));
    }
    if let Some(w) = options.watch_write.as_deref() {
        out.push(format!("--watch-write={w}"));
    }
    if let Some(n) = options.until_frame {
        out.push(format!("--until-frame={n}"));
    }
    if let Some(n) = options.draw_limit {
        out.push(format!("--draw-limit={n}"));
    }
    if options.dump_passes {
        out.push("--dump-passes".to_owned());
    }
    if options.window {
        out.push("--window".to_owned());
    }
    if let Some(path) = options.warm_from.as_ref() {
        out.push(format!("--warm-from={}", path.display()));
    }
    if options.warm_all_used {
        out.push("--warm-all-used".to_owned());
    }
    if let Some(dir) = options.seed_data.as_ref() {
        out.push(format!("--seed-data={}", dir.display()));
    }
    if let Some(ref_png) = options.golden.as_ref() {
        out.push(format!("--golden={}", ref_png.display()));
    }
    if options.validate {
        out.push("--validate".to_owned());
    }
    if let Some(vs) = options.vs.as_ref() {
        out.push(format!("--vs={}", vs.display()));
    }
    out.sort();
    out.dedup();
    out
}

/// The `overrides` entry for the range probe, when this run asked for it.
///
/// The switch's value is a *path* (`victory-soak` hands the child its own
/// per-run file, the way `VICTORY_FRAME_DUMP` gets one), and a banner that
/// printed that path would name a temporary file rather than the probe. So the
/// value is reduced to the file's name: a run says it asked, and two runs of
/// the same switch say the same thing.
pub fn probe_entry(value: Option<&str>) -> Option<String> {
    let raw = value?.trim();
    if raw.is_empty() || raw == "0" {
        return None;
    }
    let name = std::path::Path::new(raw)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());
    let shown = name.filter(|n| n != raw).unwrap_or_else(|| raw.to_owned());
    Some(format!("{}={shown}", crate::report_range_probe::SWITCH))
}

/// The `overrides` entry for `VICTORY_CAPS_MASK`, stating the mask *as applied*
/// rather than as typed (PLAN §2.1 rule 3): `pascal` stays `pascal`, and a
/// list is in the canonical order with its extension-name spellings resolved.
///
/// A value this build refuses is reported as typed, because that run still
/// asked for it and the device refused to start -- a banner that dropped it
/// would make the failure look unexplained.
pub fn caps_mask_entry(value: Option<&str>) -> Option<String> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    let shown = victory_vulkan::CapsMask::parse(raw)
        .map(|mask| mask.describe())
        .unwrap_or_else(|_| raw.to_owned());
    Some(format!("VICTORY_CAPS_MASK={shown}"))
}

/// The `overrides` entry for `--trace-dt`, naming the per-run file the child
/// is told to write (`VICTORY_TRACE_DT`, PLAN §24 Physics).
///
/// Like the range probe's, the value is a path this harness chose; unlike it,
/// the path *is* the answer a reader wants, because the trace is a file they
/// read by hand when the summary leaves a question. So it is shown as the child
/// got it, and only for a run that asked.
pub fn trace_dt_entry(path: Option<&std::path::Path>) -> Option<String> {
    let path = path?;
    Some(format!(
        "{}={}",
        crate::report_trace_dt::SWITCH,
        path.display()
    ))
}

/// The `overrides` entry for a glibc arena cap, when one is in force.
pub fn arena_entry(value: Option<&str>) -> Option<String> {
    victory_core::arena::parse(value).map(|arenas| format!("VICTORY_ARENA_MAX={arenas}"))
}

/// The `overrides` entry for `VICTORY_ARENA_TOP_PAD_MIB`, when one is in force.
pub fn arena_top_pad_entry(value: Option<&str>) -> Option<String> {
    victory_core::arena::top_pad::parse(value).map(|mib| format!("VICTORY_ARENA_TOP_PAD_MIB={mib}"))
}

/// Extracts `frame=<N>` from a `frame presented` or `a screenshot was written` line.
pub fn parse_frame_number(line: &str) -> Option<u64> {
    if !line.contains("frame presented") && !line.contains("a screenshot was written") {
        return None;
    }
    let after = line.split("frame=").nth(1)?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Formats the `overrides` header line for `report.txt` / terminal output.
pub fn line(overrides: &[String]) -> String {
    if overrides.is_empty() {
        "overrides     none (plain run)".to_owned()
    } else {
        format!("overrides     {}", overrides.join(" · "))
    }
}

/// Optional `hotpath` profiler guard for `victory-soak --cpu`.
pub(crate) struct Hotspots {
    guard: Option<hotpath::HotpathGuard>,
    out: std::path::PathBuf,
}

impl Hotspots {
    pub(crate) fn start(options: &Options) -> Self {
        Self {
            guard: Some(hotpath::HotpathGuardBuilder::new("victory-soak").build()),
            out: options.out.join("hotspots"),
        }
    }

    pub(crate) fn stop(self) {
        let _guard = self.guard;
        tracing::info!(
            dir = %self.out.display(),
            "hotspot report written (hotpath names its files)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli;

    fn default_opts() -> Options {
        cli::parse(
            [
                std::ffi::OsString::from("--max-rss"),
                std::ffi::OsString::from("0"),
                std::ffi::OsString::from("--"),
                std::ffi::OsString::from("true"),
            ]
            .into_iter(),
        )
        .unwrap()
    }

    #[test]
    fn collects_victory_probes_and_vulkan_layers_but_skips_internals() {
        let opts = default_opts();
        let env = vec![
            ("VICTORY_FRAGMENT_TEST".into(), "1,0,0,1".into()),
            ("VICTORY_LOG_FILE".into(), "/tmp/run.log".into()),
            (
                "VK_INSTANCE_LAYERS".into(),
                "VK_LAYER_KHRONOS_validation".into(),
            ),
            ("PATH".into(), "/usr/bin".into()),
        ];
        let got = collect_from(&opts, env);
        assert_eq!(
            got,
            vec![
                "VICTORY_FRAGMENT_TEST=1,0,0,1",
                "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation",
            ]
        );
        assert!(line(&got).contains("VICTORY_FRAGMENT_TEST=1,0,0,1"));
        assert_eq!(line(&[]), "overrides     none (plain run)");
    }

    #[test]
    fn the_range_probe_switch_is_named_not_its_per_run_path() {
        let opts = default_opts();
        // Unset, empty and `0` say nothing: a plain run's banner is unchanged.
        for value in ["", "0"] {
            let got = collect_from(&opts, vec![("VICTORY_RANGE_PROBE".into(), value.into())]);
            assert!(got.is_empty(), "{value}: {got:?}");
        }
        let got = collect_from(
            &opts,
            vec![(
                "VICTORY_RANGE_PROBE".into(),
                "/out/range-probe-a1-1.txt".into(),
            )],
        );
        assert_eq!(got, vec!["VICTORY_RANGE_PROBE=range-probe-a1-1.txt"]);
        assert_eq!(
            probe_entry(Some("1")).as_deref(),
            Some("VICTORY_RANGE_PROBE=1")
        );
        assert_eq!(probe_entry(None), None);
    }

    #[test]
    fn trace_dt_is_stated_with_the_per_run_path_it_was_given() {
        assert_eq!(trace_dt_entry(None), None);
        let path = std::path::Path::new("out/trace-dt-1-3.txt");
        assert_eq!(
            trace_dt_entry(Some(path)).as_deref(),
            Some("VICTORY_TRACE_DT=out/trace-dt-1-3.txt")
        );
    }

    #[test]
    fn states_the_arena_cap_the_parent_applied() {
        assert_eq!(
            arena_entry(Some("4")),
            Some("VICTORY_ARENA_MAX=4".to_owned())
        );
        // A value the parent refused is not an override in force.
        assert_eq!(arena_entry(None), None);
        assert_eq!(arena_entry(Some("0")), None);
        assert_eq!(arena_entry(Some("garbage")), None);
        // The banner states what was applied, not what was asked for.
        assert_eq!(
            arena_entry(Some("100000")),
            Some("VICTORY_ARENA_MAX=1024".to_owned())
        );
        assert_eq!(
            arena_top_pad_entry(Some("64")),
            Some("VICTORY_ARENA_TOP_PAD_MIB=64".to_owned())
        );
        assert_eq!(arena_top_pad_entry(None), None);
        assert_eq!(arena_top_pad_entry(Some("0")), None);
        assert_eq!(
            arena_top_pad_entry(Some("256")),
            Some("VICTORY_ARENA_TOP_PAD_MIB=64".to_owned())
        );
    }

    #[test]
    fn states_the_caps_mask_as_applied() {
        // No value, an empty one: a plain run says nothing.
        assert_eq!(caps_mask_entry(None), None);
        assert_eq!(caps_mask_entry(Some("")), None);
        assert_eq!(caps_mask_entry(Some("  ")), None);
        // The preset keeps its name.
        assert_eq!(
            caps_mask_entry(Some("pascal")),
            Some("VICTORY_CAPS_MASK=pascal".to_owned())
        );
        // A list is canonicalised: case and extension spellings resolved, in
        // the mask's own order.
        assert_eq!(
            caps_mask_entry(Some("RAY_QUERY, VK_EXT_host_image_copy")),
            Some("VICTORY_CAPS_MASK=host_image_copy,ray_query".to_owned())
        );
        // A value this build refuses is still stated: that run asked for it.
        assert_eq!(
            caps_mask_entry(Some("nonsense")),
            Some("VICTORY_CAPS_MASK=nonsense".to_owned())
        );
        // ... and it reaches the banner through `collect_from`.
        let opts = default_opts();
        let got = collect_from(&opts, vec![("VICTORY_CAPS_MASK".into(), "pascal".into())]);
        assert_eq!(got, vec!["VICTORY_CAPS_MASK=pascal"]);
        assert!(line(&got).contains("VICTORY_CAPS_MASK=pascal"));
    }

    #[test]
    fn parses_frame_numbers_from_present_and_screenshot_lines() {
        assert_eq!(
            parse_frame_number("INFO victory_gpu::queue: frame presented frame=204 draws=630"),
            Some(204)
        );
        assert_eq!(
            parse_frame_number(
                "INFO victory_gpu::screenshot: a screenshot was written frame=201 path=x"
            ),
            Some(201)
        );
        assert_eq!(parse_frame_number("unrelated frame=999"), None);
    }

    #[test]
    fn speed_and_progression_flags_appear_in_overrides() {
        let opts = cli::parse(
            [
                "--speed",
                "2",
                "--warm-from",
                "/tmp/prev",
                "--seed-data",
                "/tmp/data",
                "--golden",
                "/tmp/ref.png",
                "--",
                "true",
            ]
            .into_iter()
            .map(std::ffi::OsString::from),
        )
        .unwrap();
        let got = collect_from(&opts, Vec::<(String, String)>::new());
        assert!(got.contains(&"--speed=2".to_owned()), "{got:?}");
        assert!(got.contains(&"--warm-from=/tmp/prev".to_owned()), "{got:?}");
        assert!(got.contains(&"--seed-data=/tmp/data".to_owned()), "{got:?}");
        assert!(got.contains(&"--golden=/tmp/ref.png".to_owned()), "{got:?}");
    }
}
