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
    "VICTORY_FRAME_DUMP",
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

/// Pure testable implementation of [`collect`].
pub fn collect_from(
    options: &Options,
    env: impl IntoIterator<Item = (String, String)>,
) -> Vec<String> {
    let mut out = Vec::new();
    for (k, v) in env {
        if v.is_empty() {
            continue;
        }
        let keep = (k.starts_with("VICTORY_") && !INTERNAL_VARS.contains(&k.as_str()))
            || VULKAN_VARS.contains(&k.as_str());
        if keep {
            out.push(format!("{k}={v}"));
        }
    }
    if let Some(speed) = options.speed_setting() {
        out.push(format!("--speed={speed}"));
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
    out.sort();
    out.dedup();
    out
}

/// Formats the `overrides` header line for `report.txt` / terminal output.
pub fn line(overrides: &[String]) -> String {
    if overrides.is_empty() {
        "overrides     none (plain run)".to_owned()
    } else {
        format!("overrides     {}", overrides.join(" · "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli;

    fn default_opts() -> Options {
        cli::parse([std::ffi::OsString::from("--"), std::ffi::OsString::from("true")].into_iter())
            .unwrap()
    }

    #[test]
    fn collects_victory_probes_and_vulkan_layers_but_skips_internals() {
        let opts = default_opts();
        let env = vec![
            ("VICTORY_FRAGMENT_TEST".into(), "1,0,0,1".into()),
            ("VICTORY_LOG_FILE".into(), "/tmp/run.log".into()),
            ("VK_INSTANCE_LAYERS".into(), "VK_LAYER_KHRONOS_validation".into()),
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
}
