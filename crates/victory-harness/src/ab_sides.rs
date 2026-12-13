//! The pieces of `--ab-live` that need no child: the side syntax (the same as
//! `victory replay --ab`), the RAM wait before each load, and the card-level
//! signs that end the whole A/B.

use std::time::Duration;

use anyhow::{Result, bail};

/// One side: a name (its `--out` sub-directory) and the env it runs with.
#[derive(Clone, Debug, PartialEq)]
pub struct Side {
    pub name: String,
    pub env: Vec<(String, String)>,
}

/// What `--ab-live` and its helper flags set.
#[derive(Clone, Debug)]
pub struct AbOptions {
    pub sides: Vec<Side>,
    /// Do not warm (the pipelines were warmed by an earlier `--ab-warm-only`).
    pub skip_warm: bool,
    /// Run a side whose warm failed (stalled, crashed, exited non-zero) anyway, cold.
    pub allow_cold: bool,
    /// Warm every side, load nothing (CPU only: no GPU lock needed).
    pub warm_only: bool,
    /// Also dump pass targets (`passes.md`, for the lit-world coverage); costs frame time on both sides.
    pub passes: bool,
    /// `MemAvailable` needed before each load, GiB.
    pub need_gib: u64,
    /// First-bind translations a side may make before it is INVALID (its warm did not serve it).
    pub max_misses: u64,
    /// How long to wait for it.
    pub ram_wait: Duration,
}

impl Default for AbOptions {
    fn default() -> Self {
        AbOptions { sides: Vec::new(), skip_warm: false, allow_cold: false, warm_only: false, passes: false, need_gib: 14, max_misses: 50, ram_wait: Duration::from_secs(900) }
    }
}

fn is_name_eq(s: &str) -> bool {
    let end = s.find('=').unwrap_or(0);
    end > 0 && s[..end].chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !s.starts_with(|c: char| c.is_ascii_digit())
}

/// Sides split on a comma followed by `NAME=` (so `VICTORY_X=1,0,0,1` is one
/// value); `plain` is a side with no switch. One side is compared against a
/// plain baseline, so a lone side gets one in front.
pub fn parse_sides(spec: &str) -> Result<Vec<Side>> {
    let spec = spec.trim();
    if spec.is_empty() {
        bail!("--ab-live wants sides: 'VAR=v;VAR=v,VAR=v' (or 'plain,VAR=v')");
    }
    let mut parts: Vec<&str> = Vec::new();
    let mut from = 0;
    for (i, _) in spec.match_indices(',') {
        let rest = &spec[i + 1..];
        if is_name_eq(rest) || rest.starts_with("plain") && rest[5..].starts_with([',', ' ']) || rest == "plain" {
            parts.push(&spec[from..i]);
            from = i + 1;
        }
    }
    parts.push(&spec[from..]);
    let mut sides = Vec::new();
    for (n, part) in parts.iter().enumerate() {
        let part = part.trim();
        let mut env = Vec::new();
        if part != "plain" {
            for kv in part.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let Some((k, v)) = kv.split_once('=') else { bail!("--ab-live: `{kv}` is not VAR=value") };
                env.push((k.trim().to_owned(), v.trim().to_owned()));
            }
        }
        sides.push(Side { name: slug(n, &env), env });
    }
    if sides.len() == 1 && !sides[0].env.is_empty() {
        sides.insert(0, Side { name: slug(0, &[]), env: Vec::new() });
        sides[1].name = slug(1, &sides[1].env);
    }
    Ok(sides)
}

/// The part of a side's env a warm depends on: the switches in `keyed` (all of
/// them when `keyed` is `None`), sorted. A switch outside it changes only how the
/// load runs, not what a warm builds.
pub fn keyed_env(env: &[(String, String)], keyed: Option<&[String]>) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = env.iter().filter(|(k, _)| keyed.is_none_or(|ks| ks.contains(k))).cloned().collect();
    v.sort();
    v
}

/// For each side, the index of the first side with the same warm: sides that
/// share it (one translate run serves them all) are warmed once.
pub fn warm_owners(sides: &[Side], keyed: Option<&[String]>) -> Vec<usize> {
    let envs: Vec<_> = sides.iter().map(|s| keyed_env(&s.env, keyed)).collect();
    (0..sides.len()).map(|i| (0..=i).find(|j| envs[*j] == envs[i]).unwrap_or(i)).collect()
}

/// `1-guard_inline-0`: the index, the first switch's name and value.
pub fn slug(n: usize, env: &[(String, String)]) -> String {
    let Some((k, v)) = env.first() else { return format!("{n}-plain") };
    let clean = |s: &str, max: usize| -> String {
        s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).take(max).collect()
    };
    format!("{n}-{}-{}", clean(k.trim_start_matches("VICTORY_"), 24), clean(v, 10))
}

/// `MemAvailable` of a `/proc/meminfo` text, kB.
pub fn mem_available_kib(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.split_whitespace().next()?.parse().ok())
}

/// Waits until `read()` reports at least `need_kib`, polling every `step`, at most `limit`.
/// `sleep` is the clock (a test passes a no-op). Returns the last reading.
pub fn wait_for_ram(
    mut read: impl FnMut() -> Option<u64>,
    need_kib: u64,
    step: Duration,
    limit: Duration,
    mut sleep: impl FnMut(Duration),
    mut say: impl FnMut(String),
) -> Result<u64> {
    let mut waited = Duration::ZERO;
    loop {
        let now = read().unwrap_or(u64::MAX);
        if now >= need_kib {
            return Ok(now);
        }
        if waited >= limit {
            bail!("MemAvailable {} MiB stayed under {} MiB for {} s: not starting the load", now >> 10, need_kib >> 10, limit.as_secs());
        }
        say(format!("ab-live       waiting for RAM: {} MiB available, need {} MiB ({} s of {} s)", now >> 10, need_kib >> 10, waited.as_secs(), limit.as_secs()));
        sleep(step);
        waited += step;
    }
}

/// The signs that the card (not the title) is in trouble. Any hit ends the A/B.
pub fn card_level<'a>(lines: impl Iterator<Item = &'a str>, xid: Option<&str>, lost: u64) -> Option<String> {
    if let Some(x) = xid {
        return Some(format!("kernel Xid during the run: {x}"));
    }
    if lost > 0 {
        return Some(format!("device lost {lost}x"));
    }
    const MARKERS: [&str; 6] = [
        "GPU is probably locked",
        "can't alloc VA space",
        "FAULT_UNBOUND_INST_BLOCK",
        "TLB invalidation",
        "GSP Timeout",
        "vkCreateDevice failed",
    ];
    for l in lines {
        if let Some(m) = MARKERS.iter().find(|m| l.contains(*m)) {
            return Some(format!("`{m}` in the log"));
        }
        if l.contains("vkCreateDevice") && (l.contains("fail") || l.contains("Err")) {
            return Some("vkCreateDevice failed".to_owned());
        }
        if let Some(at) = l.find("Xid ") {
            let n: String = l[at + 4..].chars().take_while(char::is_ascii_digit).collect();
            if matches!(n.as_str(), "8" | "62" | "79" | "119" | "120" | "154" | "175") {
                return Some(format!("Xid {n} in the log"));
            }
        }
    }
    None
}

/// Why a side's warm did not serve it, or `None` when it did (or nothing needed warming):
/// an error, a stall/crash/non-zero exit (`Summary::failure`).
pub fn warm_failure(warmed: &Result<Option<crate::warm_auto::Summary>>) -> Option<String> {
    match warmed {
        Err(why) => Some(format!("{why:#}")),
        Ok(Some(s)) => s.failure(),
        Ok(None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(s: &[Side]) -> Vec<&str> {
        s.iter().map(|s| s.name.as_str()).collect()
    }

    #[test]
    fn a_failed_warm_is_named_and_a_good_or_absent_one_is_not() {
        use crate::warm_auto::Summary;
        let ok = Summary { built: 3, ..Summary::default() };
        assert_eq!(warm_failure(&Ok(Some(ok))), None);
        assert_eq!(warm_failure(&Ok(None)), None);
        let cached = Summary { note: Some("1 entries, all in the built index".into()), ..Summary::default() };
        assert_eq!(warm_failure(&Ok(Some(cached))), None);
        let stalled = Summary { note: Some("failed: translate --warm printed nothing for 20 min".into()), ..Summary::default() };
        assert!(warm_failure(&Ok(Some(stalled))).unwrap().contains("20 min"));
        assert!(warm_failure(&Err(anyhow::anyhow!("no disk"))).unwrap().contains("no disk"));
        let cold = Summary { built: 0, refused: 1487, ..Summary::default() };
        assert!(warm_failure(&Ok(Some(cold))).unwrap().contains("1487 of 1487"));
        let few = Summary { built: 500, refused: 10, ..Summary::default() };
        assert_eq!(warm_failure(&Ok(Some(few))), None);
        let many = Summary { built: 100, refused: 20, ..Summary::default() };
        assert!(warm_failure(&Ok(Some(many))).is_some());
        // b37: the one known refusal of a small top-up warm is not a failure.
        let topup = Summary { built: 2, refused: 1, ..Summary::default() };
        assert_eq!(warm_failure(&Ok(Some(topup))), None);
        assert!(!AbOptions::default().allow_cold, "a failed warm refuses its side unless --ab-allow-cold");
    }

    #[test]
    fn sides_split_on_name_equals_like_replay_ab() {
        let s = parse_sides("VICTORY_GUARD_INLINE=0;VICTORY_X=1,0,0,1,VICTORY_GUARD_INLINE=auto").unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].env, vec![("VICTORY_GUARD_INLINE".into(), "0".into()), ("VICTORY_X".into(), "1,0,0,1".into())]);
        assert_eq!(s[1].env, vec![("VICTORY_GUARD_INLINE".into(), "auto".into())]);
        assert_eq!(names(&s), ["0-guard_inline-0", "1-guard_inline-auto"]);
    }

    #[test]
    fn a_lone_side_gets_a_plain_baseline_and_plain_is_a_side() {
        let s = parse_sides("VICTORY_LICM=spec").unwrap();
        assert_eq!(names(&s), ["0-plain", "1-licm-spec"]);
        assert!(s[0].env.is_empty());
        let p = parse_sides("plain,VICTORY_A=1,VICTORY_B=2").unwrap();
        assert_eq!(names(&p), ["0-plain", "1-a-1", "2-b-2"]);
        assert!(parse_sides("  ").is_err());
        assert!(parse_sides("novalue;x").is_err());
    }

    #[test]
    fn sides_that_differ_only_in_runtime_switches_share_one_warm() {
        let keyed = vec!["VICTORY_GUARD_INLINE".to_owned(), "VICTORY_LICM".to_owned()];
        let sides = parse_sides("plain,VICTORY_GUARD_INLINE=0,VICTORY_PTR_CHECK=1,VICTORY_GUARD_INLINE=0;VICTORY_X=2").unwrap();
        // plain, a keyed switch, a runtime-only switch (same translation as plain), keyed again with a runtime extra.
        assert_eq!(warm_owners(&sides, Some(&keyed)), vec![0, 1, 0, 1]);
        // With no key list every switch counts.
        assert_eq!(warm_owners(&sides, None), vec![0, 1, 2, 3]);
        assert!(keyed_env(&sides[2].env, Some(&keyed)).is_empty());
    }

    /// The A/B switches of 2026-12-12 against the `--key-vars` list of that tree (the
    /// translator side is pinned by `victory-shaders`' `key_audit_tests`): every translator
    /// switch warms on its own, the view swizzle shares the plain warm.
    #[test]
    fn todays_switches_split_or_share_warms_by_their_key() {
        let keyed: Vec<String> = ["VICTORY_GVN_ROOT", "VICTORY_GVN_SMEM", "VICTORY_LIFT_LEGACY_WIDE", "VICTORY_BARRIER_SCALAR_CMP", "VICTORY_ROTATED_LOOPS", "VICTORY_GPL"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let sides = parse_sides(
            "plain,VICTORY_SRV_SWIZZLE=1,VICTORY_GVN_ROOT=1,VICTORY_GVN_SMEM=1,VICTORY_LIFT_LEGACY_WIDE=1,VICTORY_BARRIER_SCALAR_CMP=1,VICTORY_ROTATED_LOOPS=1,VICTORY_GVN_ROOT=1;VICTORY_SRV_SWIZZLE=1,VICTORY_PTR_PAGEDIR=1",
        )
        .unwrap();
        assert_eq!(warm_owners(&sides, Some(&keyed)), vec![0, 0, 2, 3, 4, 5, 6, 2, 0]);
        assert_eq!(keyed_env(&sides[7].env, Some(&keyed)), vec![("VICTORY_GVN_ROOT".to_owned(), "1".to_owned())]);
    }

    #[test]
    fn meminfo_and_the_wait() {
        assert_eq!(mem_available_kib("MemTotal: 1 kB\nMemAvailable:   20971520 kB\n"), Some(20_971_520));
        let mut readings = vec![8 << 20, 9 << 20, 15 << 20].into_iter();
        let mut said = 0;
        let got = wait_for_ram(|| readings.next(), 14 << 20, Duration::from_secs(15), Duration::from_secs(60), |_| {}, |_| said += 1).unwrap();
        assert_eq!(got, 15 << 20);
        assert_eq!(said, 2);
        let err = wait_for_ram(|| Some(1 << 20), 14 << 20, Duration::from_secs(15), Duration::from_secs(30), |_| {}, |_| {}).unwrap_err();
        assert!(err.to_string().contains("not starting the load"), "{err}");
    }

    #[test]
    fn card_level_signs_end_the_ab() {
        let quiet = ["WARN a null host pipeline was bound", "INFO Xid-like words"];
        assert_eq!(card_level(quiet.iter().copied(), None, 0), None);
        assert!(card_level(quiet.iter().copied(), Some("Xid 109"), 0).unwrap().contains("Xid 109"));
        assert!(card_level(quiet.iter().copied(), None, 1).unwrap().contains("device lost"));
        assert!(card_level(["NVRM: Xid 154, GPU needs reset"].into_iter(), None, 0).unwrap().contains("Xid 154"));
        assert!(card_level(["NVRM: Xid 1540 x"].into_iter(), None, 0).is_none());
        assert!(card_level(["BAR1 can't alloc VA space"].into_iter(), None, 0).is_some());
        assert!(card_level(["vkCreateDevice returned Err(ERROR_DEVICE_LOST)"].into_iter(), None, 0).is_some());
    }
}
