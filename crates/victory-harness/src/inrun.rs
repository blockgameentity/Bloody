//! `--ab-variants` / `--ab-switches`: several questions answered by one load (`victory_core::ab`). This half
//! takes the flags, refuses what would not measure what it says, warms each variant and tells the child; the
//! run file it writes is read by [`crate::inrun_report`].

use std::path::Path;

use anyhow::{Context, Result, bail};
use victory_core::ab::{self, Arm, live};

use crate::cli::Options;

/// What the `--ab-variants` family of flags set.
#[derive(Clone, Debug, Default)]
pub struct Flags {
    pub variants: Vec<Arm>,
    pub hashes: Vec<String>,
    pub variant_block: Option<u64>,
    pub switches: Vec<Arm>,
    pub switch_block: Option<u64>,
    pub settle: Option<u64>,
    /// `--ab-from S`: switch blocks started before this are left out (default: the first half).
    pub from_s: Option<f64>,
}

/// The arms of `'VAR=v;VAR=v,VAR=v'` (the `--ab-live` side syntax; the base is implicit).
fn arms(spec: &str) -> Result<Vec<Arm>> {
    Ok(crate::ab_sides::parse_sides(spec)?.into_iter().map(|s| s.env).filter(|e| !e.is_empty()).collect())
}

/// `h1,h2` or `@file` (any hex words of 8 digits or more in it, so a `hot-shaders.txt` or a list of
/// `compute:HASH` lines works).
fn hashes(spec: &str) -> Result<Vec<String>> {
    let text = match spec.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path).with_context(|| format!("--ab-hashes: reading {path}"))?,
        None => spec.to_owned(),
    };
    let mut out: Vec<String> = Vec::new();
    for word in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if word.len() >= 8 && word.bytes().all(|b| b.is_ascii_hexdigit()) {
            let w = word.to_ascii_lowercase();
            if !out.contains(&w) {
                out.push(w);
            }
        }
    }
    Ok(out)
}

/// A side can only turn the table mirror off, and only where the run itself copies at the submission; anything else
/// would compare two equal arms.
fn mirror_base(sides: &[Arm], base: Option<&str>) -> Result<()> {
    let named = |v: &(String, String)| v.0 == "VICTORY_TABLE_MIRROR";
    if sides.iter().flatten().any(|v| named(v) && !matches!(v.1.as_str(), "0" | "off")) {
        bail!("--ab-switches: VICTORY_TABLE_MIRROR can only be turned off in a side (=0)");
    }
    if sides.iter().flatten().any(named) && !matches!(base.map(str::trim), Some("issue" | "issue-all")) {
        bail!("--ab-switches: VICTORY_TABLE_MIRROR=0 needs a run with VICTORY_TABLE_MIRROR=issue or =issue-all in its environment");
    }
    Ok(())
}

impl Flags {
    pub fn enabled(&self) -> bool {
        !self.variants.is_empty() || !self.switches.is_empty()
    }

    pub fn flag(&mut self, name: &str, value: &str) -> Result<()> {
        let number = || value.trim().parse::<u64>().with_context(|| format!("{name} wants a whole count, not `{value}`"));
        match name {
            "--ab-variants" => self.variants = arms(value)?,
            "--ab-hashes" => self.hashes = hashes(value)?,
            "--ab-variant-block" => self.variant_block = Some(number()?.max(1)),
            "--ab-switches" => self.switches = arms(value)?,
            "--ab-switch-block" => self.switch_block = Some(number()?.max(2)),
            "--ab-switch-settle" => self.settle = Some(number()?),
            "--ab-from" => self.from_s = Some(value.trim().parse().with_context(|| format!("--ab-from wants seconds, not `{value}`"))?),
            _ => bail!("unknown flag {name}"),
        }
        Ok(())
    }

    /// Refuses before anything is warmed or launched. `no_ab_live` = `--ab-live` is not also given.
    pub fn check(&self, no_ab_live: bool) -> Result<()> {
        let spare = !self.hashes.is_empty() || self.variant_block.is_some() || self.switch_block.is_some() || self.settle.is_some() || self.from_s.is_some();
        if !self.enabled() {
            if spare {
                bail!("the in-run A/B flags need --ab-variants or --ab-switches");
            }
            return Ok(());
        }
        if !no_ab_live {
            bail!("--ab-variants/--ab-switches measure inside one load: not with --ab-live");
        }
        if !self.variants.is_empty() {
            ab::check_variants(&self.variants, victory_shaders::fast_cache::key_vars()).map_err(|e| anyhow::anyhow!("--ab-variants: {e}"))?;
            if self.hashes.is_empty() {
                bail!("--ab-variants needs --ab-hashes (hashes of 8 digits or more, or @file)");
            }
        }
        if !self.switches.is_empty() {
            live::parse_all(&self.switches).map_err(|e| anyhow::anyhow!("--ab-switches: {e}"))?;
            mirror_base(&self.switches, std::env::var("VICTORY_TABLE_MIRROR").ok().as_deref())?;
            crate::inrun_base::check(&self.switches, !self.variants.is_empty(), |k| std::env::var(k).ok())?;
        }
        Ok(())
    }

    /// The child's variables; `out` is the run file.
    pub fn env(&self, out: &Path) -> Vec<(&'static str, String)> {
        if !self.enabled() {
            return Vec::new();
        }
        let mut env = vec![(ab::OUT_ENV, out.display().to_string())];
        if !self.variants.is_empty() {
            env.push((ab::VARIANTS_ENV, ab::format_arms(&self.variants)));
            env.push((ab::HASHES_ENV, self.hashes.join(",")));
            env.push(("VICTORY_GPU_TIMESTAMPS", "1".to_owned()));
            env.extend(self.variant_block.map(|n| (ab::VARIANT_BLOCK_ENV, n.to_string())));
        }
        if !self.switches.is_empty() {
            env.push((ab::SWITCHES_ENV, ab::format_arms(&self.switches)));
            env.extend(self.switch_block.map(|n| (ab::SWITCH_BLOCK_ENV, n.to_string())));
            env.extend(self.settle.map(|n| (ab::SWITCH_SETTLE_ENV, n.to_string())));
        }
        env
    }

    /// Gives the child of attempt `attempt` its variables and answers its run file, this attempt's alone (a
    /// stale one is removed, not read back).
    pub fn hand_to(&self, cmd: &mut std::process::Command, out: &Path, attempt: impl std::fmt::Display) -> std::path::PathBuf {
        let path = out.join(format!("ab-run-{attempt}.tsv"));
        if self.enabled() {
            let _ = std::fs::remove_file(&path);
            cmd.envs(self.env(&path));
        }
        path
    }

    /// Warms every variant arm (the pipelines of the warm book that hold a listed hash), then the base when `--warm-auto` was not already going to (the modules of a
    /// variant exist only if its warm made them).
    pub fn warm(&self, options: &Options) {
        if self.variants.is_empty() {
            return;
        }
        let mut with = options.clone();
        with.warm_auto = true;
        for (i, arm) in self.variants.iter().enumerate() {
            println!("warm          in-run variant v{}: {}", i + 1, ab::format_arm(arm));
            let warmed = crate::warm_auto::auto_of(&with, arm, &self.hashes);
            if let Some(why) = crate::ab_sides::warm_failure(&warmed) {
                println!("warm          v{} FAILED: {why} (its missing modules run the base, and are counted)", i + 1);
            }
        }
        if !options.warm_auto
            && let Err(why) = crate::warm_auto::auto(&with)
        {
            println!("warm          skipped: {why:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(pairs: &[(&str, &str)]) -> Flags {
        let mut f = Flags::default();
        for (k, v) in pairs {
            f.flag(k, v).unwrap();
        }
        f
    }

    #[test]
    fn flags_become_the_childs_environment() {
        let f = flags(&[
            ("--ab-variants", "VICTORY_GVN_ROOT=0,VICTORY_GVN_SMEM=1;VICTORY_LICM_SMEM=1"),
            ("--ab-hashes", "compute:3476ab18cafe0000,zz,627e7923deadbeef"),
            ("--ab-switches", "VICTORY_BIND_FACTS=0"),
        ]);
        f.check(true).unwrap();
        assert!(f.check(false).is_err(), "not with --ab-live");
        assert_eq!(f.hashes, ["3476ab18cafe0000", "627e7923deadbeef"]);
        let env = f.env(Path::new("/o/ab-run-0.tsv"));
        let get = |k: &str| env.iter().find(|e| e.0 == k).map(|e| e.1.as_str());
        assert_eq!(get(ab::VARIANTS_ENV), Some("VICTORY_GVN_ROOT=0|VICTORY_GVN_SMEM=1;VICTORY_LICM_SMEM=1"));
        assert_eq!(get(ab::SWITCHES_ENV), Some("VICTORY_BIND_FACTS=0"));
        assert_eq!(get("VICTORY_GPU_TIMESTAMPS"), Some("1"));
        assert!(Flags::default().env(Path::new("x")).is_empty());
    }

    #[test]
    fn the_table_mirror_is_only_turned_off_and_only_over_a_run_that_has_it() {
        let side = |v| flags(&[("--ab-switches", v)]).switches;
        let off = side("VICTORY_TABLE_MIRROR=0");
        for base in ["issue", "issue-all"] {
            mirror_base(&off, Some(base)).unwrap();
        }
        for base in [None, Some("0"), Some("1")] {
            assert!(mirror_base(&off, base).is_err(), "{base:?}");
        }
        assert!(mirror_base(&side("VICTORY_TABLE_MIRROR=1"), Some("issue")).is_err());
        mirror_base(&side("VICTORY_BIND_FACTS=0"), None).unwrap();
    }

    #[test]
    fn what_would_not_measure_is_refused_before_the_launch() {
        for bad in [
            vec![("--ab-variants", "VICTORY_PTR_CHECK=0"), ("--ab-hashes", "3476ab18")],
            vec![("--ab-variants", "VICTORY_BIND_FACTS=0"), ("--ab-hashes", "3476ab18")],
            vec![("--ab-variants", "VICTORY_GVN_ROOT=0")],
            vec![("--ab-switches", "VICTORY_CH_BOOK_FX=0")],
            vec![("--ab-switches", "VICTORY_GVN_ROOT=0")],
            vec![("--ab-hashes", "3476ab18")],
        ] {
            assert!(flags(&bad).check(true).is_err(), "{bad:?}");
        }
    }
}
