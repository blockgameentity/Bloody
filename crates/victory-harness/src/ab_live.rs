//! `--ab-live 'SIDE,SIDE,...'`: the live A/B the runner used to script by hand.
//!
//! For each side, one after another: wait for RAM, warm the pipelines under
//! that side's env (every switch changes the translation hash, so a side not
//! warmed with its own env measures compile stalls, not the switch), run the
//! same load with the same flags, and keep the report. `ab-live.txt` /
//! `ab-live.json` put the sides next to each other. A card-level sign (any
//! kernel Xid, a lost device, BAR1 exhaustion, ...) ends the whole A/B.

use anyhow::Result;

use crate::ab_report::{self, SideResult};
use crate::ab_sides::{self, AbOptions, Side};
use crate::budget::{self, Budget};
use crate::cli::Options;

/// The env a side's child gets on top of its own switches: timestamps on, so
/// GPU ms/frame and the per-pipeline table exist (both sides pay the same).
const BASE_ENV: [(&str, &str); 1] = [("VICTORY_GPU_TIMESTAMPS", "1")];

fn side_env(ab: &AbOptions, side: &Side) -> Vec<(String, String)> {
    let _ = ab;
    let mut env = side.env.clone();
    for (k, v) in BASE_ENV {
        if !env.iter().any(|(ek, _)| ek == k) {
            env.push((k.to_owned(), v.to_owned()));
        }
    }
    env
}

/// The whole A/B. Returns an error when it was aborted or a side failed to start.
pub fn run(options: &Options, budget: &Budget) -> Result<()> {
    let ab = &options.ab;
    let mut results: Vec<SideResult> = Vec::new();
    let mut aborted: Option<String> = None;
    println!("ab-live       {} sides{}", ab.sides.len(), if ab.warm_only { " (warm only)" } else { "" });
    for (i, side) in ab.sides.iter().enumerate() {
        println!("ab-live       side {i}: {} = {}", side.name, ab_report::env_label(&side.env));
    }
    // The switches a warm depends on, asked of the binary that will warm: sides that differ only in
    // the rest share the warm of the first side with the same keyed env (nothing to build twice).
    let keyed = crate::warm_auto::key_vars(&crate::hot_shaders::resolve_victory_bin(&options.command));
    if keyed.is_none() {
        println!("ab-live       `victory translate --key-vars` unavailable: warming every side with its whole env");
    }
    let owners = ab_sides::warm_owners(&ab.sides, keyed.as_deref());
    let mut warm_failed: Vec<Option<String>> = vec![None; ab.sides.len()];
    for (i, side) in ab.sides.iter().enumerate() {
        println!("ab-live       === {} ===", side.name);
        let mut opts = options.clone();
        opts.out = options.out.join(&side.name);
        opts.ab = AbOptions::default();
        opts.dump_passes = options.dump_passes || ab.passes;
        std::fs::create_dir_all(&opts.out)?;
        let translation_env = side.env.clone();
        if !ab.skip_warm {
            opts.warm_auto = true;
            if owners[i] != i {
                println!("warm          shared with side {} ({}): same translation keys, nothing to build", owners[i], ab.sides[owners[i]].name);
                warm_failed[i] = warm_failed[owners[i]].clone();
            } else {
                let warmed = crate::warm_auto::auto_with_env(&opts, &ab_sides::keyed_env(&translation_env, keyed.as_deref()));
                warm_failed[i] = ab_sides::warm_failure(&warmed);
            }
            if let Some(why) = &warm_failed[i] {
                println!("warm          FAILED: {why}");
                if !ab.allow_cold {
                    aborted = Some(format!("{}: its warm failed ({why}); a cold run would measure the cache (--ab-allow-cold runs it anyway)", side.name));
                    break;
                }
            }
        }
        if ab.warm_only {
            results.push(SideResult { name: side.name.clone(), env: ab_report::env_label(&side.env), verdict: "warmed".into(), warmed_only: true, ..SideResult::default() });
            continue;
        }
        let need = ab.need_gib << 20;
        let waited = ab_sides::wait_for_ram(
            || {
                // `budget::available_ram` (MiB) is `/proc/meminfo` on Linux and `GlobalMemoryStatusEx` on Windows.
                #[cfg(windows)]
                return budget::available_ram().map(|mib| mib << 10);
                #[cfg(not(windows))]
                std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| ab_sides::mem_available_kib(&t))
            },
            need,
            std::time::Duration::from_secs(15),
            ab.ram_wait,
            std::thread::sleep,
            |l| println!("{l}"),
        );
        if let Err(why) = waited {
            aborted = Some(format!("{}: {why}", side.name));
            break;
        }
        let env = side_env(ab, side);
        let pairs: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let place = budget::admit(budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
        let report = crate::soak_run::soak_with_env(&opts, budget.max_rss << 20, 1, &pairs);
        drop(place);
        let report = match report {
            Ok(r) => r,
            Err(why) => {
                aborted = Some(format!("{}: the run could not start: {why:#}", side.name));
                break;
            }
        };
        crate::report::write_report(&opts.out, &report, &[], &[])?;
        let mut result = SideResult::from_report(&side.name, &side.env, &report);
        let sign = ab_sides::card_level(report.tail.iter().map(String::as_str), report.kernel_xid().as_deref(), report.lost.count as u64);
        if let Some(sign) = sign {
            result.aborted = Some(sign.clone());
            aborted = Some(format!("{}: card-level sign: {sign}", side.name));
        }
        result.misses = crate::ab_misses::Misses::load(&opts.out, report.pipelines.as_ref());
        result.invalid = result.misses.as_ref().and_then(|m| m.invalid(ab.max_misses));
        if let Some(why) = &result.invalid {
            println!("ab-live       {} INVALID: {why}", side.name);
        }
        results.push(result);
        write(options, &results, aborted.as_deref())?;
        if aborted.is_some() {
            break;
        }
    }
    write(options, &results, aborted.as_deref())?;
    for line in ab_report::lines(&results, aborted.as_deref()) {
        println!("{line}");
    }
    match aborted {
        Some(why) => anyhow::bail!("--ab-live aborted: {why}"),
        None => Ok(()),
    }
}

/// Rewritten after every side, so an abort leaves what ran.
fn write(options: &Options, results: &[SideResult], aborted: Option<&str>) -> Result<()> {
    std::fs::write(options.out.join("ab-live.txt"), ab_report::lines(results, aborted).join("\n") + "\n")?;
    std::fs::write(options.out.join("ab-live.json"), ab_report::json(results, aborted))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_side_always_asks_for_gpu_timestamps_unless_it_says_otherwise() {
        let ab = AbOptions::default();
        let plain = Side { name: "0-plain".into(), env: vec![] };
        assert_eq!(side_env(&ab, &plain), vec![("VICTORY_GPU_TIMESTAMPS".to_owned(), "1".to_owned())]);
        let own = Side { name: "x".into(), env: vec![("VICTORY_GPU_TIMESTAMPS".into(), "0".into())] };
        assert_eq!(side_env(&ab, &own).len(), 1);
        assert_eq!(side_env(&ab, &own)[0].1, "0");
    }
}
