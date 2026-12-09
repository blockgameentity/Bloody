//! `victory replay <vcap> --ab SIDE,SIDE`: the frame under each override set,
//! each in a fresh process (a process reads its switches once), one after the
//! other (one GPU run at a time), then the pass targets compared.
//!
//! A side is `VAR=value` entries joined with `;`; sides are separated by a
//! comma that is followed by `NAME=` (so `VICTORY_FRAGMENT_TEST=1,0,0,1` is one
//! value). `--ab` once = baseline against that side. A side that fails ends the
//! A/B: a run that faulted is not followed by another.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};

use super::replay::{Args, parse_override};
use super::replay_diff as pix;

/// `--ab` text into sides, each a list of `VAR=value` (an empty list is the baseline).
pub fn parse_sides(text: &str) -> anyhow::Result<Vec<Vec<String>>> {
    let mut pieces: Vec<String> = Vec::new();
    for part in text.split(',') {
        let starts_assignment = part.split_once('=').is_some_and(|(n, _)| {
            !n.is_empty() && n.starts_with(|c: char| c.is_ascii_uppercase()) && n.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        });
        match pieces.last_mut() {
            Some(last) if !starts_assignment && part.trim() != "none" => {
                last.push(',');
                last.push_str(part);
            }
            _ => pieces.push(part.to_owned()),
        }
    }
    let mut sides = Vec::new();
    for piece in pieces {
        let mut side = Vec::new();
        for assignment in piece.split(';').filter(|a| !a.trim().is_empty() && a.trim() != "none") {
            parse_override(assignment.trim())?;
            side.push(assignment.trim().to_owned());
        }
        sides.push(side);
    }
    if sides.is_empty() {
        bail!("--ab {text:?}: no sides");
    }
    Ok(sides)
}

/// All sides to run: a lone side is compared against the plain replay.
pub fn sides_of(ab: &[String]) -> anyhow::Result<Vec<Vec<String>>> {
    let mut sides = Vec::new();
    for text in ab {
        sides.extend(parse_sides(text)?);
    }
    if sides.len() == 1 {
        sides.insert(0, Vec::new());
    }
    if sides.len() < 2 {
        bail!("--ab wants two sides (or one, against the plain replay)");
    }
    Ok(sides)
}

fn name(i: usize, side: &[String]) -> String {
    let tag: String = side
        .iter()
        .map(|a| a.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect::<String>())
        .collect::<Vec<_>>()
        .join("+");
    let tag: String = tag.chars().take(48).collect();
    format!("side-{}{}", (b'a' + i as u8) as char, if tag.is_empty() { "-plain".to_owned() } else { format!("-{tag}") })
}

fn run_side(args: &Args, dir: &Path, side: &[String]) -> anyhow::Result<String> {
    std::fs::create_dir_all(dir)?;
    let mut cmd = Command::new(std::env::current_exe().context("current_exe")?);
    cmd.arg("replay").arg(&args.capture).arg("--out").arg(dir).arg("--frames").arg(args.frames.to_string());
    for o in args.overrides.iter().chain(side) {
        cmd.arg("--override").arg(o);
    }
    if args.allow_incomplete {
        cmd.arg("--allow-incomplete");
    }
    if args.no_relocate {
        cmd.arg("--no-relocate");
    }
    if let Some(rpf) = &args.retranslate {
        cmd.arg("--retranslate").arg(rpf).arg("--retranslate-stages").arg(&args.retranslate_stages);
    }
    let log = dir.join("replay.txt");
    let file = std::fs::File::create(&log)?;
    cmd.stdout(file.try_clone()?).stderr(file).stdin(Stdio::null());
    let mut child = cmd.spawn().context("spawning the replay")?;
    let limit = Duration::from_secs(args.timeout);
    let began = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if began.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            bail!("replay timed out after {} s (killed); see {}", args.timeout, log.display());
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    if !status.success() {
        let tail: Vec<&str> = text.lines().rev().take(12).collect();
        bail!("replay exited with {status}; last lines of {}:\n{}", log.display(), tail.into_iter().rev().collect::<Vec<_>>().join("\n"));
    }
    Ok(text)
}

fn summary_lines(text: &str) -> String {
    text.lines()
        .filter(|l| ["executed", "pipelines:", "shaders:", "wrote ", "WARNING"].iter().any(|k| l.starts_with(k) || l.contains(k)))
        .map(|l| format!("    {l}\n"))
        .collect()
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let sides = sides_of(&args.ab)?;
    let root = args.out.clone().unwrap_or_else(|| PathBuf::from("target/loop/replay-ab"));
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut report = String::new();
    for (i, side) in sides.iter().enumerate() {
        let dir = root.join(name(i, side));
        let label = if side.is_empty() { "plain".to_owned() } else { side.join(" ") };
        println!("side {}: {label}", (b'a' + i as u8) as char);
        let text = run_side(args, &dir, side).with_context(|| format!("side {} ({label}) failed; the A/B stops here", (b'a' + i as u8) as char))?;
        let s = summary_lines(&text);
        print!("{s}");
        let _ = writeln!(report, "side {} {label}\n{s}", (b'a' + i as u8) as char);
        dirs.push(dir);
    }
    let table = compare(&dirs[0], &dirs[1], &root)?;
    print!("{table}");
    report.push_str(&table);
    std::fs::write(root.join("ab.txt"), report)?;
    Ok(())
}

/// Per pass target: non-zero share on each side and the pixels that changed;
/// writes `picture-diff.png` (the presented target, else the most changed) and a diff per changed target.
pub fn compare(a: &Path, b: &Path, root: &Path) -> anyhow::Result<String> {
    let (ta, tb) = (pix::targets(a), pix::targets(b));
    let mut s = format!("{:<28} {:>9} {:>9} {:>12}\n", "pass target", "nonzero A", "nonzero B", "changed px");
    let mut best: Option<(u64, String, u32, u32, Vec<u8>)> = None;
    let mut presented: Option<(u64, u32, u32, Vec<u8>)> = None;
    let (mut changed_targets, mut total) = (0usize, 0u64);
    for (name, pa) in &ta {
        let Some(pb) = tb.get(name) else {
            let _ = writeln!(s, "{name:<28} only on side A");
            continue;
        };
        let (ia, ib) = (pix::read_png(pa)?, pix::read_png(pb)?);
        match pix::diff(&ia, &ib) {
            Some((moved, pic)) => {
                let _ = writeln!(s, "{name:<28} {:>8.2}% {:>8.2}% {moved:>12}", pix::nonzero_percent(&ia), pix::nonzero_percent(&ib));
                if moved > 0 {
                    changed_targets += 1;
                    total += moved;
                    let out = root.join(format!("diff-{name}"));
                    std::fs::write(&out, victory_vulkan::png::rgba_png(ia.w, ia.h, &pic))?;
                    if best.as_ref().is_none_or(|b| moved > b.0) {
                        best = Some((moved, name.clone(), ia.w, ia.h, pic.clone()));
                    }
                }
                if name == "presented.png" {
                    presented = Some((moved, ia.w, ia.h, pic));
                }
            }
            None => {
                let _ = writeln!(s, "{name:<28} size differs: {}x{} vs {}x{}", ia.w, ia.h, ib.w, ib.h);
            }
        }
    }
    for name in tb.keys().filter(|n| !ta.contains_key(*n)) {
        let _ = writeln!(s, "{name:<28} only on side B");
    }
    if ta.is_empty() && tb.is_empty() {
        s.push_str("no pass targets were written (--out is where a replay reads them back)\n");
    }
    let _ = writeln!(s, "{changed_targets} of {} target(s) changed, {total} px in all", ta.len());
    let pick = presented.filter(|p| p.0 > 0).map(|(m, w, h, p)| (m, "presented.png".to_owned(), w, h, p)).or(best);
    if let Some((moved, name, w, h, pic)) = pick {
        let path = root.join("picture-diff.png");
        std::fs::write(&path, victory_vulkan::png::rgba_png(w, h, &pic))?;
        let _ = writeln!(s, "picture-diff.png: {name}, {moved} px moved (magenta) -> {}", path.display());
    } else {
        let _ = writeln!(s, "no pixel moved between the sides");
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sides_split_on_commas_before_a_name() {
        let s = parse_sides("VICTORY_FRAGMENT_TEST=1,0,0,1,VICTORY_FRAGMENT_TEST=0,1,0,1").unwrap();
        assert_eq!(s, vec![vec!["VICTORY_FRAGMENT_TEST=1,0,0,1"], vec!["VICTORY_FRAGMENT_TEST=0,1,0,1"]]);
        let s = parse_sides("VICTORY_A=1;VICTORY_B=2,none").unwrap();
        assert_eq!(s, vec![vec!["VICTORY_A=1", "VICTORY_B=2"], vec![]]);
        assert!(parse_sides("PATH=/x").is_err());
    }

    #[test]
    fn one_side_is_compared_with_the_plain_replay() {
        let s = sides_of(&["VICTORY_X=1".to_owned()]).unwrap();
        assert_eq!(s, vec![Vec::<String>::new(), vec!["VICTORY_X=1".to_owned()]]);
        assert!(sides_of(&[]).is_err());
        assert_eq!(sides_of(&["VICTORY_X=1,VICTORY_X=2".into()]).unwrap().len(), 2);
    }

    #[test]
    fn the_table_counts_changed_pixels_per_target() {
        let root = std::env::temp_dir().join(format!("ab-{}", std::process::id()));
        for (side, px) in [("a", [0u8, 0, 0, 255, 9, 9, 9, 255]), ("b", [0u8, 0, 0, 255, 9, 9, 8, 255])] {
            std::fs::create_dir_all(root.join(side)).unwrap();
            std::fs::write(root.join(side).join("presented.png"), victory_vulkan::png::rgba_png(2, 1, &px)).unwrap();
        }
        let t = compare(&root.join("a"), &root.join("b"), &root).unwrap();
        assert!(t.contains("presented.png") && t.contains("50.00%") && t.contains("1 of 1 target(s) changed"), "{t}");
        assert!(root.join("picture-diff.png").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
