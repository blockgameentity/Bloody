//! `victory replay <capture>`: runs a frame captured with `VICTORY_CAPTURE`.
//!
//! `--inspect` reads and checks the capture and needs no device (and no Nix
//! shell). Without it the frame is rebuilt on a Vulkan device and executed
//! again: run it through `scripts/gpu`, never bare.

use std::path::PathBuf;

use anyhow::{Context, bail};

#[derive(clap::Args, Debug, PartialEq)]
pub struct Args {
    /// A `frame-<n>.vcap` written by a run with `VICTORY_CAPTURE=<dir>`.
    pub capture: PathBuf,
    /// Where pass targets are written as PNG (`pass-NNN-<image>.png`, and
    /// `presented.png`). Without it nothing is read back.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Execute the frame this many times and print each time.
    #[arg(long, default_value_t = 1)]
    pub frames: u32,
    /// Set an environment variable for the replay, so the bisect tools apply
    /// to it (`VICTORY_FRAGMENT_TEST=1,0,0,1`); repeatable.
    #[arg(long = "override", value_name = "VAR=value")]
    pub overrides: Vec<String>,
    /// Read, check and describe the capture; no device.
    #[arg(long)]
    pub inspect: bool,
    /// With `--inspect`: write the capture's pipelines here as `hot-pipelines.txt` lines
    /// (`victory translate --warm-pipelines`), to warm a replay's compiles off the GPU lock.
    #[arg(long, value_name = "FILE")]
    pub hot_pipelines: Option<PathBuf>,
    /// With `--inspect`: list every submission (index, lane, command counts, dispatched pipelines).
    #[arg(long)]
    pub list: bool,
    /// With `--inspect`: print the captured indirect arguments of this submission's draws and dispatches.
    #[arg(long, value_name = "SUBMISSION")]
    pub args: Option<usize>,
    /// With `--inspect`: a command's constant buffer from the captured bytes,
    /// `SUBMISSION:COMMAND[:[sSLOT+]DESCRIPTOR_OFFSET[:WORD,WORD...]]` (defaults slot 0, 0x600, 0x72c).
    #[arg(long, value_name = "S:C[:VOFF[:W,..]]")]
    pub cb: Vec<String>,
    /// With `--inspect`: the pass targets in the replay's numbering, with streams, draws and shaders (G-buffer marked).
    #[arg(long)]
    pub passes: bool,
    /// With `--inspect`: blend, write mask and depth state at every draw of the pipelines whose label (shader hashes and names) holds this text.
    #[arg(long, value_name = "HASH|NAME")]
    pub states: Vec<String>,
    /// Run a capture that says it is incomplete (the picture is not the title's).
    #[arg(long)]
    pub allow_incomplete: bool,
    /// Do not move device addresses found in captured memory to the replay's imports.
    #[arg(long)]
    pub no_relocate: bool,
    /// A/B: the frame under each side in a fresh process, then the pass targets compared.
    /// A side is `VAR=value` entries joined with `;`; sides are comma-separated
    /// (`--ab VICTORY_X=1,VICTORY_X=2`; a lone side runs against the plain replay).
    /// `--override` entries apply to every side; `--out` is where the sides land.
    #[arg(long, value_name = "SIDE,SIDE")]
    pub ab: Vec<String>,
    /// Seconds one side may take before it is killed (`--ab`).
    #[arg(long, default_value_t = 300)]
    pub timeout: u64,
    /// Translate captured stages again from this `shaders.rpf`, under the replay's
    /// environment, so emitter probes (`VICTORY_FRAGMENT_TEST=...`) take effect.
    #[arg(long, value_name = "shaders.rpf")]
    pub retranslate: Option<PathBuf>,
    /// Which stages `--retranslate` covers (vertex stages lose the run's integer-attribute retyping).
    #[arg(long, default_value = "pixel,compute")]
    pub retranslate_stages: String,
    /// Replay only these submissions, both ends included (`0..68`, or one index).
    #[arg(long, value_name = "A..B")]
    pub streams: Option<String>,
    /// One submission per render pass and per command outside a pass (the bound state re-sent
    /// before each), each waited for under the stream bound: names a slow command.
    #[arg(long)]
    pub split: bool,
    /// Build the capture's pipelines into the on-disk pipeline caches and stop: opens a device but
    /// submits nothing, so run it under `scripts/heavy` (no GPU lock) before the locked replay.
    #[arg(long)]
    pub prepare: bool,
}

/// `VAR=value` split, refusing anything that is not a `VICTORY_*`/`VK_*` or
/// `__GL_*` variable: a replay's overrides are probes, not a shell.
pub fn parse_override(text: &str) -> anyhow::Result<(&str, &str)> {
    let (name, value) = text.split_once('=').with_context(|| format!("--override {text:?}: expected VAR=value"))?;
    let ok = name.starts_with("VICTORY_") || name.starts_with("VK_") || name.starts_with("__GL_");
    if !ok || name.contains(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')) {
        bail!("--override {name}: only VICTORY_*, VK_* and __GL_* variables may be set");
    }
    Ok((name, value))
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    if !args.ab.is_empty() {
        return super::replay_ab::run(args);
    }
    if args.inspect {
        let text = victory_gpu::framereplay::inspect(&args.capture).map_err(anyhow::Error::msg)?;
        print!("{text}");
        if args.list {
            print!("{}", victory_gpu::framereplay::submissions(&args.capture).map_err(anyhow::Error::msg)?);
        }
        if let Some(n) = args.args {
            print!("{}", victory_gpu::framereplay::indirect_args(&args.capture, n).map_err(anyhow::Error::msg)?);
        }
        for spec in &args.cb {
            match victory_gpu::framereplay::cb::report(&args.capture, spec) {
                Ok(t) => print!("{t}"),
                Err(e) => println!("cb {spec}: {e}"),
            }
        }
        if args.passes {
            print!("{}", victory_gpu::framereplay::passes::report(&args.capture).map_err(anyhow::Error::msg)?);
        }
        for needle in &args.states {
            print!("{}", victory_gpu::framereplay::states::report(&args.capture, needle).map_err(anyhow::Error::msg)?);
        }
        if let Some(out) = &args.hot_pipelines {
            let lines = victory_gpu::framereplay::hot_pipelines(&args.capture).map_err(anyhow::Error::msg)?;
            std::fs::write(out, lines).with_context(|| format!("writing {}", out.display()))?;
        }
        return Ok(());
    }
    for text in &args.overrides {
        let (name, value) = parse_override(text)?;
        // SAFETY: the replay is single-threaded here: nothing has been spawned
        // and the device is not open, so no other thread reads the environment.
        unsafe { std::env::set_var(name, value) };
        println!("override {name}={value}");
    }
    let mut options = victory_gpu::framereplay::Options::new(&args.capture);
    options.out.clone_from(&args.out);
    options.frames = args.frames;
    options.allow_incomplete = args.allow_incomplete;
    options.relocate = !args.no_relocate;
    options.retranslate.clone_from(&args.retranslate);
    options.retranslate_stages = args.retranslate_stages.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect();
    if let Some(s) = &args.streams {
        options.streams = Some(victory_gpu::framereplay::parse_streams(s).map_err(anyhow::Error::msg)?);
    }
    options.split = args.split;
    if args.prepare {
        print!("{}", victory_gpu::framereplay::prepare(&options).map_err(anyhow::Error::msg)?);
        return Ok(());
    }
    let text = victory_gpu::framereplay::run(&options).map_err(anyhow::Error::msg)?;
    print!("{text}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn the_command_line_decodes() {
        let cli = Cli::try_parse_from([
            "replay", "f.vcap", "--out", "o", "--frames", "3", "--override", "VICTORY_A=1", "--override", "VICTORY_B=x=y",
            "--allow-incomplete", "--no-relocate",
        ])
        .unwrap();
        let a = cli.args;
        assert_eq!((a.capture, a.out, a.frames), (PathBuf::from("f.vcap"), Some(PathBuf::from("o")), 3));
        assert_eq!(a.overrides, ["VICTORY_A=1", "VICTORY_B=x=y"]);
        assert!(a.allow_incomplete && a.no_relocate && !a.inspect);
        let d = Cli::try_parse_from(["replay", "f.vcap", "--inspect"]).unwrap().args;
        assert_eq!((d.frames, d.out, d.inspect), (1, None, true));
        assert!(Cli::try_parse_from(["replay"]).is_err(), "a capture is required");
    }

    #[test]
    fn overrides_are_probes_not_a_shell() {
        assert_eq!(parse_override("VICTORY_X=1,0,0,1").unwrap(), ("VICTORY_X", "1,0,0,1"));
        assert_eq!(parse_override("VICTORY_X=a=b").unwrap(), ("VICTORY_X", "a=b"));
        assert!(parse_override("PATH=/x").is_err());
        assert!(parse_override("LD_PRELOAD=x").is_err());
        assert!(parse_override("VICTORY_X").is_err());
        assert!(parse_override("VICTORY_x=1").is_err());
    }
}
