//! The command line, in one place and on every host.
//!
//! `clap` parses this program's arguments — it always has, with
//! `#[derive(Parser)]` and `#[derive(Subcommand)]` in `main.rs` — but half of
//! the *surface* was `#[cfg(windows)]`ed too: on Linux, `victory play` did not
//! exist to be asked for, so a user could not even be told why it would not
//! run. That is the wrong half to gate. A command's *arguments* are portable
//! data; only its implementation needs a host.
//!
//! So the argument structures live here, ungated, and `main.rs` gates the
//! arms: on a host without the module behind a command, the command still
//! parses, still answers `--help`, and refuses in one sentence saying what it
//! needs. [`HostOnly`] is what stands in for an arguments structure whose real
//! one is a Windows module's: it swallows whatever was typed (`--
//! trailing-var-arg`, so flags included) so that a shell's completion and
//! `--help` both work, and so the refusal is not "unexpected argument".

use std::path::PathBuf;

use clap::Args;

/// Whatever a command's arguments were, for a command this host cannot run.
#[derive(Args, Clone, Debug, Default)]
pub struct HostOnly {
    /// Kept only so that anything may be typed after the command name.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, hide = true)]
    pub rest: Vec<String>,
}

/// `victory play`: the title with this fork's settings.
///
/// The values are the title's own resize and upscaling names, so the type is
/// portable even though running it is not: `--res 1440` and `--dlss quality`
/// are checked by clap here, on any host, and a host without `play` refuses
/// after parsing instead of before it.
#[derive(Args, Clone, Debug, Default)]
pub struct Play {
    /// The title's executable. Without it: `game_scarlett_master.exe` beside
    /// this program, else in the current folder.
    pub exe: Option<PathBuf>,
    /// The Series S profile (1280x720 inside: faster, softer).
    #[arg(long)]
    pub series_s: bool,
    /// 1440: output and scene 2560x1440; 1080to1440: scene 1920x1080
    /// upscaled by the title; 4k: the stock 3840x2160 output.
    #[arg(long, default_value = "1440")]
    pub res: String,
    /// DLSS in place of the title's upscaling (needs NVIDIA's files).
    #[arg(long, default_value = "quality")]
    pub dlss: String,
    /// DLSS frame generation on from the start: frames shown for each one
    /// rendered, 2 to 6. Without it, it is off (see `--framegen-ready`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=6))]
    pub framegen: Option<u32>,
    /// Frame generation made ready but off at the start, so that the F1 menu
    /// switches it while playing.
    #[arg(long)]
    pub framegen_ready: bool,
    /// (The default now; still taken.)
    #[arg(long)]
    pub no_framegen_ready: bool,
    /// Which frame generation: auto, dlss, or fsr (2X at most).
    #[arg(long, default_value = "auto")]
    pub fg_type: String,
    /// Frames a second at most (30: the title's own rate; 1000: no cap).
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u32).range(1..=1000))]
    pub fps: u32,
    /// Add or override a switch, as often as needed: `--set VICTORY_X=1`.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    pub more: Vec<String>,
    /// Make every shader before the title starts: a while, maybe long.
    #[arg(long)]
    pub preload: bool,
}

/// What [`Warm`]'s flags are when the command cannot run: they still parse,
/// so a user gets the refusal rather than "unexpected argument".
pub type WarmLike = HostOnly;

/// `victory cache-pipelines`: make the host pipelines of every pipeline the title ever
/// created, so the driver's cache on disk already has them.
#[derive(Args, Clone, Debug)]
pub struct Warm {
    /// Processes at once (default: two thirds of the logical cores).
    #[arg(long)]
    pub jobs: Option<usize>,
    /// At most this many pipelines.
    #[arg(long)]
    pub limit: Option<usize>,
    /// Those made before too.
    #[arg(long)]
    pub again: bool,
    /// Only the pipelines earlier runs drew with.
    #[arg(long)]
    pub used: bool,
    /// (What the processes it starts are given.)
    #[arg(long, hide = true)]
    pub these: Option<String>,
}

/// `victory precompile`: `cache-shaders` and then `cache-pipelines` over the title's folder.
#[derive(Args, Clone, Debug)]
pub struct Preload {
    /// The title's folder (default: the configured game folder).
    pub paths: Vec<PathBuf>,
    /// Threads and processes for each of its steps, to leave the rest of the
    /// PC free (default: `VICTORY_PRELOAD_JOBS`, else each step's own).
    #[arg(long)]
    pub jobs: Option<usize>,
}

/// `victory upscaler-check`: what loads and what this GPU supports, without
/// the title.
#[derive(Args, Clone, Debug)]
pub struct UpscalerCheck {
    /// The output size, `<width>x<height>`.
    #[arg(long, default_value = "2560x1440")]
    pub output: String,
    /// Make the host device and run DLSS on it.
    #[arg(long)]
    pub device: bool,
    /// Present for three seconds with frame generation (with --device).
    #[arg(long)]
    pub present: bool,
}

/// The `--res` values the title can be resized to. `play` validates with
/// this list, so a name clap accepted is a name the patch knows.
pub const RESOLUTIONS: &[&str] = &["1440", "1080to1440", "4k"];

/// The `--dlss` values: the modes `streamline::plan::Mode` names.
pub const DLSS_MODES: &[&str] = &["off", "dlaa", "quality", "balanced", "performance", "ultraperformance"];

/// The `--fg-type` values: which frame generation to use.
pub const FG_TYPES: &[&str] = &["auto", "dlss", "fsr"];

/// The refusal a command gives on a host that cannot run it: one sentence,
/// naming what it needs.
pub fn host_only(command: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "`victory {command}` is only implemented on Windows: what it does lives \
         in the fork's D3D12 half (`victory-windows`, and `victory-gpu`'s host \
         modules), not in the Vulkan backend. It still parses here so that this \
         is the answer rather than \"no such command\". `victory run` (and \
         `victory translate` / `victory cache-shaders`) work on every host."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    /// The commands here parse on any host, and a Windows-only one still
    /// answers by refusing rather than by not existing.
    #[test]
    fn a_host_only_command_still_clap_parses() {
        #[derive(Parser)]
        #[command(name = "victory")]
        struct Cli {
            #[command(subcommand)]
            command: Cmd,
        }
        #[derive(clap::Subcommand)]
        enum Cmd {
            Warm(HostOnly),
            Preload(Preload),
        }

        let cli = Cli::parse_from(["victory", "warm", "--jobs", "4", "--again"]);
        let Cmd::Warm(rest) = cli.command else {
            panic!("warm");
        };
        // The flags went into `rest`: a command whose real arguments are a
        // Windows module's must not fail on the flags it would have taken.
        assert_eq!(rest.rest, vec!["--jobs", "4", "--again"]);

        let cli = Cli::parse_from(["victory", "preload", "/game", "--jobs", "2"]);
        let Cmd::Preload(preload) = cli.command else {
            panic!("preload");
        };
        assert_eq!(preload.paths, vec![PathBuf::from("/game")]);
        assert_eq!(preload.jobs, Some(2));
    }

    /// The refusal names the command, so a user knows which one to stop trying.
    #[test]
    fn the_refusal_names_the_command() {
        let message = host_only("warm").to_string();
        assert!(message.contains("victory warm"), "{message}");
        assert!(message.contains("Windows"), "{message}");
        assert!(message.contains("victory run"), "and what does work: {message}");
    }

    /// `preload` with nothing after it means the configured folder, which is
    /// what an empty paths list says.
    #[test]
    fn preload_takes_no_paths() {
        // The binary's own name comes first, as it does on a real command line.
        let preload = Preload::parse_from_values(["victory", "preload"]);
        assert!(preload.paths.is_empty());
        assert_eq!(preload.jobs, None);
    }

    impl Preload {
        /// Parses `argv` as a `preload` subcommand, for a test.
        fn parse_from_values<const N: usize>(argv: [&str; N]) -> Preload {
            #[derive(Parser)]
            struct Cli {
                #[command(subcommand)]
                command: Cmd,
            }
            #[derive(clap::Subcommand)]
            enum Cmd {
                Preload(Preload),
            }
            match Cli::parse_from(argv).command {
                Cmd::Preload(preload) => preload,
            }
        }
    }
}
