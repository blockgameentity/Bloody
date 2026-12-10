//! Argument structures of the commands that take more than a few flags.
//!
//! Every command runs on every host; what differs per host is the
//! implementation behind it (`precompile` builds D3D12 pipelines on Windows
//! and Vulkan ones elsewhere), never whether the command exists.

use std::path::PathBuf;

use clap::Args;

/// `victory precompile`: the shader cache, the native-program index and the
/// driver's pipeline cache, made ahead of any run.
#[derive(Args, Clone, Debug, Default)]
pub struct Precompile {
    /// The title's folder (default: the configured game folder).
    pub paths: Vec<PathBuf>,
    /// Threads and processes for each step, to leave the rest of the PC free
    /// (default: `VICTORY_PRELOAD_JOBS`, else each step's own).
    #[arg(long)]
    pub jobs: Option<usize>,
    /// At most this many recorded pipelines.
    #[arg(long)]
    pub limit: Option<usize>,
    /// Pipelines made before too (the D3D12 step remembers what it made).
    #[arg(long)]
    pub again: bool,
    /// Only the pipelines earlier runs drew with (the D3D12 step).
    #[arg(long)]
    pub used: bool,
    /// Where the compute step reads shader hashes besides the cache folder's
    /// `hot-shaders.txt`/`hot-pipelines.txt`: a file (hot-shaders, hot-pipelines
    /// or a run log) or a folder of them (a soak `--out`). Repeatable.
    #[arg(long)]
    pub compute_from: Vec<PathBuf>,
    /// Only the compute step (skip the shader cache and the other pipelines).
    #[arg(long)]
    pub compute_only: bool,
    /// Only the giant compute pipelines (translated SPIR-V above 1 MiB, the
    /// ones a run queues for a giant permit); implies `--compute-only`. One
    /// already in the compute cache is skipped by the cache-only probe in
    /// milliseconds, so a killed warm resumes where it stopped.
    #[arg(long)]
    pub giants: bool,
    /// (What the D3D12 step's worker processes are given.)
    #[arg(long, hide = true)]
    pub these: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        command: Cmd,
    }
    #[derive(clap::Subcommand)]
    enum Cmd {
        Precompile(Precompile),
    }

    /// No folder means the configured one, which is what an empty list says.
    #[test]
    fn precompile_takes_a_folder_or_none() {
        let Cmd::Precompile(none) = Cli::parse_from(["victory", "precompile"]).command;
        assert!(none.paths.is_empty());
        assert_eq!(none.jobs, None);
        let Cmd::Precompile(some) = Cli::parse_from([
            "victory",
            "precompile",
            "/game",
            "--jobs",
            "2",
            "--limit",
            "9",
        ])
        .command;
        assert_eq!(some.paths, vec![PathBuf::from("/game")]);
        assert_eq!((some.jobs, some.limit), (Some(2), Some(9)));
    }
}
