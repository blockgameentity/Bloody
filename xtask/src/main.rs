//! Repository maintenance. Run with `cargo xtask <command>`.

mod barriers;
mod keys;
mod policy;
mod rt;
mod split;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Enforce the asset policy: the repository holds only small text files
    /// we wrote. Checks tracked and untracked-but-not-ignored files.
    Policy {
        /// Check only what is staged for commit (used by the pre-commit hook).
        #[arg(long)]
        staged: bool,
    },
    /// Point git at .githooks/ so every commit runs the policy check.
    InstallHooks,
    /// O4: Profile-Guided Optimization build (`--stage generate` or `--stage use`).
    BuildPgo {
        /// `generate` (instrumented binary) or `use` (optimized build using merged `.profdata`).
        #[arg(long, default_value = "generate")]
        stage: String,
        /// Directory for PGO `.profraw` / `merged.profdata` files.
        #[arg(long, default_value = "/tmp/victory-pgo")]
        dir: PathBuf,
    },
    /// Pre-compile every shader under the given paths (or the configured
    /// roots) into the shader cache, and report what it cost.
    ///
    /// The number to read is `cached` against `files`: a second run over an
    /// unchanged title opens no file, which is the whole point of the
    /// manifest. `--cold` throws the manifest away first, which is the only
    /// way to force a full pass.
    Shaders {
        /// Paths to walk. Default: the configured game directory and test
        /// titles.
        ///
        /// A flag is never one of them, so `shaders --rt <dir>` and
        /// `shaders <dir> --rt` are the same command.
        #[arg(allow_hyphen_values = true)]
        paths: Vec<PathBuf>,
        /// Forget the manifest first, so every file is read again.
        #[arg(long)]
        cold: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Exit non-zero if any container was refused. This is the CI shape:
        /// "0 refusals" is enforced, not reported.
        #[arg(long)]
        strict: bool,
        /// Write the run's report as JSON here.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Survey the ray-tracing programs instead of the pack: every console
        /// program whose code calls `image_bvh_intersect_ray` or
        /// `image_bvh64_intersect_ray`, translated through the gate's own
        /// cache, with its first refusal — then the whole pack's refusals by
        /// reason, the ones inside an RT program marked.
        #[arg(long)]
        rt: bool,
        /// Census of the multi-block compute programs with `s_barrier`: how
        /// their barriers are reached and the SPIR-V words of each shape.
        #[arg(long)]
        barriers: bool,
        /// Host subgroup width to translate for: `32` (NVIDIA, what the
        /// runtime sets through `VICTORY_HOST_MAX_WAVE=32`), `64` (the
        /// console's own wave) or `all` (default: one child process per
        /// width, so the gate's count is the one each kind of host sees).
        #[arg(long, default_value = "all")]
        wave: String,
    },
    /// A controller game on a keyboard: the binding file, and the signatures a
    /// patch needs.
    Keys {
        #[command(subcommand)]
        action: keys::Action,
    },
    /// The line cap: which `.rs` files are over it, one file's top-level
    /// items, and moving one of them into its own module.
    Split {
        #[command(subcommand)]
        action: split::Action,
    },
    /// Print the tuning this machine is allowed to use, and the portable
    /// answer for every other machine. Never edits anything: `RUSTFLAGS` for
    /// `-C target-cpu` cannot be conditional in Cargo.toml, so the tuned build
    /// is an explicit choice with the number that justifies it.
    Tune,
}

/// `shaders` without `--wave`: the gate once per host width, each in its own
/// process (refusal counters and caches are process-wide), failing if either
/// fails. 32 first: it is the width NVIDIA runs.
fn all_waves() -> Result<()> {
    let exe = std::env::current_exe()?;
    let mut failed = Vec::new();
    for wave in ["32", "64"] {
        println!("=== shaders gate, host wave {wave} ===");
        let mut args: Vec<String> = std::env::args().skip(1).collect();
        args.extend(["--wave".into(), wave.into()]);
        if !Command::new(&exe).args(&args).status()?.success() {
            failed.push(wave);
        }
    }
    anyhow::ensure!(failed.is_empty(), "shader gate failed at host wave {}", failed.join(", "));
    Ok(())
}

fn main() -> Result<()> {
    let root = workspace_root();
    match Cli::parse().command {
        Cmd::Policy { staged } => policy::run(&root, staged),
        Cmd::Shaders {
            paths,
            cold,
            jobs,
            strict,
            report,
            rt,
            barriers,
            wave,
        } => {
            if wave == "all" && !rt && !barriers {
                return all_waves();
            }
            let wave_lanes: u32 = match wave.as_str() {
                "all" | "64" => 0,
                other => other.parse().context("--wave takes 32, 64 or all")?,
            };
            if wave_lanes != 0 {
                victory_shader::emit::set_host_max_wave(wave_lanes);
            }
            println!("host wave: {} lanes", if wave_lanes == 0 { 64 } else { wave_lanes });
            // A split wave (wave64 on a narrower host) can answer a cross-lane
            // read from one host subgroup with no error at all. The gate turns
            // every such hazard that is not provably wave-uniform into a refusal
            // with its reason (`emitter::split_hazard`), so `--strict` fails on
            // silent ones. `VICTORY_SPLIT_STRICT=0` in the environment opts out.
            if strict && wave_lanes != 0 && wave_lanes < 64 && std::env::var_os("VICTORY_SPLIT_STRICT").is_none() {
                // SAFETY: set once at start, before any worker thread exists.
                unsafe { std::env::set_var("VICTORY_SPLIT_STRICT", "1") };
                println!("  split hazards: refused unless wave-uniform (VICTORY_SPLIT_STRICT=1)");
            }
            let cfg = victory_core::Config::load()?;
            let roots = if paths.is_empty() {
                victory_shaders::roots(&cfg)
            } else {
                paths
            };
            // The title's own exe and DLLs carry containers `shaders.rpf` does not (the
            // ray-tracing builder's compute programs, a few pipelines of the title).
            let roots = victory_shaders::sources::with_binaries(roots, cfg.game_dir.as_deref());
            anyhow::ensure!(
                !roots.is_empty(),
                "no paths to walk: pass some, or configure a game directory"
            );
            if barriers {
                return barriers::run(&roots, jobs.unwrap_or(0));
            }
            if rt {
                return rt::run(&roots, jobs.unwrap_or(0), strict, report);
            }
            // One function decides the directory, so a run and a pre-compile
            // cannot disagree about where the store is.
            // A narrower host has its own store and manifest: its refusals
            // are not the 64-lane host's, and a shared manifest would let one
            // answer stand in for the other.
            let mut cache_dir = victory_shaders::cache_dir(&cfg)?;
            let mut manifest = victory_shaders::manifest_path(&cfg)?;
            if wave_lanes != 0 {
                cache_dir = cache_dir.join(format!("w{wave_lanes}"));
                std::fs::create_dir_all(&cache_dir)?;
                manifest = cache_dir.join("manifest");
            }
            let manifest_file = manifest.clone();
            if cold {
                let _ = std::fs::remove_file(&manifest);
            }
            // The title's names by hash, built here because every container is
            // unpacked here anyway: what turns a refusal into an effect and a
            // hash in a report into something a reader can act on.
            if let Some(archive) = victory_shaders::names::archive_under(&roots) {
                if let Some(table) = victory_shaders::names::install(
                    victory_shaders::names::index_path(&cfg).ok(),
                    &archive,
                ) {
                    println!("  {} shader names from {}", table.len(), archive.display());
                }
            }
            let cache = victory_pipeline::Cache::open(&cache_dir)?;
            let mut run = victory_shaders::Precompile::new(
                roots.clone(),
                cache,
                manifest,
                std::sync::Arc::new(victory_shaders::Emitter::new()),
            );
            run.jobs = jobs.unwrap_or(0);
            // A first pre-compile of a title is minutes long, so when someone
            // is watching a terminal it says where it is while it runs: one
            // line, rewritten in place. Not a terminal (CI, a pipe, a caller
            // reading the summary) gets no bar at all, so no log grows one.
            let watching = std::io::IsTerminal::is_terminal(&std::io::stderr());
            if watching {
                run.report = Some(Box::new(|progress| {
                    eprint!("\r{}", progress.line());
                }));
            }
            let started = std::time::Instant::now();
            let stats = run.run();
            if watching && stats.is_ok() {
                // The bar is not a result: end it so the summary starts on a
                // line of its own.
                eprintln!();
            }
            let stats = stats?;
            println!(
                "shaders: {} files, {} cached, {} translated, {} refused",
                stats.considered, stats.cached, stats.translated, stats.refused
            );
            println!(
                "  {} shader containers in the files read, {} refused",
                stats.containers, stats.refused_containers
            );
            println!(
                "  {} cache entries, {} bytes read, {:.2}% of files needed no work, {:.2}s",
                stats.entries,
                stats.read_bytes,
                stats.hit_rate(),
                started.elapsed().as_secs_f64()
            );
            let shown_cache =
                victory_shaders::fast_cache::spirv_cache_dir().unwrap_or_else(|| cache_dir.clone());
            if let Some(fast_dir) = victory_shaders::fast_cache::spirv_cache_dir()
                && victory_shaders::packfile::enabled()
                && let Ok(packed) = victory_shaders::packfile::rebuild(&fast_dir)
            {
                println!("  packfile: {} entries ({}/shaders.pack)", packed, fast_dir.display());
            }
            println!("  cache: {}", shown_cache.display());
            // What to implement next, in order. A refusal count says a build
            // is not done; this says which instruction, so the top line is
            // the job rather than a search.
            let gaps = victory_shaders::gaps::ranked();
            if !gaps.is_empty() {
                let shown = gaps.len().min(20);
                println!("  {} distinct reason(s), most frequent first:", gaps.len());
                for (reason, count) in gaps.iter().take(shown) {
                    println!("    {count:>7}  {reason}");
                }
                if gaps.len() > shown {
                    println!("    {} more", gaps.len() - shown);
                }
                // The same refusals by the effect the title names the shader
                // with (`shader names`, PLAN §24 R2): "which effects are
                // missing" is a table rather than a reversing job. Only the
                // reasons whose containers the title named (empty until the
                // table is loaded, so a run without `shaders.rpf` prints none).
                let by_effect = victory_shaders::gaps::by_effect();
                if !by_effect.is_empty() {
                    println!("  by effect:");
                    for (reason, effects) in by_effect.iter().take(10) {
                        let total: usize = effects.iter().map(|(_, n)| n).sum();
                        let top: Vec<String> = effects
                            .iter()
                            .take(4)
                            .map(|(name, n)| format!("{name} {n}"))
                            .collect();
                        println!("    {total:>7}  {reason}: {}", top.join(", "));
                    }
                }
            }
            if let Some(path) = report {
                let manifest = victory_shaders::Manifest::read(&manifest_file);
                let refused: Vec<_> = manifest
                    .files
                    .iter()
                    .filter_map(|(path, entry)| match &entry.outcome {
                        victory_shaders::Outcome::Refused { reason } => Some(serde_json::json!({
                            "path": path.display().to_string(),
                            "reason": reason,
                        })),
                        _ => None,
                    })
                    .collect();
                let out = serde_json::json!({
                    "considered": stats.considered,
                    "cached": stats.cached,
                    "translated": stats.translated,
                    "refused": stats.refused,
                    "containers": stats.containers,
                    "refused_containers": stats.refused_containers,
                    "read_bytes": stats.read_bytes,
                    "hit_rate": stats.hit_rate(),
                    "refusals": refused,
                    "gaps": victory_shaders::gaps::ranked()
                        .into_iter()
                        .map(|(reason, count)| serde_json::json!({
                            "reason": reason,
                            "count": count,
                        }))
                        .collect::<Vec<_>>(),
                });
                std::fs::write(&path, serde_json::to_vec_pretty(&out)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                println!("  report: {}", path.display());
            }
            // The enforcement. A refusal is a shader this build cannot translate,
            // which is a bug rather than a statistic, so `--strict` is what CI
            // runs and a single refusal fails the job with its reason in the log.
            anyhow::ensure!(
                !strict || stats.refused == 0,
                "{} shader container(s) refused in {} file(s); see the warnings above (or --report)",
                stats.refused_containers,
                stats.refused
            );
            // And a gate that found nothing to check has not passed: the walk
            // once accepted only files starting with a container, found none in
            // a title that packs every shader into an archive, and passed.
            anyhow::ensure!(
                !strict || stats.translated == 0 || stats.containers > 0,
                "{} file(s) read and no shader container found in them: the gate checked nothing",
                stats.translated
            );
            Ok(())
        }
        Cmd::Keys { action } => keys::run(action),
        Cmd::Split { action } => split::run(action),

        Cmd::Tune => {
            let known = victory_core::tune::cpu();
            println!("cpu: {known}");
            match victory_core::tune::rustflags() {
                Some(flags) => {
                    println!("tuned build: RUSTFLAGS=\"{flags}\"");
                    println!("  a build made with it runs on this part only; never ship it");
                }
                None => {
                    println!(
                        "tuned build: none (unrecognised CPU, so the portable build is the only one)"
                    );
                }
            }
            match victory_core::tune::preferred_cpus() {
                Some(cpus) => println!("p-core preference: {:?} (title threads only)", cpus),
                None => println!("p-core preference: none (no hybrid split reported)"),
            }
            match victory_core::tune::cores() {
                Some(cores) => {
                    let p = cores
                        .iter()
                        .filter(|c| format!("{:?}", c.kind) == "Performance")
                        .count();
                    println!("cores: {} total, {} performance", cores.len(), p);
                }
                None => println!("cores: the host does not report a hybrid split"),
            }
            Ok(())
        }
        Cmd::InstallHooks => {
            let status = Command::new("git")
                .args(["config", "core.hooksPath", ".githooks"])
                .current_dir(&root)
                .status()
                .context("running git")?;
            anyhow::ensure!(
                status.success(),
                "git config failed (is this a git repository?)"
            );
            println!("hooks installed: commits now run `cargo xtask policy --staged`");
            Ok(())
        }
        Cmd::BuildPgo { stage, dir } => {
            std::fs::create_dir_all(&dir)?;
            let rustflags = match stage.as_str() {
                "generate" => format!("-Cprofile-generate={}", dir.display()),
                "use" => {
                    let merged = dir.join("merged.profdata");
                    anyhow::ensure!(
                        merged.exists(),
                        "missing {}; run `llvm-profdata merge -o {} {}/*.profraw` first",
                        merged.display(),
                        merged.display(),
                        dir.display()
                    );
                    format!(
                        "-Cprofile-use={} -Clto=thin -Ccodegen-units=1",
                        merged.display()
                    )
                }
                other => anyhow::bail!("--stage must be `generate` or `use`, not `{other}`"),
            };
            let status = Command::new("cargo")
                .args(["build", "--release", "-p", "victory", "-p", "victory-harness"])
                .env("RUSTFLAGS", &rustflags)
                .current_dir(&root)
                .status()
                .context("running cargo build for PGO")?;
            anyhow::ensure!(status.success(), "PGO cargo build failed");
            println!("build-pgo ({stage}) ok: RUSTFLAGS={rustflags}");
            Ok(())
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace")
        .into()
}
