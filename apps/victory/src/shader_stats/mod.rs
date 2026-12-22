//! `victory shader-stats`: the driver's compiled-code statistics (SASS on
//! NVIDIA) for chosen pipelines, offline. Needs a Vulkan device, not the
//! title: it reads the translated SPIR-V from the translator cache, builds
//! the pipeline the runtime would with
//! `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` and no pipeline cache,
//! reads every executable's statistics
//! (`VK_KHR_pipeline_executable_properties`), and joins them with the console
//! program's instruction count and our SPIR-V's.
//!
//! ```text
//! scripts/gpu ./target/release/victory shader-stats --top-from target/loop/<run> --top 10
//! scripts/gpu ./target/release/victory shader-stats b2c93c42aec7b260 151fe94a551b2bbe --out sass.tsv
//! victory shader-stats --top-from target/loop/<run> --list      # no device: the selection and its costs
//! ```
//!
//! Writes `<run dir>/sass-stats.tsv` (and `.json`) with `--top-from`, or
//! `--out`; rows of pipelines measured earlier stay. `victory-soak --tax DIR`
//! reads that file, which fills the `sass` cell of its `tax` lines.

mod measure;
mod report;
mod select;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use victory_shaders::fast_cache::{CachedSpirv, decode_zstd};
use victory_vulkan::shader_stats::table::{self, Row};

use crate::sass_board::console;
use report::{Outcome, PartCost};
use select::Target;

#[derive(clap::Args, Debug)]
pub struct Args {
    /// Shader hashes (16 hex digits, or a unique prefix of 8+): compute programs, or the containers of a graphics pair.
    pub hashes: Vec<String>,
    /// A run directory: measure the top pipelines of its `report.json` perf table, write `sass-stats.tsv` there.
    #[arg(long, value_name = "RUN_DIR")]
    pub top_from: Option<PathBuf>,
    /// How many pipelines of the perf table.
    #[arg(long, default_value_t = 10)]
    pub top: usize,
    /// Result file (default with `--top-from`: `<run dir>/sass-stats.tsv`); a `.json` is written beside it.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Print the rows as JSON instead of the text table.
    #[arg(long)]
    pub json: bool,
    /// The translator's SPIR-V folder (default: the one the run's log names, else the newest `spirv-*` holding the hash).
    #[arg(long)]
    pub spirv_dir: Option<PathBuf>,
    /// `shaders.rpf` for the console program sizes and names (default: the run's, else the configured game's).
    #[arg(long)]
    pub rpf: Option<PathBuf>,
    /// Cache folder (default: the run's `VICTORY_CACHE_DIR`, else the config's).
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Write each executable's internal representations here (`<label>.<exe>.<n>.<name>`) and count SASS lines from text ones.
    #[arg(long)]
    pub dump: Option<PathBuf>,
    /// Turn NVIDIA's own shader disk cache off, so every pipeline compiles now.
    #[arg(long)]
    pub cold: bool,
    /// Also build graphics pairs, through the runtime's warm path and the run's `hot-pipelines.txt` (experimental).
    #[arg(long)]
    pub graphics: bool,
    /// Skip compute modules whose SPIR-V is over this many KiB (a giant compiles for minutes and gigabytes); 0 = none.
    #[arg(long, default_value_t = 1024)]
    pub max_spirv_kib: u64,
    /// Leave the console sizes out (no archive scan).
    #[arg(long)]
    pub no_native: bool,
    /// Print the selection with its console and SPIR-V costs and stop: no device, no file.
    #[arg(long)]
    pub list: bool,
}

/// One pipeline with its SPIR-V loaded.
struct Prepared {
    target: Target,
    /// `(hash, module)` per stage.
    modules: Vec<(String, CachedSpirv)>,
    costs: HashMap<String, PartCost>,
    /// Why it cannot be measured.
    problem: Option<String>,
}

/// A cache entry; a plain `<hash>.spv` beside it wins (a hand-made module, to ask what the driver makes of a pattern).
fn load_entry(path: &Path) -> Result<CachedSpirv, String> {
    if let Ok(spirv) = std::fs::read(path.with_extension("spv")) {
        return Ok(CachedSpirv {
            spirv,
            vertex_inputs: Vec::new(),
            vertex_outputs: Vec::new(),
            mesh_pull: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
        });
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_zstd(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn spirv_size(spirv: &[u8]) -> Option<(u64, u64)> {
    let c = victory_shaders::spirv_cost::analyse(&victory_shaders::spirv_cost::words(spirv)?)?;
    Some((c.insts, c.bytes))
}

/// Finds and reads the SPIR-V of every stage of `target`; names stages that have none yet.
fn prepare(mut target: Target, spirv_dir: Option<&Path>, cache: Option<&Path>) -> Prepared {
    let (mut modules, mut costs, mut problem) = (Vec::new(), HashMap::new(), None);
    for part in &mut target.parts {
        let Some((full, path)) = select::find_entry(spirv_dir, cache, &part.hash) else {
            problem.get_or_insert(format!("no cached SPIR-V for {} (--spirv-dir, or the run's translator build)", part.hash));
            continue;
        };
        part.hash = full.clone();
        match load_entry(&path) {
            Ok(m) => {
                if part.kind == "?" {
                    part.kind = report::execution_model(&m.spirv).map_or("?", report::kind_of_model).to_owned();
                }
                costs.insert(full.clone(), PartCost { native: None, spirv: spirv_size(&m.spirv) });
                modules.push((full, m));
            }
            Err(why) => {
                problem.get_or_insert(why);
            }
        }
        if part.name.is_empty() {
            part.name = victory_shaders::names::name_of(&part.hash).unwrap_or_default();
        }
    }
    target.key = target.parts.iter().map(|c| c.hash.as_str()).collect::<Vec<_>>().join("+");
    Prepared { target, modules, costs, problem }
}

fn exec_of(kind: &str) -> &'static str {
    match kind {
        "compute" => "CS",
        "pixel" => "FS",
        "mesh" => "MS",
        _ => "VS",
    }
}

/// Console sizes for every stage of `items`, from the tax tool's `console.tsv` and, for what it lacks, one pass over the archive.
fn add_native(items: &mut [Prepared], cache: Option<&Path>, rpf: Option<&Path>) {
    let mut table = cache.map(|c| console::load_cache(&c.join("shader-tax").join("console.tsv"))).unwrap_or_default();
    let missing: HashSet<String> = items
        .iter()
        .flat_map(|p| p.target.parts.iter().map(|c| c.hash.clone()))
        .filter(|h| !table.contains_key(h))
        .collect();
    if !missing.is_empty() {
        match rpf {
            Some(rpf) => {
                eprintln!("shader-stats: reading {} console programs from {}", missing.len(), rpf.display());
                match console::scan(rpf, &missing) {
                    Ok(found) => table.extend(found),
                    Err(e) => eprintln!("shader-stats: console sizes left out: {e:#}"),
                }
            }
            None => eprintln!("shader-stats: no shaders.rpf found; console sizes left out (--rpf)"),
        }
    }
    for p in items {
        for c in &p.target.parts {
            let size = console::lookup(&table, &crate::sass_board::parse::Comp { kind: c.kind.clone(), hash: c.hash.clone(), name: c.name.clone() }, exec_of(&c.kind));
            if let (Some(size), Some(cost)) = (size, p.costs.get_mut(&c.hash)) {
                cost.native = Some((size.insts, size.bytes));
            }
        }
    }
}

fn read_rows(path: &Path) -> Vec<Row> {
    std::fs::read_to_string(path).map(|t| table::parse_tsv(&t)).unwrap_or_default()
}

/// Writes `rows` to `path` and a JSON copy beside it.
fn write_rows(path: &Path, rows: &[Row]) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, table::render_tsv(rows)).with_context(|| path.display().to_string())?;
    let json: Vec<_> = rows.iter().map(report::row_json).collect();
    std::fs::write(path.with_extension("json"), serde_json::to_string_pretty(&json)?)?;
    Ok(())
}

/// Writes the internal representations of a measured pipeline when `--dump` asked.
fn dump_reps(dir: Option<&Path>, label: &str, outcome: &Outcome) {
    if let (Some(dir), Outcome::Measured(execs, _)) = (dir, outcome) {
        for e in execs {
            victory_vulkan::shader_stats::write_representations(dir, &e.representations, &e.name, label);
        }
    }
}

struct Sink<'a> {
    out: Option<&'a Path>,
    rows: Vec<Row>,
    fresh: Vec<Row>,
}

impl Sink<'_> {
    /// Takes one pipeline's rows and rewrites the file at once: a driver crash on the next compile loses nothing.
    fn add(&mut self, new: Vec<Row>) -> Result<()> {
        self.rows = report::merge(std::mem::take(&mut self.rows), &new);
        self.fresh.extend(new);
        match self.out {
            Some(path) => write_rows(path, &self.rows),
            None => Ok(()),
        }
    }
}

/// Returns the process exit code.
pub fn run(a: Args) -> Result<i32> {
    let mut targets: Vec<Target> = Vec::new();
    let (mut log, mut report_text) = (String::new(), String::new());
    if let Some(dir) = &a.top_from {
        report_text = std::fs::read_to_string(dir.join("report.json")).with_context(|| format!("{}/report.json", dir.display()))?;
        targets = select::from_report(&report_text, a.top).map_err(anyhow::Error::msg)?;
        log = select::newest_log(dir).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    }
    targets.extend(select::from_hashes(&a.hashes).map_err(anyhow::Error::msg)?);
    anyhow::ensure!(!targets.is_empty(), "name a pipeline hash, or give --top-from <run dir>");
    let cfg = victory_core::Config::load().ok();
    let cache = a.cache_dir.clone().or_else(|| select::cache_dir_from_report(&report_text)).or_else(|| cfg.as_ref().map(|c| c.cache_dir.clone()));
    let spirv_dir = a.spirv_dir.clone().or_else(|| select::spirv_dir_from_log(&log));
    let rpf = a
        .rpf
        .clone()
        .or_else(|| select::archive_from_log(&log).filter(|p| p.is_file()))
        .or_else(|| console::find_rpf(None));
    if let (Some(cfg), Some(rpf)) = (&cfg, &rpf)
        && let Ok(index) = victory_shaders::names::index_path(cfg)
    {
        let _ = victory_shaders::names::install(Some(index), rpf);
    }
    let mut items: Vec<Prepared> = targets.into_iter().map(|t| prepare(t, spirv_dir.as_deref(), cache.as_deref())).collect();
    let mut seen = HashSet::new();
    items.retain(|p| seen.insert(p.target.key.clone()));
    if !a.no_native {
        add_native(&mut items, cache.as_deref(), rpf.as_deref());
    }
    let out = a.out.clone().or_else(|| a.top_from.as_ref().map(|d| d.join("sass-stats.tsv")));
    let mut sink = Sink { out: out.as_deref().filter(|_| !a.list), rows: out.as_deref().map(read_rows).unwrap_or_default(), fresh: Vec::new() };

    if a.list {
        for p in &items {
            let why = p.problem.clone().unwrap_or_else(|| "listed only (--list)".to_owned());
            sink.fresh.extend(report::rows(&p.target, &p.costs, &Outcome::Failed(why)));
        }
        print_rows(&sink.fresh, &a)?;
        return Ok(0);
    }

    let graphics = a.graphics && items.iter().any(|p| !p.target.is_compute() && p.problem.is_none());
    let reps = a.dump.is_some();
    measure::prepare(&measure::Options { cold: a.cold, dump: a.dump.clone(), runtime: graphics });
    let limit = a.max_spirv_kib * 1024;
    let mut work: Vec<usize> = Vec::new();
    for (i, p) in items.iter().enumerate() {
        let why = if let Some(why) = &p.problem {
            Some(why.clone())
        } else if !p.target.is_compute() && !a.graphics {
            Some("graphics pair: pass --graphics (the runtime's warm path, needs the run's hot-pipelines.txt)".to_owned())
        } else if limit > 0 && p.modules.iter().any(|(_, m)| m.spirv.len() as u64 > limit) {
            Some(format!("skipped: SPIR-V over --max-spirv-kib {} (a giant compile); raise it to measure", a.max_spirv_kib))
        } else {
            None
        };
        match why {
            Some(why) => sink.add(report::rows(&p.target, &p.costs, &Outcome::Failed(why)))?,
            None => work.push(i),
        }
    }
    if work.is_empty() {
        print_rows(&sink.fresh, &a)?;
        return Ok(0);
    }

    if graphics {
        let entries = a
            .top_from
            .as_ref()
            .and_then(|d| std::fs::read_to_string(d.join("hot-pipelines.txt")).ok())
            .map(|t| victory_gpu::pipeline::hot_pipelines::parse_text(&t))
            .unwrap_or_default();
        let rpf = rpf.as_deref().context("--graphics needs shaders.rpf (--rpf)")?;
        let chosen: Vec<&Target> = work.iter().map(|&i| &items[i].target).collect();
        let mut outcomes = measure::via_runtime(&chosen, &entries, rpf).map_err(anyhow::Error::msg)?;
        for &i in &work {
            let p = &items[i];
            let outcome = outcomes.remove(&p.target.key).unwrap_or_else(|| Outcome::Failed("no result".into()));
            sink.add(report::rows(&p.target, &p.costs, &outcome))?;
        }
    } else {
        let Some(session) = measure::Session::open().map_err(anyhow::Error::msg)? else {
            eprintln!("shader-stats: no Vulkan device on this machine (run it through scripts/gpu); nothing measured");
            print_rows(&sink.fresh, &a)?;
            return Ok(2);
        };
        eprintln!("shader-stats: device {}, {} pipelines", session.device_name(), work.len());
        for (n, &i) in work.iter().enumerate() {
            let p = &items[i];
            let Some((_, module)) = p.modules.first() else { continue };
            eprint!("shader-stats: [{}/{}] {} {} ... ", n + 1, work.len(), &p.target.key[..8.min(p.target.key.len())], p.target.parts[0].name);
            let (outcome, ms) = match session.compute(&module.spirv, reps) {
                Ok(done) => done,
                Err(why) => (Outcome::Failed(why), 0.0),
            };
            dump_reps(a.dump.as_deref(), &p.target.label, &outcome);
            let rows = report::rows(&p.target, &p.costs, &outcome);
            eprintln!("{}", rows.first().map_or_else(String::new, |r| match r.counters.regs {
                Some(regs) => format!("{regs} regs, {} sass, {ms:.0} ms", r.sass_insts.map_or_else(|| "?".to_owned(), |n| n.to_string())),
                None => r.status.clone(),
            }));
            sink.add(rows)?;
        }
    }
    print_rows(&sink.fresh, &a)?;
    if let Some(path) = &out {
        eprintln!("shader-stats: wrote {} ({} rows) and its .json", path.display(), sink.rows.len());
    }
    Ok(0)
}

fn print_rows(rows: &[Row], a: &Args) -> Result<()> {
    if a.json {
        let json: Vec<_> = rows.iter().map(report::row_json).collect();
        println!("{}", serde_json::to_string_pretty(&json)?);
    } else {
        print!("{}", table::render_text(rows, 0));
    }
    Ok(())
}
