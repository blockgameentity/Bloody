# `victory shader-stats`: the driver's machine code of chosen pipelines, offline (2026-12-20)

Status: **CPU-proved only.** Nothing here has run on a device yet; the first run is the main agent's.

## Why

The frame is GPU-bound (w220: 13.2 fps, GPU busy 80 %). The next phase is making our translated
shaders cheaper than the console's own, and the judge is the generated NVIDIA code (SASS), not the
SPIR-V. The `tax` section of the soak report already prints `native` (console RDNA2 instructions) and
`spirv` for the top 10 GPU pipelines, but `sass ?` unless a whole game load ran with
`VICTORY_SHADER_STATS=1 VICTORY_GPL=0`. This command fills the cell with a device and no title.

## What it does

`victory shader-stats [--top-from <run dir>] [hash...]` (`apps/victory/src/shader_stats/`):

1. **Selects pipelines.** `--top-from DIR` reads `DIR/report.json` `perf.pipelines` (the top `--top`,
   default 10, by `ms_frame`); hashes on the command line (16 hex digits, or a unique prefix of 8+) add
   to it. A pipeline is the stages of its perf label: `compute:<h>` or `mesh:<h>+pixel:<h>`.
2. **Finds the SPIR-V.** The run's log names the translator cache folder (`the SPIR-V cache of this
   translator build dir=...`, e.g. `~/.cache/victory/cache/spirv-fcdbb4bff6fb5354-w32-fc788-sf3f-il`);
   `--spirv-dir` overrides, else the newest `spirv-*` folder of the cache that holds the hash. An entry is
   `<folder>/<xx>/<hash>.zst`: zstd of an rkyv `CachedSpirv { spirv, vertex_inputs, ... }`, **one module per
   container** (a graphics pair is two containers, two entries; the stage is the SPIR-V entry point's
   execution model).
3. **Builds the pipeline the runtime would.** `Pipeline::compute_uncached` = the run's
   `Pipeline::compute` (`pipeline_compute.rs::create`: the shared `Layout`, `DESCRIPTOR_BUFFER` flag when
   the layout uses it, `CAPTURE_STATISTICS_KHR`, `pipelineRobustness` buffer behaviour) with a null
   pipeline cache. A module in heap form (`VICTORY_DESC_HEAP=1`) goes through `compute_heap`, as
   `compute::make` does. No specialization constants, no push constants of ours at creation: the runtime
   has none either. `VICTORY_PIPELINE_STORE=cache` is set so no stored binary stands in for a compile.
   Not applied: `VICTORY_WG_FOLD` siblings, `VICTORY_COMPUTE_TUNING` inlining (opt-in in the runtime).
4. **Reads the statistics** (`victory_vulkan::shader_stats::collect`): for each executable the driver
   lists, its name, subgroup size, stages and every statistic (NVIDIA: `Register Count`, `Binary Size`,
   `Stack Size`, `Local Memory Size` (the 2^36 bias removed), `Shared Memory Size`), and with `--dump DIR`
   its internal representations (`CAPTURE_INTERNAL_REPRESENTATIONS_KHR`; written as
   `<label>.<exe>.<n>.<name>`, an `nvdisasm`-able cubin plus text forms if the driver gives them).
5. **Joins and writes.** Per executable one row of `sass-stats.tsv` (and `.json`): console instructions
   and bytes (the tax tool's `<cache>/shader-tax/console.tsv`; for a hash it lacks, one pass over
   `shaders.rpf`), our SPIR-V instructions (`victory_shaders::spirv_cost`, the same count the tax line
   prints), the driver counters, `sass_insts`, `status`. The file is rewritten after every pipeline (a
   driver crash on the next compile loses nothing) and a later invocation replaces only its own
   pipelines' rows.

**`sass_insts`:** NVIDIA's statistics hold no instruction count. It is counted from a text
representation that looks like an `nvdisasm` listing when `--dump` captured one (`sass_src=text`),
otherwise estimated as `Binary Size / 16` (`est`: Volta and later encode one instruction in 128 bits,
padding and any trailing nops included). Treat `est` as a ratio against `native`, not an exact count;
for exact numbers dump the cubin and run `nvdisasm`.

## Where the soak reads it

`victory-soak --tax DIR` and a run's own `tax` section (`tax::after_run`) merge `DIR/sass-stats.tsv`
into the run's log facts (`tax_find::LogFacts::merge_sass_dir`); a pipeline in the file wins over a
`shader stats` log line. The cell becomes `sass 2688 insts (0.4x native) 96 regs 0 spill 42 KB`, and
`tax.json` gains `sass_insts`. When pipelines lack stats, the tax report names the command.

## The command for the main agent

The run is a compile of ~10 compute pipelines on the real GPU: one GPU run, through `scripts/gpu`
(flock across worktrees, `scripts/heavy` slice), nothing else heavy beside it.

```sh
free -g    # available >= 10 GB; a big compile (the 19f092b5 class) needs far more, see the giant limit below
scripts/gpu ./target/release/victory shader-stats \
    --top-from target/loop/w220-critpath-hooks --top 10 --cold
# -> target/loop/w220-critpath-hooks/sass-stats.tsv (+ .json), the text table on stdout
./target/release/victory-soak --tax target/loop/w220-critpath-hooks --top 10
# -> its `tax  #N ... sass ...` cells are filled (writes tax.txt / tax.json there)
```

Other forms:

```sh
# no device: the selection with its console and SPIR-V costs (reads the cache and the archive only)
./target/release/victory shader-stats --top-from target/loop/w220-critpath-hooks --list
# two programs by hash, kept separate from a run directory
scripts/gpu ./target/release/victory shader-stats b2c93c42aec7b260 151fe94a551b2bbe --out target/loop/sass-a/sass-stats.tsv
# keep the machine code for nvdisasm (cubin + text representations)
scripts/gpu ./target/release/victory shader-stats b2c93c42aec7b260 --dump target/loop/sass-a/dump --cold
# graphics pairs too (experimental: the runtime's warm path, formats from the run's hot-pipelines.txt)
scripts/gpu ./target/release/victory shader-stats --top-from target/loop/w220-critpath-hooks --graphics --cold
```

Guards and switches:

- `--max-spirv-kib 1024` (0 = none): a compute module bigger than this is recorded as `skipped` and not
  compiled. The 19f092b5 class (414k SPIR-V instructions, a minutes-long compile of tens of GB) is in
  the w220 top list; measure those on purpose, alone, with `--max-spirv-kib 0` under `scripts/heavy`.
- `--cold` sets `__GL_SHADER_DISK_CACHE=0`: NVIDIA's disk cache is bypassed so each pipeline compiles
  now. Without it a cache hit may answer; the statistics normally still come (the soak's own stats runs
  were taken that way), but a pipeline with `status` "statistics refused" should be retried with `--cold`.
- The tool never writes the title's pipeline cache (null cache) and never touches the pipeline store.
  `--graphics` sets a private `VICTORY_PIPELINE_CACHE_DIR` under the temp dir for the same reason.
- Exit code 2 and nothing written: no Vulkan device on the machine.

## What is proved and what is not

CPU, `cargo nextest run -p victory-vulkan shader_stats -p victory shader_stats -p victory-harness tax
-p victory-shaders spirv_cost`: TSV round trip and tolerance of short lines, the SASS-listing counter,
the text table, selection from a `report.json` and from hashes (prefix resolution, ambiguity), the log's
folder/archive/cache lines, the per-stage cost join, merge of repeated invocations, JSON, the
execution-model reader, the graphics entry choice, the harness reading the file into the `tax` lines
and `tax.json`. A `--list` run against `w220-critpath-hooks` printed the same native/spirv numbers its
`report.txt` `tax` lines have (`b2c93c42`: native 6177, spirv 33301).

Not proved: any device path. `Session::compute` and `via_runtime` have never run; the `#[ignore]`d
test `shader_stats::measure::tests::a_trivial_compute_module_reports_statistics` is the smallest device
check (`scripts/gpu env cargo nextest run -p victory shader_stats --run-ignored only`). Open questions
for the first run: whether a driver disk-cache hit still reports statistics (use `--cold`), what text
representations NVIDIA gives (read the `--dump` names), and whether `--graphics` reproduces the
runtime's formats and state for a mesh pair.

## Code map

- `crates/victory-vulkan/src/shader_stats.rs`: `collect` (structured statistics and representations),
  `set_sink` (the runtime path's `log` also hands its pipelines to a sink), `Counters`/`Value` re-exported;
  `shader_stats/table.rs`: the row and file format, SASS-listing counter, text table.
- `crates/victory-vulkan/src/pipeline_compute.rs`: `Pipeline::compute_uncached`.
- `crates/victory-shaders/src/spirv_cost.rs`: the SPIR-V cost the tax line prints (moved from the harness; `victory_harness::tax_spirv` re-exports it).
- `apps/victory/src/shader_stats/{mod,select,measure,report}.rs`: the command.
- `crates/victory-harness/src/tax_sass_file.rs`: the file into the tax report.
