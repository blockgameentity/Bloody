# Indirect clamp batching & dedup (2026-12-25)

Branch `t3/indirect-clamp-batching` (worktree only; no GPU run). Edits stay inside `crates/victory-vulkan/src/indirect_clamp/`.

## Baseline (`w254-wave30-quiet`, `~1,933.0` world-frame equivalents)

Derived from `gpu-stats-1-1.json` (`barrier_timestamp_marks = 4,511,577`, `report.txt` `perf tail`: `2,334 marks/frame`):

| Metric | Total | Per frame |
| --- | ---: | ---: |
| `indirect.clamp_records` | 4,409,186 | 2,281.0 |
| `indirect.clamp_groups` | 4,105,437 | 2,123.9 |
| `indirect.clamp_batches` (`draw`: 27,851) | 330,325 | 170.9 (14.4) |
| Clamp passes (`batches - pre_shared`) | 286,886 | 148.4 |
| `indirect.clamp_dispatches` (all `table`) | 572,086 | 296.0 |
| - extra from `>13`-slot push-table splits | 241,761 | 125.1 |
| - extra from multi-batch anchors (`pre_shared`) | 43,439 | 22.5 |
| `barrier_clamp_pre_{full,scoped,none}` | 8 / 234,388 / 52,490 | 0.0 / 121.3 / 27.2 |
| `barrier_clamp_post` | 286,886 | 148.4 |
| `indirect.clamp_pre_range_free` | 1,836 | 0.95 (0.6%) |
| `null_interval.clamp_batch` / `barrier_pass_closed_clamp` | 17 / 0 | 0.01 / 0.00 |
| `indirect.zeroed` (dispatch only) | 4 | 0.00 |

## Changes (both default on; `=0` restores old path)

1. **`VICTORY_CLAMP_BIG_TABLE`** (`big_table_shader.rs`, `big_table.rs`, `pipelines.rs`, `gpu.rs`):
   - Single-batch passes with `<= 13` slots keep the existing zero-memory-read push-constant `table_shader`.
   - Passes with `pass.len() > 1` or `> 13` slots run one `big_table_shader` dispatch reading 48-byte entries from an 8 MiB `Class::Upload` ring (`HOST_VISIBLE | HOST_COHERENT`, ~174k entries), binary-searched by exclusive workgroup prefix sum.
   - Mixed `Mesh`/`Dispatch`/`Draw` batches keep their own per-batch `stats` slots so `zeroed_{mesh,dispatch,draw}` and WARN logs stay unchanged. Splits only above `MAX_GROUPS = 65,535`.
   - **Counters**: `indirect.clamp_big_table_dispatches`.
2. **`VICTORY_CLAMP_DEDUP`** (`dedup.rs`, `emit.rs`, `mod.rs`, `replay.rs`, `gpu.rs`):
   - Per-stream cache (128 entries) keyed by `(kind, src, src_offset, records, words, count)` with aligned sub-range matching for uncounted groups (never counted: count buffer VA is untracked, `record` forced `None`).
   - Intra-pass dedup merges duplicate groups across batches sharing an anchor; cross-pass dedup skips ring alloc, stats slot, pre barrier, dispatch, and post barrier when a whole pass hits.
   - `Group::record` tracks the conservative VA bounding box (`in_uav` OR; `None` if any member is `None`). Invalidated via `Known`/`Heap`/`Unknown`/writing-draw/copy/conditional rules mirroring `hoist::merge`.
   - `RingCursor { offset, epoch }` (under `Mutex`) prevents wrap overwrites with a `RING_BYTES / 4` (2 MiB) headroom margin; concurrent wrap re-check clears cache and clamps afresh.
   - **Counters**: `indirect.clamp_dedup_groups`, `indirect.clamp_dedup_batches`.

## Before -> after (derived, unmeasured on GPU)

- `indirect.clamp_dispatches`: **296.0/frame -> <= 148.4/frame** (`big_table` removes both the 125.1/frame `>13`-slot splits and 22.5/frame multi-batch splits; **-49.8%**, -285,200 dispatches over w254 length).
- `dedup` further removes repeated reads where no writer intervened. `w249/frame-dump.txt` has **998** indirect calls, **785** unique `(buf, off)`, **213** repeats (21.3%: **43** same-submission, **170** cross-submission). Cross-submission hits stay bounded by per-stream cache scope and intervening writers; same-submission hits are eligible immediately.
- Expected GPU saving: ~147.5 fewer compute dispatches/frame (~0.15-0.45 ms/frame at ~1-3 us dispatch launch/wavefront overhead without extra barriers), plus fewer clamp pre/post barriers when whole passes dedup (unquantified without a game load; conservatively 0.2-0.8 ms/frame).

## Other items investigated (no edits outside clamp path)

- **`(no pipeline bound)` (1.163 ms/frame, 194.6 binds/frame in w254)**: **not** caused by clamps (`null_interval.clamp_batch = 17` across the entire run). Driven by `null_interval.opened = 1,321,842`, `barrier = 104,800`, `copy = 6,549`, `pass_{open,close} = 697` each.
- **`6336e4df` (`meshlet_culling:CS_BatchCullInitArgs`, 0.688 ms/frame, 40.2 binds/frame, ~17 us/bind)**: cached SPIR-V (`spirv-dis`) shows `main()` writes the constant `uvec4(0, 1, 1, 0)` to initialize indirect arg slots. Its cost comes from barrier/drain latency around repeating indirect triples (`CullMeshlets -> CullPreSkinned -> InitArgs`) in `w249/frame-dump.txt`. Cannot skip clamping its target buffer because `CullMeshlets`/`CullPreSkinned` overwrite those slots afterward and `6336e4df` itself runs indirectly in the chain.
- **Why `clamp_pre_range_free` is only 0.6% (0.95/frame)**: `dispatch_hint.args = 1,978,812`, `args_not_in_uav = 0`; `dispatch_hint.heap = 2,023,646` (41.3%, all `bounded`), so any `Heap` writer conflicts with every indirect arg range. `emit.rs` also leaves `record: None` on `Mesh`/`Draw`.

## Proofs & tests (CPU-only, `VK_ICD_FILENAMES=/nonexistent`)

- `cargo nextest run -p victory-vulkan --lib --no-fail-fast -E 'test(indirect_clamp) | test(title_barrier)'`: **163/163 passed** (`NEXTEST_RC=0`).
- `tests_big_table`: `spirv-val` + `glslangValidator` match, mixed 20-entry `Mesh`+`Dispatch`+`Draw` pass in 1 dispatch, `>65,535` split, 64 random passes matching `table::dispatches(..., false)` bit-for-bit on ring, stats, samples, and title memory.
- `tests_dedup`: `RingCursor` wrap safety, exact/kind/aligned-subrange matching, `Known`/`Heap`/`Unknown`/draw/conditional invalidation, 256 random streams verifying zero stale reads, zero wrap overwrites, and valid `COMPUTE/SHADER_STORAGE_WRITE -> DRAW_INDIRECT/INDIRECT_COMMAND_READ` HB+visibility chains via `frame_graph::stages` (matching `title_barrier::hb`).

## Unproved / next game load should read

- **Unproved**: actual GPU ms saving, real `dedup` hit rate, and whether `table_ring` (8 MiB) needs resizing if a single submission ever emits >174k table entries.
- **Check on one game load**: `indirect.clamp_dispatches`, `indirect.clamp_big_table_dispatches`, `indirect.clamp_dedup_groups`, `indirect.clamp_dedup_batches`, `barrier_clamp_pre_{full,scoped,none}`, `barrier_clamp_post`, `indirect.zeroed*`, and `6336e4df` / total GPU ms/frame. Compare against `VICTORY_CLAMP_BIG_TABLE=0 VICTORY_CLAMP_DEDUP=0`.
