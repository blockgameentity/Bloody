# Hydrogen sub-agent findings, 2026-12-17 (recovered)

Recovered from the final reports of every completed `gemini-4-hydrogen` child of thread
"GPU/CPU speedup and Vodka visual parity" (38 completed, 1 still running: "Sparse loading stall",
2 interrupted: hair/ped-skin root cause). Reports were read from each child thread's last message
(first ~3,000 characters each); branch state checked against `main` at `7ce26535`.

Baseline after them: `w36-img1` (HEAD `7ce26535`), **3.92 fps steady, GPU 243.6 ms/frame,
GPU-bound 94 %**, 956/956 pipelines, no Xid. Previous `w35-img7`: 3.19 fps, 294.8 ms/frame.

## 1. Findings still open (act on these)

| # | Finding | Source | Evidence | State on `main` |
|---|---|---|---|---|
| O1 | **VRAM tiles: protect before publish.** `promote_batch` `mprotect`s tiles, drops the lock, uploads, and only then `publish(&reg)`. In that window `owns()` / `readable_cap()` / `host_gap_for()` answer "host memory", so writers and imports touch protected pages. | Sparse tile coherence | `vram_tiles_batch.rs` protect ~L370, publish L456 | **Open.** Killed `w36-tiles1` at 9 s: a dstorage `pread` into a protected tile got `EFAULT` -> `E_INVALIDARG` -> title `int3` at `+0x23d8f03`. |
| O2 | VRAM tiles: snapshot-to-`PROT_READ` of a GPU-writable pool tile is never re-armed to `PROT_NONE`; later CPU reads see stale host bytes while the GPU keeps writing VRAM. | Sparse tile coherence | `vram_tiles_sync.rs` `snapshot_tile_to_read`, `tick` has no rearm (unlike `vram::tick`) | **Open** (no rearm in `vram_tiles*`). |
| O3 | VRAM tiles: adding a pool alias to an existing `PROT_READ` tile sets `gpu_writable` but leaves `prot_none=false`; CPU reads through any alias bypass the trap. | Sparse tile coherence | `on_remapped`, `promote_batch` | **Open.** |
| O4 | VRAM tiles: `phys::place` host-gap fallback can overwrite live tiles; `import_span_in` can return a bogus `VkBuffer(1)`. | Sparse tile coherence | report item 4 (cut off in the summary) | Unverified. |
| O5 | `VICTORY_VRAM_TILES` is the biggest GPU lever measured (wave1 run: GPU 26 ms/frame vs ~244 now, x9) but **no tile run has reached the lit world validly**: `wave1-vram-tiles` 431/843 pipes, `w35-fasttiles` stuck in 2D (17 pipes), `w36-tiles1` title assert at 9 s. | GPU memory, Performance validity guard, this session | reports of those dirs | O1-O4 first. |
| O6 | **Skinned-mesh wedges still present** (Jason torso wedge + wireframe cage, G-buffer RT0 pass #5 at `w34-default/at-78`; skin shard on a cop at `at-60`). Not a missing-compile artefact. All `w34/w35` runs had no `at-*` dumps, so none verify parity; `w34-hot/at-75` only looked clean because the `_Packed` torso shaders were not bound yet. | Skinning parity | `w34-default/at-{60,78}/passes.md` | **Open.** |
| O7 | GPU timestamp mark (`vkCmdWriteTimestamp2(ALL_COMMANDS)`) before **every** `BindPipeline`, including ~735 null binds per frame: ~4 ms/frame of stalls (~5.5 us each), and ~25 % of GPU time is unattributed tail below the top 40. Perf runs pay it (`VICTORY_GPU_TIMESTAMPS=1`). | GPU bind attribution | `stream.rs:858-862` | **Open** (mark still on every bind). |
| O8 | Occupancy: `7de70a3e`, `394150c6`, `d90c6caa` are 1-warp workgroups that `wg_fold` cannot fold (`group_ops > 0`): hard cap 24 warps/SM = 50 % occupancy on Ada; `eed314ce` indirect dispatches stay unfolded (5.2-5.7k per run). `VICTORY_SPIRV_MEM2REG=1` regressed `7de70a3e` 23.9 -> 39.8 ms/frame and compile 58 ms -> 11.3 s; `394150c6` timed out (>70 s). Driver register/spill stats were never captured (`VICTORY_SHADER_STATS=1 VICTORY_GPL=0` run needed). | Shader occupancy | `w35-*` reports, cached SPIR-V | Open (measure first). |
| O9 | Host memory: whole-chunk pinning force-commits **5.8 GB** of physical pages the title never touched (`phys::place` imports all 29 chunks = 7.1 GB after `MADV_POPULATE_WRITE`; only 1.3 GB were resident before). 1.8 GB of mimalloc is mis-tagged as `other.anon` in the footprint. VRAM: +1.5 GB untracked (block slack, 393 dedicated allocations, 1,951 images not in `TARGETS`). | Host memory accounting | `w35-nobg` smaps/counters | Open. |
| O10 | Prefetch order: core world graphics pipelines fall behind index 800 in `waited-pipelines.txt`; tiering core/mid/tail gave +157 bound hits over 7 simulated runs (+45 on `w35-ssahot`). | Pipeline prefetch order | branch `t3/pipeline-prefetch-hit-rate` `fe443ae5` | **Not in main** (applies cleanly, untested). |
| O11 | Pipeline-binary import is 32-48 ms per hit inside the driver (`vkCreate*Pipelines` from a binary); 68-104 CPU-s per run. Decode/zstd are not the cost (store is uncompressed). | Pipeline loading, GPU pipeline import | `w35-plain/precise/stamp` counters | Driver-side; only fewer/earlier imports help. |

## 2. Code on branches not in `main` (patch not applied)

| Branch | Commit | What | Verified? |
|---|---|---|---|
| `t3/optimize-bvh-ray-intersections` | `0c647b94` | BVH node/triangle SPIR-V: SSA node words (no 28-dword local array), early-out for user/instance nodes, one `UnpackHalf2x16` per bound dword, sort network under a uniform branch; exact NaN/±0/null semantics argued | Not built/tested by the child. Applies cleanly. |
| `t3/optimize-typed-format-unpack` | `5c3a8f93` | Typed-format load/store lowered per format kind (UINT/FLOAT/UNORM...), one `UnpackHalf2x16` per dword | Not built. Applies cleanly. |
| `t3/screen-probe-shader-opt` | `b4b0f6d4` | Keyed `VICTORY_COMPUTE_OPT=1`: LCA hoisting of table resolves, post-mem2reg fold/CSE/branch-prune/DCE | Not built. Applies cleanly. Needs a warm. |
| `t3/pipeline-prefetch-hit-rate` | `fe443ae5` | O10 above | Not built. Applies cleanly. |
| `t3/exact-image-loads` | `2fe0e469` | Skip redundant view/tag/dim checks on exact non-sampled image loads and `resinfo` | Conflicts; `main` has `72d31490` (related, possibly the reworked version). |
| `t3/optimize-wave-reductions` | `d6f32aa2` | Accept WQM-masked `s_and_b32` reductions (32 instances in the top 3 lighting kernels) | Reworked into `main` as `89d0a5cf`. |
| `t3/optimize-heap-publish-scan` | `cf0af0a9` | Skip 1.24 M empty slots on first heap publish | Reworked into `main` as `b38b2a3e`. |
| `t3/optimize-placed-texture-binding` | `a4af8367` | 64-shard target metadata | Overlaps `main` (`a03205cc` 64-shard TARGETS); check before dropping. |
| `t3/vulkan-command-recording-optimization` | `1ec8fb4d` | Per-command-buffer compute bind cache, batched counters | Overlaps `ff801117`; check. |
| `t3/optimize-pcie-buffer-reads` | `9c8bfd31` | `VICTORY_VRAM_TILES_FAST` | Reworked as `b4e96e5a`. |
| `t3/flag-invalid-soak-speedups` | `0aa47e09` | Score validity rules | Reworked as `8cf71642` (`score_valid.rs` is in `main`). |

Everything else (16 branches) is already in `main` patch-for-patch.

## 3. Closed: fixed in `main`, or no win found

- **Sparse bind ordering:** wait semaphores dropped after the first 1024-bind chunk -> fixed (`0aafa804`). Non-monotonic coalescing miss in `push_bind` noted.
- **SSA warm misses:** `warm_index::load` ran before the binary store selected its variant, so a stale index of another GPU feature variant said "1668 unchanged" -> fixed (`fcba23e7`, `2b05c86e`).
- **Timestamp overhead:** `query.rs` has no runtime callers; the real allocations were in `timestamps.rs::resolve_span` -> fixed (`428926be`).
- **LDS contention:** no provable win; `7de70a3e` LDS ops are already 1:1, ptxas folds the bounds selects. Its regression under mem2reg is register pressure, not LDS.
- **CPU import dedup:** 1-22 calls/s; time is `mirror::import` in the driver, not the dedup.
- **Pipeline binary decode:** no win (see O11).
- **Descriptor updates** (`6f830fba`), **sparse cache tests** (`93785fe2`): in `main`.

## 4. Earlier wave (09:32-12:58), all in `main`

- **Vodka v0.7.7 parity audit:** P0 items `EarlyFragmentTests`, secondary sampler LOD bias (`w[12]`), `CS_GenerateRayCoords` fog tile bounds are now in `main` (`bd77d869`, `c1aba575`). `VICTORY_SAMPLER_STATE` default: check.
- **CPU bottleneck (streets17/road20):** `bind_placed` 146-177 ms/frame from ~214 image creates + detiles per frame; detile unbatched behind one global mutex; `reclaim_dead_targets` every 250 ms retiring 16k targets that are remade at once. Acted on in W1-C/W2-C (`a03205cc`, `9a86924c`).
- **VRAM placement design:** why `VICTORY_VRAM_POOL` cut views (backing-keyed 256 MiB chunks break VA contiguity) and the tile-backed sparse-VA design now in `main` (`394cd047`, `976922c4`).
- **Shader forensics:** table of emitter perf switches and defaults; fed W1-A/W2-B.
- Implementation waves W1-A..D and W2-A..D: merged (`bd77d869`, `394cd047`, `a03205cc`, `2c3703ad`, `976922c4`, `9a86924c`, `aad7fa59`, `a4ce6b8d`).

## 4. "Sparse loading stall" (completed after recovery; `w35-fasttiles` vs `w35-nobg`, base `6bd6aae5`)

`VICTORY_VRAM_TILES` stalls on the loading screen (17 pipelines, streaming stops at `reads=24576`);
`t.stamp.all` 750 us/call vs 23.5 us; the title's `+0x2215ea0` workers never get past their first wait.
Already fixed on `main` (`d77eec6a`, `7ce26535`): publish on every remap, per-granule `run_at`,
one-view-per-page books, per-tile snapshot drain, snapshot before CPU texture reads
(`texture_source.rs`). **Still open, from its report:**

- `promote_batch` holds the process-wide `MAKE.lock()` across `data_ranges`, `map_view`, staging
  copies and `init_tiles_batch` (`vkQueueSubmit` + `vkWaitForFences`): every stamping thread
  serialises behind a GPU fence. Reserve tiles (`insert_tile` Pending) under the lock, upload outside it.
- Non-pool views are promoted `PROT_READ`; the title's streaming writes then fault page by page
  (566 demotions of `0xfe580000..0xfe730000`, each `wait_gpu` + readback). Promote pool ranges only, or
  skip ranges with recent CPU-write faults. `w36-tiles8` adds: texture memory must stay out of promotion
  (4.8k snapshot reads, heap publishes 51.7 s, watchdog before the loading art).
- `gpu_detile` submits with no wait on pending sparse binds (`enqueue_binds` is async): a detile can
  read an unbound page (zeros). Flush or wait on the sparse-bind semaphore before a detile of a window BDA.
- `ensure_span`: `Precheck::Wait(t, 0)` at `start_va` advances by `GRANULE` without rechecking it, so
  that page's alias is never bound.
