# Async compute overlap & pre-live correctness review (2026-12-25)

Branch `t3/async-compute-overlap` (base `c6c51bde`). CPU-only analysis and tests; no game load or GPU run executed.
Run data read from `/home/desu/proj/Bloody/target/loop/w254-wave30-quiet/`.

## 1. w254 overlap bound (derived from `queue-timeline` + `gpu-time-all`)

- `gpu-time-all-1-1.tsv`, steady windows `w>=10` (13 windows, 65.1 s): total **879.3 ms/s (87.9%)**;
  compute **578.5 ms/s (65.8% of GPU time)**, graphics **279.3 ms/s (31.8%)**, other 21.5 ms/s (2.4%).
- `run-1-1.log` confirms a dedicated async queue family exists (`transfer_family=1 queue_index=0 dedicated_family=true`);
  w254 ran with `compute_lane=false` (128,902 `S` lines all lane `g`).
- In `run-1-1.log`, all 150 logged unmet-wait entries on the 4 compute queues (`0x20008ae0030/060/090/0c0`) have
  `lists=1`; all 142 on graphics (`0x20008ae0000`) have `lists>=4`. `queue-timeline-1-1.txt` does not tag guest queue
  handles per `S` line when `compute_lane=false`, so `lists=1` is an upper-bound proxy that may include some 1-list
  graphics submissions.
- Steady frames `28061..28160` (`n=100`, matching reported 57.0 ms/f): `wall = 57.88 ms/f`, `GPU busy = 55.08 ms/f`,
  `gap = 2.98 ms/f`, `max_single_sub = 12.07 ms/f`.
  - `lists=1`: 23.2/f, **6.67 ms/f** (direct `W`: 4.8/f; transitively waited by gfx via `W`: 3.8/f, 1.59 ms/f).
  - `lists=2`: 3.08 ms/f; `lists>=3`: 45.32 ms/f.
  - `W` edges/f (`from_lists -> to_lists`): `3+->0: 3.00`, `1->3+: 2.84`, `0->3+: 2.25`, `3+->1: 2.02`,
    `2->1: 0.99`, `1->1: 0.99`, `1->2: 0.98`, `0->1: 0.66`.

| model (frames 28061..28160, respecting `W` edges) | GPU busy ms/f | saved vs 55.08 | optimistic wall ms/f (+2.98 gap) |
|---|---:|---:|---:|
| `lists=1` -> 1 async compute lane | 48.67 | **6.41** (96% of `lists=1`) | **~51.5** |
| `lists=1` -> 4 async compute lanes | 48.67 | **6.41** (gfx FIFO dominates) | **~51.5** |
| `lists<=2` -> 1 async compute lane | 45.54 | **9.54** | **~48.3** |
| pure `W`-DAG (unbounded lanes, no FIFO) | 16.31 | 38.77 | theoretical only |

Optimistic lower bounds assume zero SM/memory contention slowdown and unchanged 2.98 ms/f gap. **Async compute alone
cannot reach 8.5 ms/f** because 45.32 ms/f sits inside `lists>=3` graphics submissions.

## 2. Correctness fixes before first live run

| commit | file(s) | bug closed |
|---|---|---|
| `e9b7b9ac` | `victory-vulkan/src/sparse_window/mod.rs` | Sparse window `VkBuffer` used `EXCLUSIVE` instead of `CONCURRENT` with `compute_sharing_families()` (other buffers already used `CONCURRENT`). |
| `c4ff237e` | `victory-gpu/src/{remap,remap_tests,queue_issue}.rs` | Cross-lane guard-table retirement race: `take_due` could unlist a range while the other lane had already seen `DIRTY == false` before `note_issued`. Added `GUARD_PHASE` + `SubmitGuard` (`begin_guard_submit` / `finish_issued`, cleared on `Drop`) and deferred `PendingUnlist -> Unlisted` while either lane is in the pre-issue window; gated `note_issued`/`note_compute_issued` to `#[cfg(test)]`. |
| `45d90d8f` | `victory-gpu/src/{fence_async,list}.rs` | `IN_FLIGHT` stored a single `u64` per address: duplicate pending values cleared the newer entry early, and a 32-bit write zeroed memory's upper 32 bits for a 64-bit reader (`label_writes_w32` = 150,800 in w254). Changed to `VecDeque<(u64, bool)>` + `in_flight_for(at, ask_wide)`. |
| `b58e9e67` | `victory-gpu/src/record{/submit2.rs,.rs}` | Kept image copies (`CopyImage`, `CopyImageRegion`, `CopyBufferToImage`, `CopyImageToBuffer`), `ClearColorImage`, and layout-changing `Barrier::Image` (`from != to`) on graphics (same-layout `Barrier::Image` stays compute-eligible). Added `LAYOUT_ORDER` mutex guarding `plan_layouts`..`commit_layouts` when `async_compute_enabled() && touches_image_layouts`. |

Verified non-bugs (unchanged): `queue_issue.rs` still holds per-lane `_turn` across `Publishing::begin()`;
`list::label_value` checks `in_flight_for` before memory; `image_sharing_families` and other buffers use `CONCURRENT`;
`vram_tiles_wait::CARRY` is `thread_local!`; `slice_carry` is per-lane; `ptr_pagedir_stage` has per-queue lists;
`xqueue/batch.rs` requires `tile_writes.is_none() && skin.is_empty()`; `submit2` waits/signals `ALL_COMMANDS`.

Tests (CPU only, `VK_ICD_FILENAMES=/nonexistent`):
- `cargo nextest run -p victory-gpu -E 'test(remap) | test(fence_async) | test(submit2) | test(xqueue)'` -> exit 0.
- `cargo nextest run -p victory-vulkan -E 'test(sparse_window) | test(image_sharing_families) | test(compute)'` -> exit 0.

## 3. Intra-list reordering / barrier merging estimate

`gpu-stats-1-1.json` (28,466 frames, 123,721 submissions): `barrier_calls` 2,109,471 (17.1/sub; 1,349 last frame,
max 2,667); `barrier_title_seen` 1,549,041; `barrier_ask_uav_to_uav` 1,376,348 (88.8%); `barrier_ask_read_to_read`
649,865 (42.0%); `barrier_ask_global` 97,188 (6.3%); `barrier_mem_compute_to_compute` **649,390** (33.1% of memory
entries); `barrier_mem_compute_to_graphics` 288,791; `barrier_mem_mixed_to_mixed` 316,289; `barrier_title_ledger_narrowed`
1,057,819 (kept 373,923, dropped 117,299); `barrier_title_later_trimmed` 799,916 (dropped 66,290);
`barrier_timestamp_marks` 4,511,577 (profiling-only `ALL_COMMANDS` drains); `indirect.clamp_batches` 330,325
(pre-elided 52,490, pre/post shared 43,439).

**No exact resource-disjoint overlap bound can be derived from w254** because `barrier_title_ranges == 0` (no
per-resource ranges captured). A stream-level range census is needed before quoting an intra-list reordering bound.

## 4. Recommendation: conditional GO for one monitored live run

- **Switches:** `VICTORY_ASYNC_COMPUTE=1 VICTORY_VALUE_WAIT_HOLD=1 VICTORY_FENCE_ASYNC=1` (add
  `VICTORY_GPU_TIMESTAMPS=1` only if comparing shader times; note 4.5M timestamp marks add profiling drains).
  Rollback: `VICTORY_ASYNC_COMPUTE=0`.
- **Read to judge:** frame ms vs 57.0 ms w254; `queue-timeline` `G c` vs `G g` overlap; `xqueue.cross_waits`;
  `ptr_guard.refused`; Vulkan validation errors / `VkResult::ERROR_DEVICE_LOST`; kernel `Xid`.
- **Residual risk / not proved on CPU:** `remap::push` keeps `due_compute = COMPUTE_ISSUED` with 0 margin (adding 512
  would deadlock when compute is idle); a compute list recorded before a remap and delayed past 512 graphics submits
  could see retired memory. Real-GPU scheduling, driver sync, SM contention, and desktop-GPU hang safety cannot be
  proved without a live time-bounded run.
