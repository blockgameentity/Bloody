# Defer-record: remove drains & parallel finish (2026-12-25)

CPU-proved only (`VK_ICD_FILENAMES=/nonexistent`). No game load, GPU job, or push.
Switches: `VICTORY_DEFER_RECORD=1` (off by default; `=0` inline), `VICTORY_DEFER_WORKERS`
(default `6` >=24 CPUs, `4` 16..23, `2` 8..15, `0` <8), `VICTORY_DEFER_CPUS=all|e|p` (default `all`).

## w258 baseline (`target/loop/w258-defer-record/`, 120.2 s, 101,081 submits, avg 3.8 lists/submit)

`perf crit` (62.7 ms/frame, 950 frames): title `19.2`, GPU-wait `18.9`, **`wait.defer_drain` `17.22`**
(run `5.88` + runnable `0.38` + blocked `10.96` in `__futex_wait`), `render_targets` `0.70`, `reset` `0.21`.
Five stalls totalled `483.3 ms` (max `154 ms`) blocked in `wait.defer_drain`. Counters: `defer.deferred`
`51,672,856`, `worker_run` `37,995,903` (73.5%), `caller_run` `13,668,572` (26.5%), `drains` **`699,891`**,
`drain_us` `97,950,834` (`140 us/drain`). Four saturated workers (`rec-defer-1` 15.26, `-3` 14.91, `-0` 12.41, `-2` 11.80 ms/frame).

**Drain callers (w258 had no per-caller counters; `699,891` total measured, rest bounded):**
- `Close` / `vulkan_streams`: ~384k lists submitted (101k x 3.8); each previously drained synchronously.
- `OMSetRenderTargets`: `243,426` (`passes_total` bound); `Clear*`: `clear_rects.of_sub_view` `3,147`.
- `CopyTextureRegion` (`14,656`), `CopyResource` (~7–8k), `Write/Wait` (302,835 writes in trace window), `SetDescriptorHeaps` (1 at boot).
Exact per-reason counts now emit in `defer.drain_by.*`, `defer.drain_us_by.*`, `defer.caller_run_by.*`.

## What changed

- **Lock-free SPSC queue + work-stealing pool** (`list/defer_queue.rs`, `list/defer_pool.rs`, `list/defer.rs`):
  chunked SPSC (`CHUNK_CAP=64`, spare recycle, no lock/record), `WAKE_BATCH=4` (`Close` wakes at once),
  `WORKER_BATCH=64`, `SPIN=40 us` idle / `WAIT_SPIN=20 us` drain, Dekker `SeqCst` `queued_lists`/`sleepers`,
  per-worker `parking_lot::Mutex<VecDeque<Arc<Queue>>>` with stealing, 6 workers on 28 CPUs. Drains help **own list only**.
- **Deferred `Close` & parallel submit finish** (`list.rs`, `queue.rs`, `free_hooks/submit.rs`):
  `Close` sets `UNCLOSED`, queues `Op::Close` (`force_wake=true`), returns immediately. Submit calls
  `finish_deferred(lists)` once before `stamp_defer::needed` / `VALUE_WAITS` / streams, waking unfinished lists in parallel.
- **No mid-list drains** (`state.rs`, `copies.rs`, `copy_vulkan.rs`, `heap_roots.rs`, `list.rs`,
  `fence_serial.rs`, `value_wait_diag.rs`): captured `RtvRecord`s for `OMSetRenderTargets`/`Clear*`;
  snapshotted packed rows for buf-to-tex `CopyTextureRegion`; deferred `CopyBufferRegion`, `CopyResource`,
  `CopyMemoryToMemoryX`, tex-to-tex/readback `CopyTextureRegion`, `SetDescriptorHeaps` (lock-free idle skip),
  `WriteBufferImmediate`, `WaitOnValue`, `ResolveQueryData` with call-time `seq`/`seq_base`.
  Guarded `vulkan(this)` in write/wait event logs with `value_wait_diag::logging_events()`.

## Memory-order proof (inputs the title may overwrite)

| input | overwritten after | proof |
|---|---|---|
| root constants, VB/IB views, viewports, scissor, blend, barriers | call return | copied into `Op` / parsed (`Enhanced`) at call (`defer.rs`) |
| `OMSetRenderTargets` / `Clear*` CPU descriptors & rects | call return | `RtvRecord` & `SmallVec<[[i32; 4]; 4]>` copied at call (`state.rs`, `list.rs`) |
| `SetDescriptorHeaps` array & heap object | call return | `(start, count, step)` extracted at call (`state.rs`) |
| `CopyTextureRegion` structs, box, upload buffer (`dst=tex, src=buf`) | call return | structs/box copied; packed source rows copied to `Box<[u8]>` at call (`copy_vulkan.rs`) |
| `write32/64`, `wait_value/64`, `resolve_queries` order | call return | global `seq` / `seq_base` assigned at call (`fence_serial.rs`, `list.rs`) |
| `List` `stamp_ticket`, `VALUE_WAITS`, held writes, stream | `Close` / submit | `Op::Close` runs last; `finish_deferred(lists)` drains all lists before submit reads them |
| `Reset` / `Release` list memory & pointers | `Reset` / `Release` | both drain `this` first; `close_for_good` sets `dead=true` (`SeqCst`), waits `running==false` |
| D3D12 resource/pipeline/signature; GPU-written tex/readback | GPU fence | D3D12 lifetime keeps objects alive until GPU completion; `finish_deferred` precedes submit |

## Evidence (CPU tests + release bench)

- `nextest --release -p victory-gpu -E 'test(list::defer) | test(value_wait_diag) | test(fence_serial)'`:
  **11/11 passed** (0.153s): 199 seeds x 600 calls direct vs queued (scribbled pointers), 4 concurrent
  title threads x 24 lists x 800 calls, deferred `Close` + parallel `vulkan_streams`, buf-to-tex overwrite,
  write/wait/query `seq` order, captured `RtvRecord`s.
- `bench_defer` (release, 600 calls/list, 200 lists, 4 rounds; **before** = `2026-12-22` loaded run):

| mode | ns/call (title thread) | `Close` / list | `finish1` / list | `finish4` / 4 lists |
|---|---:|---:|---:|---:|
| off (before -> now) | 2578–5104 -> 205–245 | 0 -> 0 | 0 -> 0 | 0 -> 0 |
| on (before -> now) | 157–496 -> **52–77** | 1.2–8.8 ms -> **0 us** | n/a -> 112–154 us | n/a -> **217–373 us** (74 us/list) |

Calls are ~3.6x faster than `off` on the recording thread (mean 61.5 vs 221.5 ns/call). `finish4` gives
1.72x parallel speedup (297 us/4 lists vs 4 x 128 us serial). With zero title work between calls in the
synthetic bench, `on` total (37 + 128 = 165 us) exceeds `off` (133 us) by hand-off cost.

## Expected ms/frame & what one live load must read

- **Derived ceiling** (not a forecast): moving `Close` off the job thread and removing mid-list drains removes
  most of the `17.22 ms` `wait.defer_drain` on job threads, shifting remaining tail waits onto submit's
  `finish_deferred(lists)` (parallel across ~3.8 lists). With title CPU overlap (~15.9 ms/frame), a
  **~6–14 ms/frame** hook reduction is plausible if 6 workers keep up with 5+ job threads; cannot beat the
  title's ~19.2 ms CPU floor (`w256-w258-2026-12-25.md`).
- **Not proved**: live speed, RSS/swap impact of `CopyBufToTex` snapshots (~50 KiB avg x 5,487 uploads/120 s
  in w258), pipeline-bound draw equivalence (no device), and real-title worker saturation.
- **One live load should read**: `fps`, `critpath` (`wait.defer_drain`, submit waits), `defer.drain_by.*`,
  `defer.drain_us_by.*`, `defer.caller_run_by.*`, `defer.worker_run` vs `caller_run`,
  `defer.close_deferred`, `defer.submit_waits`, `defer.submit_parallel_lists`, `defer.steals`.
