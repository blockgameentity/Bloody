# G22: the live command shape around a dispatch (2026-12-20, CPU-proved; the gate is for the GPU runner)

## Question

Live, the GPU tail (1,200+ pipelines, ~30 of ~60 ms/frame) costs 17-22 us per bind. G21 timed five of its kernels with their real SPIR-V
alone: 1-8 us, and mirroring tables to VRAM saved 0-4 %. G16: a barrier is 0.56 us a dispatch, any scope. So ~10-15 us per bind is in
what the live stream records around a dispatch, or in the data being megabytes.

## What the recorder emits per title compute dispatch (read from `stream.rs`, `command/*`, `descriptor/bound/state.rs`, `timestamps.rs`)

| item | per dispatch | note |
|---|---|---|
| `vkCmdBindPipeline` (title's bind) | 1 | `command/record.rs::bind_pipeline`, no same-pipeline dedupe |
| `vkCmdBindPipeline` (folded sibling) | +1 when the pipeline has a sibling and X >= K | `wg_fold`, **default on**; the title's bind is replaced at once |
| `vkCmdPushConstants` (X, `ALL` stages, 4 B at 128) | +1 when folded | `command/transfer.rs::bind_folded` |
| parameter slice | `SetParam` (descriptor buffer path, one `vkCmdSetDescriptorBufferOffsetsEXT`) when the slice changes, nothing when equal; push descriptor path: push + sets every time | `CommandBindState`; descriptor buffers + sets are bound once per command buffer |
| barrier | 1 per dependent dispatch (precise, ~1,581 per world frame) | G16: 0.56 us |
| timestamp mark | 1 `ALL_COMMANDS` write per label change when `GPU_TIMESTAMPS=1` | `timestamps.rs::mark`; a drain before every bind |
| clamp batch (indirect only) | 2 dispatches + binds + 2 barriers | not in G22 (direct dispatches only) |

Not found redundant: the parameter set (tracker already makes an equal offset a no-op), the descriptor-buffer binds (once per command buffer).
**Found redundant on the CPU:** with the fold on (default) every folded dispatch records the title's base bind and, with nothing in between
that needs the base, the sibling's bind: one `vkCmdBindPipeline` for a pipeline that never runs.

## Change: `VICTORY_FOLD_LAZY_BIND=1` (runtime, default **off**, no warm)

`wg_fold::Bound` gains `deferred`; `bind_pipeline` leaves the bind unrecorded for a pipeline with a sibling (not for a heap pipeline);
`use_folded` (reached by every direct and indirect dispatch of such a pipeline) binds whichever pipeline the dispatch runs via
`Bound::want`, the one place that decides. Unit tests (`wg_fold::tests::lazy_bind`): a dispatch runs the pipeline it names in both modes, eager
2 binds / lazy 1 per folded dispatch, lazy never binds more than eager nor a pipeline that does not run, a base dispatch right after a lazy bind
binds once. Why off: unmeasured on the card; flip the default if G22's "second bind" figure is >= ~0.3 us, then A/B live with
`--ab-live 'plain,VICTORY_FOLD_LAZY_BIND=1'` (counters: `wg_fold` folded/unfolded dispatches; GPU time of the tail).

## Gate G22 (`g22_dispatch_shape.rs`, `g22_plan.rs`, `g22_modules.rs`)

The same `n` dispatches (same entries, same kernel work) in different shapes (`g22_plan`, checked on the CPU), one command buffer between two
timestamps, us per dispatch, median of 31:

| shape | meaning |
|---|---|
| `grouped` | floor: `AAAA BBBB`, a bind + param set per run |
| `grouped+rebind` | a redundant bind + no-op param set before every dispatch -> **cost of binding the pipeline already bound** |
| `grouped+altparam` | slice change every dispatch, same pipeline -> **cost of a parameter-slice change** |
| `inter` | `ABC ABC`: the live shape; `inter - grouped+rebind+altparam` = **the pipeline switch itself** (different shader code) |
| `inter+barrier`, `inter+mark all/top/bottom` | barrier; the profiler's mark (G16 measured it on a trivial kernel; here on real ones) |
| `fold: inter both (today)` / `fold: inter lazy` | the double bind vs the lazy one; difference = **the second bind** |
| `full unfolded`, `fold: full ...` | everything a profiled live dispatch records |
| sweep | `inter` with views of 256 / 4096 / 16384 KiB in host memory vs VRAM, tables host both times |

Kernels: G21's five tail kernels plus up to 16 more compute modules from the cache (`VICTORY_G22_AUTO`), spread over their sizes up to 96 KiB, so the
switch is among ~20 distinct pipelines.

```sh
scripts/gpu env VICTORY_GATES=G22 \
  VICTORY_G14_SPV_CACHE=/home/desu/.cache/victory/cache/spirv-5838b3fa5ea2e85a-w32-fc788-sf3f-il \
  cargo nextest run -p victory-vulkan g22_dispatch_shape --no-capture
# fewer/safer: VICTORY_G22_AUTO=0 (only the five named kernels)   bigger: VICTORY_G22_GROUPS=256 VICTORY_G22_N=2000
```

Read the `GATE G22 PASS [...]` line (deltas in us per dispatch):

- `rebind +x`: x >= 0.5 -> the stream's lack of same-pipeline dedupe costs; add a deduped bind (title re-binds the same pipeline often).
- `param change +x`: big -> parameter slices per dispatch matter (the ring/offset design); ~0.1 -> no.
- `pipeline switch +x`: the NVIDIA switch cost; if it is most of 10-15 us, the tail is **pipeline count**, and only fewer/merged pipelines or fewer
  binds help (sorting dispatches by pipeline is not legal across dependencies, but a 'same-pipeline run' census would say how much is possible).
- `mark all +x`: x * ~2,000 marks a frame = how much of the measured tail is the profiler (w145: timestamps off did not raise fps; this says why or not).
- `barrier +x`: should be G16's 0.56.
- `fold: today vs lazy`: the second bind. >= 0.3 us times ~1,000 folded dispatches a frame -> turn `FOLD_LAZY_BIND` on.
- `data N KiB host vs vram`: if the host-vs-VRAM delta grows with N and at MiB sizes reaches 5-15 us, the missing time is data in host memory at real
  sizes (placement/tiles work); if it stays ~0 at 16 MiB, it is not.
- If every factor sums to < 5 us over `grouped`: the tail's 17-22 us is not in the recorded stream's shape on this device; next suspects are cold L2 /
  instruction caches after 1,200 different kernels (the gate's ~20 are warm after warm-up) and queue-level overlap loss; test with `VICTORY_G22_AUTO=200`.
