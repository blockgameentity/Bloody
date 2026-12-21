# Ray-binning counter in VRAM (2026-12-21)

Branch `t3/8f32f7f6`. CPU-only; nothing here ran on the device.
Kernel `151fe94a551b2bbe` `indirect_diffuse_lighting:CS_ScreenProbes_EvaluateRayRequests_RayBinning`, w221: 2.855 ms/dispatch, once a frame, #2 GPU cost.

## Where the counter lives and why it stayed in host memory

- 480 B = 120 dwords, root slot `[s64:s65]+0x140` of the kernel, `buffer_atomic_add` of 1 per thread (1.84 M threads, 57,600 warps), no return value (no `glc`).
- Title memory, same 64 KiB page as indirect arguments. w221 `placement-kernel|7de70a3e...|R|0xf54bc560+480|page_off=0xc560|host.not_promoted|first_blocking_page=0xf54b0000`
  and `fa264909` the same `reason=indirect_args`: the page is held back by the whole-page indirect protection, so no tile (`not_promoted`).
- The title does not read it in a way that matters: its consumers are GPU kernels (`7de70a3e` TraceRays_RayBinning, `fa264909`, clear/offset stages) and the
  indirect grids derived from it. w163: only 6 of 1,112 indirect-arg samples could even read a host grid, so a host copy stale by 250 ms is not seen.
- **Why the default policy never shadowed it:** `VICTORY_VRAM_SHADOW` only proposes UAV extents of >= 256 KiB (`_MIN_KIB`); 480 B is under that and under
  `_SMALL_MIN` (1024), and `_SMALL` itself was off. The w221 run set `VICTORY_PLACEMENT_KERNELS` without `151fe94a`, so its `placement-kernel|` lines do not even name this kernel's views.
- The earlier doc line "VRAM-shadowing saved only 0.15-0.2 ms" was misread: **0.15-0.2 ms is the kernel's cost with the shadow** (w161 0.120 vs w162 3.111;
  w177 0.150 vs w175 2.513; w180 0.203 vs w181 2.812 ms/bind, ~26x). The shadow reached it; only the switches (five `SMALL` vars + three `REPAIR` vars) kept it off.
- Cost model: a warp's 32 same-address atomics fold in hardware to one PCIe transaction; 57,600 x ~50 ns serialised = 2.9 ms. Matches w221.
  Hence the subgroup/workgroup aggregation in step 3 cannot win: w157/158 combined atomics 2.995 -> 2.738 ms, and per group the floor is 57,600 atomics. **Not implemented.**

## Change: `VICTORY_RAYBIN_COUNTER` (default on, `=0` = old; runtime, no warm, no re-translation)

`phys/vram_shadow/raybin.rs`: the w160-w181 experiment as a preset. Unless the variable itself is set in the environment (explicit always wins), it supplies

| variable | preset |
|---|---|
| `VICTORY_VRAM_SHADOW_SMALL` / `_MIN` / `_MAX_KIB` / `_REFRESH` | `1` / 480 / 1 / 1 (host copy refreshed every 250 ms tick) |
| `VICTORY_VRAM_SHADOW_SMALL_KERNELS` | `151fe94a` (only that program's views are proposed) |
| `VICTORY_VRAM_SHADOW_MEDIUM` | `0` (else the kernel list would also shadow its 57,600 B per-probe counter, already in the VRAM pool) |
| `VICTORY_REPAIR_SMALL_STAMP` / `_BYTES` / `_KERNELS` | `1` / 480 / `151fe94a,c92ddcce,1e16f1bd,6397c5b9,1dd7bd29` (the quiet issue-time repair of w174-w178) |

The coherence is unchanged from the small-shadow mode and was not weakened (`vram_shadow.rs` "Small ranges"): a CPU store into the range is caught by the once-a-tick compare and sends
the shadow home keeping the CPU's byte; the host copy follows the shadow at the refresh; a slot recorded before the shadow existed gets the shadow's device address at issue (the w173 race).
Known holes (unchanged): a CPU store of the value the host already holds since the last refresh is invisible; a store racing the refresh is lost. Both are on GPU scratch the CPU does not write.

Also: `note_ranges` no longer loses its `note_repeat` skip merely because a kernel filter exists; the filter only matters for a list with a small/medium range (`kernel_filter_matters`).
`VICTORY_VRAM_SHADOW=0` also turns the preset off.

### Tests (`cargo nextest run -p victory-gpu`: 1709 passed)
`phys::vram_shadow::raybin::tests`: preset off sets nothing; on = exactly the w160-w177 values; explicit variable wins; the 480 B counter is small and the 57,600 B counter is neither small nor medium;
`kernel_filter_matters`; the preset parses into the quiet-repair filter (480 B, five kernels, no trace). The shadow's own coherence model tests (`tests_small`, `tests_model`, ...) are the existing 110.

## Expected effect
151fe94a 2.8 -> ~0.15 ms/dispatch (-2.7 ms/frame GPU of 55.6), if the shadow forms at the first lit frames (min hits 2, delay 1.5 s). Frame time is CPU-bound now (13.1 fps), so fps follows only as far as the GPU critical path matters.

## What to read in the next run
- Log: `VICTORY_RAYBIN_COUNTER: small VRAM shadow ...` (once); `VICTORY_VRAM_SHADOW:` creation lines with `len=480`; `no shadow for this range` / `a ban ended` / `edge bytes changed in the host copy`.
- Counters `vram_shadow.live`, `.banned`, `.ban_retried`, `.demoted.*`, `.refused.*`, `.unripe`; `vram_shadow.edge.*` (w171: 120 runs changed in host memory at promotion exceeded the 64-run limit: if it recurs the shadow goes home, 151fe94a back to ~2.8 ms; raise `VICTORY_VRAM_SHADOW_EDGE_MAX` / the run limit only after naming the writer).
- `table-issue|...|repaired=true` lines (`VICTORY_REPAIR_SMALL_STAMP` is quiet: only a changed address logs).
- `perf gpu` 151fe94a ms/bind in the last windows (expect 0.1-0.2); `VICTORY_PLACEMENT_KERNELS` should now include `151fe94a` to see its views as `shadow` not `host.not_promoted`.
- CPU: the repair hook adds one tracker lock + prefix compare per compute root flush (`matching_compute`); watch `table_stamp` and the job threads against a `VICTORY_RAYBIN_COUNTER=0` run, w177's 40 vs 11 us/call was confounded by other builds.
- Any Xid, an empty ray grid (`VICTORY_ARGS_SNAPSHOT_COMPUTE=7de70a3e` samples at zero groups) or hair/skin regressions: `VICTORY_RAYBIN_COUNTER=0` is the one switch back.
