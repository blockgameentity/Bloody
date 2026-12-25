# Title code on the critical path (`w257-free`, 2026-12-25)

## Summary
- Target: 57 ms -> 8.5 ms/frame. In `w257-free` (`free hooks` window: 932 frames / 17.92 s), mean frame is **19.23 ms** (p50 16.39, p90 23.62, 52.01 fps). Normal window before it: 31.75 ms/frame (31.49 fps).
- `free crit`: **19.3 ms/frame** = job title **15.93** (run **11.49** + runnable **0.99** + blocked **3.46**) + wake **0.4** + other **3.0**.
- **Caveat on profile ms/frame:** `profile-guest-{19,23,24,25}.folded` sampled the normal part before the free window (9,111 samples across `guest-23/24/25`, 4,884 non-sys, 4,070 title leaf). `est ms` below scales title-leaf share onto `free crit`'s 11.49 ms running time assuming similar mix; it is not a direct free-window profile.
- **Hidden floor inside `w257-free` (out of area):** `crates/victory-gpu/src/list/table_fill.rs::note` does not check `free_hooks`, so `table_fill::note` (`heap_transient::mark` + `lock_set` + Release fence) still runs on every `0x4d9efd0`/`0x4eec8e0` call (`table_fill.noted` 11.19M; `lock_set` 74 / 0.81% of job samples). Non-title job leaves also include `atomic_load<u8,_false>` 158 (1.73%), `__memmove_avx_unaligned_erms` 153 (1.68%, 152 via `copy_simple <- 0x4fd2bdd`), `__sched_yield` 30 (0.33%), `vcruntime140.dll+0x12db` 17 (0.19%).

## 1. Top 15 title 4 KiB buckets (`guest-23/24/25`, 4,070 title leaves)
| # | Bucket | Samples | % all | % title | Est ms/fr (of 11.49) | What it is |
|---|--------|---------|-------|---------|----------------------|------------|
| 1 | `0x4d9f000` | 2757 | 30.26% | 67.74% | 7.78 | `0x4d9efd0` `descriptor_table_fill`: Loop 1 `0x4d9f059` (1639), Loop 3 `0x4d9f117` (1082) `vmovups` stores; `guest-23` callers: `0x321d8<-0x3346d` 61.8%, `0x321d8<-0x33f63` 12.1%, `0x248c418<-0x248cb78` 11.8%. |
| 2 | `0x550c000` | 83 | 0.91% | 2.04% | 0.23 | SIMD distance/falloff (`vrsqrtps`/`vhaddps`/`vfmadd213ss` in `0x550c7c0..0x550d261`). |
| 3 | `0x4eec000` | 71 | 0.78% | 1.74% | 0.20 | `0x4eec8e0` `cctx_descriptor_table_fill_impl`: async compute instantiation (`-0x12300`). |
| 4 | `0x3262000` | 68 | 0.75% | 1.67% | 0.19 | `0x3261fd0..0x326605b` per-object culling/traversal. |
| 5 | `0x3264000` | 35 | 0.38% | 0.86% | 0.10 | Same fn (`0x3261fd0..0x326605b`), bitset check / broadcast. |
| 6 | `0x4da9000` | 32 | 0.35% | 0.79% | 0.09 | `0x4da9ec0..0x4da9f41` 18 KiB scalar non-zero qword scan (2248 qwords). |
| 7 | `0x4e4b000` | 25 | 0.27% | 0.61% | 0.07 | Hot helper around `0x4e4b226`/`0x4e4b755`. |
| 8 | `0x0032000` | 23 | 0.25% | 0.57% | 0.06 | Caller/dispatch around `0x3278b`/`0x3276f` (same region as `0x321d8`). |
| 9 | `0x0b5a000` | 20 | 0.22% | 0.49% | 0.06 | `0xb5a8ee` 64-bit Murmur/splitmix hash mix (`0xb5a5d0..0xb5adb4`). |
| 10 | `0x4dbd000` | 19 | 0.21% | 0.47% | 0.05 | Title graphics/resource helper. |
| 11 | `0x4ebd000` | 18 | 0.20% | 0.44% | 0.05 | Title graphics/resource helper. |
| 12 | `0x0139000` | 18 | 0.20% | 0.44% | 0.05 | Title code. |
| 13 | `0x248c000` | 16 | 0.18% | 0.39% | 0.05 | Caller of `0x4d9efc0`. |
| 14 | `0x0292000` | 16 | 0.18% | 0.39% | 0.05 | Title code. |
| 15 | `0x4da8000` | 16 | 0.18% | 0.39% | 0.05 | Title code (adjacent to `0x4da9ec0`). |
- Notable outside top 15: `0x2e7000` had **12** samples (0.29% title, ~0.03 ms/fr est) at `0x2e7ff1` (`insertq xmm0, xmm1, 0x10, 0x10`) taking unpatched `SIGILL`. `guest-19` (render, 204 title leaves / 3,037): `0x4e3b000` 37, `0x4dbf000` 26, `0x4da9000` 23, `0x4dbd000` 10, `0x4dbe000` 9, `0x371000` 7, `0x34b000` 5, `0x4d9f000` 4.
- `clzero` is already patched in `w257-free`: `clzero.emulated=5`, `clzero.patched=5`, `clzero.refused=0`, `clzero.stale=0`.

## 2. Changes & microbenchmarks (i7-14700K, CPU-only)
- **SSE4a `insertq`/`extrq` patching (ON by default, `VICTORY_PATCH_SSE4A=0` disables):**
  - Files: `crates/victory-loader/src/linux/{emulate_sse4a.rs,emulate_sse4a_tests.rs,emulate.rs,emulate_clzero.rs,mod.rs}` plus cross-area 4-line counter hook in `crates/victory-hle/src/modules/xmem/portable_alias.rs` (`sse4a.{emulated,patched,refused}`).
  - Replaces immediate `insertq`/`extrq` on first `#UD` with `jmp rel32` into the near RWX pool using legacy SSE (`pextrw`/`pinsrw` for 16-bit aligned `insertq` such as `0x2e7ff1`, `movq`/`pinsrq` otherwise), preserving GPRs, EFLAGS, `XMM[127:64]`, `YMM[255:128]`. Refuses instructions crossing a 16-byte boundary.
  - Randomized stub equivalence tests pass against `apply_sse4a` (no live ms/frame gain claimed beyond removing `SIGILL` at `0x2e7ff1`, ~0.03 ms/fr est).
- **Descriptor-table fill replacement (OFF by default: `VICTORY_FAST_TABLE_FILL=1`, `VICTORY_TABLE_FILL_STATS=1`):**
  - Files: `crates/victory-loader/src/{table_fill_fast.rs,table_fill_fast_tests.rs,table_fill.rs,lib.rs}`.
  - Runtime AVX2+BMI1 check with fallback to original. Both switches keep the exact existing stub when off.
  - CPU microbenchmarks (not live): 1 thread random 64-256 MiB heap `prefetcht0` pipelining was **1.42x-2.50x** faster (1.0 -> 1.7 ns warm 1 MiB; 22.9 -> 14.0 ns on 1 GiB cold 4 KiB pages, 1.64x). **Across 5 P-core threads** (`0,2,4,6,8`, 512 MiB scattered cold dest): orig 15.8-20.7 ns vs pipe 15.4-20.5 ns (**0.87x-1.03x**, DRAM-saturated).
  - Kept OFF because live `0x4d9efd0` takes far longer per descriptor than DRAM latency alone, so a live A/B must first read `VICTORY_TABLE_FILL_STATS=1` (`l1/l2/l3_avg`, `dirty_pct`, `null_def_pct`).
  - `table_fill_fast_tests.rs` proves exact equality (32 KiB dest, block state, dirty clears, callback sequence) over 300 randomized layouts per spec (`gfx` and `cctx`) including deliberate slot aliasing and null defaults.
  - **First live run crashed the title (w291, 36 s in, before the world): fixed.** The refresh functions take a fourth argument, `r9` = the
    slot's dirty word = the bytes to copy; the replacement called them with three, so the copy size was a leftover register (`r9=0x77f29b90`,
    write fault at `+0x4d9f442`). The tests used the same wrong signature on both sides. `both_match_the_titles_own_code` now runs the title's
    machine code as the reference (`VICTORY_TITLE_EXE=<game_scarlett_master.exe>`; without it the test skips) and fails on that mistake.
- **Ruled out (`0x4da9ec0` 18 KiB scan):** 97.1 ns scalar vs 68.3 ns AVX2 at 0% non-zero (1.42x), but **141.5 ns** at 5% non-zero (0.68x slower due to scalar re-scan). Only ~0.09 ms/fr est on crit path (0.03 ms/fr per thread) -> not patched.
- **Optional pre-park wait spin (OFF by default: `VICTORY_WAIT_SPIN=<iters>`):**
  - Files: `crates/victory-hle/src/linux/{w32_synch.rs,w32_synch/multi.rs}`.
  - Adds advisory `ready_hint: AtomicU32` kept synced under `state.lock()`; when `VICTORY_WAIT_SPIN > 0`, `wait_one` spins up to `<iters>` `spin_loop()` before re-locking and entering `condvar::wait_for`. Default `0` preserves exact park path; zero risk of lost wakeups.

## 3. Blocked, wake, affinity & job system (`w257-free`)
- HLE imports on `free crit`: **0.12 ms/frame** total (`__stdio_common_vsprintf` 0.05, `ReleaseSemaphore` 0.02 [8 calls, 3.06 us], `SetEvent` 0.02 [17 calls, 1.35 us], `WaitForSingleObject` 0.02 [24 calls, 0.67 us], `ReleaseMutex` 0.00).
- `wake`: **0.4 ms/frame** over 25.3 waker jumps/frame (~15.8 us/jump; scheduler/C-state dominated). Microbench one-way futex wake on i7-14700K: P0->P2 `spin=0`: 1,268 ns vs `spin=200`: **52 ns** (24.4x), P0->P1 (SMT): 1,505 ns, P0->E16: 1,762 ns.
- `blocked`: **3.46 ms/frame**, of which **1,056 ms / 933 frames = 1.13 ms/frame** are 9 `vm_mmap_pgoff` stalls >= 50 ms waiting on `mmap_lock` (`vram-promote` `do_mprotect_pkey`, `guest-19`/`guest-18` `vm_mmap_pgoff`, `tex-make-1`).
- `runnable`: **0.99 ms/frame** even though 14 active title threads total ~5.4 cores across 16 P-core logical CPUs (`VICTORY_GUEST_PIN=p` default; `smt0`/`off` exist). `SetThreadAffinityMask` is a no-op; `GetLogicalProcessorInformation` exposes all 28 host logical CPUs.
- Value spins: `8,879` runs (`48.2M` `Sleep(0)` calls, `8,704` matched to our writes). On `free crit`, `job +0x4fb0c27` is **0.16 ms/frame** over 374 calls (GPU completion / fence wait).
- **Not proved:** whether changing `VICTORY_GUEST_PIN` (`p` vs `smt0` vs `off`), more workers, or `VICTORY_WAIT_SPIN=200` cuts `runnable 0.99` or `wake 0.4` live.

## 4. Debug-only / console-only work
- `__stdio_common_vsprintf`: **0.05 ms/frame** (43 calls/frame, 1.16 us) from `+0x4e4cc9e` (`0x4e4cc20` `snprintf(buf, 0x100, fmt, ...)`), caller `0x359d945` formats marker strings (`"WET & DUST"`). Kept intact; not patched out.

## 5. What one game load should read next
1. Confirm `sse4a.patched > 0`, `sse4a.refused == 0`, and `0x2e7ff1` gone from job profile.
2. Run with `VICTORY_TABLE_FILL_STATS=1` to get `l1/l2/l3_avg`, `dirty_pct`, `null_def_pct` and explain why `0x4d9efd0` takes ~68% of title leaves.
3. A/B `VICTORY_FAST_TABLE_FILL=1` vs `=0` (and separately gate `table_fill::note` behind `free_hooks` in `victory-gpu` to measure the real free-title floor).
4. A/B `VICTORY_WAIT_SPIN=200` vs `=0` on `free crit` `wake` (0.4 ms/fr) and `ReleaseSemaphore`/`SetEvent`/`WaitForSingleObject` cost.
5. Check `mmap_lock` stall share (`1.13 ms/fr` in `w257-free`) separately from title code.

## w292 (2026-12-25): the fast table fill runs, its speed is not known

`VICTORY_FAST_TABLE_FILL=1 VICTORY_WAIT_SPIN=200` ran 120 s to the end: no Xid, right pictures at 90 and 95 s. Slots a call: 4.73 + 1.01 + 1.69 in
the three loops, 4.4 % dirty, 9.9 % null. **No speed can be read from it:** VRChat had started beside it (+28 % ms/frame against w290 at the same scene).

## w293 (2026-12-25, VRChat closed): no gain, the switches stay off

Same switches plus the lock-free shadow lookup of `325cb649`. Against w290 at the same scene +8.0 % ms/frame (quartiles +4.3 .. +18.8), i.e. no gain;
critical path 38.9 against 38.1 ms, the title's own running code 6.33 against 6.01 ms, `table_stamp` 6.4 in both, `wake` 0.8 -> under the listed rows.
4.0 GB of the game was in swap (w290: 3.6). Picture at 100 s right (the officer's badge is lit), no Xid. One load a side.
