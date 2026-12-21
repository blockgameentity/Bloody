# Hair simulation 25x slower in w226 (2026-12-21): a per-load placement state, not the code

CPU only (no load, no warm). Read from `target/loop/w226-licm-auto` (slow) against `w225-window-keep`, `w224-scratch`, `w217-critpath-r3`,
`w216-critpath-r2` (`gpu-time-all-1-1.tsv`, `counters-1-1.json`, `run-1-1.log`, `report.txt`). Verdict: **proved** that the slowdown is
hair-only, bimodal per load, and independent of the translator; **suspected, not proved** that the hair buffers stay host imports (PCIe)
in a slow load. Which buffers and why needs one named-kernel census load (end of this file).

## Proved

1. **Only the `smh_sim_*` family moved** (`scripts/pipeline-ratio <A> <B>`, new). Of 1205 pipelines with >= 100 binds in both runs,
   993 are within x0.67..x1.5 of w225 (shadowmask 3.30 -> 3.07 ms/bind, lightAtlas, screen probes, TAA, all within 10 %). The 99 above x1.5 are
   one-tenth-millisecond pixel pipelines (`TL_PS_*`, bind counts a few hundred) and the hair kernels:

   | pipeline | ms/bind w225 | w226 | ratio | binds w226 |
   |---|---|---|---|---|
   | `0e213b68` smh_sim_0 SolvePerSpline | 0.023 | 3.693 | x159 | 134 |
   | `4411bf2b` smh_sim_3 WavePerSpline_32 | 0.029 | 1.465 | x51 | 1617 |
   | `aae719f5` smh_sim_0 CachePrevPosition | 0.018 | 0.644 | x37 | 2119 |
   | `e57b21ee` smh_sim_1 WavePerSpline_32 | 0.008 | 0.193 | x24 | 1931 |
   | `4105abc0` smh_sim_3 SolvePerVert | 0.149 | 3.320 | x22 | 1617 |
   | `3476ab18` smh_sim_1 SolvePerSpline | 0.115 | 1.647 | x14 | 131 |
   | `d79269d0` smh_sim_0 LodBlend | 0.012 | 0.142 | x12 | 524 |
   | `5e360aed` smh_sim_1 SolvePerVert | 0.022 | 0.219 | x10 | 1972 |

   Cost: ~12.5 ms of w226's 72.1 ms GPU/frame (report `score`: top GPU `4105abc0` 6.3 ms/frame) against ~0.4 ms/frame in w225.
   So it is not contention (a busy host or other process would move shadowmask, lightAtlas and the probes too) and not a global
   driver state.
2. **It is not the code.** SPIR-V of the three modules is byte-identical between the builds; the two commits between w225 and w226 are
   `VICTORY_LICM_VARS=auto`, which does not touch them.
3. **It is bimodal per load and older than this build.** `4105abc0` ms/bind over every run that has a `gpu-time-all` file:
   0.10-0.40 in w155-w225 (50+ runs; the 0.27-0.40 ones are a milder form of the same, e.g. w157, w203, w211), but **3.19 in w216** and **3.32 in w226**, 1.24 in w180 (98 binds), and the
   w122/w123 numbers of `hair-sim-gpu-cost.md` (3.3 / 4.1 / 2.1 / 0.9 / 0.7 ms/bind for the five kernels) are the same state:
   w226 reads 3.32 / 3.69 / 1.65 / 1.47 / 0.64. Mild versions exist inside A/Bs (w148 plain sides 0.289 / 0.271 against 0.127 / 0.314 / 0.127). So
   "fast hair" is the state a load usually reaches, "slow hair" is the state it can fail to leave.
4. **The slow state is the *start* state that fast loads leave.** In fast loads the first window of the family is also slow and then drops
   within one to two windows: w224 1.74 -> 0.21 -> 0.14, w220 1.75 -> 0.11, w221 2.07 -> 0.12 (ms/bind per 5 s window). In w216 and w226 it never
   drops (w226: 1.25, 2.13, 2.33, 3.58, 3.70, 4.89, 5.22, then 3.0-4.0 to the end, 110 s). A change that happens in the
   first seconds and either happens or does not is a promotion (tiles/shadow), not a code path.
5. **The work per dispatch is tiny, so the time is latency, not bandwidth.** The only frame dump with hair dispatches
   (`target/loop/h2-hair/views/f4895/frame-dump.txt`): `CachePrevPosition` 5x1x1 and 17x1x1 groups of 64 threads, `4105abc0` 176 / 81 / 52 / 40 / 23
   x1x1, `0e213b68` 33x1x1. A 33-console-instruction copy of 17 groups (~1,100 threads) taking 0.64 ms is ~1000 dependent
   round trips: ~1 us each is PCIe, 20-30 ns is VRAM. The same shape as `fa264909` (40 instructions, 4.1 ms host / 0.05-0.11 ms VRAM,
   `scratch.rs`). A kernel that small cannot be ALU- or loop-bound (`VICTORY_LOOP_LIMIT` counters: none in the run; the
   `loop calls` column of the `tax` rows is 0).
6. **The size of the work did not grow.** Bind counts per frame are similar (w225 1350 binds / 852 frames, w226 1617 / 1191 for `4105abc0`),
   and the slow value is the same 3.3 ms in w216, w226 and the w122 baseline, whatever character the scene held. A solver whose loop ran
   long on NaN data would give a different figure per load and a growth that does not stop at ~3-4 ms.

## What the counters say about placement (consistent, not conclusive)

* `placement rt` (census frames, per frame): w226 `not_promoted` host read 266.5 MB (w225 218.1), of which *in flight* (promotion started, not
  finished) **45.3 MB against 17.4**; w216 against w217: `placement.np.read.in_flight_bytes` 53.7 GB against 30.3 GB, `np.write.pending_bytes` 28.4 GB against
  9.8 GB. Both slow loads carry more not-yet-promoted bytes; the fast pair does not. The aggregate cannot say which views (the census sums
  every dispatch), and `vram_tiles.promoted/demoted_by.*`, `vram_shadow.banned/created` do **not** separate slow from fast:
  promoted 56,328 (w226) / 44,259 (w216) against 43,606 .. 55,597 in six fast loads; banned 5 / 9 against 2-9.
* The 1.5 MB shadow `0x734e651550+1536000` (EdgeWrite -> `went home ban=true`, 128 runs > the 64 cap) is **not** the discriminator, although it went home in w216 and
  w226: it did the same in w224 (fast), with the ban ending 5 s later and an `Overlap` refusal after it in both w224 and w226. What happens
  to it afterwards differs only in w216 (a second and third `went home`, ban 16 s). Do not chase it before the census names the hair views.
* Nothing in a plain log names the hair buffers: `placement-kernel|` lines exist only for the kernels in `VICTORY_PLACEMENT_KERNELS` (w226: `fa264909`),
  no `[VIEWS]` block of any run holds an `smh_sim_*` program (`hair-sim-gpu-cost.md` says the same for w45..w121). That is the gap.

## Suspected cause

The hair-sim buffers (36-byte-stride UAV, 336-byte-stride SRVs) are host imports in a slow load: either they never leave the tile pending queue, or a 64 KiB page
they share with CPU-written data (the title's per-frame hair constants) keeps them in `cooling`/`mixed`/`banned`, exactly the `fa264909` mechanism
(`scratch.rs`, `w140-shadow-bans`: the allocator addresses of the hair buffers differ per load, so whether a CPU-written neighbour shares their page is luck of the
layout; the family's slow first window and the all-or-nothing exit fit that). Every kernel of the family reads and writes the same
sim state, so all eight slow down together, the one-instruction-per-thread copy by the largest factor in ms and the longest loop kernel by the most in absolute time.

**Not proved.** No log of w226 names a hair buffer's address, class or blocking reason.

## Next load: exactly what to read

New (`placement_kernels.rs`, tests `a_name_entry_matches_the_shader_name_not_the_hash`): a `VICTORY_PLACEMENT_KERNELS` entry `name:<text>` matches a
substring of the shader name, so the whole family is one entry and no hashes are needed:

```sh
VICTORY_PLACEMENT_KERNELS=name:smh_sim,fa264909 VICTORY_PLACEMENT_FOLLOW_MAX=4194304 \
  scripts/gpu ... --window --out target/loop/wNNN-hair-census -- victory run <title.exe> --execute
rg 'placement-kernel\|[0-9a-f]+\|[0-9a-f]+\(smh_sim' target/loop/wNNN-hair-census/run-1-1.log
```

(`VICTORY_PLACEMENT_FOLLOW_MAX` also watches ranges that these kernels write, up to 4 MiB, in later non-named dispatches.)

Read, per hair view (`R`/`W`, address+length, `page_off`, class):
1. **Class over time** (`tile` / `pool` / `shadow` / `host.<why>`; a line is logged on every class change of a view). A slow load must show `host.*` for the
   views of `4105abc0`/`aae719f5` for its whole life; a fast one shows `host.not_promoted` (or `cooling`) at first, then `tile` within ~5-10 s.
2. **`reason=`**: `unpromoted_other` (waiting for the promoter, or a seam) / `cooling` / `mixed` (a CPU-written view of another program on the page) /
   `banned` / `indirect_args`. `page_mates=[...]` lists the other views of the same dispatch on the blocking page: a CPU-written constants view there is the
   hypothesis confirmed; none and `not_promoted` forever = a promoter queue or ordering problem (look at `vram_tiles.async.*`, `placement.np.read.pending_*`).
3. For a `mixed`/`cooling` page, `shadow-verdict|<addr>|...` and `a shadow went home` lines of the same address (a GPU-written hair range
   that the shadow policy sent home), and `vram_tiles::sync: CPU fault demoting` lines with that address.
4. The window series of the three kernels from `gpu-time-all-1-1.tsv` (`scripts/pipeline-ratio` for the A/B of two runs): the drop from ~2 to ~0.1 ms/bind
   marks the promotion; its timestamp should coincide with a `tile` line of the census.

If (2) shows `mixed`/`cooling` with a CPU-written page mate: the fix is the `fa264909` one, a scratch shadow for the hair ranges
(`VICTORY_SHADOW_SCRATCH_KERNELS=name:smh_sim`-style: `scratch.rs` takes hash prefixes today; extending it to `name:` is the same ten lines as the census filter), and
`VICTORY_VRAM_SHADOW_SMALL`/the shadow size window must cover the hair buffers' sizes (1.5 MB, 6 MB class). If it shows `unpromoted_other` with
`pending` forever: the promoter's ordering (hair views not proposed again after a first refusal) is the target.

## Changes

* `placement_kernels.rs`: `name:` entries for `VICTORY_PLACEMENT_KERNELS` (no cost while unset; hash prefixes unchanged).
* `scripts/pipeline-ratio`: ms/bind of every pipeline in two runs, sorted by ratio (this note's table).
