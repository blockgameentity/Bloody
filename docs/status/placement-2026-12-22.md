# Buffer placement: what is behind `banned` and `cooling` (read from w232, CPU-only)

No GPU run. Source: `target/loop/w232-pcf-quarantine` (`report.txt`, `counters-1-1.json`, `gpu-time-all-1-1.tsv`, `placement-kernel|`
lines of `run-1-1.log`; the run named only `fa264909,eed314ce,fbbc5d5f,b5cb7235,90ca9ea3,7de70a3e,151fe94a,name:smh_sim`, so most
readers are not named).

## The MB figures are weaker than "upper bound"

The census counted every compute dispatch, **including those a policy drops** (ray tracing off: the GPU never runs them).
Three of the four big `banned` readers below are `bvh_skinning` kernels that w232 dropped (`taint: ... skipped by policy`,
`bvh_audit.consumed 0`; 1.10M policy drops in the run). How much of `banned` 293 MB and `cooling` 292 MB a frame is theirs is
**not known**: the census did not split it. It does now.

## Named ranges

| range (bytes) | class | readers that run | readers w232 dropped | pages blocking |
|---|---|---|---|---|
| `0x7343e59c00`+2 MiB, `0x7344059c00`+2 MiB | banned | `fa264909` (light clusters) | `b5cb7235`, `fbbc5d5f`, `90ca9ea3` (bvh skinning) | first granule = the view's head page (shared, starts at `+0x9c00`) |
| `0x734ec89800`+24 KiB, `0x734ec8f880`+560 | banned | `fa264909`, `7de70a3e` | the three skinning kernels | `0x734ec80000` |
| `0x73aff1c000`+6.8 KiB, `0x734672b310`+8 KiB | banned | `151fe94a`, `7de70a3e` | | |
| `0x7355e1c580`+2.8 MiB (hair) | mostly `shadow`, `cooling` in some samples | `smh_sim_*` | | head page `0x7355e10000` |
| `0x73760bdf00`+6 MiB, `0x734e06d210`+5.9 MiB (writes), `0x737d9f4e00`+169 KiB | cooling | named kernels | | head page |

**Why banned:** a page is host-banned for good by a CPU fault within 8 frames of its tile's making (`hot.quarantine.fast_banned`
861 pages = 54 MiB), a fourth fault strike, or a texture source. **Why cooling:** a fault strike (30/60/120 frames), or the
collateral of a mixed view, now lengthened by the quarantine (607 views, 28,685 page additions, first hold 600 frames = 44 s at
13.5 fps). **CPU touches:** 5.1k fault demotions in the run (`guest_write_open` 4243, `_write_trapped` 340, `_read_trapped` 497);
top writers are title `+0x4da6341` (1226), `+0x5537db7` (341), `+0x4da63f8` (275). Faults are not booked per range, so the
touch rate of each range above is not known. `first_blocking_page` only ever showed the *first* page; whether the rest of a view
is blocked too was not logged (it is now: `granules= tiles= banned= cooling=`).

**GPU cost.** Small for the named readers: steady state (windows 12-22) `fa264909` ~0.14 ms/frame, `151fe94a` ~0.13, `7de70a3e`
0.37, the whole `smh_sim` family ~0.35, all of it including their work, not just PCIe. The dropped kernels cost 0. `cooling`
128 -> 292 MB (w227 -> w232) left GPU ms/frame at 59.5. **No GPU gain is claimed for any placement change from this data.**

## Changed

| switch | default | what |
|---|---|---|
| `VICTORY_PLACEMENT_SKIPPED` | on, `=0` old | views of policy-dropped compute dispatches go to `placement.skipped.{read,write}.*` and a report line of their own, not into the PCIe totals. Telemetry only. Pending compiles stay in the totals (the submission may run them) |
| (same) | | `placement-kernel\|` lines end with `granules=N tiles=N banned=N cooling=N` and `\|skipped` |
| `VICTORY_MIXED_QUARANTINE_REPEAT_ONLY` | **off**, `=1` | a view's first `keep_whole` fallback is remembered, not held; pages are held from the second. Placement policy only: a quarantine only ever keeps a page on the host, so no data can go stale either way |

Why repeat-only is off: 149 of w232's 607 fallbacks repeated a view, so holding only repeats frees most held pages, but each
returning view then pays one more synchronous demotion (~5.6 ms on a job thread: at most ~150 more, ~0.8 s a run), and the
read bytes it takes off the PCIe showed no GPU time. Critical path first. The 1024-slot view table is direct-mapped: with ~600
views some repeats are forgotten and never held under this switch.

Not done, deliberately: dropped dispatches still feed the shadow candidates, the writer ledger and the written-range notes
(`taint/notes.rs`). Skipping them would be a coherence change that needs proof a policy-bound dispatch can never be recorded
(the BVH audit can lift that policy mid-run).

## Held twice (w232 footprint)

| what | VRAM | also in host memfd |
|---|---|---|
| textures made from title memory | 5.89 GiB | yes |
| VRAM tiles (`slab_tiles_in_use` 30,563; slabs 1.88 GiB) | ~1.87 GiB | yes: `punched_bytes 0` (`VICTORY_VRAM_TILES_PUNCH` off) |
| VRAM shadows (103 live) | 0.54 GiB | yes, by design (home copy) |
| GPU-written images | 3.60 GiB | no |

About 8.3 of 9.5 GiB VRAM has a host copy inside the 7.16 GiB title memfd (upper bound: some texture source pages may already
be released). Punching tiles is the smallest step (<= 1.9 GiB host); textures are the large one and belong to the texture area.

## For the GPU runner (one plain-flags load each, no warm)

1. Attribution: w232 flags with `VICTORY_PLACEMENT_KERNELS=name:cs_` (every compute program). Read
   `placement rt  dispatches dropped by policy ...` (how much of banned + cooling was phantom), and in the log
   `rg 'placement-kernel\|.*host\.(banned|cooling)' | rg -v '\|skipped'`: `granules` against `banned`/`cooling` says whether a
   view is blocked by one edge page (then a seam protocol, `VICTORY_VRAM_TILES_SEAM_WT`, is the cut) or all of it.
2. `--ab-live 'plain,VICTORY_MIXED_QUARANTINE_REPEAT_ONLY=1'`: read `keep_whole.fallback_demote` / `_us`, `perf crit` stalls,
   `placement rt host read ... cooling`, GPU ms/frame.

## Next cut

If run 1 leaves large `banned` reads by running kernels: serve a view whose only blocked page is its shared head page
(`SEAM_WT`, built 2026-12-19, never passed a live A/B). If it does not: placement is not where the 45 ms of GPU time are, and
this area should stop until the tax work moves them.
