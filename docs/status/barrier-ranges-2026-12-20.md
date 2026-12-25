# Range-based barrier elision (`VICTORY_BARRIER_RANGES`), 2026-12-20

CPU-proved only. Runtime switch, no warm. Default **off**: the ranges' completeness is unproven live.

Why: gate G22 (RTX 4090) says a pipeline barrier between dispatches costs **+2.4 us per dispatch** (it
drains the previous kernel); pipeline switches, rebinds, parameter changes and profiler marks cost ~0.
Live there are ~1,580 `vkCmdPipelineBarrier2` per world frame (the 56/frame of w141 is divided by all presents).

## 1. Where the barriers come from (w150 `0-plain`, 13,759 presents, ~598 world frames)

| source | count (run) | per world frame | decided by |
|---|---:|---:|---|
| title generic barrier (UAV barrier, `sync`, resource barrier, legacy `record_barriers`) | mixed->mixed 477,919 + graphics->mixed 42,617 + mixed->graphics 24,112 + compute->compute 32,327 + graphics->graphics 13,192 + compute->mixed 1,583 + transfer 1,918 ~= 594k | ~1,000 | `list.rs::record_memory_barrier`: one `Barrier::Memory{ALL_WRITES -> ALL_READS|ALL_WRITES}`; then `narrow_barriers` (by dirty stages), `PendingBarriers` / `Stream::barrier` (adjacent merge), `VICTORY_BARRIER_ELIDE` |
| clamp pre (indirect dispatch needs its record visible) | 15,968 full + 133,752 scoped | ~250 | `indirect_clamp` from `dirty`/`covered`; unaffected when a title barrier before it is dropped (the clamp adds its own) |
| clamp post (`compute -> graphics`) | 149,720 | ~250 | `clamp_post` |
| pass open/close layout barriers (image) | image entries 611k (to_general 251k, to_attachment 251k, same_layout 109k); image-only calls 182,660 | ~300 image entries | `open.close_barriers()`, `begin_target_barriers`; never touched here |
| a title barrier closing an open pass | 71,755 | ~120 | `Close::Barrier` |
| timestamp marks (`ALL_COMMANDS`, profiling only) | 1,678,477 | 0 in a plain run | `VICTORY_GPU_TIMESTAMPS` |
| drains (`ALL_COMMANDS`) | 26,566 | ~44 | copy / mesh scratch / accel / ptr page dir |

Merging consecutive barriers already exists (the pending set, the strictly adjacent coalesce,
`narrow_barriers` dropping a barrier when nothing ran since the last one). It is not reimplemented here. The
counters `barrier_title_{seen,ranges,elided,narrowed,recorded}` (new) show what became of each title
barrier command; `barrier_calls` and the `barrier why` lines are unchanged.

Reading of the pair counts: ~80% of the title barriers sit in windows that hold a draw, a copy or a pass
edge (mixed->mixed). Those windows are opaque to this planner, so the elidable share is the compute-only
windows: probably a minority. That is a reading, not a measurement: use `=census`.

## 2. The rule

Only generic `Barrier::Memory` commands are judged. Between two kept ones lies a window of items. An item is
a dispatch with a complete `Access` (reads, writes: sorted byte ranges), or opaque (a dispatch with no
`Access`, a draw, a copy, a pass edge, a scoped / image barrier; the unseen past before the stream and the unseen
future after it too). A barrier is dropped when the items since the last kept barrier (`before`) and the items up to
the next barrier command (`seg`) are all known and no RAW, WAR or WAW overlap exists. A dropped barrier's
`seg` joins `before`, so a chain of pairwise-disjoint dispatches cannot hide a hazard between its ends.
The first barrier of a stream and the last generic barrier always stay. `Verdict` has nine outcomes, each a
counter: `barrier_ranges_{drop_nothing_before,drop_disjoint,keep_empty,keep_last,keep_unknown_dispatch,keep_other_work,keep_raw,keep_war,keep_waw}`,
plus `_judged`, `_dropped`, `_dispatch_known`, `_dispatch_unknown`, `_streams`.

Code: `victory-vulkan/src/barrier_ranges.rs` (planner, 9 verdicts, counters), `stream.rs` (plan first,
composes with `VICTORY_BARRIER_ELIDE` through its `enabled` closure, skips dropped commands),
`victory-gpu/src/dispatch_access.rs` (the strict resolver) and `dispatch_hint.rs` (puts the result in
`DispatchHint.access`). Dropped barriers never reach `clamp.note_barriers`, so the clamp's pre-barrier still
decides from `dirty`/`covered`.

### What a dispatch needs to resolve (`dispatch_access.rs`)

* its program: every SRV/CBV/UAV from a root constant, a root descriptor, or a table at one of the first 16
  views; no resource heap, no `Other` resource, no unknown root kind;
* every root argument with views: live views only (a dead view record, a texture UAV, a placed buffer with no
  base, or a table `count_at` says is longer than 16 -> unresolved);
* an indirect dispatch's record `(args, 12)` goes into its reads.

Ranges are the title addresses of whole buffers (a root address: the rest of its import). A root descriptor is
a write when the program has a root UAV (the per-slot kinds in `root_kinds` are one global word), else a read.

### Assumptions (the reasons it is off)

1. A dispatch touches buffer memory only through its root arguments. A pointer loaded from memory and
   dereferenced is not seen (the limit `precise` has).
2. Two title addresses of the same pages (`xmem` aliases) are two ranges.
3. Texture SRVs are not tracked; texture UAV writes make the dispatch unknown.
4. Unstamped raw descriptors in a table (copied without a create call) are not seen.

## 3. Tests (CPU)

`cargo nextest run -p victory-vulkan barrier_ranges`: 17 tests. Cases for RAW/WAR/WAW kept, read-after-read and
adjacent ranges dropped, unknown dispatch kept, draw/copy/scoped in window kept, first/last kept, hints used by
the next dispatch only, chain transitivity. Two property tests generate random command streams (disjoint and
colliding ranges over a pool of 64-byte cells, unresolved dispatches, draws, scoped barriers, dangling hints)
and check with a brute-force oracle that **every conflicting pair separated by an original generic barrier is
still separated by a kept one** (the unseen past and future count as opaque items); drops are neither zero nor
all. A third test sets a deliberately broken planner (`BREAK_MERGE`: forgets a dropped segment) and requires the
oracle to fail. `victory-vulkan`: 927 passed. `victory-gpu`: 1483 passed, 2 failed, both unrelated
(`heap_sweep::...deferrable` SIGSEGV is known; `reads_under_contention_are_never_torn` is a timing test that passes alone 3 of 3).

## 4. Estimate (not measured)

`p3-hair/frame-dump.txt` has 3,776 dispatches, 4,184 draws and 114 passes in a frame but **no barriers and no
interleaving**, and `[VIEWS]` only for ~75 kernels: no offline count is possible. Bounds from the w150 counters:
~1,000 title barriers per world frame; ~20% of them (compute->compute 32k + compute->mixed 1.6k + a part of the
clamp-adjacent ones, ~60 per frame to a few hundred) lie in compute-only windows. At 2.4 us each:

* pessimistic (compute-only windows only, half of them disjoint): ~30-150 barriers/frame = **0.07-0.4 ms/frame**;
* optimistic (windows with draws also judged by the ranges, which this planner does not do): up to 1,000 =
  2.4 ms/frame.

Against ~77-91 ms GPU per frame this is under 0.5%. It also moves the 17-22 us/bind tail (the drains hide there)
by an unknown amount. Do not enable it by default before the census says how many barriers it drops.

## 5. GPU runner

The A/B (the census side changes nothing and counts what would be dropped; the third side drops; runtime switch, no warm, one load per side):

```sh
scripts/gpu ./target/release/victory-soak --ab-live 'plain,VICTORY_BARRIER_RANGES=census,VICTORY_BARRIER_RANGES=1' \
    --ab-skip-warm --window --for 90 --max-rss 20480 --out target/loop/br-ab \
    -- ./target/release/victory run <title.exe> --execute
```

Read: `barrier_ranges_{dropped,judged,keep_*}`, `dispatch_access.{resolved,bail_*,ns}` (CPU cost of resolving),
`barrier_title_*`, `barrier_calls` per world frame, `perf gpu` ms/frame and the top-40 deltas, the lit-world
pictures unchanged against plain (`compare` AE), no Xid and no timeline freeze. `dispatch_access.bail_*` says
which assumption loses the most dispatches; `keep_other_work` says how much is held back by draws.

## 6. Census on a live load (w273, 2026-12-25): a dead end

`VICTORY_BARRIER_RANGES=census`, one load without a warm: of 1,692,717 title barriers the planner may judge **33,527 (2 %)** and
would have dropped **0**. The rest are held back by work it does not judge, and most are already scoped or narrowed by the
ledger. Dispatches with known ranges 1.45M, unknown 4.2M (3.97M of them `bail_program`: bindless programs). Do not enable it and do
not measure it again; a barrier that costs time here has to be made cheaper, not dropped by address ranges.
