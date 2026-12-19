# What the title waits on while the GPU is idle (2026-12-19, CPU-proved only)

Inputs: `target/loop/w92-tiles-rw-cpuopt` (VRAM tiles, 203.4 ms/frame, GPU busy 126.4, idle 76.9) and
`target/loop/w88-plain-ts` (no tiles, 234.0 ms/frame, GPU busy 214.2, idle 24.1). Nothing here ran on the GPU.
Builds on `queue-slot-wait-pipelining-2026-12-19.md` (the async submit this extends).

## 1. The two runs side by side

| | w88 plain | w92 tiles RW |
|---|---|---|
| wall ms/frame | 234.0 | 203.4 |
| GPU busy | 214.2 | 126.4 |
| idle: title had not called yet | 4.4 | 58.8 |
| idle: our path (prep/hold, record+submit) | 17.6 | 15.4 |
| ring depth (clock join) | 3 | 3 |

The tiles run cut 88 ms of GPU time and bought 31 ms of wall time. The title's own cycle is about 200 ms whatever
the GPU does, so every GPU saving below that line shows up as idle, not as fps. **Until the title's side is
unhooked from the GPU, GPU-time work is worth about a third of what it measures.**

## 2. Which of our waits sit on the title's path

Ranked by what the data supports (w92, steady half unless said):

1. **The slot wait inside `ExecuteCommandLists`.** guest-20 stands 128 ms/frame in the call (slot wait 96.7,
   record+submit 20.6). The title gets control back only when the GPU is within `depth` (3) submissions of the end
   of the burst; `perf queue run-ahead`: the GPU has p50 4.5 ms of work queued at that moment, and the title's
   next call comes p50 33 / p90 175 ms later. So its 33+ ms CPU phase runs with the GPU idle.
2. **`Present` after an async submit would wait the same wait** (found here, not in w92 where the sync path hides
   it). `xqueue::Live::present` blocks until the queue's backlog is *issued*; with `VICTORY_SUBMIT_ASYNC=1` that
   backlog drains at the GPU's pace (slot waits), so the presenting thread would stand in the same wait one call
   later and the async submit would buy only the overlap inside the burst. `queue_present.rs` now rides the
   queue instead (section 4).
3. **The tile fault path** (`devmem-svc`): `t.timeline_wait.devmem-svc` 16,360 waits, 33.3 s over the run
   (~16-18 s in the steady half, ~85 ms/frame while the title's faulting thread is parked behind it). It waited for
   the whole GPU to drain. `2afba3f3` (`VICTORY_VRAM_TILES_WAIT_EXACT=1`, default) is *after* w92 and narrows it;
   w92 does not show its effect. Another agent's area; the A/B below reads it (`t.timeline_wait.devmem-svc`).
4. Not on the path (measured): fence waits (`fence.event_*` 0, 866 `GetCompletedValue` polls in 89 s, so the
   title does not throttle on CPU-visible fences), `Present`'s blit (`wait_for_fences` is for the previous blit),
   holds (a held list is released at its writer's *issue*, `cpu_reached`, not at GPU completion), stamping on the
   job threads (guest-23..27: ~18 % core each, stamp 1.6 s + table_stamp 5 s of ~28 s active, no thread above 20 %:
   the title's threads are waiting for something, not computing).

## 3. Is the title locked to the GPU?

New `perf queue    title lock` line (`victory-harness/src/queue_timeline/lock.rs`, unit-tested on synthetic
locked / free titles): for each title-late gap, the spread (robust sd = IQR/1.349) of `next call - GPU end of
submission k-1-j` for `j = 0..23`, against the spread after the title's own last return. A title that waits for
the GPU to finish something resumes a constant time after one submission's end, and the spread collapses at that `j`.

w92: over 243 gaps the next call came **27.1 ms (sd 20.2) after the GPU ran dry** (the best anchor was `j=0`, no
tighter than that) against sd 23.3 after its own last return (mean think 33.1). **No anchor is tight: not locked
to the GPU completion of any of the last 24 submissions.** (w88 has 22 gaps, too few to say.) That is what lets a
deeper queue overlap the title's CPU phase with the GPU; it does not exclude a wait on something we signal that is
not a submission's end (a label or fence told after the GPU, a fault drain); the sd of 20 ms for every anchor says
its CPU phase itself is noisy. If the same line on the async side reads LOCKED, the title waits for the GPU and the
lever is whatever it waits for.

## 4. Change: `VICTORY_SUBMIT_ASYNC_PRESENT` (default on with `VICTORY_SUBMIT_ASYNC=1`; `=0` = the present waits)

`queue_present.rs`: with the async submit a title `Present` keeps its own bookkeeping at the call (frame count,
frame clock, timeline `P` stamp, `isolator`, `skin_alloc`) and queues the rest (`sync_present_compute`, frame
dump, settled, framecap, screenshot, the window blit) with `xq.run_after(queue, ..)`, which the release worker runs
in queue order after the frame's last submission is issued. The shown image's layout is therefore the one planned at
issue (it would have been read at the call before, ahead of the backlog), and the title's call returns at once.
A vsynced present now paces the release worker; the title is held back by the admission caps instead
(`VICTORY_SUBMIT_ASYNC_MAX_SUBS` 64 = ~2.3 frames of 28 submissions, `_MAX_SLICES` 16384).
Without the async submit nothing changes (`async_present_on()` needs `async_on()`).

Tests: `model::async_issue::tests::a_present_callback_runs_behind_the_frame_and_does_not_wait_for_itself` (the
callback runs after both of the frame's submissions are issued and before the next frame's first one; the queue is
not busy inside it, so the lane sync it calls cannot wait for itself), `a_present_on_an_idle_queue_runs_at_the_call`;
the existing sim tests cover callbacks under holds and a lagging worker. `queue_timeline::lock` tests.
`nextest -p victory-gpu -p victory-harness` queue_timeline, xqueue, async_issue: green.

## 5. A/B for the GPU runner (no translator change: no re-warm)

Same env as w92 (`VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1 VICTORY_GPU_TIMESTAMPS=1
VICTORY_PIPELINE_STORE=binary VICTORY_RAYTRACING=off VICTORY_BG_PRECOMPILE=0 VICTORY_HOST_MAX_WAVE=32
VICTORY_HOST_WAVE=32 VICTORY_STORE_PREFETCH_MAX_PSS_MIB=7680`, seed data `~/.cache/victory/data`), windowed,
`--for 90 --max-rss 20480`, plain loads (no `--dump-at`, no `--frame-dump`: they turn the async submit off):

```
scripts/gpu ./target/release/victory-soak --window --seed-data ~/.cache/victory/data --max-rss 20480 --for 90 \
  --ab-live 'plain,VICTORY_SUBMIT_ASYNC=1,VICTORY_SUBMIT_ASYNC=1;VICTORY_SUBMIT_ASYNC_PRESENT=0,VICTORY_SUBMIT_ASYNC=1;VICTORY_SUBMIT_ASYNC_MAX_SLICES=32768;VICTORY_SUBMIT_ASYNC_MAX_SUBS=96' \
  --ab-skip-warm --out target/loop/q1 -- ./target/release/victory run /home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/game_scarlett_master.exe --execute
```

Read per side (`perf queue` lines, `counters-*.json`, `gpu-stats`):

| side | what to expect |
|---|---|
| plain | w92 again: `submit` 128 ms/frame, slot_wait 96 on guest-20, title-late idle ~59, 4.7 fps |
| `SUBMIT_ASYNC=1` | `submit` stage on guest-20 < 15 ms/frame (slot wait moves to `xqueue-release`); `xqueue.async_submits` ~28/frame; `async_admit_blocks` small, `async_admit_timeouts` 0; `xqueue.present_waits` ~0; title-late idle < 25 ms/frame; frame 203 -> 150-175 ms (replay K=8 189, K=16 175, K=inf 129 is the floor); GPU busy ~126 |
| `..._PRESENT=0` | `submit` small but `xqueue.present_waits` ~1/frame at ~100 ms, frame ~ plain: shows the present was the second choke |
| MAX_SLICES 32768, MAX_SUBS 96 | only if side 2 shows `async_admit_blocks` high with `async_max_unissued_slices` at the cap (16384 is under one frame of slices at the 10k-slice submission); needs `slice_overwrites_inflight` 0, `slice_waits` 0 |

Must hold on every side: `slice_overwrites_inflight` 0, no Xid, same picture (`lit-world` line, `--golden` if available),
`guest_wait`/`devmem-svc` `timeline_wait` not up. The new `title lock` line on the async sides: LOCKED means the
title waits for the GPU through something we signal; then run `--profile-threads title-main,guest-19,guest-20
--profile-hz 199` on the async side to see the title's RVA while it waits.
