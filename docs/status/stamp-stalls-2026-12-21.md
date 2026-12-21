# Long stalls of w229 (`target/loop/w229-edge-ban`), 2026-12-21

Input: `report.txt` stall table (86 stretches >= 50 ms = 9219 ms of 53967 ms, 17.1 %), `critpath-1-1.bin`, `run-1-1.log`,
`counters-1-1.json`, `mmap-census-1-1.txt`, `profile-guest-{19,23,24,25}.folded`. CPU-only analysis (`victory-soak --critpath`,
`--events`). Evidence level in brackets: **proved** = read from the trace/counters, **suspected** = consistent, not isolated.

## #1 `job hooks table_stamp in __futex_wait` (8x, worst frame 27305, 1164 ms)

- [proved] It is two `table_stamp` bursts of guest-19 (269.7 ms at 04:59:25.58, then 840.9 ms at 25.903). Inside them there are no
  nested exact spans: the time is in uninstrumented code. Counters agree (`vram_tiles.reg.keep_whole.op_max_us` 840494,
  `t.table_stamp.guest-19.max_us` 840911). guest-23..27 wait ~1266 ms on guest-19 (waker = guest-19).
- [proved] The 840 ms burst is inside a heap publish (`resource heap's descriptors stamped n=27921 ... us=843698`) right after a 194 MB
  import of the heap range (`t.import_vulkan.heap-publish max` 192 ms).
- [proved] What the job threads are in: the profiles of guest-23/24/25 show `stamp_device_address -> import_span_impl ->
  demote_overlapping_held -> demote_mixed_range -> lock -> futex` (56-59 samples each). That is `keep_whole`'s final fallback: a mixed
  view (tiles in VRAM and host in one view) demotes its tiles synchronously. 621 such calls, 34,731 tiles, **9.83 s**
  (`keep_whole.fallback_demote_us`): `demote_ready_us` 1.19 s, `demote_gate_us` 3.22 s, `demote_gpu_us` 1.0 s, `demote_readback_us` 3.66 s.
- [proved] The tile registry `REG` is a convoy during the stall: heap-scan threads show 8-34 ms `lock.reg.keep_whole` waits, guest-18
  `lock.reg.remap`, tex-make `lock.reg.demote/exclude`. Totals over the 54 s: held ~18 s (promoter 9.1, fault 3.1, demote 2.6, remap
  1.7, finish 1.0, keep_whole 0.8), wait ~43 s. No single hold is long (max 92 ms): it is a queue, not one holder.
- [suspected] Which piece dominated the 840 ms is not separable from the trace (gate waits, the GPU wait and the readback are not
  `wait.*` spans). The first 270 ms burst's `park_timeout` futex is probably an `import_dedup` join or a readback `recv_timeout`; unproven.
- [suspected] `REG` is held across `unprotect` (an `mprotect`, which waits on the kernel `mmap_lock`, see #3), so every REG user queues
  behind the kernel convoy.

## #2 / #4 / #5 / #7 `submit execute`, `list_record.dispatch|execute_indirect|set_pipeline` in `__futex_wait`

- [suspected, medium] One lock: `heap_stamp::URGENT_FLUSH` (a plain parking_lot mutex). Every `roots::flush_inner` (every draw/dispatch/
  set_pipeline hook) calls `flush_urgent`, and so does each submit (`exec_phase.pre_urgent`: 90,070 calls, 1.78 s, max 210.9 ms). One thread
  restamps the queued retired heap slots (`restamp_buffer_slot`, which itself goes through `keep_whole`/REG) while all others park.
  The park is a parking_lot futex (`0x80 val=1`) in the log lines.
- Not changed: a bounded or `try_lock` fallback would let a draw read a stale retired descriptor, i.e. a GPU fault risk.
- Ruled out as these stalls' cause: pending-batch waits (`placed_cache.pending` 585 with `pending.job_fallbacks` 585, `dur.pending_wait` max
  4.4 ms), tex-prep claims (63 waits, 111 ms, 1 expired), `lock.heap_roots` (max 70 ms), the vram_shadow readback (`longest_wait_ms` 175),
  the stamp defer pool (off).

## #3 / #10 `job title blocked in vm_mmap_pgoff / unlink_file_vma_batch_final after lock.reg.remap`

- [proved at kernel level] mmap-census episode 121 (04:59:25.40-26.68) covers the whole stall. Writers queue in `vm_mmap_pgoff` / `mprotect` /
  `munmap` (guest-18 `xmem.map`, vram-shadow / vram-promote / dstorage `tile.map`, tex-make `tile.mprotect`). Readers wait in
  `mmap_read_lock_killable` (dstorage pread). The holders are page-fault threads (guest-1/2/4/6/8/12, store-prefetch) in
  `D:softleaf_entry_wait_on_locked` (waiting for a page migration), plus `xmem.zero`. The cgroup had 2.6-4.4 GiB headroom, PSI full 3.6 s.
  So the kernel's `mmap_lock` is held by threads sleeping on migration entries under memory pressure; nothing of ours holds it
  across user code. #3/#10 are the same event as #1 seen from the other side (REG held while `mmap`/`mprotect` queues).

## The change: `VICTORY_DEMOTE_READY_BATCH` (default on, `=0` = old)

`demote_group` (the batched demotion behind `keep_whole`'s fallback) looked each tile up with its own `REG` scope (`ready_tile`), only to
clone an `Arc`. With 34.7k demoted tiles that is up to 34.7k queued acquisitions in the convoy above (a keep_whole wait averaged 175 us,
max 91 ms; 18,348 waits, 3.2 s). Now a group of up to `GATED` (128) keys is looked up in **one** `REG` scope (`ready_tiles` / `ready_many`).
A tile that is still pending is waited for outside the lock and looked up again alone, exactly as `ready_tile` did, so the set of tiles,
the order of gates (key order) and everything after the lookup are unchanged. No picture behaviour changes: no stand-in, no skipped
demotion, no new fallback. Not changed: `unprotect`/`demote_tile` still run under `REG` (moving them out lets the promoter re-promote the
page before the unprotect and the unprotect would then clear a live tile's protection).

Expected: `vram_tiles.reg.keep_whole|demote.scopes` and `waits` down by up to ~100x for the lookup part; whether the 840 ms bursts shrink
is **not proven**: the gate, GPU wait and readback pieces (7 s of the 9.8 s) are untouched.

Tests (`phys::vram_tiles::demote::ready_tests`, plus the 347 `phys::` tests): one lookup answers all ready/gone keys with no second look;
a pending tile is looked up again alone and a vanished key is `None`; one answer per key, in order.

## Read in the next load

- `vram_tiles.keep_whole.demote_ready_locks` (REG scopes of the lookups) vs `demote_ready_batched` (keys one scope answered); with
  `=0` they are equal to the tile count. `demote_ready_us`, `fallback_demote_us`, `reg.keep_whole.wait_us`, `reg.demote.waits`.
- `perf crit` stalls: `table_stamp in __futex_wait` count and the worst frame.
- Next candidates, not done: `wait.*` critspans around the tile gate, `ready.wait`, `wait_for_tiles` and `URGENT_FLUSH` to name the
  remaining 7 s; a per-range guard so `unprotect` can leave `REG`; splitting `demote_group`'s gate hold across smaller groups.

## Synchronous demotion on the job thread: options evaluated, `VICTORY_DEMOTE_REG_MERGE` (2026-12-21, CPU-proved only)

Read from w229's `counters-1-1.json`, `run-1-1.log`, `profile-guest-{19,23,24,25}.folded`; nothing here is a measurement of the change.

### What the 621 fallbacks are

- [proved] 24 of 24 logged `keep_whole cooling mixed view` lines say `why="cooling"` and, in the ones checked, `first_gap` is the **last 64 KiB page of the view**
  (`0x7345d86000 + 307200` ends inside page `0x7345dd0000`; likewise `0x7345d3b000`/`0x7345d80000`, `0x7345cf0000`/`0x7345d30000`): the packed tail
  of a view shares its page with the next allocation, which the CPU writes. This is the seam case of `vram_tiles_seam.rs` / `vram_tiles_hostbind.rs`
  (both off by default: `SEAM_WT` stalled in w103, hostbind failed on this driver, G15).
- [proved] 527 of 621 (85 %) had a known cause (`mixed_held`), 94 had none (`Other`). The counters do not split `Until` from `Permanent`; they do now (below).
- [proved] Of the run's 21.5k demotions 16.6k (77 %) are collateral of a mixed view (`demoted_by.mixed` 9,933 + `mixed_hold` 6,678), 4.4k CPU faults. The tiles were
  promoted (48.2k promoted, 12k batches, `upload_wall` 12.2 s) and then taken back: that is the waste, not only the demotion.
- [proved] Where the 9.83 s goes: `demote_gate_us` 3.22, `demote_readback_us` 3.66, `demote_ready_us` 1.19, `demote_gpu_us` 1.0, cause 0.18, rest 0.6. The profiles
  of guest-23/24/25 put most samples in `demote_mixed_range -> lock -> syscall` (a `REG` or gate futex, frames are scan-derived): `reg.demote` waited
  **2,441 times for 6.6 s** (mean 2.7 ms, max 91 ms) and the promoter held `REG` **9.07 s in 38.6k scopes** (411 holds over 5 ms, max 92 ms; its `protect` phase is 7.2 s wall
  against 0.66 s CPU: `mprotect` under `REG` waits on the kernel `mmap_lock`). About a third of the demoted tiles needed a readback (`readback_tiles` 11.3k of all sources).
- [not separable] Which of the 621 are repeats of one view: only 24 were logged (1 repeat: `0x7340dd0000` len 460800, 10.3k frames apart). Counted from the next load on.

### The three options, with what each would have removed

- **(a) stamp with what is valid now, demote in the background.** Correct only for tiles that are read-only copies of host memory (`!must_readback`: not
  `gpu_writable`, not `prot_none`, no GPU-writable alias): their bytes equal the host's, so a host import over them is always right. Not for the others, whose newest
  bytes are only in VRAM (readback tiles; about a third of the demoted ones, 3.66 + 1.0 s of the 9.83 s). It also needs the stamp to pick the host import over a tile that
  still owns the page: `resource::device_room`/`room::contiguous` give tiles priority, and the existing escape (`device_room_for`) is keyed on the global
  `written::allowed()`, which is **on** in this run. `gpu_writable` is also not a stable property (`vram_tiles_evict.rs` re-reads the aliases and sets it late; `must_readback`
  re-checks `is_gpu_writable` per demotion), so "clean at stamp time" is not an invariant I can prove on the CPU. A wrong answer is a stale view, and a missing
  device-address rule is a GPU fault. **Not implemented.**
- **(b) remember mixed views and stop promoting their pages.** The collateral is real (77 % of demotions), but the existing machinery for it is `vram_tiles_hot_quarantine.rs`,
  which only runs with `VICTORY_VRAM_PROMOTE_HOT=1` (w229: `hot.on=0`, `quarantine.*` all 0; the fast ban, 930 pages, runs alone). A per-view memory would remove
  only *repeats*, and the one repeat visible in the log is 10.3k frames (~12 s) apart, far beyond the 240-frame permanent hold; the first-time views, the bulk of a heap
  publish after a 194 MB import, are not touched. Without the repeat count (now counted) its effect is not quantifiable. **Not implemented.** Enabling the quarantine
  without HOT (a switch for the plain promoter) is the likelier lever for the 77 % but changes residency; it needs a live A/B, not CPU proof.
- **(c) promote the whole view instead.** `make_whole` already does this first (`ensure_span`), and the 621 are exactly the views where it **failed** (cooling/banned page, 117 of
  738 slow calls succeeded: `gap_promoted`). A banned seam page cannot be promoted. Nothing to remove.

### What is changed instead: fewer `REG` scopes per demotion (`VICTORY_DEMOTE_REG_MERGE`, default on, `=0` = the old shape)

The queueing, not the work, is what the job thread pays: one demotion took `REG` **four** times (`demote_mixed_range`'s key lookup, `ready_tiles`, the validation scope, the demoting scope),
each a new place in a queue behind the promoter. Two merges, same tiles, same gate order (key order), same policy, same readbacks (`vram_tiles_demote_reg.rs`):

1. the key lookup in `demote_mixed_range` also clones the tiles; `ready_tiles` answers from that hint (pending tiles are still waited for and looked up again alone; a tile replaced or
   removed since is rejected by the validation scope's `Arc::ptr_eq`/`dead` test, as a tile that vanished between lookup and gates always was);
2. when no tile of the group needs the GPU's bytes the validation guard is kept for the demoting scope (nothing but allocations ran between them). With a readback the guard is released for
   the GPU wait and the copy, as before.

Expected effect: 4 -> 2 scopes for a group without readback (about two thirds of the tiles), 4 -> 3 with one. With `reg.demote` at 2.7 ms mean wait, that is up to ~half of the 6.6 s
`reg.demote` queueing on the job thread's side; the promoter's 9 s of holds, the gate waits (3.2 s) and the readbacks (3.7 s) are untouched. An estimate, not a measurement.

New `wait.*` crit spans (a span exists only for a real wait; `victory-soak --critpath` names them): `wait.tile_gate` (a demotion waiting for another thread's hold of a tile gate),
`wait.tile_ready` (`ensure_span`'s pending tile, a demotion's pending tile, the async batch's settle), `wait.tile_gpu` (`wait_for_tiles`), `wait.tile_readback`.

Tests: `phys::vram_tiles::demote::reg_merge::tests` (the hint answers its keys and names the missing ones, same `Arc`, sorted/deduped; empty and full hint; the guard is kept only without a
readback and only with the switch on), `whole::tests` (repeat counting), and the 347 existing `phys::` tests (351 pass). The guard merge itself is a control-flow change in `demote_group` that no
test drives (it needs a device for `demote_tile`); it is the part to check first in a load: `demote_reg_merged` must be > 0 and `demote_reg_scopes` per fallback down.

### Read in the next load

- `vram_tiles.keep_whole.demote_reg_scopes` per `fallback_demote` (old shape ~4+, new ~2-3), `demote_reg_merged`, `demote_hinted`, `demote_tiles_readback` vs `demote_tiles_clean`
  (the share (a) could have covered), `reg.demote.wait_us`/`waits`, `fallback_demote_us` (9.83 s in w229).
- `fallback_cause_until|permanent|other` and `fallback_repeat_views`: how much of (b) a per-view hold could take (repeats / fallback_demote).
- `perf crit`: `wait.tile_gate`, `wait.tile_ready`, `wait.tile_gpu`, `wait.tile_readback` next to `lock.reg.demote` on the `table_stamp` stalls.
- Not done, and the likelier big lever: the promoter's `protect` under `REG` (7.2 s wall, 0.66 s CPU) and promoting tiles that are collateral later (quarantine without HOT).

## Mixed-view quarantine: `VICTORY_MIXED_QUARANTINE` (2026-12-21, CPU-proved only; runtime switch, no warm)

Read from w231 (`target/loop/w231-reg-merge/counters-1-1.json`, `run-1-1.log`): `keep_whole.fallback_demote` 707 (5.97 s, 20,888 tiles, mean 8.4 ms and 29.5 tiles per fallback),
`fallback_repeat_views` 261 (the 4096-slot hash table undercounts a little), `fallback_cause_{until,permanent,other}` 427 / 158 / 122, `demoted_by.{mixed,mixed_hold}` 11,161 + 5,868 of 22,561 demotions,
`promoted` 51,140, `hot.quarantine.*` all 0 (the existing quarantine needs `VICTORY_VRAM_PROMOTE_HOT=1`). The first-gap of the logged fallbacks is the seam page of the view or its first cooling page.

### Why a view is demoted again

The fallback already cools the view's tiles, but only until the **cause's** cooldown ends (the seam page's 30/60/120 frames) or 240 frames for a banned page
(`cause::hold_until`). Then the promoter promotes the whole view again (an upload per tile), the CPU writes the seam page again, the view is mixed again, and the next stamp demotes every
tile (gate wait, GPU wait, readback) on the job thread. After the fourth CPU fault the seam page is banned for good: every 240 frames the same view cycles promote -> demote.

### The rule (`vram_tiles_mixedq.rs`, `victory-devmem` `vram_tiles_quarantine.rs`)

- The fallback demotion of a view `V` quarantines **all** of `V`'s pages until `now + hold`: `hold = base << min(repeats, 4)` (`base` 600 frames), at least twice the gap since `V`'s last
  fallback (a view that relapses every `g` frames is held through the next relapse), at most `max` (19,200) before a 64-frame grid, and never shorter than the cause's own hold.
- Tiles of `V` are demoted with `MixedHold(until)` (no strike, as the cause hold already did); the pages that are not tiles get the same cooldown through `hold_pages`. They all end together:
  a cause page that cooled shorter than the rest would be promoted alone and make `V` mixed again. Every promotion path already refuses a cooling page, so no promoter path was touched except
  to count (`mixedq::cooling` replaces `is_host_or_cooling` at the three sites in `vram_tiles_batch.rs`).
- The registry is told inside the demotion's **first** `REG` scope (`demote_mixed_range`'s key lookup): no extra `REG` wait on the job thread (an extra scope would cost the 2.7 ms mean `reg.demote` wait the
  `VICTORY_DEMOTE_REG_MERGE` change was removing).
- The view table is direct-mapped by `(start, len)` hash, 1,024 slots (24 KiB); the registry book holds at most 32,768 pages (`VICTORY_MIXED_QUARANTINE_PAGES`; a page over the cap is not held: the old
  behaviour), swept by the promoter's tick as holds end (`mixedq::expire`, before `has_expired_cooldown`, which bumps the skip epoch). Views over the cap are not quarantined (`too_large`).
- Not changed: what the GPU reads (a quarantined page is a host page: exactly what the demotion made it), the memfd (nothing is kept twice, nothing freed), the title's live pools, views that were never
  demoted by the fallback (their pages are never recorded: tested). `VICTORY_MIXED_QUARANTINE=0` = old; `_FRAMES`, `_MAX_FRAMES`, `_PAGES` tune it. Frames are the title's frame counter: 18k frames in the
  first 42 s of w231 (430/s) but ~13/s in the world, so 600 frames is ~1.4 s while loading and ~45 s in the world.

### What it would have prevented in w231 (from counters, not a replay: only 24 fallbacks are logged)

- Upper bound, all 261 repeats avoided: 261 x 8.4 ms = **~2.2 s** of the 5.97 s and ~7.7k of 20.9k fallback-demoted tiles; those tiles were also promoted before (an upload each), ~15 % of the 51k promotions.
- The second fallback of a view is **not** prevented unless its gap is under `base` (nothing can relapse inside a hold): the rule removes the third and later fallbacks of a view, and a first fallback's
  longer hold. How many of the 261 are second fallbacks is not in the counters (they count repeats, not views). Counted from the next load: `fallback_repeat_views` and `quarantine.relapse_{active,expired}`.
- Model (`vram_tiles_mixedq_tests.rs::model`, run with `--no-capture`): a view of 8 pages whose seam page the CPU writes every `P` frames through the real registry (fault cooldown 30 frames x 3 strikes, then a ban), promoter pass every frame,
  the fallback as `make_whole` does it, a never-mixed view beside it. Fallbacks off -> on (60k frames): P=100 251 -> 7, 300 249 -> 7, 900 239 -> 6, 3000 204 -> 5, 10,300 82 -> 3; promotions
  1,769 -> 61 (P=100), 586 -> 32 (P=10,300); pages the promoter would have taken and the quarantine refused (`withheld`) 24-52. That is the banned-seam worst case (the 158 `permanent` fallbacks and what follows them);
  the 427 `until` fallbacks end when their cause ends, and the model says nothing about the real mix. The never-mixed view is promoted once (8 of 8 pages, 0 quarantined, 0 withheld).
- Risk, not measured: a view mixed once is hosted for up to `base` frames instead of its cause's 30-240; the pages are read over PCIe in that time (the same reads as right after the demotion). If a load shows
  `not_promoted`/`cooling` MB per frame rising with no drop in `fallback_demote`, lower `VICTORY_MIXED_QUARANTINE_FRAMES`.

Tests: `victory-devmem` `vram_tiles::quarantine::tests` (5: pages cool until the end and a tile is recorded only; seam/banned left out and the cap; withheld once per episode and only after the ordinary hold; extend never
shortens; sweep and re-admission) and `phys::vram_tiles::mixedq::tests` (9: base, doubling and cap; gap rule; keys of a view; the tiles' hold is the longer; `cooling` counts only quarantine refusals, once; the model above for
five periods; a never-mixed view loses no promotion; the end on time and re-admission). 399 `phys::`/`vram_tiles` tests pass, `cargo check` clean. The `demote_mixed_range` plumbing (a control-flow edit under `REG`) is not driven by a test (needs a device); check `quarantine.added > 0` first.

### Read in the next load

- `vram_tiles.quarantine.{added,withheld,expired,active}` (pages recorded, promotions refused that only the quarantine explains - once per page and episode -, records ended, records now),
  `.views` (fallbacks that quarantined), `.relapse_active` (a view demoted again **inside** its quarantine: the rule leaked, e.g. a tile made by a path that ignores cooldowns), `.relapse_expired` (after it ended: the hold was too short),
  `.too_large`.
- `keep_whole.fallback_demote` (707), `fallback_demote_us` (5.97 s), `fallback_repeat_views` (261), `fallback_demote_tiles`, `demoted_by.mixed_hold`, `vram_tiles.promoted` (51k), `reg.demote.wait_us`.
- `placement rt` `not_promoted`/`cooling` MB per frame (the residency cost) and the lit-world/fps column of the same A/B (`VICTORY_MIXED_QUARANTINE=0` against default needs no warm).
