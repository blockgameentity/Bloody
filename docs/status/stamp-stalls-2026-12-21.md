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
