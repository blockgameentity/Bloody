# The VRAM-tile fault path on the critical path (2026-12-20)

CPU-proved only (unit tests, benches); no game load was run for this. Branch `t3/vram-fault-critpath`.

## Why

`w208-critpath-waitpatch` (`VICTORY_VRAM_TILES=1 VICTORY_VRAM_TILES_GPU_WRITTEN=1`): 11.0 fps, frame 90 ms against GPU 48 ms.
`perf crit`: job title 32.0 ms/frame = run 15.3 + runnable 0.3 + **blocked 16.4**, blocked in title code outside any recorded
wait or HLE import. The suspect was the fault wait of a title thread that touches a promoted page: SIGSEGV, the handler
parks on a `devmem-svc` thread, the answer demotes (waits for in-flight GPU work, copies back, remaps).

## What w208 says (counters)

| counter | value |
|---|---|
| `devmem.svc.answers` / `answer_us_sum` | 2,787 / 12.0 s = **4.3 ms each**, max 307 ms |
| `fault_out` | snapshot 359, stale_retry 81, **demote 2,171**, passed 27 |
| `fault_kind` | guest_write_open 1,623, guest_read_trapped 803, guest_write_trapped 184, guest_read_open 27 |
| `devmem.backlog.waits` / `wait_us` | 67 / 3.31 s (49 ms each, max 352 ms) |
| `promoted` / `demoted` | 29.9k / 12.5k (by fault 2.1k, mixed 6.3k, mixed_hold 4.0k) |
| `publish_full` / `publish_light` | **15,967** / 483 |
| `reg_held_us` / `reg_wait_us` | 10.0 s over 16.1k scopes (max 77 ms) / 4.3 s |
| `vram_tiles.hot.on`, `quarantine.on`, `fast_banned` | 0, 0, **0** |

2,171 demote answers x ~4.3 ms ~ 9.3 s of title-thread stall over the run, and the service threads plus the promoter fight
for the registry lock for 10 s.

## Findings

1. **The fast ban never ran.** `hot::quarantine::fast_ban` was gated on `VICTORY_VRAM_PROMOTE_HOT=1` (the heat census), which
   w208 did not use. The rule is about the fault (the CPU wrote a page we made a few frames ago), not about how the tile was
   chosen. So every ring/constant-buffer page the title writes went through the full promote -> fault -> demote -> cooldown 30 ->
   promote -> ... cycle, three strikes, ~4 ms of a title thread each time.
2. **Every demote rebuilt the whole tile map** (`publish` = `snapshot_map`, O(aliases): ~0.4-0.6 ms at 12k tiles / 61k aliases) under
   the registry lock, because `demote_page` switched the light-publish log off. 15,967 full publishes ~ the 10 s of REG held.
   A demotion only *removes* pages; the log can say so.
3. **Single-tile demote retired its alias ranges one call at a time** (`on_import_retired` per range, ~5 ranges a tile): each call bumps
   the stamp-memo generation and walks the stamp index, so every fault invalidated every memoized descriptor several times.
4. The 3.3 s backlog wait (67 answers) is the xqueue backlog that must drain before a readback can trust the GPU's writes. It is
   correctness (a page the GPU wrote must be coherent before the title reads it) and is left alone.
5. 10k of the 12.5k demotions are mixed-view collateral (not on the fault path). Out of scope here; `demoted_by.mixed*` is the
   next place to look after the fault stalls are gone.

The per-phase split of the 4.3 ms is not in w208's counters (that is what the new instrumentation below is for).

## What changed

### Recording (task 1)
- `victory-core::critpath`: wait flag `FAULT` (`wait_flags::FAULT = 8`), `fault_end(begin, family, rip, answer, ok)`. Signal-safe:
  the fault is synchronous and the recorder never touches title memory; allocation only on a thread's first event.
- `victory-devmem::park`: the answer carries `Answered { ns, tid, tag }` (`on_fault_meta` / `serve_once_meta`), stored before the
  slot's state store, so the faulting thread reads the service thread's stamp and the kind of answer.
- `victory-gpu::devmem::critfault`: families `fault.vram_tile.{snapshot,stale_retry,seam_dirty,demote,passed,gate_busy,other}`
  (by outcome) and service-side exact spans `fault.svc.{tile_gate,gpu_wait,readback,tile_ready}`; the waker is the service thread.
- `victory-harness::critpath` (`fault.rs`): the wait's `[answer stamp, end)` is `wake`; `[begin, stamp)` is split over the service
  thread's own spans (by phase) and the remainder is charged to the answer's family. The path stays whole (tests). New report
  lines: `perf crit  <role> faults on the path, ms/frame ...: answers: ...; service spans inside them: ...; by faulting instruction: ...`.

### Cuts (task 2), each with a switch and `=0` = old
| switch | default | what |
|---|---|---|
| `VICTORY_VRAM_FAULT_FAST_BAN` | on | the fast ban (a tile faulted within `VICTORY_VRAM_PROMOTE_FAST_BAN_FRAMES`=8 frames of its making is banned at that fault) no longer needs `VICTORY_VRAM_PROMOTE_HOT=1`. The quarantine stays HOT-only. Test: `the_fast_ban_needs_no_hot_first_promotion`; the policy simulation `..._fall_with_quarantine_and_fast_ban` (1,024 -> 256 faults for a 256-page ring) now applies to default runs. |
| `VICTORY_VRAM_TILES_LIGHT_DEMOTE` | on | a demotion of a ready tile keeps the registry's light-publish log (removed alias pages); `demote_key_waited` / `demote_group` publish through `publish_prot`. Randomized test `light_snapshot_equals_a_full_one_after_random_demotions` (with host-bound pages in the reach) against the reference map. `apply_flips` got a small-flip fast path (`apply_few`, one memcpy + edits). Bench (release, 12k tiles / 60k aliases, one demotion): **light 99 us against full 379 us (x3.8)**. |
| `VICTORY_FAULT_RETIRE_ONCE` | on | the single-tile demote retires its ranges with one `heap_roots::on_imports_retired` (one generation bump), as the batch path does. |

Not shrunk: no tile of the title's live pools is dropped or demoted earlier; the fast ban only keeps *pages the CPU writes within
8 frames of promotion* on the host (where they would fault again anyway), and the GPU-written readback ordering (`must_readback`,
`wait_for_tiles`) is untouched.

### Diagnostics (new counters, `counters-*.json`)
`devmem.svc.kind.<other|snapshot|stale_retry|seam_dirty|demote|passed|gate_busy>.{answers,us}` and
`devmem.svc.phase.<answering|tile_gate|gpu_wait|readback|tile_ready>.us`: answer time by kind and by service phase.

## Expected effect (to be measured)
- `vram_tiles.hot.quarantine.fast_banned` > 0 (a few thousand); `devmem.svc.kind.demote.answers` down by most of the ring pages
  (each page faults once instead of up to four times), `fault_kind.guest_write_open` down with it.
- `publish_full` ~ 16k -> a few hundred, `publish_light` ~ 16k; `async.phase.reg_held_us` 10 s -> ~3 s, `reg_wait_us` down.
- Each demote answer ~0.3-0.5 ms cheaper (publish) plus fewer memo invalidations.
- Job-title blocked time: the fault wait is only part of the 16.4 ms. The new `perf crit` fault lines say how much; the cut
  should take the demote share of it down in proportion to the faults avoided (ceiling: 2,171 x 4.3 ms ~ 9 s of stall over the run).

## What the next diagnostic load should read
- `perf crit` `faults on the path` lines (per role): ms/frame by answer family, the service spans inside them (`gpu_wait`,
  `readback`, `tile_gate`, `tile_ready` and the rest = registry lock/publish/remap), and the faulting instructions.
- `devmem.svc.kind.*` / `devmem.svc.phase.*.us`: the same split without `VICTORY_CRIT_PATH`.
- `vram_tiles.hot.quarantine.fast_banned`, `publish_full` / `publish_light`, `reg_held_us` / `reg_wait_us`, `promoted` / `demoted`.
- If `gpu_wait` dominates the demote answers: the backlog (`devmem.backlog.*`) or an exact wait (`VICTORY_VRAM_TILES_WAIT_EXACT`,
  unproven) is the next cut; the readback itself is `readback`.
- If write faults arrive in address order after the ban: judge `VICTORY_VRAM_TILES_READAHEAD_WRITE` (off) with an adjacency census.
- Same-switch A/B: `VICTORY_VRAM_FAULT_FAST_BAN=0 VICTORY_VRAM_TILES_LIGHT_DEMOTE=0 VICTORY_FAULT_RETIRE_ONCE=0` = w208's behaviour.
  All three are runtime switches (no translator change, no warm).
