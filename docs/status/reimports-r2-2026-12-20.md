# Host imports that pin the same pages again, round 2 (2026-12-20)

CPU-proved only (unit tests + models of the w217 shapes; no GPU run, no game load). Follows `reimports-2026-12-20.md`.
Code: `crates/victory-gpu/src/resource/window_restore.rs` (new), `stamp_fill_window.rs`, `reimport.rs` (counters), hooks in
`resource.rs` (`devmem_publish`, `retire_imports`, `restore_window`) and `phys/vram_shadow/home.rs`. Tests:
`window_restore_tests.rs`, `reimport_r2_tests.rs` (`cargo nextest run -p victory-gpu w217 --no-capture`).

## What w217 says, and what it is (`target/loop/w217-critpath-r3`)

`import.reimport.span_grow.span_grow` 6.48 GB in 36 imports is **one range imported 36 times**. `run-1-1.log` has 36 lines
`imported contiguous buffer span across VMAs base=0xf4700000 span=0xb900000 requested=0xae00000` (185 MB: the resource heap
`0xf4700000..0xf6d00000` unioned with the 182 MB instance buffer `0xf5200000..4 GiB`), 0.3-1.5 s apart, and the lines before each one are
the same four, in order (`20:08:16.216-.227`):

1. `shadow-verdict|0xf7b60480+524288|...|created|Ok(())`: a 512 KB VRAM shadow of a GPU-written range inside the instance buffer.
   `devmem_publish` cuts the shadow's window out of the import: **head, window, tail**.
2. `a view straddles a shadow; the shadow goes home view=0xf5200000+182452224` (`check_view`: the 182 MB view has bytes in and out of it).
3. `a shadow went home`: `devmem_retract` removes the window and leaves a **hole**.
4. 6 ms later the import above: the view over head + hole + tail is not one device range (`device_room < size`, the head is an existing
   import that ends short), so `import_span_in` pins the **whole union** again (`Cause::SpanGrow`, over the head and tail, which are tagged
   `span_grow` too: that is the 36 x ~180 MB) to fill 512 KB.

It is not a growing buffer: every import has the same span, so no headroom can help. That is also why `skipped_room` is 66: `grow` is asked
for a view that already reaches the end of the readable run (4 GiB), where `desired <= want` (nothing beyond is readable). `skipped_room`
is now split by limit: `import.grow.skipped_room.{run_end,next_import,span_limit,headroom}` (pure `binding_limit`).

## Fix 1: put the window back (`VICTORY_WINDOW_RESTORE`, on; `=0` = hole as before)

`devmem_publish` records what the window replaces (the covered ranges with their `(buffer, device, into)`, when one of them belongs to an
import of >= `VICTORY_WINDOW_RESTORE_MIN_MIB` = 4). When the shadow has gone home (after the readback and the unprotect, so the host pages are the
truth), `restore_window` enters the **gaps** of the table over the window again with the recorded mapping, next to a surviving head or tail
of the same buffer whose device address matches; the owner is keyed at the restored range. The head, window and tail are one device range
again, so `device_room` answers the view and nothing is imported: no `vkAllocateMemory`, no pin, nothing under `mmap_lock`.

Safety, each tested:
- a remap overlapping the window drops the record (`retire_imports` -> `invalidate`): those pages are other pages then;
- only gaps are filled: a view that imported over the hole first keeps its import;
- no surviving same-buffer neighbour with matching device address (the window swallowed the whole import): nothing restored;
- tables are taken with `try_write` / `try_write_for` only, a busy table or a pending deferred retract leaves the hole (`import.restore.skipped_busy`);
- small imports (< 4 MiB) are not recorded; at most 64 records.

The cycle itself (a shadow is created, straddled, sent home, again) is untouched; it no longer costs a pin. Counters
`import.restore.{recorded,restored,restored_bytes,nothing_to_restore,invalidated,skipped_busy}`.

## Fix 2: `stamp_fill` windows

`fill.fill` 518 (1.88 GB, 3.6 MB each) and `fill.other` 1,586 (0.89 GB, 0.56 MB each) are windows imported over earlier windows / chunk windows
(small views imported out to a 1 MiB grid cell, `stamp_fill_window`). Two changes, tried in a model first:

| switch | default | |
|---|---|---|
| `VICTORY_FILL_CLIP_NEXT` | **off since w218** (`=1` on; w218: fill imports 1,746 -> 9,165, 27 GB fill-over-fill re-pins) | headroom and grid rounding of a window stop at the next import that starts at/after the view's end (never below the view). Invariant, not a size win: a window no longer swallows a neighbour for headroom. |
| `VICTORY_FILL_ADAPT` | **off** (`=1`) | grid x2 per `VICTORY_FILL_HEAT` (8) windows made in a 16 MiB region (max 16 MiB), growth x4/x8/x16 after repeated growth of one base |

Model (`w217_fill_variants`: 24 buffers read 600 KiB further per step to 24 MiB + 200 neighbouring 600 KiB views; cost = 435 us/MiB pinned +
1.4 ms/import):

| variant | imports | pinned MiB | over live imports MiB | modelled ms |
|---|---|---|---|---|
| old (1 MiB grid, doubling) | 152 | 1,767 | 871 | 981 |
| growth x4 after 2 steps | 126 | 2,431 | 639 | 1,234 |
| x3 after 1 step | 126 | 2,187 | 729 | 1,128 |
| x2 -> x16 by steps (`ADAPT`) | 101 | 2,131 | 339 | 1,068 |
| heat grid only | 152 | 1,767 | 871 | 981 (no stream with heat here) |

So bigger growth steps cut imports (-34 %) and re-pinned bytes (-61 %) but pin more bytes that the buffer never reads, and the total pin cost goes
**up** (+9 %) when a buffer stops growing short of the headroom. That is why `ADAPT` is off; whether w217's streams stop short is the thing
a load can measure (`import.cause.fill.*`, `import.phase.alloc_us`). Left as an A/B, not a default.

## Models of the w217 shapes

| shape | before | after |
|---|---|---|
| 36 shadow cycles over the 185 MiB instance import (`w217_shadow_cycles_pin_the_instance_buffer_once`) | 36 imports, 6,660 MiB pinned | 0 imports, 0 MiB (w217: 36 imports, 6.48 GB) |
| fill windows, `ADAPT=1` (`w217_fill_windows_are_made_in_fewer_longer_steps`) | 152 imports, 871 MiB over live | 101 imports, 339 MiB over live (but 1,767 -> 2,131 MiB pinned) |

If the 36 are all this cycle, `import.phase.reimported_bytes` falls from 9.87 GB by up to 6.5 GB, `import.phase.count` by 36, and
`import.phase.alloc_us` by about the time of 36 imports of 185 MB (~16 ms each at the w217 average of 1.5 ms + 0.2 ms/MiB).

## What the next load should read

1. `import.restore.restored` vs `recorded` (a shadow cut a big import), `skipped_busy`, `invalidated`; `import.reimport.span_grow.span_grow.*`
   should fall from 6.48 GB / 36 to ~0. Count of log lines `imported contiguous buffer span ... base=0xf4700000 span=0xb900000`: 36 -> ~0.
2. `import.grow.skipped_room.*`: which limit the 66 refusals are (expect `run_end`).
3. `import.phase.{reimported_bytes,count,alloc_us}` against w217 (9.87 GB / 3,009 / 4.57 s). Check the picture and `VICTORY_VRAM_SHADOW`
   counters did not move (the restore touches only the table). Any Xid or `h3-hair`-class fault: `VICTORY_WINDOW_RESTORE=0`, and look at
   `import_heal.*` first.
4. `stamp_fill.*` and `import.reimport.fill.*`: A/B `VICTORY_FILL_ADAPT=1` only if `fill.*` is still large.
