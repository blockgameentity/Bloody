# w193-hair device loss: a retired heap import freed too early

Run `target/loop/w193-hair` (windowed, `VICTORY_STAMP_MEMO_TILE=1`, image/view dumps). Vulkan reported `READ_INVALID` at
`0x648e63000` (+/- 0x1000) at 11:27:29.955; the kernel logged Xid 31 (`store-prefetch`, page `0x1848e93`). The title's timeline
wait `wanted=27087 at=27086` began at 11:27:25.45, so the faulting submission is 27087, not the moment the report was read.

## Why the heap range was imported again and again

`base=0xf4700000 span=0xb900000` was imported 10 times between 11:27:10 and 11:27:25, each at a new device address. Every one
follows the same two log lines: `shadow-verdict|...|created` and `a view straddles a shadow; the shadow goes home
view=0xf5200000+182452224` (a live 174 MB view that holds every shadow it meets). The shadow window is entered in `IMPORTS`
over the heap import (`devmem_publish`, `overlay::insert`), which cuts it into a head and a tail, both keyed in `IMPORT_HELD` by
clones of one `Arc<Held>`. The straddling view sends the shadow home, and the next bind of the view finds `existing` ending at
the hole, coalesces with the resource-heap import and imports the whole 193 MB span again; `register_import` replaces the head
(`held.insert(base, ..)` returns the old owner) and removes the tail key. One import is retired as 2-4 `retire_unlisted` entries
holding the same `Arc`.

## The cause (proved on the CPU)

`remap::release_when` asked each entry `Arc::strong_count(self) != 1` and called a sibling "shared with a live owner". Entries
of one retire are each other's siblings, so every one was dropped without leaving the guard table, and the last drop ran
`Held::drop`: `retired_at` plus `vkFreeMemory` at once, with the old guard table still on the GPU, no wait for the table without
the import to be published, and the submissions issued since the retire still running. The path that does it right
(`Unlisted`: wait for the publish and for everything issued at that moment) was never reached for a window-cut import.

Timing in w193: the heap import retired at 11:27:24.249 (partial span `0x631000000`, which displaced the `0x647800000` import made
at 23.748, cut by the shadows made at 24.240/24.243) was at queue value ~26,826 (queue-timeline joined on the 27087 issue time).
`due_gfx = issued + MARGIN (256)` = ~27,082, and submission 27087 was issued five values later. Earlier retires of the same shape
were freed the same way without a fault because nothing in flight named them.

Tests (`cargo nextest run -p victory-gpu remap import_heal`): `remap::group::tests::the_old_rule_freed_such_an_import_with_the_table_still_admitting_it`
(old rule: `["free"]`, never unlisted), `pieces_of_one_import_retired_together_leave_the_table_before_the_memory_is_freed`
(`["unlist"]`, `["unlist"]` while the table is unpublished, then `["unlist","free"]`), a sibling that is not due, a live owner
outside the list, a lone entry, and `resource::import_heal::tests::the_pieces_of_a_cut_import_replaced_by_a_new_span_are_freed_after_they_leave_the_table`
(window cut by `overlay::insert`, both keys retired).

## Fix: `VICTORY_RETIRE_GROUP` (default on, `=0` = the old rule)

* `remap_group.rs`: retired entries are counted by the memory they hold (`Unlist::owners`). An owner that is only retired entries
  is one retire: all unlist together and are freed after the publish and the issued-submission wait. A live key of a surviving
  range or a pin still means shared (its own retire does the unlist when it is the last); a piece whose sibling is not due only
  gives up its count.
* `Unlist` for `Arc<Held>`, both `Arc<Chunk>` and `Arc<Buf>` use `unlist_among(retired)`.
* `gpu_detile` pins go back to the retired list when the detile completes (`keep_pins`), so a pin that is the last owner does
  not run `Held::drop` against the old table either.
* Counters `remap.group.{pieces_unlisted,pieces_gave_up}`.

## STAMP_MEMO_TILE: cleared by reading, not by a run

A tile proof is only made for a window address (`is_window_bda`) and expires with `vram_tiles::generation()` or the mirror
generation; a host-import address is reused only through `gens == gens_now()`, and `gens_now()` moves with every
`on_import_retired` (`register_import`, `retire_imports`, `devmem_publish`/`retract`). The fault address is in a host import
(`0x647800000 + 0x1663000`, title `0xf5d63000`), and the same switch ran clean in w188. It is not the cause.

## Still open

* Who named the old import 1.2 s after its retire (a list recorded long before its issue) is not identified. The fix makes that
  a stale read of live memory (drained before the free) instead of a fault. A time floor on `MARGIN` was not added.
* The shadow create/home cycle over the 174 MB view is the reason for the re-imports (each costs a 193 MB import and a
  pinned-pages range): `vram_shadow` should not create a shadow inside a range a live view already holds whole.

## w194: the w193 switches again, with `VICTORY_RETIRE_GROUP` (default on), 2026-12-20 12:54

Same script and switches as w193 (`VICTORY_STAMP_MEMO_TILE=1`, small shadows off, the hair image/view dumps,
`--frame-dump --dump-at 74`), release at the merge of `a51fca4a`. `target/loop/w194-retire`.

- Ran past `--for 106`, `kernel Xid: none`, no device fault (w193 lost the device at ~64 s, before its 74 s dump).
- `remap.group.pieces_unlisted` 432, `remap.group.pieces_gave_up` 816: the grouped retire path ran.
- The 74 s dump was written: gbuffer 79 %, lit 90 %, final 84 %, 122,437 hair px.
- Not a timing run: dumps on and the host at load 22-25 from another project's build (`perf host`: others 19 % of the P
  cores, E cores 71 %); 4.56 fps, `perf mode slow`.
- One clean run does not prove the fix (w188 also ran clean with `STAMP_MEMO_TILE=1`); it is the first run with the
  fix and the w193 switches, and it did not fault.
