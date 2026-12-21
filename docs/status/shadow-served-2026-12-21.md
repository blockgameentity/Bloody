# A shadow that exists is not a shadow that is read: the audit for every named kernel, and the window check for every shadow (2026-12-21)

CPU only (no load, no warm, no device). Read from `target/loop/w226-licm-auto` (slow hair: `4105abc0` 3.32 ms/bind for 110 s), `w227-hair-place` (fast hair:
0.26 -> 0.11 ms/bind from the window the shadows were made in), `w224-scratch`, `w225-window-keep` (main checkout), the code, and the two notes this follows
(`light-clusters-2026-12-21.md` section 6, `hair-sim-slowdown-2026-12-21.md`).

## 1. What the two hair loads show, and what they cannot

Same events in both loads (the 2.8 MB double-buffered pair `0x7355e1c580` / `0x73560ca5f0`, len 2,809,960):

| event | w226 (slow) | w227 (fast) |
|---|---|---|
| `keep_whole cooling mixed view` (`first_gap` = the head page, `why="cooling"`) | 04:17:52.77, 04:17:53.94 (both ranges, twice) | 04:30:59.43 (both, once) |
| shadows `created Ok(())`, device buffer, edges `(2576,1624)` / `(2688,1512)` | 04:18:00.84 (`..5f0`), 04:18:01.35 (`..580`); 8 s after the cooling lines | 04:31:17.69 (`..580`), 04:31:18.03 (`..5f0`); 18 s after |
| `overlap\|Err(Overlap)` re-attempts over the live shadows | 04:18:04.13 (both) | 04:31:18.67, :19.83 (both) |
| `went home` / `edge bytes changed` for these two ranges | none | none |
| `4105abc0` ms/bind in the windows after the creation | 1.25, 2.1, 1.7, 3.6, 2.5, ... 3.3 for 110 s | 0.26, 0.14, 0.11, ... |
| `stamp_room.clamped_short` / `cut_other_buffer` / `cut_in_pool` | 39 / 38 / 37 (views of `0x70d8e30000`-class pool buffers, not hair) | 6 / 5 / 1 |
| `vram_shadow.window.{lost,republished,gone_meanwhile}` | 0 (952 checks, **scratch shadows only**) | 0 (581 checks, scratch only) |

So the logs agree in everything except the outcome: **nothing in either log says whether the hair dispatches' table slots hold the shadow's address**. The census
(`placement-kernel|`, `serves`) reads the shadow table; w226 had no census line for hair at all; `window.lost` 0 proves nothing because the window check covered
only `scratch` shadows (`VICTORY_SHADOW_SCRATCH_KERNELS` = `fa264909`) and the hair shadows are not. The 94 MB `0x734f700000` view that w227 lists as `tile` for
`4105abc0` is also `tile` in w226 (`bvh_skinning` dispatches, 04:18:02), so it is not the operand that differs. The kernel's other operands in w226 are unknown: a
single operand on a host import keeps a 1-instruction-per-thread kernel at PCIe latency (`light-clusters` section 6), so "an operand that is not one of the shadows" is
as live a suspect as "a shadow that is not served".

## 2. Mechanisms that can make a created shadow not what a dispatch's stamps point at

Each was checked in the code; "excluded" means the code closes it and a named test or line says where, "open" means the audit below now decides it.

1. **A host import overwrites the window** (`register_import` overlays whatever it overlaps: `import_at`'s 64 MiB chunk at a VMA start, `import_span` growth,
   `stamp_fill` windows; `import.cause.chunk` 1416 / 3.9 GB, `span_grow` 25 / 3.0 GB, `stamp_fill.span_whole` 1881 in w226). **Open, now covered for every shadow.**
   Proved on the table (`tests_scratch_window`, the w224 layout and a new w226 hair layout): a neighbour import over a shadow's head or tail edge page cuts the
   window; `device_room` falls to the page boundary; the slot keeps the shadow's start address with a clamped length. Not visible in w226 because the window check
   skipped non-scratch shadows. A hair shadow has head and tail edge pages shared with neighbours (`2576`/`1624`, `2688`/`1512` B at creation); who the neighbours are (the title's per-frame hair constants is the hypothesis of the hair note) is not in the logs.
2. **A table or mirror ranks before the import table.** `device_address_for` answers MIRRORS, then the tile map, then IMPORTS. A tile over any shadow page would win the
   stamp while the import window stays whole (the window check cannot see it). Excluded at *promotion*: `keep_off_tiles` (`PUBLISHED.owns_granule`) is read by
   `written::keep_on_host` / `any_on_host` in the promoter's batch under `REG`, and the shadow is published to `PUBLISHED` at the start of `create`, before
   `demote_overlapping` and the window, so an in-flight promotion cannot slip past (`vram_tiles_written.rs`, `vram_tiles_batch.rs:331,423`). Not excluded for a tile that
   existed before and survived `demote_overlapping` (cooling holds). **Open**: `window.outranked` and the audit class `outranked` count it.
3. **A stamp cache holding an address made before the shadow existed.** The memo, the witness and `table_cache` are keyed by `gens_now()` = `MIRRORS_GEN` +
   `RETIRED_GEN`; `devmem_publish` / `devmem_republish` / `devmem_retract` all call `heap_roots::on_import_retired`, which bumps `RETIRED_GEN`, reopens heap slots by
   target (`stamp_index::retired`) and, for root-table slots (`!in_heap`: the transient tables the hair dispatches use), takes the coarse `UNINDEXED` granule marks and bumps
   `table_cache::bump_generation` (`take_and_reopen`). A slot stamped before the creation therefore misses everywhere afterwards. **Excluded by reading** for the persistent
   case (it cannot explain 110 s of fresh per-frame tables); a race window of one stamp across the publish is closed by `retired_since`. The audit class `host_stale`
   would show a hole I did not find: the table answers the shadow and the slot holds another address.
4. **Tile promotion over the range after the creation.** Excluded by 2 (promoter) and by `keep_whole`: after `demote_overlapping` the map owns none of the view's pages, so
   `mixed()` is false and `make_whole` is never entered (`vram_tiles_whole.rs`).
5. **Edge adoptions.** They move bytes into the shadow and change no table (`edge.rs`); the hair shadows logged none (`edge bytes changed` lists no hair address in either load). Excluded.
6. **The window re-registered by an import of a *different shape*:** `devmem_publish` keeps `window_restore::capture`; a re-publish after a displacement did not
   (it captured the displaced state), fixed in section 6 of the light-clusters note (`devmem_republish`). Unchanged here.
7. **Not the shadow: another operand is a host import.** A hair kernel reads three views in w227 (two shadows and the 94 MB tile). A fourth that stays `host` would hold
   the kernel at PCIe latency whatever the shadows do. **Open**: the audit lists every view of the kernel.

## 3. Change

* **`vram_shadow.audit.*`** (`phys/vram_shadow/audit.rs`, fed from `list/roots/scratch_audit.rs`): the per-dispatch stamp audit is generalised from the scratch kernels'
  marked ranges to **every view of every kernel named by `VICTORY_PLACEMENT_KERNELS`** (hash prefixes and `name:` entries; `placement_kernels::named_label`). Cost: nothing while
  the variable is unset (one `OnceLock` read per compute flush). At each compute flush the root-table slots of the dispatch (up to 64 per table, as before) are read and each view
  of 4 KiB or more is classed against the live shadow covering it, the import table and the stamp:

  | class | meaning |
  |---|---|
  | `served` | a live shadow holds the view, the slot has its device address (expected = `shadow.first + (host - plan.start)`), the window is whole |
  | `cut` | the slot has the shadow's address, but the import table's window is cut inside the view: served short |
  | `host_table` | a live shadow holds the view, the slot holds another address, the table no longer answers the shadow (mechanism 1) |
  | `outranked` | same, but the window is whole: a tile or mirror ranks first (mechanism 2) |
  | `host_stale` | the table answers the shadow, the slot holds another address (mechanism 3) |
  | `partial` | a shadow holds some of the view's bytes (the view is longer than the range) |
  | `creating` | the covering shadow is published and not live yet |
  | `tile` | no shadow over the view, stamped in the sparse tile window (VRAM) |
  | `host` | no shadow over the view, stamped with anything else: **a host-import operand (mechanism 7)** |

  Counters `vram_shadow.audit.{audited,changes,served,cut,host_table,outranked,host_stale,partial,creating,tile,host}`. One line per **class change** of a view
  (`(kernel hash, host, len)`, 4096 views): `shadow-audit|<hash>(<name>)|frame=..|list=..|root=..|slot=..|view=<host>+<len>|stamped=..|expected=..|table=..|class=..|window=..|room=..|shadow_age_ms=..`.
  The `vram_shadow.scratch.*` audit of the 2026-12-21 note is unchanged.
* **`VICTORY_SHADOW_WINDOW_KEEP` now defaults to every shadow** (`scratch` = the previous default, `=0` off). Safe because a window is entered at creation exactly as it is entered
  again, a shadow younger than 1 s is left alone, a demotion racing the republish is re-checked and retracted (`gone_meanwhile`), the cost is one shared table read per live
  shadow per 250 ms tick (`window.checks`: 952 for 4 scratch shadows in w226, ~100 live shadows -> ~400 reads/s), and it is bounded: after `VICTORY_SHADOW_WINDOW_MAX` (32)
  re-entries of one shadow it is left alone (`window.capped`), so a neighbour that re-imports forever cannot bump the stamp generation four times a second for good.
  New counter `window.outranked` (+ one log line, first 12): a whole window with another table ranking first.
* No translator edit, no warm, no re-translation; runtime switches only.

## 4. Tests (`cargo nextest run -p victory-gpu`)

* `audit::tests` (4): the classification table (served wins over everything; cut; host_table vs outranked vs host_stale by what the import table answers; tile / host / partial / creating); one counter slot and a name per class.
* `tests_scratch_window::the_hair_buffers_are_cut_by_a_neighbour_and_the_audit_calls_it_cut_then_served`: w226's two 2,809,960-byte ranges at their real addresses, not scratch,
  neighbour imports over the head/tail pages -> `Cut` / `HostTable`, the republish -> `Served`, the old host stamp -> `HostStale` (its slot is for a restamp), `device_room` whole again.
* `window::tests`: the mode parse (default every shadow), `applies_in`.
* The scratch-window tests of section 6 (5) are unchanged and pass.

## 5. What to read in the next load

```sh
VICTORY_PLACEMENT_KERNELS=name:smh_sim,fa264909 ... --out target/loop/wNNN-audit
rg 'shadow-audit\|' run-1-1.log | rg -v 'class=Served'          # every view of every hair kernel that is not plainly served, with the transition
rg 'vram_shadow\.(audit|window)\.' counters-1-1.json
```

Decision table (slow `4105abc0` load, per view of the kernel):

| the lines say | the cause is | do next |
|---|---|---|
| a hair view `Served` for the whole slow stretch, every other view `served` / `tile` | none of these: not placement of these views; the cost is elsewhere (loop trip count, the kernel's data) | look at the SASS / loop counters, not placement |
| a hair view `Host` | an operand that is neither shadowed nor tiled (mechanism 7) | `placement-kernel` line of that view: reason, page mates, ban |
| `HostTable` / `Cut`, with `window.lost` > 0 | mechanism 1; the republish should turn it `Served` within a tick (`window.republished`) | read `a host import overwrote a live shadow's window` for the displacing entry (`by`); fix its source (`import_at` chunk, `span_grow`, `stamp_fill`) |
| `HostTable` / `Cut`, `window.lost` 0 or `capped` > 0 | something re-displaces faster than the tick, or the cap was hit | `age_ms`, `again` of the lines; raise `_WINDOW_MAX` once to see if it holds |
| `Outranked` (`window.outranked` > 0) | mechanism 2: a tile ranks before the import table | the tile map over the range: `vram_tiles` demotion; not repaired in this change |
| `HostStale` | mechanism 3: a stamp cache or a copied slot | `stamped` vs `table`, `gens_now` of the memo: a hole in the retire path |
| `Creating` for long | the shadow was never made live | `shadow-verdict` lines of that range |

If the hair kernel is `Served` and still slow the placement theory of the hair note is wrong for this load, which is itself the result.

## 6. Not done

* No fix for `outranked` (needs the tile map on a device to model).
* The slow load's actual cause is not named: this change makes the next load able to name it and heals mechanism 1 for every shadow.
