# The VRAM-tile registry lock `REG` (2026-12-20)

CPU-proved only (unit tests, a release micro-bench). No game load, no GPU run. Branch `t3/f8e9cc66`.
Evidence read first: `mmap-lock-r2-2026-12-20.md` (section 3), `job-thread-hook-cuts-r6-2026-12-20.md`, `fault-path-2026-12-20.md`.
Source run: w215 (`target/loop/w215-critpath-async/counters-1-1.json`): `vram_tiles.async.phase.reg_held_us` 27.4 s over 29,915 scopes
(max 97 ms), `reg_wait_us` 11.0 s, `protect_wall_us` 7.3 s of the hold, 9,912 batches of ~4.1 tiles.

## What held `REG` (read from `promote_batch`)

Per batch the promoter takes `REG` three times (3 x 9.9k = the 29.9k scopes): the scan, the make phase, `finish_batch`. Under the lock:

| where | what | cost class |
|---|---|---|
| scan | per new page `views_of` (the XMem books' `RwLock` read), classification, `publish` after alias adds | books lock + full span-map rebuild |
| make | per candidate `views_of` again (alias set unchanged?), **`pool.alloc_tile`** (creates an 8 MiB slab, `vkAllocateMemory`, when the pool is full), `insert_tile`, the batch `mprotect`, **`publish` = `snapshot_map`** | slab creation, mmap-lock wait, full rebuild |
| finish | sparse bind queueing, `set_pending(false)`, **`publish`** | full rebuild |

The ~20 s of w215 that `protect_wall_us` does not explain is the three full rebuilds (`snapshot_map` walks the `BTreeMap` of every alias page:
0.4-0.6 ms at 12k tiles / 61k aliases, 0.9 ms CPU per batch as `make_cpu_us` says) plus slab creation plus the books waits.
Waiters were never named: only the promoter's own acquisitions were clocked.

## Changes (each switch: `=0` = old behaviour; none is keyed, none needs a warm)

### 1. `REG` by call site (`vram_tiles_reglock.rs`; `VICTORY_VRAM_REG_STATS=0` = bare mutex, no clocks)
`REG` is now a `RegLock` whose guard clocks the wait (when `try_lock` fails) and the hold per **site**. The site is the thread name
(`vram-promote` = promoter, `vram-finish*` = finish, `devmem-svc*` = fault, `placement-census` = census) or, on any other thread, the
tag of `reglock::scope(..)`: `keep_whole` (`keep_whole` and every synchronous `ensure_span`), `census` (`first_uncovered_reason`, so
`uncovered_reason_at` inline when `VICTORY_PLACEMENT_DEFER=0`). A named thread keeps its name inside a scope; nested scopes keep the
outer tag. Unnamed/other = `other`. The old `phase.reg_*` aggregates are unchanged (promoter scopes).

Counters `vram_tiles.reg.<site>.<field>`, site in `promoter finish fault keep_whole census other`:

| field | meaning |
|---|---|
| `waits`, `wait_us`, `wait_max_us`, `wait_over_5ms` | acquisitions that found `REG` taken, and how long they waited |
| `scopes`, `held_us`, `held_max_us`, `held_over_5ms` | acquisitions and how long the site kept it |
| `ops`, `op_us`, `op_max_us`, `op_over_20ms` | whole tagged operation (a `keep_whole` call): lock waits **and everything else**, so a 100-240 ms `execute_indirect` stall is told apart from the lock |
| `batches`, `batch_us`, `batch_max_us`, `batch_over_20ms` | `promote_batch` calls by that site (a job thread's synchronous promote carries its own upload and fence wait) |

Tests: `reglock::tests` (waiter and holder charged to their own sites, scope tagging and nesting, `try_lock`).

### 2. Span-map publish is incremental for creation, pending, alias add, view drop, pending demotion
(`victory-devmem/src/vram_tiles_light.rs`, `VICTORY_VRAM_TILES_LIGHT_INSERT`, default on.)
Before, only `PROT_NONE` flips and demotions of ready tiles could be published light (`snapshot_map_light`); every `insert_tile`,
`add_alias`, `set_pending`, `drop_views_in` and demotion of a pending tile switched the log off and the next `publish` rebuilt the
whole map. Now each mutator logs the page's state after the change (`(pending, prot_none)` or absent, plus which span lists it can
touch: `SPANS` = ready + pending, `PN`); `snapshot_map_light` folds the log to the last state per page and applies it to the three span
lists (`apply_flips`, one memcpy + edits for <= 32 pages, one linear merge above). The reach list is recomputed only when a ready span
moved and host-bound pages exist. Host-bound pages (`bind_host_va`, `take_host_bound_in`) still force a full rebuild.
`promote_batch`'s scan/make publish, `finish_batch`, `roll_back`, `evict_coldest` and `on_remapped` now call `publish_prot`
(light, falling back to the full rebuild when the log is off: first publish, host binds, `=0`).
The content of the published map is exactly the full rebuild's:
- `light_snapshot_equals_a_full_one_after_random_creation_and_removal`: 3,000 steps of random insert (pending), alias add, pending
  on/off, prot flips, view drops, three kinds of demotion and host binds, up to 6 operations between two publishes, each publish
  compared with `snapshot_map_reference` (the per-alias lookup, the oracle of `snapshot_map_matches_reference_through_mutations`);
  asserts > 2,000 light and < 200 full.
- the older light tests (flips, demotions) pass unchanged; `apply_flips_matches_a_page_set_model` now takes sorted `(page, on)` slices.

Readers already used the `ArcSwap<TileMap>` snapshot (`PUBLISHED.load()`), so no reader takes `REG` for the map; building the new map
outside the lock was not done: the publish must land before `REG` is released (writers must see the pending tile and wait on `ready`
rather than hit `EFAULT` on a page just protected), and the build is now ~50 us.

**Bench** (`reg_hold_per_batch_light_publish_against_full_at_w215_shape`, release, 12,000 batches of 4 tiles / ~2.7 aliases each, backing
keys scattered, views contiguous in VA with gaps, live set 16k tiles, last 10,000 batches measured; per batch = insert 4 pending +
publish, set ready + publish, evict 4 + publish, i.e. the registry work and publishes of scan/make/finish; the protect, the
upload and the books are not in it):

| | mean | p50 | p99 | max |
|---|---|---|---|---|
| old (`snapshot_map` x 2 + light eviction) | 495-563 us | 439-540 | 1.3-2.4 ms | 7-9 ms |
| new (all light) | 43-46 us | 44-46 | 129-136 | 147-205 |

x11-13 on the mean, x10-18 on the p99. At w215's 9.9k batches that is ~4.5 s of the 27.4 s hold (the bench shape has fewer and cheaper
spans than the live registry's, so the live cut may be larger; unmeasured).

### 3. Work moved out of the held scopes (`VICTORY_VRAM_REG_OUT`, default on, `=0` = under the lock as before; needs `VICTORY_VRAM_TILES_FAST`, the default)
- **Tile slots** (`alloc_tile`, a slab creation = `vkAllocateMemory` when the pool is full) are taken for `min(candidates, room)` before the make
  lock. Ordering: a slot belongs to no registry state until `insert_tile` names it, and `MAKE` is held by the one maker, so
  `ensure_budget_for`'s `room` still holds. Unused slots (a candidate refused under the lock) are freed after it. The old loop stopped
  at the first failed allocation; running out of `spare` stops it at the same candidate.
- **The books' views** (`views_of`) of the scan's new pages and of the make phase's candidates are asked before `REG`. The books lock is
  the title's `XMemMapPhysicalPages` lock, held across an `mmap` that can queue behind the address-space convoy: asked under `REG` that wait
  was a `REG` hold (and a `REG` -> books nesting). The answer is trusted under `REG` only if `fast::skip_epoch()` is unchanged since it was read
  before asking. Proof: a remap changes the books first, then `remap::memory_remapped` -> `vram_tiles::on_remapped`, which bumps the skip epoch
  before its own `REG` section. Epoch unchanged at lock time = no `on_remapped` had started since the read, so any remap after our read still has
  its `REG` section ahead of it and `drop_views_in` removes what we inserted; epoch changed = ask again under the lock (the old behaviour).
  The scan's use is only a pre-filter (the make phase checks every candidate again), the make phase's use is the "alias set did not change across
  the budget check" test.
- **Not moved: the `mprotect`s.** The protect must land before the upload reads the backing, and `REG` across it keeps a remap from
  landing between the registry insert and the protect: a protect applied after `on_remapped` dropped the alias would write
  `PROT_READ`/`PROT_NONE` onto a VA that is something else now (no registry entry would ever lift it). Doing it outside means
  re-taking `REG` afterwards and undoing the protection of dropped aliases; that restore cannot be proved on the CPU, and it
  would cut at most `protect_wall_us` (7.3 s of 27.4, mostly the mmap lock the title's own `mmap`s hold). The sparse bind queueing in
  `finish_batch` also stays: a bind of an alias that a remap just dropped would outlive its unbind.
- `TileState` is still made under the lock: its `born` stamp (`crate::devmem::issued()`) must be the submission count at insert time.

### 4. The job-thread path (`keep_whole` -> `ensure_span`)
The read-only paths already avoid `REG`: `ensure_span` skips covered spans from `PUBLISHED.load()`, `whole_now` and `keep_whole`'s early
exit are lock-free, and all `device_*`/`sparse_place*` helpers read the snapshot. What is left is `promote_batch` on a job thread: the
precheck (`fast_precheck`), the scan, the make phase and the upload with its fence wait, all synchronous on the job thread (only the
`vram-promote` worker pipelines its uploads). Those now hold `REG` for tens of microseconds (change 2) and no longer wait for the
books or slab creation inside it (change 3). A lock-free precheck was not added: it needs per-key state (host ban, cooldown, view
rejection, pending tile to wait on) that the snapshot does not carry, and the LRU stamp (`last_use`) it writes. **Open question for the
next run:** if `vram_tiles.reg.keep_whole.op_us` is large and `.wait_us` small, the 100-240 ms `execute_indirect` stalls are the job thread's
own synchronous promote (upload + fence), not `REG`; the cut is then to hand `keep_whole`'s gap promotion to the worker and wait for `ready`.

## Switches

| switch | default | `=0` |
|---|---|---|
| `VICTORY_VRAM_REG_STATS` | on | no per-site clocks, every site `other` |
| `VICTORY_VRAM_TILES_LIGHT_INSERT` | on | creation, alias add, pending, view drop, pending demotion force a full rebuild (before 2026-12-20) |
| `VICTORY_VRAM_REG_OUT` | on | tile slots and books views taken under `REG` |

Existing, unchanged: `VICTORY_VRAM_TILES_LIGHT_DEMOTE`, `VICTORY_VRAM_TILES_BATCH=0` (all publishes full), `VICTORY_VRAM_PROMOTE_BATCH_PROTECT`,
`VICTORY_VRAM_PROMOTE_PUBLISH_ONCE`. A/B (runtime, no warm): `--ab-live 'plain,VICTORY_VRAM_TILES_LIGHT_INSERT=0;VICTORY_VRAM_REG_OUT=0'`.

## Tests
`cargo nextest run -p victory-gpu -p victory-devmem`: 1,788 run, 1,788 passed, 54 skipped (debug). `cargo check --workspace` clean.
New: `vram_tiles::light::tests::{a_host_binding_forces_a_full_snapshot_but_creation_does_not (replaces ..._structural_change...), light_snapshot_equals_a_full_one_after_random_creation_and_removal}`, `reglock::tests::*` (3).
Bench (ignored): `cargo nextest run -p victory-devmem --cargo-profile release --run-ignored only reg_hold --no-capture`.
`promote_batch` itself needs a device: the out-of-`REG` slot and views paths are CPU-argued above, not exercised by a test.

## What the next run should read
- `vram_tiles.reg.<site>.{waits,wait_us,wait_max_us,wait_over_5ms}`: who waits. In w215 terms `reg_wait_us` 11.0 s should split into
  `fault` (the title's faulting threads) / `keep_whole` (job threads) / `census` / `promoter` / `finish`.
- `vram_tiles.reg.<site>.{held_us,held_max_us,held_over_5ms,scopes}`: who holds. Expect `promoter.held_max_us` far below 97 ms and `held_us` per scope ~ 1/5 of w215's 0.9 ms.
- `vram_tiles.reg.keep_whole.{ops,op_us,op_max_us,op_over_20ms,batches,batch_us}` against `.wait_us`: lock or promote?
- `vram_tiles.publish_full` / `publish_light`: full should fall to the host-bind and first-publish cases only.
- `vram_tiles.async.phase.{make_wall_us,reg_held_us,protect_wall_us,budget_wall_us}`: `reg_held_us` minus `protect_wall_us` is the rest.
- Picture and tile counts unchanged: `vram_tiles.{promoted,demoted,live_tiles}`, `lit-world` (`VICTORY_VRAM_TILES_LIGHT_INSERT=0 VICTORY_VRAM_REG_OUT=0` for the A/B side).
