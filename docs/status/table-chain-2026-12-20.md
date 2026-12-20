# Root-table chain of the GPU long tail, and a device-local table mirror (2026-12-20)

CPU-proved only. Nothing here ran on the GPU. Gate `G21` and the live switch `VICTORY_TABLE_MIRROR` are for the GPU runner.

## Hypothesis

The long tail (1,200+ pipelines, ~30 ms/frame = 45 % of 65.8 ms GPU/frame in `w144-ab/0-plain`, 17 us per bind whatever the thread count) is
dominated by dependent reads through host memory over PCIe before useful work: root block -> root table (in the title's
resource heap, `0xf4700000..0xf6d00000`) -> view record -> data, ~1-2 us per round trip.

## 1. The chain, level by level (from the emitter: `view_direct.rs`, `load_bounds_emit.rs`, `table_reach.rs`)

| level | what | memory type |
|---|---|---|
| L0 | `block[slot]`: the root address in the parameter slice (65,536-slice ring, 1 KiB each, 64 MiB) | `Class::Upload` = ReBAR VRAM (CPU-written, device-local) |
| L1 | guard: `ptr_check_root_reach(slot)` header + range table (<= 64 ranges, hot0/hot1 + loop) | `Class::Upload`, VRAM |
| L2 | the table slot words: tag(+0) len(+12) addr(+16..24) stride(+24), one 32-byte slot = the view record | **title heap memory, host import over PCIe**; the only PCIe hop before the data |
| L3 | `ptr_check_reach(addr)` on the address L2 produced | VRAM |
| L4 | the data | host import or VRAM tile |

So the PCIe-dependent chain is **one hop per resolve, not four to eight**. Resolves run one after the other: each is behind
a `live && inside` branch and feeds the reach search at once, so a resolve is a full round trip whether its helper is `Inline` or
`DontInline` (every helper in the current cache is `Inline`, 0 `DontInline`).

## 2. Static census (cached SPIR-V, entry-function call sites; `resolve` = view_root + bounds_root)

| kernel | us/bind | threads | view | bounds | root_reach | typed ld/st |
|---|---|---|---|---|---|---|
| `11be6dc9` InitBatchCullDispatchArgs | 6.0 | 1 group | 1 | 0 | 1 | 0 |
| `93f41452` PackInstances | 13.9 | | 2 | 3 | 0 | 2 / 1 |
| `40e9956a` LUT3DBake | 16.2 | 8x8 | 0 | 2 | 0 | 0 |
| `682e3ecc` BatchCullBatchCSMeshlets | 21.6 | | 3 | 12 | 2 | yes |
| `05a5cd9c` BatchCullMeshlets | 27.1 | | 4 | 24 | 0 | 0 / 2 |
| `814e62c4` VecMatMulAligned | 27.1 | 4x64 | 1 | 8 | 9 | 0 |
| `151fe94a` | (2.2 ms) | 32 | 5 | 13 | 0 | 3 |
| `fa264909` | | 64 | 2 | 3 | 0 | 3 / 2 |

Per frame in the tail, resolve sites x binds: compute ~11.9k, vertex ~8.2k, mesh ~16.1k (36k resolves).

## 3. Does the data support the hypothesis? Only partly

Regression of us/bind on resolve-site count over the tail (`w144-ab/0-plain`, joined with the w47 grids):

| set | fit | r |
|---|---|---|
| all tail | 10.3 + 0.13 us x resolves | 0.18 |
| compute | 17.0 + 0.11 x res | 0.19 |
| graphics | 1.8 + 0.31 x res | 0.30 |
| compute, 1 group, us >= 2 | 11.3 + **1.24** us per resolve | 0.34 (n = 72) |
| compute, <= 4 groups | 20.9 + 0.29 | 0.17 |
| compute, <= 16 groups | 19.1 + 0.32 | 0.26 |

1-group kernels show ~1.2 us per resolve, one PCIe round trip each. Elsewhere the slope is weak and the fixed part (10-20 us)
dominates; a flat per-bind cost does not look like the chain. **So the chain is real and measurable on small kernels, but
statically it is not shown to be the tail's main cost.** G21 decides.

## 4. Gate G21 (`crates/victory-vulkan/src/gates/g21_table_chain.rs`, `g21_fixture.rs`)

The fixture reads the translated module itself (`g21_fixture::root_uses`: every constant `(slot, offset)` argument of the
resolve helpers) so each root slot gets a table of view records at every offset the kernel reads, and a data buffer for direct
slots. The guard is always in VRAM, as live, and padded to 238 ranges. Four placements of one dispatch:

| case | tables + records | data |
|---|---|---|
| `live` | host import | host import |
| `mirror` | VRAM (what the mirror builds) | host import |
| `chain-only` | host import | VRAM |
| `all-vram` | VRAM | VRAM |

`live - mirror` = what the mirror buys. `chain-only - all-vram` = the chain with data in VRAM. `all-vram` = translation and launch.
Each case runs `VICTORY_G21_REPS` (8) dependent dispatches between two timestamps with a compute barrier, median of
`VICTORY_G21_RUNS` (101), us per dispatch (reps=1: `VICTORY_G21_REPS=1`).

```sh
scripts/gpu env VICTORY_GATES=G21 \
  VICTORY_G14_SPV_CACHE=/home/desu/.cache/victory/cache/spirv-5838b3fa5ea2e85a-w32-fc788-sf3f-il \
  cargo nextest run -p victory-vulkan g21_table_chain --no-capture
# one kernel / more: VICTORY_G21_HASH=151fe94a551b2bbe,fa264909039d99a6   VICTORY_G21_GROUPS=64   VICTORY_G21_VIEW_KIB=1024
```

Default hashes: `11be6dc9afc5454b 93f414528560bb2d 682e3ecc7c05a276 05a5cd9cf95884a8 814e62c4f60efed3`. Read the `GATE G21` summary line:
`<hash> live= mirror= (saves X us = Y %) chain-only= all-vram=`. Data is xorshift noise: a kernel whose first loads send it
out early shows its prologue, which is what the gate is about. If `live` ~ `mirror` for all five, the hypothesis is dead
and the mirror below should stay off.

## 5. The mirror (`VICTORY_TABLE_MIRROR=1`, runtime, default off; no translator change, no warm)

- **Where.** `victory-vulkan/src/table_mirror.rs`: a `Class::Upload` heap of `65,536 slices x area` (128 MiB at the default
  2 KiB, `VICTORY_TABLE_MIRROR_AREA` = bytes per slice, clamped to 256..16384), zeroed, registered as one guard range (`sanitize::imported`).
  Each parameter slice owns the area at the same index, so the mirror's lifetime is the slice's (`claim_slice` / `slice_carry` rules;
  no new waits).
- **Publish** (`victory-gpu/src/list/table_mirror.rs`, called from `roots::write_and_record` after the stamp): for up to 4 table
  roots (<= 8 candidates) whose address is inside the resource heap, 32-byte aligned, readable and has a view record in its first
  four slots, the extent (last record before the first foreign word, or `table_fill::count_at`, <= 62 slots) is copied into the
  area, followed by a 64-byte zero pad (so a read past the extent sees zeros, not a neighbour's record), and the root word in
  the slice is rewritten to the copy (`vk::patch_slice`). A table that does not fit keeps its host address.
- **Revalidate** (`queue_issue::issue`, after `sanitize::flush_if_dirty`): per slice the submission carries, each copy's digest
  (`table_cache::write_gen_for` | `table_fill::fill_gen_at << 32`) is compared and a moved source is copied again; a slice of
  another lap is left alone (`table_mirror.stale_records`).
- **Correctness conditions.**
  1. The title writes a table after recording and before submit: covered if the write goes through a descriptor write or a
     `table_fill` note (both bump a generation). A raw title write with neither is not seen: the copy is stale until the title
     rewrites it through a hooked path. This is the same blind spot as the stamp's own caches.
  2. Tables the GPU writes are not mirrored (record-time copy cannot see them); only heap-range tables are.
  3. A list executed twice carries the same slice twice: both runs read the same copy (as they read the same host table today).
  4. The mirror is not part of the stamp: the stamp words still sit in the title's table; only the root pointer moves.
  5. `publish_with` (mesh path) is not mirrored; > 4 tables per slice or tables > 62 slots keep host addresses.
- **Cost.** 128 MiB VRAM, ~1-8 us CPU per table (~5k tables/frame = 5-40 ms of CPU across the job threads). Counters
  `table_mirror.{published,tables,bytes,not_table,over_budget,outside_heap,unreadable,refreshed,stale_records}`.
- **Tests (CPU).** `cargo nextest run -p victory-vulkan table_mirror g21` (7 + 4) and `-p victory-gpu table_mirror` (8): extent,
  copy, zero pad, no-fit, second lap, patch rewrites only the named root words, revalidate on a moved digest / unchanged /
  other lap / unreadable, heap and cap selection, SPIR-V root-use parser.

## 6. Expected gain (unproven)

Upper bound = (PCIe 1.2 us - VRAM 0.45 us) x resolve executions on the critical path. If every one of the ~36k resolves a frame
sat on it that is up to ~8-11 ms of the 66 ms GPU/frame; the regression says most do not, so the honest range is **2-6 ms/frame GPU**,
with CPU cost of the copy counted against it. Live A/B once G21 shows `live - mirror` >= 2 us on the 1-group kernels:

```sh
HEAVY_EXCLUSIVE=1 scripts/heavy scripts/gpu ./target/release/victory-soak --ab-live 'plain,VICTORY_TABLE_MIRROR=1' ...
```

No warm is needed (runtime switch). Compare `perf gpu` totals and the tail lines, and `table_mirror.*` counters.
