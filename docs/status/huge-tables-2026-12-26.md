# Hot tables on 2 MiB pages, `VICTORY_HUGE_TABLES=1` (2026-12-26)

Off by default, runtime, no warm. Bench and unit tests only: never run with the title.

## What finished runs hold (measured, `smaps.t60.*`)

| run | RSS | on 2 MiB entries | of it XMem memfd |
|---|---|---|---|
| w348 | 24.4 GiB | 874 MiB | 558 MiB |
| w354 | 24.6 GiB | 652 MiB | 362 MiB |
| w357 | 21.1 GiB | 58 MiB | 52 MiB |
| w358 | 20.3 GiB | 86 MiB | 66 MiB |
| w359 | 23.9 GiB | 156 MiB | 70 MiB |
| w360 | 25.0 GiB | 34 MiB | 30 MiB |
| w361 (90 s) | 13 GiB PSS | 102 MiB | 68 MiB |

(RSS counts aliased memfd views twice.) So 0.1-3.5 % is huge, and how much differs by run: the machine has few free 2 MiB blocks.

## Why (proved from the code and `profile-maps.txt`)

- The advice is given at `mmap`, before the first touch. What fails is alignment, and the supply of free blocks.
- w360: 18.9 GiB of memfd views have address = file offset modulo 2 MiB, 16.3 GiB do not and can never have a 2 MiB entry. Arenas are
  placed on 64 KiB (`range::mmap_in_range`), for example 0x732d500000, 2.2 GiB. 64 KiB scatter maps and tile `mprotect`s split the rest.
- Our own arrays come from mimalloc without advice; the statics are `.bss`, 66 MiB of which ~10 MiB is resident.
- The title's 32-bit arena is one memfd in five views. The descriptor heap 0xf4700000..0xf6d00000 (which holds the root tables) is
  congruent; its 1 MiB piece at 0xf5100000 had no advice (under 2 MiB), which split the block of the root tables at
  0xf5100000/0xf511de00. 0xf6d00000..0x100000000 (147 MiB) is 1 MiB off and cannot be huge.

99 % of the stamped buffer and constant views name memory below 4 GiB (w361, `title_addr.why.low.*`), so that arena comes first.

## What a slot can save (measured, `bench_huge_tables`, release, machine load ~45)

Read-only model of a memo hit: four dependent loads in tables of the live sizes, after the slot's own bytes, 8 slots a table. The
same addresses on every side, slowest 5 % left out. Mean ns a slot, 30,000 / 2,000 distinct records:

| read between two tables | 4 KiB pages | tables, less the memo | + title arena (= the switch) | all our tables, title on 4 KiB |
|---|---|---|---|---|
| nothing | 131 / 143 | 129 / 139 | 120 / 130 | 128 / 136 |
| 256 KiB | 154 / 246 | 145 / 200 | 132 / 188 | 141 / 186 |
| 4 MiB | 337 / 245 | 236 / 187 | 220 / 174 | 201 / 163 |
| 16 MiB, a line a page | 294 / 155 | 218 / 144 | 203 / 131 | 190 / 138 |

So the switch saves 11-117 ns a slot (8-35 %), and the per-thread stamp memo, which it does not cover, up to 35 ns more. The bench is not
the live 570-750 ns: the rest of that is not page walks as far as this shows.

## The switch

- `victory_core::huge`: `MADV_COLLAPSE` per 2 MiB block. Plain advice does not help a table that was touched already. A refused
  block keeps its small pages, contents and address. `huge-tables` (a thread) retries five times, 3 s apart.
- Covered: the recent root tables' array (4.5 MiB) and the `.bss` less the GPU-write book and the stage histograms (~20 MiB).
- The 32-bit arena (`xmem/low_arena.rs`): both parts lie in one file at offsets that no base address fits, so pages never shown yet move to a
  new file as they are first shown. No copy. Such an allocation (16-256 MiB) is not imported ahead of use, as that pins small pages; the import
  happens at first use instead. The collapse runs once, on the title's thread, at the map: one try a block.
- Resident memory (inferred, not measured live): at most ~20 MiB for our tables and statics; ~0 for the arena, whose 185 MiB a GPU import pins anyway.

## Not covered

- The 96 MiB table store: with the recent array on it holds ~16k entries, so huge pages would add up to 96 MiB for little.
- The per-thread stamp memo (2 MiB a thread) and its shared level (12.5 MiB): `stamp_memo*.rs` is being edited elsewhere.
  Patch: `vec![[EMPTY; 2]; ..]` / `Vec::with_capacity(n)` -> memory from `victory_core::huge` filled with `EMPTY` (not all zero: `gens`).
- Big arenas on 2 MiB boundaries (`mmap_in_range`): would make 16 GiB of views eligible, at an unbounded resident cost.

## First load

`scripts/load <name> VICTORY_HUGE_TABLES=1`. Read `huge_tables.blocks_made` against `blocks_asked` (~100), `smaps.t60.huge.low4g_kb` (want ~180,000),
`huge.statics_kb`, the log lines `huge tables:` (`ms` = boot time spent), then `t.table_stamp.all.sum_us` / `.count` (w360: 4.6 us).
