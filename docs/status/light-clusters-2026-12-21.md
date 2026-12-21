# CS_ComputeDerivedLightClusters (`fa264909`): 2.64 ms/frame of PCIe, and the edge caps that kept it there (2026-12-21)

Branch `t3/4e3ffe93`. CPU-only: nothing here ran on the device. Read from `target/loop/w222-depth-export/` (w222, 15.1 fps, GPU-bound 84 %, 55.1 ms GPU/frame;
`report.txt` `perf gpu`/`tax`, `run-1-1.log`), the console disassembly (`VICTORY_SHADER_ONLY=fa264909039d99a6 victory shader-info --disasm shaders.rpf`) and the
`[VIEWS]` block of `w47-diag/frame-dump.txt` (the same program, same table layout).

## 1. What the program is, and where its time goes

Console program `deferred_tiled:CS_ComputeDerivedLightClusters_32ec0bd7_Wrapped`: 40 RDNA2 instructions, 64 threads/group, one thread per element;
dispatch 23,400 x 1 x 1 = 1,497,600 threads, once a frame. Translated: 1,040 SPIR-V instructions (26x, mostly the pointer guard and three view resolves), 0 loops,
0 hot calls. In C: `i = group * 64 + lane; r = i % 13; out[i] = r == 0 ? A[i] : A[i] & mask[r - 1]`. 13 words per cluster = 1 header word + 12 light masks.

| operand | console slot | view (w47 `[VIEWS]`, same layout in w222) | size |
|---|---|---|---|
| `A`, read per thread | SRV `table0+0xe0` (`buffer_load_format_x`) | `0x734dab6a10`, stride 4 | 5,990,400 B |
| `mask`, read by lanes with `i % 13 != 0` | SRV `table1+0x0` | `0x734c42e8b0`, 12 dwords | 48 B |
| `B`, written per thread | UAV `table1+0x20` (`buffer_store_format_xyzw`) | `0x734e06d210`, stride 4 | 5,990,400 B |

So the kernel is a 6 MB read plus a 6 MB write with no ALU. **The `0xf5xxxxxx+480` and 2 MiB `0x73...+2097152` reads of the task description are not its
operands**: `placement-kernel|` lists every view of the dispatch's two root tables (the same dispatch also has `LIKELY_NEIGHBOR` UAVs of 3,072 and 187,200 B and
unused SRVs of 3,072, 4,100, 6,144 B...). The program names three resources (`UsedResource`: Srv table0+56 dw, Srv table1+0, Uav table1+8 dw); the 480 B and 2 MiB
views are other slots of the title's tables, never touched by this program. (The `0xf5...+480` address moves every frame, which is why it was logged 40 times.)

Cost by placement, measured:

| `A` and `B` | ms/dispatch | source |
|---|---|---|
| host imports (PCIe) | 4.07-4.12 | w222 windows 01:56:59 .. 01:57:24, w137, w131 (3.9-4.7 in every window) |
| VRAM (g14_real, all views VRAM) | 0.046 | `top10-kernel-costs-2026-12-19.md` |
| both VRAM shadows, `mask` still host | **0.11** | w222 last window (01:57:29-34, `12.2 ms x112`) |

The PCIe price is plain: 12 MB in 4.1 ms is 2.9 GB/s, tag-limited 128-byte read round trips plus posted writes of a 1.5 M-thread streaming kernel. Nothing in the
translated code cuts it: the data bytes are read once, and the 0.11 ms with `mask` still on the host shows the per-warp table/mask reads are not the cost. There is
no translation lever worth a re-warm; the lever is placement.

## 2. Why the placement did not hold: the edge caps

`A`, `B` (and `0x734e623a10+187200`) are three back-to-back GPU-only ranges of one allocation. They are not tile-promotable (their first/last 64 KiB pages are shared with
indirect-args and CPU data: `reason=indirect_args` / `unpromoted_other`), which is what VRAM shadows (`VICTORY_VRAM_SHADOW`, default on) are for, and w222 did shadow them.
What took them back to host memory was the shadow's edge policy (`edge.rs`: 8 adoptions per shadow, 64 changed runs per check):

| UTC | range | event |
|---|---|---|
| 01:57:01.6 / :02.97 | `A`, `B` | shadowed |
| 01:57:03.68 | `B` | edge change **183 runs** (232 bytes): `adopt=false`, `went home cause=EdgeWrite ban=true` |
| 01:57:08.26 | `A` | 9th change (`adopted_before=8` = the cap): home, ban |
| 01:57:08.0 | `B` | ban ended (4 s), shadowed again :09.0 |
| 01:57:09.35 | `B` | **118 runs** > 64: home again, second ban waits 16 s |
| 01:57:13.1 / :14.3 | `A` | ban ended, shadowed |
| 01:57:26.7 / :27.9 | `B` | ban ended (strike 2), shadowed for the rest of the run |

`B` was a host import from :03.7 to :27.9 (24 s) and `A` from :08.3 to :14.3; the kernel was 4.07-4.12 ms in every window until :24, 2.2 at :29 and 0.11 at :34.
The run's steady window (second half) averaged **2.64 ms/frame**. Counters: `vram_shadow.edge.changes 31, adopted 20, home 11, over_cap 1`, `demoted.edge_write 11`,
`vram_shadow.banned 6`, `ban_retried 15`.

The changed edge bytes are not a CPU rewrite: `first_at=4`, then 420, 1460 (= 4 + 416 k, dword index 1 mod 13), one byte of a mask word per run, values `7d 3d 1f 3f 5f 4d 5d`,
`new=3d00 shadow=7d01` (the host copy holds the *newer* mask). The edges are the first 1,520 B and last 528 B of the 5.99 MB range (the partial 4 KiB page shared with a
neighbour; `A.start + A.len == B.start`). So a writer of this kernel family stores cluster masks into the host copy of the edge bytes while the shadow serves the rest. Which one (a table
slot the title copied without a restamp, or a list recorded before the shadow and issued after it) is **not proven on the CPU**. What is clear is the direction: the host value is the newer one, so
adopting it into the shadow (what `edge.rs` does) is right for GPU scratch, and the two caps (8, 64) only exist to catch a CPU rewrite of a range the CPU owns (w137: `guest-26` clearing 2 MiB of recycled scratch).

## 3. Change: `VICTORY_SHADOW_SCRATCH` (default on, `=0` = old; runtime only, no warm, no re-translation)

`phys/vram_shadow/scratch.rs`:

- A dispatch of a program in `VICTORY_SHADOW_SCRATCH_KERNELS` (default `fa264909`) **marks** every UAV extent it writes of shadow size (`min_bytes()` = 256 KiB .. `max_bytes()` = 64 MiB) as scratch
  (`scratch::note`, called from `taint::on_dispatch` next to `note_ranges`; one hash probe per call once a frame has answered for that list and range set; the program name needs the list->shader map, which
  `note_compute_pipeline` now also fills when the preset is on, as it already does under `VICTORY_REPAIR_SMALL_STAMP`).
- A shadow created over a marked range has `Shadow::scratch = true`; its edge check takes **4096 adoptions** and **4096 runs** per change (`VICTORY_SHADOW_SCRATCH_EDGE_MAX`, `_RUNS`) instead of 8 / 64.
  `limits_with` never lowers a shadow's own limits.
- Unchanged on purpose: a CPU touch of the trapped interior, a straddling view, a remap, a CPU read of GPU results, a hard ban and a range no listed kernel writes (8 / 64 as before). The adoption writes exactly the changed
  runs; the baseline follows the host; each adoption is one small transfer-queue upload per 250 ms tick that saw a change.
- Log: `VICTORY_SHADOW_SCRATCH: shadows over the ranges these programs write keep their edge adoptions` (once), the `edge bytes changed` lines gain `scratch=true|false`. Counters `vram_shadow.scratch.{marked,shadows}`.

Known price, same as `edge.rs`: a consumer that reads the first ~29 / last ~10 clusters of the grid through the shadow in the tick before their bytes are adopted sees the previous frame's mask (one 250 ms tick at most);
and a host-edge store of exactly the baseline value is invisible. The in-flight-list question above would be a bigger fix and is left open.

## 4. Tests (`cargo nextest run -p victory-gpu --release`: 1717 passed, was 1709)

`phys::vram_shadow::tests_edge` (model: `World.edge_limits`, default unbounded cap and 64 runs as before): the w222 `B` event (183 runs: home under the default, adopted with the scratch limits, untouched bytes keep the shadow's
truth, `assert_coherent`), the w222 `A` event (9th change: home at cap 8, 100 changes adopted at the scratch cap), the scratch shadow still goes home on a CPU read of its interior and past its caps (4 runs ok, 5 not).
`scratch::tests`: default kernel list and parsing; `limits_with` raises and never lowers; marks are exact `(start, len)`, bounded at 256. `scratch::tests_note`: a dispatch of `fa264909` marks both 5.99 MB UAVs and not a 3 KiB one,
another program's dispatch of the same ranges does not (and its memoised answer does not answer for the other list), nothing below `min_bytes()`/above `max_bytes()`/at an address under 64 KiB is marked.

## 5. Expected effect and what to read

`fa264909` 2.64 -> ~0.1 ms/frame (-2.5 ms of 55.1 GPU ms/frame, 4.6 %) if `A` and `B` stay shadowed from their first shadow (~3 s into the world) as `B` and `A` did after :27.9 in w222. GPU-bound, so
frame time follows.

Read in the next load: `rg 'edge bytes changed' run-*.log` (expect `scratch=true`, `adopt=true`, growing `adopted_before`, no `went home ... cause=EdgeWrite` for `0x734dab6a10`/`0x734e06d210`-class ranges),
`vram_shadow.scratch.*`, `vram_shadow.edge.{adopted,home,over_cap}` (home should drop by the two 5.99 MB ranges), `perf gpu` `fa264909` ms/bind in every window (0.05-0.12 from the first shadowed window), `placement-kernel|fa264909...|W|` lines
reading `shadow` and staying there. A wrong picture in the top-left / bottom-right screen tiles' light lists (the edge clusters) is the one thing to look at: `VICTORY_SHADOW_SCRATCH=0` is the one switch back.
Unchanged by this change and not looked at: why the host edge copy is written at all (name the writer with `VICTORY_PLACEMENT_RANGES=0x734dab6a10+1520` and the stamp trace), the `mask` SRV staying host (0.11 ms with it), the 187,200 B range (not an operand).

## 6. w224: the shadows lived, the dispatch did not read them (CPU analysis, 2026-12-21)

w224 (`target/loop/w224-scratch`, first load with `VICTORY_SHADOW_SCRATCH`): both 5.99 MB shadows were made (`B` 45.012, `A` 45.927), never went home, never banned (`vram_shadow.edge.home` 6, all other ranges),
and `fa264909` was 1.87 ms/bind in the window they were made and 3.98-4.26 ms/bind in every window after. The two 47.5 s `Overlap` verdicts are re-attempts over ranges that are already shadows (`attempts.overlap` 5054), harmless.
In w222 one host operand of either was enough to keep the kernel at 4.07 ms (A shadow + B host = both host = 4.07), so **a single operand stamped with a host address explains the whole number**.

**What the log proves and what it does not.** `serves()`, the `placement-kernel` census and `vram_shadow.live` all read the *shadow table* (`PUBLISHED`). The stamp reads the *import table* (`IMPORTS`), through a window `devmem_publish` entered. Nothing
compares the two, so "`shadow` in the census" is not evidence for "stamped with the shadow". The edge-change lines (real GPU stores to the host copy of the edge pages, from 47.43 on) say some writer used a host address for those bytes after the shadow was live.
**The exact displacing event is not in the log** (no `stamp room:` line names A or B, `clamped_short` is 4 in the whole run), so the cause below is the one the code allows and a test proves, not one observed.

**Mechanism (proved on the table, `tests_scratch_window`).** A shadow's interior whole pages are `PROT_NONE`; the head and tail edge pages (here A's first 0x5f0 bytes, B's last 0xf10) are shared with CPU neighbours and mapped. `register_import`
(a host import: `import_at`'s chunk at a VMA start, `import_span` growth, `stamp_fill`'s windows) does `all.insert(base..end, ..)` over **whatever it overlaps, windows included**. A neighbour's import over an edge page rewrites that part of
the window to a host address: `window_state` -> `Displaced`, `device_room(B)` falls from 5,990,400 to the page boundary, `device_address_of(B.end - 1)` is the host's, and the next stamp of a view over that range writes a host address or a clamped length
while `serves()` still answers "shadow". Nothing re-entered the window until the shadow went home, which these never did. (`import.cause.span_grow` 32 / 3.5 GB and `stamp_fill.span_whole` 2,153 / 3.59 GB in w224 are the importers that could.)

**Fix (default for scratch shadows; `VICTORY_SHADOW_SCRATCH=0` = old, `VICTORY_SHADOW_WINDOW_KEEP=0` off, `=all` every shadow).** The 250 ms tick (`vram_shadow/window.rs`, after the edge reconcile, no gate held, table taken with `try_read`) reads each live shadow older than 1 s against the
import table (`resource/window_check.rs`: every byte maps into the shadow buffer at the shadow's own offset). A displaced window is entered again with `devmem_republish` (= `devmem_publish` without `window_restore::capture`, so the cut recorded at creation
stays the good one and a later home restores the host import, not the neighbour: tested), which also tells `heap_roots` so slots stamped from the host address are stamped again; a demotion racing it is re-checked and its window retracted.

**Diagnostics (read these first in the next load).**

| counter / line | meaning |
|---|---|
| `vram_shadow.scratch.audited` | table slots over a marked range seen at the flush of every `fa264909` dispatch (`list/roots/scratch_audit.rs`, up to 64 slots a table) |
| `vram_shadow.scratch.served` | slot stamped with the live shadow's address. Should be ~all of `audited` (2 per dispatch) |
| `vram_shadow.scratch.host` | slot not served, **and the import table no longer answers the shadow at the range**: a window overwritten |
| `vram_shadow.scratch.host_stale` | slot not served while the table answers the shadow: a stamp cache / copied slot is the cause, not the table |
| `vram_shadow.scratch.no_shadow` | no live shadow over exactly that range at that time (before creation, or after a home) |
| `scratch-audit|frame=..|host=..+len|stamped=..|shadow=..|table=..|class=..|window=..` | first 12 of each non-served class, with the table walk (`window=Some(Displaced{at,by})`) |
| `vram_shadow.window.{checks,lost,lost_gap,lost_bytes,republished,gone_meanwhile,busy}` + log `a host import overwrote a live shadow's window; entering it again` (first 24; names the displacing entry) | the self-heal; `lost` > 0 proves the mechanism live |

Reading: `host` > 0 and `window.lost` > 0 = the mechanism above (fix should show `fa264909` falling to ~0.1 ms/bind after the first republish); `host_stale` > 0 = the stamp caches (`stamp_memo`, `stamp_witness`, `table_shared`) keep an old address and this fix does
nothing for it: dump that slot's record with the line's `stamped`/`table` and look at the generation (`gens_now`) next; `no_shadow` dominant = the shadow is not live at record time (a home that the log missed).

**Tests** (`phys::vram_shadow::tests_scratch_window`, 5; `cargo nextest run -p victory-gpu`: 1730 passed): the w224 layout (A, B 5,990,400 at `0x734dab6a10` / `0x734e06d210`-class offsets, 64 MiB host chunk) with a neighbour import over the tail / head edge page -> `Displaced`, room cut, host address at the last byte, republish
-> `Whole`, room 5,990,400, neighbour keeps its own address; one operand displaced while the other is whole; restore after republish gives the host import; the walk names gaps, a wrong buffer and a 16-byte-shifted tail (equal adjacent values merge in `rangemap`: not displaced); `classify`.
Runtime-only change: no translator edit, no warm.
