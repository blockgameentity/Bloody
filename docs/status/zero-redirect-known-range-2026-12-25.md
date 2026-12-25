# Fewer instructions a kernel: zero redirect, known ranges, two switches turned on (2026-12-25)

All keyed (a change needs a warm), all in `post_licm.rs::finish`.

| switch | default | what |
|---|---|---|
| `VICTORY_ZERO_REDIRECT` (`_MIN`, 4 dwords) | on | A refused load reads the guard table's always-zero page instead of selecting each loaded word against 0. One select on the address replaces N on the data. |
| `VICTORY_KNOWN_RANGE` | on | Unsigned intervals of 32-bit values from their definitions (invocation ids, masks, shifts). Compares they decide, and masks and minimums that change nothing, are removed. |
| `VICTORY_SPILL_LANES` | off -> on | Also a correctness fix: `ffdf73bd` reads inactive lanes without it (archdiff, seeds 7-9: match with it). |
| `VICTORY_IMAGE_QUERY_NESTED` | off -> on | |

The zero page is part of the published guard table (`guard_flat::ZEROS_AT`, 4 KiB..64 KiB after the header), and the publisher writes
the zeros. A device that cannot open the guard now stops the run: a redirected load has nowhere to go without it.

## Measured

- **Machine code (25 heavy kernels, weighted by their GPU time, driver statistics):** zero redirect -4.6 %, known ranges a further -0.6 %
  (`225f7456` TAA2_Resolve -9.5 %, `fdec2a4f` -5.4 %; `f2a28c4c` +1.5 % with 128 -> 96 registers), the two switches a further -2.1 %
  (`3036945a` -22 %). Code size is not time.
- **Load `w307-ranges`:** no Xid, 0 refused pipelines, 0 refused accesses, picture at 100 s right. 35.1 ms/frame over its window against 34.4 of
  `w306-counters`; at the same scene (`scripts/scene-diff`) -9.0 % (quartiles -21 .. -6). One load a side, and **this load is marked
  SPEED VOID** (9,747 reclaim stalls): not a proof of a gain.
- 902 of 2,707 cached modules through `spirv-val`: 886 valid, 16 skipped for size, 0 invalid. The five suites pass (4,851 tests) with the two new
  passes; after the two default flips only the emitter suite was run again (1,070 pass).

## Priced on the same kernels and left off

`SMEM_WHOLE` -1.3 % (inexact for a load across the end of a view), `LANE_EXACT_LOOPS` -1.0 % (+13 % on `298a2e62`), `COMPUTE_OPT`,
`DEAD_BRANCHES_ALL`, `PTR_PAGEDIR` ~-0.7 % (only `3036945a`, registers 168 -> 255), `LICM_VARS=1` -0.4 %, `LICM_REGS=160` -0.3 %. Worse:
`LANE_XCHG` +2.7 %, `ELEMS_DIV` +1.7 %, `TYPED_BRANCH` +0.8 %, `RESOLVE_LICM` +0.4 %, `ZERO_REGS` +0.2 %. No change: `EXACT_REGIONS`, `GVN_LATE`,
`MACHINE_BUDGET`, `GUARD_INLINE_BUDGET`, `TEX_FEEDBACK`, `SPIRV_MEM2REG`, `TYPED_LOAD/STORE_R8`.

## Where GPU time goes (w305, timestamps)

Compute 67 %, draws 31 %. ~2,200 commands a frame at 9.6 us; 626 barriers ~0.7 ms; 182 indirect clamps ~0.8 ms (they guard against group
counts that hang the card). By length of a command, compute time is spread evenly from under 20 us to over 300 us: no single target is left.
