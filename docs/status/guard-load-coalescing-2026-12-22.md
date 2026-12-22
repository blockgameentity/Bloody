# Guard calls and loads in the GI / screen-probe kernels (2026-12-22): one LICM bug, no new pass

CPU only, wave 32, `cs_dump` / `stage_dump` + `spirv-dis`, on `794b9c97` (later `main` commits were not recounted). Static
counts: "per trip" is the body of the hottest loop as written, not what a lane executes. No code is committed from this branch.

## Cause in ActivateRays

`licm.rs` ran `licm_dedup::rewritten` over every instruction of the module. An `OpConstant` whose *literal* equalled the id of
a replaced call (ActivateRays: value 107024) made the rewrite refuse, and the whole hoist round was dropped. 131 invariant
`resolve_table_bounds_root` calls (101 with identical arguments) stayed in the hot loop and were inlined there.

`t3/typed-format-census` found and fixed the same bug independently (`VICTORY_LICM_LITERALS`, default on, `=0` old, keyed).
My fix was equivalent for this case and is discarded; **that branch owns `licm.rs`, `licm_dedup.rs`, `tests_licm_dedup.rs`
and the key lists**. Its hunks were uncommitted when these numbers were taken (applied verbatim: 28 `licm` tests pass, the
12 dumped modules pass `spirv-val`). Merge that branch to get the result below.

## Before (`VICTORY_LICM_LITERALS=0`) -> after

Calls / global loads / instructions of the entry function; `hot` = the hottest loop.

| kernel | main before | main after | hot before | hot after |
|---|---|---|---|---|
| `19f092b5` ActivateRays | 468 / 1584 / 70594 | 481 / 621 / 54576 | 232 / 800 / 31909 | 232 / 280 / 23092 |
| `5f4a8014` FinalGather | 29 / 121 / 7241 | same | 0 / 8 / 552 | same |
| `edd83d08` RayMiss | 102 / 854 / 39749 | same | 0 / 27 / 2294 | same |
| `52ca6a87` RegisterAllocationRequests | 13 / 11 / 1497 | same | no hot loop | |
| `8c496945` TemporalResolve | 16 / 123 / 6454 | same | no hot loop | |
| `ffdf73bd` Inject | 30 / 212 / 12041 | same | 0 / 9 / 932 | same |
| `7de70a3e` TraceRays | 56 / 368 / 22914 | same | 0 / 76 / 3326 | same |
| `3f425c44` shader bins | 11 / 10 / 1209 | same | no hot loop | |
| `40c2f696` shader bins | 11 / 6 / 581 | same | no hot loop | |

ActivateRays SPIR-V: 1,437,324 -> 1,119,252 B. No other module changed size. No archive-wide count was taken here.

**ms/frame: not measured, and I do not have a basis for a figure.** ActivateRays is 1.64 ms/frame; how many of the hoisted
resolves a lane executed per trip is unknown.

## Why no grouping / reuse / vector-load pass

- Buffer accesses are already one inline bound compare each and vectorise up to 4 dwords (`view_direct.rs`).
- ActivateRays' remaining 232 hot-loop calls are almost all `typed_ld`, on the branch taken only for a non-zero format code.
- RayMiss and FinalGather have no call in the hot loop. With the guard off their entry functions are 11 % and 9 % smaller;
  applied to 0.69 and 0.82 ms that is about 0.07 ms each even if all of it were removable. Below the 0.3 ms bar.
  (`VICTORY_PTR_CHECK=0` takes a different access path, so it bounds instructions, not loads.)

## Graphics: `af41f5f8` (depth-prepass MS), `3e15e653` (its PS), `7989d90b` (light-proxy PS)

The LICM fix changes none of them (identical sizes). Entry function, default -> guard off: MS 12975 -> 10545 instructions,
PS 209 -> 159, light proxy 73700 -> 60144. Hot loops: MS 0 calls / 14 loads, light proxy 0 calls / 35 loads.

### Design (not built): root reach stamped by the CPU once per draw

In-shader hoisting cannot do anything once per *draw*; only the runtime can.

- **What is safe to precompute:** `reach(root)` of a root parameter. **Not** a view record's address, length or reach: a
  restamp can change the record while the draw runs (`table_reach.rs`).
- **Runtime:** when `write_slice` writes a draw's parameter block, also write `reach(value)` (`u32`, saturated) for each root
  pointer slot the pipeline's translation asks for, computed against the current `sanitize::table()`.
- **Emitter:** `ptr_check_root_reach(slot)` becomes `r = block.reach[slot]; r != 0 ? r : <search as now>`. Keyed switch,
  `=0` = old; the slice layout and the key lists change with it.
- **Safety:** a retired import stays listed until the command lists recorded before it have finished (`remap.rs`), so a
  stamped reach cannot admit freed memory.
- **Not exact:** the table is republished while the GPU runs. An import added between record and execution that *extends*
  the root's range makes the stamped reach smaller than today's: an access past the old end would read zero. Making that
  exact needs a fallback compare at every access, which gives back most of the saving.
- **Saving:** one table-header read and hot-pair test per root per invocation. `3e15` also calls `ptr_check_reach` on the
  view address, which still reads the header; if the driver already shares those loads the gain is close to zero.

**Do not build before measuring.** `PS_LinearDepthOpaque` is 2.9 ms/frame and it is not known whether the pass is vertex- or
pixel-bound (`graphics-2026-12-22.md`). First: `victory shader-stats --graphics` on the three, then a live
`--ab-live 'VICTORY_PTR_CHECK=0'` for the upper bound.

## Not proved

- No equivalence (archdiff) run of the LICM change here; it belongs with the owning branch.
- No GPU number. To get one: `--ab-live 'VICTORY_LICM_LITERALS=0'` (keyed, one warm per side), read `19f092b5` ms/bind, or
  offline `victory shader-stats 19f092b5c239b260` per side for SASS and spills.

## Next cut

ActivateRays' cold `typed_ld` sites (232 in the hot loop): shrink or share them if `shader-stats` shows the kernel is
register- or spill-bound. Unmeasured until then.
