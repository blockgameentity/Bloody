# Scattering / SSS / tiled-setup computes: exec-mask and register traffic (CPU only, 2026-12-22)

Kernels: w232's modules (`spirv-6b1c94fab81e5fd3-w32-fc788-sf3f-il`). No GPU run. **Result: no code change.** Nothing found in
exec-mask, control-flow or register traffic reaches the swarm's 0.3 ms/frame bar.

## The specimen, `4f426e1f` (CS_SSSPrefilterHalf, 0.75 ms; 846 console instructions, 4715 by `tax`)

It has no hot loop, so the whole module runs once per thread. Instructions of the entry function (labels included, 5140):

| category | count | share | console counterpart, and what the driver does with it |
|---|---:|---:|---|
| arithmetic, compares, selects | 1500 | 29 % | mostly real work; includes masked register writes as `OpSelect`, format conversions, image int/float arms |
| register variable load/store | 755 | 15 % | none: registers are `Function` variables. Removed by the driver's mem2reg |
| control flow, phi | 675 | 13 % | one selection per guarded run; `BranchConditional %false` stands for untaken `s_cbranch_execz` |
| exec chain `OpLogicalAnd` | 649 | 13 % | the console has EXEC. **Real code, unless the driver reassociates** (see below) |
| bitcasts, labels, composites, access chains | 1206 | 23 % | none; no code |
| bool<->int of lane masks | 196 | 4 % | none; a mask kept as 0/1 int. Expected to fold |
| descriptor VIEW decode | 43 | 1 % | the console's descriptor is used as is |
| image access, global loads | 66 | 1 % | console: 23 `s_load`/`s_buffer_load`, 10 image instructions |
| table bounds guard, guard calls | 34 | 1 % | none |
| wave / barrier / atomic | 16 | 0.3 % | 8 `OpControlBarrier` against 5 `s_barrier`: the extra 3 are the wave64 exchange on a 32-lane host |

## The family

* **Hot loops**: 0 helper calls. `e93df671` 30.1k lines / 449 global loads per trip, `30c0886e` and `390928c0` 12.9k / 244,
  `276aff95` 7.7k / 143. The console loads x8/x16 where we load two or four `v4int`, so most of the count is width.
* **Time-weighted over the top 150 computes of w232** (by static count, not executed count): legacy-multiply zero tests are
  the largest translation-only arithmetic (~5-7 %); `LogicalAnd` is ~3 %; table bounds checks 0.4 %.
* **Repeated root-table loads**: `30c0886e` 110 loads of 80 addresses, `e93df671` 100 of 78 (static). They are cheap repeats of one
  descriptor, each behind the same bounds branch. Not measured as worth anything.
* **Wave64 emulation**: barriers, ours against console: `f3e2d16a` 26 / 0, `9c6a0916` 17 / 0, `8a807bf7` 4 / 0. They come from
  lane reads that cross the two host subgroups (`v_readlane_b32 ..., 32`). Reads of one source at lanes 0 and 32, and runs of
  lane-32 reads of different registers, look batchable into one exchange. Not built: cost unmeasured, expected well under 0.3 ms.

## Tried and reverted: shared-prefix exec chains

A guard after k `v_cmpx` is the AND of k literals, emitted right-nested, so each guard rebuilds the whole chain (quadratic).
A left fold from the oldest atom with a per-block `(prefix, literal)` memo (`lanes.rs`) was built and tested (24-step `v_cmpx`
chain: same `v2` as before for six inputs on the simulator, under a third of the ANDs).

On real kernels (13 translated, all pass `spirv-val`), old -> new:

* `LogicalAnd`: `4f426e1f` 661 -> 603, `e72257ea` 2004 -> 1953, `5c2aea34` 1604 -> 1559, others 0-7. Effective instructions -1.6 % at best
  (`f3e2d16a` -2.9 %, with the regression below).
* **`f3e2d16a` got worse**: global loads 68 -> 95, largest loop 3636 lines / 0 loads -> 4240 / 32. The old side is deterministic
  (two runs). Cause not found.
* Why so little: in a real program every `v_cmpx` + `s_cbranch_execz` ends a console block, and `flow.rs` clears the diagram memo
  per block, so each prefix is rebuilt. The hand test had one block.

Getting the rest needs the `and` memo to survive into blocks dominated by the previous one (the values are SSA, so only dominance
matters). An estimate from the SPIR-V: ~580 of 661 ANDs in `4f426e1f`, about 10 % of its real instructions, **<= 0.1 ms/frame**.
The driver may already handle predicate ANDs cheaply; `sass_insts` of `4f426e1f` would tell.

## Next cuts, outside this area

Legacy-multiply zero tests (`legacy-mul-facts-2026-12-19.md`: at the exact floor) and the image int/float and array/2D arms
(typed formats and sampling). To rank them for this family, `victory shader-stats 4f426e1f77fd88be e93df6716fe499af 8e2d50089bcc03b5
30c0886eacc6b1a1 --dump <dir>` (GPU) gives SASS size and registers.
