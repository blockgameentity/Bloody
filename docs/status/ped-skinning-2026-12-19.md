# CS_PedStandardSkinning_*: where the time goes, and `VICTORY_RESOLVE_SPECULATE` (2026-12-19, CPU only)

Kernels (w88 plain, ms/frame): `d296ec86` `_0` 5.14 (2.4 binds, 2.2 ms/bind), `8df13f17` `_9` 0.98, `120d1285` `_8` 0.83,
`a6e9e407` `_1` 0.78, `f4dabcf4` `_3` 0.7 (x28 binds), plus `_2 _4 _5 _6 _7 _10 _11 _12`.

## What the kernels are

- Native wave32 (`threads: [32,1,1]`, `v_cmpx ... exec_lo`): no wave64-on-wave32 emulation applies. One thread = one vertex
  (`v0 = group.x * 32 + lane`; `v_cmpx_gt_u32 exec_lo, s22, v0` against the job's vertex count). No loop; one back-edge in the
  whole module is the guard's binary search.
- Work is many small dispatches: per frame dump (`w47-diag`, `b72`, `w42-pic`) `_0` is 60-110 dispatches of 1-235 groups (median ~20
  groups = 640 vertices), `_9` 10-20 dispatches of 50-340 groups. A `ms/bind` therefore spans dozens of dependent dispatches.
- Views (`w45-views` `[VIEWS]`, pool run): 4 SRVs in host RAM (0.96 / 1.0 / 1.3 / 43 MB: matrix palette stride 48, vertex/blend streams),
  2 UAV outputs (26 MB, 52 MB: `+0x300` / `+0x320`, picked per job by bits 24-25 of the job word `s21`, CBV `b7` +0x34), CBV 96 B,
  all CPU-written inputs. Bytes per dispatch are < 1 MB (640 vertices x ~100 B): **not bandwidth, latency**. Pool/host placement of
  the UAVs (host with the pool off, as in w88) turns every dependent step of a thread into a PCIe-class round trip.
  `scripts/kernel_views.py` needs the full 16-digit hash (`d296ec86f929151f`) and `VICTORY_BIN=<victory binary>`; with 8 digits it finds
  no `UsedResource` lines.

## Translation tax (VICTORY_EMIT_CENSUS=1, `cost_dump`)

`d296ec86`: native 2432 instrs, SPIR-V 14,224 (5.8x), 73,158 words. By source instruction (before post passes):
`v_mul_legacy_f32` 3,814 (400 muls, 382 not provable: operands come from buffer loads and products, `legacy_census` shows facts 0 for
`buffer_load` x `legacy-mul`; lifting them is not bit-exact when memory holds NaN/Inf, and the wedge streaks are exactly such data, so
`VICTORY_LEGACY_ASSUME_FINITE` was not touched), `buffer_load_dwordx4` 2,773 (27 per load), `v_fmac_f32` 2,700, `buffer_store_*` ~2,000,
`buffer_load_format_x` 808 (50 per typed fetch). Calls (all `DontInline`): **70 `resolve_table_view_root`, 48 `resolve_table_bounds_root`**,
16 `typed_ld`, 3+3 `ptr_check_*reach`.

The 70 view resolves have only **2 distinct arguments**: `(table 0, offset 0x320)` and `(0, 0x300)`, the two output UAVs. The kernel does
`if (job.buffer == 0) { resolve(0x300); store } else { resolve(0x320); store }` at each of 35 store sites, in sibling arms. Value
numbering (`gvn.rs`) merges only a call that dominates another; the LCA hoist of `VICTORY_COMPUTE_OPT=1` (`compute_opt_lca.rs`) refuses to
speculate (a call is moved only if every path to an exit already made it), and runs before the SSA pass, when the sites' argument ids are
still different instructions (121 groups, all of size 1 at that point). Each resolve is `resolve_table_view_root` -> 5 dependent loads of
the descriptor header + `ptr_check_reach` (hot-range test, then a binary search of the guard table: ~10 more dependent loads), i.e. a chain of
15-20 loads, 8 or more times on one thread's path.

## Change: `VICTORY_RESOLVE_SPECULATE=1` (off by default, keyed in both shader caches)

After `apply_post` (SSA fold, argument ids unified; run here when `VICTORY_COMPUTE_OPT` is off) the LCA hoist runs again with speculation: a
repeat of a `roles.speculable` call (`resolve_table_{view,bounds}_root`, which test the table pointer >= 64 KiB and offset + 28 <= reach
themselves, so a call on a path that did not need it returns zeros at worst) that has >= 3 sites and whose arguments dominate the common
dominator is moved there, the other sites alias it. `VICTORY_PTR_CHECK=0` turns the switch off (nothing bounds the offset then).
Code: `compute_opt.rs` (`speculate`, `apply_speculate`), `compute_opt_lca.rs` (`run_with`, `SPECULATE_MIN_SITES`), `gvn.rs` (`Roles::speculable`),
driver call after `apply_post`. Default **off**: it changes SPIR-V (needs a warm) and the one live A/B of the neighbouring `COMPUTE_OPT`
bundle (`w45-2026-12-18.md`) was inconclusive at 4.3 fps with different work per side; this needs a controlled A/B before it is a default.

### CPU evidence

| kernel | resolve_view_root | resolve_bounds_root | SPIR-V words | sim steps per invocation, sum (max), seeds 7-9 |
|---|---|---|---|---|
| `_0` d296ec86 plain -> on | 70 -> 2 | 48 -> 11 | 73,158 -> 65,735 (-10.1%) | 131,392 (4,106) -> 92,512 (2,891) = **-30%** |
| `_8` 120d1285 | 38 -> 2 | 148 -> 21 | 294,753 -> 264,825 (-10.2%) | 186,144 (5,817) -> 167,456 (5,233) = -10% |

`cfg_ab` (`ARCHDIFF_CFG_AB='VICTORY_RESOLVE_SPECULATE=1' ARCHDIFF_FILTER=CS_PedStandardSkinning ARCHDIFF_SEEDS=4`): all 13 variants
`Match` (32 invocations, registers and stores identical) on every seed, `valid true`, total calls 141 -> 36 (`_0`), 244 -> 81 (`_8`); also
`ARCHDIFF_PROD=1` Match. Other compute kernels with the same shape (static, `SEEDS=0`): `fbbc5d5f` calls 190 -> 98, `4a386dc3` 202 -> 101,
`90ca9ea3` 211 -> 103, `b5cb7235` 22 -> 14, `66061e8b` 22 -> 15, `2f302729` 34 -> 23, `fa264909` and `eed314ce` unchanged.
`cargo nextest run -p victory-spirv -p victory-spirv-emit -p victory-isa-ref -p victory-shaders`: 1000 passed. New unit tests
`tests_compute_opt::speculation_hoists_guarded_resolves_of_sibling_arms` (below the site minimum, a helper not in `speculable`, switch
off: all left alone).

### Live A/B for the GPU runner

The expected gain is per-dispatch latency (about 15-20 dependent loads x 8 sites -> 2 x that, once, at the top), so measure on the
`ms/bind` of the ped skinning rows with the **same dispatch inputs**: `--ab-live 'plain,VICTORY_RESOLVE_SPECULATE=1'` (translator key:
each side warms its own SPIR-V), `--ab-passes` off, compare `perf gpu` rows `d296ec86 8df13f17 120d1285 a6e9e407 f4dabcf4` and the
`tax` lines. Check `register counts` of `d296ec86` (80 regs, 64 B local in `w45`); two resolved structs (14 dwords) now live across the
kernel. If the registers or the rows get worse, the switch stays off. Not done: a `g14_real` kind for these kernels (it needs the
CBV job word, a resource-heap descriptor and the heap slot 60 in its fixture; noise there would take the early exit).
