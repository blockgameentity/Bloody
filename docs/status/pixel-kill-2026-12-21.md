# Pixel kill and depth export: `PS_LinearDepthOpaque` (2026-12-21)

Question (from `tail-prologue-2026-12-21.md`, finding 1): does `PS_LinearDepthOpaque` lose its dither kill
(`v_cmpx` shrinking EXEC with no translation)? CPU-only work; no game load, no GPU.

## Answer: no missing kill, but a worse bug next to it. Depth exports were never stored.

### The console program (`566c60ac30af5b01`, 448 B, `victory shader-info --disasm`)

```
s_mov_b64 s[4:5], exec ; s_wqm_b64 exec, exec ; s_mov_b64 s[2:3], exec   ; helper lanes on, s[4:5] = real lanes
... dither: v2 = fract(52.98 * fract(a*x + b*y)), v3 = clamp(2*s3)          ; interleaved-gradient noise
v_mov_b32 v1, 1.0
v_cmpx_ge_f32 exec, v3, v2 ; s_cbranch_execz label_0104                    ; only lanes passing the dither test ...
ds_swizzle_b32 x3 ; v_sub ; v_max |dx|,|dy| ; v_fmac_f32 v0, v1, |s1| clamp ; v_mov v1, v0   ; ... take slope-scaled depth
label_0104: s_mov_b64 exec, s[2:3] ; s_and_b64 exec, exec, s[4:5]           ; EXEC restored to the real lanes
exp mrtz, v1, off, off, off done vm ; s_endpgm
```

It does **not** discard. A lane that fails the dither test keeps `v1 = 1.0` and exports depth 1.0 (the far plane);
the passing lanes export the linear depth plus a slope bias. `v_cmpx` here is a branch condition, EXEC is restored
before the export, so every real lane reaches `exp mrtz ... done vm` with its bit set. No `exp null`, no
`s_cbranch_execz` to an empty end. The "dither kill" is a dither of the *written depth*.

### What the translator did with it

`gl_FragDepth` was declared (`DepthReplacing`) and **never stored**: the three ballots were the only thing left of the
whole body, because with no store the entire depth computation was dead. Not a regression of the dead-code passes
(`VICTORY_PRIVATE_DEAD=0 VICTORY_DEAD_SUBGROUP=0 VICTORY_ROOT_NONWRITABLE=0` gives the same module without the store).

Cause: `Interface::declare_outputs` puts the depth variable in `Interface::frag_depth` and `continue`s
(`interface.rs`), but `Interface::output(&Target::Depth)` looked it up in `outputs`, which never holds it.
`Emitter::export` treats "no row" as a discard of the values (the `null`/unread case) and returns `Ok(())`.
The field `frag_depth` was never read. This has been so since the first emitter commit (`0d2f5e08`).

### The kill path is fine (`guard.rs`, `Shape::Kill`)

`exp ... vm` in a pixel program with a lane guard becomes `if (!guard) OpKill`, so a lane whose EXEC bit is clear
at its `exp ... vm` is discarded; EXEC narrowed by `v_cmpx` is the guard. New tests prove it for `exp mrt0 done vm`
(one `OpKill`), for the same export without `vm` (none), and for `exp mrtz` (killed and stored). Exec cleared on a
lane that never reaches an export at all is the same case in the structurised CFG: the export block's guard excludes it.

## Fix

`Interface::output` returns `frag_depth` for `Target::Depth`; `exp mrtz` with the depth channel off (stencil / sample
mask only) stores nothing. Keyed switch `VICTORY_FRAG_DEPTH_EXPORT` (default on, `=0` = old behaviour), listed in both
`victory-shaders` key lists (`emitter.rs` KEYED, `fast_cache.rs`): **a translator change, needs one warm**.

Not done: the stencil and sample-mask channels of `mrtz` (channels 1 and 2) are still ignored. None of the 1171
depth programs was found to use them in the tracer's export values (not checked per channel).

## Measurements (CPU)

`prologue_census` (now prints `depth_decl` / `depth_stores`; `CENSUS_STAGE=Ps` limits it), whole `shaders.rpf`,
wave 32, pixel programs only, 12,101 modules, 0 refused, via `scripts/heavy`:

| | `VICTORY_FRAG_DEPTH_EXPORT=0` (old) | default (new) |
|---|---|---|
| pixel modules declaring `gl_FragDepth` | 1,171 | 1,171 |
| of them with no store to it | **1,171** | **0** |
| stores per module | 0 | 1 (1,112), 2 (38), 3 (4), 4 (16), 9 (1) |

Exactly those 1,171 pixel modules change (the census diff of all other fields for the other 10,930 is empty).
`566c60ac30af5b01`: 364 -> 518 instructions, `main` 62 -> 206 (the depth computation is live again); `spirv-val
--target-env vulkan1.4` valid. The 1,171 are the depth-writing programs (linear depth, alpha-tested, ...): they ran with
undefined depth (the driver's choice), whatever that was on the RTX 4090.

Tests: `cargo nextest run -p victory-spirv-emit -p victory-shaders -p victory-shader -p victory-spirv`: 1128 passed.
New: `emitter/tests_export_depth.rs` (6 tests: depth stored and value read back on the one-lane sim, stencil-only mrtz,
switch off, `v_cmpx` + `vm` kill, no kill without `vm`, kill + depth store).

## Next (main agent, needs a GPU)

- Warm, then compare lit-world / G-buffer depth with and without `VICTORY_FRAG_DEPTH_EXPORT=0`: the depth-writing
  passes (linear depth, depth copies, the `DepthFunc = EQUAL` surfaces) were running on undefined depth.
- `shader-stats` the 1,171 modules: their `main` grows (the computation is no longer dead).
