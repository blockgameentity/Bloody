# Conservative depth for depth-writing pixel programs (2026-12-21)

Question: after `b433429e` (`VICTORY_FRAG_DEPTH_EXPORT`: 1,171 pixel programs now really store `gl_FragDepth`),
`MSNC_VS_LinearDepthSkin + PS_LinearDepthOpaque` went 1.30 -> 1.76 ms/frame. A depth-writing shader loses early
depth tests unless the driver is told which way the depth moves. Can the console's own statement give us
`DepthLess` / `DepthGreater` / `DepthUnchanged`? CPU only, no load, no GPU.

## Short answer

The console states it (`DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT`), and it is now mapped. **But 1,156 of the 1,171 say
"any"**, and `PS_LinearDepthOpaque` is one of them: the register gives it no mode, so this change does **not** win back
its 0.46 ms. It covers 15 programs (the `PS_Octa*` impostor family and `PS_RasterizeWaterIndirectHW_DepthOffset`).

## The console's statement

`DB_SHADER_CONTROL` is already in the native pixel header (`victory_shader::native`, `StageIo::Ps::db_shader_control`,
header +0x138); the interlock (bit 16) and early-depth (bit 12) code read it the same way. GFX10 fields used here:

| bits | field | values |
|---|---|---|
| 0 | `Z_EXPORT_ENABLE` | depth exported |
| 4-5 | `Z_ORDER` | 0 late Z, 1 early Z then late Z, 2 re-Z, 3 early Z then re-Z |
| 13-14 | `CONSERVATIVE_Z_EXPORT` | 0 any, 1 less than source Z, 2 greater than source Z, 3 reserved |

### Census (`examples/depth_mode_census.rs`, whole `shaders.rpf`, 12,101 pixel programs, static)

`Z_EXPORT_ENABLE` set: **1,171** (the same 1,171 as `pixel-kill-2026-12-21.md`). `CONSERVATIVE_Z_EXPORT` set without
`Z_EXPORT_ENABLE`: 0.

| CONSERVATIVE_Z_EXPORT | Z_ORDER | programs |
|---|---|---|
| 0 any | 0 late Z | 2 |
| 0 any | 1 early Z then late Z | 1,154 |
| 1 less | 1 early Z then late Z | 2 |
| 1 less | 2 re-Z | 10 |
| 2 greater | 0 late Z | 1 |
| 2 greater | 1 early Z then late Z | 2 |

Less (12): `PS_Octa`, `OctaFire`, `OctaTint`, `OctaFireTint`, `OctaVsplit`, `OctaFireVsplit`, `OctaTintVsplit`,
`OctaFireTintVsplit` (`db=0x2061`, re-Z), `PS_OctaSLODReZ`, `PS_OctaSLODFireReZ` (re-Z), `PS_OctaSLOD`, `PS_OctaSLODFire`
(`0x2051`). Greater (3): `PS_OctaOrtho`, `PS_OctaOrthoVSplit` (`0x4051`),
`PS_RasterizeWaterIndirectHW_DepthOffset` (`0x4241`, late Z). No program says "unchanged": the register has no such value.

## Mapping, and reverse-Z

- Console "less than source Z" = SPIR-V `DepthLess` (written depth <= the fragment's interpolated depth); "greater" =
  `DepthGreater`; "any" and the reserved 3 = no mode. It is the hardware spelling of `SV_DepthLessEqual` /
  `SV_DepthGreaterEqual`, which have the same "or equal" meaning as the SPIR-V modes. Only with `Z_EXPORT_ENABLE`.
- **Reverse-Z does not enter the mapping.** Both depths are the post-viewport value in `[minDepth, maxDepth]`;
  the statement is a relation between two numbers in one space, independent of the compare op. Checked in
  `victory-vulkan`: `raster::depth_range` passes the title's viewport depth range through as given, an inverted range
  `(1.0, 0.0)` included (a swap "would invert every fragment's depth"), and `gl_FragDepth` is stored raw with no `1 - z`.
  So numeric "less" on the console is numeric `DepthLess` here.
- What the compare op does decide is whether the mode buys early rejection: with the game's `GREATER_OR_EQUAL`, a
  `DepthLess` program that fails on its source Z cannot pass on its written (smaller) Z, so early reject is legal;
  with `DepthGreater` it is not (the written Z may pass), so that case at most keeps Hi-Z-style coarse behaviour.
  That is driver reasoning, not measured here.
- Mode is written beside `DepthReplacing` only when the module declares `gl_FragDepth` (`Module::finish`), so a
  program whose depth export was dropped gets no dangling mode (test below).

## Change

- `victory_shader::depth_mode` (`mode(db)`, `enabled()`), `Module::set_depth_mode`, hook in `driver::assemble`.
- `VICTORY_CONSERVATIVE_DEPTH` default **on**, `=0` = old module. Translator switch: in `emitter.rs` KEYED and
  `fast_cache.rs` PROBE_VARS, and in `key_audit_tests`. **Needs a warm**, but only the 15 modules change.
- Translated all 15 with `depth_mode_census --translate` (wave 32): execution modes `[OriginUpperLeft, DepthReplacing,
  DepthLess]` for the 12 "less", `[.., DepthGreater]` for the 3 "greater".

Tests (`cargo nextest run -p victory-spirv-emit -p victory-shaders -p victory-shader -p victory-spirv`: 1138 passed):
`depth_mode::tests` (register values -> modes, reserved/any/no Z export -> none), `emitter/tests_depth_mode.rs`
(5 tests, each module passes `spirv-val`: less -> `DepthLess`, greater -> `DepthGreater`, any and reserved -> none, no
depth export -> none even with the bits set, switch off = the "any" module byte for byte), `key_audit_tests`.

## `PS_LinearDepthOpaque`: nothing provable, and the console says "any"

`566c60ac30af5b01` and `3e15e6530c6fa914` have `db=0x11`: Z export, Z_ORDER 1, `CONSERVATIVE_Z_EXPORT = 0`. The
program exports a *linear* depth (plus slope bias, or 1.0 for dithered-out lanes, `pixel-kill-2026-12-21.md`), a
different function of the scene than the perspective depth the rasteriser interpolates, so the written value is on no
fixed side of the fragment's own Z (and the 1.0 lanes are on one side or the other depending on the draw). The console
compiler reached the same conclusion; no mode is invented. The 0.46 ms is the price of really writing depth, which the
console also pays (its `Z_ORDER` is early-then-late, not early). Levers outside this change: a draw-state check (a pass
whose depth test is `ALWAYS` or off does not need the early test), or cutting the pass's cost elsewhere (shader-stats).

## Not done

`DepthUnchanged` (a program that exports exactly the interpolated depth) has no register bit; it would need an
analysis of the exported value. No program of the 1,171 is known to do so.
