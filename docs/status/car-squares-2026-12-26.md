# Squares with a wrong reflection on cars (2026-12-26, CPU only, no load)

`w328-uw` at 92 s: about ten ~16 px squares on a car trunk. Cause: most likely lost rays, because
`CS_RayBudgeting_Cull_RayBinning` counts a tile's rays without a workgroup barrier at host wave 32.
Switch: `VICTORY_LDS_NO_SKIP=1 VICTORY_BARRIER_CLOSED=0` (both exist, keyed, need a warm). The first is the default since w362 (2026-12-26), the second is off unless `=1`.

## Proved

- **The squares are in the lit HDR target already** (`w328-uw/at-92` pass 76; also `w322-mat/at-102` pass 84), so TAA and
  post do not make them. They lie on the 16x16 grid of the frame = 8x8 groups of the half-resolution trace. Some are 16x8:
  four rows, which is one 32-lane half. G-buffer smooth there, light tiles are 8x8 (task 139).
- **Not ultrawide and not every run.** 2560x1440 has them too: `w318-graph@85` clearly, `w322@84` one or two, `w321@90` and
  `w316@87` few or none.
- **`ce0eee49f9f8fd49` can lose half a tile's rays.** Lanes 0-7 zero eight LDS bins (0xa28), each ray lane adds 1 (0xb24), lanes
  0-7 read (0xbc4) and `buffer_atomic_add` the sums into the screen region's bins (0xcb8). In the SPIR-V that w328 ran, all three
  workgroup barriers come before the first of these. Simulated with each half alone (`tests_ray_bins.rs`): the console adds 64,
  ours adds 32, with a race note. With the switch: equal (8 seeds, but the input is constant, so they are one case). 64-lane host without it: equal.
- `CS_GenerateRayBins` (01de77a885c013f1) matches the console on the same input, 65 stores, switch off and on.

## Inferred

- `d523a49e481cda23` makes the bins' offsets from those counts, and 01de77a8 recounts and writes the full number. A short count makes
  a bin run into the next one. The overwritten rays are contiguous, 32 or 64 from one tile, and are never traced; the tile then
  shows its old or a neighbour's value. Read from the code, not simulated across the three kernels.
- By chance, because it needs the lower half to read before the upper half has added.
- Worst after a cut (w328 dumped at most 26 frames after one): no history hides the hole.

## Unknown

- How often the RTX 4090 really runs the halves in that order. A count on the device is the proof.
- `92747d830615d9a4` (ray pre-pass) has the same shape for the ray *budget*. The directed input does not end there (`Skip`), so
  nothing is shown for it. The switch covers it too.
- A few dark squares are off the grid (x 1590, y 1016): reprojected history would explain them. Not checked.

## The load

Two loads, the second without the two switches. `_OPEN` starts the round at the ray budget, before the trace.

```sh
N=w3xx-carsquares; scripts/load --warm $N VICTORY_LDS_NO_SKIP=1 VICTORY_BARRIER_CLOSED=0 \
  VICTORY_DUMP_IMAGES='ce0eee49f9f8fd49:0x120,b03a7fc02c1946f9:all,3971f541ddae2d81:all' \
  VICTORY_DUMP_AFTER=0f82c70098f4c4df,2fd1ff6586d78bc2,b03a7fc02c1946f9,3971f541ddae2d81 \
  VICTORY_DUMP_IMAGES_OPEN=ce0eee49f9f8fd49 \
  VICTORY_DUMP_VIEWS=ce0eee49f9f8fd49,01de77a885c013f1,d523a49e481cda23 VICTORY_DUMP_VIEW_BIN=$PWD/target/loop/$N/views \
  VICTORY_DUMP_MEM_MIB=1024 VICTORY_DUMP_VRAM_MIB=2048 VICTORY_GPU_TIMESTAMPS=submit \
  -- --frame-dump --dump-at 84,86,88,90,92,94
```

- **Confirmed:** without the switches the trunk has squares, the same squares are untraced tiles in the images after `0f82c700` /
  `2fd1ff65`, and the counts in ce0eee49's table `+0x100` sum to less than the rays 01de77a8 wrote. With them: none of the three.
- **Refuted:** squares with the switches on, or full tiles after the trace. Then follow the first image that has them through
  3971f541 (temporal) and b03a7fc0 (spatial).
- The squares come and go: judge all six times of a load, not one. This load measures no speed.
