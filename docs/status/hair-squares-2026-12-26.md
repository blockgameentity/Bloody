# Hair squares: one load that names the guilty input (2026-12-26, nothing measured yet)

Defect: hair shows 8x8 squares that lack one light, 74-77 s and 101-105 s after the first present. First visible in the
tiled-lighting target; the G-buffer is clean.

What the lighting draws read for a hair tile (from the console code):

| input | where in `ce74af93` / `e29521a5` | made by |
|---|---|---|
| tile light list, 3D image | table 1 +0x140 | not traced |
| light record: shadow channel, 9 bits at +0x54 of 512 bytes | table 0 +0x360 | title |
| offset of the channel in the index image | table 1 +0x60 | title |
| shadow index image, one word a tile | table 0 +0xf20 | `0c9f3d9e`, `b2c93c42`, `f2c83cc9` |
| shadow atlas, 8x8 pixels a slot | table 0 +0x1220 | the same, then `0b73116f` (denoise) |

`94c72b88` clears the slot counter only, not the index image: a tile nobody writes keeps the previous frame's word, whose
slot now belongs to another tile. That would look like random squares (a hypothesis).

Existing switches copy all of it. Missing was a way to start the round at the first producer: a round that opens at the
lighting draw has lost that frame's masks. New: `VICTORY_DUMP_IMAGES_OPEN=<hash>` (off when unset, runtime, no warm).

Build the release binaries first, then (new name each time, same name in the views path):

```sh
N=w330-hair; scripts/load --warm $N \
  VICTORY_DUMP_IMAGES='0c9f3d9ebbfdbfb6:0xa0+0xc0,ce74af936e809178:rt0+0xf20+0x1220+0x920+0x140,e29521a56caf4d6e:rt0+0xf20+0x1220+0x920+0x140' \
  VICTORY_DUMP_AFTER=0c9f3d9ebbfdbfb6,b2c93c42aec7b260,f2c83cc9e85b470b,0b73116f97c68dfb \
  VICTORY_DUMP_IMAGES_OPEN=0c9f3d9ebbfdbfb6 VICTORY_DUMP_IMAGES_REPEAT=2 \
  VICTORY_DUMP_VIEWS=ce74af936e809178 VICTORY_DUMP_VIEW_BIN=$PWD/target/loop/$N/views VICTORY_FRAME_DUMP_AFTER=70 \
  VICTORY_DUMP_MEM_MIB=1024 VICTORY_DUMP_VRAM_MIB=2048 VICTORY_GPU_TIMESTAMPS=submit \
  -- --frame-dump --dump-at 75,77,102,104
for s in 75 77 102 104; do echo "== $s"; scripts/shell python3 -I scripts/hair_squares.py target/loop/$N/at-$s --views target/loop/$N/views; done
```

Reading the verdict table (compare each verdict with its `control` column, the rate on tiles without a square):

- `0c9f3d9e: index word`: the first mask kernel gave the tile 0. Read the notes: light missing from its list, or class bit 6.
- `b2c93c42` / `f2c83cc9: index word`: a later kernel overwrote a good word.
- `f2c83cc9` / `0b73116f: atlas texels`: the word is right and the trace or the denoiser wrote a dark block.
- `TL: ...`: something changed the images between the last mask kernel and the lighting draw (a missing barrier, a copy).
- `TL: tile light list`: the light is absent from the tile's list; follow the list's writer, not the shadows.
- `no shadow word, atlas texel or light list differs`: the shadow chain is cleared; look inside the lighting program.
- `NOTE same word as in the previous frame` with `held by N index texels`: the stale-word hypothesis above.

Limits: the previous frame is known only for the second frame of a round (`_REPEAT=2`). The light lists of neighbouring tiles
differ for good reasons too. A load with dumps is no speed measurement.

## Update: what w330 showed, and the load that decides the rest

Measured in w330 at-75: 31 dark squares in 511 hair tiles; 24 of them lack light 10 (14 % of the other tiles do). The light was in the
tile's list before the masks; `27ab84a5` removed it because `0c9f3d9e` had written shadow word 0. So the tile raster of the
lights (and conservative raster) is not the cause. No later kernel and no lost barrier is needed to explain the 0.

Inferred, not proved: the 0 comes from the filter's early exit. `0c9f3d9e` takes 3 shadow taps, then one probe tap. If the probe is
equal in all 64 lanes the tile keeps the 3-tap average (console 0x5498 and 0x2f10); otherwise a ring filter runs and gives
~0.37 on the same surface. Our SPIR-V of the exit reads right, so either the shadow data the taps see is wrong, or the taps are.

`scripts/hair_exit_probe.py` patches the module (checked with `spirv-val`; it refuses a module it does not know):
`stay` never leaves the filter, `probe` gives a tile that leaves the probe's value. No warm, no code change, no use as a fix.
Three loads, the first one plain (it also writes the module of the current translator):

```sh
R=$PWD; hair() { N=$1; shift; scripts/load $W $N "$@" \
  VICTORY_DUMP_IMAGES='0c9f3d9ebbfdbfb6:0xa0+0xc0,ce74af936e809178:rt0+0xf20+0x1220+0x920+0x140,e29521a56caf4d6e:rt0+0xf20+0x1220+0x920+0x140' \
  VICTORY_DUMP_AFTER=0c9f3d9ebbfdbfb6,b2c93c42aec7b260,f2c83cc9e85b470b,0b73116f97c68dfb \
  VICTORY_DUMP_IMAGES_OPEN=0c9f3d9ebbfdbfb6 VICTORY_DUMP_IMAGES_REPEAT=2 \
  VICTORY_DUMP_VIEWS=ce74af936e809178 VICTORY_DUMP_VIEW_BIN=$R/target/loop/$N/views VICTORY_FRAME_DUMP_AFTER=70 \
  VICTORY_DUMP_MEM_MIB=1024 VICTORY_DUMP_VRAM_MIB=2048 VICTORY_GPU_TIMESTAMPS=submit \
  -- --frame-dump --dump-at 75,77,102,104
  for s in 75 77 102 104; do scripts/shell python3 -I scripts/hair_squares.py target/loop/$N/at-$s --views target/loop/$N/views; done; }
W=--warm; hair hx-plain VICTORY_SPIRV_DUMP=$R/target/loop/hx-spv; W=
for m in stay probe; do
  scripts/shell python3 -I scripts/hair_exit_probe.py target/loop/hx-spv/compute-0c9f3d9ebbfdbfb6.spv $m $R/target/loop/hx-$m-spv
  hair hx-$m VICTORY_SPIRV_OVERRIDE=$R/target/loop/hx-$m-spv
  rg -c 'VICTORY_SPIRV_OVERRIDE: module replaced' target/loop/hx-$m/run-*.log   # nothing = void run
done
```

| `stay` | `probe` | meaning |
|---|---|---|
| squares stay | - | the exit is not the cause; the inference above is wrong |
| squares gone | gone | probe lit while the 3 taps say blocked: our three taps (coordinates, reference, sampler) are wrong |
| squares gone | stay | probe blocked in all lanes: the title's shortcut is fed wrong depth or a wrong reference; go to the shadow map's writers |

Count squares against hair tiles of each run (the script prints both), never one square against the same place in another run.
