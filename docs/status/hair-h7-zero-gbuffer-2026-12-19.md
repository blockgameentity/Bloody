# Hair TL inputs all zero (h5 / h6 / h7): the dumper is right, the G-buffer was empty (2026-12-19)

CPU-only read of `target/loop/h{5,6,7}-hair` (main `62ac11e0`, `VICTORY_DUMP_IMAGES='ce74af936e809178:<slots>,...:rt0'`, `--dump-at 45/60/68`).
**Verdict: (b). In the frames dumped the G-buffer really is empty while the TL hair draw runs. Not (a) a dumper snapshot problem, not (c) wrong slots.**

## Why not (a): the snapshot is in stream order, and a second path agrees

- `img_dump` records a `CopyImageToBuffer` of each SRV *in the stream right after the consuming draw* (`img_dump/mod.rs` header). The TL hair draw
  is `VS_TiledLighting`, pass #26 in h6; the G-buffer passes #5-#12 (h7 numbering) are earlier in the same frame. An image the G-buffer wrote
  before the TL draw is in the copy; there is no "end of frame, after the title reused the memory" instant on this path.
- The *independent* path, `screenshot::dump_async` (pass-target readback, `pass target summary:` log lines), reads the same key and agrees:
  h7 frame 5787 `pass=5 addr=0x2006cc62800 2560x1440 fmt=R8G8B8A8_SRGB non_zero_px=0 (0.00%)`. It is `r0s73`'s key (`index.txt`: `key=0x2006cc62800`).
  Two readers, two instants (copy at the draw, readback at frame end), same zero: the content is zero, not a stale copy.
- The sibling MRTs `r0s94/r0s125/r0s146` are keys `0x2006cc61000/61800/62000`, the neighbours of `0x2006cc62800` in the G-buffer pass (`fmts=[43,37,37,37,83,37]`),
  with their own `vk_image`s. They are the real attachments, not stand-ins (a stand-in is 1x1 / BC, listed as missing by `tl_oracle`).
- `r0s54/r0s110` (`key=0x20001382800`, vkfmt 130 = the scene depth, same image) is zero too: reverse-Z cleared to 0, nothing wrote depth either.
  `r0s57` is a placed alias owner (`gpu_written=true`), not a G-buffer image; its zero does not matter for this question.
- The shown frame agrees (`h7-hair/at-68/shown.png`): night sky and stars only, no geometry anywhere. `lit 91 %` is the sky (lit max 0.7/0.71/0.73).
  "91 %" never meant world lighting, see `hair-h5-2026-12-19.md`.

## What the frame did (h7, frame 5786, dump `frame-dump.txt`)

- 77 passes, 541 draws, 2097 dispatches. G-buffer passes #5-#12 all target `0x2006cc62800`: 22 direct `PS_Cable_Deferred` draws, then 1+13+7+21+5+23+2
  `draw_mesh_indirect` / `draw_indexed_indirect` of `MS_VS_TransformD`, `PS_OctaSLODReZ`, `PS_DeferredTextured*`, ped skin. All carry a title
  pipeline (only 1 draw in the frame is `pipe:0x0`), the compile queue is empty (`pending at dump: queued=0 wanted=0`, `waits ... open at the end: 0`),
  `refused 0`. So this frame is not "every G-buffer draw dropped for a pending pipeline" (that was h5, `queued=1`, 2,680 binds dropped; and h6 had
  one `PS_DeferredTextured` pipeline pending).
- The cull chain ran: `CS_BatchCullInitArgs`, `CS_InitBatchCullDispatchArgs`, `CS_Tree/Prop/Grass/Slod/Simple_BatchCull` (2/6/58/663/238 groups) all
  compiled and dispatched (names printed = pipelines present). 768 dispatches of the frame are `pipe:0x0` (no host pipeline, name unknown in the
  dump); taint dropped by policy are `binary shaders off` and `ray tracing off` only (`taint.dropped_by_policy` 186,596, no cull kernel in the top 20).
- **`[INDIRECT AUDIT] nonzero=0/N` for 20 of 21 indirect G-buffer sites is not evidence**: it reads the title's memory *when the draw is recorded*
  (`args_snap/mod.rs` header: "says nothing of what the card computed"). The GPU-written args are not visible there.

So what is established: the draws exist, with pipelines, and RT0/depth stay zero. What is **not** established is why: (b1) every indirect draw
got group count 0 from the GPU cull (culled to nothing, or the cull read empty instance data), (b2) the camera really sees only sky in that frame
(w135 plain `at-60` gbuffer 0 %, `at-66` 75 %, `at-75` 91 %: the G-buffer flickers between empty and full from one dump time to the next), or (b3) the
draws ran and a wedge/NaN position killed every vertex. The dumper cannot tell these apart; `VICTORY_DRAW_COVERAGE` can (below).

## Change (CPU-proved)

`img_dump`: every image in `index.txt` now carries `  content EMPTY: all N bytes are zero` or `  content non-zero bytes K of N`, and the
`image dump:` log line ends `(M all zero)`. A dump of a frame with an empty G-buffer is named at the top of the index instead of after reading
20 `cells.txt` files (`texels::content_line`, test `an_all_zero_snapshot_is_named_empty_in_the_index`; `tl_oracle` and `scripts/hair_pixels.py` skip
the new line, checked against their parsers).

## The exact next capture (one game load, runner)

The h5-h7 loads ran `VICTORY_BG_PRECOMPILE=0` with `warm not run`: take a warm first, with the load's own env (AGENTS.md: `scripts/warmd` needs the
load's `VICTORY_CACHE_DIR`, `VICTORY_PIPELINE_STORE`, `VICTORY_RAYTRACING`), so the G-buffer pipelines are not made on demand during the dump.
Then several dump times (each `at-N` is its own coin toss) and **`VICTORY_DRAW_COVERAGE=1`**, which for two frames from each dump time copies a 48x27
grid of RT0 and depth after *every* draw and writes `at-<s>/coverage-f<frame>.txt`: which draw changed which cells, so an empty G-buffer shows
"no G-buffer draw changed any cell" (b1/b2/b3 stay apart by the draw list: group counts are in `frame-dump.txt`, positions with
`VICTORY_SKIN_ALLOC=1`). Frame times of those frames mean nothing.

```sh
VICTORY_PASS_TARGETS=1 VICTORY_DRAW_COVERAGE=1 VICTORY_SNAPSHOT_BUDGET_MIB=512 VICTORY_STORE_PREFETCH_MAX_PSS_MIB=3072 \
VICTORY_DUMP_VIEWS=ce74af936e809178 VICTORY_DUMP_VIEW_BIN=/home/desu/proj/Bloody/target/loop/h8-hair/views \
VICTORY_DUMP_IMAGES='<the h6 spec: ce74af936e809178:0x120+...+0x1480,ce74af936e809178:rt0>' \
HEAVY_EXCLUSIVE=1 scripts/gpu ./target/release/victory-soak --window --for 85 --stall 30 --max-rss 20480 --frame-dump \
  --dump-at 62,66,70,76 --out target/loop/h8-hair -- ./target/release/victory run <title.exe> --execute
```

(`check free -g >= 14` first; h6's SNAPSHOT_BUDGET 512 / STORE_PREFETCH 3072 peaked at 19.5 GiB PSS, keep them; if PSS passes 19 GiB drop to `--dump-at 62,70`.)
Read per `at-N`: `report.txt` `lit-world at-N: gbuffer X %` and the `image dump: ... (M all zero)` line; pick an `at-N` with gbuffer > 0 for
`scripts/hair_pixels.py` (hair blocks, oracle commands). For an `at-N` with gbuffer 0, `coverage-f*.txt` is the answer to b1/b2/b3.
