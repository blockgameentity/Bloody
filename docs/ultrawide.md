# Ultrawide output (`VICTORY_OUTPUT`)

`VICTORY_OUTPUT=3440x1440` makes the title (1.0.2.1, Series X profile) render and show its picture at that
size. Off by default: unset, empty, `0` or `off` changes nothing in the title. It is the only variable to
set, and `victory_core::output` is its only parser (`OFF` counts too; taller than wide or wider than 4:1 is
refused). Ported from [VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) (MIT) at 9f5c60f.
**Run once (w325, 2026-12-26): the 3D world is right. Menus, map and movies were not looked at.**

    scripts/load --warm uw1-3440 VICTORY_OUTPUT=3440x1440 -- --dump-at 60,90

- **Scene:** native, 3440x1440. The stock title draws its scene at 2/3 of the output and its temporal pass
  scales it up; that factor is set to 1, so the pass stays on (anti-aliasing) and scales nothing. This is
  4.95M pixels against the stock scene's 3.69M (2560x1440).
- **What changes:** output size and presets, screen rects, aspect ratio of the 3D and cutscene cameras, the
  UI laid out at its 4K proportions in the wider frame, HUD, loading art with bars at the sides, pause
  submenus, pause map and its cursor, cinematic bars, full-screen movies. Code: `crates/victory-loader/src/ultrawide/`.
- **Memory:** the render-target heap grows from 2199 to 2955 MiB and the title's per-frame target pool from
  11360 to 15265 pages of 64 KiB (710 to 954 MiB), because the native scene is larger than the stock one.
  The back-buffer pool stays as it is.
- **Refused, and the run stops:** a size that is odd, below 640x360 or above 4096 either way (wider
  needs a change to the lighting tile shaders that is not ported, so not 5120x1440), or one whose heap would pass 4 GiB
  (3840x1080, for its UI); the Series S profile; `VICTORY_NATIVE_1440P` or `VICTORY_RENDER_1080P` beside it; a
  title in which any of the 124 places differs from the known build (checked by hash before anything is written).
- **The display mode** reported to the title stays 3840x2160 (`VICTORY_DISPLAY_MODE`): it reads only the
  refresh rate there. `VICTORY_OUTPUT_SIZE` is an unrelated key of the settings menu.
- **The aspect getter** (`+0x73c0d0`, always 16:9) has 15 callers; 12 now get the output's ratio. Every call
  only replaces `xmm0`, as the stock getter does. Read from the disassembly, none of it seen in a run:

  | call | what it computes | |
  |---|---|---|
  | `417ab11` `4193a69` `418aac9` `41798aa` `4163225` | scene and cutscene cameras, field-of-view scaling (upstream's five) | changed |
  | `1295e52` | five-plane search volume from the camera: `tan(fov/2) * aspect`, half-angles times 0.99999994 | changed: 16:9 leaves the screen's sides out |
  | `2e2075e` | frustum kept at `+0xa01f160`, tested by an entity job | changed: same |
  | `737d0d` | a camera's own frustum, kept at its `+0x820` | changed: same |
  | `36aa738` | view cone for the eight corners of an entity's box; a box wholly to one side of it counts as not in view, else its share of the screen is given | changed: 16:9 drops entities at the screen's sides |
  | `73be75` `73bf6d` | targeting: `((x - 0.5) * aspect, 0.5 - y)` against a radius in screen heights, for a target and for its parts | changed: 16:9 makes the circle 1.34 times as wide at 3440x1440 |
  | `e45f87` | off-screen arrow: circle of 0.4 screen heights, x divided by the aspect, then times the output's size | changed: same stretch |
  | `1914852` | cinematic bars: side bars are `1 - picture / aspect`, the picture 16:9 when none is asked for | kept: the real ratio would put bars at the sides of every such shot. Two patches behind the call handle the rest, see "Cinematic bars" |
  | `1d5030d` | framed shot: turns the camera by `fov * aspect *` a stored fraction | kept: the subject stays at the console's angle from the centre, not at the same fraction of a wider picture. Whether that suits `4193a69`, which upstream changed in the same camera, is not known |
  | `4a24418` | distance at which a box fits the view | kept: 16:9 stands farther back, so the box always fits; the real ratio moves the camera closer than on the console |
- **Protection:** a patched page gets its own section's protection back (constants were left executable on
  Linux); a page that does not take it ends the run.
- **3D viewports and CPU occlusion follow the output** (2026-12-26, from the disassembly, not run). Viewports built at `58b60f0`, `5b6d8f0`,
  `5b6dab0` and `874e80` take the aspect at `+0x8013340`, which `875aa0` copies from `+0xa943960` = output width / height (`224357a`, `1eb9b1b`)
  just before each read. `5e131e0` puts 4:3 or 16:9 there once, and the next `875aa0` replaces it. The CPU occluder rasteriser (`b281f0`)
  copies the whole source viewport and changes only its window, to 128x72, and its shift: its picture covers the same wide view.
  Not identified one by one: shadow cascades, light and probe culling, streaming.
- **Cinematic bars** (`cinema.rs`, 2026-12-26, routines run in unit tests, not in the title). A cutscene asks for a picture ratio and
  the title (`1914670`) covers `1 - 16:9 / picture` of the height, as on a 16:9 screen: 80 pixel bars above and below at 3440x1440 in
  w328 and w368 (a 2:1 picture on a 2.389:1 screen). Now that is `1 - 1.015 * output / picture`: no bars up to 2.42:1, thinner ones above
  (2.76:1: 6 % of the height each instead of 18 %). The 1.5 % keeps 2.39:1 and 2.4:1 from leaving a hairline. Side bars keep 16:9,
  except for a picture narrower than 1.75:1 (4:3), which gets the bars this output needs. The camera is not changed: where the bars
  were, the picture shows a little more above and below than on the console, and what a shot hid there can be seen.
- **Full-screen movies** (`cinema.rs`, same state). The first row below stretched. Its four corners are now a centred 16:9 rectangle, and an opaque
  movie is first drawn in black over the whole target with the same opacity, so fades work and nothing shows at the sides. A movie
  with transparency gets no black. Assumed: the movie is 16:9 and its target has the output's shape.
- **Known imperfect, as upstream says:** some title cards and the intro cutscene are stretched. Which code draws them is not known
  (2026-12-26). What can stretch, read, not run:

  | what draws | how it scales | |
  |---|---|---|
  | movie widget with byte `+0x90` bit 0 set (`2349780`, draws at `2349b09`) | four constant corners (0,0)..(1,1) under a viewport of its own; no aspect, and the widget's rect is not used | stretched on any wider target; patched, see above |
  | movie widget without it (`2349bd0`, `2349d80`) | the widget's own rect, `+0x1c` x, y, width, height | as even as the layout that made the rect |
  | movie queue (`3a1bbf0`, entries at `91875a0`) | corners of the entry | nothing found that writes a corner or a movie into an entry: looks unused in this build |
  | `db6510` | the same constant corners, for every open movie | purpose not known: may be a movie's own texture, which must not get bars |
  | UI canvas (`7bd520`) | mode 1 stretches each axis, 2 fits, 3 covers, 0 leaves alone | `CANVAS_FIT` evens out mode 1 for a design of exactly 3840x2160; another size is still stretched |

  The run
  that settles what is left (movies on; every movie a load opened so far was 16:9, 3840x2160 or 2560x1440):

      scripts/load uw-movie VICTORY_OUTPUT=3440x1440 -- --no-skip-movie --dump-at 5,10,15,20,25,30,35,40,45,50,60,70,80 \
        --break '0x2349780:50,0x2349bd0:50:[rcx+0x24],0xdb667d:20,0x12a5051:3000:[r9],0x12a5056:3000:[r14]'

  In `run-*.log.probes`: a hit on `2349780` = the full-screen path (none = that patch was not tested); `2349bd0` prints the rect's width and
  height; `12a5051` a canvas's design size and `12a5056` its x and y scale (two floats), unequal = a
  stretched canvas. Look at the pictures nearest each `Bink movie width=` line and the chapter card. With
  movies skipped those lines came 4, 14, 31, 45 and 69 s after the first present (w325).
- **Safe zone: uses the real width** (from the code). The safe-zone box (`5c61a0`) asks the screen for its size,
  whose getters (`4f21f10`, `4f21f00`) read the UI's size, 5160x2160 here. Its inset is `size * (1 - fraction) / 2`
  an axis, the fraction the setting's or 1.0 x 0.95 when there is none, and it scales its children by
  `min(width / 3840, height / 2160)`, 1 here. So left and right anchors sit at the wide picture's edges, not at a
  16:9 box's. Only UI inside such a box follows it; which HUD parts are is authored data, not read.
- **Not tried:** together with `VICTORY_DLSS`. If the larger heap cannot be made, the title does not stop
  there (its own trap is patched out in `victory-game`): targets will be missing, and the log has an error,
  `VICTORY_OUTPUT: the title did not get its enlarged render-target heap`, with its size.
- **Temporal pass, motion:** `TAA2:CS_TAA2_Resolve` (`225f7456a170b50e`) measures four motions in a reference frame
  of 2560 x 1440, so at 3440 wide horizontal motion read 26 % low and a pan kept more of the old frame. The width
  is now `1440 * width / height` (3440 at 3440x1440; the height stays 1440). `VICTORY_TAA_WIDTH=0` keeps
  the title's number, for comparison. In the shader cache's key only as the width written: a run without
  `VICTORY_OUTPUT`, or at 16:9, has the plain key. An ultrawide run therefore has a SPIR-V folder of its own and needs
  its own warm (`scripts/load --warm`). CPU-proved only. Code: `victory-shader/src/code_patch/taa_width.rs`.
- **Depth pyramid, `VICTORY_PYRAMID_4X3` (on with a `VICTORY_OUTPUT` that is not 16:9, `=0` = the title's):** at this width the title starts its occlusion pyramid with
  `CS_InitDepthPyramid4x3` or its twin with CPU occlusion, which sample 10 of the 12 depth texels of a tile: (3, 0)
  and (3, 1) never, (0, 1) and (0, 2) counted in their place. The console does the same: the title's fault. What shows only
  through a gap at one of those two texels can be culled. The switch reads all 12, at two more samples a pixel.
  CPU-proved at 3440x1440 (`archdiff/tests_pyramid.rs`, 1024x512 first level): with it no texel of the four
  levels is nearer than any depth texel in it, with and without CPU occlusion. It is **not** why a wall panel was missing in w325:
  what the title loses is one depth texel wide and at most two high. Its answer is in the cache key,
  so a plain or 16:9 run keeps its folder. Not run yet. Code: `code_patch/pyramid_4x3.rs`.

## Rounding of the other passes at 3440x1440 (2026-12-26, read from the listings, no program run)

3440 = 16 x 215 and 1440 = 16 x 90, so 8 and 16 pixel tiles and the 1/2 to 1/16 passes divide exactly. Uneven in x are /32, /64
and /128; the console already has uneven rows there (22.5, 11.25). About 40 programs were read: the 64 pixel tiles (material tiles,
bilateral grid) round up and clamp or check their loads, and the rest work from texture sizes or uv. Table: `result-306.md` of w317-work.

One chain loses something: the tile mask of coloured transparency (`CS_AlphaTransmissionDepthTileGenerationMip25`, 6c9ee2c8; mips
215, 107, 53, 26, 13, inferred from the group counts). Pixel column 1696..1711 is in no mip below the first, and the last 32 to 96
pixels on the right are in no mip from the third on. The mask only says where `CS_AlphaTransmissionDenoise` runs, so a transparent
object wholly inside such a strip keeps an undenoised coarse blur; nothing vanishes. The console loses its last 32 to 160 rows the
same way. Not patched.
