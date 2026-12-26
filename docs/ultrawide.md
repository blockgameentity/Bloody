# Ultrawide output (`VICTORY_OUTPUT`)

`VICTORY_OUTPUT=3440x1440` makes the title (1.0.2.1, Series X profile) render and show its picture at that
size. Off by default: unset, empty, `0` or `off` changes nothing in the title. It is the only variable to
set, and `victory_core::output` is its only parser (`OFF` counts too; taller than wide or wider than 4:1 is
refused). Ported from [VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) (MIT) at 9f5c60f.
**Not yet run or compiled when this was written (2026-12-26).**

    scripts/load --warm uw1-3440 VICTORY_OUTPUT=3440x1440 -- --dump-at 60,90

- **Scene:** native, 3440x1440. The stock title draws its scene at 2/3 of the output and its temporal pass
  scales it up; that factor is set to 1, so the pass stays on (anti-aliasing) and scales nothing. This is
  4.95M pixels against the stock scene's 3.69M (2560x1440).
- **What changes:** output size and presets, screen rects, aspect ratio of the 3D and cutscene cameras, the
  UI laid out at its 4K proportions in the wider frame, HUD, loading art with bars at the sides, pause
  submenus, pause map and its cursor. Code: `crates/victory-loader/src/ultrawide/`.
- **Memory:** the render-target heap grows from 2199 to 2955 MiB and the title's per-frame target pool from
  11360 to 15265 pages of 64 KiB (710 to 954 MiB), because the native scene is larger than the stock one.
  The back-buffer pool stays as it is.
- **Refused, and the run stops:** a size that is odd, below 640x360 or above 4096 either way (wider
  needs a change to the lighting tile shaders that is not ported, so not 5120x1440), or one whose heap would pass 4 GiB
  (3840x1080, for its UI); the Series S profile; `VICTORY_NATIVE_1440P` or `VICTORY_RENDER_1080P` beside it; a
  title in which any of the 120 places differs from the known build (checked by hash before anything is written).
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
  | `1914852` | cinematic bars: side bars are `1 - picture / aspect`, the picture 16:9 when none is asked for | kept: the real ratio would put bars at the sides of every such shot. Top and bottom bars do not depend on it, so a 2.39:1 shot keeps the stock ones |
  | `1d5030d` | framed shot: turns the camera by `fov * aspect *` a stored fraction | kept: the subject stays at the console's angle from the centre, not at the same fraction of a wider picture. Whether that suits `4193a69`, which upstream changed in the same camera, is not known |
  | `4a24418` | distance at which a box fits the view | kept: 16:9 stands farther back, so the box always fits; the real ratio moves the camera closer than on the console |
- **Protection:** a patched page gets its own section's protection back (constants were left executable on
  Linux); a page that does not take it ends the run.
- **Known imperfect, as upstream says:** some title cards and the intro cutscene are stretched.
- **Not tried:** together with `VICTORY_DLSS`. If the larger heap cannot be made, the title does not stop
  there (its own trap is patched out in `victory-game`): expect missing targets rather than a clear message.
