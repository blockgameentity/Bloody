# Ultrawide output (`VICTORY_OUTPUT`)

`VICTORY_OUTPUT=3440x1440` makes the title (1.0.2.1, Series X profile) render and show its picture at that
size. Off by default: unset, empty, `0` or `off` changes nothing in the title. It is the only variable to
set. Ported from [VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) (MIT) at 9f5c60f.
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
  title in which any of the 113 places differs from the known build (checked by hash before anything is written).
- **The display mode** reported to the title stays 3840x2160 (`VICTORY_DISPLAY_MODE`): it reads only the
  refresh rate there. `VICTORY_OUTPUT_SIZE` is an unrelated key of the settings menu.
- **Known imperfect, as upstream says:** some title cards and the intro cutscene are stretched.
- **Not tried:** together with `VICTORY_DLSS`. If the larger heap cannot be made, the title does not stop
  there (its own trap is patched out in `victory-game`): expect missing targets rather than a clear message.
