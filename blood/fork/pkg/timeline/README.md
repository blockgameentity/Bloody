# timeline

Deterministic nanosecond timebase and edit-clock primitives in pure Blood: no capabilities, no
FFI, no dependencies, no UI or motion types.

| Module | Entry | Does |
|---|---|---|
| `time.blood` | `NS_PER_MS`, `NS_PER_S`, `ms`, `sec` | exact nanosecond conversions |
| | `Fps`, `Timebase`, `SubSamples`, `ShutterDeg`, `ShutterKernel` | refined integer and checked rational frame/shutter units and exposure kernels |
| | `frame_to_ns`, `frame_step_ns`, `total_frames_for`, `ns_to_frame` | drift-free exact integer and rational frame math |
| | `subsample_ns`, `shutter_weight` | centered sub-frame shutter taps and normalized symmetric weights |
| | `Span`, `Stagger` | choreographic beat intervals and ripple timing |
| | `ramp`, `smoother`, `ease_window`, `flash`, `to_secs_f32` | pure scalar envelopes over nanoseconds |
| | `loose_of_moves`, `loose_of_moves_shutter` | pure scalar motion-looseness envelopes |
| `edit_clock.blood` | `EditClock` | continuous source-clock editing (`capture`, `capture_timebase`, `play`, `ramp`, `at`, `when`, `exposure`, `duration`) |
| `shot_window.blood` | `ShotWindow`, `cut_frame` | inclusive shot intervals, pose clamping, exposure spans and cut-safe shutter taps |
| `time_ramp.blood` | `TimeRamp`, `SecondsRamp`, `TimePin`, `time_pin`, `SourceExposure`, `SpeedChange` | monotone pinned source clocks, first crossings, boundary exposure sampling and speed changes |
| | `Error` | typed `Timeline { detail }` refusal for clocks and ramps |

```blood
let t = timeline.frame_to_ns(60, timeline.Fps(60u32))        // 1_000_000_000 ns
let shot = timeline.ShotWindow.at([timeline.ms(1000)], timeline.ms(1500))
let c = timeline.EditClock.capture(timeline.Fps(120u32), timeline.Fps(60u32), 80)?
c.play(120)?
let r = timeline.TimeRamp.compile([timeline.time_pin(0.0, 1.0, 1.0), timeline.time_pin(2.0, 2.0, 0.0)])?
```

## Contract

- **Exact time.** `frame_to_ns` floors `frame * 1_000_000_000 / fps` without intermediate
  overflow (saturating at `std.u64.MAX`); `ns_to_frame` is its exact integer inverse. Pure functions allocate nothing and
  are deterministic across machines.
- **Shutter sampling.** Sub-frame taps are symmetric around each frame centre, clamp safely at
  frame 0, and weights sum to 1 bit-for-bit symmetrically.
- **Edit clocks.** Takes advance by at least one captured frame per output tick; reversals are
  refused before any frame is duplicated. `exposure` rounds only at the captured-frame boundary.
- **Time ramps.** Pins need finite values, strictly increasing output times, and no hidden
  reversal inside a segment (a flat segment must stop). `first_crossing` returns the first visit
  of a source time; skipped source times return `None`.
- **Errors.** Failures are `Error.Timeline { detail }`; nothing is returned half-built.

## Out of scope

Canvas/render specs tied to `ui.Theme` (`CanvasSpec`, `EvenPx`, `BackingScale`,
`in_path_s`), linear-light color helpers (`mix_color`, `with_alpha`, `color_bytes`), arena IDs
(`TrackId`, `BeatId`, `TokenId`, `ClipId`), `Sample`, and the verifier-facing
`GlideClock` / `LOOSE_DT_NS` / `LOOSE_REACH` remain in downstream rendering packages.
