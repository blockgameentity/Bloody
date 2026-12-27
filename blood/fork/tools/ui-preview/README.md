# ui-preview

This wrapper stages a single-file UI view on top of the reusable
`pkg/ui/web` package and its zero-npm browser host (`pkg/ui/web/js/`).

From the Blood checkout, use a current compiler (`pub` and `@derive(Copy)`),
`rsync`, and Bun:

```sh
BLOOD=/absolute/path/to/blood tools/ui-preview/build.sh
bun tools/ui-preview/replay.js
```

Serve `target/ui-preview/` over HTTPS or on localhost. Start with Tab, R and
Space. The rows swap immediately. The focus ring stays with the same switch, and
its thumb and tint glide together. Reveal the HTML targets to see the same
64-bit ID follow it. Drag off a switch before releasing to cancel a click.

## Bring your own view

Start with `switches.blood`. A single file in `namespace preview` supplies a
default-constructible `Model`, a `Msg` (implementing `std.Clone` and
`std.Storable`), and free functions `pub fn draw(s: Model, mut v: ui.View<Msg>)`
and `pub fn on(mut s: Model, move msg: Msg, move cmds: ui.Cmds<Msg>) ->
ui.Cmds<Msg>`. Use stable, unique sibling keys. `draw` reads model values and
declares messages; `on` updates the model and returns `cmds`. No browser calls
belong in either function.

```sh
PREVIEW_HEIGHT=220 tools/ui-preview/build.sh path/to/view.blood target/my-view
```

The script stages that file with `std`, `verify`, `abi`, `color`, `gpu`, `motion`, `ui`,
`ui.tokens`,
`ui.authority`, `ui.doc`, `ui.handoff`, `ui.render_plan`, `ui.web`, and the
thin Wasm exports in `frame.blood` (`open_surface`, `close_surface`,
`step_surface`, `edit_surface`, and `read_surface_*`). Its store lives in
`.blood/ui-preview`. Run one build at a time per checkout. The output includes
the example source as `view.txt`. The replay checks ABI/offset sync between Blood, WGSL, and `pkg/ui/web/js/abi.js`,
the bundled example, and trap-record decoding, not arbitrary views.

## What crosses the boundary

- Wasm retains one `ui.web.Surface<Msg>` (`Scene`, `Window.headless`,
  and reusable projection buffers) with **zero Wasm imports**. Its clock comes
  from `performance.now()`. The host schedules `requestAnimationFrame` only
  while `Scene.wants_frame_now()` is true; when only a future `Cmds.after`
  timer is queued, it sleeps with `setTimeout` until `Scene.next_deadline_ns()`.
- `step_surface` writes a 128-byte (32-word) `FrameHeader` carrying exact
  counts for all 7 GPU planes (`quads`, `tris`, `icons`, `runs`, `glyphs`,
  `strokes`, `images`) plus `clips`, UTF-8 `text` (preferring spliced `fb.text`
  when an IME preedit is active), `controls`, `names`, and `View.surface`
  portal placements. The JS host lazily allocates and doubles only the planes
  that grow via `blood_alloc`/`blood_free` (no fixed 128-item wire cap; unused
  planes allocate nothing). The underlying `ui.Scene` also grows automatically on demand when a
  view exceeds its initial 128-node reservation, keeping warm frames
  zero-allocation (`Surface.open_with_capacity` and `Surface.reserve` remain
  available for callers that want to pre-size upfront).
- `QUAD_CLIP_INDEX` and `RUN_CLIP_INDEX` stay intact so WebGPU and Canvas 2D
  both honor rounded `ClipRect` slots. WebGPU uses the shared Linux WGSL shader
  with dynamically grown storage/clip buffers and increments `frame_ix`. Text
  uses Canvas fonts mapped across `FACE_*` weights/families with approximate
  `OutlineText` measurement.
- Pointer events use the host wire in sixteenths of a point. Tab follows the
  browser's focus order. Focus and assistive actions carry both halves of the
  64-bit ID. Disabled controls use native disabled HTML buttons: readable,
  skipped by Tab, and never clickable.
- Text fields are keyed HTML inputs. Native selection and composition stay in
  the browser; the host translates UTF-16 ranges to UTF-8 and sends committed
  edits (up to 1 MiB) to Blood. Canvas skips the editor run so it never paints
  a second copy behind the input.
- If a Wasm trap fires, `pkg/ui/web/js/trap.js` decodes `__blood_last_trap_ptr()`
  and marks the surface dead so callers reopen a fresh instance.

When you only change the web host JS, or return to a recent example, the
builder reuses the cached Wasm module. The key covers the compiler, build
recipe, workspace, and non-JS staged source paths and contents. The last eight
builds stay in `.blood/ui-preview/modules`.
