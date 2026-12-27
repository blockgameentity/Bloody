# Native UI and Terminal UI

`pkg/ui` builds desktop/iOS/Wasm windows; `pkg/tui` is a cell terminal UI over slab-free `pkg/terminal`; both share `pkg/ui/tokens`.

| Target | Entry |
|---|---|
| Desktop | `ui.app.run` (1 window), `ui.app.Runner` (multi-window); low-level `ui.Scene`, `ui.Window` |
| iOS / Web | `ui.App<Msg>` via `ui.ios.Surface<Msg>` / `ui.web.Surface<Msg>` |
| UI kit | `ui.kit` (`switch`, `segments`, `field`, `rolling_number`); `ui.desktop.Host` (`.Live`/`.Memory`) |
| Terminal | `pkg/tui` + `tui.Runtime` over `pkg/terminal` |

## The app

`ui.app.run` (`pkg/ui/app`): `draw: (S, mut ui.View<Msg>) -> ()`, `on: (mut S, move Msg, mut ui.Cmds<Msg>) -> ()` (inline closure or bare `fn`; use an inline closure when calling a `needs` function, as callback types cannot write `needs`). iOS/Web/manual loops use `ui.App<Msg>` + `ui.dispatch(mut w, mut app, msg)`; outside `on`, call `w.invalidate()`.

Groups (`defer`-scoped blocks): `v.col`/`row`/`stack`/`scroll(key, ui.Box{..}) { mut v => ... }`, indexed `row_ix`/`col_ix`, auto-keyed `vstack`/`hstack`/`zstack` (`_box`), borrowed-context `*_ctx`, `grid`, `list`, memoized `col_rev`/`row_rev` (skips capture around `v.canvas` or live text fields); keep manual `open_*`/`end(move g)` in primitives with immediate `defer` and direct `body(mut v)`.

Leaves: `v.text`, `button`, `label`, `toggle`, `field`/`text_field`, `editor`, `image`, `canvas`, `rect` (unstyled leaves have `*_styled` except `field`/`text_field`); `v.on_click(move msg)`, `v.key(key, mods, msg)`, `ui.key("a").child("b")`.

`ui.Box` is layout-only (`w`, `h = .Hug`, `gap`, `align`, `justify`, `pad = ui.Insets.unset()`, `style`; `with_pad{,_all,_xy}`; set `Box.pad` overrides `Style.pad`); `h: .Fill` fills vertically. `ui.Style` (`@derive(Eq, Hash, Copy)`) owns `pad`, `bg`, `hover_bg`, `pressed_bg`, `border`, `color`, `font`, `radius`, `corners`, `opacity`, `clip_children`, `transition`, overlays.

`ui.Box` defaults to `w: .Fill, h: .Hug` (contrast `tui.Box` below). `pressed_bg` wins when pressed or keyboard-focus-visible (falling back to `hover_bg`); explicit `bg: .Some(c)` disables auto-tinting, and there is no `hover_color`/`hover_border`. Derive via `with_*` or `ui.Style { ..., ..base }`; inline `style: v.style(...)` for one use, hoist `let st = v.style(...)` outside loops when reused, and never cache a `StyleId` across frames (no post-hoc setters; use `Scene.intern_style` outside `draw`). `ui.Color` stores linear RGBA: blend in encoded sRGB with `Color.over_srgb`/`mix_srgb` (plus `with_alpha`/`scale_alpha`) rather than interpolating linear channels. `ui.tokens.TextOverflow.FadeEnd { width }` sets `RichLine.fade_width` in raw `Pt64` (`1/64` pt) only on overflow.

A whole app, to paste below `namespace app`:

```blood
@derive(Copy, Eq) pub enum Msg { Flip }
@derive(Copy) pub struct Prefs { checked: bool = false }
fn draw(s: Prefs, mut v: ui.View<Msg>) {
    v.col("s", ui.Box { gap: 8.0 }) { mut v => ui.kit.switch(mut v, "s", "On", s.checked, Msg.Flip, .Dark) }
}
fn on(mut s: Prefs, move msg: Msg, mut _cmds: ui.Cmds<Msg>) { match move msg { Msg.Flip => s.checked = !s.checked } }
pub fn main() -> u8 { provide { ui.WindowHost } { ui.app.run("Prefs", 320.0, 200.0, Prefs {}, draw, on) } }
```

`ui.Cmds`: `push`, `send`, `after`, `focus`, `animate`, `quit`, `fullscreen`. Motion: `Style.animate`, `transition`, `fade_enter`/`exit`, `snap_children`, `v.spring_size()`, `v.spring(name, target, token)` (a moving number for `draw`), `slide_text`, `shared(tag)`; `w.prefer(.Full|.Reduced|.Instant)`.

## Text fields

- Simple: `v.field(key, label, value, spec, send)` (`ui.FieldSpec`; keyed by `ui.Id`). Full: `ui.TextField`, `v.text_field(key, label, f, spec, send)`, `f.apply_change(change)`.
- Multiline `v.editor(key, label, s: SharedDocument, owner)`/`v.editor_in`; `Scene.edit_document`, `mark_document`, `reconcile_document`.

## Window loop and tests

`ui.app.run(title, w, h, move state, draw, on) -> u8` (`0` clean, `2` open failed; dark standard window). Multi-window: `ui.app.Runner.open<WinId, Msg>()`, `defer r.close()`, `r.next(mut state, shell, draw, update) -> bool`. Manifest: `Dep { name: "ui", source: .Blood, allow_ffi: true, allow_callbacks: ["blood_ui_live_relayout_cb"] }`, `Dep { name: "ui.app", source: .Blood, allow_ffi: true }` (`.Dark` skips `ui.tokens`). Low-level: `ui.Scene.open`, `ui.Window.open`, `sh.run_app`, `poll_inputs`/`step_host`.

Tests: `ui.FakeShell {}`, `ui.Window.headless(.Dark)`, `ui.OutlineText {}`; warm twice + `invalidate()` before `std.perf.heap_allocs() == before`.

Never write `Window.core.fb`/`sh.a11y_*`; measure via `v.measure_text`/`measure_bytes`; `Style.overlay: true` defaults `blocks_input: true`.

## Terminal UIs

`pkg/tui` gives retained-frame terminal UIs (whole-cell integer layout, focus, widgets, `View<Msg>`, `TestApp`), zero C, no `pkg/ui` desktop/GPU dependency.

- Builders: `defer`-scoped trailing blocks `v.col`/`v.row`/`v.box`/`v.scroll`/`v.overlay`/`v.rich` with `{ v => ... }`, plus `v.keyed`/`v.indexed`. `tui.Box` defaults to `width: .Hug, height: .Hug, align: .Stretch` with defaulted flat `Copy` options (omit empty `tui.Box {}`). Layout containers need no key. Without one, `focusable: true` or `hover_background` gives a container an `Id` from its position: use `*_keyed` if containers like it can come and go before it (`to_scroll`/`to_overlay` drop `hover_background`). `v.scope_hovered()` returns `false` directly under `keyed`/`indexed` (use `v.is_hovered(v.child_id(k))` or `is_hovered_exact`). Stateful leaves (`v.scroll`, `v.overlay`, `v.button`, `v.canvas`) require `key: str`.
- Leaves: `text`, `text_untrusted`, `span`, `button`, `canvas`, `input_box`, `tui.text_input`; always `v.text_untrusted` for external strings. `v.span` inside `v.rich` inherits foreground/background and ORs attributes; containers skip filling unset matching `bg`, so keep explicit `background:` only when a child can overlap an earlier sibling or overflowing `Row`. `v.on_click`, `v.on_hover`, and `v.on_backdrop_click` (overlay-only) attach inside/after a block.
- Runtime: `tui.Runtime.new<Msg>(cols, rows, theme, caps, cfg)`; loop `tui.run(mut rt, mut state, config, wch, rx_ch, draw, on, on_event)`. Custom: `rt.poll_host`, `rt.step_bytes`, `rt.route_event`, `rt.keys.wait_deadline`; keep `draw` repeatable. Render `rt.render(now_ns, draw)` + `rt.flush(mut h)`.
- Lists/text: `tui.VList.new(cap)` (`push`, `prepend`, `set_height`), `visible_range(viewport_h, overscan)` -> `first..end`, `offset_y`, mount in `v.scroll` with `vr.offset_y - vr.first_y`. `terminal.has_term_hazard(s)`, `terminal.sanitize(s)`; `s.str_width()`, `ui.tokens.fit(s, w, .Middle)`, `ui.tokens.wrap_break(...) -> { end, next, cols }`.
- `pkg/terminal`: `terminal.Screen.new(look, cols, rows)`; `u.keys_from_start()` before each read; drain `u.read_event(input)` until `terminal.Event.None`; `u.wait_deadline(app_deadline)`. `u.present(rev)` fills `u.out` and returns its byte count (`0` if nothing changed); pass that to `h.show(mut u, bytes)` every turn.

See also: `pkg/ui/README.md`, `pkg/tui/README.md`, `pkg/tui/INTERFACE.md`, `blood guide std`, `blood guide style`
