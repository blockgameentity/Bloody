# `pkg/tui` — Package Interface (`tui`, `tui.kit`, `tui.engine`)

`pkg/tui` exposes three namespaces: `tui` (core types, `View`, `Runtime`, input, `VList`, commands, canvas helpers, test harness), `tui.kit` (themed reusable widgets), and `tui.engine` (low-level slab, layout, focus, rasterizer; also reached through `paint_with_canvas` callbacks and `Runtime` query helpers such as `hit_node_at` and `node_kind`).

## Package contract
- `package.blood`: `caps: [.Env]`, `test_caps: [.Clock, .Scheduler]`.
- `deps`: `terminal` (`caps: [.Env]`, `allow_ffi: true`), `ui.tokens`, `ui.doc`, `fuzzy`.
- `ffi: Ffi {}` — no C symbols of its own; host and pipe integration tests wire `pkg/terminal` and `std.os` layers.
- Strictly free of `pkg/ui`, `unsafe`, `@intrinsic("rt_`, and floating-point layout coordinates. Layout is whole-cell integer.

## Closure Rule
1. Every container builder accepting a closure is `@inline`, takes `body: (mut View<Msg>) -> ()`, and closes its token with `defer` so early returns cannot leak open scopes. `paint_with_canvas` and `render_with_canvas` take `draw` and `after_paint` directly.
2. Reusable container widgets (`panel`, `card`, `modal`, `table_row`) call `let g = v.open_*(...); defer v.end(move g); ...; body(mut v)` directly, without forwarding or wrapping `body` in another inline closure.

## Zero-Alloc Text & Theme Rule
- `Decl.text` is a single pre-allocated `str`, cleared via `.clear()` each frame. Measure it with `ui.tokens.str_width_range_with`, `ui.tokens.wrap_break_with`, and `ui.tokens.trim_with` directly on `Decl.text` without cloning. Use `View.text_with_suffix` for contiguous label + suffix text.
- Per-call layout and styling structs (`Style` 16 B, `Box` <= 40 B, `Scroll` <= 48 B, `Overlay` <= 48 B, leaf `*Options` <= 64 B) are flat `Copy` value types with full domain field names (`width`, `height`, `foreground`, `background`, `hover_background`, `padding`, `border_color`, `placeholder_color`, `track_color`), passed inline via labeled tail arguments or struct spread (`.{ gap: 2, ..base }`), with no interning table.
- `Theme` (> 64 B) is intentionally non-`Copy` and passed by borrow; all its fields are `Copy`, so `.clone()` allocates zero heap memory.

## Key invariants
- `Group`, `RichGroup`, and `IdScope` are `linear` structs; tokens cannot be duplicated and scopes close in LIFO order.
- Unkeyed `box`/`row`/`col` containers with `focusable: true` or a non-default `hover_background` receive a per-scope ordinal auto-`Id` (domain tag 3, a distinct domain from `Id.child` and `Id.index`) while staying transparent to descendant `Id` scopes; plain unkeyed containers keep `Id.none()` and stay out of `hover_chain`. Use `*_keyed` (or `v.keyed`/`v.indexed`) for conditional or dynamic interactive containers because earlier toggles in the same scope shift later ordinals.
- Leaf builders return `()`; read emitted node identity from `v.last_id()` or `v.child_id(key)`.

## Module map (`namespace tui`)
Run `blood map pkg/tui` for the full symbol map and `blood show <symbol>` for a signature.

- `package.blood` — deps, caps, `ffi`, batches.
- `color.blood`, `id.blood` — 4-byte packed `Color`; hierarchical `Id` (`NO_ID`, `ROOT_ID`).
- `style.blood`, `theme.blood` — typed sizing (`Sizing`, `Align`, `Justify`, `TextAlign`, `Anchor`, `Axis`, `Border`, `Insets`), `Style`/`Box`/`Scroll`/`Overlay`, leaf `*Options`, `InkPen`, and pre-resolved non-`Copy` `Theme`.
- `view.blood` — `View<Msg>` builder; linear `Group`/`RichGroup`/`IdScope`; transparent unkeyed `box`/`row`/`col` and explicit `box_keyed`/`row_keyed`/`col_keyed`, `scroll`, `overlay`, `rich`, `push_key`/`push_index`/`pop_scope`, `keyed`, `indexed`, `with_theme`, plus matching `open_*`/`open_*_keyed` and `end`/`end_rich` closers.
- `leaves.blood` — `()`-returning leaves with trailing defaulted options: `text`, `text_with_suffix`, `text_untrusted`, `span`, `link_span`, `spacer`, `divider`, `button`, `badge`, `progress`, `canvas`, `input_box`, `input_span`; handlers `on_click`, `on_hover`, `on_backdrop_click`.
- `commands.blood` — `KeyChord`, `CommandSpec`, chord matching and fuzzy command filtering.
- `vlist.blood` — `VList` (exact `i64`-row Fenwick tree), `Seek`, `VisibleRange`.
- `runtime.blood`, `engine/{host,settle}.blood` (both declare `namespace tui`) — `Action`, `RunConfig`, `Runtime<Msg>`, `open_host`, and `run` (host I/O, flush state machine, rx decode, resize/ground probes, focus/hover settlement, render loop, canvas layering, event routing, and retained-frame queries).
- `input.blood` — `KeyEvent`, `InputAction`, `EditKind`, `InputEdit`, `TextInputState` over `ui.doc.Document`, `TextInputOptions`, `text_input`, `text_input_themed`.
- `harness.blood` — `TestApp<Msg>`, `LayoutIssue`, `AuditIssue`, `golden_diff`, `lint_layout`, `audit_frame`, `audit_focus`.

## Reusable widgets (`namespace tui.kit`)
- `kit/chrome.blood` — `KeyHint`, `TabItem`, `emit_title`, `resolve_panel_box`, `resolve_card_box`, `panel`, `card`, `status_bar`, `key_hints`, `tabs`. `panel` and `card` take defaulted `layout = .{}` options matching `View.*`.
- `kit/dialog.blood` — `ConfirmOptions`, `resolve_modal_overlay`, `modal` (takes `tui.Overlay` via defaulted `options`), `confirm_dialog`.
- `kit/feedback.blood` — `ToastKind`, `SpinnerStyle`, `spinner_glyph`, `toast`.
- `kit/table.blood` — `TableCol`, `TableSort`, `TableState`, width resolution helpers, `table_header`, `table_row`, `table_cell`.

## Engine (`namespace tui.engine`)
- `engine/packed.blood`, `engine/slab.blood` — 16-byte `TuiStyle` and packed enums; SoA `Decl` (`aux_color`, `slot`, `pad_sides`), `Laid`, `NodeKind`, `RichSpan`, `Hit`, slot tables.
- `engine/{metrics,measure,flex,place,hit}.blood` — `layout(decl, cols, rows, mut laid)` and `hit_test(decl, laid, col, row) -> Option<Hit>`.
- `engine/{scratch,text,widgets,raster,surface}.blood` — rasterizer (`PaintScratch`, `paint*`, `paint_overlays*`) and, in a trailing `namespace tui` block inside `surface.blood`, canvas helpers (`node_visible_rect`, `canvas_area*`, `canvas_origin`, `paint_canvas`, `paint_each_canvas`).
- `engine/focus.blood` — `FocusState`, focus traversal, collapsed-focus sync, overlay focus traps (`active_trap*`).
