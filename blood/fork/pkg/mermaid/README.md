# mermaid

Pure-Blood, zero-FFI Mermaid diagram parser, Sugiyama layered layout engine, engine-neutral `Scene` IR, static SVG 1.1 exporter, and bounded monospace plain-text renderer in `namespace mermaid`. The package uses `caps: []` and contains zero `unsafe` and zero FFI.

## Dependencies and capabilities

- Depends on `pkg/color` and `pkg/xml`, both of which also use `caps: []`.
- Does not depend on `pkg/ui`; a `pkg/ui` adapter is planned as a separate package. `pkg/ui` declares native OS FFI, so importing it requires `allow_ffi: true`, as `pkg/ui/web` does. Keeping `pkg/mermaid` at `caps: []` lets CLI tools, TUI renderers, and `pkg/verify` use it without linking AppKit, Metal, wgpu, or D3D12.

## Supported scope (flowcharts)

- Directions: `TD`, `TB`, `BT`, `LR`, and `RL`.
- All 14 classic bracket shapes.
- Solid, dotted, thick, and invisible edges with normal, circle, and cross arrowheads.
- Pipe edge labels and inline edge labels, chained edges, and `&` groups.
- Nested `subgraph ... end` containers, subgraph-to-subgraph/node edges and styling, and `direction` statements (inner `direction` applies to isolated subgraphs; subgraphs with crossing edges inherit the enclosing direction).
- `classDef` (including comma-separated names and `default`), `class`, `:::`, and `style` statements (for both nodes and subgraphs).
- `%%` comments, `%%{...}%%` directives, and YAML front matter `title:`.
- Safe ignoring of `click`, `linkStyle`, `accTitle:`, `accDescr:`, and multi-line `accDescr { ... }` blocks.
- Sugiyama layered layout: iterative DFS cycle breaking, Kahn longest-path ranking, dummy splitting, barycenter crossing minimization, isotonic coordinate assignment, and auto-turn.
- Port spreading, self-loops, and stroke cutting around edge labels and unrelated node boxes.
- Ear-clip triangulation with `TRI_SHARP_*` interior-edge bits.
- Static SVG 1.1 export.

## Supported scope (sequence diagrams)

- `sequenceDiagram` header (case-insensitive), YAML front matter `title:`, `title` / `title:`, `autonumber` (and `autonumber off`), `%%` comments, and `%%{...}%%` directives.
- `participant` and `actor` declarations (with optional `as` alias and `create` prefix), plus implicit participants in order of first use; `destroy` is accepted without drawing a marker.
- Solid and dotted messages with all standard arrows (`->`, `-->`, `->>`, `-->>`, `-x`, `--x`, `-)`, `--)`, `<<->>`, `<<-->>`), self-messages, and `+`/`-` activation shorthand.
- Explicit `activate` / `deactivate` with nested activation bars (capped at depth 8).
- `Note left of`, `Note right of`, and `Note over` (single participant or `A,B` span).
- Nested `loop`, `alt`/`else`, `opt`, `par`/`and`, `critical`/`option`, `break`, and `rect <color>` blocks.
- Safe ignoring of `accTitle:`, `accDescr:`, `link`, `links`, and `properties`.
- Top and bottom participant headers, dashed lifelines, and the same `Limits` bounds (`max_nodes` for participants, `max_edges` for messages and notes, `max_subgraphs` and `max_depth` for blocks). `activate`, `deactivate`, and `else`/`and`/`option` block dividers share a separate `4 * max_edges` cap and report `LimitKind.Edges` with `limit = 4 * max_edges`.

## Supported scope (state diagrams)

- `stateDiagram` and `stateDiagram-v2` headers (case-insensitive), YAML front matter `title:`, `title` / `title:`, `direction` (`TB`, `TD`, `BT`, `LR`, `RL`), `%%` comments, and `%%{...}%%` directives.
- Transitions (`-->` and `->`) with optional `: label`, self-transitions, and `[*]` start (filled dot) and end (bullseye) pseudo-states scoped per composite state and concurrent region.
- State descriptions (`s1 : text`, including multiple lines) and `state "Description" as s1` aliases.
- Nested composite states (`state Active { ... }`, including inline blocks and transitions to/from composite states) and `--` concurrency dividers.
- `<<choice>>`, `<<fork>>`, and `<<join>>` stereotypes (and `[[...]]` equivalents).
- Single-line and multi-line `note left of` / `note right of` ... `end note`.
- `classDef`, `class`, `:::`, and `style`, plus safe ignoring of `accTitle:`, `accDescr:`, `accDescr { ... }`, `hide`, and `scale`.
- Reuses the Sugiyama layered layout, edge router, and `Limits` bounds.

## Supported scope (pie charts)

- `pie` header (case-insensitive) with optional `showData` (case-insensitive) and `title <text>`, YAML front matter `title:`, body `title` / `title:`, `%%` comments, and `%%{...}%%` directives.
- Quoted slice statements (`"label" : value`) with `\"`, `\\`, and `\n` escapes, HTML entity decoding, and strictly positive finite decimal values (including scientific notation). Duplicate labels keep the first entry after validating the duplicate's value.
- Safe ignoring of `accTitle:`, `accDescr:`, and `accDescr { ... }`.
- Clockwise radial layout starting at 12 o'clock using `Fill.Tris` triangle fans with `TRI_SHARP_*` interior-edge bits, split outer `StrokeKind.Arc` strokes, radial dividers for multi-slice charts, rounded integer percentage labels (omitted below 3% on multi-slice charts), and a right-hand legend (appending `[value]` when `showData` is set).
- Enforces `Limits` (`max_input_bytes`, `max_nodes` for slices), label byte/line caps, and `MAX_CANVAS_DIM`.

## Supported scope (class diagrams)

- `classDiagram` and `classDiagram-v2` headers (case-insensitive), YAML front matter `title:`, body `title` / `title:`, `direction` (`TB`, `TD`, `BT`, `LR`, `RL`), `%%` comments, and `%%{...}%%` directives.
- Class declarations (`class Animal`, `class List~T~`, `class Animal["Display Name"]`, single-line and multi-line `class Animal { ... }` blocks), optional ignored `:::styleClass` suffixes, re-declaration merging in first-seen order, and implicit classes from relations and inline members.
- Stereotype annotations inside class blocks and standalone (`<<interface>> Animal`), deduplicated per class.
- Attributes and methods (inside blocks or inline `Animal : +eat() void`) with visibility modifiers (`+`, `-`, `#`, `~`), abstract (`*`, rendered italic) and static (`$`, rendered underlined) classifiers, and HTML entity decoding.
- Non-nested `namespace Name { ... }` blocks (identifier or quoted names; hold class declarations, annotations, and inline members; re-opening the same namespace merges, while relations inside a namespace or assigning one class to two namespaces fail with `Error.Syntax`), rendered as subgraph containers.
- Solid (`--`) and dotted (`..`) relations with any combination of endpoint markers (`<|`/`|>` hollow triangle, `*` filled diamond, `o` hollow diamond, `<`/`>` open arrow, or plain), optional quoted multiplicities, optional `: label`, and self-relations.
- Safe ignoring of `accTitle:`, `accDescr:`, `accDescr { ... }`, `click`, `link`, `callback`, `cssClass`, `classDef`, and `style`.
- Compartment-box layout (header, plus non-empty attribute and method compartments separated by horizontal dividers) reusing the Sugiyama layered layout, edge router, and `Limits` bounds (`max_nodes` for classes, `max_edges` for relations, `max_subgraphs` for namespaces).

## Public API

- `parse`, `parse_with_limits`, `parse_flowchart`, `parse_sequence`, `parse_state`, `parse_pie`, `parse_class`: parse source text into a `Diagram`, `Flowchart`, `Sequence`, `StateDiagram`, `Pie` (with `Pie.Slice` entries), or `ClassDiagram` with structured `Error` values and bounded `Limits`. `parse_pie` and `parse_class` default `limits` to `Limits {}`.
- `may_draw`: cheap source check for whether a streaming preview is ready to draw.
- `layout`, `layout_with`, `layout_flowchart`, `layout_sequence`, `layout_state`, `layout_pie`, `layout_class`: lay out a diagram into a `Scene` using a `Style` (and a caller-supplied `TextMeasure` via `layout_with` / `layout_flowchart` / `layout_sequence` / `layout_state` / `layout_pie` / `layout_class`).
- `to_svg`, `to_svg_bare`, `render_svg`, `render_svg_bare`, `render_svg_with`: export a `Scene` as a standalone SVG document or a bare SVG fragment.
- `to_text`, `render_text`, `TextOptions`, `TextOptions.Charset`: render a `Scene` or Mermaid source onto a bounded plain-text monospace grid (Unicode box-drawing or pure ASCII).
- `TextMeasure`, `HeadlessMeasure`: zero-FFI text measurement trait and deterministic headless implementation.
- `Style.dark`, `Style.light`: built-in dark and light palettes.
- `Scene` (with `Scene.Marker` and `Scene.MarkerKind`), `Error`, `Limits`: engine-neutral geometry IR, structured parse and layout errors, and resource bounds.

## Monospace text output

`render_text` parses with `parse_with_limits` using `options.limits`, lays out with a cell-aligned `TextMeasure` (8 × 16 pt per cell) and tuned `Style`, and rasterizes the resulting `Scene` via `to_text`. `Diagram.Pie` renders directly from its parsed slices as a horizontal bar chart with rounded percentages, optional title, and `[value]` suffixes when `showData` is set.

- `TextOptions` configures `charset` (`TextOptions.Charset.Unicode` default, or `TextOptions.Charset.Ascii`), `max_cols` (default `120`), `max_rows` (default `120`), and `limits` (default `Limits {}`, enforced by `render_text` and ignored by `to_text`).
- `to_text` accepts any laid-out `Scene`, draws fills and strokes in layer order using directional box-drawing masks (merging corners, junctions, rounded rects, dotted and thick strokes), places arrowheads and `[*]` state markers, and draws labels last using `std.text` display widths.
- Labels and pie entries are measured, clipped, and placed by grapheme cluster (preserving combining marks, flags, skin-tone modifiers, and ZWJ sequences in Unicode mode); zero-width clusters (such as C0 controls) are omitted, and `TextOptions.Charset.Ascii` replaces each non-ASCII cluster with `?` repeated to its display width. Trailing spaces and trailing blank lines are trimmed; zero bounds, empty scenes, and non-finite coordinates are handled safely without unbounded allocation.

## pkg/ui adapter mapping

The planned adapter maps the `Scene` IR onto `pkg/ui` as follows:

- `TextMeasure` maps to `ui.engine.HostText.line` and `wrap`. `HeadlessMeasure` matches `HostText.headless()` at `7.8` pt per scalar for 13 pt text.
- `color.Rgba` maps to `ui.Color`, with identical linear sRGB `{ r, g, b, a }` `f32` fields.
- `Fill.Rect` maps to `ui.View.zstack_box` plus `ui.Style` with `corners: ui.CornerShape.{Rounded, Capsule, Circle, Sharp}`.
- `Fill.Tris` and `Scene.tris` map to `ui.View.tris` with `ui.engine.tri_solid`, `ui.engine.NO_CLIP`, and `sharp_bits` matching `ui.engine.TRI_SHARP_AB` (8), `TRI_SHARP_BC` (16), and `TRI_SHARP_CA` (32).
- `Stroke` maps to chunked `ui.View.canvas` (`<= ui.canvas.CTX_STROKES = 256` strokes per box) calling `ui.canvas.Ctx.{line, quad_bezier, arc}` with `ui.canvas.StrokeStyle`, `ui.CAP_ROUND`, and `ui.CAP_DASH`.
- `Label` maps to `ui.View.text_box` with `ui.Font` (`size_pt`, `align: ui.TextAlign.{Left, Center, Right}`).

`pkg/ui` uses the fixed pass order `quads -> tris -> images -> strokes -> glyphs`. When building a `Scene`, `pkg/mermaid` cuts edge strokes around label rectangles and unrelated node boxes, and cuts sequence lifelines around activation bars, notes, and block tag badges.

## Resource limits

`Limits.clamped` clamps each configured bound into `1..=ceiling`.

| Resource | Default | Ceiling |
| --- | --- | --- |
| Input bytes | 262,144 (256 KiB) | 1,048,576 (1 MiB) |
| Nodes | 400 | 1,500 |
| Edges | 1,500 | 4,000 |
| Sequence control events (`activate`, `deactivate`, `else`/`and`/`option`) | 6,000 (`4 * max_edges`) | 16,000 (`4 * max_edges`, reports `LimitKind.Edges`) |
| Sequence lifeline cuts | 65,536 | 65,536 (fixed layout cap, reports `LimitKind.Canvas`) |
| Subgraphs | 200 | 400 |
| Subgraph depth | 8 | 32 |
| Virtual dummy nodes | 3,000 | 3,000 (fixed layout cap) |
| Edge `minlen` | 1 | 8 (clamped per edge) |
| Label size / lines | 4,096 B / 64 lines | Fixed per-label cap |
| Total label budget | 262,144 B / 8,000 lines | Fixed cumulative cap |
| `classDef` / classes per node | 256 / 32 | Fixed cap |
| Class name / total class bytes | 256 B / 262,144 B | Fixed per-name and cumulative cap |
| Canvas dimension | 1,000,000 pt | Fixed width and height cap |

## Non-goals

- `%%{init: ...}%%` cannot raise resource limits.
- No `click` URL execution. `click` and `linkStyle` are ignored safely.
- No active content: the exporter never emits `<script>`, `<foreignObject>`, inline CSS `style`, event handler attributes, or URL-bearing SVG attributes such as `href`, `xlink:href`, or `url(...)` references (user text inside `<text>` is XML-escaped).
- No native UI or FFI dependency in this package. UI rendering belongs in the planned `pkg/ui` adapter.

## Limitations

- Only flowcharts (`flowchart`, `flowchart-v2`, `graph`), sequence diagrams (`sequenceDiagram`), state diagrams (`stateDiagram`, `stateDiagram-v2`), pie charts (`pie`), and class diagrams (`classDiagram`, `classDiagram-v2`) parse. Other diagram kinds, such as `erDiagram`, fail with `Error.UnsupportedDiagram`, and `may_draw` returns `false` for them.
- No streaming scene caches; each `layout` call lays out the whole diagram.
- Plain-text output carries no ANSI color escapes and crops scenes that exceed `TextOptions.max_cols` or `TextOptions.max_rows` (each capped at 1,024).
