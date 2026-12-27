# math.tex

Pure-Blood, zero-`unsafe` LaTeX/TeX math parser, OpenType `MATH` v1.0 metric reader, and TeXbook
Appendix G box-and-glue layout engine. Carries `caps: []`, depends only on `color` (pure-Blood,
`caps: []`, zero FFI), and has zero FFI and zero bundled font bytes.

| Module | Entry | Does |
|---|---|---|
| `math_tex.blood` | `typeset`, `typeset_with`, `typeset_font`, `layout_default` | parse-and-layout convenience entry points |
| `types.blood` | `MathDoc`, `Node`, `NodeId`, `MathBox`, `PlacedItem`, `Color`, `Tag`, `Limits`, `Macro`, `LayoutOptions`, `StyleState` | flat-arena AST, display primitives, colors, tags, tighten-only limits, macro definitions, style transitions, typed errors, hard caps |
| `metrics.blood` | `MathMetrics`, `MathMetrics.Axis`, `MathConstants`, `MathFont`, `FallbackMetrics`, `GlyphMetrics` | OpenType `MATH` metric trait (unified vertical/horizontal `MathVariants`), font storage, deterministic normalized fallback |
| `sfnt.blood` | `parse_font` | bounds-checked SFNT reader (`head`, `hhea`, `maxp`, `hmtx`, `cmap` 4/12, `MATH` v1.0 vertical and horizontal `MathVariants`) |
| `symbols.blood` | `lookup_symbol`, `lookup_operator`, `lookup_delimiter_*`, `map_math_alnum`, `tex_space_mu` | Greek, operators, delimiters, Unicode Math Alphanumerics, 8x8 TeX spacing |
| `macros.blood` | `expand_macros` | standalone bounded macro expander (`\newcommand`, `\renewcommand`, caller `Macro` slice) |
| `lexer.blood` | `lex_next`, `lex_text_group`, `decode_utf8_at` | bounded streaming LaTeX tokenizer, `%` comments, strict UTF-8 decoder |
| `parser.blood` | `parse`, `parse_bytes` | bounded recursive-descent parser into flat `MathDoc` |
| `layout.blood` | `layout` | Appendix G / OpenType `MATH` layouter emitting `MathBox` |

```blood
let box = math.tex.typeset("x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}", math.tex.LayoutOptions.display(16.0))?
```

## Contract

- **Coordinates (baseline-relative, y-up, points).** `y = 0.0` is the main baseline, `height >= 0.0`
  is ascent upward (`+y`), and `depth >= 0.0` is descent downward (`-y`). For `PlacedItem.Glyph` and
  `PlacedItem.Text`, `(x, y)` is the pen baseline origin. For `PlacedItem.Rule`, `(x, y)` is the
  bottom-left corner spanning `[x, x + width] x [y, y + height]`. For `PlacedItem.Line`, a stroked
  segment runs from `(x0, y0)` to `(x1, y1)` with stroke width `thickness`.
- **Zero bundled font bytes.** `pkg/math/tex` embeds no `.otf` or `.ttf` data. Callers pass an
  external OpenType `MATH` font file (for example macOS's preinstalled `STIXTwoMath.otf` or a
  packaged sidecar) to `parse_font`, or implement `MathMetrics` directly to supply host-queried
  tight glyph bounding boxes for CFF fonts (which omit `glyf` `yMin`/`yMax` headers).
  `MathMetrics` exposes axis-parameterized `MathVariants` lookups via `MathMetrics.Axis`
  (`.Vertical`, `.Horizontal`): `variant_count`, `variant`, `assembly_info`, and `assembly_part`.
  `FallbackMetrics` provides deterministic normalized proportions matching STIX Two Math when no
  font file is loaded.
- **Unicode mapping.** ASCII math identifiers map to Unicode Mathematical Alphanumeric Symbols
  (for example `x` -> `U+1D465`, `h` -> `U+210E` Planck constant). `\mathbb` honors its seven BMP
  holes (`C`, `H`, `N`, `P`, `Q`, `R`, `Z`), `\mathcal` honors its uppercase and lowercase BMP
  holes (`B`, `E`, `F`, `H`, `I`, `L`, `M`, `R`, `e`, `g`, `o`), and `\mathfrak` honors its five
  BMP holes (`C`, `H`, `I`, `R`, `Z`). `\boldsymbol` maps Latin letters, digits, and Greek letters
  (including variants, `\nabla`, and `\partial`) to Mathematical Bold Italic (bold for digits).
  ASCII `-` maps to `U+2212` (minus sign) and `'` maps to `U+2032` (prime, parsed as a standalone
  `Ord` atom rather than `^{\prime}`). Greek commands emit standard Unicode Greek code points
  (`\alpha` -> `U+03B1`, `\pi` -> `U+03C0`).
- **Supported scope.** Grouping `{...}`, inline and display styles (`\displaystyle`,
  `\textstyle`, `\scriptstyle`, `\scriptscriptstyle`), superscripts and subscripts (`x_i^2`,
  `x^2_i`), fractions and binomials (`\frac`, `\dfrac`, `\tfrac`, `\cfrac` with optional
  `[l]`/`[c]`/`[r]`, `\binom`, `\dbinom`, `\tbinom`), `\sqrt`, `\sqrt[n]`, big operators (`\sum`,
  `\prod`, `\int`, `\oint`, `\bigcup`, `\bigcap`, ...) and named operators (including
  `\operatorname{...}` and `\operatorname*{...}`) with `\limits`/`\nolimits`, stacking (`\overset`,
  `\underset`, `\stackrel`), modulo (`\bmod`, `\mod{...}`, `\pmod{...}`; unbraced `\mod` remains
  a named operator), negation (`\not` mapping
  standard relations to precomposed Unicode code points and overlaying `U+0338` as a `Rel` atom
  otherwise), stretchy delimiters (`\left...\right` with zero or more `\middle` delimiters, and
  explicit sizing `\big`/`\Big`/`\bigg`/`\Bigg` plus `l`/`r`/`m` variants, supporting `()`, `[]`,
  `\{`, `\}`, `\lbrace`, `\rbrace`, `|`, `\|`, `\vert`, `\Vert`, `\lvert`, `\rvert`, `\lVert`,
  `\rVert`, `\langle`, `\rangle`, `\lfloor`, `\rfloor`, `\lceil`, `\rceil`, `/`, `\backslash`,
  `.`), spacing (`~`, `\,`, `\:`, `\>`, `\;`, `\!`, `\ `, `\thinspace`, `\medspace`,
  `\thickspace`, `\negthinspace`, `\negmedspace`, `\negthickspace`, `\enspace`, `\quad`, `\qquad`),
  `\text{...}` and `\textrm{...}` (with `~` preserved as a space), alphabets (`\mathrm`, `\mathbf`,
  `\mathit`, `\mathbb`, `\mathcal`, `\mathfrak`, `\mathsf`, `\mathtt`, `\boldsymbol`,
  `\mathnormal`), accents, bars, and horizontal braces (`\hat`, `\widehat`, `\bar`, `\vec`, `\tilde`,
  `\widetilde`, `\dot`, `\ddot`, `\acute`, `\grave`, `\breve`, `\check`, `\mathring`, `\overline`,
  `\underline`, `\overbrace`, `\underbrace`; narrow glyph accents emit spacing modifier code points
  matching `\hat`/`\tilde` except `\vec` which emits `U+2192`, wide `\widehat`/`\widetilde` query
  horizontal `MathVariants` on `U+0302`/`U+0303` and fall back to the widest available glyph at the
  current font size (or spacing `U+02C6`/`U+02DC` when present in the font, no assembly reaches the
  target, and either the combining glyph is missing from the font or neither the base nor any
  available variant has positive width),
  `\overbrace`/`\underbrace` query `U+23DE`/`U+23DF` as `AtomKind.Op` with
  `LimitMode.Limits` and fall back to a 4-rule brace when wider than the base glyph, `\underline`
  and braces reuse `overbar_*` constants, and barless fractions (`\binom`/`\dbinom`/`\tbinom`) reuse
  `fraction_*` shift constants because `MathConstants` has no `stack_*` shift fields yet),
  extensible arrows (`\xrightarrow[below]{above}` on `U+2192` and `\xleftarrow[below]{above}` on
  `U+2190` as `AtomKind.Rel`, stretching via horizontal `MathVariants` or a rule shaft plus arrow
  glyph fallback with `0.5 em` total label padding and `upper_limit_*`/`lower_limit_*` spacing;
  groups of zero-extent, itemless empty atoms such as `{}` or `\phantom{}` stay empty while
  item-emitting or non-zero-extent groups such as `\text{}` are still placed and spacing-only
  labels still widen the arrow),
  phantoms (`\phantom`, `\hphantom`, `\vphantom`), framed boxes (`\boxed`), diagonal cancellations
  (`\cancel`, `\bcancel`, `\xcancel`), colors (`\color{...}`, `\textcolor{...}{...}`), top-level
  equation tags (`\tag{...}`, `\tag*{...}`; `\label` remains unsupported and fails with
  `ParseErrorKind.UnknownCommand`), common Greek/relation/arrow/harpoon/binary/miscellaneous symbols,
  `\substack{...}`, and environments (`matrix`, `pmatrix`, `bmatrix`, `Bmatrix`, `vmatrix`,
  `Vmatrix`, their starred `matrix*`..`Vmatrix*` variants with optional `[l]`/`[c]`/`[r]` alignment,
  `smallmatrix`, `cases`, `aligned`, `align`, `align*`, `split`, `gather`, `gather*`, `gathered`,
  and `array{colspec}` with `l`/`c`/`r`, `|` vertical rules, and `\hline`), all supporting optional
  `\\[dim]` row-spacing brackets.
- **Delimiter and environment conventions.**
  - `\middle` is accepted only directly inside `\left...\right` (not inside nested `{...}`),
    stretches to the same symmetric target height as the enclosing `\left` and `\right`, and is
    spaced as `Ord` (write `\,\middle|\,` for extra space).
  - `\big`, `\Big`, `\bigg`, and `\Bigg` target total heights of `1.2`, `1.8`, `2.4`, and `3.0`
    times the current font size, centered on the math axis, with atom classes `Ord` (bare), `Open`
    (`l`), `Close` (`r`), and `Rel` (`m`).
  - `\begin{env}` and `\end{env}` must match strictly, including trailing `*`. `Vmatrix` emits
    `U+2225` to match `\|`, `\Vert`, `\lVert`, `\rVert`, and `FallbackMetrics` delimiter extents.
    `align`/`align*`/`split` share `aligned` alternating right/left display-style layout (without
    equation numbering); `gather`/`gather*`/`gathered` center single-column display-style rows and
    reject `&`. `\substack{...}` is single-column (rejects `&`) and keeps `Script`/`ScriptScript`
    when already in a script style, otherwise using `Script`.
  - `array` column formats cap both columns and `|` rules at `limits.max_matrix_cells` (default
    `MAX_MATRIX_CELLS`), require at least one column, reject extra `&` cells past the declared
    count, and allow `\hline` (including repeated and trailing `\hline` after `\\`) up to
    `limits.max_items` (default `MAX_ITEMS`).
  - `\\[dim]` parses signed finite decimal TeX dimensions with units `pt` (`1`), `bp`
    (`72.27 / 72`), `pc` (`12`), `in` (`72.27`), `cm` (`72.27 / 2.54`), `mm` (`72.27 / 25.4`),
    `px` (`0.75`), `em` (`sz`), `ex` (`accent_base_height * sz`, or `0.43 * sz` if non-positive),
    and `mu` (`sz / 18`). Gaps whose magnitude exceeds `MAX_LOGICAL_DIM` fail layout with
    `LayoutErrorKind.LimitExceeded`; negative gaps clamp the effective inter-row gap at `0.0`.
- **Phantoms, boxes, cancellations, colors, and tags.**
  - `\phantom`, `\hphantom`, and `\vphantom` lay out their body (enforcing depth, visit, and
    `limits.max_items` limits), discard all emitted primitives, and return an `Ord` box keeping
    `(width, height, depth)`, `(width, 0, 0)`, or `(0, height, depth)`.
  - `\boxed{body}` shifts `body` by `rule_thickness + 0.3 * font_size` (using
    `max(0.01, fraction_rule_thickness) * font_size`) and emits four `PlacedItem.Rule` edges forming
    a closed rectangle with non-overlapping corners. `\cancel`, `\bcancel`, and `\xcancel` keep the
    body's extents and emit one or two `PlacedItem.Line` diagonals with the same rule thickness.
  - `\color{c}` (scoped to the enclosing row, group, or cell, without disturbing `Bin`/`Rel`
    spacing) and `\textcolor{c}{body}` parse `c` via `pkg/color` after trimming ASCII whitespace:
    hex (`#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`), `rgb(...)`/`rgba(...)`, and the 148 standard
    CSS/SVG named colors (ASCII case-insensitive; invalid or empty values fail with
    `ParseErrorKind.InvalidColor`). `Color` stores 8-bit sRGB with straight alpha.
    `MathBox.item_colors` stays empty when no emitted item is colored and is otherwise parallel to
    `MathBox.items`; `MathBox.item_color(index)` returns `.None` when uncolored or out of bounds.
  - `\tag{...}` (`Tag.Style.Parenthesized`) and `\tag*{...}` (`Tag.Style.Bare`) are accepted only in
    the top-level row (nested or argument-position `\tag` fails with
    `ParseErrorKind.UnexpectedToken`; a second `\tag` fails with `ParseErrorKind.DuplicateTag`).
    The tag text is stored in `MathDoc.text` / `MathBox.text` via `Tag.span` without adding an atom
    or altering equation geometry; `layout` validates `MathDoc.tag` bounds and UTF-8 boundaries.
- **Macro expansion (`expand_macros`).** `expand_macros(src, macros, limits = Limits {})` is a
  standalone, UTF-8-safe preprocessor returning expanded LaTeX ready for `parse` (with `macros`
  passed explicitly as `[Macro]`). Each `Macro { name, arity = 0, body }` requires a non-empty
  ASCII-letter `name` without a leading `\` (excluding `newcommand` and `renewcommand`), `arity` in
  `0..=9`, and `body` placeholders `#1`..`#9` (at most `arity`) plus `##` for a literal `#`.
  Inside macro bodies, `\<scalar>` escapes and `%` comments through end-of-line are kept verbatim
  (so `\#` and `#` inside a comment are not treated as placeholders), braces must be balanced
  (nesting past `max_depth` fails with `ParseErrorKind.DepthExceeded`; caller-supplied `Macro.body`
  allows up to `max_depth` nested `{...}` pairs, while the enclosing `{...}` counts toward
  `max_depth` for inline definition bodies, braced macro arguments, and verbatim text groups,
  leaving `max_depth - 1` nested pairs inside), and trailing unpaired `\` or unterminated `%`
  comments fail with `ParseErrorKind.InvalidMacro`. Duplicate caller-supplied names
  use last-wins order within the 256-entry cap, and caller-definition errors report `offset: 0`.
  Inline `\newcommand{\foo}[n]{body}`, `\newcommand\foo[n]{body}`, `\renewcommand{\foo}[n]{body}`,
  and `\renewcommand\foo[n]{body}` (with optional single-digit `[n]`) are supported in math text and
  stay active globally from the point of definition for the rest of the call (not scoped to
  `{...}`); `\def` and optional default arguments (`[n][default]`) are not supported. Duplicate
  `\newcommand`, undefined `\renewcommand`, malformed or unclosed definitions, invalid
  names/arities/placeholders, and missing arguments fail with `ParseErrorKind.InvalidMacro`
  (unclosed braced arguments fail with `ParseErrorKind.UnclosedGroup`). `%` comments in math text,
  escaped bytes, and text-group commands (`\text`, `\textrm`, when not shadowed by a user macro) are
  copied verbatim, while `%` comments separating macro arguments or `\newcommand`/`\renewcommand`
  components are skipped as trivia (matching TeX). Across both substitution and expansion
  boundaries, when an appended non-empty chunk begins with an ASCII letter immediately after a
  control word, a single space is inserted (and charged against `max_expanded_bytes`) to prevent
  token pasting. At most 256 caller-supplied entries (including duplicates) and 256 stored macro
  definitions are permitted per call, with a 65,536-byte aggregate definition budget across `name`
  and `body` bytes of all caller-supplied entries (including duplicates) and inline definitions;
  exceeding either cap, `max_macro_expansions`, `max_macro_depth`, or `max_expanded_bytes` (checked
  against both emitted output and cumulative substituted bytes) fails with
  `ParseErrorKind.MacroLimitExceeded`. Nested errors report the outermost `\` offset in `src`.
- **Hard bounds, `Limits`, and zero traps.** All inputs are rejected with typed `ParseError`,
  `FontError`, `LayoutError`, or `Error` values carrying byte offsets where applicable:
  `MAX_INPUT_BYTES = 16_384`, `MAX_TOKENS = 8_192`, `MAX_NODES = 8_192`, `MAX_LIST_CHILDREN = 8_192`,
  `MAX_DEPTH = 64`, `LAYOUT_MAX_DEPTH = 264`, `MAX_ITEMS = 4_096`, `MAX_MATRIX_CELLS = 1_024`,
  `MAX_MACRO_EXPANSIONS = 256`, `MAX_MACRO_DEPTH = 16`, `MAX_EXPANDED_BYTES = MAX_INPUT_BYTES`
  (`16_384`; the default ceilings align, and callers who tighten `max_input_bytes` must also tighten
  `max_expanded_bytes` if they require `expand_macros` output to fit `parse(expanded, limits)`),
  `MAX_SFNT_TABLES = 256`, `MAX_LOGICAL_DIM = 4096.0`, `MAX_FONT_SIZE = 256.0`. `parse`,
  `parse_bytes`, `layout`, `layout_default`, `typeset`, `typeset_with`, `typeset_font`, and
  `expand_macros` all accept a trailing defaulted `limits: Limits = Limits {}` and apply
  `Limits.clamped()`, which is tighten-only: every field defaults to and is clamped to its `MAX_*`
  ceiling. `max_macro_expansions` and `max_macro_depth` clamp into `0..=MAX_*`, where `0` is the
  literal cap ("at most 0", not "unlimited"; `max_macro_expansions == 0` disables both invocations
  and inline definitions while passing macro-free input through, whereas positive
  `max_macro_expansions` counts invocations only so inline definitions check only for `== 0` and
  repeated `\renewcommand` does not consume it); the other eight fields clamp into `1..=MAX_*`.
  `LAYOUT_MAX_DEPTH` and the internal layout visit cap remain fixed safety ceilings. All SFNT reads
  and offsets are checked against overflow and table bounds. All emitted `f32` coordinates are
  verified finite; layout output is deterministic.

## Rendering in `pkg/ui`

`pkg/ui` currently declares native `ffi` bindings (alongside `caps: []`) and `ui.engine.TextRun` accepts
UTF-8 byte runs without a raw `u16` glyph-ID mode yet, while `ui.engine.GlyphInst` is indexed in
physical atlas pixels. To preserve `pkg/math/tex`'s strict `caps: []` and zero-FFI boundary (only
`pkg/color`), this package does not depend on `pkg/ui`.

Callers embedding a `MathBox` at top-left `(origin_x, origin_y)` in `pkg/ui`'s y-down point space
convert coordinates by placing the baseline at `baseline_y = origin_y + math_box.height` and emitting
each item.

**Important font-mode contract:** when a `MathBox` is laid out with `parse_font` / `MathFont`,
discrete size variants and `GlyphAssembly` parts share the base `codepoint` and differ only by
`glyph_id`. Drawing them by UTF-8 `codepoint` would draw the base glyph (or repeated base
parentheses). Therefore:
- A **codepoint-only** renderer (such as current UTF-8 `ui.engine.TextRun`) MUST lay out with
  `FallbackMetrics` (or a `MathMetrics` implementation that reports zero variants and assemblies).
- A **`MathFont`** renderer MUST draw `glyph_id` directly from the exact loaded font face once
  `pkg/ui` exposes a glyph-ID `TextRun` mode.

```blood
// Codepoint-only callers lay out with FallbackMetrics (glyph_id == 0, scaled sizes).
// Glyph-ID callers lay out with MathFont and render glyph_id from that exact face.
let baseline_y = origin_y + math_box.height
for i in 0..math_box.items.len() {
    let item_ink = match math_box.item_color(i) {
        .Some(c) => to_ui_color(c)
        .None => ink
    }
    match math_box.items[i] {
        .Rule { x, y, width, height } => {
            // Convert bottom-left y-up corner to top-left y-down rect.
            let top_y = baseline_y - (y + height)
            emit_quad_rect(origin_x + x, top_y, width, height, item_ink)
        }
        .Line { x0, y0, x1, y1, thickness } => {
            emit_line(origin_x + x0, baseline_y - y0, origin_x + x1, baseline_y - y1, thickness, item_ink)
        }
        .Glyph { x, y, size, codepoint, glyph_id } => {
            let pen_y = baseline_y - y
            if glyph_id != 0 {
                emit_glyph_id(origin_x + x, pen_y, size, glyph_id, item_ink)
            } else {
                emit_utf8_scalar(origin_x + x, pen_y, size, codepoint, item_ink)
            }
        }
        .Text { x, y, size, byte_off, byte_len } => {
            if math_box.text_at(byte_off, byte_len) is .Some(run) {
                emit_utf8_text(origin_x + x, baseline_y - y, size, run, item_ink)
            }
        }
    }
}
```