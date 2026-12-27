# html

WHATWG HTML character reference decoding, sealed `Html`, `Css`, `Js`, and `Url` types, `Srcset`,
`Css.Value`, `Style`, `Attr` and `Attrs`, context-aware `html"..."` and `html.strict"..."` string
interpolators (`Interpolator`, `Render`, `Json`), `Buffer` and `Tag` builders, small combinators,
attribute-name validation, and context-aware escapers for HTML text, attributes, JavaScript, CSS,
and URLs. Pure Blood (`caps: []`), no FFI, no C, and no I/O.

```blood
let title = html.decode_entities("Tom &amp; Jerry &notit; &#x20AC; &#128; &#00000065")
let href = html.Url.parse("/search?q=a%20%26%20b&page=2")?
let style = html.Style.new().set("color", html.Css.Value.hex("#1a2b3c")?)
let attrs = html.Attrs.new().class("btn").style(style).url("href", href)
let page = html.strict"""
    <!DOCTYPE html><a $attrs>$title</a>
    """?
let _ = page.as_str()
```

## Character references

- `decode_entities(s)` decodes HTML character references in `DecodeContext.Data`.
- `decode_entities_in(s, context)` decodes in `DecodeContext.Data` or
  `DecodeContext.Attribute` per WHATWG HTML §13.2.5.72-§13.2.5.80.
- `decode_entities_into(src, context, mut out)` appends decoded bytes into `out`,
  preserving surrounding raw bytes (including ill-formed UTF-8) verbatim.
- `named_entity_into(name, mut out)` looks up an exact semicolon-terminated WHATWG name
  (without `&` or `;`), writes `1..=6` UTF-8 bytes into `out`, and returns the byte count
  (`0`, leaving `out` untouched, if unknown or if `out` is too small) with zero heap
  allocations.
- Covers all 2,231 WHATWG `entities.json` entries (2,125 semicolon-terminated names,
  including 93 dual-codepoint entries, plus all 106 semicolon-less names), longest-match
  consumption, decimal and `&#x`/`&#X` hex numeric references (unlimited digits saturating
  at `0x11_0000`, optional `;`), Windows-1252 C1 remapping for `0x80..=0x9F`, and
  `U+FFFD` replacement for `0`, surrogates, and values above `0x10_FFFF`.
- Two entries (`&nGt;` and `&nLt;`) expand from 5 encoded bytes to 6 UTF-8 bytes
  (worst-case output ratio `6/5`); every other entry is `<=` its encoded length.

## Sealed types and errors

`Html`, `Css`, `Js`, and `Url` each store a `priv text: str`, derive `Eq` and `Show`, and expose
`raw_trusted(move s)`, `as_str(v) -> view str`, `into_str(move v) -> str`, and
`is_empty(v) -> bool`. `raw_trusted` is the unchecked escape hatch; pass only program-controlled
or already-escaped values.

- `Html` also provides `Html.empty()` (zero allocations), `Html.concat(parts)`, and `std.Default`.
- `Js` wraps trusted inline script source for `Buffer.script` and `html"..."`.
- `Error` (`@derive(Eq, Show)`) has `UnsafeUrl { value }`, `DisallowedHole { context }`,
  `InvalidTag { tag }`, `InvalidAttr { name }`, `InvalidCss { value }`,
  `InvalidMediaType { value }`, and `MalformedTemplate { at }`.

## URLs and `Srcset`

Unlike `std.url.Url` (a general-purpose structured parser for arbitrary schemes), `html.Url` is a
sealed, scheme-allowlisted URL string for HTML sinks and `Css.Value.url`. Scheme filtering does not
establish origin or resource trust.

- `Url.parse(s)` trims leading/trailing ASCII bytes `<= 0x20`, strips embedded TAB/LF/CR per
  WHATWG URL §4.3, rejects remaining ASCII controls (`< 0x20` or `0x7F`), and allows relative
  references plus `http:`, `https:`, `mailto:`, and `tel:` (sharing `is_safe_url`'s allowlist).
- `Url.parse_local(s)` accepts only same-origin paths starting with a single `/`, rejecting `//`,
  `/\`, leading whitespace, and every ASCII control byte (including NUL/TAB/LF/CR/DEL) without
  stripping.
- `Url.from_data(media_type, bytes)` base64-encodes `bytes` for exact, ASCII case-insensitive,
  parameter-free non-active types: `image/{png,jpeg,webp,gif,avif,x-icon}`, `font/woff2`,
  `application/wasm`, and `audio/{mpeg,ogg,wav}`.
- `Url.from_cid(id)` validates both the raw spelling and single-pass percent-decoded RFC 2392
  content ID via `std.url.decode_segment` (no `cid:` prefix or `<...>`, no raw or encoded
  whitespace, controls, or HTML/URL delimiters; literal `+` and `%25` allowed; at most one
  interior `@`) and emits `cid:<id>`.
- `Url.with_query(move base, query)` appends `[(str, str)]` pairs before any `#fragment` using
  RFC 3986 §2.3 percent-encoding (`std.url.QueryEncoding.Percent`, `%20` not `+`, safe for
  `mailto:`), preserving existing queries and returning `base` unchanged when `query` is empty.
  Insertion is syntactic before the first `#` (opaque schemes are not special-cased).
- `Url.invalid()` returns `about:invalid`.
- `Srcset` (`new`, `width`, `density`, `as_str`, `into_str`, `is_empty`, `std.Default`) skips empty
  URLs, `data:` URLs whose mandatory `,` is missing or trailing, `width_px == 0`, and non-finite or
  `<= 0.0` densities, and percent-encodes ASCII whitespace/controls plus leading and trailing
  commas (keeping interior commas such as in non-empty `data:` URLs) so one `Url` cannot inject
  another candidate.

## CSS values, `Style`, and `Css`

- `Css.Value` (`as_str`, `into_str`, `is_empty`): `hex` (`#rgb`/`#rgba`/`#rrggbb`/`#rrggbbaa`),
  `rgb` and `oklch` (CSS Color 4 space-separated; `l` and `a` clamped to `0..=1` with `NaN` as
  `0`, negative/non-finite `c` and non-finite `h` as `0`), dimensions
  `px`, `rem`, `em`, `percent`, `vw`, `vh`, `ms`, `deg`, `number`, `mm`, `pt`, `in` (non-finite
  floats and `-0.0` become `0`), `list` (space-joined non-empty items), `keyword`
  (`^[a-zA-Z0-9_-]+$`), `str` and `url` (double-quoted via `escape_css_string_into`), and `var_ref`
  (`^--[a-zA-Z0-9_-]+$`).
- `Style` (`new`, `set`, `var`, `merge`, `is_empty`, `std.Default`): zero-allocation when empty.
  Accepts standard properties (`^[a-zA-Z-]+$` with at least one letter, lowercased and matched
  case-insensitively) and custom properties (`^--[a-zA-Z0-9_-]+$`, case-sensitive). Invalid names
  and empty values are ignored without recording an error.
- `Css` (`empty`, `vars`, `layer`, `layer_order`, `join`, `from_style`, `std.Default`): `vars`
  restricts selectors to `:root`, `.ident`, `#ident`, and `[data-<name>="<value>"]`. `layer` and
  `layer_order` accept `.`-separated ASCII CSS identifiers excluding CSS-wide keywords.

## Attributes (`Attr`, `Attrs`, `classes`)

One shared policy governs `attr`, `attr_strict`, `flag`, `Attrs`, `Tag`, and `Buffer`: names must
pass `is_valid_attr_name` (WHATWG HTML §13.1.2.3: non-empty valid UTF-8, no C0/DEL/C1 controls,
space, `"`, `'`, `>`, `/`, `=`, or Unicode noncharacters), and cannot be `on*` handlers,
JS-expression attributes (`data-on-*`, `data-on:*`, `hx-on:*`, `hx-on-*`, `data-hx-on:*`,
`data-hx-on-*`, `x-on:*`, `@*`), or typed-only attributes (`srcdoc`, `srcset`, `imagesrcset`,
`style`), all matched ASCII case-insensitively. For raw string values, URL-bearing local names
(after any `:`, so `xlink:href` is covered): `href`, `src`, `action`, `formaction`, `poster`,
`cite`, `data`, `background`, and `ping` must pass `is_safe_url` (every ASCII-whitespace-separated
token for `ping`). Typed `Url` setters (`Attrs.url`, `Tag.url`) accept sealed `Url` values,
including `data:`, `cid:`, and `about:invalid` (still rejecting `ping` values containing ASCII
whitespace).

- `attr`, `attr_strict`, `attr_if_some`, `attr_if`, `flag`, `Attr.raw_trusted`, `Attr.is_empty`,
  `Attr.error`, and `classes(items)` (splits truthy entries on ASCII whitespace, deduplicates).
- `Attrs` (`new`, `set`, `set_strict`, `set_if_some`, `flag`, `class`, `class_if`, `style`,
  `css_var`, `data`, `aria`, `url`, `srcset`, `srcdoc`, `json`, `raw_trusted`, `merge`, `error`,
  `is_empty`, `std.Default`): zero-allocation when empty, never emits a duplicate attribute name
  (ASCII case-insensitive; ordinary stored attributes preserve caller casing such as `viewBox`,
  while `class` and typed `style` are emitted under canonical lowercase names). `set("class", ...)`
  replaces the class list; `class` and `merge` append and deduplicate; `merge` merges `Style` and
  lets `other` win on duplicate names; `data` blocks `data-on-*`, `data-on:*`, `data-hx-on:*`, and
  `data-hx-on-*`; `srcset` allows only `srcset`/`imagesrcset`; `srcdoc` entity-escapes `Html`;
  `raw_trusted` bypasses policy while still requiring `is_valid_attr_name` and
  HTML-attribute-escaping the value.

## Templates (`html"..."`, `html.strict"..."`, `Render`, `Json`)

`html.begin` (`@interpolator`) backs `html"..."` and `html"""..."""` via `Interpolator` (`lit`,
`val`, `finish`, `finish_strict`, `text`, `html`, `record_error`, `with_buffer`).
`html.strict.begin` in `namespace html.strict` (`strict.blood`) backs `html.strict"..."?` and
`html.strict"""..."""?` via `html.strict.Interpolator`, delegating to `html.begin` and
`Interpolator.finish_strict`.
`html"..."` is infallible and fails closed: rejected URLs become `about:invalid`, disallowed holes
emit nothing (`x-invalid` in tag/attribute names; `""` for an empty unquoted attribute value), and
malformed templates or incomplete tracked constructs return `Html.empty()` (ordinary HTML elements
such as `<p>` do not require matching end tags). `html.strict"..."?` surfaces the first latched
`Error`. Empty templates (`html""`, `html.strict""`) perform zero heap allocations; initial
capacity hints are clamped. Static literals allow normal HTML comments (including MSO conditional
comments), `<!DOCTYPE>`, and inline `<svg>`/`<math>`. Raw NUL (`0x00`) becomes literal `U+FFFD` in
static text (including static unquoted attributes), data, RCDATA, quoted attributes, and raw
blocks; interpolated values emit `&#65533;` in unquoted attributes, `\00fffd ` in CSS strings, and
`\ufffd` in JS strings; dynamic URL attributes keep raw NUL from interpolated text until
`Url.parse` trims leading/trailing or rejects embedded NUL.

- `Render` (`fn render_into(v: Self, mut b: Interpolator)`) is pure and implemented for `()`, `str`,
  `bool`, `u8`..`u64`, `i8`..`i64`, `f32` (shortest decimal without trailing `.0`, sharing
  `push_f32_shortest_compact` with `css.blood`), `f64` (matching `Buffer.f64`), `Html`, `Css`,
  `Css.Value`, `Style`, `Js`, `Url`, `Srcset`, `Attr`, `Attrs`, `Json` (sealed, `@derive(Eq, Show)`,
  encoded from a borrowed `T: std.Json` via `html.json(value)`), `Option<T>`, `Vec<T>`, and `[T]`
  (`T: Render`). For borrowed `view str` values in template holes, pass `slice.to_owned()` (or call
  `Interpolator.text(slice)` inside `render_into`); for fixed-size arrays `[T; N]`, pass a slice
  `arr[0..N]`. Calling `Interpolator.lit` inside `render_into` is refused with
  `DisallowedHole("literal")`. `Vec<T>` and `[T]` dispatch each element through `Interpolator.val`,
  and every `Interpolator.val` and write call runs the same context preflight as an outer hole (so
  nested empty values such as `()` or `Option.None` are also refused in disallowed sub-lexer
  states).
- `Interpolator.with_buffer` runs `body: (mut Buffer) -> ()` in a nested mark scope only in data
  context (inheriting `Buffer`'s subtree guards and closing any unpaired text-only element opened
  via `Buffer.open` with `InvalidTag`). Both `Interpolator.val` and `Interpolator.with_buffer` move
  any prior latched error outside the callback without cloning, so `Buffer.error` inside `body`
  reports only errors recorded during `body`; the prior error is restored on return (except inside
  `Buffer.render` when `Buffer.clear` was called without replacing the builder, including inside a
  failing inner rollback). Calling `Buffer.clear` inside a template marks it malformed, discards
  errors recorded during `body`, restores any error recorded before `with_buffer`, and otherwise
  latches `MalformedTemplate`.
- **Callback replacement guard:** `Buffer` and `Tag` carry a plain `u64` ID (shared by
  `Interpolator` via its owned `Buffer`), initialized to `0` and lazily minted via
  `std.sync.next_unique_id` on `mut` scoped-callback entry (so `Buffer.new` and hole-free templates
  skip the counter; holes and scoped callbacks are runtime-only, unique until 64-bit wraparound).
  On an ID or scope mismatch at exit (when a callback replaces `mut Interpolator`, `mut Buffer`, or
  `mut Tag` with a distinct builder, directly or in a nested callback), each enclosing scope resets
  the builder to empty top-level HTML, rotates its ID, discards swapped-in bytes and errors recorded
  inside that scope, restores the error saved before that scope, and otherwise latches
  `MalformedTemplate` (`at: 0` on `Buffer`, static offset on `Interpolator`, which also marks the
  template malformed so `finish` returns `Html.empty()`). Because `std.Clone` is structural in Blood
  0.0.22, cloning a builder duplicates its ID; this guards against swapping in a distinct builder,
  not adversarial cloning, since callbacks in `pkg/html` are trusted code with `raw_trusted` already
  in scope.

| Context | `str`/num/`bool` | `Html` | `Url`/`Srcset` | CSS types | `Js`/`Json` | `Attr`/`Attrs` |
| --- | --- | --- | --- | --- | --- | --- |
| Data | text-esc | raw (HTML) | text-esc | text-esc | text-esc | no |
| RCDATA/RAWTEXT | text-esc | text-esc | text-esc | text-esc | text-esc | no |
| Attr list (`<div $a>`) | no | no | no | no | no | emit |
| Quoted plain attr | attr-esc | attr-esc | attr-esc | attr-esc | `Json` only | no |
| Unquoted plain attr | unq-esc | no | unq-esc | no | no | no |
| URL attr / `ping` | `Url.parse` | no | `Url` only | no | no | no |
| `srcset` (whole, 1) | no | no | `Srcset` only | no | no | no |
| `srcdoc` (whole) | 2x esc | attr-esc | no | no | no | no |
| `style` attr (code) | no | no | no | attr-esc | no | no |
| `<style>` | quoted str | no | no | code only | no | no |
| `<script>` | quoted str | no | no | no | code only | no |
| JS-expr attr | no | no | no | no | `Js` only | no |
| Name, `on*`, comment, CDATA, end | no | no | no | no | no | no |

Here "CSS types" means `Css`, `Style`, and `Css.Value`; `no` latches `DisallowedHole`; `attr-esc`
(and `Js`/`Url`/`Srcset` in attribute values; `Json` is quoted-only) uses unquoted escaping when
the attribute is unquoted; `raw (HTML)` means unrestricted HTML only; `srcset (whole, 1)` covers
`srcset` and `imagesrcset` and accepts at most one sealed `Srcset` with no static bytes;
`srcdoc (whole)` forbids mixing static bytes with holes; `quoted str` excludes CSS `url(...)` and
pending escapes, and includes JS template text outside `${...}`; and the last row covers tag names,
attribute names, `on*`, comments/declarations, CDATA, and end tags (rejected even for `()` and
`Option.None`).

- **Attributes and trust boundaries:** `Interpolator` shares `attr.blood`'s attribute classification
  and `AttrFilter`. Dynamic URL attributes (and `ping`) decode numeric and syntax-relevant named
  character references (ASCII, Unicode `White_Space` and BOM, semicolon-less names, and names
  shadowing them) via `DecodeContext.Attribute` across the full value and run `Url.parse` (per
  ASCII-whitespace token for `ping`), catching split or entity-encoded schemes; other
  semicolon-terminated `&name;` references with an ASCII-letter-led alphanumeric name of at most
  31 bytes and no semicolon-less prefix (such as `&euro;` or `&zzz;`) remain verbatim in
  serialized URLs and `Error.UnsafeUrl` payloads, while unmatched names with a semicolon-less
  prefix (such as `&notanentity;`), digit-led names, and names over 31 bytes are treated as literal
  and escaped in serialized URLs. A sole sealed `Url` hole passes through (`data:`, `cid:`,
  `about:invalid`; `ping` still rejects ASCII whitespace). `srcset`/`imagesrcset` reject mixing
  static bytes with holes or concatenating multiple `Srcset` holes (clearing the value), and
  `srcdoc` rejects mixing static bytes with holes (clearing the value). `Attr`/`Attrs` spreads
  insert separating spaces only when needed, propagate latched `Attr`/`Attrs` errors, and strip
  `src`, `href`, `xlink:href`, and `type` on `<script>` (latching `InvalidAttr`). By contrast, a
  direct `<script src="$url">` (or `href`/`xlink:href` on foreign `<script>`) is checked only as a
  URL attribute and therefore permits scheme-allowed external origins such as `https:`; origin
  allowlisting (including `<base>`) and `<meta http-equiv="refresh">` content validation are outside
  this attribute matrix. `=` immediately in attribute-list position and static `"`, `'`, `<`, `=`,
  or `` ` `` in unquoted attribute values fail as `MalformedTemplate`.
- **Raw text and sub-lexers:** HTML `<style>`, `<script>`, and `TEXT_ONLY_TAGS` (`buffer.blood`)
  neutralize closing tags (and `<!--` in `<script>`) across hole and chunk edges (`<\2f `, `<\/`,
  `<\!--`, `&lt;`). HTML `<script>` tracks WHATWG script-data escaped/double-escaped states and
  refuses holes inside them (marking the template malformed). Separate conservative sub-lexers live
  in `interpolator/css.blood` and `interpolator/js.blood`. The CSS lexer recognizes `<!--` as a
  standalone CDO token boundary (so `<!--url(...)` still enters `url(...)`), refuses holes in
  comments, pending escapes (including 1-6 digit hex escapes and their optional single whitespace
  terminator), and `url(...)` through its closing `)` (treating `#url`/`@url` as non-function
  tokens), and fails closed on unescaped string newlines, escaped or non-ASCII/NUL function names,
  and non-whitespace tokens between a quoted `url("...")` string and `)`. The JS lexer avoids
  keyword tables and guessed token boundaries: it treats bare `/` as a regex only at script start,
  after a proven division `/`, or after `( [ { , ; : ? = ! ~ & | ^ * % < >`, and as division only on
  the same line after a closed string/template/regex literal, `]`, or plain ASCII decimal digits not
  continuing an identifier or non-ASCII byte. A line terminator invalidates a previously proven
  division goal (turning `Div` into `Ambiguous`, while a `Regex` goal such as after `=` stays
  `Regex`). The lexer stays `Ambiguous` for the rest of the `<script>` on bare `/` after anything
  else (including identifiers and keywords such as `a / b` or `return /.../`, `)`, `}`, `.`, `+`,
  `-`, `#`, `@`, non-ASCII bytes, and a line terminator following a division goal), on `\` or
  static raw NUL in code, `#!`, Annex B `<!--`, line-start `-->`, template `${`,
  nested `[` in regex classes, and unescaped newlines in strings/regexes; it
  also refuses holes in incomplete string/template escapes (`\`, `\r`, `\xHH`, `\uHHHH`, `\u{...}`,
  and `\0`..`\7` digit runs). Inside `<svg>`/`<math>`, `<style>` and `<script>` are parsed in HTML5
  Data state: `Css`/`Js` escape `<`, `>`, `&`, and NUL, literal HTML newlines (`CRLF` and bare `CR`
  to `LF`, WHATWG §13.2.3.5) are normalized across chunk boundaries before decoding numeric and
  syntax-relevant entities for sub-lexing (shared with `style` attributes; unmatched
  semicolon-terminated `&name;` references with an ASCII-letter-led alphanumeric name of at most
  31 bytes and no semicolon-less prefix map to `U+FFFD`, which is exact for every omitted WHATWG
  entity and can conservatively reject otherwise valid holes after such unknown literal `&name;`
  spans; outer holes and nested `Interpolator.val` or write calls inside `render_into` right after
  a trailing literal `CR` are refused and taint the sub-lexer), trailing `<` before a
  hole becomes `&lt;`, open `&[A-Za-z0-9#]*`
  suffixes are tracked incrementally across static segments and refuse following holes, and
  non-closing tag starts fail
  as `MalformedTemplate`. `Json` in `<script>` shares `escape_js_value_into`'s JSON escaper (same
  `__proto__` caveat as below).
- **Foreign and restricted HTML:** the scanner tracks `<svg>`, `<math>`, `<select>`, and
  `<template>` using `buffer.blood`'s constants (`RESTRICTED_HTML_TAGS`, `TEXT_ONLY_TAGS`,
  `FOREIGN_BREAKOUT_TAGS`, `FONT_BREAKOUT_ATTRS`, `FOREIGN_BLOCKED_TAGS`, and `INTEGRATION_*`).
  Unclassified `Html` is refused inside those subtrees with `InvalidTag("html")` (matching
  `Buffer.html`; use `with_buffer` for dynamic `<option>` or SVG children). SVG `<title>`, `<desc>`,
  `<foreignObject>`, MathML text integration points, and HTML-encoded `annotation-xml` (first
  `encoding` wins, including entities, dynamic values, and spread `Attr`/`Attrs`) enforce
  `Buffer`'s integration-point tag subset (via the shared `SVG_HTML_INTEGRATION_TAGS` in
  `buffer.blood`, while `Buffer.element_with` additionally keeps `title` text-only via
  `TEXT_ONLY_TAGS`) and exact top-of-stack end tags; unmatched foreign end
  tags fail as `MalformedTemplate`. `FOREIGN_BREAKOUT_TAGS` pop the enclosing foreign run (`font`
  only with `FONT_BREAKOUT_ATTRS`). `FOREIGN_BLOCKED_TAGS` allow static attributes and refuse all
  dynamic attribute values and spreads. Inside `RESTRICTED_HTML_TAGS`, `svg`/`math` fail with
  `InvalidTag`, `<style>`/`<script>` refuse all holes, and non-closing tag starts inside
  `<style>`/`<script>`/`TEXT_ONLY_TAGS` fail as `MalformedTemplate`. `<plaintext>` fails as
  `MalformedTemplate`, `<frameset>` fails with `InvalidTag`, and incomplete tag syntax (such as
  `<div` or an unclosed attribute), unclosed comments/CDATA, unclosed raw/text-only elements, or
  unclosed tracked subtrees fail as `MalformedTemplate` on finish (ordinary HTML elements such as
  `<p>` are not tracked).

## `Buffer`, `Tag`, and combinators

`Buffer` builds an HTML document in one doubling buffer with conservative HTML/SVG/MathML context
tracking (not a full HTML5 tree builder) and text-only guards, latches the first refused `Error`,
and seals into `Html` via `finish` (fail-closed; auto-closes an unclosed `open` text-only element)
or `finish_strict` (`fails { Error }`; also fails on an unclosed `open` text-only element) without
copying valid UTF-8 again.

- Lifecycle and inspection: `new`, `with_capacity(capacity)`, `clear` (keeps capacity, invalidates
  prior marks), `len`, `is_empty`, `as_bytes() -> [u8]`, `to_str() -> str` (copies, matching
  `std.text.Builder.to_str` because `std.bytes.Bytes` cannot borrow a `view str`), `error`,
  `mark() -> Buffer.Mark` (opaque `Copy` checkpoint), `rollback(mark) -> bool` (restores byte
  length, text-only guard, and clears errors latched after `mark`; rejects marks from another scope
  or invalidated by `clear`, callback replacement, or an earlier state-changing `rollback` that
  truncated bytes or cleared a latched error in the same scope; `mark` must come from the same
  `Buffer`), and `with_rollback` (nested mark scope; restores length, markup context, text-only
  state, and latched error on failure, or leaves `b` empty in top-level HTML with the saved error
  if `body` called `clear`, or with the saved error else `MalformedTemplate(0)` if `body` replaced
  its `mut Buffer` with a distinct builder).
- Content: `doctype` (unrestricted HTML only), `raw_trusted`, `html` (assumes a balanced HTML
  fragment in unrestricted HTML; text-only escaping takes precedence and escapes `h` without
  latching an error, even inside `svg` -> `title` or other restricted subtrees; otherwise refused
  inside `<svg>`, `<math>`, `<select>`, and `<template>` subtrees with `InvalidTag("html")`),
  `render(value)` (renders any `Render` value straight into `b` in its current data or text-only
  context, preserving latched errors and `Mark`/`with_rollback`, replacing emitted NUL with
  `U+FFFD`), `text`, `u64`, `i64`, `f64(n, decimals = .None)`, `js_string`, `js_value`,
  `css_string`, and
  `comment` (WHATWG §13.1.6: NUL to `U+FFFD`, breaks `<!--`, `-->`, `--!>`, leading `>`/`->`, and
  trailing `-`; refused inside text-only elements).
- Elements and attributes: `open`, `close`, `element`, `void_element`, `element_with`, and
  `void_element_with` accept ASCII-letter-initial `[A-Za-z0-9-]*`, rejecting `script`, `style`,
  `plaintext`, and `frameset` (latching `InvalidTag`). Unpaired `open`/`close` refuse `svg`,
  `math`, `select`, and `template` and are refused anywhere inside their subtrees; keep
  `open`/`close` balanced and use `element_with` there. `element_with` conservatively tracks SVG vs
  MathML namespaces, restricted HTML (`select`/`template`, refusing `svg`/`math` where classic
  `in select` or `template` + `col` can ignore them), non-HTML MathML `annotation-xml` (`svg`
  enters SVG; other children stay in MathML), and integration points (SVG `foreignObject`/`desc`,
  plus `title` which stays restricted to escaped text below; MathML `mi`/`mo`/`mn`/`ms`/`mtext`;
  and MathML `annotation-xml` whose first `encoding` is `text/html` or `application/xhtml+xml`).
  Inside integration points, only a stack-balanced HTML
  subset plus nested `svg`/`math` is accepted so descendants cannot pop enclosing foreign elements:
  flow containers, phrasing-only blocks (restricting descendants to phrasing tags and `svg`/`math`),
  non-formatting phrasing tags, and phrasing void tags (plus `hr` outside phrasing-only blocks)
  only via `void_element` / `void_element_with`; see `INTEGRATION_FLOW_TAGS`,
  `INTEGRATION_PHRASING_BLOCK_TAGS`, `INTEGRATION_PHRASING_TAGS`, and
  `INTEGRATION_VOID_PHRASING_TAGS` in `buffer.blood`. Table, form, `select`, `template`, list/ruby
  auto-closing, scoping, document, text-only, `mglyph`/`malignmark`, and active-formatting tags are
  refused there. Foreign content refuses WHATWG §13.2.6.5 breakout start tags and SVG animation tags
  that can target URL/style attributes (`FOREIGN_BREAKOUT_TAGS` and `FOREIGN_BLOCKED_TAGS` in
  `buffer.blood`). `element_with` runs in a nested mark scope and rolls back its partial bytes,
  context, text-only state, and latched error if `body` fails (same `clear` and callback-replacement
  handling as `with_rollback`; `void_element_with` likewise guards `mut Tag`). Outside integration
  points, HTML void helpers accept only `HTML_VOID_TAGS`
  (WHATWG §13.1.2) plus empty `svg`/`math` roots (outside `select`/`template`); void helpers emit
  `/>` for foreign elements (including empty `svg`/`math` roots) and refuse text-only tags in all
  contexts. Where allowed (including SVG `title`), text-only elements (`TEXT_ONLY_TAGS` in
  `buffer.blood`) restrict writes to escaped text (refusing nested tags, comments, `attr`,
  `attr_url`, `doctype`, `style`, and script helpers, and escaping `html` without latching an
  error; `raw_trusted` stays unchecked).
  `Tag` (`attr`, `flag`, `url`, `attrs`) borrows the buffer's storage via `std.mem.take` for
  zero-allocation valid writes when preallocated (refusals may allocate to clone the latched
  `Error`). Standalone `attr` and `attr_url` (for start tags opened with `raw_trusted` in
  unrestricted HTML) are refused inside text-only elements and
  `<svg>`/`<math>`/`<select>`/`<template>` subtrees, returning `bool` and latching errors on
  refusal.
- Raw-text helpers: `style` (rewrites `</` before `style` + end-tag delimiter/EOF to `<\2f `),
  `script` (rewrites `</` before `script` + end-tag delimiter/EOF to `<\/` and `<!--` to `<\!--`;
  preserves meaning only in ordinary cooked JS string literals and `//` or `/* ... */` comments,
  not bare tokens like `0</script/` or `a<!--b`, regex literals like `/<!--/u`, Annex B HTML-like
  comments `<!-- ...`, or tagged-template raw contents like ``String.raw`</script>` ``),
  `script_src`, and `json_script` (accepts `application/json`, `importmap`, `speculationrules`, and
  `application/<subtype>+json`; uses `escape_js_value_into`). All four are refused inside text-only
  elements and anywhere inside `<svg>`, `<math>`, `<select>`, and `<template>` subtrees (including
  integration points). The three script helpers strip conflicting `src`, `href`, and `xlink:href`
  (plus `type` for `json_script`), latching `InvalidAttr`.
- Combinators: `build`, `each`, `each_indexed`, `join(xs, separator)` (renders `[T]` for
  `T: Render` in data context with an `Html` separator, failing closed like `html"..."`), `when`,
  `format_message` (escapes literal text,
  substitutes `{name}` from `slots`, keeps unknown/empty/unclosed placeholders literal-escaped),
  `comment`, and `format_f64` (delegates to `std.text.fmt_f64_fixed`, clamping `decimals` to 18).

## Context escapers

Every non-`_into` `escape_*` helper returns a `str` (`escape_css_value` also declares
`fails { Error }`); every `*_into` helper appends into a trailing `mut out: std.bytes.Bytes`
(`escape_attr_unquoted_into` has only the `_into` form).

- `escape_text` / `escape_text_into` and `escape_attr` / `escape_attr_into`: escape
  `&`, `<`, `>`, `"`, `'` to `&amp;`, `&lt;`, `&gt;`, `&quot;`, `&#39;`.
- `escape_attr_unquoted_into`: produces a complete unquoted HTML attribute value (not a
  fragment), escaping HTML specials plus `` ` ``, `=`, `+`, ASCII C0 controls/space, and
  DEL (`NUL` becomes `&#65533;`). An empty string emits `""` so `name=` cannot consume a
  following attribute name or leave a missing attribute value before `>`.
- `escape_js_string` / `escape_js_string_into`: escapes the interior of an existing JS
  `'...'`, `"..."`, or `` `...` `` literal (`\`, `\t`, `\n`, `\r`, quotes, `` ` ``, `$`,
  `{`, `}`, `<`, `>`, `&`, `/`, `=`, `+`, remaining C0/DEL, and `U+2028`/`U+2029`).
- `escape_js_value` / `escape_js_value_into`: encodes via `std.json.encode` and escapes
  `<`, `>`, `&`, `U+2028`, and `U+2029` as `\uXXXX`. Object keys such as `"__proto__"` are
  preserved as JSON text; for arbitrary or untrusted keys, embed via `Buffer.json_script` and read
  with `JSON.parse`, or wrap with `escape_js_string` inside `JSON.parse('...')`.
- `escape_css_string` / `escape_css_string_into`: escapes the interior of a quoted CSS
  string using 6-hex-digit CSS escapes plus a space terminator (`\00003c `, `NUL` as `\00fffd `).
  Filter with `escape_url` first for `url('...')`.
- `is_safe_css_value`, `escape_css_value`, `escape_css_value_into`: validate unquoted CSS
  declaration values (safe ASCII identifiers, numbers/percentages/dimensions, and 3/4/6/8-digit
  hex colors separated by spaces or single commas); strict helpers fail with `Error.InvalidCss`.
- `is_safe_url`: allows relative references (no `:` before `/`, `?`, `#`, including `//`)
  and `http`, `https`, `mailto`, or `tel` after skipping leading ASCII bytes `<= 0x20` without
  stripping embedded controls.
- `escape_url` / `escape_url_into`: emits `about:invalid` when `!is_safe_url(s)`, else strips
  leading ASCII bytes `<= 0x20`, preserves valid `%XX` and safe RFC 3986 URL bytes, and
  percent-encodes all other bytes. Wrap with `escape_attr` (or `escape_attr_unquoted_into`) before
  writing into HTML markup so `&colon;` or `&#58;` cannot decode into `:`.
