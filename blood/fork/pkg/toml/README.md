# toml

Parse, validate, edit (comment-preserving), and format TOML 1.1 (and strict TOML 1.0 via `toml.Spec.V1_0`) in pure Blood. The package requires no capabilities or
foreign libraries. It keeps table entries in document order, including when a later
header fills in an implicit parent.

```blood
let doc = toml.parse("title = 'build'\n[[job]]\nsteps = ['test', 'ship']")?
let title = doc.get_str("title") ?? "untitled"
let step = toml.Value.query(move doc, "job[0].steps[-1]")?
if step is .Some(v) { assert toml.encode_json(v, false) == "\"ship\"" }

let edited = toml.set_value("# header\ntitle = 'build' # keep\n", "title", "'ship'")?
let formatted = toml.format("a=1 # keep\n[b]\nc=[1,2]\n")?
```

## Reading a document

- `toml.parse(text)` returns a `Value.Table`. `toml.parse_bytes(bytes: [u8])`
  validates UTF-8 and reads the slice directly. `toml.decode_utf8(bytes: [u8])`
  returns an owned string when you need one.
- `toml.check(text)` and `toml.check_bytes(bytes: [u8])` validate the whole document.
  They still check escapes, collisions, calendars and numeric range. They validate
  string payloads and array elements without retaining their values. Ordinary
  keys refer to the source; escaped keys are decoded for duplicate checks.
  Later `[[array]]` headers can reuse the previous item’s storage.
- These functions fail with `Error { line, col, offset, msg }`. Lines and
  Unicode scalar columns start at 1. A tab counts as one scalar. `offset` is a
  **zero-based byte position in the original input**, including both bytes of CRLF.
  Invalid UTF-8 also carries coordinates. Duplicate keys point at the conflicting
  key segment, even when its value spans lines.

## Looking up values

`doc.get(key)` returns `Option<Value>`. `get_str`, `get_int`, `get_float`,
`get_bool`, `get_datetime`, `get_table` and `get_array` also check the type.
The result is owned; missing and mismatched members both return `None`. Keys are
literal: `get("a.b")` looks for one member named `a.b`. To iterate by borrow,
match `.Table(entries)` or `.Array(items)` on the document.

`Value.query(move doc, path)` consumes a document and moves out the selected
subtree. A malformed path fails with `Error` in the path. An absent member,
a non-canonical index or an out-of-bounds index returns `None`. To reuse a path,
parse it once with `toml.parse_segments(path)?` (for `PathSeg`, supporting
bracket and negative indices) or `toml.parse_path(path)?` (for dotted keys).

For a one-shot lookup, `toml.select_bytes(bytes, parts)` validates the entire
document but skips unrelated branches. The query follows logical array indices
even when earlier items have been recycled. An invalid statement after the
requested key still fails the read. An empty segment list returns the root.

| Path | Meaning |
| --- | --- |
| `server.host` | Two nested keys |
| `server."a.b".0` | First element of the array named `a.b` |
| `arr[0].name` | `name` key of the first element of `arr` |
| `items[-1]` | Last element of `items` |
| `""` | An empty key |
| `01` | Literal key in a table; never an array index |

Path segments support the same basic and literal quotes, escapes and surrounding
spaces as dotted keys. Arrays accept canonical unsigned decimal indices (`.0`, `[0]`)
and negative bracket indices (`[-1]`).

## Comment-preserving editing (`cst.blood`, `edit.blood`)

- `toml.set_value(text, path, raw_value)` / `toml.set_value_with(text, path, raw_value, spec)`
  updates an existing key, array element, or inline-table entry in place by replacing only its
  value byte span — keeping key formatting, indentation, line endings (`\n` or `\r\n`), and
  every inline and standalone comment byte-for-byte intact. Missing keys are inserted cleanly
  into the matching `[table]` / inline table / dotted table or into a newly appended `[table]`.
- `toml.set_string_with(text, path, text_val, spec)` encodes `text_val` as a TOML basic string.
- `toml.delete_path(text, path)` / `toml.delete_path_with(text, path, if_exists, spec)` removes
  a key, `[table]` section (and its subtables), `[[array_of_tables]]` item, inline-table entry,
  or array element while fixing commas and preserving comments on untouched entries.
- `toml.edit(text, ops)` / `toml.edit_bytes_with(bytes, ops, spec)` applies a sequence of
  `EditOp`s and re-validates the final output against `spec` so invalid TOML is never emitted.

## Comment-preserving canonical formatting (`fmt.blood`)

- `toml.format(text)` / `toml.format_with(text, FmtOptions { indent, sort_keys, spec })` /
  `toml.format_bytes_with(bytes, opts)` canonically formats TOML 1.0 and 1.1 documents while
  preserving every comment (header, standalone, section, inline, array, multiline inline-table,
  and footer) and exact scalar representation.
- Guaranteed semantically invariant (`parse(format(x)) == parse(x)`) and strictly idempotent
  on the first pass (`format(format(x)) == format(x)`).

## JSON

`toml.encode_json(v, false)` produces compact JSON. `toml.encode_json(v, true)` produces
[toml-test](https://github.com/toml-lang/toml-test) JSON, e.g.
`{"count":{"type":"integer","value":"12"}}`. `toml.encode_json_into(v, tagged, mut out)`
appends to `std.bytes.Bytes` without a newline.

For incremental output, use `toml.JsonCursor.new(tagged)`. Call
`cursor.fill(v, threshold, mut out)` with the **same** value until it returns
`true`. Write and clear the buffer after every call, including the last. The
positive byte threshold is a flush target; one long key or scalar can exceed it.
The [CLI](../../apps/btoml/README.md) uses this API for queries and tagged JSON.

For plain JSON directly from TOML, `toml.json_into(bytes, mut out)` appends a
compact document without a newline, and `toml.select_json_into(bytes, segs, mut out)`
returns `SelectResult.Found` or `SelectResult.Missing` (leaving `out` intact when
absent or invalid). It encodes sealed values as it reads them.
A table keeps space for children that later headers can reopen. Adjacent
completed leaf items of an array of tables share a buffer. The parser only
appends to `out` after it has validated the whole document.

- Finite floats use shortest round-trip decimal text, preserving negative zero.
  In plain JSON non-finite floats become `"nan"`, `"inf"` or `"-inf"`.
- `get_datetime` returns `(raw, DateKind)` with the exact source spelling,
  including fractional precision, offset and separator. Plain JSON preserves
  this text. Tagged JSON distinguishes `datetime`, `datetime-local`,
  `date-local` and `time-local`.

## Boundaries

- [TOML 1.1](https://toml.io/en/v1.1.0) (default, `Spec.V1_1`): supports
  multiline inline tables with comments and trailing commas, omitted seconds in
  times/datetimes (normalized to `:00`), and `\e` / `\xHH` escapes. Pass
  `Spec.V1_0` to `parse_with`, `parse_bytes_with`, `check_with`, `check_bytes_with`,
  `select_bytes_with`, `select_segments_bytes_with`, `select_json_into_with`,
  `json_into_with`, `parse_path_with`, `parse_segments_with`,
  `edit_bytes_with`, or `format_bytes_with` for strict
  [TOML 1.0](https://toml.io/en/v1.0.0) validation.
- Integers are signed 64-bit, including hexadecimal, octal and binary literals.
  Out-of-range integers fail. Floats use binary64, including overflow to infinity
  and underflow to signed zero.
- Four-digit years include `0000`. Second `60` is allowed at a possible UTC
  month boundary, accounting for the offset. Without an offset, the local date
  can be the last or first day of the month. A time alone has no date to check.
  The parser does not consult a historical leap-second list.
- Up to 64 containers below the root and 64 segments per document key.
  An array of tables contributes two levels (array and item). A path may have
  65 segments to reach a scalar in the deepest table.
- Parsing reads the whole input. Validation retains the keys and structure that
  later headers may address. It is not a constant-space stream parser.

Run `blood test pkg/toml/ apps/btoml/` for the library and CLI regression suites.