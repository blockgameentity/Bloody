# md

`md` renders Markdown to HTML or a terminal. Both renderers use the same block and inline
parser. The package is pure Blood (`caps: []`); the [bmd command](../../apps/bmd) owns file
and terminal I/O.

```blood
let page = md.to_html("# Notes")                             // <h1 id="notes">Notes</h1>
let html = md.to_html_with("# Notes", md.Options.commonmark()) // <h1>Notes</h1>
let tasks = md.to_html_with("- [x] Ship it", md.Options.gfm())
let terminal = md.to_ansi("**Ready**", 80)
```

## Choose the dialect and output independently

| Library options | CLI | Rendering |
|---|---|---|
| `Options.plain()` | `--html` | HTML5 fragment with unique heading IDs, compact void tags, tables, tasks and double-tilde strike |
| `Options.commonmark()` | `--commonmark` | CommonMark 0.31.2, including reference links, indented code, raw HTML syntax and canonical HTML serialization |
| `Options.gfm()` | `--gfm` | Pipe tables with alignment, task lists, matching one- or two-tilde strike, extended autolinks and tag filtering |

`bmd` defaults to ANSI at 80 columns. A dialect flag selects HTML unless you specify `--ansi`.
Within each pair of flags the last one wins. Omit `FILE` or use `-` for stdin; `-- -` reads a
file named `-`. A broken output pipe exits quietly with status 0. Bad options, malformed UTF-8
and other I/O errors exit with status 2.

```sh
bmd --ansi --width 100 README.md
bmd --gfm --ansi notes.md
bmd --commonmark --unsafe-html trusted.md > fragment.html
```

All HTML modes escape raw HTML by default. They decode entities and escapes before checking
link and image targets. Relative URLs, fragments, `http:`, `https:` and `mailto:` are allowed;
a refused target leaves its label or image description as text.

For trusted input, `opts.unsafe_html = true` (`--unsafe-html`) passes raw HTML through.
In CommonMark and GFM modes it also allows arbitrary URL schemes, as the reference examples
require. GFM still escapes the opening `<` of its nine filtered tags. The document mode keeps
the URL check. ANSI strips input escape sequences, C0 controls other than tab, DEL, C1,
line and paragraph separators, and bidirectional formatting controls before adding its own styles.

## A definition at EOF can change the first paragraph

```blood
let stream = md.HtmlStream.new(md.Options.commonmark())
let a = stream.render("Ready\n\n[guide]\n\n") // "<p>Ready</p>\n"
let b = stream.render("[guide]: /start")      // ""
let c = stream.finish()                       // "<p><a href=\"/start\">guide</a></p>\n"
```

`HtmlStream` accepts strings. `Renderer.html(opts)` and `Renderer.ansi(width, flavor)` accept
validated UTF-8 byte streams, including chunks split inside a scalar or between CR and LF.
Call `feed(chunk, mut out)` repeatedly and `finish_into(mut out)` at EOF. After each call you
can write `out.view_of()` and `out.clear()` to reuse the same `md.Out`.

For native renderers that want parsed structure instead of HTML or ANSI bytes, `EventStream.new(flavor)`
exposes the same streaming block pipeline via `feed(chunk) { batch, inlines => ... }` and
`finish { batch, inlines => ... }` (or `parse_events(src, flavor, ...)` for a full string).
Each `Batch` carries `events: [Block]`, normalized `text: [u8]`, `columns: [TableColumn]`, and
parallel `sources: [Span]` (`sources.len == events.len`) with half-open `Span` offsets
(`Span.slice`), plus `is_tight_para` and `split_table_row`. `sources[i]` gives event `i`'s raw
half-open byte range in the original input stream (including block markers such as `# `, fences,
`===`, `---`, `> `, and `- `, without a trailing line terminator; closing events carry a
zero-length span at the closing boundary). `batch.source_span(span)` maps any normalized `Span`
indexing `batch.text` back to its covering original byte range (preserving `\n`, `\r\n`, and `\r`
line endings, zero bytes for an unterminated EOF, stripped UTF-8 BOM, container prefixes, and
partially expanded tabs; clamping out-of-bounds or inverted spans). An empty `Span` (such as a
text-less heading `#` or empty fence info) maps to a zero-length span at the adjacent run boundary
(or the first event's start, falling back to `0..0`, when `batch.text` is empty), so inspect
`Batch.sources[i]` for text-less events. `Batch` is not `@derive(Copy)` and carries a private
backing field, so callers borrow it inside the callback and cannot copy or construct it directly.
If a chunk passed to `EventStream.feed` ends with `\r`, a
block closed by that line is deferred until the next non-empty `feed` or `finish` (for example,
`feed(b"<!--x-->\r", ...)` waits for the next byte or `finish`) so `\r` vs `\r\n` spans stay
identical across chunk splits. Contiguous unmodified bytes coalesce into a single run, so
already-normalized LF spans resolve in one lookup, while `Renderer.html` and `Renderer.ansi` do
not record offsets. (`Block.Code.info`
is the raw, undecoded, untrimmed fence info string). Call `inlines.parse(bytes) { ev => ... }` inside
the callback to read `Inline` events with the document's flavor and resolved reference links, or
`inlines.parse_cell(cell) { ev => ... }` for table header and body cells so escaped `\|` markers are
unescaped before inline parsing. `EventStream` also exposes `reset` (also on `Renderer`, reusing allocated scratch capacity across
documents), `deferred_bytes`, `begin_index`, and `rewind`. `is_angle_autolink` checks whether the
bytes between `<` and `>` form a valid CommonMark §6.5 URI or email autolink body.

A one-pass renderer can release complete top-level blocks until a possible forward reference.
From then on it retains the affected block and following events. For replayable input:

1. Save `let point = md.begin_index(mut renderer)`. Feed the bytes once to collect definitions.
2. Call `md.rewind(mut renderer, move point)` and replay exactly those bytes.
3. Call `renderer.finish_into(mut out)`. The first definition of each folded label wins.

When deferred data reaches 64 KiB, `bmd` indexes and replays the remaining input. For large
regular files it reads from the same open file descriptor. For stdin it saves the remaining
bytes in a temporary file. If it cannot create that file, `bmd` reports the path on stderr
and exits with status 2. Earlier output may already be on stdout. The library performs no I/O.

## Nesting uses explicit stacks

- [scan.blood](scan.blood) matches only the open container prefixes on each physical line.
  Consecutive quote markers share a frame, even when a later line closes only part of the run.
  Each list records tightness once. Its direct paragraphs consult that record at render time.
  A failed thematic break remembers how far it scanned, so `- - - … text` never rescans the
  remaining markers at every level.
- [inline.blood](inline.blood) reserves literal bracket tokens and changes them to a link or image
  only on a successful close. Adjacent openers share a frame. Unambiguous emphasis can go
  straight to HTML; on a partial match the renderer rolls back and uses the delimiter stacks.
  These isolate matched labels and handle the CommonMark rule of three. A failed code-span
  search builds a reverse index of equal-length backtick runs.
- [reference.blood](reference.blood) folds labels and stores each decoded destination and title
  once. [stream.blood](stream.blood) feeds the same events to both renderers.

The stacks grow with real nesting; there is no parser depth cutoff for brackets, emphasis,
quotes or lists. Rendering also costs time for the output bytes: many references to a long
destination can produce much more HTML than the input. Replay retains the largest open
top-level block, scratch buffers, distinct definitions and heading names, plus the output batch.
A single giant paragraph, list, fence or table can still need memory proportional to its size.

The label limit is 999 Unicode scalars. Bare link destinations allow 32 levels of parentheses.
Terminal indentation displays at most 32 levels. A ragged table can synthesize up to
`1024 + bytes_seen / 8` empty cells; beyond that, rows keep their present cells. Footnotes
are outside the supported GFM extensions.
