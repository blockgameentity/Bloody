# csv

A byte-oriented CSV and TSV reader and writer in pure Blood (`caps: []`). Pass a slice for
in-memory data or feed chunks from a file, pipe, or socket. No UTF-8 conversion is required.
Pick an API by how long the fields need to live.

## Read one record at a time

Use an `OwnedRecord` to keep decoded bytes beyond the next read. It reuses one backing buffer
and a table of offsets; `field(i)` returns a view. Check `i < rec.len()` if you need to
distinguish a missing column from an empty one. `raw()` includes delimiters and outer quotes
but excludes the record terminator. Only a successful pull replaces the previous record.

```blood
let opts = csv.Options.rfc4180()
let cur = csv.Cursor.new(csv.bom_len(data), 1)
let rec = csv.OwnedRecord.new()
let out = std.bytes.Bytes.new()
while cur.next_record(data, opts, mut rec)? is .Some(row) {
    if row.fields >= 2 { csv.write_record(mut out, rec, csv.Options.tsv()) }
}
```

A `Cursor` caches structural masks. Use it with the **same immutable input** until EOF.
For a new buffer create a new cursor, or use `parse_record` / `parse_row` at a known byte
offset. `Row.next` is the next byte offset; `Row.line` is the next physical line number.

## Feed arbitrary chunks

A split `""`, split CRLF, or newline inside quotes needs no special handling by the caller.
Drain after each `feed`, call `finish` once, then drain the last unterminated record. This
example also skips whole comment lines. Omit `skip_comments` for ordinary CSV.

```blood
let r = csv.StreamReader.new(csv.Options { delimiter: ';', strict_quotes: true })
let rec = csv.OwnedRecord.new()
for chunk in chunks {
    r.feed(chunk)
    while r.skip_comments('#') && r.next_record(mut rec)? is .Row { .. } {
        csv.write_record(mut out, rec, csv.Options.rfc4180())
    }
}
r.finish()
while r.skip_comments('#') && r.next_record(mut rec)? is .Row { .. } {
    csv.write_record(mut out, rec, csv.Options.rfc4180())
}
```

- `NeedMore` means feed more bytes or signal EOF; `Eof` is final. `skip_comments` returns
  false when it needs more input. Call it **before each pull** with the same marker. It checks
  only the very first byte of a record, never a line inside a quoted field. It discards comment
  fragments as they arrive, including malformed quotes. Choose a marker distinct from the
  delimiter, quote, CR and LF. It is an input convention; writers emit ordinary CSV.
- For counts, sum `r.feed_count(chunk)?` and **add `r.finish_count()?`**. These are incremental
  counts. `count_rows(data, opts)` handles one complete slice. `count_rows_prefix` returns
  the safe cut point and physical line for callers that manage their own carry buffer.
- Sinks implementing `PlainSink + QuotedSink + FieldSink` can use `feed_projected` to
  accelerate complete LF batches: quote-free runs without CR try `PlainSink` first
  (128+ bytes), and if `PlainSink` declines or does not apply, `QuotedSink` handles
  LF-only runs (65+ bytes, quoted or quote-free, rolling back via `rollback_row` on CR,
  errors, or partial tails). Either fast path can be skipped by returning `false` from
  `accepts` or `accepts_quoted`. `next_column` is the zero-based target for the current
  row on `PlainSink` (`next_quoted_col` on `QuotedSink`); return `.None` to skip its
  remaining cells. `on_plain_row` receives the original bytes including LF even for
  blanks. Rejected batches, split records and other dialects follow the ordinary field
  callbacks.
- For a `FieldSink`, use `feed_sink` and `finish_sink`. They scan complete chunks directly and
  carry incomplete records. `drain_sink` processes bytes already buffered. `scan_row` delivers
  just one complete row. `unescape` requests decoded bytes, otherwise doubled quotes are raw.
- `consumed_bytes()` is absolute. Streaming spans and `Row.next` index the current buffer,
  **not** the original file. Read `r.buffer()` before feeding or draining again.
- Memory depends on chunk size, the largest pending record, and scratch space for fields.
  Reused buffers keep their high-water capacity. Flush your own output regularly, too.

## Borrow spans instead

For projections, `Cursor.next_row` reuses a `Vec<csv.FieldSpan>`. `for_each_row` and `scan_rows`
batch rows on the stack, spilling for wide records. Plain and quoted spans borrow the input
without allocating field strings. `FieldSpan.slice(data)` excludes outer quotes and returns an
empty view for invalid bounds. For `Quoting.Escaped`, use `unescape_into` or `unescape_to_slice`
to collapse doubled quotes. Pass the latter at least as much space as the raw field.

```blood
let spans: Vec<csv.FieldSpan> = []
let cur = csv.Cursor.new(0, 1)
while cur.next_row(data, opts, mut spans)? is .Some(row) {
    if row.fields > 0 { csv.write_row(mut out, data, spans, opts) }
}
```

`write_row` accepts a span slice (including a borrowed `RowSink` batch) and uses the original
quote byte. `write_record` transcodes decoded data into any dialect. Both use LF and distinguish
a blank row from a single empty field (`""`). `write_field` accepts decoded bytes; `write_span`
accepts a parsed span. They append one field without delimiters or terminators.

For whole-buffer callbacks, use `for_each_record` for decoded records, `scan_all` / `fold_all`
for `FieldSink`, or `scan_rows` / `fold_rows` for `RowSink`. The folds return `(ScanStats, S)`.
`NoopSink` validates without storing fields. Whole-buffer field callbacks can precede a later
error in that row; use a streaming pull when only complete records may be published.

## Dialect and errors

`Options.rfc4180()` uses comma and `"`, `Options.tsv()` uses tab and `"`. Both default to
**permissive quotes**. Set `strict_quotes: true` to reject bare quotes in plain fields and text
after a closing quote. Permissive mode preserves those malformed fields literally, including
the outer quotes in `"a"tail`. Unclosed quoted fields are always errors at EOF. Delimiter
and quote must be distinct single bytes other than CR and LF.

LF, CRLF and bare CR terminate records; inside quotes they are preserved byte for byte. Empty
input has zero records. A blank line has zero fields; a final delimiter adds an empty field.
Ragged rows are allowed. The default limits are 16 MiB of raw field contents (doubled quotes
count twice, outer quotes excluded) and 65,536 fields per record. Override `max_field_bytes`
or `max_fields_per_row` for your data. A BOM is data unless you skip `bom_len(data)` at the start.

`Error` reports a 1-based physical line and 1-based byte offset: `UnclosedQuote`, `BareQuote`,
`TrailingAfterQuote`, `FieldTooLarge` or `TooManyFields`. `Error.shifted(n)` accounts for a
skipped byte prefix. `track_lines: false` skips routine line counting on whole buffers and
cursors (`Row.line` and `ScanStats.line` become zero); errors still compute exact lines.
`StreamReader` always tracks physical lines.

## bcsv

```sh
bcsv --comment '#' --strict count events.csv
bcsv --jobs 4 stats amount orders.csv
bcsv -d ';' -q "'" select account,total invoices.csv
bcsv filter amount '>=' -7 orders.csv | bcsv slice --start 0 --len 20
bcsv --max-field-bytes 67108864 to-json messages.csv > messages.ndjson
```

The [CLI](../../apps/bcsv/) reads one file or stdin (`-`); `-- -` names a literal file.
It strips one leading UTF-8 BOM unless `--keep-bom` is set. Use `--` before a flag-like
filter value. CSV transforms preserve arbitrary bytes, while JSON requires valid UTF-8.
Errors exit 2, including failed writes through shell redirection; a closed pipeline exits 0.

| Command | Result |
|---|---|
| `count` | Data rows, tab, first-record width. `--no-headers` includes row one in the count. |
| `stats COL` | One CSV summary: count, sum, min, max, mean and population stddev of finite numeric values. Missing and nonnumeric cells are skipped. |
| `headers` | Numbered names; stops after the first record. |
| `select COLS` | Comma-separated 1-based positions or names; repeats and reordering allowed, missing cells become empty. |
| `filter COL OP VAL` | `==`, `!=`, `contains` compare bytes. Ordering operators compare numbers for numeric VAL (skip nonnumeric cells), otherwise bytes. |
| `slice [--start N] [--len M]` | Zero-based data window, header retained; still validates later records. |
| `to-tsv` | Tab delimiter, double quotes, LF. |
| `to-json` | One object per nonblank data row. Duplicate names get collision-free suffixes, extra cells get `_extra_N`, missing cells become `""`. `--no-headers` emits arrays. |
| `dump` | One array per record, including the header and `[]` for blank rows. |

`stats` accumulates in binary64. With no observations it prints a zero count
and sum, leaving the other four cells empty. As with other floating-point
reductions, rounding and overflow are possible. For files without comments,
`--jobs N` (1–32, default 1) enables parallel reads for `count` and `stats`.
Each worker reads a separate range from the open file in 64 KiB blocks and
buffers any unfinished record. Workers validate the proposed cuts before
merging their summaries in input order. A cut inside quotes or a parse error
sends the remaining input through the ordinary reader. Small or non-seekable
inputs use that reader directly. The last digits can differ across job counts.
