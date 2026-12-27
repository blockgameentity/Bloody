# Changelog

All notable changes to `bcsv` are recorded here. Releases follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): the `X.Y.Z` that `bcsv --version`
prints is the one this file names.

## Unreleased

- Added `index [-o|--output PATH] [--stride N] FILE` to build a compact row-offset sidecar index
  (default `FILE.idx`, `--stride 256`; supports `--jobs N`).
- Removed `--self-update` (releases are installed and upgraded via package managers or release
  archives; the `0.1.0` section below is kept as historical context).

## 0.1.3 — 2026-12-15

- A malformed-quote error found while line tracking is off now reports the line it is on,
  counted from where reading started, instead of a line near the top of the file.
- The CSV scanner shares one 64-byte quote-parity step and a 16-byte unescape helper.

## 0.1.2 — 2026-12-14

- Commands and streams are typed internally, and CSV scanning and argument parsing share one
  SIMD scanner and tokenizer with the rest of the toolchain. Output is unchanged.

## 0.1.1 — 2026-12-13

- A sidecar `.idx` is no longer reused after an edit that restores the file's `mtime`
  (`cp -p`, `rsync -t`, `touch -r`): freshness also checks `ctime` and the inode, and an index
  written in the same clock tick as the file's last change is not trusted. On Windows, indexes
  are not reused yet; `count`, `slice` and `stats` always stream.
- `select` with reordered columns on quoted input projects field spans directly.

Also in 0.1.1, since 0.1.0's notes:

- `stats COL` streams a numeric count, sum, extrema, mean and population standard deviation.
- `--jobs N` enables parallel file counting and statistics for inputs without comments.
- Plain LF chunks skip unselected columns a mask at a time. JSON converts doubled quotes
  directly on ASCII input and retains byte-accurate UTF-8 diagnostics.
- `-q` / `--quote`, `--comment` and `--max-field-bytes` support other dialects and larger fields.
  Comments start at the first byte of a record. Quoted multiline data is preserved.
- `count` uses the streaming block counter. Wide quoted records no longer rescan the row
  prefix per field. Wide JSON headers and repeated projections flush between records.
- Conflicting dialect or BOM options, repeated value options, malformed arguments and invalid
  operators fail early. Use `--` before a flag-like filter value such as `--literal`.
- UTF-8 diagnostics identify the physical line and 1-based byte within the decoded field.

## 0.1.0 — 2026-12-10

First public release. `bcsv` reads RFC 4180 CSV and TSV in one pass of borrowed field spans, so a
plain field and an escaped quoted field are never copied, and a bounded-memory streaming reader
keeps memory flat on files larger than RAM.

### Commands

- `count` — data rows and columns, excluding the header.
- `headers` — numbered header names, read from the first record only.
- `select COLS` — columns by 1-based index or by header name, in any order, repeats kept.
- `filter COL OP VAL` — `==`, `!=`, `contains`, `>`, `<`, `>=`, `<=`; numeric operators compare
  numbers (i64 and finite f64) and fall back to byte order for non-numeric values.
- `slice --start N --len M` — a row window over the data, header always kept.
- `to-tsv` — rewrite as tab-separated, quoting only where a tab, quote, or newline requires it.
- `to-json` — one JSON object per row keyed by the header; duplicate headers become `name_2`,
  `name_3`, ... and ragged extra fields become `_extra_N`. `--no-headers` emits JSON arrays.
- `dump` — canonical JSON arrays of every record, including `[]` for a blank line, for checking a
  parser byte for byte.

### Options

- `-d, --delimiter CHAR` (or `\\t`/`tab`), `--tsv`, `--no-headers`, `--strict`.
- UTF-8 BOM is stripped by default; `--keep-bom` preserves it (`--bom` stays accepted).
- `--` ends option parsing, so `-- -5` is a literal value and `-- -` is a file named `-`.
- A lone `-` reads stdin; with no FILE and a terminal stdin, `bcsv` refuses instead of hanging.
- Errors are one actionable line on stderr with exit `2`; a closed stdout pipe exits `0` quietly.

### Self-update

- `bcsv --self-update` installs the latest published release from
  `https://blood-lang.org/releases/bcsv`: it verifies the archive's published SHA-256, extracts the
  binary, proves it runs and reports the expected version, then swaps it in atomically.
- `--check` reports the available version and writes nothing; `--version X.Y.Z` (or
  `--self-update=X.Y.Z`) installs exactly that release.
- A `--allow-downgrade` is required to install an older `X.Y.Z`.
- An install owned by Homebrew, Nix, a system package manager, Scoop, or WinGet is never
  clobbered; the refusal names the upgrade command instead (exit `2`).
- The flag is read from argv only, before any CSV or config is touched, and `--` plus option values
  are respected (`-d --self-update` is a delimiter, not a request). A typo next to it refuses
  rather than silently updating.

### Fixes

- `--start` and `--len` used to be accepted and silently ignored by every command except
  `slice`; they are now refused there with the one line that names `slice`.
- `--version` and `--help` output now share the same version constant the self-update reports,
  so the printed version can never disagree with the release it would install.

### Portability

- CRLF, bare CR, and LF record endings all parse the same; `to-tsv`/`to-json`/`dump` always emit
  LF, byte-transparent fields for every command that is not JSON.
- Builds for macOS arm64, Linux x86_64 (v3 and baseline) and arm64, and Windows x86_64, where
  stdout and stdin are written and read as raw bytes (no CRLF translation) and a broken pipe is a
  quiet exit `0`.
