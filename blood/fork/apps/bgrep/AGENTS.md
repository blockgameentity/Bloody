# bgrep

## Reference notes

Moved from the README when it was rewritten for users. Keep the README's flag tables in step with
`HELP_TEXT` and the `BgrepCli` struct; `BgrepCli` is the source of truth.

### Key files and checks

- `cli.blood` holds the `BgrepCli` flag struct and value parsers (`parse_encoding_mode`,
  `sort_value`, `color_value`, `hyperlink_value`, `parse_filesize`). `cli/parse.blood` holds
  argv scanning, config-file expansion, `HELP_TEXT` and `VERSION_TRIPLE` (the one version fact).
- `fragments.blood` and `fragments/write.blood` are the opt-in `--cache` index.
  `open_fragments` lists every option that disables it. The cache only learns files whose
  mtime and ctime are before the current second.
- `file/decompress.blood`: gzip and zstd decode in process; bzip2, xz, lz4 and `.Z` spawn
  `bzip2`, `xz`, `lz4` or `uncompress` (on Windows the tool runs once and its output is replayed).
- Build: `blood build bgrep.main -o bgrep`. Test one file: `blood test apps/bgrep/<name>_tests.blood`.
- Trap when scripting checks: with no path operand, bgrep reads stdin whenever fd 0 is a pipe,
  file or socket. Running a test script through `bash -s` or `ssh host 'bash -s' < script`
  makes `bgrep PAT` search the script itself. Redirect `< /dev/null` or pass a path.

### Implementation facts

A recursive line-oriented searcher written in Blood with ripgrep-compatible human and `--json`
output (suitable for OpenCode's `OPENCODE_RG_BIN` seam). Plain literals normally take the SIMD
path, and regex patterns compile through `pkg/regex`. `bgrep` and every package it builds from
compile zero C sources and have no `unsafe` blocks. It reaches the OS through `std` and one
`pkg/walk` FFI symbol, Darwin's `getattrlistbulk(2)`.

The tests cover selected ripgrep compatibility cases.

Default is regex. Plain literals normally take the SIMD path; `-F` treats patterns literally.
Anchored literals (`^lit`, `lit$`, `^lit$`, `\Alit`, `lit\z`) scan newline-augmented needles via
SIMD probes (matching `rg`'s LF/EOF semantics, without matching before `\r\n`). `pkg/regex` uses
pinned UCD 16.0.0 tables.

- **Reading and streaming:** searches read in 256 KiB chunks. Early-exit modes (`-q`, `-l`,
  `--files-without-match`, `-m1`) can start in 64 KiB blocks, and large files may switch to mapping
  or parallel reads.
- **Binary size:** the uncompressed `0.1.9` executables are 4.25 MiB on Linux x86-64 and 3.82 MiB on macOS arm64.
- `--ignore-file` (leading-`/` anchoring on POSIX **and** Windows roots).
- `-z`/`--search-zip`: pure-Blood zero-fork `.gz`/`.zst`, with `bz2`/`xz`/`lz4`/`Z` fallback.
- On Linux and macOS, unsorted searches of one directory can reuse a local index, so repeated
  selective searches read fewer files. It stores file names, metadata, selected two-byte search
  prefixes and hashed fragment bitsets.

### Known deviations (full wording)

- A NUL past the first 64 KiB of a named file follows how `rg` reads that file, at any size.
  Outside macOS, `rg` memory-maps regular files by default when given at most ten of them; `--mmap`
  asks for it regardless. `rg` does not memory-map on macOS.
  A mapped file is text until the first printed line (match or context) that holds a NUL, which
  ends output with `binary file matches`. A file `rg` reads with `--no-mmap`, on macOS, or behind
  a UTF-8 byte-order mark ends output at the 64 KiB read that receives the NUL. A multiline (`-U`)
  match block that holds the NUL ends output the same way in both. bgrep still differs from `rg`
  for UTF-16 or `-E` decoded files; for `-A`/`-B`/`-C`, `--passthru` and `--json` after a
  read-buffer NUL; for `-U` with context, `--json`, `--passthru`, `-v` or `-m`; for walked files
  under `--mmap` with `-c`, `--count-matches`, `-l`, `--files-without-match`, `-q` or `-U`; and, in a file of 2 MiB or more, for a read-buffer NUL
  after a line longer than 64 KiB.

### More details cut from the README

- `--json` submatches carry an optional `replacement` under `-r` (`output.blood`), and `end`
  records carry `binary_offset` when a NUL stopped the search (`file.blood`).
- Config file (`BGREP_CONFIG_PATH` / `RIPGREP_CONFIG_PATH`): each line is trimmed of surrounding
  whitespace, a leading UTF-8 BOM is accepted, and the unreadable-file warning names the
  environment variable (`cli/parse.blood` `parse_config_bytes`).
- Walked binary files (`walk/seq.blood`, `walk/par.blood`, `file.blood`
  `reports_walked_binary_prefix`, `file/stream.blood`): for a NUL at `at < READ_BLOCK` (64 KiB)
  in a buffered file (not `--mmap` / `MmapMode.Always`), only complete lines inside the initial
  3-byte decoded BOM probe (`BOM_PEEK`, when `peek_len > 0 && at >= peek_len`; a stripped UTF-8
  BOM sets `peek_len == 0`) are eligible. If complete lines exist within `peek_len`, line modes
  (not `-U`, `--passthru`, `-c`, `--count-matches`, `--files-without-match`) search them and
  print `WARNING: stopped searching binary file after match (found "\0" byte around offset N)`;
  otherwise (including `at < peek_len`, `peek_len == 0`, or `--mmap`) the file is skipped.
  Named binary files print `binary file matches (found "\0" byte around offset N)` in line output;
  `-c`, `-l` and `--json` print a count, path or records instead (`emit_explicit_binary_hit`).
- Flushing: `SinkMode.LineFlush` (TTY or `--line-buffered`) flushes per line only for `--json`
  and `--vimgrep`; other output flushes per rendered chunk. `SinkMode.Flush` uses 64 KiB
  (`OUT_CHUNK`) on sequential paths, while single-directory parallel walks flush progressively
  (1 KiB, 1 KiB, 8 KiB, then up to `FLUSH_COALESCE_BYTES` = 32 KiB).
- `--path-separator` rejects bytes at or above `0x80`, `""` resets it, and on Windows it also
  replaces `\`. It never changes `--json` `path.text`.
- `--hyperlink-format`: `hyperlink_value` (`cli.blood`) accepts only `none`, `default`, `file`,
  `grep+`, `kitty`, `vscode`, `vscode-insiders`, or a `file://` prefix; other values (including
  unknown preset names and non-`file://` templates) fail with `Fault.Usage` (exit 2). Every
  accepted value except `none` maps to `HyperlinkFormat.Default`, so custom `file://` hosts and
  templates are ignored; link targets are percent-encoded `file://<path>` URLs (Windows `\`
  mapped to `/`, relative paths unresolved, while the displayed path stays verbatim) and only
  appear when colour is on (`push_path_styled` / `push_osc8_url_byte`).
- `--sort created` on Linux reads `stat` (not `statx`), so it always sorts by `st_ctim`
  (`main.blood` `stat_time`).
- `-z` on Windows: a walked bzip2/xz/lz4/`.Z` file goes through `spawn_tool`, which fails with
  `ToolRequired`; only explicit paths and stdin run the tool there (`file/decompress.blood`).
  With `-U` or `--null-data`, decompressed output is capped at `ZIP_WHOLE_MAX_BYTES` (128 MiB).
- Exit code `2` also covers a run with no path operand where filters leave nothing to search
  (`bgrep: No files were searched...`).
