# Changelog

## Unreleased

### Changed

- Standard input and large regular files (`> 256 KiB`) now share one 256 KiB chunk-streaming loop.
  Streaming memory is bounded by the 256 KiB chunk size plus fixed-string overlap on literal
  engines, and by the chunk size plus the longest newline-free line on line-safe regex, class, and
  pivot engines (an incomplete newline-free line grows the read buffer until a newline or EOF).
  Preview (`-p`) and non-line-safe engines read the whole input into memory. Large regular files
  skip rewriting when nothing matches, while matching files copy the untouched prefix and buffer
  the rewritten output in memory (`file_out`) before the atomic rename (`std.sys.Fs.write_os`).
- Same-length literal and single-byte pivot-swap replacements patch in place, and character-class
  and literal paths use `u8x32` SIMD scans with reusable scratch output buffers.

### Fixed

- `-f w` and `\bword\b` on the fast fixed-string path now agree with the regex engine about stray UTF-8
  continuation bytes (`\x80` to `\xbf`): the `s` in a Windows-1252 `it\x92s` is no longer a word of its own.

### Removed

- Removed `--self-update` (along with `--check` and `--allow-downgrade`, shipped in 0.1.0); self-updates remain on
  the `blood` CLI only.
- Removed the `-s` short flag for `--stdin` (it collided with legacy `sd` 0.7's `-s` fixed-strings flag and
  silently ran regex mode on standard input). Use `--stdin` (or omit file operands) for standard input, and
  `-F` / `--fixed-strings` for literal matching.

## 0.1.0 — 2026-12-10

First public release.

- `blood-sd FIND REPLACE [FILES...]` rewrites files in place through an atomic temp-rename, or
  reads standard input and writes standard output when no file is named.
- Literal (`-F`) and regular-expression modes, with `$0`/`$1`/`$name` templates and `$$` escapes
  for a literal dollar.
- Unicode-aware `\b`/`\B` word boundaries, `-f c/e/i/m/s/w` match flags, and multiline matching by
  default.
- `-p/--preview` prints a unified diff instead of writing, `-n/--max-replacements` caps the count
  per file, and `--json` reports a machine-readable summary.
- Standard input and files over 256 KiB stream in 256 KiB chunks for non-preview streamable engines
  (bounded by the chunk size plus fixed-string overlap or the longest newline-free line on
  line-safe engines; preview (`-p`) and non-line-safe engines read the whole input, and matching
  files buffer their rewritten output in memory before atomic rename).
- Exit codes: `0` success (including a closed pipe), `2` for usage, regex, capture and I/O errors.
