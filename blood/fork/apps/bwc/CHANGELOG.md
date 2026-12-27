# Changelog

All notable changes to `bwc` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Changed

- `-w` follows GNU `wc` 9.5 and later: a word is a run of bytes or scalars that are not white
  space, so under `LC_ALL=C` a high byte, a C0 control, NUL or DEL words (`printf 'é\n' | bwc -w`
  prints `1`), an invalid UTF-8 byte and a scalar the input ends inside are encoding errors that
  word, and U+2028/U+2029 separate words (`a\u{2028}b` counts `2`). 0.1.0 stopped at GNU 9.4's
  printable-only reading and left those bytes unworded; the differential fuzz now runs against GNU
  `wc` 9.12 in `C`, `C.UTF-8` and `en_US.UTF-8`.
- One `advance_linepos`/`advance_tabs` takes a second column bitplane (`w2`, zero when unused) in
  place of the `*2` twins, and locale case matching and decimal width come from `std.text`.

## 0.1.0 — 2026-12-10

First public release: a streaming `wc` drop-in in pure Blood (`0` `unsafe`, `0` `.copy()`, no C
files in `apps/bwc/`).

### Added

- `-l`/`--lines`, `-w`/`--words`, `-c`/`--bytes`, `-m`/`--chars` and `-L`/`--max-line-length`, in
  GNU's column order and print width, defaulting to `-l -w -c`, with a `total` row for several files.
- One-pass 256 KiB streaming that keeps an open word, the current column and a half-decoded scalar
  across chunk boundaries; 64-byte vector counts for lines, words, characters and width, with a
  scalar walker that re-syncs after malformed UTF-8 so a truncated lead never eats the next byte.
- `O(1)` `-c` on regular files and seekable standard input, the byte answer for `-m` in the
  single-byte locale, and a mapped read for `-m` over large files.
- `LC_ALL` → `LC_CTYPE` → `LANG` locale detection, `LC_ALL=C`/`POSIX` single-byte counting, and
  glibc-compatible `wcwidth` columns for East Asian wide and fullwidth forms, emoji presentation and
  the regional-indicator, trigram and domino scalars glibc keeps one column wide.
- Raw non-UTF-8 operands printed back byte for byte, `-` for standard input, `-- -` for a file named
  `-`, `--` to end options, GNU's exit `1` for an I/O error, and `EPIPE` handled as success.
- `bwc 0.1.0` for `-V`/`--version`, and a `--help` page that lists every flag.

### Fixed

- `LC_ALL=C bwc -w` words printable ASCII alone, as GNU `wc` 9.4 did: a control, DEL or high byte
  is neither a word character nor a break, so `é` or a CJK scalar in the single-byte locale was no
  word at all and never split one. The scalar walker, both 64-byte vector paths and the test oracle
  state that one rule (see Unreleased for the GNU 9.5 revision).

### Notes

- Deliberate differences from GNU `wc` are listed in the README: `-- -` reads a literal file, and
  `-w`/`-L` count unassigned codepoints while GNU's glibc `iswprint` does not. Invalid UTF-8 is
  dropped here, where glibc's laxer decoder accepts a few sequences Unicode rejects.
