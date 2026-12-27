# bwc

A streaming `wc` in pure Blood: newlines, words, bytes, UTF-8 characters and the longest display
line, from 256 KiB reads over SIMD fast paths (`0` `unsafe`, no C files). It
follows GNU `wc` except where [Compatibility with GNU `wc`](#compatibility-with-gnu-wc) lists a
difference.

## Run

`bwc` has no release archives yet. Build it from a checkout of this repository with
`blood build bwc.main -o bwc`, then:

```sh
bwc [OPTION]... [FILE]...
```

## Options

| Flag | Description |
|---|---|
| `-l`, `--lines` | Count newlines |
| `-w`, `--words` | Count whitespace-separated words |
| `-c`, `--bytes` | Count bytes |
| `-m`, `--chars` | Count UTF-8 characters |
| `-L`, `--max-line-length` | Longest display line |
| `-h`, `--help` / `-V`, `--version` | Help and version |

The default is `-l -w -c`. With no `FILE`, or for `-` before `--`, standard input is read; `-- -`
reads a literal file named `-`. Multiple files are followed by a `total` row.

## How it counts

- **Streaming, one pass.** Counts survive chunk boundaries: an open word, the current column, and a
  half-decoded scalar. A block-wide count loads one 64-byte vector and reads its lanes as bitmasks;
  invalid UTF-8 blocks fall back to a scalar walker that re-syncs on the next byte, so a truncated
  lead never swallows the byte after it. An encoding error is no character and no column, but `-w`
  counts it as a word byte, as GNU `wc` does.
- **`-c` on a regular file never reads it.** The size comes from `fstat` (verified via `fstatfs`
  on Linux when `st_blocks` is zero so pseudo-filesystems are still read), and a seekable standard
  input is seeked to its end so the answer still consumes the stream. `-m` (alone or with `-c`) in
  the single-byte locale is the byte count and takes the same `fstat` shortcut.
- **Large regular files and multi-file runs use parallel reads, not `mmap`.** On non-Windows
  systems, regular file operands of at least 8 MiB whose `fstat` size holds are scanned across up to
  `min(Tasks.width(), 8)` workers (`MAX_STRIPES = 8`) over dynamic 4 MiB tiles (2 MiB floor for
  smaller spans, capped at 4096 tiles), reusing one 512 KiB `read_at` (`pread`) buffer per worker
  without moving the file offset. Additive flag sets (`-l`, `-lc`, `-m`, `-lm`, `-cm`, `-lcm`)
  reduce per-worker counts directly; a UTF-8 lead byte open at a tile boundary reads ahead up to its
  remaining continuation bytes (up to three for standard UTF-8, or up to five on Linux for glibc's
  5- and 6-byte extended sequences) and stops at the first non-continuation byte, while the next
  tile skips leading continuations as stray bytes. Non-additive runs (`-w`, `-L`) merge
  UTF-8-aligned segments in order (`count_range_segments`), preserving word boundaries and exact
  `-L` tab-stop phases without falling back sequentially when a file lacks newlines. Any short read,
  `Errno`, or `fstat` size mismatch falls back to the sequential 256 KiB loop. Seekable regular-file
  standard input with at least 8 MiB remaining uses the same parallel path from its current offset
  and calls `SEEK_SET` to EOF on success (leaving the offset unchanged on fallback). On Linux,
  multi-file runs batch consecutive regular files under 8 MiB (up to 256 files or 32 MiB) across
  persistent per-worker buffers, pinning each target with `O_PATH` before reopening
  `/proc/self/fd/<fd>` and stopping at stdin, descriptor aliases, missing or non-regular paths, and
  large files while preserving output order and early `EPIPE` exits; non-Linux multi-file runs stay
  sequential. Windows, non-seekable stdin, and single-worker runs stream sequentially through one
  256 KiB buffer.
- **The locale decides what a character is.** `LC_ALL`, then `LC_CTYPE`, then `LANG`; an explicit
  `.UTF-8`/`.utf8` codeset means UTF-8, and anything else — including unset, `C` or `POSIX` — means
  the single-byte locale, where every byte is a character and only printable ASCII has width.
- **Print width is settled before reading,** from the total size of the regular inputs and raised to
  seven when any input is not a regular file, exactly as GNU `wc` right-aligns its columns.

## Compatibility with GNU `wc`

Counts and exit status are checked against GNU `wc` 9.12 over ASCII, CRLF, tab-indented,
unterminated, multi-megabyte and mixed-script UTF-8 input, in `C`, `C.UTF-8` and `en_US.UTF-8`,
and across every chunk boundary. A word is a run of bytes or scalars that are not white space, which
is what GNU `wc` 9.5 and later count: under `LC_ALL=C` a high byte, a C0 control, NUL or DEL words,
and U+2028/U+2029 separate words. These differences remain:

- **`-- -`** reads a file literally named `-`; GNU `wc` reads standard input. Write `-` for stdin.
- **Unassigned codepoints** use the UAX #11 default width: one column for U+0378 and two in
  default-wide ideographic ranges. GNU `wc` with glibc gives them no columns because `iswprint`
  rejects them. This affects `-L`.
- **Options:** GNU's `--files0-from`, `--total` and `--debug` are rejected as invalid flags;
  see [Options](#options) for what is accepted.
- **`POSIXLY_CORRECT`** is ignored: in UTF-8 word counts, U+00A0, U+2007, U+202F and U+2060
  always separate words, as in GNU `wc`'s default behavior.
