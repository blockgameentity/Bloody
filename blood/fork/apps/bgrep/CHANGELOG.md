# Changelog

## 0.1.9 — 2026-12-15

- Ignore files that are FIFOs or unbounded devices such as `/dev/zero` are skipped instead of hanging.
- A closed output pipe is handled like GNU grep: exit quietly on `SIGPIPE`, or report the write error when it is ignored.
- Faster literal walks, sorted paths and SIMD prefilters.

## 0.1.7 — 2026-12-10

- Fixed a crash (`std.text.push_byte` assertion, exit 101) when traversing files under Unicode-named directories on Windows, rewriting paths with `--path-separator`, parsing non-ASCII `-E` values, or folding non-ASCII ignore rules.
- `-z` gzip decompression is up to 1.4× faster than `rg -z` via slice-by-8 CRC32, 4-byte bit-buffer refills, and fused inflate.

## 0.1.6 — 2026-12-10

- `--self-update` replaces this binary with a published release: `--check` reports without
  installing, `--allow-downgrade` permits an older `X.Y.Z`, and `--version X.Y.Z` pins one.
- `-z` streams compressed input in O(1) memory, so a decompression bomb costs one 64 KiB chunk
  instead of its whole decoded size, and a FIFO path is refused immediately instead of blocking on open.
- Unicode 16.0.0: every one of the 67 binary properties `rg` accepts through 124 loose names and
  aliases, plus exact `scx` script extensions.
- A wide `-f` pattern set runs 4.4–5.0× faster on 50k-pattern sets (per-state depth-bounded
  Aho–Corasick instead of a global max-length lookahead).
- PCRE2 parity: 50k nested parens are refused in 3.7 ms instead of stalling for 3.8 s, and
  `\10`–`\99` backreferences, `[a&&b]`, `\g{name}` and `-P \B` match PCRE2 exactly.
- `--vimgrep`, `--null-data` and `--json` stream one row at a time: a 32 KiB line costs 5.2 MiB
  instead of 1,031 MiB, `/dev/zero` streams at 3.5 MiB instead of exhausting 13.3 GiB, and a
  64 MiB NUL line costs 69 MiB instead of 454 MiB.
- `--no-ignore-dot`, `--no-ignore-exclude`, `--no-ignore-global`, `--no-ignore-files` and
  `--one-file-system` scope which ignore files and file systems a walk reads.
- `--sort created` and `--sort accessed` order results by file timestamps.

## 0.1.5 — 2026-12-10

- `-z` compression and decompression in pure Blood (`gzip` and `zstd`), with no C dependency.
- Unicode 16.0: every one of the 170 scripts recognised by `\p{Script=...}`.
- Aho–Corasick multi-pattern search with leftmost-first semantics.
- `--null-data` and `--path-separator` for NUL-delimited and platform-neutral output.
- `--sort timestamps` for deterministic file ordering.
- Linux x86-64 ships dual AVX2 and baseline builds; Windows x86_64 and Homebrew are available.