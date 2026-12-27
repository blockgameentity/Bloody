# Changelog

## 0.1.1 — 2026-12-14

- Multi-key radix sorts refine their buckets further, and oversized inputs use a sparse mapped
  sort.

Also in 0.1.1, since 0.1.0's notes:

- Use 16-byte indexes, parallel radix stripes, version-aware prefixes and ordered output tiles.
- Match GNU x86-64 general numeric order beyond double precision. Accept abbreviated sort and
  check choices, signed-positive field counts and raw one-byte field separators.
- Bound spill runs by both data and index size. Replace the shared merge buffer with per-input
  windows and a cached tournament. Rotate temporary directories and delay opening output files.
- Scan stream checks without moving the unread buffer for every record. Clean up runs before
  re-raising `SIGPIPE`, and return status 2 for output failures when the signal is ignored.
- Own every output and input descriptor as a linear `Fd` in a typed variant, and drive each
  flag's spelling, value grammar and ordering fact from one option table.
- Removed `--self-update` (along with its `--check`, `--allow-downgrade`, and `--version X.Y.Z`
  release-pin flags, shipped in 0.1.0); self-updates remain on the `blood` CLI only.

## 0.1.0 — 2026-12-10

- First public release: a drop-in POSIX and GNU `sort` with `-k KEYDEF` keys, every ordering
  mode, `-u`, `-s`, `-m`, `-c`/`-C` and `-z`.
- A radix path for whole-key byte order and a parallel sample sort for everything else, a
  read-only map for one large input, and an external sorter that spills runs under `-S` and
  merges them back from `-T`.
- `-o` may name one of its own inputs: every byte the run still has to read is read (or renamed
  into place) before the output is touched.
- `--self-update` replaced this binary with a published release: `--check` reported without
  installing, `--allow-downgrade` permitted an older `X.Y.Z`, and `--version X.Y.Z` pinned one
  (removed in 0.1.1).
