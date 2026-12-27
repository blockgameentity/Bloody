# Changelog

## Unreleased

### Changed

- One `Reader` — a borrowed descriptor or standard input — fills one buffer for one `Hasher`
  digest loop, so hashing a file and hashing stdin are the same code; `-c` reads every checksum
  list through that same reader, and hex is written and parsed with `std.enc`'s table.

## 0.1.0 — 2026-12-10

First public release.

- `bhash [FILE...]` prints BLAKE3 (default) or SHA-256 checksums in GNU `sha256sum`'s
  `HEX  FILE` format, for files or standard input.
- `-c/--check` verifies every checksum list named, in GNU's line grammar, including the leading
  backslash escape for names holding a backslash, newline or carriage return.
- `--tag` prints BSD-style `ALG (FILE) = HEX` lines, and `-q` prints only failed checks.
- `-a/--algorithm sha256`, `--blake3` and `--sha256` choose the digest.
- Files stream through a fixed buffer, and raw OS path bytes are preserved, so a non-UTF-8 file
  name hashes and verifies exactly.
