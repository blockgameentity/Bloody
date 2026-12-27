# Changelog

## Unreleased

- Added whole-buffer fast plan `E3 AddressedSingleSubst` (regex-addressed `/re/s/.../` or
  `/re/!s/.../` with `g` or nth flags), bringing the total to eight fast plans (keeping the
  `0.1.0` section below as historical context).

## 0.1.0 — 2026-12-10

- First public release: a drop-in POSIX and GNU `sed` with the full command set, line addresses
  and ranges, the hold space, branches and labels, and `-i[SUFFIX]` in-place editing.
- Seven whole-buffer fast plans run ahead of the instruction VM: chained literal substitutions,
  one `y` transliteration, line filters, line slices, one global `s///g`, substitution pipelines
  and pair joins.
- `-e`/`-f` join every script source in command-line order, `-z` separates lines with NUL, and
  `-s` treats each file as its own stream.
