# Changelog

## Unreleased

- `!term` is `fzf`'s inverse-exact, so `!foo` drops only lines holding the literal `foo` (`f_o_o`
  survives), and `!'term` is inverse-fuzzy.
- `--exact` passes into term parsing: plain words are substrings and a quoted `'term` flips back
  to fuzzy, instead of the query being re-tokenized into a rewritten string.
- Blank lines and empty `--read0` records are candidates like any other, not silently dropped.
- `--ignore-case` is accepted as the long spelling of `-i`.
- A pre-parsing pass asks `std.cli` how many words each option consumes instead of restating
  the value-taking flags.
- Removed `--self-update`.
- Dropped the conflicting `-0` (`--read0`) and `-n` (`--limit`) short-flag aliases.
- Added `--completions <shell>` to print shell completion scripts.

## 0.1.0 — 2026-12-10

First public release.

- A `fzf --filter`-compatible fuzzy filter over candidate lines: score descending, then the
  shorter line, then input order, so one query always prints the same list.
- `fzf` query syntax: whitespace is `AND`, `|` binds tighter as `OR`, `!` negates, and `^`/`$`
  anchor a term.
- Smart case by default, with `-i`/`+i` and `--exact` for plain substring matching.
- `--score` prefixes each line with its score; `--highlight` and `--color=always` paint the
  matched bytes (a multibyte scalar is never split).
- `-0`/`--read0` and `--print0` for NUL-separated input and output, and `-n`/`--limit` for a
  bounded top-K that stays fast on huge inputs.
- Exits `0` when anything matched, `1` when nothing did and `2` on a usage, input or file error,
  the contract scripts built on `fzf --filter` already check.
- `--self-update[=X.Y.Z]` replaces the binary with a published release, verified against its
  SHA-256, with `--check`, `--version X.Y.Z` and `--allow-downgrade`.
- Pure safe Blood: zero `unsafe`, zero C, and one binary for Linux, macOS and Windows.