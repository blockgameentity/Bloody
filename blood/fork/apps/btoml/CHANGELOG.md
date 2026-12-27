# Changelog

## 0.2.0 — 2026-12-14

- Added lossless, span- and trivia-aware TOML 1.0 / 1.1 CST (`pkg/toml/cst.blood`).
- Added comment-preserving `--set PATH=VALUE`, `--set-str PATH=TEXT`, `--del PATH`,
  `--string`/`--raw`, `--if-exists`, and ergonomic `btoml set` / `btoml del` subcommands
  with repeatable in-order chaining, atomic permission-preserving `-i`/`--in-place`, and
  `-o`/`--output`.
- Added comment-preserving canonical `btoml fmt` (`--check`, `-i`/`--in-place`, `-o`/`--output`,
  `--indent N`, `--sort-keys`, `--toml 1.0|1.1`), verified 100% semantically invariant and
  first-pass idempotent across all 426 official `toml-test` 1.0 & 1.1 valid fixtures.
- Unified path syntax across `--get`, `--set`, and `--del`, adding bracket and negative array
  indices (`arr[0].name`, `items[-1]`).

## 0.1.0 — 2026-12-10

- First public release: `btoml [OPTIONS] [FILE]` reads TOML 1.0 from a file or standard input and
  writes compact JSON. `--check` validates without output, `--get PATH` prints one value, and
  `--tagged` writes the `toml-test` typed shape.
- Dotted query paths address tables and array indices, with TOML-quoted segments for keys that
  contain dots (`pkg."foo.bar".0`, `""`); a bare empty segment is a usage error.
- Exit codes follow the query: 0 on success, 1 when `--get` finds no key, 2 on invalid TOML, bad
  usage or I/O.
- Experimental Windows x86_64 support (0.x) with the same CLI and UTF-8 input rules.