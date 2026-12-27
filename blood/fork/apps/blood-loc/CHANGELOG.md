# Changelog

## 0.1.0 — 2026-12-10

First public release.

- `blood-loc [PATH...]` counts files, lines, code, comments, blanks and bytes per language, with a
  total row (and a per-file breakdown under `--files`).
- Ignore rules come from `.gitignore`, `.ignore`, `.rgignore` and the global gitignore;
  `--no-ignore` turns them off and repeatable `-e/--exclude GLOB` skips entries.
- `-t/--type LANG` counts only the named languages or extensions (repeatable, comma-separated),
  and `--sort` orders the table by files, lines, code, comments, blanks, bytes or name.
- `--json` emits compact deterministic JSON for scripts, and `--compact` prints the table without
  divider rules.
- Repeated `PATH` arguments count as one report, and a symlink is never followed out of the tree
  it was found in.