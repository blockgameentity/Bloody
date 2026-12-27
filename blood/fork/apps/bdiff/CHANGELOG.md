# Changelog

All notable changes to `bdiff` are recorded here. The format follows Keep a Changelog, and
releases use Semantic Versioning.

## Unreleased

### Removed

- Removed `--self-update` (releases are installed and upgraded via package managers or release
  archives; the `0.1.0` section below is kept as historical context).

## 0.2.3 — 2026-12-15

- On Windows, `-r` diff headers use `/` separators, keeping octal escapes, so `git apply` and GNU `patch` accept them.
- The C library and header are staged beside the command.

## 0.2.2 — 2026-12-14

### Changed

- `pkg/diff` has a reusable `Differ` that allocates nothing once warm, a fast path for inputs
  with few unique lines, and a faster exact minimal diff for `-d`.
- Default diffs of inputs with repeated lines and moved blocks are as small as GNU `diff`'s,
  and no larger than 0.2.1's.

## 0.2.1 — 2026-12-13

### Changed

- Large regular files of equal size are compared for identity in parallel chunks, in about
  3.5 MiB of memory.

## 0.2.0 — 2026-12-11

### Changed

- `bdiff OLD NEW` now prints normal output, like `diff`. Use `-u` or `-U N` to produce a
  unified patch for `bdiff --apply`. File headers include timestamps unless replaced with `-L`.
- Regular-file comparison scans both ends in chunks. A localized edit no longer indexes the
  unchanged ends. Normal, unified and context output can drain in the middle of a long line.
- `-B --stat` counts only visible changes, even when a file has both blank-only changes and
  replacements. Ignored deletions stay in the unchanged count.
- Output errors return 2, including a broken pipe when the process inherits an ignored SIGPIPE.

### Added

- Context (`-c`, `-C N`), columns (`-y`, `-W N`, `--left-column`, `--suppress-common-lines`),
  ed (`-e`, `-f`) and RCS (`-n`) formats.
- Recursive directories (`-r`), missing files as empty (`-N`) and `--no-dereference`.
- Minimal search (`-d`), trailing-space comparison (`-Z`), `--strip-trailing-cr`, `-t`, `-T`
  and `--suppress-blank-empty`. Use `--color=always` to force color on a pipe.

## 0.1.0 — 2026-12-10

First public release.

### Added

- `bdiff A B` prints the unified patch `diff -u` prints, and exits like `diff`: 0 identical,
  1 different, 2 error.
- Flags: `-u`, `-U N`, `--label`, `-q`/`--brief`, `-s`/`--report-identical-files`,
  `--stat`, `--color=never|always|auto`, and `-a`/`--text`.
- GNU comparison modes: `-i`/`--ignore-case`, `-w`/`--ignore-all-space`,
  `-b`/`--ignore-space-change`, and `-B`/`--ignore-blank-lines`.
- `--normal` renders GNU's normal format (`2c2`, `< removed`, `---`, `> added`).
- `--apply [--check] [-o OUT]` rebuilds a file from a unified patch, refusing a patch that does
  not fit.
- `--self-update [--check] [--version X.Y.Z] [--allow-downgrade]` upgrades the installed binary
  from a signed release archive: SHA-256 verification, package-manager ownership refusal, atomic
  replacement, and a run-the-new-binary health check.
- Exact non-UTF-8 operands, labels, and output paths are preserved.
- Streaming compare for equal-length regular files reads an initial 8 KiB chunk before ramping
  to 128 KiB walks, keeping memory flat and early-diff `-q` fast; NUL-bearing files are
  reported as binary unless `--text` asks for a text diff; `-` reads standard input.

### Platforms

- macOS arm64, Linux x86_64 and arm64, and Windows x86_64.
