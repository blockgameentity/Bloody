# Changelog

All notable changes to `bpm` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.3 — 2026-12-16

- Rebuilt on the current standard library. This release is also the first `bpm` stable release to
  reach the AUR and Homebrew since 0.1.1; 0.1.2 was published to Anomaly Releases only.

## 0.1.2 — 2026-12-15

- A failed write to standard output is reported instead of ignored.

## 0.1.1 — 2026-12-12

### Changed

- Snapshots hide kernel threads by default, like the live view; `--kernel` lists them.
- A filter never matches bpm itself, whose own arguments contain the filter text.

## 0.1.0 — 2026-12-12

### Added

- **bpm 0.1.0:** a borderless interactive process list in the house style of `bdu` (sort, reverse, tree,
  kernel threads hidden by `K`,
  filter as you type, a signal picker, a detail pane with listening sockets on Linux), and plain or
  JSON snapshots with the same flags when stdout is not a terminal. Linux `/proc` and macOS
  `sysctl`/`proc_pidinfo` behind one `Procs` service; every name escaped in every output.
