# Changelog

## 0.4.0 — 2026-12-10

First public release. `bdev` is the pure-Blood developer utility that replaces the ad-hoc
PowerShell and bash scripts around a Blood checkout, with zero `unsafe`, zero `.copy()` and zero C
sources.

- **Three-stage fixed-point bootstrap** (`bdev bootstrap`): `B0 -> B1 -> B2 -> B3` with isolated
  stores and a `B2 == B3` gate, streaming BLAKE3 hashing, and PE32+/ELF64/Mach-O section-level
  diffing when a stage diverges.
- **Tiered verification** (`bdev verify`): timed `check`, `lint` and `test` batches, with an
  optional `BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1` run.
- **Public changelog** (`bdev changelog`): aggregates every `apps/<tool>/CHANGELOG.md` into one
  `changelog.json` (schema 1), refusing a malformed heading and any private reference.
- **Interleaved ABBA benchmarking** (`bdev strobe`), either in-process over `std.perf.stats` or
  delegated to a Strobe binary with `--json`.
- Native builds for macOS (`aarch64`), Linux (`x86_64`, `x86_64` baseline, `aarch64`) and
  Windows (`x86_64`).
