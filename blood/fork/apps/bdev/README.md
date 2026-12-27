# bdev

Pure-Blood developer utility replacing ad-hoc shell and PowerShell scripts for building, verifying, benchmarking, and releasing this repository on Linux, macOS, and Windows.

## Build and run

```sh
blood build bdev.main -o target/bdev
./target/bdev --help
```

## Subcommands

| Command | Purpose |
| --- | --- |
| `bootstrap` | 3-stage self-hosting fixed-point verification (`B0 -> B1 -> B2 -> B3`) with streaming BLAKE3 and PE32+/ELF64/Mach-O section-level diffing |
| `verify` | Tiered `check`/`lint`/`test` verification (normal or `--scrub` / nocache) across one or more directories |
| `kaizen` | Repository hygiene, folder-shape, silent-clone, symbol, and zero-compatibility gates |
| `ci` | Run CI suite helpers (`pkg-tests`, `clean-room`, `api-diff`, `ratchet-diff`; see `bdev ci --help`) |
| `release-check` | Hermetic ELF64, Mach-O 64, and PE32+ release asset inspection via `pkg/binfmt`, the compiler's `std-store/` modes, and a qemu boot of `-baseline`/`arm64` Linux binaries |
| `release-diff` | Diff `gen-std-sig` outputs (`--old` / `--new` / `--out`), draft a release bundle (`api-diff.txt`, `commits.txt`, `breaking.txt`) against a prior `v*` tag (`--draft` / `--from` / `--root` / `--out`), or validate a `UPGRADE.md` draft for UTF-8, NUL bytes, non-emptiness, size, private references, and unreleased tooling (`--check` / `--max-bytes`) |
| `changelog` | Aggregate per-app `CHANGELOG.md` files into the public changelog (`--check` in CI) |
| `receipt` | Capture and inspect build/test receipts |
| `bench-validate`, `bench-run`, `bench-cli-suite` | Benchmark manifest validation and execution |
| `ab` | Run isolated, interleaved AB/BA benchmarks for two `blood` binaries |
| `strobe` | Interleaved ABBA statistical regression benchmarking over `std.perf.stats` |
| `gen-std-sig`, `gen-errors`, `gen-guide`, `gen-packages`, `check-examples` | Generate stdlib signature, error, guide, and package-catalog tables and run `skills/blood/examples/` |

## Tests

```sh
blood check apps/bdev/
blood test apps/bdev/
```