# Tools

Repository verification scripts, conformance harnesses, fuzzers, release helpers, and ratchet baselines. Many legacy POSIX `sh` checks are progressively moving into [`apps/bdev/`](../apps/bdev/).

## Standalone harnesses & utilities

| Directory | Purpose |
| --- | --- |
| [`bconform/`](bconform/) | Conformance harness (`bconform.main`) for checking built CLI binaries |
| [`binsec/`](binsec/) | BINSEC/Rel binary-level constant-time verification (`-sse -checkct`) |
| [`blood-suggest/`](blood-suggest/) | Suggests local names at a typed hole in a temporary project copy |
| [`blood-swift/`](blood-swift/) | Generates Swift 6 SwiftPM packages from a Blood package's C ABI |
| [`bsqlite-trust/`](bsqlite-trust/) | Coverage-guided libFuzzer + ASan harnesses for `pkg/bsqlite` |
| [`ctgrind/`](ctgrind/) | Dynamic constant-time verification (Valgrind Memcheck) driver |
| [`diff-fuzz/`](diff-fuzz/) | Deterministic cross-backend and incremental-vs-fresh differential fuzzer |
| [`install/`](install/) | POSIX and Windows installer, uninstaller, and Windows packaging scripts |
| [`prof/`](prof/) | Lightweight Linux `LD_PRELOAD` profiling helpers and wrapper |
| [`tls-bogo/`](tls-bogo/) | BoringSSL BoGo TLS 1.3 protocol conformance shim for `pkg/tls` |
| [`tls-limbo/`](tls-limbo/) | Pure-Blood verifier for pinned C2SP `x509-limbo` vectors |
| [`ui-preview/`](ui-preview/) | Stages a single-file `ui.App` preview in the browser |
| [`verify/windows-abi/`](verify/windows-abi/) | Native Windows x64 zero-shim EXE and CDylib ABI verification harness |
| [`wycheproof/`](wycheproof/) | Pure-Blood verifier for pinned C2SP `wycheproof` vectors |

## CI, hygiene & ratchet baselines

- `kaizen-check` (`kaizen-check-test.sh`) — repository hygiene, folder-shape, silent-clone, symbol, and zero-compatibility gates
- `ci-select-compiler-tests.sh` (`ci-select-compiler-tests-test.sh`), `ci-host-test-inputs.tsv` — scoped CI compiler test selection
- `dual-accept-ratchet.tsv`, `folder-shape-ratchet.tsv`, `std-silent-clone-ratchet.tsv`, `symbol-ratchet.tsv` — pinned monotonic baseline tables
- `bootstrap-members.txt` — expected compiler bootstrap package closure

## Bootstrap, release & verification scripts

- `k2-stage2.sh`, `stage-bootstrap-ws.sh` — stage-2 self-hosting verification and bootstrap staging
- `build-linux-compiler-release.sh`, `build-linux-tarballs.sh`, `build-macos-tarball.sh`, `prepare-almalinux8-sysroot.sh`, `linux-glibc228-compat.c` — compiler and tool release builds
- `release-tarball-lib.sh`, `release-readme.sh` (`release-readme-test.sh`), `check-release-tarball.sh` (`check-release-tarball-test.sh`) — tarball packaging, generated READMEs, and verification
- `win-release-readme.md`, `win-release-smoke.sh`, `win-release-targets.tsv` — Windows release packaging and smoke tests
- `stage-compiler-share.sh` (`stage-compiler-share-test.sh`) — stage the `share/` directory and migration metadata for a compiler release
- `release-diff.sh` — pre-tag helper for drafting `UPGRADE.md` (max 4 KB) in a release PR
- `check-packaged-std.sh`, `smoke-linux-compiler-release.sh`, `smoke-real-pkg.sh` (`smoke-real-pkg-test.sh`) — release and package smoke checks
- `dev-x64-oracle.sh`, `dev-x64-edit-oracle.sh`, `dev-x64-trace.sh`, `query-arm64-test.sh` — development backend and incremental query oracles
- `tls-audit-dump.sh` — dumps TLS audit artifacts