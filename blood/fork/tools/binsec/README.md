# binsec

Automated, binary-level relational symbolic execution (`binsec -sse -checkct`) over Blood's
`std.crypto` and `pkg/tls` release machine code (x86-64 ELF, compiled from the current checkout's
`std/` and `pkg/tls/`).

## What this proves (and what it does not)

For each target in `targets.tsv`, `binsec -checkct` symbolically tracks secret inputs (tagged
`secret`, listed explicitly in the `secrets` column of `targets.tsv`) and unconstrained public
inputs (tagged `nondet`) over the compiled x86-64 instructions, checking every explored path with
taint analysis, chosen-value sampling, and relational SMT queries (Bitwuzla):

- **Control flow:** no branch condition or jump target depends on secret data.
- **Memory access:** no load or store address depends on secret data.
- **Division operands:** no integer division dividend or divisor depends on secret data.
- **Secret erasure** (on wipe targets): no byte tagged `secret` remains reachable in memory when
  the wrapper returns, catching dead-store-eliminated wipes (values kept solely in registers are
  outside memory-erasure tracking).

Verification is **bounded** to the fixed public input lengths, buffer addresses, and
secret/public partitions in `harness/main.blood`, `targets.tsv`, and `scripts/*.ini` (for example,
`ct_eq` and `ct_eq_fixed` mark `a` public and `b` secret while `ct_eq_both_secret` and
`ct_eq_fixed_both_secret` mark both secret; `ct_select`
marks `bit` and `a` secret with `b` public; `ct_copy_if` marks `bit` and `dst` secret with `src`
public). It sits alongside complementary checks:

| Tool | Layer | What it catches |
| --- | --- | --- |
| `binsec -checkct` (`tools/binsec`) | Static/symbolic on release ELF | Exhaustive over all secret bit patterns for fixed public lengths; catches compiler-introduced branches and DSE-removed wipes |
| `ctgrind` / Valgrind (`tools/ctgrind`) | Dynamic taint on full runs | Secret-dependent branches/addresses across larger/varied runtime inputs and full library flows |
| `dudect` | Empirical timing | Microarchitectural leakage outside the abstract ISA model (e.g., frequency/port effects) |
| Wycheproof / BoGo | Functional & protocol vectors | Mathematical, edge-case, and handshake correctness |

### Model assumptions

- **ISA baseline:** compiled with `BLOOD_CPU=x86-64` (baseline SSE2, avoiding AVX2/AVX-512/BMI2)
  to target the instruction subset supported by BINSEC's x86-64 decoder.
- **CPUID latches:** `blood-binsec` verifies every `__blood_cpuid_*` symbol is 1 byte (and fails
  closed if `__blood_sha256_dispatch`, `__blood_has_aesni`/`__blood_try_aes_ctr`, or
  `__blood_has_pclmul`/`__blood_probe_pclmul`/`__blood_try_ghash`/`__blood_try_ghash_pows` is
  present without its matching latch) and latches them
  to `1` (software path), verifying the pure-Blood/scalar compressors without executing `cpuid`,
  SHA-NI, AES-NI, or PCLMULQDQ opcodes.
- **Exported entry points:** built with `blood build --release --symbols --export-rt`, keeping
  every `@export("ct_*")` C-ABI wrapper and runtime symbol without `--cdylib`'s `_setjmp`
  firewall. BINSEC loads the PIE ELF at fixed base `0x0`, matching `nm`/`objdump` addresses.
- **TLS & PLT boundaries:** `blood-binsec` checks the ELF x86-64 Variant II `PT_TLS` layout from
  `readelf -lW` (requiring power-of-two alignment and zero alignment residue), zeroes `.tbss`,
  loads `.rodata` from file when present (so curve descriptors and round-constant tables stay
  concrete), and
  copies `.tdata` below `fs_base` (`0x20000000`). Secondary PLT layouts (`.plt.sec`, `.plt.got`)
  are rejected. If LLVM emits PLT calls to `memcpy`, `memset`, or `memmove`, `blood-binsec` models
  their memory effects with exact byte loops (it does not analyze glibc's implementation or timing).
  Every `__blood_trap_*`/`__blood_panic`/`__blood_abort`/`__blood_arena_alloc` symbol in `.symtab`
  and every other `.plt` entry (allocators, `bcmp`/`memcmp`, I/O) is marked `abort at` so traps,
  hidden allocations, or unexpected libc calls fail closed.
- **Fail-closed parsing:** `blood-binsec` checks `binsec`'s exit status (with a wall-clock guard),
  rejects fatal diagnostics, enforces unique TOML sections/keys and unique summary lines per
  enabled check kind, reconciles path totals (`instructions >= 1`, `unique_insts >= 1`,
  `halt >= 1`, `total == halt`, `pending == 0`, `assertion_failure == 0`, `cut == 0`,
  `unsatisfiable_assumption == 0`, all `discontinued.* == 0`, `unknown = []`), verifies all four
  named `selftest_*` negative controls report `insecure` with their expected leak kind, and
  unconditionally includes all four negative controls on every `run` invocation.

### Pinned BINSEC version

CI pins the official Docker Hub image `binsec/binsec:0.11.2` by digest
(`sha256:09b9e4387d108777ded752dbb6ba3887dff2126656563c03db8c464e55bcd819`, Ubuntu 24.04.4 LTS,
commit `dfe4739`), which bundles `unisim_archisec` and the native Bitwuzla C binding
(`-smt-solver bitwuzla:native`) with zero OCaml compilation on CI runners. `check-spec` enforces
exact digest parity across `src/spec.blood`, `.github/workflows/crypto-binsec.yml`, and
`.github/workflows/compiler-release.yml`. `blood-binsec` also works with native `binsec`.

## Layout

- `package.blood`, `workspace.blood` — standalone pure-Blood tool package (`blood_binsec`, kept
  outside the compiler's bootstrap workspace; zero `unsafe`, zero FFI).
- `src/` — modular driver (`main.blood`, `spec.blood`, `spec_scan.blood`, `build.blood`,
  `elf_model.blood`, `verdict.blood`, `runner.blood`, `text_util.blood`, `binsec_tests.blood`,
  `spec_validator_tests.blood`).
- `harness/package.blood`, `harness/main.blood`, and sibling wrapper modules under `harness/` — pure-Blood package (zero C files) exposing
  `@export("ct_*")` wrappers anchored and smoke-tested from `main()`.
- `targets.tsv` — target catalog (expected verdict, leak kind, erasure flag, required secret tags,
  depth, timeout).
- `scripts/common.ini`, `scripts/<target>.ini` — declarative BINSEC SSE scripts.

## Building and running locally

```sh
# Run unit tests and build the driver binary (Ubuntu 24.04 / Linux x86-64 for container reuse)
(cd tools/binsec && blood test && blood build blood_binsec.main -o /tmp/binsec-bin/blood-binsec)

# Validate targets.tsv, scripts/*.ini, secret tags, harness exports, and workflow image pins
/tmp/binsec-bin/blood-binsec check-spec

# List configured targets
/tmp/binsec-bin/blood-binsec list

# Build and smoke-test the Linux x86-64 harness ELF against this checkout's std/
/tmp/binsec-bin/blood-binsec build --blood "$(command -v blood)" --bin /tmp/binsec-bin/harness

# Run inside the digest-pinned Ubuntu 24.04 BINSEC image (network disabled, read-only repo mount)
mkdir -p /tmp/binsec-out
docker run --rm --network none --user "$(id -u):$(id -g)" --group-add 1001 \
  -e BLOOD_CPU=x86-64 -e BLOOD_LTO=off \
  -v "$PWD:/src:ro" -v /tmp/binsec-bin:/bin-in:ro -v /tmp/binsec-out:/out:rw \
  -w /src --entrypoint /bin-in/blood-binsec \
  binsec/binsec@sha256:09b9e4387d108777ded752dbb6ba3887dff2126656563c03db8c464e55bcd819 \
  run --bin /bin-in/harness --out /out --summary-md /out/summary.md all

# Or with native `binsec` installed (selecting `ct_eq` automatically includes all 4 selftests)
/tmp/binsec-bin/blood-binsec run --bin /tmp/binsec-bin/harness --out /tmp/binsec-out ct_eq
```

Pass `selftest` to run only the 4 negative controls (every `run` includes all 4 negative
controls alongside any requested target). Use `BLOOD_LTO=thin` or `BLOOD_LTO=full` when invoking `build` (and
pass it through to `run` to record the matching metadata).

## CI workflows

- `.github/workflows/crypto-binsec.yml` — builds the driver in a disposable workspace against the checkout's `std` with the pinned Linux seed; runs on path-filtered `push` to `dev` (see the workflow for the full filter), on `pull_request` touching
  `std/crypto/**`, `std/bits.blood`, `std/bytes.blood`, `std/hash.blood`, `std/mem.blood`, `std/mem/zeroable.blood`, `std/cli/**`, `pkg/tls/**`, `tools/binsec/**`, or the workflow itself, and on manual
  `workflow_dispatch` (optional `target` and `blood_lto`).
- `.github/workflows/compiler-release.yml` — shards the `BINSEC/Rel` gate across 6 parallel
  `crypto-binsec-shard` jobs (`--shard K/6`, overlapping `docker pull` with the harness build)
  after `build` using the newly built, digest-verified shipping Linux `blood` compiler, then runs
  the `crypto-binsec` aggregator to verify every target in `targets.tsv` passed disjointly (with
  all 4 required negative controls passing on every shard) before `release` and `publish` proceed.
  Only in a verified private repository owned by `anomalyco` (never on `anomalyco/blood`,
  non-private repositories, or forks), on `0.0.x` seed-only cuts and non-release check runs
  (never on public releases or non-seed publishes), `plan` may skip
  `BINSEC/Rel` when the executing workflow and the full compiler/stdlib/TLS/harness/release build
  closure match the latest executed green `dev` `compiler-release.yml` receipt by Git tree/blob
  OID (failing closed to a full run on any lookup error, ambiguity, or mismatch; pass
  `force_binsec=true` to override).

## Reading a leak report

Each `run` writes per-target files under `--out` (uploaded as an Actions artifact on CI):

- `summary.json` — machine-readable pass/fail verdict and check counts (`schema_version: 1`;
  `blood_cpu`/`blood_lto` record caller-supplied metadata or `unknown` if unset).
- `summary.md` (when `--summary-md PATH` is passed) — Markdown summary table appended to
  `$GITHUB_STEP_SUMMARY` in CI.
- `logs/<target>.log` — full BINSEC output including `Program status is :` and check totals.
- `logs/<target>.toml` — TOML statistics and, for any leak, concrete counterexample models
  (`public`, `secret1`, `secret2`). Note that BINSEC prints bitvector byte buffers in **big-endian**
  order, so reverse the byte pairs when mapping a buffer back to little-endian memory.
- `logs/<target>.leaks.txt` — enclosing symbol and instruction-aligned `objdump -d` slice for up
  to the first 5 unique failing PCs (generated on failure).

## Future work

- Add a speculative-execution toggle (BINSEC/Haunted, Spectre v1) once available in the pinned
  distribution.
- Extend coverage to heap-free AEAD `seal`/`open` wrappers (`chacha20_xor`,
  `chacha20_poly1305_seal{,_992,_1472}`, `aes128_gcm_seal`, and `aes256_gcm_seal` are covered; AES-GCM and
  ChaCha20-Poly1305 `open` remain future work because they need a zero-allocation `open_into` and
  a declassified accept bit, and `AesGcmKey.new` and `AesGcmKey.prepare_hoisted` are already
  covered), additional
  primitives in `pkg/tls` (`p256_scalar_valid`, `p384_scalar_valid`, `p256_public`, `p256_shared`,
  `p384_public`, `p384_shared`, `hkdf_expand_label`, `derive_secret`, `wipe_tls_aead_chacha20`,
  `wipe_tls_sha{256,384,512}`, `wipe_tls_hmac_sha{256,384,512}`, `tls_halfconn_chacha20`,
  `tls_halfconn_rekey_{chacha20,aes128,aes256}`, `tls_halfconn_aes{128,256}`, and
  `tls_key_schedule_sha{256,384}` are already covered), full compression-path secret erasure — as well as software
  `AesGcmKey.wipe`, whose baseline SSE2 `gcm_precompute_h_sw` / `aes_encrypt` setup runs the
  bit-sliced S-box — once compiler register-allocator spills below `%rsp` are scrubbed, and periodic
  `BLOOD_LTO=thin`/`full` sweeps.
- Bump the pinned Docker digest once an official `binsec/binsec:0.11.3` image is published.
