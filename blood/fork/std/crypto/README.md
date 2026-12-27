# std.crypto

> [!WARNING]
> **`std.crypto` is early pre-alpha and unaudited. Do not use it in production.** APIs will change.
> The automated checks below are not an independent audit.

## Using an audited native library

`std.crypto` is plain functions and types. There is no service to provide, so you can't swap its
implementation. To use an audited library such as AWS-LC or libsodium, bind it in your own package
with an `extern service` and an `ffi` block. [`pkg/bls`](../../pkg/bls/) (`blst`) and
[`pkg/secp256k1`](../../pkg/secp256k1/) (`libsecp256k1`) show the pattern; their Blood bindings are
unaudited too.

## Not for security

- **`md5` and `sha1`** have broken collision resistance and exist only for older formats and
  protocols that require them. Use `sha256` or `hmac_sha256` instead.
- **`pbkdf2_hmac_sha1`** (`pbkdf2_hmac_sha1_into`) is legacy/migration-only for older formats and
  existing hashes. Prefer `argon2id` for new passwords, or `pbkdf2_hmac_sha256` when PBKDF2 is
  required.
- **`std.rand.Rng`** is a seeded, predictable generator. Take keys and other secrets from
  `std.sys.Random`, and follow each algorithm's own rules for nonces.

## What CI checks

| Check | What it does | Limits |
| --- | --- | --- |
| BINSEC/Rel | Looks for secret-dependent branches and memory addresses in the compiled code | Linux baseline `x86-64` (SSE2), `BLOOD_LTO=off`, hardware acceleration off, fixed public lengths |
| `ctgrind` | Runs the code under Valgrind with secrets marked | Linux `x86-64`, only the inputs it runs; `arm64` gets a static `udiv`/`sdiv` check |
| Wycheproof | Compares results with known test vectors | Skips cases with unsupported parameters |

[`pkg/tls/README.md`](../../pkg/tls/README.md#ci-verification-coverage) has the exact counts and gaps.

- **Argon2** is in none of these checks. It has unit tests, including the RFC 9106 vectors.
- **PBKDF2 and scrypt** (`pbkdf2_hmac_sha{1,256,512}`, `pbkdf2_hmac_sha{1,256,512}_into`,
  `scrypt`, `scrypt_into`) are in none of BINSEC/Rel, `ctgrind`, or Wycheproof CI checks yet. They
  have unit tests with RFC/standard vectors (RFC 6070, RFC 7914), and `scrypt` uses
  password-dependent `ROMix` memory indexing.
- **Erasing secrets** has limits. Runtime traps skip `defer`, so a wipe in a `defer` does not run
  after a trap. Copies can also remain in registers, spill slots or a caller's stack.
- **`--dev` builds:** never use real secrets. The direct `--dev` backends compile `black_box` to a
  plain copy, and neither constant-time check covers them.
