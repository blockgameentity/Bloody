# secp256k1

> [!WARNING]
> **The Blood `pkg/secp256k1` bindings are early pre-alpha and unaudited. Do not use them in production.** APIs will change. Upstream `bitcoin-core/secp256k1` is maintained and reviewed separately (see upstream for its review status); these Blood bindings and wrappers have not yet been independently audited.

Narrow trusted Blood bindings to bitcoin-core [`libsecp256k1`](https://github.com/bitcoin-core/secp256k1) (`namespace secp256k1`) for:

- **Public key handling:** decoding compressed (33-byte), uncompressed (65-byte), and general SEC1 public keys; canonical compressed and uncompressed serialization; canonical equality and lexicographic ordering (`PublicKey.equals`, `PublicKey.compare`).
- **ECDSA verification & normalization:** compact (64-byte) and strict ASN.1 DER signature decoding/serialization, lower-S normalization, and strict lower-S ECDSA verification (`std.crypto.SignatureCheck`).
- **ECDSA public key recovery:** recoverable signature decoding/serialization (`RecoveryId` in `0..=3`), conversion to standard signatures (`RecoverableSignature.to_signature`), and signer public key recovery (`secp256k1_ecdsa_recover`).

`PublicKey`, `Signature`, and `RecoverableSignature` retain `libsecp256k1`'s parsed opaque structs directly (`64`, `64`, and `65` bytes) so repeated `verify`, `recover`, `normalized`, and serialization calls avoid re-parsing or recomputing field square roots.

This package is strictly curve-level secp256k1 + ECDSA. It does **not** include Ethereum/EVM address derivation, Keccak hashing, or Ethereum `v = 27/28`/EIP-155 encoding.

## Native dependency setup (`libsecp256k1`)

`pkg/secp256k1/package.blood` links `libsecp256k1` (`linux`/`macos`: `secp256k1`, `windows`: `libsecp256k1`) with zero bundled C sources and zero headers required at compile time. The linked library must be built with the **ECDSA recovery module enabled** (`-DSECP256K1_ENABLE_MODULE_RECOVERY=ON` with CMake, or `--enable-module-recovery` with Autotools).

### Local / temporary build (no global install)

Build static `libsecp256k1.a` in a temporary directory and pass it to the linker via `LIBRARY_PATH`:

```sh
SECP_DIR="/tmp/secp256k1-build"
git clone --depth 1 --branch v0.7.1 https://github.com/bitcoin-core/secp256k1.git "$SECP_DIR/src"
cmake -S "$SECP_DIR/src" -B "$SECP_DIR/build" \
  -DCMAKE_INSTALL_PREFIX="$SECP_DIR/prefix" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DSECP256K1_ENABLE_MODULE_RECOVERY=ON \
  -DSECP256K1_BUILD_TESTS=OFF \
  -DSECP256K1_BUILD_EXHAUSTIVE_TESTS=OFF \
  -DSECP256K1_BUILD_BENCHMARK=OFF \
  -DSECP256K1_BUILD_EXAMPLES=OFF
cmake --build "$SECP_DIR/build" -j
cmake --install "$SECP_DIR/build"

# Type-check, lint, and run tests against an isolated store DB:
blood --db /tmp/blood-secp256k1-db check pkg/secp256k1/
blood --db /tmp/blood-secp256k1-db lint pkg/secp256k1/
LIBRARY_PATH="$SECP_DIR/prefix/lib" blood --db /tmp/blood-secp256k1-db test pkg/secp256k1/
```

If you build a shared library (`-DBUILD_SHARED_LIBS=ON`) instead of a static archive, also pass `DYLD_LIBRARY_PATH="$SECP_DIR/prefix/lib"` on macOS or `LD_LIBRARY_PATH="$SECP_DIR/prefix/lib"` on Linux at runtime.

### System install (optional)

If your OS package manager provides `libsecp256k1` (with `secp256k1_ecdsa_recover` enabled) in standard linker search paths (`/usr/lib`, `/usr/local/lib`, or via `LIBRARY_PATH=/opt/homebrew/lib` on Apple Silicon macOS), no extra build step is needed beyond having `libsecp256k1.a` or `libsecp256k1.{so,dylib}` reachable by the linker. On Windows (MSVC — `cl.exe`, `clang-cl`, or `vcpkg`), place `libsecp256k1.lib` (and `libsecp256k1-<soversion>.dll`, e.g. `libsecp256k1-6.dll` for `v0.7.x`, if shared) on `LIB` / `PATH`.

## Using `pkg/secp256k1` from another package

Downstream packages must opt into native FFI explicitly on their dependency edge: `Dep { name: "secp256k1", allow_ffi: true }`. A non-external root package that wires `provide { secp256k1.Native }` directly in its root `main` (matching `pkg.entry`) or a root `test` body needs only that direct ordinary dependency grant and no `ffi: Ffi {}` block. That waiver does not cover plain helpers, nested closures or tasks, `test_deps`, transitive dependencies (which may also need a root `Grant`), non-root or external packages, secondary `main`s, or `@export`/`@c_fn` functions. Adding `ffi: Ffi {}` does not by itself authorize a plain helper or nested closure/task to originate `provide { secp256k1.Native }` — instead, declare `needs { secp256k1.Native }` on helpers and provide it at the root outside the call or worker callback. Avoid adding an unnecessary `ffi: Ffi {}` block in the direct-root case, since it grants broader root FFI authority (such as the root's own FFI, `std.os.Libc`, and eligibility to provide `std.Unsafe` in a local non-external root; see `docs/blood-defaults.md`) than the `allow_ffi: true` dependency edge alone.

```blood
Package {
    name: "my_app"
    deps: [Dep { name: "secp256k1", allow_ffi: true }]
}
```

```blood
provide { secp256k1.Native } {
    let ctx = secp256k1.Context.open()?
    defer ctx.close()

    let key = secp256k1.PublicKey.decode(ctx, key_bytes)?
    let msg = secp256k1.Message.from_bytes(digest32)?
    let sig = secp256k1.Signature.decode_compact(ctx, sig_bytes)?
    if ctx.verify(msg, sig, key) is std.crypto.SignatureCheck.Valid {
        // signature is valid and lower-S
    }
}
```

## Interoperability and error behavior

- **SEC1 public key formats:** `PublicKey.decode` accepts compressed (33 bytes, `0x02`/`0x03`), uncompressed (65 bytes, `0x04`), and parity-checked hybrid (65 bytes, `0x06`/`0x07`) encodings matching `libsecp256k1`. Use `PublicKey.decode_compressed` or `PublicKey.decode_uncompressed` to require a single canonical wire format and reject hybrid keys.
- **Strict DER parsing and clamping:** `Signature.decode_der` delegates to `secp256k1_ecdsa_signature_parse_der`, rejecting BER and non-canonical DER syntax (non-minimal lengths, extra `0x00`/`0xFF` integer padding, indefinite lengths, wrong tags, trailing bytes) with `Error.InvalidSignature`. Matching `libsecp256k1`, syntactically valid strict DER with negative integers, integers `>= n`, or components exceeding 32 significant bytes is accepted with each offending component independently clamped to `0` (such signatures always return `SignatureCheck.Invalid` from `Context.verify`).
- **Unnormalized external signatures (e.g. OpenSSL):** Libraries such as OpenSSL produce ECDSA signatures with either low-S or high-S. `Context.verify` rejects high-S signatures strictly; call `Signature.normalized` before `Context.verify` only when your protocol explicitly permits malleable signatures.
- **Message digest reduction:** Matching SEC 1 and `libsecp256k1`, `Context.verify` and `Context.recover` reduce the 32-byte big-endian `Message` digest modulo the curve order `n` (so digests `>= n` behave identically to `digest mod n`).
- **In-process vs. wire portability:** `PublicKey`, `Signature`, and `RecoverableSignature` may be reused across distinct `Context` instances within the same process, but their internal bytes are opaque and not portable across processes, platforms, or `libsecp256k1` versions. Serialize with `to_compressed`, `to_uncompressed`, `to_compact`, or `to_der` for storage or network interchange.
- **Error mapping:**
  - `Error.ContextInitFailed` — `secp256k1_context_create` returned `NULL`.
  - `Error.InvalidLength` — input slice length did not match the expected fixed size (`32`, `33`, `64`, `65`, or non-empty for DER).
  - `Error.InvalidPublicKey` — invalid SEC1 prefix, field coordinate `>= p`, point at infinity, hybrid parity mismatch, or off-curve point.
  - `Error.InvalidSignature` — compact scalar `>= n` or malformed/non-canonical ASN.1 DER syntax.
  - `Error.InvalidRecoveryId` — raw recovery ID outside `0..=3`.
  - `Error.RecoveryFailed` — recovery failed (`R == 0`, `S == 0`, `R >= p - n` with `Id2`/`Id3`, or no curve point for the signature).

## Trust boundaries and safety notes

- **Trusted native code (`allow_ffi: true`):** `libsecp256k1` runs as native C code in the same process; Blood's capability system does not sandbox foreign C libraries. `pkg/secp256k1` declares `caps: []` (no ambient OS capabilities), uses zero `std.Unsafe`, and restricts `ffi.symbols` to the exact 14 C symbols required for context management, public key parsing/serialization, ECDSA signature parsing/serialization/normalization/verification, and ECDSA recovery. No secret-key, signing, RNG, or callback-mutation symbols are bound.
- **No illegal-argument aborts from safe callers:** `libsecp256k1` invokes its default aborting illegal-argument callback if passed `NULL` pointers, invalid flags, undersized buffers, or recovery IDs outside `0..=3`. Every public wrapper in `pkg/secp256k1` validates slice lengths (`> 0` / exact fixed lengths), `RecoveryId` variants (`Id0..Id3`), and buffer capacities before calling C, and uses a `linear` `Context` handle so contexts cannot be used after destruction or double-freed.
- **Thread safety:** `Native` is `shareable` because `Context.close` consumes `move ctx` exclusively while every verification, parsing, serialization, and recovery call takes a read-only `const secp256k1_context *`, which `libsecp256k1` guarantees is safe for concurrent use across threads. `Context` itself is a `linear` handle and not `std.Shareable`: concurrent read-only use is allowed through concrete scoped worker borrows such as a `std.tasks.par_map` callback, not through `std.Shareable`-bounded APIs.
- **Pre-hashed digests:** `Message` holds a 32-byte digest. Callers are responsible for hashing application data with a cryptographic hash function (e.g. `std.crypto.sha256`) before verifying or recovering.
- **Malleability (low-S vs. high-S):** `Context.verify` enforces `libsecp256k1`'s strict lower-S rule and rejects high-S signatures as `SignatureCheck.Invalid`. Matching `libsecp256k1`, `Context.recover` recovers keys from both lower-S and high-S signatures; callers that require non-malleable recovery should inspect `signature.to_signature(ctx).normalized(ctx).was_high_s`.
- **Target support:** Requires a native `libsecp256k1` archive/shared library for the target platform. Auto-linking covers Linux, macOS, and Windows (MSVC) only; other targets (including `android-arm64`, Apple app `--staticlib` targets, and `wasm32-*` with a prebuilt archive) do not auto-link `libsecp256k1` because Blood's `Ffi` manifest schema does not yet declare a separate non-Windows fallback. Pure WebAssembly builds without a linked `libsecp256k1` object are not supported.