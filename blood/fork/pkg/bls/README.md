# bls

> [!WARNING]
> **The Blood `pkg/bls` bindings are early pre-alpha and unaudited. Do not use them in production.** APIs will change. Upstream `supranational/blst` is maintained separately (see upstream for its review/audit status); these Blood bindings and wrappers have not yet been independently audited.

BLS12-381 signature verification, signing, proof of possession, and aggregation (`namespace bls`), backed by Supranational's native [`blst`](https://github.com/supranational/blst) library via narrow, exact-allowlisted link-time FFI bindings (`BlstSys`).

## Standard ciphersuites

`pkg/bls` implements the IETF [`draft-irtf-cfrg-bls-signature-05`](https://datatracker.ietf.org/doc/draft-irtf-cfrg-bls-signature/) **minimal-pubkey-size** profile (`G1` 48-byte compressed public keys, `G2` 96-byte compressed signatures) with RFC 9380 `BLS12381G2_XMD:SHA-256_SSWU_RO_` hash-to-curve:

| `bls.Scheme` | Standard DST | Rogue-key defense |
| --- | --- | --- |
| `Scheme.Basic` | `BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_NUL_` | `aggregate_verify` enforces pairwise-distinct messages (`Error.DuplicateMessage`) via worst-case `O(n log n)` index sorting (no HashDoS). |
| `Scheme.MessageAugmentation` | `BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_AUG_` | Prepends each signer's 48-byte compressed public key to its message before hashing. |
| `Scheme.ProofOfPossession` | `BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_` (+ `BLS_POP_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_` for PoPs) | Callers verify each signer's `ProofOfPossession` (`pk.pop_verify(proof)?`) before using `fast_aggregate_verify` or duplicate-message `aggregate_verify`. |

Custom domain separation tags are also available through `SecretKey.sign_with_dst`, `PublicKey.verify_with_dst`, `fast_aggregate_verify_with_dst`, and `core_aggregate_verify_with_dst` (all reject empty DSTs with `Error.EmptyDst`; DSTs longer than 255 bytes are hashed per RFC 9380 §5.3.3, and non-empty `aug` prefixes are prepended as `aug || msg`).

## Validation guarantees

Every public API boundary enforces strict input validation before returning a typed value:

- **`SecretKey`**: linear handle backed by `std.crypto.Secret<[u8; 32]>` (must be consumed via `sk.wipe()`; formats as `"<REDACTED>"`). `SecretKey.keygen` requires `ikm.len() >= 32` (`MIN_KEYGEN_IKM_LEN`) and `key_info.len() <= 65_535` (`MAX_KEYGEN_INFO_LEN`, guarding `blst_keygen`'s stack VLA); `SecretKey.from_bytes` requires 32 big-endian bytes and `1 <= sk < r`.
- **`PublicKey`**: `from_bytes` (48B compressed) and `from_uncompressed` (96B uncompressed) reject wrong lengths, mismatched compression flags, malformed infinity bits, coordinates `>= p`, off-curve points, off-subgroup (cofactor/torsion) points, and the point at infinity (`Error.PublicKeyIsInfinity`). `AggregatePublicKey.finish` and `aggregate_public_keys` also reject empty inputs and key sets whose final sum cancels to infinity (intermediate cancellation followed by non-canceling terms recovers cleanly).
- **`Signature` & `ProofOfPossession`**: distinct nominal types (`ProofOfPossession` cannot be passed where a message `Signature` is expected). `from_bytes` (96B compressed) and `from_uncompressed` (192B uncompressed) enforce exact length, compression flags, field range `< p`, curve equation, prime-order `G2` subgroup membership, and non-infinity (`Error.SignatureIsInfinity`). `AggregateSignature.finish` and `aggregate_signatures` reject empty inputs and canceling sums.

## Interoperability and strict infinity policy

`pkg/bls` is byte-for-byte interoperable with `supranational/blst` (`v0.3.17`, C and Rust `blst::min_pk`), RFC 9380 Appendix J.10.1 `BLS12381G2_XMD:SHA-256_SSWU_RO_`, and the Ethereum Consensus Spec BLS12-381 test vectors (`ethereum/bls12-381-tests` `v0.1.2`), with **three intentional strict-infinity differences** from `ethereum/bls12-381-tests` `v0.1.2`:

1. **`deserialization_G1` (`0xc000...`):** `PublicKey.from_bytes` (and `from_uncompressed`) rejects the `G1` point at infinity with `Error.PublicKeyIsInfinity` (matching IETF `KeyValidate`), whereas Ethereum's raw `G1` deserialization vector expects acceptance.
2. **`deserialization_G2` (`0xc000...`):** `Signature.from_bytes` (and `from_uncompressed`, `ProofOfPossession.from_*`) rejects the `G2` point at infinity with `Error.SignatureIsInfinity`, whereas Ethereum's raw `G2` deserialization vector expects acceptance.
3. **`aggregate` of infinity signature (`[0xc000...]`):** Because `Signature` forbids infinity on construction and `AggregateSignature.finish` rejects canceling sums, aggregating an infinity signature fails with `Error.SignatureIsInfinity` rather than returning `G2` infinity.

Because neither `PublicKey` nor `Signature` can hold an infinity point, callers do not need separate post-decode infinity checks before verification or aggregation. Callers implementing Ethereum-specific `eth_fast_aggregate_verify` semantics (where an empty signer list paired with `G2` infinity is defined as valid) must handle that protocol-level sentinel explicitly before calling `fast_aggregate_verify`.

## Allocation and memory profile

- **Zero heap allocations on hot paths:** `PublicKey` / `Signature` / `ProofOfPossession` decoding and serialization, `SecretKey.public_key` / `sign` / `pop_prove`, `PublicKey.verify` / `pop_verify`, `aggregate_public_keys` / `aggregate_signatures`, `fast_aggregate_verify`, and `aggregate_verify` (all schemes for `n <= 64`) make zero heap allocations in Blood, using a stack `blst_pairing` context (4,096 B, covering standard `libblst`'s 3,192 B context; larger custom builds fall back to `Vec<u64>`).
- **Linear secret boxing:** `SecretKey.keygen`, `SecretKey.from_bytes`, and `SecretKey.to_bytes` allocate one linear `std.crypto.Secret<[u8; 32]>` heap box so secret scalars are wiped in place via `.wipe()`.
- **Large `Scheme.Basic` distinctness check:** `aggregate_verify(.Basic, ...)` sorts message indices on the stack for `n <= 64` and allocates a single `Vec<u64>` of length `n` when `n > 64`.

## Native dependency setup (`libblst`)

`pkg/bls/package.blood` links `-lblst` (`common: Link { libs: ["blst"] }`) with zero bundled C sources and zero headers required at compile time.

### Local / temporary build (no global install)

Build `libblst.a` in a temporary directory and pass it to the linker via `LIBRARY_PATH`:

```sh
BLST_DIR="/tmp/blst-build"
git clone --depth 1 --branch v0.3.17 https://github.com/supranational/blst.git "$BLST_DIR"
(cd "$BLST_DIR" && ./build.sh)

# Type-check, lint, and run debug + release tests against an isolated store DB:
blood --db /tmp/blood-bls-db check pkg/bls/
blood --db /tmp/blood-bls-db lint pkg/bls/
LIBRARY_PATH="$BLST_DIR" blood --db /tmp/blood-bls-db test pkg/bls/
LIBRARY_PATH="$BLST_DIR" blood --db /tmp/blood-bls-db test --release pkg/bls/
```

### System install (optional)

If your OS package manager provides `libblst` in standard linker search paths (`/usr/lib`, `/usr/local/lib`, or via `LIBRARY_PATH=/opt/homebrew/lib` on Apple Silicon macOS), no extra build step is needed beyond having `libblst.a` or `libblst.{so,dylib}` reachable by the linker.

## Trust boundaries

- **Native FFI is trusted code, not a sandbox.** `pkg/bls` declares `ffi: Ffi { ... }` in `package.blood` (`caps: []`, `deps: []`). Any package depending on `bls` must explicitly opt in with `Dep { name: "bls", allow_ffi: true }` and wire `provide { bls.BlstSys }` at an authorized root. Code inside `libblst` executes with the host process's privileges.
- **Narrow, explicit symbol manifest.** `package.blood` lists the exact 30 `blst_*` symbols used by `BlstSys` (no `blst_*` wildcard glob). All raw extern operations are `priv` on `BlstSys`, so external callers can only reach `libblst` through validated Blood wrappers.
- **Zero `std.Unsafe` in Blood code.** All FFI crossings use typed `@repr(C)` structs (`RawP1`, `RawP1Affine`, `RawP2`, `RawP2Affine`, assuming 64-bit `limb_t`), borrowed slices (`[u8]` / `@ptr [u8]` / `@ptr mut [u64]`), and `std.ffi.CSize`. `BlstSys` matches `blst`'s compiled `src/server.c` C ABI (`int` / `i32` and `size_t` / `CSize` rather than `blst.h`'s `bool`) so flag arguments are always defined across full 32-/64-bit registers and Win64 stack slots. The `blst_pairing` context is strictly scoped inside `run_pairing` (shared by single-pair and multi-pairing verification) so `blst_pairing_init`'s borrowed `dst` pointer never escapes the frame.
- **Proof-of-possession precondition.** `fast_aggregate_verify` and `aggregate_verify(.ProofOfPossession, ...)` assume the caller has already verified a `ProofOfPossession` for every participating `PublicKey`. Without PoP verification, an attacker can mount a rogue-key attack; use `Scheme.Basic` (distinct messages) or `Scheme.MessageAugmentation` when PoPs are unavailable.
- **Secret memory hygiene.** `SecretKey` stores its scalar in a linear heap-boxed `std.crypto.Secret<[u8; 32]>` and zeroes stack temporaries with `std.mem.volatile_zero` via `defer`; as noted in `std/crypto/secret.blood`, individual backend register/stack spills remain codegen-controlled, and native stack frames inside `libblst` follow `blst`'s own scrubbing.

## Example

```blood
namespace example

pub fn demo() -> () needs { bls.BlstSys } fails { bls.Error } {
    let ikm = [1u8; 32]
    let sk = bls.SecretKey.keygen(ikm, b"app-key-v1")?
    defer sk.wipe()

    let pk = sk.public_key()
    let pop = sk.pop_prove()
    pk.pop_verify(pop)?

    let msg = b"consensus statement"
    let sig = sk.sign(.ProofOfPossession, msg)
    pk.verify(.ProofOfPossession, msg, sig)?
    bls.fast_aggregate_verify([pk], msg, sig)?
}
```