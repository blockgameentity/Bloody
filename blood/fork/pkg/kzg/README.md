# kzg

> [!WARNING]
> **The Blood `pkg/kzg` package is early pre-alpha and unaudited. Do not use it in production.** APIs will change.

Protocol-agnostic KZG10 polynomial commitments, single-point and multi-point openings, homomorphic commitment/proof operations, and single/batch pairing verification over BLS12-381 (`namespace kzg`), backed by Supranational's established native [`blst`](https://github.com/supranational/blst) library via narrow, exact-allowlisted link-time FFI bindings (`BlstSys`).

`pkg/kzg` is intentionally protocol-agnostic: it contains **no Ethereum EIP-4844 blob/root-of-unity domain conventions, no versioned hashes, and no EVM logic**.

## Architecture

- **Pure-Blood algorithms (`scalar.blood`, `poly.blood`, `setup.blood`, `kzg.blood`):**
  - `Scalar` implements canonical BLS12-381 scalar field arithmetic ($\mathbb{F}_r$) in Montgomery form with strict canonical byte decoding (`from_be_bytes` / `from_le_bytes`, rejecting values $\ge r$) and explicit wide modular reduction (`from_be_bytes_mod_order`, `from_le_bytes_mod_order`, `hash_to_scalar`).
  - `Polynomial` implements canonical monomial-basis univariate polynomials over $\mathbb{F}_r[X]$ (Horner evaluation, synthetic Ruffini division `div_linear`, Euclidean `div_rem`, vanishing polynomials, and Lagrange interpolation).
  - Pure-Blood 4-bit windowed Pippenger multi-scalar multiplication (`msm_g1`, `msm_g2`), KZG10 commit/open/verify/batch/multi-point logic, and `BKZG01` SRS validation/serialization.
- **Direct link-time `libblst` bindings (`sys.blood`):**
  - Zero bundled C source files, zero `dlopen`/runtime loading, zero `std.Unsafe`, and zero backend handles.
  - `package.blood` links `-lblst` (`common: Link { libs: ["blst"] }`) with an explicit allowlist of the exact 29 `blst_*` symbols used by `BlstSys` (no `blst_*` wildcards).
  - Matches `blst` v0.3.17's compiled `src/server.c` C ABI (`int`/`i32` for `cbit` and predicate returns, `size_t`/`std.ffi.CSize` for `nbits`, 32-bit `BLST_ERROR`, 8-byte-aligned `@repr(C)` structs assuming 64-bit `limb_t`).

## Native dependency setup (`libblst`)

`pkg/kzg/package.blood` links `-lblst` (`common: Link { libs: ["blst"] }`) with zero bundled C sources and zero headers required at compile time.

### Local / temporary build (no global install)

Build `libblst.a` in a temporary directory and pass it to the linker via `LIBRARY_PATH`:

```sh
BLST_DIR="/tmp/blst-build"
git clone --depth 1 --branch v0.3.17 https://github.com/supranational/blst.git "$BLST_DIR"
(cd "$BLST_DIR" && ./build.sh)

blood --db /tmp/blood-kzg-db check pkg/kzg/
blood --db /tmp/blood-kzg-db lint pkg/kzg/
LIBRARY_PATH="$BLST_DIR" blood --db /tmp/blood-kzg-db test pkg/kzg/
```

### Example

Add `Dep { name: "kzg", allow_ffi: true }` in your package's `package.blood` (and `ffi: Ffi {}` on a root). Wire `provide { kzg.BlstSys }` inside `main()` (or a `test`):

```blood
pub fn main() {
    let ok: bool = provide { kzg.BlstSys } {
        try {
            // Load a verified ceremony SRS via from_compressed or from_bytes.
            let setup = kzg.Setup.from_compressed(g1_powers, g2_powers)?

            let poly = kzg.Polynomial.from_coeffs([
                kzg.Scalar.from_u64(7u64),
                kzg.Scalar.from_u64(13u64),
                kzg.Scalar.from_u64(42u64),
            ])
            let commitment = kzg.commit(setup, poly)?
            let opening = kzg.open(setup, poly, kzg.Scalar.from_u64(17u64))?
            kzg.verify_opening(setup, commitment, opening).is_valid()
        } catch { _ => false }
    }
    assert ok
}
```

## Public API & Error Semantics

`pkg/kzg` separates **structural / decoding / precondition failures** (`fails { Error }`) from **cryptographic verification verdicts** (`VerifyResult.Valid` / `VerifyResult.Invalid`):

- **Sealed primitives:** `Scalar` (canonical $\mathbb{F}_r$), `Polynomial` (canonical monomial $\mathbb{F}_r[X]$ with trailing zeros stripped), `G1Point`, `G2Point`, `Commitment`, and `Proof` (all curve values stored in canonical Zcash compressed form after strict encoding, on-curve, and prime-order subgroup validation).
- **Commit & open:** `commit`, `commit_coeffs` (strictly checks `coeffs.len <= setup.max_coeffs()`), `open`, and `open_multi` (distinct points, `1 <= points.len <= setup.max_g2_degree()`).
- **Verify:** `verify` / `verify_opening` (infallible on sealed inputs; returns `VerifyResult`), `verify_batch` / `verify_batch_with_challenge` (empty slice returns `VerifyResult.Valid`, 1-item slice delegates to `verify`, `challenge == 0` fails with `Error.InvalidScalar`, `items.len > MAX_BATCH_OPENINGS` fails with `Error.InvalidInput`), and `verify_multi` / `verify_multi_opening` (returns `VerifyResult.Invalid` if the interpolated polynomial degree exceeds `setup.max_degree()`, and fails with `Error.InvalidPolynomial` / `Error.DegreeTooLarge` on invalid point sets).
- **Error mapping:** Point decoding fails with `Error.MalformedEncoding`, `Error.PointNotOnCurve`, or `Error.PointNotInSubgroup`; non-canonical scalars ($\ge r$), wrong scalar lengths, zero inverse, or zero batch challenge fail with `Error.InvalidScalar`.

## Explicit Trusted Setup (SRS)

KZG10 security relies on a **Structured Reference String (SRS)** of monomial powers of a secret $\tau \in \mathbb{F}_r^\times$:
- `g1_powers`: $[G_1, [\tau]G_1, \dots, [\tau^D]G_1]$ ($48 \cdot (D + 1)$ Zcash-compressed bytes, $1 \le D + 1 \le 2^{20}$).
- `g2_powers`: $[G_2, [\tau]G_2, \dots, [\tau^K]G_2]$ ($96 \cdot (K + 1)$ Zcash-compressed bytes, $2 \le K + 1 \le 2^{16}$).
  - Single-point and batch verification require only $K \ge 1$ ($G_2, [\tau]G_2$).
  - Whenever $K \ge 2$ (`g2_count >= 3`), $D \ge 1$ (`g1_count >= 2`) is also required so higher $\mathbb{G}_2$ powers can be pairing-checked against $[\tau]G_1$.
  - Multi-point openings at $k$ distinct points (`open_multi` / `verify_multi`) require $K \ge k$.

### Validation guarantees on `Setup` load

`Setup.from_compressed` and `Setup.from_bytes` default to `SetupValidation.FullPairingCheck`:
1. Enforces exact lengths, `BKZG01` header/reserved-zero/checksum rules, and upper bounds (`MAX_SRS_G1_POINTS`, `MAX_SRS_G2_POINTS`) — failing with `Error.InvalidSetup`.
2. Decodes every $\mathbb{G}_1$ and $\mathbb{G}_2$ point with strict Zcash canonical encoding, on-curve, and **mandatory prime-order subgroup** checks (`blst_p1_affine_in_g1` / `blst_p2_affine_in_g2`) — propagating `Error.MalformedEncoding`, `Error.PointNotOnCurve`, or `Error.PointNotInSubgroup`.
3. Verifies exact canonical BLS12-381 generators at index `0` (`g1[0] == G1`, `g2[0] == G2`).
4. Rejects $\tau = 0$ (`g2[1]` and `g1[1]` cannot be the point at infinity).
5. Verifies $e([\tau]G_1, G_2) = e(G_1, [\tau]G_2)$ (checked in both `FullPairingCheck` and `BasePairingOnly` when $D \ge 1$) and, under `FullPairingCheck`, runs a batched pairing consistency check across all $\mathbb{G}_1$ powers and all $\mathbb{G}_2$ powers. Pass caller-supplied randomness via `from_compressed_with` / `from_bytes_with` when verifying an untrusted SRS interactively. `BasePairingOnly` skips the higher-power pairing batch and should only be used for setups whose higher powers were already verified out-of-band.

### `BKZG01` binary SRS format

`Setup.to_bytes` / `Setup.from_bytes` use a minimal, protocol-agnostic container:
- 6-byte magic `"BKZG01"` + 2 zero reserved bytes
- 8-byte little-endian `g1_count` + 8-byte little-endian `g2_count`
- `48 * g1_count` Zcash-compressed `G1` points
- `96 * g2_count` Zcash-compressed `G2` points
- 32-byte trailing SHA-256 checksum over header and body

### Testing-only setup generation

`Setup.insecure_for_testing(max_degree, max_g2_degree, tau)` derives an SRS from a caller-known $\tau \neq 0$. **Never use this in production:** anyone who knows $\tau$ can forge valid KZG proofs for arbitrary false evaluations.

## Interoperability Verification

`pkg/kzg/kzg_tests.blood` pins byte-for-byte known-answer vectors against:
- Zcash / IETF canonical BLS12-381 $\mathbb{G}_1$ and $\mathbb{G}_2$ generators and strict encoding/subgroup rejection rules.
- Standalone C `supranational/blst` v0.3.17 (`bindings/blst.h`) commitment, single-point opening, and multi-point opening reference vectors.
- Published Ethereum KZG Ceremony monomial powers ($\mathbb{G}_1, \mathbb{G}_2$) loaded through `Setup.from_compressed(..., FullPairingCheck)` and published Ethereum Consensus-Spec `verify_kzg_proof` known-answer vectors (valid, infinity, invalid, off-curve, cofactor, and malformed lengths) — verifying standard protocol-agnostic KZG10 compatibility without introducing EIP-4844 blob conventions.

## Trust boundaries

- **Native FFI is trusted code, not a sandbox.** `pkg/kzg` declares `ffi: Ffi { ... }` in `package.blood` (`caps: []`, `test_caps: []`, `deps: []`). Any package depending on `kzg` must explicitly opt in with `Dep { name: "kzg", allow_ffi: true }` and wire `provide { kzg.BlstSys }` at an authorized root. Code inside `libblst` executes with host process privileges.
- **Narrow, explicit symbol manifest.** `package.blood` lists the exact 29 `blst_*` symbols used by `BlstSys` (no wildcards). All raw extern operations are `priv` on `BlstSys`, so external callers can only reach `libblst` through validated Blood wrappers.
- **Zero `std.Unsafe` in Blood code.** All FFI crossings use typed `@repr(C)` structs (`RawP1`, `RawP1Affine`, `RawP2`, `RawP2Affine`, `RawFp12`, assuming 64-bit `limb_t`), borrowed slices (`@ptr [u8]` / `@ptr mut [u8]`), `i32` flags/predicates matching `blst`'s compiled `src/server.c`, and `std.ffi.CSize`.
- **Thread safety:** `BlstSys` is `shareable`; every bound `blst_*` symbol operates solely on caller-owned buffers with no mutable library globals, and `Setup` is immutable after construction.

## Limitations

1. **64-bit `limb_t` assumption & `blst` v0.3.x ABI:** `RawP1`, `RawP1Affine`, `RawP2`, `RawP2Affine`, and `RawFp12` match `blst` v0.3.x on 64-bit targets (`x86_64` / `arm64`, LP64/LLP64) and require `libblst` at link time (not available on Wasm without a compatible `libblst` archive).
2. **Monomial basis only:** Commitments and openings operate on monomial coefficients $\sum c_i X^i$. Built-in Lagrange-basis SRS, FFT/NTT coset transforms, and protocol-specific domain encodings are intentionally out of scope.
3. **Unblinded KZG10 (not hiding / zero-knowledge):** Standard KZG10 commitments are binding under the $q$-SDH assumption in the algebraic group model, not perfectly hiding for low-entropy polynomials.
4. **Side-channel scope:** Curve operations rely on `blst`. Pure-Blood `Scalar` arithmetic uses branchless carry/borrow add/sub/mul, while `Scalar.inv` and `Scalar.pow_u64` branch on exponent bits (the exponent $r - 2$ in `inv` is public; `pow_u64` is intended for public exponents) and `Polynomial` / `msm_g1` / `msm_g2` skip zero coefficients.
5. **Unaudited wrapper:** `pkg/kzg` is unaudited and unsuitable for production.