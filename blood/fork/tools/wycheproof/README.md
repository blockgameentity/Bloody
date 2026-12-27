# wycheproof

> [!WARNING]
> **This is a test harness for `std.crypto`, `std.hash`, and `pkg/tls`, which are early pre-alpha and not yet independently audited. Do not use them in production.** Passing test vectors does not constitute a security audit.

Standalone pure-Blood verifier running pinned [C2SP/wycheproof](https://github.com/C2SP/wycheproof)
`testvectors_v1/*.json` suites against `std.crypto` and `pkg/tls`, plus the built-in official
[BLAKE3-team/BLAKE3](https://github.com/BLAKE3-team/BLAKE3) `test_vectors/test_vectors.json` suite
(`src/runners_blake3.blood`) against `std.hash`.

It sits outside the root bootstrap workspace (`Workspace { members: ["."] }`). Each of the 52 files in `src/manifest.blood` is pinned at commit
`cb2308fa39a7451e03405ef4796d62dc9924d82d` with its SHA-256 digest, `expected_tests`, and
`expected_skipped`. The SHA-256 digest is verified before decoding; `numberOfTests`, observed test
case count, and `expected_skipped` are verified after decoding and traversal. The embedded
`blake3_test_vectors.json` suite is pinned at commit `ae3e8e6b3a5ae3190ca5d62820789b17886a0038`
(SHA-256 `dcb91ea8accc77e6d6e632af7cdc1a99a9f3ae78cf648da595c7d064db32f624`) and runs automatically
(both in `blood test` and in the CLI, selectable with `--suite blake3`; execution runs still require a non-empty `--vectors-dir`).

## Build, test, and run

Stage a disposable workspace with `std`, `pkg/verify`, `pkg/tls`, and `tools/wycheproof`:

```sh
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pkg" "$WORK/tools"
cp -R std "$WORK/std"
cp -R pkg/verify "$WORK/pkg/verify"
cp -R pkg/tls "$WORK/pkg/tls"
cp -R tools/wycheproof "$WORK/tools/wycheproof"
printf 'Workspace { members: ["std", "pkg/verify", "pkg/tls", "tools/wycheproof"] }\n' > "$WORK/workspace.blood"

(
  cd "$WORK"
  export BLOOD_STD_STORE=0
  blood load  --db .db .
  blood check --db .db tools/wycheproof/
  blood test  --db .db tools/wycheproof/
  blood build --db .db wycheproof.main -o wycheproof
)
```

Fetch the pinned vector commit and run:

```sh
git clone --depth 1 https://github.com/C2SP/wycheproof.git "$WORK/wycheproof-vectors"
git -C "$WORK/wycheproof-vectors" fetch --depth 1 origin cb2308fa39a7451e03405ef4796d62dc9924d82d
git -C "$WORK/wycheproof-vectors" checkout --detach cb2308fa39a7451e03405ef4796d62dc9924d82d

"$WORK/wycheproof" --vectors-dir "$WORK/wycheproof-vectors/testvectors_v1"
"$WORK/wycheproof" --vectors-dir "$WORK/wycheproof-vectors/testvectors_v1" --suite aes_gcm
"$WORK/wycheproof" --list
```

## Policy for `acceptable` and unsupported groups

Unclassified or mixed-unknown `result == "acceptable"` flags fail the run (every flag on an
`acceptable` case must belong to that suite's allowlist, and the flag list must be non-empty).
Explicit contract rules:

| Suite | Contract | Skipped groups |
| --- | --- | --- |
| `aes_gcm` | Valid: both `aes_gcm_open` and `aes_gcm_seal` verified. Invalid: 96-bit IVs must fail `BadTag` without altering a pre-populated sentinel output; non-96-bit invalid IVs must fail `InvalidNonceLength` on both `open` and `seal` without altering sentinel output | `keySize == 192`, `tagSize != 128`, non-96-bit non-invalid IVs |
| `chacha20_poly1305` | Valid: both `open` and `seal` verified. Invalid: 96-bit IVs must fail `AeadOpenError.BadTag` without altering a pre-populated sentinel output; non-96-bit invalid RFC 8439 IVs are statically rejected by the `[u8; 12]` nonce parameter (verified via `to_arr12`) | `keySize != 256`, `tagSize != 128`, non-96-bit non-invalid IVs |
| `chacha20_counter` | Valid: `chacha20_xor` and `chacha20_xor_into` must both match `ct`, and `chacha20_xor` must decrypt `ct` back to `msg`; invalid `CounterOverflow` must fail `AeadError.InputTooLong` (via `chacha20_xor`) and `AeadSealError.InputTooLong` (via `chacha20_xor_into`) without altering output buffers | `algorithm == "XChaCha20"` (192-bit nonce, 64-bit counter) |
| `x25519` | Raw `x25519` checked on every case; `acceptable` flags restricted to the RFC 7748 allowlist; `x25519_shared` must fail `LowOrderPoint` iff the output is all zero (`ZeroSharedSecret`) and match otherwise | None |
| `ed25519` | `SmallOrderPublicKey` and `MixedOrderPublicKey` must be rejected (prime-order key check); non-32-byte public keys fail the suite; each group's `publicKeyDer` is cross-checked via `tls.Cert.parse` | None |
| `ecdh_secp256r1_ecpoint` | `CompressedPoint` / `CompressedPublic` must be rejected (uncompressed SEC1 only) | None |
| `ecdh_secp384r1_ecpoint` | `CompressedPoint` / `CompressedPublic` must be rejected (uncompressed SEC1 only) | None |
| `ecdh_secp{256,384}r1` | Wraps each DER `SubjectPublicKeyInfo` in a minimal v3 certificate and parses it via `tls.Cert.parse` (requiring `cert.spki` to cover the exact input bytes) before calling `p{256,384}_shared`; `InvalidAsn`, explicit/modified curve parameters, wrong curves, and compressed points must be rejected | None |
| `ecdsa_secp256r1_sha{256,512}`, `ecdsa_secp384r1_sha{256,384,512}` (plus SHA-3/SHAKE) | Strict `valid` / `invalid` DER verification; each group's `publicKeyDer` is cross-checked via `tls.Cert.parse` | None |
| `hkdf_sha{256,384,512}` | `extract` + `expand`; `SizeTooLarge` must fail `HkdfError.OutputTooLong` | None |
| `hmac_sha{1,256,384,512}` | Full-length tags require both `hmac_sha*_verify` and computed digest equality on `valid` (and both false on `invalid`); truncated tags check the digest prefix and must be rejected by `hmac_sha*_verify` | Non-byte or oversized tags |
| `rsa_pss_*` (2048/3072/4096 + misc) | Strict `valid` / `invalid` with MGF1, matching hash, and `sLen == hLen`; key bounds (`2048..=8192`-bit odd modulus, odd `65537 <= e < 2^33`) and each group's `publicKeyDer` (`RsaForm.Rsae` matching `(n, e)`, or rejected when out of range alongside `tls.rsa_key_ok`) are checked via `tls.Cert.parse` before any skip | Other hashes, MGF1 hashes, salt lengths, or out-of-range key metadata |
| `rsa_pss_*_params` (2048/3072/4096 + misc) | Same signature contract as `rsa_pss_*`, plus each group's `publicKeyDer` is parsed via `tls.Cert.parse` as an `id-RSASSA-PSS` `PssFixed` key matching `(hash, n, e)`; unsupported parameter/key groups are still verified to be rejected by `tls.Cert.parse` before skipping signature execution | Unsupported hashes, MGF1 hashes, salt lengths, or out-of-range key metadata (after SPKI rejection check) |
| `rsa_signature_*` (2048/3072/4096/8192, SHA-256/384/512) | `MissingNull` must be rejected (canonical RFC 8017 §9.2 `DigestInfo`); key bounds (`2048..=8192`-bit odd modulus, odd `65537 <= e < 2^33`) and each group's `publicKeyDer` (`RsaForm.Rsae` matching `(n, e)`, or rejected when out of range alongside `tls.rsa_key_ok`) are checked via `tls.Cert.parse` before any skip | Other hashes or out-of-range key metadata (e.g. `e = 3`) |
| `siphash_{1_3,2_4}` | 128-bit key / 64-bit little-endian tag across `siphash{13,24}`, `SipKey.hash{13,24}`, and `SipKey.hash13_le` (for `msg.len <= 8`) | Other key/tag sizes |
| `blake3_test_vectors.json` (builtin) | All 35 official input lengths (`0..=102400` B) across `blake3`, `blake3_keyed`, and `blake3_derive_key` (105 checks), verifying one-shot 32 B, streaming 32 B, streaming 131 B XOF `finish_into`, and split-update parity | None |
