# jwt

> [!WARNING]
> **The Blood `pkg/jwt` package is early pre-alpha and unaudited. Do not use it in production.** APIs will change.

JSON Web Token (JWT / JWS) signing and defensive verification in pure Blood (`caps: []`, zero FFI,
zero `unsafe`), built directly on `std.crypto`, `std.enc`, and `std.json`.

Implements **RFC 7519** (JWT), **RFC 7515** (JWS Compact Serialization), **RFC 7518 §3.2**
(HMAC-SHA-256/384/512), **RFC 8037 §3.1** (EdDSA over Ed25519), and **RFC 8725** (JWT Best Current
Practices).

## Supported Scope & Non-Goals

**Supported:**
- JWS Compact Serialization (`header.payload.signature`, 3 unpadded base64url segments).
- Algorithms backed by `std.crypto`:
  - `HS256` (HMAC-SHA-256, 32-byte tag, minimum 32-byte key per RFC 7518 §3.2)
  - `HS384` (HMAC-SHA-384, 48-byte tag, minimum 48-byte key per RFC 7518 §3.2)
  - `HS512` (HMAC-SHA-512, 64-byte tag, minimum 64-byte key per RFC 7518 §3.2)
  - `EdDSA` (RFC 8032 Ed25519, 64-byte signature, 32-byte seed / public key)
- Typed, algorithm-pinned keys (`SigningKey`, `VerifyingKey`) with precomputed HMAC states,
  redacted `Show`, and `std.crypto.Wipe` zeroization.
- Explicit algorithm allowlist (`Validation.allowed_algorithms: AlgorithmSet`), fail-closed
  defaults (`require_exp: true`, `leeway: 0`), caller-supplied Unix time (`now: i64`, no ambient
  clock), overflow-safe temporal bounds, `require_{exp,nbf,iat,iss,aud,sub,jti}`, and explicit
  RFC 7519 §5.1 / RFC 8725 §3.11 `typ` enforcement (with `"application/"` media-type normalization).
- Registered RFC 7519 §4.1 claims (`iss`, `sub`, `aud` single-string or string-array, `exp`, `nbf`,
  `iat`, `jti`, including fractional `NumericDate` support) plus typed custom payloads via
  `@derive(std.Json)` (`sign_typed`, `verify_typed<T>`).
- Safe `kid`-based key rotation via `peek_header`, returning a distinct `UnverifiedHeader` type.
- External-algorithm JWS inspection and verification via `peek_raw_header_with` and `verify_with`
  (`RawHeader` / `RawToken`, stack-buffered signatures up to `MAX_EXTERNAL_SIG_BYTES` = 1024 bytes,
  reusing the same RFC 8725 verify-before-decode, strict base64url, header, `Limits`, and claims
  checks without adding crypto dependencies or capabilities).

**Explicitly out of scope (fail closed):**
- `"alg": "none"` (unsecured JWTs) — unconditionally rejected.
- RSA (`RS*`/`PS*`) and NIST ECDSA (`ES256`/`ES384`/`ES512`) — not built into `std.crypto`;
  callers provide their own verifier callback via `verify_with`.
- JWE (encrypted 5-segment tokens, `"enc"`), JWS JSON Serialization, detached/unencoded payloads
  (`"b64": false`, RFC 7797), compression (`"zip"`), and `"crit"` critical header extensions.
- Remote key fetching (`jku`/`x5u`/JWKS HTTP) or trusting embedded header keys (`jwk`/`x5c`) —
  `caps: []` guarantees zero network or ambient I/O access; callers always supply a `VerifyingKey`.
- Nested JWTs (`cty: "JWT"`) are not automatically unwrapped; callers inspect `header.cty`.
- Pre-1.0 pure-Blood cryptography (`std.crypto`) has not yet been independently audited.

## Security Properties (RFC 8725)

1. **Double algorithm pinning:** Verification requires both `validation.allowed_algorithms.contains(alg)`
   (non-empty allowlist) and `key.algorithm() == alg`. An Ed25519 public key can never verify an
   `HS256` token, and an `HS256` key can never verify an `HS512` token.
2. **Verify before parsing payload:** Cryptographic signature verification runs over
   `token[0..second_dot]` before the payload segment is base64url-decoded or parsed as JSON.
3. **Strict unpadded base64url (RFC 4648 §5):** Rejects `=` padding, `+`/`/` standard-alphabet
   bytes, whitespace, invalid lengths (`len % 4 == 1`), and non-zero unused trailing bits.
4. **Strict RFC 8259 JSON & duplicate-key rejection:** Rejects trailing bytes, unpaired UTF-16
   surrogates, non-object payloads, and duplicate top-level keys (including Unicode-escaped aliases
   such as `"\\u0061lg"` / `"\\u0065xp"`) in both header and payload.
5. **Bounded resources (`Limits`):** Caps encoded token size (16 KiB), decoded header (4 KiB),
   decoded payload (16 KiB), top-level field counts (64 / 256), and `aud` array length (64) before
   allocating.
6. **Overflow-safe time checks & constant-time MACs:** `exp`/`nbf`/`iat` checks handle arbitrary
   `i64` timestamps and `u64` leeway without overflow; HMAC tags are compared with
   `std.crypto.ct_eq_fixed` and temporary tag/MAC buffers are wiped via `std.mem.volatile_zero`.

## API Overview

```blood
// Keys (algorithm-pinned, redacted Show, std.crypto.Wipe)
pub fn SigningKey.hs256(secret: [u8]) -> SigningKey fails { Error }
pub fn SigningKey.hs384(secret: [u8]) -> SigningKey fails { Error }
pub fn SigningKey.hs512(secret: [u8]) -> SigningKey fails { Error }
pub fn SigningKey.ed25519_seed(seed: [u8]) -> SigningKey fails { Error }
pub fn SigningKey.ed25519_from_array(seed: [u8; 32]) -> SigningKey
pub fn SigningKey.verifying_key(k: SigningKey) -> VerifyingKey fails { Error }
pub fn SigningKey.wipe(mut k: SigningKey)

pub fn VerifyingKey.hs256(secret: [u8]) -> VerifyingKey fails { Error }
pub fn VerifyingKey.hs384(secret: [u8]) -> VerifyingKey fails { Error }
pub fn VerifyingKey.hs512(secret: [u8]) -> VerifyingKey fails { Error }
pub fn VerifyingKey.ed25519_public(public_key: [u8]) -> VerifyingKey fails { Error }
pub fn VerifyingKey.ed25519_from_array(public_key: [u8; 32]) -> VerifyingKey
pub fn VerifyingKey.wipe(mut k: VerifyingKey)

// Signing
pub fn sign(header: Header, claims: Claims, key: SigningKey) -> str fails { Error }
pub fn sign_into(header: Header, claims: Claims, key: SigningKey, mut out: std.bytes.Bytes) fails { Error }
pub fn sign_typed<T: std.Json>(header: Header, payload: T, key: SigningKey) -> str fails { Error }
pub fn sign_typed_into<T: std.Json>(header: Header, payload: T, key: SigningKey, mut out: std.bytes.Bytes) fails { Error }
pub fn sign_raw_payload(header: Header, payload_json: [u8], key: SigningKey) -> str fails { Error }
pub fn sign_raw_payload_into(header: Header, payload_json: [u8], key: SigningKey, mut out: std.bytes.Bytes) fails { Error }

// Inspection & Verification
pub fn peek_header(token: str) -> UnverifiedHeader fails { Error }
pub fn peek_header_with(token: str, limits: Limits) -> UnverifiedHeader fails { Error }
pub fn verify(token: str, key: VerifyingKey, validation: Validation) -> Token fails { Error }
pub fn verify_claims(token: str, key: VerifyingKey, validation: Validation) -> VerifiedClaims fails { Error }
pub fn verify_typed<T: std.Json>(token: str, key: VerifyingKey, validation: Validation) -> TypedToken<T> fails { Error }
pub fn validate_claims(claims: Claims, validation: Validation) fails { Error }

// External-Algorithm Inspection & Verification (pass AlgorithmSet.empty() in Validation)
pub const MAX_EXTERNAL_SIG_BYTES: u64 = 1024
pub fn peek_raw_header_with(token: str, limits: Limits = Limits.default()) -> RawHeader fails { Error }
pub fn verify_with(
    token: str,
    allowed_algs: [str],
    validation: Validation,
    max_sig_bytes: u64,
    verify_sig: (RawHeader, [u8], [u8]) -> bool,
) -> RawToken fails { Error }
```

## Example

```blood
@derive(std.Json)
struct SessionClaims {
    pub iss: str
    pub sub: str
    pub aud: jwt.Audience
    pub exp: i64
    pub tenant_id: str
    pub role: str
}

let sk = jwt.SigningKey.ed25519_from_array(seed)
let vk = sk.verifying_key()?

let token = jwt.sign_typed(
    jwt.Header.with_typ(.EdDSA, "at+jwt"),
    SessionClaims {
        iss: "https://auth.example.test",
        sub: "user_42",
        aud: .Single("api.example.test"),
        exp: now + 3600,
        tenant_id: "org_1",
        role: "admin",
    },
    sk,
)?

let policy = jwt.Validation {
    allowed_algorithms: jwt.AlgorithmSet.only(.EdDSA),
    now,
    issuer: .Some("https://auth.example.test"),
    audience: .Some("api.example.test"),
    required_typ: .Some("at+jwt"),
}
let verified = jwt.verify_typed<SessionClaims>(token, vk, policy)?
```

## Verification

```sh
blood check pkg/jwt/
blood test pkg/jwt/
blood test --release pkg/jwt/
blood lint pkg/jwt/
```