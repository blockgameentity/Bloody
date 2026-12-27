# ctgrind

> [!WARNING]
> **This is a test harness for `std.crypto` and `pkg/tls`, which are early pre-alpha and not yet independently audited. Do not use them in production.** Dynamic `ctgrind` checks cover only the instrumented paths and do not constitute a security audit.

Test-only, off-the-hot-path Valgrind Memcheck (`ctgrind`) harness and Blood driver for
`std.crypto` and `pkg/tls` (note: both `std.crypto` and `pkg/tls` are custom pure-Blood implementations not yet
independently audited). Never listed in the root `workspace.blood` and never linked into `blood`
or release archives.

## Why it exists (and how it complements `tools/binsec/`)

- **`tools/binsec/`** (BINSEC/Rel) proves bounded relational constant-time properties symbolically
  over all inputs for fixed-size kernels (for example 32-byte inputs on baseline x86-64 SSE2).
- **`tools/ctgrind/`** (Valgrind Memcheck) runs the real release-compiled Linux x86-64 binary end
  to end on poisoned concrete secrets, covering multi-block and streaming inputs (200-byte and
  256-byte SHA-2, 131-byte HMAC keys, 272-byte 17-block AES-GCM, 600-byte ChaCha20 hitting the
  8-block `cc_batch_words` SIMD path, and 128/192/256/257-byte Poly1305 hitting the 4-way
  accumulator plus tail), `Secret<T>` and `std.Redacted<T>`
  wrappers, `volatile_zero` runtime zeroization checks, and `pkg/tls` wrappers, record framing, and
  asymmetric primitives.

## Layout

- `package.blood`, `workspace.blood`, `src/{main,anchors,report,valgrind,report_tests}.blood` — standalone Blood
  driver and unit tests (zero `ffi`, zero `unsafe`, zero `.copy()`). Stages the checkout's `std/`,
  `pkg/verify/`, `pkg/tls/`, and `harness/` into a private temp workspace, runs `blood lint` and `blood test` on
  the driver, lints and builds the harness with `BLOOD_STD_STORE=0` and `--release --symbols`,
  checks the native Valgrind guard (exit `3`), verifies both negative controls exit `42` with
  `1/1` matching taint context, runs all 33 fail-closed suites expecting exit `0` with `0/0`
  Memcheck errors under `BLOOD_RT_NOCACHE=1 BLOOD_RT_SCRUB=1`, optionally runs the 4 tracked
  non-blocking audit suites (`--include-known-leaks`), runs the fail-closed
  `objdump -d` `div`/`idiv` gate (zero allowlisted instructions), and writes logs plus
  `summary.md` under `--out`.
- `harness/` (`package.blood`, `main.blood`, `tls.blood`, `extra.blood`, `more.blood`, `edges.blood`) — standalone Blood harness covering:
  - **33 fail-closed suites (`--all`, 0 Memcheck errors required):**
    1. `ct` (`std.crypto.ct_*`)
    2. `ed25519` (`std.crypto.ed25519_*`)
    3. `hmac` (`std.crypto.hmac_sha{256,384,512}_*`, streaming)
    4. `hkdf` (`std.crypto.hkdf_sha{256,384,512}_*`)
    5. `sha2` (`std.crypto.sha{256,384,512}_*`, one-shot and streaming)
    6. `siphash` (`std.crypto.siphash{13,24}`, `SipKey`)
    7. `secret` (`std.crypto.Secret`, `Secret.init_with`/`with_bytes`, `std.Redacted.eq_bytes` (poisoned), `std.Redacted.eq_str` (functional-only), `volatile_zero`)
    8. `x25519` (`std.crypto.x25519`, `x25519_public`, plus unpoisoned `x25519_shared` low-order rejection)
    9. `aead` (`std.crypto.aes_gcm_*`, `AesGcmKey`, `chacha20_block`, `chacha20_xor` (114 B and 600 B, the latter covering the `>= 512` B SIMD batch), `poly1305_mac` (34 B plus 128/192/256/257 B on the `>= 128` B 4-way path), `chacha20_poly1305_seal` (114 B and 600 B), `chacha20_poly1305_seal_into` (1,420 B stitched), plus unpoisoned `chacha20_poly1305_open` round-trip and tampered-tag rejection at 114 B and 1,420 B)
    10. `tls_aead` (`tls.AeadKey` AES-128-GCM / AES-256-GCM / ChaCha20-Poly1305 and `tls.aes_gcm_seal` with poisoned key, nonce, AAD, and plaintext; unpoisoned `open` round-trip and tampered-tag rejection)
    11. `tls_hkdf_sha2` (`tls.hkdf_extract`, `hkdf_expand`, `hkdf_expand_label`, `derive_secret`, `Sha2`, `hash_into`, `Hmac`, `hmac_into`, `Secret32` zeroization check, `WipeGuard`, `rsa_pss_salt`)
    12. `tls_record` (`tls.HalfConn.from_secret`, `nonce`, `seal`, `rekey`, `retire`/`tls.internal.disarm_half_conn` across all three TLS 1.3 cipher suites with poisoned traffic secret and plaintext; unpoisoned `HalfConn.open` round-trip, tampered-tag rejection, and zero-padding stripping across word and tail boundaries)
    13. `tls_ec_basic` (`tls.p256_scalar_valid`, `tls.p384_scalar_valid`, `tls.ServerKey.ed25519` + `duplicate` + `sign`)
    14. `blake2` (`std.crypto.blake2b_*`, `blake2s_*`, keyed streaming `Blake2b`/`Blake2s` + `finish_into_wipe`)
    15. `blake3` (`std.hash.blake3`, `blake3_keyed`, `blake3_derive_key`, streaming `Blake3` + 131-byte XOF + 4/8/16-chunk SIMD + `volatile_zero`)
    16. `sha3` (`std.crypto.sha3_{224,256,384,512}_into`, `keccak256_into`, streaming `Sha3_{256,512}`, streaming `Keccak256` + `finish_into`/`wipe`/`finish_into_wipe`, `shake{128,256}_into`, streaming multi-call `Shake{128,256}.squeeze`)
    17. `aes_gcm_hoisted` (`std.crypto.AesGcmHoisted` `prepare_hoisted` for `powers = 1, 4, 8`, 3-span `seal_spans` on 60 B and 272 B, `zeroize`)
    18. `sha1` (`std.crypto.sha1_into`, streaming `Sha1` + `finish_into_wipe`, `hmac_sha1_into`, `hmac_sha1_verify`)
    19. `hmac_stream_and_wipes` (streaming `HmacSha384`/`HmacSha512` + `finish_into_wipe`, poisoned-message `hmac_sha{256,384,512}_verify`, `Secret.from_mut`/`wipe` transfer-zeroization for `HmacSha256`, `Blake2b`, `AesGcmKey`)
    20. `tls_key_schedule` (`tls.KeySchedule` `early`/`enter_handshake`/`enter_master`/`derive`/`wipe` for SHA-256 (RFC 8448 §3) and SHA-384 (independently verified against RFC 8446 §7.1) with poisoned shared secret and transcript hashes)
    21. `crypto_edges` (`AesGcmKey.init_in_place`/`seal_into` 128/256 across 0/1/15/16/17/33 B, `chacha20_xor_into` 1/63/64/65/128/512 B, `SipKey.hash13_le`/`Secret.sip_hash13_le` 0..=8 B, `Secret.with_bytes`/`zeroize`/`wipe_with`, `Redacted.expose`/`into_inner`, `ct_copy_if`/`ct_eq_fixed` odd/unaligned lengths, `ct_add_carry_u64`/`ct_add_wide`)
    22. `blake2_and_hash_forks` (`Blake2b`/`Blake2s` `new_with_len`/`fork`/`finish_into`, `Blake2s` `Secret.from_mut`/`wipe`, `Blake3` `keyed`/`derive_key` streaming + `reset`, `Sha1.reset`, `Sha{256,384,512}` non-destructive `finish_into`, `HmacSha{256,384,512}` `fork`/`finish_into`)
    23. `chacha_poly_and_tls_edges` (`chacha20_poly1305_seal_into` 0..=960 B + unpoisoned `open_into` round-trip/tampered-tag, `chacha20_poly1305_seal_spans` 3-span and 1-byte-suffix, `poly1305_mac` 0..=127 B, `AesGcmKey.seal_spans` 128/256, `tls.Sha2` SHA-384/512 `fork`/`finish_into`, `tls.Hmac` SHA-512 `finish_into`)
    24. `sha3_shake_and_xof` (`Sha3_{224,256,384,512}`/`Keccak256` streaming `(rate - 1) + 2` vs one-shot, multi-rate `Shake128`/`Shake256` `squeeze`, keyed `Blake3` 16,385 B 16-chunk SIMD)
    25. `hkdf_and_tls_record_edges` (`hkdf_sha{256,384,512}_extract_into`/`expand_into` empty/poisoned salt, empty/140 B info, 1 B/block/multi-block OKM, `tls.HalfConn.seal` across 1..=1420 B boundaries for all three suites)
    26. `aes_gcm_and_chacha_bulk` (`AesGcmKey.seal_into` 128/256 across 127..=1420 B and 0..=128 B poisoned AAD, `chacha20_xor_into` 511..=1024 B, `chacha20_poly1305_seal_into` 1024/1536 B with 15..=64 B poisoned AAD, `poly1305_mac` 127..=512 B)
    27. `sha3_forks_secret_and_tls_edges` (`Sha3_{224,256,384,512}`/`Keccak256`/`Shake{128,256}` `fork()` at `(rate - 1) + 2`, `Secret.from_mut`/`wipe` for `HmacSha{384,512}` and `Sha3_*`/`Keccak256`/`Shake*`, `Secret.ed25519_*` + `ServerKey.ed25519` `sign_seeded`/`sign_scheme`, `tls.Sha2` SHA-256 `fork`, `tls.Hmac` SHA-256/384 `finish_into`, `tls.HalfConn` 4096 B seal + `rekey` and sequence `255 -> 256` rollover)
    28. `hash_hmac_bulk_and_key_edges` (`Blake3.derive_key` 16,385 B 16-chunk SIMD, `Blake2b`/`Blake2s` 2,048 B variable-length and keyed streaming, `Sha{1,256,384,512}` 4,096 B streaming + `reset`, HMAC-SHA-{1,256,384,512} exact block-size and block-size+1 keys over 2,048 B)
    29. `tls_max_record_and_long_label` (`tls.hkdf_expand_label` `info_len > 128` 514-byte cold path for SHA-256/384/512, `tls.HalfConn.seal` and `tls.AeadKey.seal` at 16,384 B for all three suites, `AesGcmHoisted.seal_spans` AES-256 and `chacha20_poly1305_seal_spans` 3-span/empty-middle at 1,420 B, `ct_eq` unequal-length clamp 0..=64 B, poisoned `ct_select_u{8,32,64}`)
    30. `blake_xof_and_fork_edges` (`Blake3` 131 B and 1,025 B XOF `finish_into` across unkeyed/keyed/derive-key, `Blake2b`/`Blake2s` `new_keyed` variable key/output lengths + mid-stream `finish_into` + `fork`, `Sha{1,256,384,512}` non-destructive mid-stream `finish_into` across 63/64/127/128 B)
    31. `tls_hkdf_thresholds_and_ct_ops` (`tls.hkdf_extract`/`hkdf_expand` 3h+1 B and `derive_secret` across SHA-256/384/512, `tls.KeySchedule` early/handshake/master for SHA-256/384, `tls.HalfConn.seal` + `rekey` across 0..=960 B AEAD framing thresholds, `Secret.{init_with,with_bytes,wipe_with,sip_hash*}`, `ct_{carry,add_carry,borrow,add_wide,copy_if}`, raw `x25519` and `x25519_public`)
    32. `tls_sha_hmac_hkdf_boundaries` (`tls.hkdf_expand_label` at exact `info_len = 128` inline vs `129` cold, `tls.hmac_into` and streaming `tls.Hmac` at exact block-size and block-size+1 keys plus empty message, `tls.hkdf_extract` over-block-size salt, `tls.hkdf_expand` 1 B and empty-info, `tls.hash_into` 56/112 B and 64/128 B, and `tls.Sha2` cross-block `fork`)
    33. `aead_hoisted_and_rekey_boundaries` (`AesGcmHoisted.seal_spans` for AES-128 and AES-256 across powers 1/4/8 and 0..=256 B edges, `chacha20_poly1305_seal_spans` 1..=129 B empty-middle + 1-byte suffix, `tls.HalfConn` 3 consecutive rekeys across all three suites, and direct `tls.AeadKey.new`/`seal`/`zeroize` with `tls.internal.disarm_aead_key` at 0 and 128 B)
  - **2 negative controls:** `--self-test-leak` (branch taint) and `--self-test-mem-leak` (address taint).
  - **4 tracked known-issue / declassification audit modes (`--include-known-leaks`):**
    `--known-tls-ec-mul`, `--known-tls-ecdsa-sign`, `--known-tls-rsa-pss`, and
    `--known-tls-record-open` (see table below).
- `ctgrind_shim.c` — tiny C shim exposing `blood_ctgrind_poison`, `blood_ctgrind_unpoison`,
  `blood_ctgrind_unpoison_bool`, `blood_ctgrind_unpoison_u64`, and `blood_ctgrind_running`. Kept
  in C solely because Valgrind's `VALGRIND_MAKE_MEM_UNDEFINED`, `VALGRIND_MAKE_MEM_DEFINED`, and
  `RUNNING_ON_VALGRIND` are C inline-asm client-request macros in `<valgrind/memcheck.h>`.

## Usage (Linux x86-64)

```sh
# Build the driver against the installed Blood compiler's std-store
(cd tools/ctgrind && BLOOD_LTO=off BLOOD_OBJ_CACHE=0 blood build ctgrind.main -o /tmp/ctgrind)

# Run against this checkout's std/ and pkg/tls/ (defaults: --cpu x86-64-v3 --lto off)
/tmp/ctgrind --root . --out /tmp/ctgrind-logs --include-known-leaks
```

Optional flags: `--blood PATH`, `--cpu CPU` (defaults to `BLOOD_CPU` or `x86-64-v3`), `--lto
off|thin|full` (defaults to `BLOOD_LTO` or `off`), `--arm64-div` (also cross-compile the
harness IR to `aarch64-unknown-linux-gnu` and run the fail-closed `udiv`/`sdiv` disassembly
gate), `--arm64-div-only` (run driver/harness checks and the `aarch64` `udiv`/`sdiv` gate
without Valgrind), `--include-known-leaks` (also runs the 4
tracked `pkg/tls` audit suites with `--error-limit=no`, enforces each suite's anchored
`ERROR SUMMARY` count cap, per-rule context caps, zero suppressions, and documented error-kind + canonical symbol/file + caller-frame baseline,
logs full traces, and emits `::warning::` annotations; crashes, assertion failures, missing stdout
markers, or any unexpected/new error still fail the run).

## CI & Release Triggers

- **`.github/workflows/crypto-ctgrind.yml`** — fast single-config check (`x86-64-v3`, `lto=off`)
  built — including the driver's own `lint-driver` and `test-driver` checks — in a disposable workspace against the checkout's `std` with the pinned Linux seed on path-filtered `push` to `dev` (see the workflow for the full filter), path-filtered `pull_request`
  (`tools/ctgrind/**`, `std/crypto/**`, `std/bits.blood`, `std/bytes.blood`, `std/hash.blood`, `std/mem.blood`, `std/mem/zeroable.blood`, `std/cli/**`, `pkg/verify/**`, `pkg/tls/**`, the workflow file, and `.github/release/{seed.json,seed.sh,lib.sh}`), and
  `workflow_dispatch` (selectable `blood_cpu` and `blood_lto`).
- **`.github/workflows/compiler-release.yml`** — release-only `crypto-ctgrind` 2×3 matrix
  (`cpu: [x86-64-v3, generic]` × `lto: [off, thin, full]`) running against the **newly built shipping
  Linux compiler archive** (verified against `needs.build.outputs.{manifest_digest,archive_sha256}`
  and `SHA256SUMS.txt` before unpacking, with `contents: read` and no secrets, environment, or
  caches). Gates both `release` and `publish`.

## Runtime Flags

Every Valgrind invocation runs with `--command-line-only=yes` (and stripped `VALGRIND_OPTS`),
`BLOOD_RT_NOCACHE=1` (routes allocations straight to `malloc`/`free` so Memcheck observes every
allocation and free directly), and `BLOOD_RT_SCRUB=1` (scrubs freed blocks and arenas with `0xDD`;
independent of `BLOOD_RT_NOCACHE` in `std/rt/buf.blood` (`sanitize_word_in`, `buf_free_sanitized`, `block_release`), `std/rt/slab.blood`, and `std/rt/arena.blood`, verified with zero false
positives and both negative controls intact).

## Fail-Closed `objdump -d` `div`/`idiv` and AArch64 `udiv`/`sdiv` Gates

The driver scans every `std.crypto`, `std.Redacted`, `tls`, and `ctgrind_harness` symbol in the
release binary (failing closed if `std.crypto`, `tls`, or `ctgrind_harness` has zero symbols or
zero decoded instructions, or if any line fails strict `--no-show-raw-insn` grammar, catching
stripped binaries, mangling drift, raw opcode bytes/words, or truncated output; `std.Redacted` is
scanned without satisfying the `std.crypto` count). Zero `div`/`idiv` instructions are allowlisted
on x86-64: every signed `idiv*` and unsigned `div*` instruction in any scanned scope is immediately
a violation. Floating-point division (`divsd`/`vdivpd`) is not integer division and is ignored.

With `--arm64-div` (enabled in `.github/workflows/crypto-ctgrind.yml`) or `--arm64-div-only`,
the driver also emits `aarch64-unknown-linux-gnu` release LLVM IR shards via `blood build
--release --symbols --target aarch64-unknown-linux-gnu --emit-ir`, validates `MANIFEST.txt`
(target, `--target=` flag, LTO off, shard names), compiles each shard with `clang -c` using the
manifest's compiler flags (no ARM64 sysroot or linker required), disassembles every `.o` with
`llvm-objdump -d --no-show-raw-insn` (falling back to `aarch64-linux-gnu-objdump`), verifies an
`aarch64`/`arm64` `file format` header for every object file, and fails closed on any `udiv` or
`sdiv` instruction in the same four scopes (ignoring floating-point `fdiv`).

## Tracked Pre-Existing CT Findings & Scope Boundaries

- **`BLOOD_CPU=generic` (SSE2-only):** The `SimdIsa.Generic` `emit_lane_swizzle`
  stack-spill/indexed-load issue was fixed on `main`, so all 13 fail-closed suites at the time
  passed on `--cpu generic` with the updated shipping compiler (`lto=off` and `lto=full`, included
  in `v0.0.9+`); the fail-closed set was later expanded to 33 suites.
  `crypto-ctgrind.yml` runs fast `x86-64-v3` / `lto=off` by default (with `workflow_dispatch`
  selectable CPU/LTO), while `compiler-release.yml` gates both `x86-64-v3` and `generic` against
  the newly built compiler.
- **Single-bit declassification & pre-existing `pkg/tls` findings:** `aes_gcm_open`,
  `chacha20_poly1305_open`, and `x25519_shared`/`x25519_shared_into` intentionally branch once on
  `ct_eq` (tag validity) or `ct_is_zero_u64` (low-order point). Without production declassification
  hooks, `--all` poisons `*_seal` and `x25519`/`x25519_public` and verifies `open`/`x25519_shared`
  round-trips with an unpoisoned key copy. The 4 suites below run poisoned secrets under
  `--include-known-leaks` (never suppressed or silently skipped; each prints `::warning::` and its
  exact Valgrind summary into `summary.md`, and flags `RESOLVED` if its error count reaches `0` so
  it can be promoted into `--all`):

| Suite | Cap (errors / contexts) | Allowed canonical symbol(s) & file(s) | Root cause & promotion trigger |
|---|---|---|---|
| `tls-ec-mul` | 3 / 3 | `ecdsa.blood` (`ec_scalar_accepted` inlined into `p256.blood` `ec_p256_mul` / `ec_p256_mul_gen` or `ecdsa.blood` `ec_p384_mul`) | `ec_scalar_accepted` (`requires valid` for `1 <= d < n`). Zero errors in `ec_point_mul`, `ec_mod_inv_scratch`, or `pkg/tls/mont.blood`. Promote once a declassification hook or unchecked internal entrypoint is added. |
| `tls-ecdsa-sign` | 16 / 16 | `ecdsa.blood` (`ec_scalar_accepted`); `sign.blood` (`SignNonce.next_into`, `SignNonce.next48_into`, `ecdsa_*_sign_inner`, `sign_der_integer`) | Scalar/nonce range checks, RFC 6979 `r == 0 \|\| s == 0` retry branch, and `sign_der_integer` on public signature `(r, s)`. Zero errors in RFC 6979 HMAC, scalar ladder, or modular inversion. Promote once those checks and public `(r, s)` are declassified. |
| `tls-rsa-pss` | 56 / 46 | `rsa_sign.blood` (`rsa_private_validate` incl. inlined `rsa_ct_is_zero`, `rsa_pss_sign_secret`, `rsa_crt_sign` via `rsa_pss_sign_secret`); `mont.blood` (canonical `mont_n0inv` via `rsa_private_validate`); `rsa.blood` (`rsa_below` / 2-context inline cap via `rsa_pss_sign_secret`; `rsa_bits` un-listed) | **Load-time:** `rsa_private_validate` checks and `mont_n0inv` `requires`. **Sign-time:** cached Montgomery inverse check and Bellcore CRT fault check. `rsa_ct_probable_prime` was made constant-time (removed from baseline; zero errors allowed alongside `rsa_ct_exp_mod`, `rsa_ct_mod_bits`, and CRT blinding). Each site carries its own per-rule context cap. |
| `tls-record-open` | 1590 / 81 | `record.blood` (`HalfConn.open`); `aes_gcm.blood` (`gcm_open_precomputed`, `gcm_open_hw` via `AeadKey.open`); `chacha20_poly1305.blood` (`chacha20_poly1305_open` via `AeadKey.open`); `types.blood` (`RecordKind.from_code` via `HalfConn.open`); `bytes.blood` (`Bytes.byte` / `Bytes.truncate_zeroize` / `memset` gated by `HalfConn.open` or `copy_open_output` caller); `tls.blood` (`copy_open_output`) | Expected single-bit AEAD tag checks and post-auth padding-index decode/truncation plus post-audit `copy_open_output` reads, across all three TLS 1.3 suites (`Aes128GcmSha256`, `Aes256GcmSha384`, `ChaCha20Poly1305Sha256`; each opens a tampered then a valid record with a poisoned traffic secret, plus a 1,420 B stitched ChaCha20-Poly1305 record). Each successful open adds its own post-auth context set; at `lto=full` the AES tag check and `copy_open_output` split into more contexts per call site and inlined post-auth `RecordKind.from_code` branches (`types.blood`) fold 1-for-1 into `HalfConn.open` (`record.blood`, anchored dynamically to the 4 post-auth lines in `HalfConn.open` and the 4 valid-tag call lines in `audit_tls_record_open` with per-site `(r0 <= 1 && r3 <= 2) || (r0 <= 3 && r3 == 0)` and combined `rules #0+#3 <= 12`), while at `lto=off` (in-process libLLVM; plain `--release` defaulted to `-O1` when these caps were recorded, before the plain `--release` default was raised to `-O3`) post-auth `RecordKind.from_code` emits a jump-table `Use of uninitialised value of size 8` (1 per suite) and `Bytes.truncate_zeroize` keeps its length guard and zeroize branch distinct (2 per suite), so caps are the per-rule maxima across the release `cpu` × `lto` matrix. `rec_last_nonzero` was made constant-time (removed from baseline). Each site carries its own per-rule context cap. |

- **`KNOWN_ISSUE` never fails CI on its own.** The driver prints `::warning::` for `.Known` and only a
  `.Failed` result (crash, assertion, missing marker, new frame or error kind, suppressions, or a
  count above a suite or per-rule cap) clears the overall status. Promoting poisoned `open`,
  ECDSA/RSA-PSS signing, and EC scalar multiplication into the fail-closed `--all` set needs
  ctgrind-only declassification hooks in `std/crypto/` and `pkg/tls/` first (tag-verify bit,
  post-auth padding index, scalar range checks, public signature serialization). That is a separate
  change; until then the caps above are pinned to the measured per-rule maxima across the release
  `cpu` × `lto` matrix (`x86-64-v3`/`generic` × `off`/`thin`/`full`) so any new leak site fails the run.
