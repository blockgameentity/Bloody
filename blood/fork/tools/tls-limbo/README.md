# tls-limbo

> [!WARNING]
> **This is a test harness for `pkg/tls`, which is early pre-alpha and not yet independently audited. Do not use `pkg/tls` in production.** Passing test vectors does not constitute a security audit.

Standalone pure-Blood verifier running pinned [C2SP/x509-limbo](https://github.com/C2SP/x509-limbo)
`limbo.json` testcases against `pkg/tls` (`tls.verify_server_chain`, `tls.TrustStore.from_pem`,
and `tls.ServerName.parse`).

It sits outside the root bootstrap workspace (`Workspace { members: ["."] }`).

## Pinned vectors

The 40 MB `limbo.json` file is not vendored in git. Both `main.blood` and `run.sh` pin the exact
commit and SHA-256 digest (and `run.sh` verifies that both files agree before running):

- **Commit:** `5a527272010712a5f27ba70eaacb3cc3e72f30cd`
- **URL:** https://raw.githubusercontent.com/C2SP/x509-limbo/5a527272010712a5f27ba70eaacb3cc3e72f30cd/limbo.json
- **SHA-256:** `5251fb2c621b3d3e46fb2ed618ee4a93097751479eb2d234306d487d99fac540`
- **Testcases:** `9810` (`version: 1`)

`run.sh` caches downloads under `${XDG_CACHE_HOME:-${HOME}/.cache}/tls-limbo` when `HOME` is set
(or inside a private temporary directory removed on exit when `HOME` is unset), downloads via
`mktemp`, copies the input into a private `0700` work directory, verifies its SHA-256 there
(checking the checksum tool's exit status before extracting the digest), and passes that private
copy to `tls-limbo`. `main.blood` also verifies the SHA-256 digest over the single raw byte buffer
before parsing JSON with `std.json.Cursor`. Testcases that omit `validation_time` are evaluated at
the fixed deterministic timestamp `2024-01-01T00:00:00Z` (`DEFAULT_VALIDATION_NS`) so results never
drift with wall-clock time.

## Quick run

```sh
tools/tls-limbo/run.sh
```

Reuse a cached download or prebuilt compiler binary:

```sh
tools/tls-limbo/run.sh --limbo /path/to/limbo.json --blood /path/to/blood
tools/tls-limbo/run.sh -- --dump-failures
tools/tls-limbo/run.sh --filter webpki::
```

## Manual build, check, lint, and offline unit tests

Stage a disposable workspace with `std`, `pkg/verify`, `pkg/tls`, and `tools/tls-limbo`:

```sh
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pkg" "$WORK/tools"
cp -R std "$WORK/std"
cp -R pkg/verify "$WORK/pkg/verify"
cp -R pkg/tls "$WORK/pkg/tls"
cp -R tools/tls-limbo "$WORK/tools/tls-limbo"
printf 'Workspace { members: ["std", "pkg/verify", "pkg/tls", "tools/tls-limbo"] }\n' > "$WORK/workspace.blood"

(
  cd "$WORK"
  export BLOOD_STD_STORE=0
  blood load  --db .db .
  blood check --db .db --all-errors tools/tls-limbo/
  blood lint  --db .db tools/tls-limbo/
  blood test  --db .db tools/tls-limbo/
  blood build --db .db tls_limbo.main -o tls-limbo
)
```

## Strict schema, `TrustStore`, and `skips.tsv` vs `xfail.tsv`

The parser rejects unknown or duplicate JSON keys in the root object, every testcase object, and
`expected_peer_name`, requires `id`, `validation_kind`, `expected_result`, `peer_certificate`,
`trusted_certs`, and `untrusted_intermediates`, requires non-empty `kind` and `value` on
`expected_peer_name`, and rejects unrecognized `features` tags (anything outside the 7 evaluated
v1 tags and `feature` rules in `skips.tsv`). Full testcase schema and `expected_result` checks run
even when `--filter` is supplied.

Empty `trusted_certs` passes `tls.TrustStore.new()`. Any `tls.Error` returned by
`tls.TrustStore.from_pem` is matched explicitly (no wildcard catch) and reported as an unsupported
harness error (`unexpected_fail`, exit `1`) so a malformed trust-store load can never silently
satisfy an `expected_result == "FAILURE"` testcase.

Non-goals and real `pkg/tls` discrepancies are strictly separated:

- **`skips.tsv`** (`kind`, `value`, `reason`, tab-separated) lists only explicit architectural
  non-goals or vectors that directly conflict with the WebPKI profile in the same suite (48
  testcases across 9 rules): client certificate auth (`validation_kind=CLIENT`), CRL/OCSP
  revocation (`has-crl`), ML-DSA (`has-mldsa`), `PolicyConstraints` (`has-policy-constraints`),
  per-call `max-chain-depth` (`verify_server_chain` enforces a fixed `X509_MAX_DEPTH` of 8 total
  certs below the anchor including the leaf, whereas `x509-limbo` counts non-self-issued
  intermediates only), `pathological::intermediate-cycle-distinct-cas-max-depth` (sets
  `max_chain_depth=255` without the `max-chain-depth` feature), nameless server verification
  (`field:missing-peer-name`), `rfc5280-incompatible-with-webpki`, and `rfc5280::ca-as-leaf`
  (which conflicts with `webpki::ca-as-leaf`).
- **`xfail.tsv`** (`direction`, `id`, `reason`, tab-separated) lists real `pkg/tls` discrepancies
  against `x509-limbo`, split explicitly by direction: `false_accept` (expected `FAILURE`,
  `pkg/tls` accepted — 21 entries) and `false_reject` (expected `SUCCESS`, `pkg/tls` rejected —
  1 entry).

A testcase listed in both files fails the run. Constraints that `verify_server_chain` cannot
express (non-empty `signature_algorithms`, non-empty `expected_peer_names`, EKUs other than
`serverAuth`, key usages other than `digitalSignature`, any `max_chain_depth` because
`verify_server_chain` counts the leaf and self-issued intermediates toward its fixed cap of 8, or
non-`DNS`/`IP` peer names) fail closed rather than being ignored.

## Baseline counts and exit codes

At pin `5a5272720107`:

- `total=9810`, `skipped_nongoal=48`, `run=9762`, `passed=9740`
- `xfail_false_accept=21`, `xfail_false_reject=1`, `unexpected_fail=0`

Exit codes:

- `0`: at least one testcase ran, with zero unexpected failures, zero stale `xfail.tsv` entries,
  zero stale `skips.tsv` rules, and zero schema/digest errors.
- `1`: zero testcases ran (for example a zero-match `--filter`, empty suite, or all-skipped run),
  any unexpected false-accept or false-reject, `xfail.tsv` direction mismatch, stale
  `xfail.tsv` entry (starts passing or disappears), stale `skips.tsv` rule (matches 0 testcases),
  digest mismatch, or schema/unsupported-constraint error.
- `2`: invalid CLI arguments or malformed `skips.tsv` / `xfail.tsv`.
- `129` / `130` / `143` (from `run.sh`): terminated by `HUP` / `INT` / `TERM` after cleaning up
  the temporary work directory and any in-flight download.
