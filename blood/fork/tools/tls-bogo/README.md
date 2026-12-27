# tls-bogo

> [!WARNING]
> **This is a test harness for `pkg/tls`, which is early pre-alpha and not yet independently audited. Do not use `pkg/tls` in production.** Passing conformance vectors does not constitute a security audit.

`-shim-path` harness running BoringSSL's [BoGo](https://boringssl.googlesource.com/boringssl/+/refs/heads/main/ssl/test/PORTING.md) TLS 1.3 suite against `pkg/tls` (client and server), outside the root bootstrap workspace; `run.sh` caches the pinned BoringSSL commit privately and exports an isolated copy via `git archive`.

## Files

- `package.blood` — `tls_bogo` package (depends on `tls`; POSIX `connect` FFI for IPv6 loopback).
- `workspace.blood` — opt-in workspace boundary.
- `main.blood` — BoGo shim driving `pkg/tls` sans-I/O.
- `expectations.blood` — peer alerts, handshake checks, runner.
- `tests.blood` — offline unit tests.
- `config.json` — `ShimConfiguration` (`ErrorMap`, `DisabledTests`) plus `XFailTests`.
- `run.sh` — POSIX `sh` runner: disposable build, pinned BoringSSL, strict BoGo, `XFailTests`.

## Run

Prerequisites: `awk`, `blood`, `git`, `go`, `jq`, `tar`.

```sh
tools/tls-bogo/run.sh
```

Filter by pattern or enforce strict `xfail`/`xpass`:

```sh
tools/tls-bogo/run.sh --test 'KeyUpdate-*'
tools/tls-bogo/run.sh --strict-xfail
tools/tls-bogo/run.sh --fail-on-xpass
```

An empty variable, invalid option/value (including `--test ""` or `--skip ""`), or non-executable/directory `BOGO_SHIM_BIN` exits `2`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `BLOOD_BIN` | `blood` | Compiler path (canonicalized if it contains `/`) or command name |
| `BOGO_SHIM_BIN` | unset | Prebuilt shim path (canonicalized; skips `blood build`) |
| `BOGO_CACHE_DIR` | `${XDG_CACHE_HOME:-${HOME}/.cache}/blood-tls-bogo` | Private BoringSSL cache (`umask 077`; non-symlink dir owned by current UID, mode `0700`). Without `HOME`, uses private temp dirs in `WORKDIR` for cache and (when unset) `GOCACHE`/`GOPATH`, cleaned on exit |
| `BOGO_IDLE_TIMEOUT` | `5s` | Positive Go duration (e.g. `5s`, `500ms`) for BoGo `-idle-timeout` |
| `BOGO_NUM_WORKERS` | unset | Positive integer for BoGo `-num-workers` |
| `BOGO_PATCH_RFC5280_SAN` | `1` | `0` or `1`; marks empty-subject leaf `subjectAltName` critical in scratch `certs.go` |
| `BOGO_STRICT_XFAIL` | `0` | `0` or `1`; exit `1` if any `XFailTests` entry fails |
| `BOGO_FAIL_ON_XPASS` | `0` | `0` or `1`; exit `1` if any `XFailTests` entry passes unexpectedly |
| `BOGO_KEEP_WORKDIR` | `0` | `0` or `1`; keep staging workspace, JSON output, and runner log |

`BOGO_PATCH_RFC5280_SAN=1` (default) marks `subjectAltName` critical on empty-subject leaf certs in the exported scratch `certs.go`, so `pkg/tls`'s strict RFC 5280 §4.2.1.6 check accepts BoGo's default leaf certs; set it to `0` for unmodified BoGo.

## Manual build

Stage a disposable workspace with `std`, `pkg/verify`, `pkg/tls`, `tools/tls-bogo`:

```sh
WORK=$(mktemp -d)
trap 'rm -rf -- "$WORK"' EXIT
mkdir -p -- "$WORK/pkg" "$WORK/tools"
cp -RP -- std "$WORK/std"
cp -RP -- pkg/verify "$WORK/pkg/verify"
cp -RP -- pkg/tls "$WORK/pkg/tls"
cp -RP -- tools/tls-bogo "$WORK/tools/tls-bogo"
printf 'Workspace { members: ["std", "pkg/verify", "pkg/tls", "tools/tls-bogo"] }\n' > "$WORK/workspace.blood"

(
  cd -- "$WORK" \
    && BLOOD_STD_STORE=0 blood load --db .db . \
    && BLOOD_STD_STORE=0 blood check --db .db tools/tls-bogo/ \
    && BLOOD_STD_STORE=0 blood lint --db .db --json tools/tls-bogo/main.blood \
    && BLOOD_STD_STORE=0 blood build --db .db --release tls_bogo.main -o tls-bogo
)
```

## `DisabledTests` vs `XFailTests`

- **`DisabledTests`** in `config.json` lists non-goal/out-of-scope suite areas skipped by BoGo.
- **`XFailTests`** in `config.json` lists exact expected TLS 1.3 failures evaluated by `run.sh` (distinct from `DisabledTests` non-goals); see that file for rules and test names.

See `main.blood` and `expectations.blood` for `KeyUpdate` tail retention, record-open behavior, error tokens, exit-`89` flags.
