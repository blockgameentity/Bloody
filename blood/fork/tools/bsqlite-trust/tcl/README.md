# `bsqlite` Pure-SQL Tcl Subset Runner

Portable, zero-`tcl-dev` runner for executing pure-SQL SQLite `.test` files against any `libsqlite3` shared library using stock Tcl 8.6 (`tclsh`).

## Architecture

Instead of compiling against `<tcl.h>`, the runner splits into four small files:

- `sql_bridge.c` — C11 helper (`-std=c11 -O2 -Wall -Wextra -Werror`) that loads a target shared library at runtime via `dlopen(path, RTLD_NOW | RTLD_LOCAL)`, resolves 23 core `sqlite3_*` symbols, tracks multiple named database handles, and serves commands over a binary-safe, length-prefixed stdin/stdout pipe protocol (64 MiB frame cap, 256 MiB output cap, explicit UTF-8 byte lengths so embedded newlines, braces, quotes, spaces, and `NULL` vs `""` never corrupt framing). Embedded NUL bytes in handle IDs, paths, and parameter names are rejected; `sqlite3_errmsg` is captured before `sqlite3_finalize`; `column_text == NULL` is guarded against `SQLITE_NOMEM` and clamped to length 0.
- `tester_compat.tcl` — Tcl 8.6 shim implementing the pure-SQL subset of SQLite's `tester.tcl` (`sqlite3`, `execsql`, `execsql2`, `catchsql`, `do_test`, `do_execsql_test`, `do_catchsql_test`, `do_eqp_test`, `integrity_check`, `ifcapable`, `capable`, `reset_db`, `drop_all_tables`, `forcedelete`, `set_test_counter`, `finish_test`, `$var`/`:var`/`@var` bindings, `/.../` and `~/.../` regex matching, and `nullvalue`).
- `run_tcl.sh` — POSIX `sh` entry point (`set -eu`, `unset CDPATH`, zero `eval`) that compiles `sql_bridge`, runs each `.test` file in a fresh `mktemp -d` working directory, writes per-file logs, and emits a sanitized `summary.json` (`schema_version: 1`, `suite: "bsqlite-tcl"`, no hostnames or absolute paths).
- `selftest.test` — Self-authored pure-SQL suite covering DDL/DML, counters, `NULL` vs `""`, binary-safe framing, multibyte UTF-8, named bindings (including array elements and in-scope array names inside SQL literals/comments), `execsql2`, `db eval` script/array forms, `return`/`break`/`continue` control flow inside `ifcapable` and `db eval`, regex assertions, joins/CTEs/window functions/blob literals/JSON1, transactions/savepoints, triggers, foreign keys, `STRICT`, `UPSERT`, `RETURNING`, multi-handle WAL + `-readonly 1`, `ifcapable`, and explicit skip probes (`db function`, `-create 0`, `-uri 1`, `do_eqp_test`).

## Trust Model & Limits

- **Trusted test input:** `.test` files execute directly as Tcl scripts under `tclsh` (the same model as SQLite's own `testfixture`). Run only trusted `.test` files. Each file runs inside a fresh temporary `mktemp -d` working directory removed on exit (including `HUP`/`INT`/`TERM`).
- **Buffered `db eval` bodies:** `db eval $sql ?arr? $body` buffers all rows returned by `sql_bridge` before invoking `$body`, so re-entrant `db eval` inside `$body` observes already-fetched rows rather than a live streaming cursor.
- **`@var` binding type & Tcl 8.6 Unicode:** `$var`, `:var`, and `@var` all bind as integer, double, or UTF-8 text (`I`/`D`/`T`); `@var` does not force `sqlite3_bind_blob` as in SQLite's `tclsqlite.c`. Standard Tcl 8.6 builds use 16-bit `Tcl_UniChar`, so astral codepoints (above `U+FFFF`) passed through Tcl's UTF-8 encoder become `U+FFFD`.
- **`sqlite3` open flags:** `-readonly`, `-create 1`, `-uri 0`, `-nomutex`, and `-fullmutex` are accepted; `-create 0`, `-uri 1`, and unknown flags raise `skip_api` rather than silently opening with different semantics.
- **No `testfixture` C internals:** C-API/hook/UDF/authorizer/vtab/backup/incrblob methods, `sqlite3_*` test helpers, `faultsim_*` helpers, and `testfixture` C globals (such as `::sqlite_sort_count`) are not exposed. Deprecated `PRAGMA empty_result_callbacks` is not emulated.
- **Static capability map:** `ifcapable` and `capable` evaluate against explicit per-mode tables (`--mode stock` vs `--mode bsqlite`); unknown capability names and malformed expressions evaluate to `0`.

## Usage

```sh
# Run the self-test against bsqlite's libsqlite3 shared library:
sh tools/bsqlite-trust/tcl/run_tcl.sh \
  --lib target/compat-bsqlite/libsqlite3.so.0 \
  --mode bsqlite

# Compare against a reference stock libsqlite3 (writes ref-summary.json too):
sh tools/bsqlite-trust/tcl/run_tcl.sh \
  --lib target/compat-bsqlite/libsqlite3.so.0 \
  --ref-lib /usr/lib/x86_64-linux-gnu/libsqlite3.so.0 \
  --mode bsqlite

# Run upstream SQLite .test files fetched into a scratch directory (never commit them):
mkdir -p target/sqlite-tests
curl -fsSL https://raw.githubusercontent.com/sqlite/sqlite/version-3.54.0/test/null.test \
  -o target/sqlite-tests/null.test
sh tools/bsqlite-trust/tcl/run_tcl.sh \
  --lib target/compat-bsqlite/libsqlite3.so.0 \
  --mode bsqlite \
  --tests-dir target/sqlite-tests \
  --files all \
  --advisory
```

### Flags

| Flag | Description |
| --- | --- |
| `--repo DIR` | Repository root (default: inferred from script path) |
| `--lib PATH` | Target `libsqlite3` shared library (required unless `--dry-run`) |
| `--ref-lib PATH` | Optional reference `libsqlite3` run in `stock` mode (`OUT/ref-summary.json`) |
| `--bridge PATH` | Path to `sql_bridge` binary (default: `REPO/target/bsqlite-tcl/sql_bridge`) |
| `--tests-dir DIR` | Directory containing `.test` files (default: script directory) |
| `--files LIST` | Comma-separated filenames (bare names always resolve under `--tests-dir`; duplicate basenames exit `2`), `selftest`, or `all` (default: `selftest`) |
| `--mode stock\|bsqlite` | Capability profile for `ifcapable` / `capable` (default: `bsqlite`) |
| `--out DIR` | Output directory for logs and `summary.json` (default: `REPO/target/bsqlite-tcl`) |
| `--skip-build` | Skip compiling `sql_bridge` (requires an existing executable `--bridge`) |
| `--relax-errmsg` | Count `{1 ...}` vs `{1 ...}` message wording differences in `err_msg_diff` strictly for results originating from `catchsql` / `do_catchsql_test` (never hides `0` vs `1`, `do_execsql_test` value mismatches, or hand-rolled `catch {execsql ...}` blocks) |
| `--advisory` | Exit `0` even when `totals.fail > 0` |
| `--dry-run` | Print the resolved plan and exit `0` |
| `-h`, `--help` | Print usage text |

Exit codes: `0` on zero failures (or `--advisory`), `1` on test failure, `2` on usage error.

## Result & Skip Buckets

Unsupported features are never counted as passes:

- `pass` — assertion matched expected output (exact string or `/.../` / `~/.../` regex).
- `fail` — wrong value, unexpected error, or uncaught script error. A non-zero exit (or timeout) after a `RESULT ... fail=0` line is promoted to `fail=1` with `status: "error"` (or `"timeout"`).
- `skip_api` — unsupported Tcl handle method, open flag, or `testfixture` helper (`db function`, `sqlite3 -create 0`, `sqlite3_db_config`, `faultsim_*`, etc.).
- `skip_sql` — engine returned `unsupported SQLite feature` (uncaught or via `catchsql` / `do_catchsql_test`, never from matching a regular query value).
- `skip_cap` — `ifcapable` block skipped because the capability is disabled in the selected `--mode`.
- `skip_eqp` — `do_eqp_test` skipped because `EXPLAIN QUERY PLAN` formatting is engine-specific.
- `skip_setup` — missing auxiliary sourced file.
- `err_msg_diff` — only with `--relax-errmsg`: both expected and actual were `catchsql` / `do_catchsql_test` errors (`{1 ...}`), with differing error text.

Files with `rc=0`, `fail=0`, and `pass=0` (including empty or all-skipped files) are recorded with `status: "skipped"` rather than `"pass"`.

## Verified Results

Historical snapshot measured on Linux `x86_64` with Tcl `8.6.14`, comparing stock SQLite `3.45.1` against `bsqlite` `3.54.0` (`bsqlite-compat 3.54.0`) before window-function cases were added to `selftest.test` and `bsqlite-compat` moved to `3.55.0`.

### `selftest.test`

| Target | Mode | Pass | Fail | `skip_api` | `skip_sql` | `skip_cap` | `skip_eqp` | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock SQLite `3.45.1` | `stock` | 30 | 0 | 3 | 0 | 1 | 1 | 35 |
| `bsqlite` `3.54.0` | `bsqlite` | 30 | 0 | 3 | 0 | 1 | 1 | 35 |

`sql_bridge.c` also compiled cleanly under both `clang-23` and `gcc` with `-std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow`, and passed `selftest.test` under `gcc -fsanitize=address,undefined` with `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1` (zero leaks). Targeted negative controls verified `SELECT 1` expecting `2` (exit `1`, `fail=1`), `--relax-errmsg` keeping 3 non-`catchsql` `{1 ...}` mismatches as `fail` while bucketing 2 `catchsql` error-message diffs as `err_msg_diff`, query-value `'unsupported SQLite feature'` staying `fail=1`, `RESULT ... fail=0` followed by `exit 1` promoting to `fail=1` / `status: "error"`, malformed `RESULT` lines failing cleanly without aborting `set -eu`, empty files reporting `status: "skipped"`, bare `--files` ignoring CWD shadowing, duplicate basenames exiting `2`, and embedded NUL handle IDs exiting `1`.

### Upstream SQLite `version-3.54.0` Probe (10 files, not committed)

Skips are listed as `api/sql/cap/eqp` (`skip_setup=0` for all files).

| File | Stock pass | Stock fail | Stock skips | `bsqlite` pass | `bsqlite` fail (strict) | `bsqlite` fail (relaxed) | `bsqlite` skips |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| `between.test` | 12 | 10 | 0/0/0/0 | 11 | 1 | 1 (0 errmsg) | 0/10/0/0 |
| `check.test` | 0 | 0 | 1/0/0/0 | 0 | 0 | 0 (0 errmsg) | 1/0/0/0 |
| `delete.test` | 49 | 0 | 1/0/1/0 | 31 | 15 | 15 (0 errmsg) | 0/4/1/0 |
| `distinct.test` | 86 | 0 | 0/0/0/0 | 30 | 10 | 10 (0 errmsg) | 0/46/0/0 |
| `in.test` | 119 | 4 | 3/0/0/0 | 92 | 8 | 7 (1 errmsg) | 3/23/0/0 |
| `insert.test` | 83 | 0 | 0/0/0/0 | 51 | 16 | 8 (8 errmsg) | 0/7/3/0 |
| `limit.test` | 122 | 0 | 0/0/0/0 | 93 | 21 | 17 (4 errmsg) | 0/8/0/0 |
| `null.test` | 41 | 0 | 0/0/0/0 | 35 | 4 | 2 (2 errmsg) | 0/2/0/0 |
| `select1.test` | 194 | 4 | 0/0/0/0 | 59 | 42 | 40 (2 errmsg) | 0/13/0/0 |
| `update.test` | 139 | 1 | 0/0/0/1 | 57 | 71 | 65 (6 errmsg) | 0/12/0/1 |
| **Total** | **845** | **19** | **5/0/1/1** | **459** | **188** | **165 (23 errmsg)** | **4/125/4/1** |

Notes on the 19 stock SQLite `3.45.1` failures against the `version-3.54.0` files:

- `between.test` (10): all query row values match; the suffix differs (`nosort` vs `sort`) because `::sqlite_sort_count` is a `testfixture` C global not exposed by `sql_bridge`.
- `select1.test` (4): 3 tests (`9.2`, `9.3`, `9.5`) rely on deprecated `PRAGMA empty_result_callbacks=on`; `select1-24.1` tests a `2026-09-03` fix newer than `3.45.1`.
- `update.test` (1): `update-22.0` tests a `2026-04-21` fix newer than `3.45.1`.
- `in.test` (4): `in-13.12-desc`, `in-13.13-desc`, `in-13.14-desc`, and `in-13.14-asc` differ under `3.45.1`.
- `check.test` exits early as `skipped` (`skip_api=1`) because it calls `sqlite3_db_config` at top level.

Under `--relax-errmsg`, `bsqlite`'s 23 `err_msg_diff` items reflect only `catchsql` / `do_catchsql_test` assertions; older upstream files that hand-roll `set v [catch {execsql ...} msg]; lappend v $msg` remain counted under `fail` (not `err_msg_diff` or `skip_sql`).
