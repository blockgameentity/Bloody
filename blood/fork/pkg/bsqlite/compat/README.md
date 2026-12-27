# bsqlite.compat

Pure-C11, ThinLTO-linked `libsqlite3` shared library backed by `pkg/bsqlite`. Exports 194 symbols: 125 implemented (63 Tier 0/introspection + 62 Tier 1) and 69 Tier 2 unsupported no-op stubs (see the Tier 2 list below; UDFs, virtual tables, shared cache, loadable extensions, and `ATTACH` are unsupported). Reports SQLite version `3.55.0` (`3055000`) with `sqlite3_sourceid()` returning `"bsqlite-compat 3.55.0"` (note: `pkg/bsqlite`'s pinned ACID oracle currently runs against SQLite `3.54.0`).

## Build

```sh
mkdir -p build/inc
BLOOD=/path/to/blood
"$BLOOD" build bsqlite.cabi --cdylib --dev -o build/libbsqlite_hdr.so --emit-header build/inc/blood_sqlite.h
BLOOD="$BLOOD" pkg/bsqlite/compat/build.sh --header build/inc/blood_sqlite.h --symlink -o build/libsqlite3.so.0
```

`build.sh` stages `std/` and `pkg/bsqlite/` into a temporary workspace, emits release LLVM IR shards via `blood build bsqlite.cabi --cdylib --release --emit-ir` (plus `blood_sqlite.h` via a separate `--cdylib --dev --emit-header` build when `--header` is not supplied), compiles the shards and `sqlite3_shim.c` with `-flto=thin`, and links the shared library with:

- Linux: `SONAME=libsqlite3.so.0`, `-Wl,-z,nodelete`, `-Wl,--no-undefined`, `-Wl,--version-script=sqlite3.map` (only `sqlite3_*` exported globally).
- macOS: `install_name=@rpath/libsqlite3.0.dylib`, `-compatibility_version 9.0.0`, `-current_version 9.6.0`, `-exported_symbols_list sqlite3.exp`, plus `dlopen(..., RTLD_NOLOAD | RTLD_NODELETE)` in the library constructor.

Pass `--dual` (`DUAL_EXPORT=1`) to also export `bsqlite_*` and the `blood_*` embedding runtime hooks (for side-by-side benchmarking against native `bsqlite_*`). Pass `--ir-dir`, `--header`, `--obj-dir`, or `--db` to reuse existing compiler outputs during iteration.

## Install & `pkg-config`

Pass `--prefix DIR` (or set `PREFIX=DIR`, optionally with `--install`) to stage a self-contained installation prefix without needing a system `sqlite3.h`:

```sh
BLOOD=/path/to/blood pkg/bsqlite/compat/build.sh --prefix /path/to/prefix
```

Installed layout:

- `lib/libsqlite3.so.0` + `lib/libsqlite3.so` symlink (Linux), or `lib/libsqlite3.0.dylib` + `lib/libsqlite3.dylib` symlink (macOS)
- `include/sqlite3.h` (standalone C89/C99/C11/C++ header declaring the exact 194 exported functions plus standard SQLite ABI typedefs and `SQLITE_*` constants)
- `include/bsqlite_ext.h`
- `lib/pkgconfig/sqlite3.pc` rendered from `sqlite3.pc.in` (`Version: 3.55.0`; `Libs.private` is `-lpthread -ldl -lm` on Linux and `-lpthread -lm` on macOS; spaces, `\`, `$`, and `#` in `--prefix` are escaped for `pkg-config` / `pkgconf`)

Example consumers:

```sh
# C99 with pkg-config:
export PKG_CONFIG_PATH=/path/to/prefix/lib/pkgconfig
pkg-config --validate sqlite3
cc -std=c99 app.c $(pkg-config --cflags --libs sqlite3) -Wl,-rpath,/path/to/prefix/lib -o app

# Rust (rusqlite without the bundled feature):
LIBSQLITE3_SYS_USE_PKG_CONFIG=1 \
  PKG_CONFIG_PATH=/path/to/prefix/lib/pkgconfig \
  RUSTFLAGS="-C link-arg=-Wl,-rpath,/path/to/prefix/lib" \
  cargo build

# Python (dynamically linked _sqlite3 on Linux):
LD_PRELOAD=/path/to/prefix/lib/libsqlite3.so.0 python3 app.py
```

## Test & Benchmark

```sh
# Direct-linked ABI suite (uses installed pkg/bsqlite/compat/sqlite3.h):
clang -std=c11 -O2 -Wall -Wextra -Werror -I/path/to/prefix/include pkg/bsqlite/compat/test_abi.c \
  -L/path/to/prefix/lib -Wl,-rpath,/path/to/prefix/lib -lsqlite3 -lpthread -o build/test_abi
./build/test_abi

# dlopen(RTLD_NOW) + dlclose-before-worker-exit check:
clang -std=c11 -O2 -Wall -Wextra -Werror -DBS_TEST_DLOPEN pkg/bsqlite/compat/test_abi.c \
  -lpthread -ldl -o build/test_dlopen
./build/test_dlopen build/libsqlite3.so.0

# Mock trap check (verifies BSQLITE_TRAP (0) -> SQLITE_INTERNAL (2) and latches db->trapped):
clang -std=c11 -O2 -Wall -Wextra -Werror -DBS_TEST_TRAP \
  -Ibuild/inc -Ipkg/bsqlite/compat \
  pkg/bsqlite/compat/sqlite3_shim.c pkg/bsqlite/compat/test_abi.c -lpthread -o build/test_trap
./build/test_trap

# Overhead benchmark against dual-export build:
pkg/bsqlite/compat/build.sh --dual -o build/libsqlite3_dual.so
clang -std=c11 -O2 -Wall -Wextra -Werror -Ibuild/inc -Ipkg/bsqlite/compat \
  pkg/bsqlite/compat/bench_shim.c -Lbuild -Wl,-rpath,build -l:libsqlite3_dual.so -o build/bench_shim
./build/bench_shim
```

## Real-Driver Compatibility

`tools/bsqlite-trust/run_drivers.sh` is a standalone POSIX `sh` runner that performs `nm -u` symbol audits and executes real-driver checks against an installed prefix (or a library via `--lib`), emitting per-driver logs and a sanitized `summary.json`:

```sh
sh tools/bsqlite-trust/run_drivers.sh \
  --prefix /path/to/prefix \
  --blood /path/to/blood \
  --out target/bsqlite-drivers
```

Select a subset with `--drivers c,python,rusqlite` (valid names: `c`, `python`, `python-stdlib`, `rusqlite`, `go-sqlite3`, `bun`, `better-sqlite3`, or `all`). Pass `--skip-build` to skip running `pkg/bsqlite/compat/build.sh` (requires an existing `--prefix` or `--lib`), and `--dry-run` to inspect the plan without running checks.

These are historical results from Linux `x86_64`, measured before the shim's reported version moved from `3.54.0` to `3.55.0`. `libsqlite3.so.0` exported the same `194` symbols:

| Driver | Status | `nm -u` symbols | Notes |
| --- | --- | --- | --- |
| `c` (C99 + `pkg-config`) | pass | 44/44 (0 missing) | 149 checks: version/sourceid, CRUD, `NULL`/`""`/`X''`, named params, nested `SELECT` + interleaved `INSERT`, `decltype`, `readonly`/`busy`, `autocommit`/`txn_state`, `SQLITE_CONSTRAINT_UNIQUE` (2067), `serialize`/`deserialize`, WAL checkpoint, honest `SQLITE_ERROR` on UDF/load_extension, `sqlite3_close_v2` zombie defer-free |
| `python` (3.12 `_sqlite3`) | pass | 88/88 (0 missing) | 25 checks via `LD_PRELOAD`: version + `sqlite3_sourceid()`, CRUD, named params, transactions/savepoints, `executemany`/`executescript`, concurrent interleaved cursors + `INSERT`, `Row` factory, `IntegrityError` (2067), WAL persistence, `serialize`/`deserialize`, honest errors on `create_function`/`backup`/`blobopen`/`enable_load_extension` |
| `rusqlite` (`0.41.1`) | pass | 36/36 (0 missing) | Built via `pkg-config` (not `bundled`); verified version `3.54.0` + `sqlite3_sourceid()`, CRUD, named params, concurrent `Statement::query` + interleaved `INSERT`, rollback, `UNIQUE` (2067), file-backed WAL |
| `go-sqlite3` (`v1.14.55`) | fail | 77/77 (0 missing) | Built and linked cleanly with `-tags libsqlite3` via `pkg-config` and verified `sqlite3_sourceid()`; fails at connection open (`bsqlite: user-defined functions are not supported`) because `SQLiteDriver.Open` unconditionally registers five `userauth` UDFs (`authenticate`, `auth_user_add`, `auth_user_change`, `auth_user_delete`, `auth_enabled`) via `sqlite3_create_function` (even without `-tags sqlite_userauth`) |
| `python-stdlib` | skipped | — | `test.test_sqlite3` not installed on the test host |
| `bun` | skipped | — | `bun` not installed on the test host |
| `better-sqlite3` | skipped | — | `node` not installed on the test host |

## Exported Symbols (194)

**Tier 0 core (55):**

- Lifecycle & config (7): `sqlite3_open`, `sqlite3_open_v2`, `sqlite3_close`, `sqlite3_close_v2`, `sqlite3_initialize`, `sqlite3_shutdown`, `sqlite3_threadsafe`
- Version & memory (9): `sqlite3_libversion`, `sqlite3_libversion_number`, `sqlite3_sourceid`, `sqlite3_malloc`, `sqlite3_malloc64`, `sqlite3_realloc`, `sqlite3_realloc64`, `sqlite3_free`, `sqlite3_msize`
- Prepare & exec (7): `sqlite3_prepare`, `sqlite3_prepare_v2`, `sqlite3_prepare_v3`, `sqlite3_step`, `sqlite3_reset`, `sqlite3_finalize`, `sqlite3_exec`
- Bind (11): `sqlite3_bind_null`, `sqlite3_bind_int`, `sqlite3_bind_int64`, `sqlite3_bind_double`, `sqlite3_bind_text`, `sqlite3_bind_text64`, `sqlite3_bind_blob`, `sqlite3_bind_blob64`, `sqlite3_bind_zeroblob`, `sqlite3_bind_zeroblob64`, `sqlite3_clear_bindings`
- Columns (10): `sqlite3_column_count`, `sqlite3_data_count`, `sqlite3_column_type`, `sqlite3_column_int`, `sqlite3_column_int64`, `sqlite3_column_double`, `sqlite3_column_text`, `sqlite3_column_blob`, `sqlite3_column_bytes`, `sqlite3_column_name`
- Errors & counters (11): `sqlite3_errcode`, `sqlite3_extended_errcode`, `sqlite3_extended_result_codes`, `sqlite3_errmsg`, `sqlite3_errstr`, `sqlite3_changes`, `sqlite3_changes64`, `sqlite3_total_changes`, `sqlite3_total_changes64`, `sqlite3_last_insert_rowid`, `sqlite3_busy_timeout`

**Introspection helpers (8):**

`sqlite3_db_handle`, `sqlite3_next_stmt`, `sqlite3_column_decltype`, `sqlite3_get_autocommit`, `sqlite3_error_offset`, `sqlite3_stmt_readonly`, `sqlite3_stmt_busy`, `sqlite3_sql`

**Tier 1 real/thin-shim functions (62):**

- Params & formatting (5): `sqlite3_bind_parameter_count`, `sqlite3_bind_parameter_index`, `sqlite3_bind_parameter_name`, `sqlite3_bind_text16` (UTF-16 host-endian to UTF-8 with surrogate pairs), `sqlite3_expanded_sql` (with named-parameter reuse and SQL-literal quoting)
- Unprotected values (14): `sqlite3_column_value`, `sqlite3_value_type`, `sqlite3_value_numeric_type`, `sqlite3_value_int`, `sqlite3_value_int64`, `sqlite3_value_double`, `sqlite3_value_text`, `sqlite3_value_blob`, `sqlite3_value_bytes`, `sqlite3_value_bytes16`, `sqlite3_value_nochange`, `sqlite3_value_frombind`, `sqlite3_value_pointer`, `sqlite3_value_subtype`
- Introspection & utilities (11): `sqlite3_txn_state`, `sqlite3_db_filename`, `sqlite3_db_name`, `sqlite3_db_readonly`, `sqlite3_stmt_status`, `sqlite3_stmt_isexplain`, `sqlite3_complete`, `sqlite3_stricmp`, `sqlite3_strnicmp`, `sqlite3_sleep`, `sqlite3_system_errno` (returns `0`; `bsqlite_errinfo` does not expose raw OS `errno`)
- Concurrency, mutexes & clientdata (12): `sqlite3_busy_handler`, `sqlite3_interrupt`, `sqlite3_is_interrupted`, `sqlite3_db_mutex`, `sqlite3_mutex_alloc`, `sqlite3_mutex_free`, `sqlite3_mutex_enter`, `sqlite3_mutex_try`, `sqlite3_mutex_leave`, `sqlite3_get_clientdata`, `sqlite3_set_clientdata`, `sqlite3_set_errmsg`
- WAL, config, metadata & limits (11): `sqlite3_wal_checkpoint`, `sqlite3_wal_checkpoint_v2`, `sqlite3_wal_autocheckpoint`, `sqlite3_db_config`, `sqlite3_config`, `sqlite3_compileoption_used`, `sqlite3_compileoption_get`, `sqlite3_keyword_count`, `sqlite3_keyword_name`, `sqlite3_keyword_check`, `sqlite3_limit`
- Serialize & memory (9): `sqlite3_serialize`, `sqlite3_deserialize`, `sqlite3_memory_used`, `sqlite3_memory_highwater`, `sqlite3_db_release_memory`, `sqlite3_release_memory`, `sqlite3_db_cacheflush`, `sqlite3_file_control` (`SQLITE_NOTFOUND`), `sqlite3_log`

**Tier 2 honest unsupported stubs (69):**

Exported for `RTLD_NOW` compatibility with Python 3.12 `_sqlite3.so` (88/88 symbols), Bun, and `rusqlite`-core; never return fake `SQLITE_OK` for unsupported extensions, UDFs, backups, incremental blobs, virtual tables, or hooks (see `sqlite3.map` / `sqlite3.exp` for the full list).

## Known Limits

- `sqlite3_interrupt` fires at the next `prepare`/`step`/`exec` boundary or `busy_handler` retry iteration; mid-single-step cancellation is not yet wired.
- `PRAGMA busy_timeout = N` executed via SQL sets `bsqlite`'s internal timeout directly without clearing a callback registered via `sqlite3_busy_handler`; call `sqlite3_busy_timeout(db, N)` to replace it.
- `sqlite3_deserialize` copies the image into an independent growable in-memory handle (ignoring `szBuf` growth caps and `SQLITE_DESERIALIZE_RESIZEABLE`) and preserves `foreign_keys`, `trusted_schema`, and `busy_timeout` (not `wal_autocheckpoint` or change counters). `sqlite3_limit` enforces `SQLITE_LIMIT_SQL_LENGTH` and `SQLITE_LIMIT_LENGTH`; the remaining limits are clamped and stored only.
- `PRAGMA trusted_schema` and `SQLITE_DBCONFIG_TRUSTED_SCHEMA` (`1017`) default to `1` (`ON`, matching stock SQLite). Aside from FTS5, every SQL function currently exposed by `pkg/bsqlite` is `INNOCUOUS` (`soundex` is pure ASCII matching upstream `INNOCUOUS`), the only built-in table-valued functions are `json_each` and `json_tree` (both `INNOCUOUS` in upstream SQLite), and UDFs, loadable extensions, and user-defined/loadable table-valued functions are unsupported (alongside general virtual tables). FTS5 `bm25()` is non-`INNOCUOUS` (matching SQLite `flags = 0`): when `trusted_schema` is `OFF`, it is rejected with `SQLITE_ERROR` inside views (including `LIMIT`/`OFFSET` expressions), triggers (across the reachable trigger graph at prepare/DML entry, including `WHEN` guards, skipped steps, and referenced views), and `CHECK` constraints (`CREATE TABLE` when not an `IF NOT EXISTS` no-op, `ALTER TABLE` across all tables in the projected schema, and `INSERT`/`UPDATE` including reachable FK actions); unlike stock SQLite, `pkg/bsqlite` fails closed on `UPDATE` of an unrelated column when a table has `CHECK(... bm25(...) ...)`, on constant-false `0 AND EXISTS (SELECT bm25(...))` subqueries in triggers and views, on `(SELECT bm25(...)) IN ()` in views and triggers, and on warm-cached `INSTEAD OF INSERT` against a `bm25()` view (matching cold stock SQLite), and always disallows `bm25()` in `DEFAULT` expressions (pre-existing on-disk `DEFAULT (bm25(...))` is deferred as unsupported). Matching stock SQLite, `bm25()` is also disallowed in generated columns and partial-index predicates (expression indexes are unsupported). FTS5 `MATCH` is also non-`INNOCUOUS` in upstream SQLite (`flags = 0`) and is gated the same way by `trusted_schema = OFF` inside views and triggers, with `CREATE VIEW` still succeeding while `OFF` and plain FTS5 views without `MATCH` staying allowed (stock SQLite 3.55.0 also leaves `WHERE f = '...'` and `FROM f('...')` allowed; `pkg/bsqlite` does not yet support those two FTS5 query forms, `NOT MATCH`, or `match(a, b)` function syntax). `MATCH` inside `LIMIT`/`OFFSET`, `CHECK`, `DEFAULT`, generated columns, and partial-index predicates is already rejected unconditionally as unsupported (`Error.Unsupported`) (pre-existing on-disk `DEFAULT` expressions with `MATCH` are deferred as unsupported). `SQLITE_DBCONFIG_TRUSTED_SCHEMA` reads and updates the connection flag directly without executing SQL, so it succeeds while another statement is actively stepped on the same connection, preserves prior error diagnostics and change counters on success, and expires prepared statements only when the boolean value changes.

- `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` only replaces dynamically linked `libsqlite3` consumers, not statically linked builds.
- UTF-8 only (`sqlite3_bind_text64` rejects non-UTF-8 encodings with `SQLITE_ERROR`).
- Shared cache (`SQLITE_OPEN_SHAREDCACHE` / `cache=shared`), custom VFS names (other than `""` and `"unix"`), UDFs, loadable extensions, virtual tables, and `ATTACH` are not supported.
- `sqlite3_open` and `sqlite3_open_v2` enable `BSQLITE_OPEN_REAL_CLOCK` by default; `bsqlite_open` ABI v1 remains deterministic.
- `sqlite3_system_errno` always returns `0` (per SQLite's contract when no OS error code is available) because `bsqlite_errinfo` does not expose an underlying OS `errno`.
- `dlclose` does not unmap the library (`-Wl,-z,nodelete` / `RTLD_NODELETE`) so Blood's per-thread arena destructor stays mapped until process exit.
