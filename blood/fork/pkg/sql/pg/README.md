# sql.pg

> [!WARNING]
> **Blood's cryptography and TLS are early pre-alpha and unaudited. Do not use them in
> production.** APIs will change.
>
> SCRAM-SHA-256 authentication uses `std.crypto` even without TLS. `sql.pg` inherits that
> behavior via `pkg/pg`, and optional TLS 1.3 via `pkg/tls/io` and [Blood's TLS 1.3
> implementation](../../tls/README.md). See the
> [security policy](../../../.github/SECURITY.md).

PostgreSQL adapter implementing `sql.Db` and a bounded connection pool over `pkg/pg` and `pkg/pool` (`namespace sql.pg`); keeps `pkg/sql` free of network and driver dependencies.

## Layers

Every layer provides both `sql.Db` (reporting `sql.Dialect.Postgres`) and the PostgreSQL peer service `Pg` (`begin_with`, `notify`, `stats`, `last_server_error`, `clear_stmt_caches`):

- `Open(config: PoolConfig)` — bounded pooled layer owning its `Pool` (using system trust roots via `std.sys.TlsRoots` when TLS is negotiated) and closing it on `provide` exit. For a URL, wrap `Pool.open_url(url)?` with `Pooled` or construct `PoolConfig.from_pg(...)` from `pg.Config.from_url(url)` (which fails `pg.Error`).
- `OpenWithRoots(config: PoolConfig, move roots: tls.TrustStore)` — bounded pooled layer with an explicit `tls.TrustStore` (does not require `std.sys.TlsRoots`).
- `Pooled(pool: Pool)` — borrows an externally owned `Pool` without closing it on `provide` exit.
- `PooledWithRoots(pool: Pool)` — borrows an externally owned `Pool` opened via `Pool.open_with_roots` without requiring `std.sys.TlsRoots` and without closing it on `provide` exit; fails with `sql.Error.Usage` if `pool` was not opened with explicit roots.

## Usage

```blood
@derive(sql.Row)
pub struct Item {
    pub id: i64,
    pub name: str,
}

let pool = sql.pg.Pool.open_url("postgres://alice:secret@127.0.0.1:5432/app")?
defer pool.close()
provide { sql.pg.Pooled(pool) } {
    let created = sql.returning_one<Item>(
        "INSERT INTO items(name) VALUES($1) RETURNING id, name",
        [sql.text("alpha")],
    )?
    let found = sql.query_one<Item>(
        "SELECT id, name FROM items WHERE id = ?",
        [sql.int(created.id)],
    )?
    assert found.name == "alpha"
}
```

## Connection Pooling (`Pool`)

- Built directly on `pkg/pool.Pool` (LIFO idle reuse, `max_size`, `min_idle`, `idle_ttl_ns`, `max_lifetime_ns`, and linear `LeaseTicket` accounting) paired with `std.sync.Semaphore` for bounded acquire waits (`acquire_timeout_ms`).
- Connections are opened lazily on first `acquire` (call `Pool.warmup` or `Pool.warmup_with_roots` to pre-open up to `min_idle`). All network dials, probes, and closes execute outside the pool mutex.
- `acquire_timeout_ms = 0` performs an immediate non-blocking acquire and fails with `sql.Error.Busy` when full; non-zero timeouts fail with `sql.Error.Timeout`.
- **Health and discard on release:** a connection is returned to the idle stack only when `!conn.is_closed() && conn.tx_status() is .Idle` and it has not exceeded `max_lifetime_ns`. Closed, `.InTx`, and `.Failed` connections are closed and discarded immediately.
- Reused idle connections undergo a bounded, best-effort non-blocking check before checkout via `pg.Conn.check_idle` (no query round trip; replacing a discarded connection may still dial and authenticate). It records up to 64 async frames across up to 8 reads, capping fresh bytes read and unread buffered bytes separately at `min(65_536, Config.max_pipeline_rx_bytes)` (up to one TLS record over on TLS; at `0`, it performs a single 1-byte non-blocking probe on plain TCP or up to one non-empty application-data record on TLS, retains 0 buffered plaintext bytes in `Conn`'s receive buffer while `tls.io.Stream.read` may still absorb zero-plaintext records and retain a partial ciphertext record internally, returns `true` only on `WouldBlock`, and discards any unread or waiting plaintext byte, including async frames, while marking the connection closed), and leaves in-budget partial async frames buffered. Currently observable closure, unexpected or fatal frames (including partial non-async tags), and excess async traffic evict the connection abortively without sending `Terminate`. Optional `test_on_checkout: true` additionally runs `SELECT 1` to catch half-open connections where no EOF or reset has arrived yet.
- Non-transaction `run` (`TxScope.Auto`), `exec_script`, and `run_batch` calls that leave a connection outside `Idle` (for example running a bare `BEGIN`) discard the connection and fail with `sql.Error.Transaction`.
- Direct `Pool.acquire` / `Pool.acquire_with_roots` exposes a linear `Lease { conn, .. }` for dedicated session-scoped features such as `LISTEN` or `COPY`. Call `conn.unlisten_all()` or `Pool.discard` before releasing a connection that ran `LISTEN`.
- `Pool.close` rolls back (best-effort) and closes all uncommitted active transactions, drains and closes all idle and retired connections, and traps if an external `Lease` is still checked out (matching `pkg/pool.Pool.into_idle`).

## Prepared Statements and PgBouncer

- `sql.pg` reuses `pg.Conn`'s bounded per-connection LRU prepared-statement cache (default `DEFAULT_STMT_CACHE_CAP = 64`, matching `pkg/sql/sqlite`; passing `Lru { cap: 0 }` fails with `sql.Error.Usage`).
- `Db.run` and `Db.run_batch` (for both `TxScope.Auto` and `TxScope.In(tx_id)`, including `Query.*`, `Query.returning_*`, `sql.column`, `sql.each`, `Tx.*`, `sql.InTx`, `Batch.run`, and `Batch.run_in`) key entries by `stmt_id: u64` paired with exact **translated** SQL text and parameter OIDs. Hits require an exact match; collisions execute unnamed without altering or evicting the cached entry. Evictions emit `Close('S', name)` on the wire before reusing the slot. `stmt_id == 0` (including raw-string `sql.query_*` / `sql.exec` / `sql.returning_*`, dynamic-shape queries, and `Query.with_prepare(.Never)`) always runs unnamed.
- **PgBouncer / transaction-pooling proxies:** PostgreSQL named prepared statements are **session-scoped**, not transaction-scoped, and survive `COMMIT` / `ROLLBACK`. Behind PgBouncer in `transaction` or `statement` pool mode (without proxy-level protocol prepared-statement support), a client may move to a different backend between transactions, causing `26000` (`invalid_sql_statement_name`) or `42P05` (`duplicate_prepared_statement`). Because static-shape `sql.Query` statements (including inside transactions and `InTx`), `Batch.run`, `Batch.run_in`, `Query.prepare()`, `Update.{exec, returning_*}`, `patch_one`/`patch_opt`/`Tx.patch_*`, and derived `T.{find, insert, update, delete}` auto-hash by default (and `Update`, `patch_*`, and `T.*` have no per-call `with_prepare(.Never)` override), set `PoolConfig { pg: cfg, stmt_cache: .Off }` (or pass a `pg.Config` with `prepare: .None` or `max_cached_stmts: 0`, which `PoolConfig` preserves fail-closed even without calling `from_pg`) to force unnamed extended queries pool-wide across both `Auto` and `In(tx_id)`. To opt out per query on a static-shape `sql.Query`, use `Query.with_prepare(.Never)` (which emits `stmt_id = 0`). Call `Pg.clear_stmt_caches()` to schedule deferred `Close` invalidation across pooled connections after DDL.

## Transactions and Batching

- Multiple concurrent transactions run in parallel on separate pooled connections (up to `max_size`). Transaction IDs are runtime-unique non-zero `u64` values (`std.sync.next_unique_id`), so an ID from one `Pool` cannot alias a transaction on another.
- `TxMode.Deferred` runs `BEGIN`; `TxMode.Immediate` runs `BEGIN ISOLATION LEVEL READ COMMITTED` (PostgreSQL has no eager write-lock `BEGIN IMMEDIATE`); `TxMode.Exclusive` runs `BEGIN ISOLATION LEVEL SERIALIZABLE`; `TxMode.ReadOnly` runs `BEGIN ISOLATION LEVEL READ COMMITTED READ ONLY`. Use `Pg.begin_with` for explicit `pg.TxOptions`.
- Nested transactions use `provide { sql.InTx(tx.id()) }` (savepoints). When a statement inside a transaction fails and PostgreSQL reports `TxStatus.Failed`, the transaction remains registered so `ROLLBACK TO SAVEPOINT` or `Db.rollback` can recover the connection back to `Idle`. `Db.commit` rejects `TxStatus.Failed` and non-`"COMMIT"` command tags with `sql.Error.Transaction`.
- A `tx_id` with an operation in flight (including `COMMIT` or `ROLLBACK`) rejects concurrent calls with `sql.Error.Busy`; once retired, calls fail with `sql.Error.Transaction`.
- If a `TxScope.In` call ends the transaction directly (returning `TxStatus.Idle`) or closes the connection, the `tx_id` is retired immediately so later calls fail with `sql.Error.Transaction` instead of autocommitting.
- `Db.run_batch` (both `Auto` and `In(tx_id)`, including `Batch.run_in` and inside `sql.InTx`) submits all operations in a single `pg.Conn.run_pipeline` round-trip behind one `Sync` and returns the first failure. Outside an explicit `BEGIN`, PostgreSQL runs a pipeline inside an implicit transaction block, so a mid-batch failure rolls back earlier operations in the same batch.

## Placeholders, Values, and Errors

- **Placeholders:** The adapter rewrites unquoted `?` (and numbered `?1`, `?2`, ...) into `$1`, `$2`, ... outside `'...'`, `E'...'`, `"..."`, `$tag$...$tag$`, `--`, and nested `/* ... */` spans. SQL with zero parameters, no `?`, or any existing unquoted positional `$N` placeholder is passed verbatim so builders (`Query`, `Update`) and PostgreSQL JSONB `?` / `?|` / `?&` operators stay untouched.
- **Parameter count:** `pkg/pg` caps bound parameters at `32_767` (signed 16-bit wire count, matching `sql.Dialect.Postgres.caps().max_bind_params`). Passing more than `32_767` parameters fails with `sql.Error.Usage`; use `sql.insert_many_chunked` or `sql.load_many_chunked` with at most `32_767` binds per chunk until `pkg/pg` widens to `u16`.
- **Values:** `Val.Text` binds with `pg.UNSPECIFIED` OID (so PostgreSQL infers `text`, `uuid`, `jsonb`, `numeric`, `timestamptz`, `date`, and enums). `Val.Bytes` binds as hex `bytea` (`pg.BYTEA`). `Val.Ext` is forwarded when `dialect == .Postgres` and rejected with `sql.Error.Usage` otherwise. On decode, text-format `BOOL` -> `Bool`, `INT2`/`INT4`/`INT8`/`OID` -> `Int`, `FLOAT4`/`FLOAT8` -> `Real`, `BYTEA` -> `Bytes`, and all other OIDs -> UTF-8-validated `Text` (binary non-`BYTEA` -> `Val.Ext`).
- **Errors & SQLSTATE:** PostgreSQL errors and SQLSTATEs map `23505` -> `UniqueViolation`, `23503` -> `ForeignKeyViolation`, `23502`/`23514`/`23*` -> `Constraint`, `40001`/`40P01`/`55P03`/`53300` -> `Busy`, `57014` -> `Timeout`, `42601` -> `Syntax { at }` (0-based), `08*`/`28*`/`57P01`–`57P03` -> `Connection`, `25*`/`40*` -> `Transaction`, `22*` -> `Decode`, and `42*`/`0A*` -> `Usage`. Because `sql.Error` is a `Copy` enum without a string payload, the pool also retains the most recent `pg.ServerError` (with exact SQLSTATE and diagnostic fields) via `Pg.last_server_error` / `Pool.last_server_error`, shared across callers of the pool (concurrent errors overwrite the stored snapshot). A failed rollback (`Db.rollback`) while the transaction is already in `TxStatus.Failed` (whether automatic `defer` cleanup or an explicit call) and a failed `sql.Db.run_savepoint` rollback (`SavepointOp.Rollback`, also used by `sql.InTx`'s package-private `in_tx_savepoint` hook) while in `TxStatus.Failed` do not overwrite the stored snapshot (preserving the primary server error). Raw `Db.run` SQL (including `ROLLBACK TO SAVEPOINT sp_1`), `RELEASE SAVEPOINT`, `SAVEPOINT`, and failed `Db.rollback` or savepoint rollbacks from an active (non-failed) transaction still update the stored snapshot.
