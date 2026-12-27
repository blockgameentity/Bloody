# sql.sqlite

SQLite adapter implementing `sql.Db` over `pkg/bsqlite` (`namespace sql.sqlite`). The package holds no FFI bindings of its own and keeps `pkg/sql` free of storage dependencies.

## Layers

- `Open(path: str, options: OpenOptions)` — file-backed database with `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, and `PRAGMA foreign_keys = ON`. Pass trailing labeled arguments (`readers: 4`, `busy_ms: 2_000`, `stmt_cache: .Off`, `trusted: true`, `scratch: .Some(dir)`) or `.{}` for defaults (`readers = 0`, `busy_ms = 5000`, `stmt_cache = .Lru { cap: 64 }`, `trusted = false`, `scratch = .None`). `trusted: true` is strictly opt-in for caller-vouched local databases (skips the full-DB B-tree/freelist admission walk and enables trusted-gated secondary-index fast paths; never use on untrusted files). `scratch: .Some(dir)` passes a temporary spill directory directly to `open_writer` / `open_writer_trusted` without creating missing parent directories (`""` selects the DB parent; embedded NUL fails `sql.Error.Usage`). When `readers > 0`, opens read-only WAL reader connections, falling back to the writer outside Linux/macOS, when WAL mode is unavailable, or when the file cannot yet be opened as a reader.
- `Memory` — fresh isolated in-memory writer with `PRAGMA foreign_keys = ON`, `busy_ms = 5000`, and default statement caching (requires `std.sys.Clock`; no `std.sys.Fs` required).
- `MemoryWith(options: MemoryOptions)` — like `Memory` with optional `busy_ms`, `stmt_cache`, and initial `migrations` applied via `sql.migrate` before entering the scope (requires `std.sys.Clock`; no `std.sys.Fs` required).

Every layer provides both `sql.Db` and the SQLite-specific peer service `Sqlite` (`pragma_i64`, `pragma_str`, `pragma_exec`, `last_insert_rowid`, `changes`, `wal_checkpoint`, `wal_checkpoint_mode`), maintains a bounded per-connection LRU prepared-statement cache (configurable via `sql.StmtCache`, default `DEFAULT_STMT_CACHE_CAP = 64`, keyed by `(stmt_id, sql)`, bypassed on `stmt_id == 0` or `StmtCache.Off`; `Lru { cap: 0 }` fails with `sql.Error.Usage`), and drains/closes all cached statements and open connections on `provide` exit (rolling back any uncommitted active transaction best-effort).

## Usage

```blood
@derive(sql.Row)
pub struct Item {
    pub id: i64,
    pub name: str,
}

provide { std.sys.Clock.Live, sql.sqlite.Memory } {
    sql.exec_script("CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT NOT NULL)")?
    let created = sql.returning_one<Item>(
        "INSERT INTO items(name) VALUES(?) RETURNING id, name",
        [sql.text("alpha")],
    )?
    let found = sql.query_one<Item>(
        "SELECT id, name FROM items WHERE id = ?",
        [sql.int(created.id)],
    )?
    assert found.name == "alpha"
}
```

## Transactions and Pooling

- One `Open`, `Memory`, or `MemoryWith` layer can be shared across scoped `fork` tasks within its `provide` scope (when its backing `std.sys.Clock` layer, plus `std.sys.Fs` for `Open`, carries only `Shareable + Portable` state and reaches no unshared externs). Even though `sql.Db` and `Sqlite` are not marked `shareable`, scoped `fork` checks the concrete layer's state instead (detached threads and shareable-service callbacks still require a `shareable service`), and the internal pool stores its shared mutable state in `std.sync.Mutex`, `std.sync.Channel`, and `std.sync.Atomic`. Prefer sharing one `Open` over opening one per task. Operations that acquire the sole writer (`Db.begin`, auto-commit `Exec`/`Returning` and write batches, `exec_script`, `pragma_*`, `wal_checkpoint*`, `last_insert_rowid`/`changes` outside the active transaction's job, and auto-commit reads when no WAL reader is live) serialize on it and wait up to `busy_ms` before failing with `sql.Error.Busy`. When WAL readers are open, `TxScope.Auto` `BatchKind.Query` calls and read-only batches share the reader channel with the same `busy_ms` wait, failing with `sql.Error.Busy` on timeout rather than falling back to the writer (fallback happens only when no reader is open or the reader channel is closed).
- `Db.begin` checks out the sole writer from a mutex-guarded FIFO writer slot with direct reservation handoff (pairing a `bsqlite.Database` with its `StmtCache`) with a bounded wait (`busy_ms`), preventing barging starvation and failing with `sql.Error.Busy` instead of deadlocking when the writer is held. Cancelling a waiting task's scope ends the parked checkout with `sql.Error.Connection` (or `sql.Error.Transaction` if poisoned) rather than waiting `busy_ms`.
- Transaction IDs are monotonic and non-zero (`1..=u64.MAX`) and never reused; once exhausted, `Db.begin` fails with `sql.Error.Transaction`.
- Nested transactions inside an active `sql.tx` or `sql.tx_write` **must** use `provide { sql.InTx(tx.id()) }` (savepoints), not a second `Db.begin` or top-level `sql.exec`.
- `Sqlite.last_insert_rowid()` and `Sqlite.changes()` read from the active transaction's writer connection when called from the job that opened it, and acquire the writer connection otherwise (respecting `busy_ms`). On legacy 256-byte TLS hosts where `std.tasks.job_id()` returns `0`, in-transaction calls fall back to writer checkout and fail with `sql.Error.Busy`.
- `TxMode.Deferred` and `TxMode.ReadOnly` run `BEGIN DEFERRED`; `TxMode.Immediate` runs `BEGIN IMMEDIATE`; `TxMode.Exclusive` runs `BEGIN EXCLUSIVE`.
- `Db.begin_with_foreign_keys` probes `PRAGMA foreign_keys`, toggles it when it differs, and runs `BEGIN IMMEDIATE` under one writer lease, restoring the prior mode before releasing the writer on every exit path (replacing a file-backed writer configured to the prior mode, or poisoning the pool, on poison or restore failure; see `sql.Db.begin_with_foreign_keys`).
- On `Open` with `readers > 0`, `TxScope.Auto` `BatchKind.Query` calls (and read-only batches) read from the reader pool when available; use `Exec`, `Returning`, or `sql.tx` (`TxScope.In`) for writes and read-your-writes inside a transaction.
- If `Db.commit` fails while the SQLite transaction remains open, the transaction stays registered so the caller's `Db.rollback` can clean it up. If a `TxScope.In` call ends the SQLite transaction (e.g. `INSERT OR ROLLBACK` or explicit `COMMIT`/`ROLLBACK`), the `tx_id` is retired immediately and the writer is returned so later calls fail with `sql.Error.Transaction` instead of autocommitting. When that happens mid-batch inside a single `run_batch`, trailing operations are skipped and the whole call fails with `sql.Error.Transaction` (discarding per-op outputs) even when earlier operations already committed.
- Poisoning is detected directly from `bsqlite.Database.is_poisoned()` (so non-poisoning faults such as `ResourceLimit` keep the connection and in-memory data intact). A poisoned file-backed connection (writer or reader) is closed and replaced with a fresh handle, retrying transient `Busy` up to a fresh `busy_ms` budget (`0` and Wasm make a single attempt without timed retries); if replacement fails (or on an in-memory database), the pool fails closed with `sql.Error.Transaction` (or drops the reader slot).
- Only writers configure `journal_mode`, `synchronous`, and `foreign_keys`; read-only WAL readers only apply `busy_ms` (clamped to `0..2^31-1` ms for SQLite, saturated in nanoseconds for pool checkout). `Open` shares one `busy_ms` wait budget across opening and configuring the writer and any initial WAL readers when contending with `Busy` (`0` and Wasm make a single attempt without timed retries), and leaves `busy_ms` applied on the returned connections. Cancellation is cooperative via `busy_ms` rather than preempting an in-flight statement.
- Non-transaction `run` (`TxScope.Auto`), `run_batch`, and `exec_script` calls that leave an uncommitted transaction open are rolled back before returning the connection and fail with `sql.Error.Transaction`.

## Conversions and Errors

- `BatchKind.Query` and `BatchKind.Returning` (both `Auto` and `In`) step `bsqlite.Statement` directly into `sql.Rows` without an intermediate `bsqlite.RowSet`, cancelling any pending draining `RETURNING` write boundary via `Statement.cancel` on failure (such as a mid-drain UTF-8 `Decode` error).
- `sql.Val.Bool` binds as `1` / `0` (`INTEGER`); SQLite `TEXT` is validated as UTF-8 on read (failing `sql.Error.Decode` on invalid UTF-8).
- Passing more than `32_766` bound parameters (matching `sql.Dialect.Sqlite.caps().max_bind_params`) fails with `sql.Error.Usage` in both uncached and cached statement execution.
- `bsqlite.Error.NotFound` (missing tables, columns, and other schema objects) maps to `sql.Error.Usage`, matching `sql.pg`; `sql.Error.NotFound` is reserved for zero-row results.
- `Db.dialect()` returns `sql.Dialect.Sqlite`.
- **Clock:** `Open`, `Memory`, and `MemoryWith` require `std.sys.Clock` (auto-wired to `std.sys.Clock.Live` in eligible `main` entry points; provide `std.sys.Clock` explicitly in `test` blocks and non-`main` code, or declare `needs { std.sys.Clock }`) and stamp each connection's UTC wall clock from `std.sys.Clock.wall()` before each `run` statement, each operation in `run_batch`, `exec_script` (once on entry), `commit`, and writer pragma query. Provide `std.sys.Clock.Fixed` or `std.sys.Clock.Test` in tests for deterministic timestamps. `'localtime'` and `'utc'` modifiers remain at UTC offset 0 (matching `bsqlite`'s real-clock mode).
