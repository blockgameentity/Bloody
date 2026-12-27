# pkg/sql

## Reference notes

Pure SQL database interface (`namespace sql`) shared by backend adapters (SQLite, PostgreSQL). Depends only on `std` (`caps: [.Clock]`, used by `SlowLog`); no FFI, `unsafe`, filesystem, or network access.

Check commands: `blood test pkg/sql/`, `blood test pkg/sql/sqlite/`, `blood test pkg/sql/pg/` (one test file or `-k` at a time). The README examples were compiled and run as a `sql.sqlite` test file (`provide { sql.sqlite.Memory }`); keep them in sync with the API.

### Service Seam

`pub service Db`: 11 monomorphic ops: 6 required, 3 public defaults, 2 package-private defaults.

| Group | Operations |
|---|---|
| Metadata / statements | `dialect`, `run(tx: TxScope, kind: BatchKind, s: str, params: [Val], stmt_id: u64) -> BatchOut`, `exec_script` |
| Transactions | `begin`, `commit`, `rollback` |
| Overridable defaults | `run_batch(tx: TxScope, ops: [BatchOp]) -> Vec<BatchOut>` sequentially delegates to `run`; `run_savepoint(tx_id: u64, op: SavepointOp, seq: u64)` rejects `seq == 0` with `Error.Usage` and emits `SAVEPOINT` / `RELEASE SAVEPOINT` / `ROLLBACK TO SAVEPOINT sp_<seq>` via `Db.run(TxScope.In(tx_id), BatchKind.Exec, ..., [], 0u64)` (`sql.pg` overrides for custom rollback-error handling); `begin_with_foreign_keys(mode: ForeignKeysMode) -> (u64, ForeignKeysMode)` defaults to `Error.Usage` (`sql.sqlite` scopes probe/toggle/`BEGIN IMMEDIATE`/restore to one writer lease; `Recorder` and `InTx` also override it; external `..` layers forward it) |
| Package hooks | `priv fn in_tx_signal(sig: InTxSignal) -> Option<u64>` defaults `Option.None`; `priv fn in_tx_savepoint(tx_id: u64, op: SavepointOp, seq: u64)` rejects `seq == 0`, else delegates to `Db.run_savepoint`. Callable/overridable/forwardable only inside `pkg/sql`; external layers inherit defaults and cannot forward via `..` or harvest gate token. `ReadOnly`, `QueryBudget`, `SlowLog` forward both verbatim. |

- `stmt_id == 0` = uncached/unnamed; non-zero opts into per-connection prepared-statement cache unless pool uses `StmtCache.Off`. `StmtCache.Lru { cap: 0 }` fails `Error.Usage`. Both `TxScope.Auto` and `TxScope.In(tx_id)` honor `stmt_id`.
- Free generic helpers: `query_as`, `query_one`, `query_opt`, `scalar`, `scalar_opt`, `exec`, `exec_script`, `returning_one`, `returning_opt`, `returning_all`. Raw SQL strings are uncached (`stmt_id = 0`), decoded via `sql.Row` or single-cell `FromVal`. Scalar helpers require one-value records; accept empty `columns` metadata, reject `columns.len() > 1`. `scalar_opt` maps 0 rows and one `NULL` row to `None`.

### Placeholders & Dialects

`Dialect` = `Sqlite`, `Postgres`, `Mysql`, `Duckdb`; capabilities via `Dialect.caps() -> DialectCaps`. Hand-written SQL uses `?` (`?1`, `?2` to reuse). SQLite passes through; PostgreSQL rewrites unquoted `?` outside strings/comments to `$1`, `$2`, ..., skipping SQL already using `$1`. Builders (`Query`, `Update`, `patch_one`/`patch_opt`, `Template`, `migrate`) emit native placeholders: `?` for SQLite/MySQL, `$1`... for PostgreSQL/DuckDB.

### Values & Errors

`Val` variants: `Null`, `Bool(bool)`, `Int(i64)`, `Real(f64)`, `Text(str)`, `Bytes(Vec<u8>)`, `Ext { dialect, tag, binary, bytes }` (dialect-tagged payloads, e.g. PostgreSQL OID; build with `sql.ext`, inspect with `Val.as_ext`). Raw constructors: `null`, `bool`, `int`, `real`, `text`, `bytes`, `ext`. Pass `Option<T>` directly to `sql"..."`, `sql.bind`, or `ToVal.to_val`. Backends validate UTF-8 at boundary; raw non-UTF-8 text stays on backend-specific APIs. `Val.as_bool`/`FromVal for bool` accept `Bool` and `Int(0)`/`Int(1)`, rejecting all other integers. `FromVal` range-checks `i8`–`i32`, `u8`–`u64`; overflow/mismatch -> `Error.Decode`.

`Error` (`Copy, Eq, Show`): `Connection`, `Busy`, `Timeout`, `UniqueViolation`, `ForeignKeyViolation`, `Constraint`, `Syntax { at }`, `NotFound`, `Decode`, `Transaction`, `MigrationMismatch { version }`, `Usage`, `Internal`.

### `@derive(sql.Row)`

`sql.Row` is strictly pure: `columns() -> Vec<str>`, `from_indexed(r: Record, map: [u32]) -> Self from {} fails { Error }`. Derive on non-linear structs with named fields, or use `@derive(sql.Table)` (also emits `impl sql.Row`).

```blood
@derive(sql.Row)
pub struct Todo {
    pub id: i64, pub title: str, pub note: Option<str>, pub completed: bool,
    @sql.Row(column: "ord") pub order: i64,
}
```

- Field types: `bool`, `i8`–`i64`, `u8`–`u64`, `f32`, `f64`, `str`, `Vec<u8>`, custom `FromVal`, and single-level `Option<T>` thereof. `@sql.Row(column: "...")` renames; name must be non-empty.
- Compile-time reject: non-structs, linear structs, tuple structs, refined fields, unknown attribute keys, duplicate resolved column names, nested `Option<Option<T>>`, unsupported field types.
- `resolve_columns` maps names to indices once per query; skipped on 0-row sets so `query_one` returns `NotFound` and `query_opt` returns `None` even without backend column metadata. Duplicate `requested`, missing requested column, duplicate matching `Rows.columns`, or index > `u32` -> `Error.Decode`. Extra unrequested columns (including duplicates) ignored. `Rows.column_index` returns first match.

### Transactions & `InTx`

`tx` (`TxMode.Deferred`), `tx_write` (`Immediate`), `tx_with` open scoped `linear struct Tx` with `defer` rollback guard (`savepoint` opens nested `sp_N` inside `InTx`). Normal return commits; body or `commit` error triggers `Db.rollback(id)` (rollback failures ignored, primary error preserved).

`Tx` mirrors typed runners: `query_as`, `query_one`, `query_opt`, `scalar`, `scalar_opt`, `exec`, `returning_one`, `returning_opt`, `returning_all`. Accepts `Query`, renders for `Db.dialect()`, checks deferred errors, forwards effective `stmt_id` to `Db.run(TxScope.In(tx.id()), ...)`. Wrap existing `needs { sql.Db }` helpers with `provide { sql.InTx(tx.id()) } { ... }`.

- **Serialization/routing:** `InTx` serializes operations with outer `Db` under a `Mutex`; `run`/`run_batch` use `TxScope.In(tx_id)` preserving `stmt_id` and batching; ignores `TxMode` on `begin`; rejects `exec_script` with `Error.Usage` while healthy.
- **Savepoints:** nested `begin`/`commit`/`rollback` become strictly LIFO savepoints with distinct monotonic handles (never colliding with `tx_id`) and names `sp_1`, `sp_2`, .... Unknown, retired, or out-of-order `commit`/`rollback` handles -> `Error.Transaction`. Nested `InTx` layers allocate `sp_<seq>` from outermost enclosing `InTx` via `Db.in_tx_signal` to avoid `sp_1` collisions without rewriting raw SQL.
- **Raw savepoint guard:** while a managed savepoint is live, `run`/`run_batch` reject raw SQL `SAVEPOINT`, `RELEASE [SAVEPOINT]`, or `ROLLBACK [TRANSACTION [name] | WORK] TO [SAVEPOINT]` targeting that live `sp_<seq>` with `Error.Usage` (no poisoning). Covers quoted identifiers, PostgreSQL/DuckDB `U&"..."` Unicode identifiers (unsupported explicit `UESCAPE` conservatively rejected), comments, and `;`-separated statements under lex.blood dialect rules.
- **Allowed `TxScope`:** `Auto`, `In(tx_id)`, or only the top live savepoint handle; unknown, retired, or non-top live savepoint handle -> `Error.Transaction`, no poisoning.
- **Poisoning:** failed `ROLLBACK TO SAVEPOINT` issues no `RELEASE SAVEPOINT` and does not pop state; `InTx` poisons itself. Failed cleanup `RELEASE` or out-of-order rollback of a live non-top savepoint also poisons. All subsequent fallible `InTx` ops (including `exec_script`) fail `Error.Transaction`; infallible `dialect` remains available.
- **Outer rollback/cascade:** exiting poisoned scope does best-effort `Db.rollback(tx_id)` (ignore failure, preserve primary). Cascades across nested `InTx` savepoints: clean inner savepoint rollback leaves outer healthy; failed one poisons it. Nested `InTx(tx_id)` sharing exact `tx_id` propagates poison to enclosing `InTx` via `Db.in_tx_signal` if teardown `Db.rollback(tx_id)` fails. Direct caller `Db.rollback(tx_id)` rejects `Error.Transaction` without poisoning. `sql.tx*` callers swallowing an inner poison error will fail subsequent `Db.commit` with `Error.Transaction` once teardown rollback succeeds/retires tx; if teardown rollback fails (e.g. `Error.Busy` before rollback lease), error is ignored and next `Db.commit` is not guaranteed to fail—do not swallow poisoning errors. `sql.tx*` `defer` ignores redundant rollback error. Raw `Db.begin`/`Db.rollback` callers must propagate errors, allow `Error.Transaction` on repeated rollback, and must not rely on poisoned `InTx` leaving outer tx open.
- **Inline closures:** `tx`/`tx_write`/`tx_with` expand inline; invoke nested `sql.tx` inside a `needs { sql.Db }` helper, not directly in the enclosing `tx` closure.

### Composable Queries (`Query`, `Stmt`, `QueryBuilder`, `Param`)

`Query` is the single public dialect-neutral SQL value: static literal buffer plus holes sorted by non-decreasing byte offset for `Val` and deferred identifier slots. Placeholder syntax and identifier quotes are deferred to `build(dialect)` (`?` SQLite/MySQL; `$1`, ... PostgreSQL/DuckDB; backticks MySQL, double quotes elsewhere), allowing one `Query` to render for any dialect and splice into `QueryBuilder` without rewriting literals (including `?` inside strings).

- **Tier 1 protocol:** `@interpolator sql.begin(holes, static_bytes) -> QueryBuilder`, `lit(s)` accepts all `n + 1` alternating chunks (including empty `""`), `val(x: T)` reads `x: T where T: Param`, `finish(move b) -> Query`; enables `sql"..."` and `sql"""..."""`.
- **Deferred errors:** construction is infallible. First encoding/validation failure (`u64 > std.i64.MAX`, empty `list`, invalid `ident`) is stored; further appends become no-ops; propagates through nested embedding; returned by `build`, `prepare`, and all execution helpers without calling `Db`.
- **`Param` / `Column`:** `Param` covers all built-in `ToVal` types (`bool`, `i8`–`i64`, `u8`–`u64`, `f32`, `f64`, `str`, `Vec<u8>` as one BLOB, `Val`), `Option<T: ToVal>`, `Col<T>`, and `Query` (splicing). Custom `ToVal`: add one-line `impl sql.Param` delegating to `QueryBuilder.push_to_val` (alongside `push_val`, `push_ident`, `push_query`, `record_error`), or wrap with `sql.bind(x)`. `Column` only for `Query` and `Col<T>` so clause helpers reject bare strings at compile time. Borrowed `view str`: call `.to_owned()` (matching `ToVal`/`sql.text`).
- **Fragments:** `sql.frag(s)` trusted static SQL, fixed literals only; `sql.unsafe_raw(s)` explicit dynamic-shape allowlisted tokens (`"ASC"`/`"DESC"`), never untrusted input; `sql.ident(name)` validated eagerly via `validate_ident`, dialect-quoted at build; `sql.list(xs)` emits `(?, ...)`/`($k, ...)` for `IN`; empty slice records `Error.Usage` (avoids `IN ()`/`NOT IN` inversion), and `Vec<u8>` remains one BLOB parameter; `sql.bind(x)` one `ToVal` hole.
- **Prepared-statement strategy:** `with_prepare(mode)` / `prepare_mode()`:
  - `PrepareMode.Auto` (default): static-shape `Query.*` (including `returning_*`), `Tx.*`, `sql.column`, `sql.each`, `Batch.run`, `Batch.run_in` hash rendered dialect SQL with `std.hash.wyhash` (`0` -> `1`) and pass `stmt_id` to `Db.run`/`Db.run_batch` (preserved in `InTx` and adapter tx scopes). `Update.{exec, returning_*}`, `patch_one`/`patch_opt`/`Tx.patch_*` (static-shape), derived `T.{find, insert, update, delete}` also auto-hash without override. Dynamic-shape helpers skip hashing (`stmt_id = 0`): `sql.ident`, `QueryBuilder.push_ident`, `TemplateBuilder.ident`, `sql.list`, `sql.in_list`, `sql.not_in_list`, `sql.unsafe_raw`. Schema helpers remain static: `T.table()`, `T.cols()`, `T.cols_as(...)`, `Col`, `Col.of(...)`, `TemplateBuilder.col`, `sql.frag`, `sql.bind`.
  - `Always`: hashes dynamic shape too; only for bounded shapes.
  - `Never`: always `stmt_id = 0`, including `Query.prepare()`.
  - Pool-wide: set `stmt_cache: sql.StmtCache.Off` or `.Lru { cap }` (`cap: 0` -> `Error.Usage`) on `sql.sqlite.OpenOptions`, `sql.sqlite.MemoryOptions`, or `sql.pg.PoolConfig` (required on PostgreSQL behind PgBouncer transaction/statement pooling without protocol multiplexing); call `Pg.clear_stmt_caches()` after runtime DDL. Splicing a `Query` does not carry its `PrepareMode` (dynamic shape does propagate); set `with_prepare` on final `Query`.
- **Inspection/runners:** `build(dialect) -> (str, Vec<Val>)` borrows `q`, renders with checked 1-based `u64` placeholder numbering, enforces clause-joiner guards: inserts `"\n"` after trailing line comments before `)`/`sep`; unclosed literals, identifiers, dollar-quotes, or block comments -> `Error.Syntax { at }`. Also `is_ok`, `is_empty`, `param_count`, `prepare() -> Stmt`, `exec`, `query_as<T>`, `query_one<T>`, `query_opt<T>`, `scalar<T>` (single row/cell via `FromVal`; 0 rows -> `NotFound`), `scalar_opt<T>` (`None` on 0 rows or `NULL`, matching `sql.scalar_opt`), `returning_one<T>`, `returning_opt<T>`, `returning_all<T>`. Inside a transaction pass `q` to `tx.*` or run under `provide { sql.InTx(tx.id()) }`.
- **`prepare` / `Stmt`:** `Query.prepare(q) -> Stmt needs { Db } fails { Error }` renders a parameter-free `Query` for `Db.dialect()` into reusable affine `Stmt` (no `close()`; adapters manage per-connection LRU lifetimes). Fails with `q` deferred error or `Error.Usage` when `q.param_count() > 0` before calling `Db.dialect()`; then eager `Error.Syntax { at }` via `q.build(Db.dialect())` if guarded clause-joiner leaves literal/identifier/dollar-quote/block comment unclosed. Hashes rendered SQL unless `PrepareMode.Never` (`stmt_id = 0`). `Stmt` exposes `sql()`, `id()`, and 9 runners (`exec`, `query_as`, `query_one`, `query_opt`, `scalar`, `scalar_opt`, `returning_one`, `returning_opt`, `returning_all`), each taking `params: [Val]`.

### Clause Helpers

Pure `Query` combinators omit empty fragments without bare keywords: `join_queries`, `and_all`, `or_all`, `where_clause`, `where_all`, `where_any`, `set_all`, `opt(val, f)`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `like`, `is_null`, `is_not_null`, `assign`, `in_list` (empty -> `1 = 0`), `not_in_list` (empty -> `1 = 1`), `order(col, Dir, Nulls)`, `asc`, `desc`, `order_by`. Joined fragments carry private delimiter-guard markers: `build`/`prepare` insert `"\n"` after trailing line comments and fail `Error.Syntax { at }` on unclosed quotes/comments; derived `Eq`/`Show` distinguish guarded joins from equivalent raw `frag(...)`.

### Typed Tables (`@derive(sql.Table)`, `Col<T>`)

`@derive(sql.Table)` requires header `@sql.Table(name: "...")` (compile error if omitted, duplicated or on a field) and a primary key (an `id` field or `pk: true`), with optional field attrs `pk`, `column`, `unique`, `sql_type`, `default_expr` (default PK: `id`). Emits: `{T}.Cols`, `T.c()`, `T.pk()`, `T.table()`, `T.cols()`, `T.cols_as(alias)`, `T.table_name()`, `T.pk_column()`, `T.column_defs()`, `T.create_table_sql(dialect)`, single-table CRUD (`T.find`, `T.insert`, `T.update`, `T.delete`, auto-cached via `Db.run`), `impl sql.Table for T`, and `impl sql.Row for T`. `T.cols_as(alias)` (and `sql.internal.table_cols_as`/`Col.of`) stays static-shape; pass fixed literal aliases. `T.patch_one`/`T.patch_opt` are not emitted because `std.meta.Item.Fn` lacks `type_params`; use `sql.patch_one`/`sql.patch_opt` or `Tx.patch_one`/`Tx.patch_opt`.

### Typed Templates (`@derive(sql.Params)`, `Template<P>`)

`tmpl` and `TemplateBuilder<P>` (`lit`, `ident`, `col`, `fragment`, `slot`, `record_error`, `finish`) compile reusable queries keyed by `Slot<P, T>` handles from `@derive(sql.Params)` (emits `{P}.Slots`, `P.slots()`). `Template<P>` exposes `is_ok`, `slot_count`, `bind(p) -> Query`, `build(p, dialect)` (delegates to `bind(p).build(dialect)`), and runners `exec`, `query_as`, `query_one`, `query_opt`, `scalar`.

### Batches (`Batch`, `BatchResults`)

`sql.batch()` / `Batch.with_capacity(cap)` (clamped upfront to 4,096) returns `linear struct Batch` wrapping `Db.run_batch`; queued batch cannot drop silently without `run`, `run_in`, or `discard`.

- Queue heterogeneous `Query`: `exec` (`ExecSlot`), `query_all<T: Row>`/`returning_all<T: Row>` (`RowsSlot<T>`), `query_opt<T: Row>`/`returning_opt<T: Row>` (`OptSlot<T>`), `query_one<T: Row>`/`returning_one<T: Row>` (`OneSlot<T>`). Each slot exposes `index()` and has process-unique batch ID.
- `Batch.run(move b)` / `Batch.run_in(move b, tx)` -> `BatchResults needs { Db } fails { Error }`. Fails first deferred `Query` error before `Db`. Empty batch still calls `Db.run_batch(scope, [])`, exposing poisoned `InTx`, stale `tx_id`, or poisoned pool as `Error.Transaction`. Any `returning_*` fails `Error.Usage` before `Db.run_batch` when `!Db.dialect().caps().has_returning` (e.g. MySQL). Each `Query` renders independently for `Db.dialect()`, forwards effective `stmt_id` in `BatchOp` (`0` for `Never` or `Auto` dynamic shape). Mismatched output count -> `Error.Internal`.
- `Batch.discard(move b)` abandons without calling `Db`.
- `BatchResults.exec`, `rows<T>`, `opt<T>`, `one<T>`, `len`, `is_empty`. Foreign/discarded slot, out-of-bounds index, or mismatched `BatchOut` variant -> `Error.Usage` (no trap).

### Bulk Helpers

`column<T>(q)` decodes one-column query to `Vec<T>`; `each<T>(q, f)` iterates until `Step.Stop` (both forward effective `stmt_id`); `load_many`/`load_many_chunked` and `load_many_with_key`/`load_many_chunked_with_key` (explicit `std.crypto.SipKey` for untrusted parent keys) group child rows by FK; `insert_many`/`insert_many_chunked` emit multi-row `INSERT ... VALUES` respecting `Dialect.caps().max_bind_params`.

### Identifiers & `Update`

`validate_ident(name)` enforces `^[A-Za-z_][A-Za-z0-9_]*$`, max `MAX_IDENT_LEN` 128 bytes; empty, leading digit, whitespace, quote, semicolon, dot, NUL, comment marker, or non-ASCII -> `Error.Usage`. `Query` identifiers, `Update`, `patch_one`/`patch_opt` emit validated identifiers dialect-quoted (backticks on MySQL; double quotes on SQLite/PostgreSQL/DuckDB), so keywords like `order`/`user` are safe.

`Update` builds safe `UPDATE` statements:

- `Update.new(table)` validates `table`.
- `set`, `set_null` (`"col" = NULL`, no bind), `set_default` (`"col" = DEFAULT`, no bind; build fails `Error.Usage` when `!dialect.caps().has_set_default`, e.g. SQLite), `set_patch<F: PatchField>(col, p, not_null: bool = false)`, `set_if_some`: validate `col`, reject duplicate `SET` assignments with `Error.Usage`.
- `where_eq`, `where_query(q)` combine predicates with `AND` (parenthesize `where_query` when multiple). `where_query` rejects `q` deferred errors and empty/whitespace-only queries with no value/ident holes via `Error.Usage` (comment-only not rejected eagerly); during `build`, scans rendered fragment under dialect quoting/comment rules, failing `Error.Syntax { at }` (offset in fragment) on unterminated literals, identifiers, dollar-quotes, or block comments (non-nested SQLite/MySQL; nested PostgreSQL/DuckDB). Appends `\n` after unterminated trailing line comment (`--`, requiring trailing whitespace/control/EOF on MySQL; plus `#` on MySQL; `--` also ends at `\r` on PostgreSQL/DuckDB) so it cannot swallow `)`, `AND`, or `RETURNING` (default server modes: MySQL `ANSI_QUOTES`/`NO_BACKSLASH_ESCAPES` off, `/*!...*/` opaque non-nested; PostgreSQL/DuckDB `standard_conforming_strings = on`). Continues 1-based `$N` numbering after `SET`; propagates dynamic shape, ignoring `q`'s `PrepareMode`.
- `returning(cols)` (non-empty validated) / `returning_star()` append `RETURNING`.
- `build(dialect) -> (str, Vec<Val>)` fails `Error.Usage` on zero `SET` columns, missing `WHERE` without `allow_unbounded()`, unsupported `RETURNING`/`DEFAULT`, or (SQLite/MySQL/DuckDB) two `SET` columns differing only by ASCII case (PostgreSQL keeps distinct-case quoted identifiers). Unterminated literal/identifier/dollar-quote/block comment in rendered `where_query` -> `Error.Syntax { at }`.
- Runners `exec`, `returning_one<T>`, `returning_opt<T>`, `returning_all<T>` build for `Db.dialect()` and run via `Db.run`; auto-cache when static-shape (no dynamic `where_query`). `returning_*` default to `RETURNING <T.columns()>` if neither `returning` nor `returning_star` used; empty/invalid `T.columns()` -> `Error.Usage`.

### Partial Updates (`ToVal`, `PatchField`, `Patch`, `@derive(sql.Patch)`)

Accepts `std.FieldPatch<T>` (`.Unchanged`, `.Clear`, `.Set`; shared with `std.Json`) and `sql.FieldPatch<T>` (adds `.Default`) via one `PatchField` trait.

- `ToVal`: strictly pure single-cell encoder (`from {} fails { Error }`); covers `bool`, `i8`–`i64`, `u8`–`u64` (`u64 > std.i64.MAX` -> `Error.Usage`), `f32`, `f64`, `str`, `Vec<u8>`, `Val`, `Option<T>`.
- `Patch`: strictly pure `fn apply(patch: Self, mut up: Update) fails { Error }`. `.Unchanged` skips; `.Default` (`sql.FieldPatch<T>`) emits `"col" = DEFAULT` with no bind (build-time `Error.Usage` where `!dialect.caps().has_set_default`, e.g. SQLite); `.Set(v)` binds `ToVal.to_val(v)`. Nullable: `.Clear` and `.Set(.None)` on `FieldPatch<Option<T>>` emit `"col" = NULL`, no bind. Non-nullable: `.Clear` or any `.Set` encoding `Val.Null` -> `Error.Constraint`.
- `@derive(sql.Patch)`: non-linear named-field structs with `std.FieldPatch<T>` or `sql.FieldPatch<T>` fields, including single-level `Option<T>`; 0-field emits no-op. Attrs: `@sql.Patch(column: "...")`, `@sql.Patch(not_null: true | false)`. Default `not_null`: non-`Option<T>` = `true` (opt out with `not_null: false`); `Option<T>` = `false`. Refuse `not_null: true` on `Option<T>`, non-structs, linear/tuple structs, refined fields, non-`FieldPatch` fields, nested `Option<Option<T>>`, unknown/duplicate attr keys, empty/invalid `column` (`validate_ident`), duplicate resolved columns.
- `patch_one<T: Table + Row, P: Patch, I: ToVal>(id, patch)`, `patch_opt`, `Tx.patch_one`, `Tx.patch_opt`: derive table/PK from `T: Table`; validate `id`, identifiers, `patch`, `T.columns()` before `Db`; auto-cache static-shape (skip if custom `Patch` adds dynamic `where_query`). If any column changes: `UPDATE ... RETURNING <T.columns()>`; if all `.Unchanged`: `SELECT <T.columns()> FROM <table> WHERE ...` preserving custom extra `WHERE` predicates alongside `<pk> = <placeholder>` and skipping caching if dynamic. Empty `T.columns()` -> `Error.Usage`.

### Middleware & Retries

- Retries: `is_retryable(err)`, `tx_retry`, `tx_retry_write`, `tx_retry_with`.
- `ReadOnly`: rejects writes, direct `Db.run_savepoint`, `Db.begin_with_foreign_keys`, and non-`ReadOnly` `begin`; admits `InTx` package-private `in_tx_savepoint`, not direct `Db.run_savepoint` or raw `Db.run` savepoint SQL; must sit outside `InTx` for `sql.savepoint()` (else use `tx_with(TxMode.ReadOnly, ...)`).
- `QueryBudget`/`QueryBudgetCtrl`: caps queries in scope; charges direct `Db.run_savepoint` 1 slot, leaves `begin_with_foreign_keys` and `in_tx_savepoint` uncharged; forwards all `TxMode`s, works either order with `InTx`.
- `SlowLog`: emits `Warn` to `std.Log`, target `"sql.slow"`, fields `op`, `sql`, `elapsed_ms`, `elapsed_ns` when elapsed >= `threshold_ms`; times direct `Db.run_savepoint`, forwards `begin_with_foreign_keys` and `in_tx_savepoint` without clock read.
- `Recorder`/`RecorderCtrl`/`RecordedCall`: in-memory `Db` test double.

### Forward-Only Migrations (`Migration`, `migrate`)

`Migration { version: i64, name: str, up: str }`; `migrate(migrations: [Migration]) -> u64 needs { Db } fails { Error }`; embedded forward-only, no `std.sys.Clock`.

- **Preflight (all before `schema_migrations` or any DDL/query/tx):** validate entire slice: strictly ascending `version > 0`, non-blank ASCII-whitespace/UTF-8-BOM `name`, non-empty `up`. Query `Db.dialect()`; reject MySQL with `Error.Usage` when `migrations` non-empty before lexical preflight (MySQL DDL implicitly commits). Lexical preflight: non-empty statements; terminated lexical spans (not full grammar); reject top-level transaction control `COMMIT`, `END`, `ROLLBACK`, `ABORT`, `BEGIN`, `START`, `SAVEPOINT`, `RELEASE`, `PREPARE TRANSACTION` with `Error.Usage`, skipping leading UTF-8 BOMs, whitespace, comments. Dialect rules: SQLite non-nested `/*...*/`, backticks, `[...]`; PostgreSQL/DuckDB nested `/*...*/`, `E'...'` (including newline-separated continuations), `$tag$...$tag$` (assuming `standard_conforming_strings = on`). Bare `\r` (not `\r\n`) in `--` comments rejected on all supported dialects.
- Creates `schema_migrations (version, name, checksum)` via `Db.run` (`INTEGER PRIMARY KEY` SQLite; `BIGINT PRIMARY KEY` PostgreSQL/DuckDB). Checksums are 64-char lowercase SHA-256 hex (`Migration.checksum`). Assumes one concurrent migrator (`schema_migrations` creation/read outside `tx_write`).
- Verifies checksums of all supplied already-applied versions (`Error.MigrationMismatch { version }` before anything applies); pending version below highest applied -> `Error.Usage`. Already-applied versions absent from input ignored.
- Splits each `up` on top-level `;` outside dialect spans (`'...'`, `"..."`, `` `...` ``, `--`, `/*...*/`, `[...]`, `$tag$...$tag$`; dialect rules as above). SQLite `CREATE [TEMP|TEMPORARY] TRIGGER ... BEGIN ...; END;` bodies keep internal semicolons intact (including nested `CASE ... END`), PostgreSQL `CREATE [OR REPLACE] RULE ... DO [ALSO|INSTEAD] ( ... )` keeps semicolons inside its parenthesized action list intact, and PostgreSQL `CREATE [OR REPLACE] FUNCTION|PROCEDURE ... BEGIN ATOMIC ... END` keeps internal semicolons intact (`END` closes only at a statement boundary). Runs each pending migration's statements + `schema_migrations` insert in one `TxMode.Immediate` transaction (`tx_write`, or `Db.begin_with_foreign_keys` for SQLite migrations with a leading `PRAGMA foreign_keys` setter), atomically rolling back failures. Up-to-date rerun returns `0`.
- **SQLite `PRAGMA foreign_keys`:** validated on pending migrations only (after loading `schema_migrations` and verifying checksums, before applying any pending migration); runs through `Db.begin_with_foreign_keys` with `PRAGMA foreign_key_check` last before commit on `ON` -> `OFF`. Full contract in `sql.migrate` and `Db.begin_with_foreign_keys` docs.

### README limits moved here

- `Syntax { at }`: `Query.build` gives a byte offset into the full SQL; `Update.where_query` gives an offset into the rendered fragment; PostgreSQL `42601` gives `position - 1` from the 1-based character index in `ErrorResponse` `'P'` (`0` when absent, indistinguishable from index 0); `bsqlite` uses `0` when no position is available.
- `ReadOnly` checks `BatchKind` and operation type only. `BatchKind.Query` calls (`query_as`, `query_one`, `query_opt`, `scalar`, `scalar_opt`) carrying `INSERT ... RETURNING` are forwarded and executed. It rejects `exec_script` even for read-only scripts, direct `run_savepoint`, `begin_with_foreign_keys`, mixed batches, and every `begin` mode except `TxMode.ReadOnly` (so `sql.tx`, and `sql.savepoint` when `ReadOnly` sits inside `InTx`, fail with `Usage`).
- `migrate` returns `0` for an empty slice before calling `Db.dialect()`, so the MySQL refusal only applies when `migrations` is non-empty.
- `Batch.run` on SQLite runs operations sequentially with no wrapping transaction (`pkg/sql/sqlite/pool.blood` `run_batch_on`); earlier writes stay committed if a later one fails. On PostgreSQL the batch is one pipeline behind a single `Sync`, in an implicit transaction block that rolls back on failure.
- The helper-function rule for nested transactions also covers `sql.tx_with`, `sql.savepoint`, `sql.tx_retry_with`, and calls made directly inside any stacked stateful `Db` layer (`InTx`, `QueryBudget`, `SlowLog`).
- `tx_retry*` with `attempts == 0` fails with `Error.Usage` without calling `Db`.
