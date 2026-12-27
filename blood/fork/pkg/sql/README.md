# sql

`sql` is Blood's interface for SQL databases. You write a query once, decode the rows into your own structs, and run it on SQLite or PostgreSQL by choosing which database layer to provide.

```blood
@derive(sql.Row)
pub struct Item {
    pub id: i64,
    pub name: str,
}

provide { std.sys.Clock.Live, sql.sqlite.Memory } {
    sql.exec_script("CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT NOT NULL)")?
    let name = "alpha"
    let created = sql"INSERT INTO items(name) VALUES($name) RETURNING id, name".returning_one<Item>()?
    let found = sql"SELECT id, name FROM items WHERE id = ${created.id}".query_one<Item>()?
    assert found.name == "alpha"
}
```

Strings, numbers and other values written as `$name` or `${expr}` inside `sql"..."` are sent to the database as bound parameters. They are never pasted into the SQL text.

## Add it

`sql` holds the interface. The adapters are separate packages: `sql.sqlite` for SQLite and `sql.pg` for PostgreSQL.

```sh
blood pkg add sql
blood pkg add sql.sqlite
```

Use `sql.pg` instead of `sql.sqlite` for PostgreSQL. These packages ask for capabilities such as the clock and file access, so each command changes nothing at first and prints the `Dep` and `Grant` lines they need. Paste the first command's lines into `package.blood` (in a workspace, `grants` go in `workspace.blood`), run the second and paste its lines too, then run `blood pkg lock`. [Packages](../../docs/guide/packages.md) explains capabilities and grants.

## Pick a database

Any function that declares `needs { sql.Db }` runs against whichever layer is in scope.

```blood
pub fn count_items() -> i64 needs { sql.Db } fails { sql.Error } {
    sql"SELECT count(*) FROM items".scalar<i64>()?
}
```

| Layer | Database |
|---|---|
| `sql.sqlite.Memory` | A fresh in-memory SQLite database |
| `sql.sqlite.MemoryWith(...)` | In-memory, with options such as `migrations` |
| `sql.sqlite.Open(path, options)` | A SQLite file |
| `sql.pg.Open(config)`, `sql.pg.Pooled(pool)` | A PostgreSQL connection pool |
| `sql.Recorder(dialect)` | A test double that records every call |

A single `sql.sqlite.Open`, `sql.sqlite.Memory`, or `sql.sqlite.MemoryWith` layer can be shared across scoped `fork` tasks instead of opening one per task; see [sql.sqlite](sqlite/README.md#transactions-and-pooling) for writer serialization and WAL reader pooling.

## Run queries

A `sql"..."` string builds a query, and these methods run it. The same names exist as functions that take SQL text and a list of values, such as `sql.query_one<Item>("SELECT id, name FROM items WHERE id = ?", [sql.int(1)])`. In plain SQL text, write `?` for each value, or `?1`, `?2` to use one value twice.

| Method | Result |
|---|---|
| `exec()` | Number of rows changed |
| `query_as<T>()` | Every row, as `Vec<T>` |
| `query_one<T>()` | Exactly one row. Fails with `NotFound` on zero rows and `Decode` on more than one |
| `query_opt<T>()` | `Option<T>`. `None` on zero rows, `Decode` on more than one |
| `scalar<T>()` | The value of a row with one column. `NotFound` on zero rows, `Decode` on more rows or columns |
| `scalar_opt<T>()` | Like `scalar`, but `None` on zero rows or `NULL` |
| `returning_one<T>()`, `returning_opt<T>()`, `returning_all<T>()` | Rows from `INSERT`, `UPDATE` or `DELETE ... RETURNING`. `_one` and `_opt` count rows like `query_one` and `query_opt` |

`sql.exec_script(text)` runs several statements with no parameters.

Pieces you can put inside `sql"..."`:

| Piece | Becomes |
|---|---|
| `$x`, `${expr}` | One bound value |
| `sql.list(xs)` | `(?, ?, ...)` for `IN`. An empty list is an error |
| `sql.ident(name)` | A checked, quoted table or column name |
| `sql.frag(text)` | Fixed SQL text you wrote |
| `sql.unsafe_raw(text)` | SQL text you chose from a fixed set, such as `"ASC"` or `"DESC"` |
| Another query | Its SQL and its values |

Building a query never fails. A mistake such as an empty list is returned when you run it.

## Decode rows

`@derive(sql.Row)` matches columns to fields by name. Fields can be `bool`, `i8` to `i64`, `u8` to `u64`, `f32`, `f64`, `str`, `Vec<u8>`, your own struct or enum that implements `sql.FromVal`, or an `Option` of one of these for a nullable column. Rename a column with `@sql.Row(column: "ord")`. Extra columns are ignored. A missing column fails with `Decode`.

## Transactions

```blood
let total = sql.tx_write(|mut tx: sql.Tx| -> i64 {
    let _ = tx.exec(sql"INSERT INTO items(name) VALUES(${"beta"})")?
    tx.scalar<i64>(sql"SELECT count(*) FROM items")?
})?
```

The transaction commits when the block returns and rolls back when it fails. `sql.tx` starts a deferred transaction, `sql.tx_write` takes the write lock up front on SQLite, and `sql.tx_with(mode, ...)` takes any `sql.TxMode`. To call your existing `needs { sql.Db }` functions inside the transaction, wrap them in `provide { sql.InTx(tx.id()) } { ... }`. Nested transactions there become savepoints, and `sql.exec_script` fails with `Usage`.

`sql.tx_retry` and `sql.tx_retry_write` take the total number of attempts. They run the block again, with no delay, when the database reports `Busy` or `Timeout`.

```blood
let renamed = sql.tx_retry(3, |mut tx: sql.Tx| -> Result<i64, sql.Error> {
    try tx.exec(sql"UPDATE items SET name = ${"delta"} WHERE name = ${"alpha"}")
})?
```

The block must return a `Result`, so wrap its body in `try`. A bare `?` in the block fails at once without retrying. A `Timeout` during commit also retries, even if the commit went through, so keep the block safe to repeat.

## Tables

`@derive(sql.Table)` adds table helpers to a struct. It also derives `sql.Row`.

```blood
@derive(sql.Table, Eq, Show)
@sql.Table(name: "users")
pub struct User {
    pub id: i64,
    @sql.Table(unique: true) pub email: str,
    pub bio: Option<str>,
}

sql.exec_script(User.create_table_sql(.Sqlite))?
let _ = User.insert(User { id: 1, email: "ada@example.com", bio: .None })?
let found: Option<User> = User.find(1)?
let email = "ada@example.com"
let u = sql"SELECT ${User.cols()} FROM ${User.table()} WHERE ${User.c().email} = $email".query_one<User>()?
```

You also get `User.update(u)` and `User.delete(id)`. The `@sql.Table(name: ...)` line is required. The primary key is `id` unless a field has `@sql.Table(pk: true)`, and the struct must have one or the other. Fields also take `column`, `unique`, `sql_type` and `default_expr`.

## Filters and updates

Optional filters drop out when they are `None`:

```blood
pub fn find_items(name: Option<str>, min_id: Option<i64>) -> Vec<Item> needs { sql.Db } fails { sql.Error } {
    let filter = sql.where_all([
        sql.opt(name, |n| sql.eq(sql.ident("name"), n)),
        sql.opt(min_id, |n| sql.ge(sql.ident("id"), n)),
    ])
    sql"SELECT id, name FROM items $filter ORDER BY id".query_as<Item>()?
}
```

Other helpers: `ne`, `lt`, `le`, `gt`, `like`, `is_null`, `is_not_null`, `in_list`, `not_in_list`, `and_all`, `or_all`, `where_any`, `order_by`, `asc` and `desc`.

`sql.Update` builds an `UPDATE`. It refuses to run without a `WHERE` unless you call `allow_unbounded()`.

```blood
let u = sql.Update.new("items")?
u.set("name", sql.text("gamma"))?
u.where_eq("id", sql.int(1))?
let changed = u.exec()?
```

For partial updates from a request body, derive `sql.Patch` on a struct of `std.FieldPatch` fields and call `sql.patch_one`.

## Migrations

```blood
let migrations: Vec<sql.Migration> = [
    sql.Migration { version: 1, name: "create_notes", up: "CREATE TABLE notes(id INTEGER PRIMARY KEY, body TEXT NOT NULL)" },
    sql.Migration { version: 2, name: "seed_note", up: "INSERT INTO notes(body) VALUES('boot')" },
]
let applied = sql.migrate(migrations)?
```

`sql.migrate` runs each new version in its own transaction and returns how many it applied. It records each version with a checksum in `schema_migrations`. Changing an applied migration fails with `MigrationMismatch`. On SQLite, a pending migration may start with a leading `PRAGMA foreign_keys = OFF` or `ON` (plus an optional stripped trailing `ON` after a leading `OFF`); `sql.migrate` runs it via `Db.begin_with_foreign_keys` (restoring the writer's prior setting before releasing the writer lease) and runs `PRAGMA foreign_key_check` before commit when turning `ON` to `OFF`. Other `PRAGMA foreign_keys` setters on pending migrations fail with `Usage`; see `sql.migrate` and `Db.begin_with_foreign_keys` docs for the full contract.

## Batches and middleware

`sql.batch()` queues several queries and runs them in order with one call to the database layer. You must run or discard a batch; the compiler rejects code that drops one. On SQLite a batch isn't atomic, so if one query fails, earlier writes stay. Use `b.run_in(tx)` inside a transaction when it must be all or nothing.

```blood
let id: i64 = 1
let b = sql.batch()
let ins = b.exec(sql"INSERT INTO items(id, name) VALUES($id, ${"alpha"})")
let one = b.query_one<Item>(sql"SELECT id, name FROM items WHERE id = $id")
let out = b.run()?
let inserted = out.exec(ins)?
let item = out.one(one)?
```

Layers you can stack on any database:

| Layer | Effect |
|---|---|
| `sql.ReadOnly` | Allows query calls and `TxMode.ReadOnly` transactions. Fails `exec`, `returning_*`, `exec_script` and other transactions with `Usage`. It doesn't read the SQL, so a write sent through `query_as` still runs |
| `sql.QueryBudget(max)` | Caps the number of queries in its scope |
| `sql.SlowLog(threshold_ms)` | Logs queries that take at least `threshold_ms` to `std.Log` under `sql.slow` |

## Limits

- `sql.pg` uses Blood's cryptography and TLS, which are early pre-alpha and unaudited. Don't use them in production. See [sql.pg](pg/README.md).
- `sql.sqlite.Open` can lose the last few commits if the machine loses power. To flush every commit, run `sql.sqlite.Sqlite.pragma_exec("synchronous = FULL")` after opening. It is slower.
- `sql.sqlite` groups and joins with a fixed hash key, so crafted data can make queries slow. Take care with values from untrusted users.
- Adapters exist for SQLite and PostgreSQL only. `Mysql` and `Duckdb` are dialects that queries can render for, with no adapter. `sql.migrate` can't apply migrations on MySQL.
- `sql.frag` and `sql.unsafe_raw` paste text into SQL. Never pass user input to them.
- Migrations only go forward, and only one migrator may run at a time. Versions must be positive and ascending. A new version lower than one already applied fails with `Usage`, and so does a script with its own `BEGIN`, `COMMIT` or other transaction statement.
- Run a nested `sql.tx`, `sql.tx_write` or `sql.tx_retry` inside `provide { sql.InTx(tx.id()) }`, from a separate `needs { sql.Db }` function, not directly in that block. Without `InTx` it starts a second transaction. SQLite then fails with `Busy`, and PostgreSQL runs it on another connection.
- If a savepoint inside `sql.InTx` fails to roll back, the transaction is marked broken and later calls fail with `Transaction`. Don't catch that error and carry on, because the outer commit can still succeed.
- `u64` values above `std.i64.MAX` fail with `Usage`.
- `sql.load_many` and `sql.load_many_chunked` load child rows for a list of parent ids and group them in a map that crafted keys can slow down. When the ids come from users, use `sql.load_many_with_key` or `sql.load_many_chunked_with_key` with a secret key from `std.crypto.SipKey.random()`.
- PostgreSQL behind PgBouncer transaction or statement pooling needs `stmt_cache: sql.StmtCache.Off` in its pool config.

## Errors

| `sql.Error` | Meaning |
|---|---|
| `Connection` | The connection or its I/O failed |
| `Busy` | The database is locked; worth retrying |
| `Timeout` | The operation timed out; worth retrying |
| `UniqueViolation` | A unique constraint failed |
| `ForeignKeyViolation` | A foreign key constraint failed |
| `Constraint` | Another constraint failed |
| `Syntax { at }` | Malformed SQL. `at` is the position the database or builder reported, or `0` when it gave none |
| `NotFound` | No row where one was required |
| `Decode` | A value or row didn't match the target type |
| `Transaction` | The transaction is closed, unknown or broken |
| `MigrationMismatch { version }` | An applied migration changed |
| `Usage` | The call was used wrongly |
| `Internal` | An unexpected failure, such as a corrupt SQLite file or a full disk |

## More

- [sql.sqlite](sqlite/README.md): SQLite layers, pooling and options
- [sql.pg](pg/README.md): PostgreSQL pool and configuration
- [bsqlite](../bsqlite/README.md): the SQLite engine under `sql.sqlite`
- [Packages](../../docs/guide/packages.md): adding dependencies and capabilities
