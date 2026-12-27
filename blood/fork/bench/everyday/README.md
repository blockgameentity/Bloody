# Everyday API Benchmark Apps

Small, self-contained Blood applications exercising everyday scripting, web API, and backend service contracts against `std`, `pkg/http`, `pkg/sql`, `pkg/bsqlite`, `pkg/csv`, and `pkg/schedule`.

| App | Package | Contract |
| --- | --- | --- |
| `etl` | `bench-etl` | Paginated JSON API fetch with bearer auth and retry/`Retry-After`, CSV loaded via `std.sys.Fs.read` and fed in chunks to RFC 4180 `csv.StreamReader` with row/line errors, `Map` join and dedupe, single-transaction parameterized SQLite insert, atomic CSV/JSON output files, and Markdown summary printed to stdout. |
| `todobackend` | `bench-todobackend` | Todo-Backend REST CRUD with CORS, 3-state `std.FieldPatch<T>` partial updates, parameterized SQLite storage via an `http.App` service layer, and XSS-escaped HTMX TodoMVC fragments with out-of-band counter swaps. |
| `webhook-hub` | `bench-webhook-hub` | Stripe-style raw-body webhook ingress (HMAC-SHA256 verification before JSON decode, constant-time compare, replay window, capped multi-`v1` key rotation, transactional idempotent SQLite claim, bounded `Channel` handoff, concurrent scoped `fork` worker drain) and signed outbound delivery with retry, `Retry-After`, circuit breaker, and audit log. |

## Running

All unit tests run offline using `std.sys.MemFs`, `sql.sqlite.Memory` / `bsqlite.Database.open_memory`, `http.Client.Stub`, in-memory `http.Conn` / `http.response_service`, and virtual clocks (no sockets; only the concurrent-drain tests use bounded `std.sync.WaitFlag` timed waits under `std.tasks.PoolTasks`):

```sh
blood check bench/everyday/etl/ bench/everyday/todobackend/ bench/everyday/webhook-hub/
blood test bench/everyday/etl/ bench/everyday/todobackend/ bench/everyday/webhook-hub/
blood lint --json bench/everyday/etl/ bench/everyday/todobackend/ bench/everyday/webhook-hub/
```

Upstream CI runs `check`, offline unit `test`, `lint`, and `build --dev` for all three apps when `bench/everyday/` or its `pkg/` dependencies change.
