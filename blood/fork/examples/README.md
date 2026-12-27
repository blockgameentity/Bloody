# Examples

Start with [Get started](../README.md#get-started) in the root README. `blood new hello` makes a
project that checks, tests and builds. Then read these examples, smallest first.

## Starter programs

The small single-file starters live with the Blood skill, where
`blood-dev check-examples` checks them and runs their tests:

| Example | What it shows |
|---|---|
| [`hello.blood`](../skills/blood/examples/hello.blood) | A `main` that writes to stdout and passes on an I/O error with `?`, and a `test` |
| [`cli/main.blood`](../skills/blood/examples/cli/main.blood) | `@derive(cli.Command)` argv parsing, flags with defaults, usage reporting, and an exit code from `try`/`catch` |
| [`io.blood`](../skills/blood/examples/io.blood) | Reading stdin with `std.sys.Stdio`, counting words in a `Map`, and serving TCP with `std.sys.Net` |
| [`top3.blood`](../skills/blood/examples/top3.blood) | Parsing `name,score` lines, summing in a `Map`, sorting, and typed failures |
| [`tour.blood`](../skills/blood/examples/tour.blood) | Derives (generic ones too), structs, generics, failures, `Vec` and `Option` |

The [skill examples folder](../skills/blood/examples/) has the rest. For JSON, the comment at the top of
[`std/json.blood`](../std/json.blood) says which function to use.

## Standalone examples in this folder

The standalone examples in this folder sit outside the root `workspace.blood`. Each README gives
its own build steps.

| Folder | What it shows |
|---|---|
| [`c-library/`](c-library/README.md) | Calling a small C library, with a callback from C into Blood |
| [`c-host/`](c-host/README.md) | Calling a Blood library from a C program: buffers, callbacks, threads and traps |
| [`easyracer/`](easyracer/README.md) | All 15 [EasyRacer](https://github.com/jamesward/easyracer) structured-concurrency scenarios on `std.tasks.PoolTasks` and `pkg/http` |
| [`llm-gateway/`](llm-gateway/README.md) | Streaming LLM reverse proxy on `pkg/http` with a 1,024-stream loopback self-test |

CI does not build this folder. Use the steps in each README to try it.

## Everyday API benchmark apps

Three complete workspace-member apps live in [`bench/everyday/`](../bench/everyday/README.md) (included in the root `workspace.blood`):

| Folder | What it shows |
|---|---|
| [`bench/everyday/todobackend/`](../bench/everyday/todobackend/) | Todo-Backend REST API, HTMX fragments, and offline dark-mode browser UI on `http.App` and `bsqlite` |
| [`bench/everyday/etl/`](../bench/everyday/etl/) | Paginated HTTP fetch with retries, streaming RFC 4180 CSV, SQLite load, and atomic outputs |
| [`bench/everyday/webhook-hub/`](../bench/everyday/webhook-hub/) | HMAC-SHA256 webhook ingress, idempotent SQLite queue, and signed outbound delivery |

Check, run the offline unit tests, and lint from the repository root:

```sh
blood check bench/everyday/etl/ bench/everyday/todobackend/ bench/everyday/webhook-hub/
blood test bench/everyday/etl/ bench/everyday/todobackend/ bench/everyday/webhook-hub/
blood lint --json bench/everyday/etl/ bench/everyday/todobackend/ bench/everyday/webhook-hub/
```

To build and open the TodoMVC app at http://127.0.0.1:3000 (creates `todos.db` in the current working directory):

```sh
blood build --dev bench.everyday.todobackend.main -o /tmp/todobackend
/tmp/todobackend
```

Unlike `examples/`, upstream CI runs `check`, offline unit `test`, `lint`, and `build --dev` for all three apps when `bench/everyday/` or their `pkg/` dependencies change.
