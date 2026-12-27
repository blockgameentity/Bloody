# `bench/io-uring`

Opt-in Linux loopback benchmark comparing `io_uring` against `std.sys.Poll` (`epoll`) for `pkg/http` and `pkg/grpc` with zero `std/`, `compiler/`, or `pkg/` edits and zero external load generators.

It lives outside root `workspace.blood` (registered as `status: "planned"` in `bench/manifest.json` until wired into `blood-dev bench-run`). `build.sh` stages `std`, the minimal `pkg/` closure, and `bench/io-uring` into an isolated workspace.

## Workloads

| ID | Server entry point | Request / reply |
| --- | --- | --- |
| `http_app` | `http.serve_on` (`http.App`) | `GET /` -> `200 OK` `ok` |
| `http_exchange` | `http.serve_exchange_on` (`http.Exchange`, `PipeLane.None`) | `GET /` -> `200 OK` `ok` |
| `http_worker` | `http.BoundServer.run` (`http.Exchange` + `BodyPlan.Worker` + `WorkerLane.FromPool` + in-memory `pkg/bsqlite` pool) | `GET /item?id=<1..1000>` -> `200 OK` `<id>:<v>:tag-<grp>` |
| `grpc_unary` | `grpc.serve_unary_reactor` (`grpc.FastUnaryHandler`) | `/bench.Echo/Unary` 32-byte deterministic payload echo |

## How backend selection and verification work

- `uring` runs the server directly on `std.sys.Net.Live` (for `grpc_unary`, a startup-only `Net.Ready` wrapper emits `READY port=<p>` after `Net.listen` returns, applied symmetrically to both backends so `--port 0` has no probe race).
- `poll` wraps `std.sys.Net` with a delegating layer (`Net.PollOnly`) returning `.None` from `native_fd` and forwarding every other call with `..`. Both `pkg/http` and `pkg/grpc` fall back to `std.sys.Poll` when `native_fd` returns `.None`.
- Server and client run as **separate processes** so they can be pinned to disjoint cores and so `run.sh` can inspect the live server's `/proc/<pid>/fd` after each trial finishes (before `SIGTERM`).
  - `anon_inode:[io_uring]` counts populate `uring_fds`; `anon_inode:[eventpoll]` counts populate `epoll_fds`; `VmHWM` from `/proc/<pid>/status` populates `peak_rss_mib`.
  - The server must still be alive (not exited or zombie), `/proc/<pid>/fd` must be readable, and `uring_fds + epoll_fds` must be at least `--shards`; otherwise the trial is marked `unknown` or `partial` and fails (never `fallback`): `status: "parity_failed"` if a parity mismatch was also observed, and `status: "error"` otherwise.
  - A `poll` trial that opens any `io_uring` descriptor or fewer than `--shards` `eventpoll` descriptors fails: `status: "parity_failed"` if a parity mismatch was also observed, and `status: "error"` otherwise.
  - A verified `uring` trial that does not run purely on `io_uring` (`uring_fds < shards` or `epoll_fds > 0`) is reported honestly as `status: "fallback"` (and fails with `fallback_error` when listed in `--require-uring`, whose entries must be a subset of `--workloads`).

## Build, check, and run

```sh
# Check, lint, and unit-test in an isolated staged workspace
sh bench/io-uring/build.sh check
sh bench/io-uring/build.sh lint
sh bench/io-uring/build.sh test

# Build the release binary (default: bench/io-uring/io-uring-bench)
BLOOD_CPU=x86-64-v3 sh bench/io-uring/build.sh

# Quick smoke run (2 paired ABBA rounds per workload)
sh bench/io-uring/run.sh --tier smoke --require-uring all

# Standard pinned run on a quiet 8-core Linux host (6 paired ABBA rounds)
sh bench/io-uring/run.sh --tier standard \
  --server-cpus 0-3 --client-cpus 4-7 \
  --check-quiet --max-load 0.5 \
  --require-uring all \
  --out bench/io-uring/out/run.json
```

All four workloads use `io_uring` on Linux when available; pass `--require-uring all` to fail if any workload falls back to `epoll`. For single-reactor `http_app`, `http_exchange`, and `grpc_unary`, pin `--server-cpus 0` and `--client-cpus 4-7`; for `http_worker`, give the server enough cores for the reactor plus `--workers` (for example `--server-cpus 0-3 --workers 2`).

## Fairness and parity

- Rounds are ABBA-interleaved (`poll, uring`, then `uring, poll`, ...) with a fresh server process per trial.
- Client workers connect all persistent sockets and complete `--warmup` requests, then synchronize on a `StartGate` barrier before starting the timer. `elapsed_ns` runs from the last worker arriving at the barrier to the last worker receiving its final timed reply (excluding connect, warmup, and socket teardown).
- The client reuses `http.parse_reply_head_span`, `http.H2Conn`, `grpc.parse_response_headers`, `grpc.parse_trailers`, `grpc.ResponseHead.finish`, `grpc.frame_message`, and `grpc.Deframer`. Every reply's status and exact body bytes are checked, and timed replies `0..requests` are folded into an order-independent 64-bit digest compared against both the computed oracle and the paired backend. Transport errors, timeouts, and missing/unverified trials are excluded from performance medians and report `status: "error"` (counted under `parity.incomplete`, not `parity.mismatches`), unless a parity mismatch was also observed on that workload, in which case `parity_failed` takes precedence (counted under `parity.mismatches`). Fallback trials violating `--require-uring` are likewise excluded from `uring` medians and `ratio_uring_over_poll` while remaining in `trials[]`.
- When `STAGE_DIR` is set on `build.sh`, it must be readable, lie outside the repository, contain no symlinks anywhere under it (including inside `db/`), and be either empty or already marked with `.io-uring-bench-stage`.
- The schema 1 JSON report omits hostname, username, and home paths, recording `os`, `arch`, `kernel`, `cpu`, `cores`, `load_1m_start`, `load_1m_end`, `io_uring_disabled`, `uring_available`, per-workload medians (`median_rps`, `min_rps`, `max_rps`, `p50_us`, `p95_us`, `p99_us`, `peak_rss_mib`, `ratio_uring_over_poll`), and raw `trials[]`.
