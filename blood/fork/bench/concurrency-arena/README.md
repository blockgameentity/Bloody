# concurrency-arena

Self-contained, zero-`unsafe` Blood concurrency benchmark suite (no external language rivals). Every run emits JSONL receipts with completion counts, peak overlap, latency percentiles, 64-bit order-independent checksums, and Linux `/proc` + cgroup v2 telemetry (`rss_kib`, `cpu_ms`, `cgroup_throttled_us`; reported as `0` on non-Linux hosts).

For cgroup v2 CPU-quota scheduler sweeps (`w1..w16`), use [`../scheduler-eval/run-cgroup.sh`](../scheduler-eval/run-cgroup.sh). Cross-language rival comparisons are maintained outside this repository.

## Suites

1. **Normal bounded apps (`normal`)** — 10–200 concurrent HTTP/1.1 GET requests using `std.tasks.for_n_unordered` and `http.Client.Reactor` on `std.tasks.PoolTasks` (capped at `PAR_MAX_RUNS = 64`).
2. **10k–100k HTTP/1.1 and RFC 6455 WebSockets (`http-server` / `http-client`, `ws-server` / `ws-client`)** — sharded multi-loopback (`127.0.0.1..127.0.0.N`, clamped to `1..63` shards so the coordinator stays in `POOL_SLOTS = 64`) non-blocking `std.sys.Poll` servers and clients with server-verified overlap barriers (held server-side for HTTP `barrier`/`active`, held client-side after `101` upgrade and verified server-side via `peak_open`/`barrier_met` for `ws`):
   - `barrier`: holds all connections open until `peak_open == target`, proving genuine concurrency on both server and client, then replies and closes. Supports `--driver poll` (raw `std.sys.Poll`) and `--driver core` (`http.ClientReactorCore`).
   - `active`: holds all connections open until `peak_open == target`, then runs `--rounds` sequential HTTP/1.1 keep-alive requests per connection (`--driver poll` only).
   - `reconnect`: replies immediately with `Connection: close` to measure TCP connect/teardown churn (`--total` requests at `--target` max concurrency). Because there is no barrier, server `peak_open` reflects simultaneous in-flight reads (`<= shards` when replies fit in socket buffers).
   - `ws`: RFC 6455 upgrade handshake (server via `http.websocket_accept_key` + `http.ws_decode_frame` / `http.ws_encode_frame_into`; client via sans-I/O `http.WsClient`), holds all `target` upgraded sockets open simultaneously, then echoes `--rounds` verified text frames per connection. After sending its close frame, the client closes the socket without waiting for the server's close reply. Uses deterministic `mix64` nonces and masking keys strictly for benchmark repeatability (not for production security).
3. **Multi-step workflows (`workflows`)** — `bsqlite` in-memory `INSERT` -> sleep -> HTTP GET (with deterministic first-attempt `503` retry on `id % 10 == 0`) -> branch (`INSERT INTO audit` on even `id`) -> `Mutex` ledger commit + `UPDATE wf SET state='done'`. Compares:
   - `sm`: explicit single-thread state machine over `std.sys.TimerHeap` + `std.sys.Poll` holding all `count` workflows waiting simultaneously.
   - `tasks`: bounded `std.tasks.for_n_unordered` on `PoolTasks` (`--concurrency`, clamped to `64`) with a dedicated `bsqlite` actor task over `std.sync.Channel`.
   - `--cancel-at-ms N`: cancels mid-flight and verifies every started workflow either completes or runs cleanup (`UPDATE wf SET state='cancelled'`), reporting `cancel_delay_us`.

Note: `bytes_per_conn` is `null` for `--driver core` because `http.ClientReactorCore` exposes response bodies rather than raw wire byte counts. Internal `/__stop` control requests are excluded from `http-server`'s `completed` count.

## Build and run

This package is opt-in (outside the root `workspace.blood`). From a repository checkout with `blood` on `PATH` (or `BLOOD=/path/to/blood`):

```sh
bench/concurrency-arena/build.sh
bench/concurrency-arena/run.sh --tier smoke     # fast (~3 s) sanity matrix (1k HTTP/WS, 200 workflows)
bench/concurrency-arena/run.sh --tier standard  # default: normal 200, 10k HTTP/WS, 1k workflows
bench/concurrency-arena/run.sh --tier full      # adds 50k/100k HTTP & WS, 10k workflows
```

### Host requirements for 50k–100k runs

- **File descriptors:** `run.sh` raises `ulimit -n` to `262144` (falling back to `65536`). When invoking the binary directly (e.g. `workflows --count 10000` or 100k HTTP/WS), raise `ulimit -n` first so `connect_start` does not hit `EMFILE`.
- **Loopback sharding:** `--shards N` (`1..63`) binds `127.0.0.1..127.0.0.N` so each shard gets its own ephemeral port range (`ip_local_port_range`, ~28k ports per shard on Linux; 8 shards supports 100k comfortably). On macOS, pass `--shards 1` or configure `lo0` aliases.
- **Linux `nf_conntrack`:** When `nf_conntrack` is enabled with a default `262144` limit, running back-to-back 50k/100k loopback bursts in under 120 s fills the table with `TIME_WAIT` entries and causes the kernel to silently drop loopback SYNs. `run.sh --tier full` checks `/proc/sys/net/netfilter/nf_conntrack_{count,max}` before each 50k/100k step and fails early if headroom is too low. To run the full tier back-to-back, raise `net.netfilter.nf_conntrack_max` (e.g. `524288`) or add `NOTRACK` rules for `lo`.

## Reference runs

Sample receipts on an 8-vCPU Linux x86_64 host (`blood 0.0.14`, `ulimit -n 262144`, loopback, `0` failures, `parity: "pass"` / `"cancel-clean"` on `--impl both` runs, `"single"` on single-implementation runs):

| Workload | Shards / impl | Peak open / waiting | Completed | Wall | Client RSS | Server RSS |
|---|---|---:|---:|---:|---:|---:|
| `normal` (200 ops, c=10, 2 ms) | `PoolTasks` | 10 | 200 | 134 ms | 10.4 MiB | in-proc |
| `normal` (200 ops, c=64, 2 ms) | `PoolTasks` | 63 | 200 | 127 ms | 34.7 MiB | in-proc |
| `http barrier` 10k (`poll`) | 2 shards | 10,000 | 10,000 | 605 ms | 14.8 MiB | 5.0 MiB |
| `http barrier` 10k (`core`) | 2 shards | 10,000 | 10,000 | 569 ms | 30.6 MiB | 5.1 MiB |
| `http active` 10k × 3 rounds | 2 shards | 10,000 | 30,000 | 765 ms | 15.0 MiB | 5.0 MiB |
| `http reconnect` 10k / 20k total | 2 shards | 10,000 (cli) | 20,000 | 894 ms | 13.3 MiB | 4.9 MiB |
| `http barrier` 50k (`poll`) | 4 shards | 50,000 | 50,000 | 1.96 s | 57.4 MiB | 8.9 MiB |
| `http barrier` 100k (`poll`) | 8 shards | 100,000 | 100,000 | 2.62 s | 111.3 MiB | 14.1 MiB |
| `ws` 10k × 2 rounds | 2 shards | 10,000 | 10,000 (20k frames) | 912 ms | 12.8 MiB | 5.4 MiB |
| `ws` 50k × 1 round | 4 shards | 50,000 | 50,000 (50k frames) | 1.84 s | 45.2 MiB | 9.6 MiB |
| `ws` 100k × 1 round | 8 shards | 100,000 | 100,000 (100k frames) | 2.48 s | 86.6 MiB | 15.2 MiB |
| `workflows` 10k (`sm`) | 4 srv shards | 10,000 | 10,000 (1k retries) | 1.72 s | 25.5 MiB delta | in-proc |
| `workflows` 10k (`tasks`, c=64) | 4 srv shards | 58 | 10,000 (1k retries) | 3.86 s | 102.6 MiB delta | in-proc |
| `workflows` 10k cancel (`sm`, 150 ms) | 4 srv shards | 10,000 | 10,000 cleaned up | 276 ms | 20.4 MiB delta | in-proc |

These numbers are single-machine loopback receipts for tracking Blood's own concurrency changes, not cross-language comparisons.
