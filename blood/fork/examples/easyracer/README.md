# EasyRacer (15 structured-concurrency scenarios)

Readable, standalone Blood implementations of all 15 [EasyRacer](https://github.com/jamesward/easyracer) scenarios on `std.tasks.PoolTasks` and `pkg/http` (`http.Client.Reactor` and `http.ClientReactorCore`).

Per EasyRacer's `RULES.md`, scenarios under `src/scenario1.blood`..`src/scenario15.blood` do not share helper code beyond `easyracer.url`, the CLI entry point (`src/main.blood`), and the library-configured `http.Client` / `http.ClientReactorConfig`.

## How each scenario runs

| Scenario | Pattern | Primitives used |
|---|---|---|
| 1–2 | Race 2 GETs (2: one connection error) | `race_ok`, `http.Client.get` |
| 3 | Race 10,000 concurrent GETs on 1 OS thread | `http.ClientReactorCore` |
| 4 | Race 2 GETs, one with a 1 s timeout | `race_ok`, `with_timeout` |
| 5–6 | Race 2 or 3 GETs, non-2xx loses | `race_ok`, `ClientResponse.filter_status_ok` |
| 7 | Hedged request (3 s delay) | `race_ok`, `std.tasks.sleep` |
| 8 | Race 2 open/use/close resources | `race_ok`, `defer`, `http.Client.get` |
| 9 | 10 GETs joined in completion order | `std.tasks.for_n_unordered`, `std.sync.Channel.unbounded` |
| 10 | All-core CPU burn + cancel + 1 s load report | `scope`, `fork`, `CancelToken`, `std.sys.Fs` (`/proc/self/stat`) |
| 11 | Nested race (inner all-fail) | Nested `race_ok` |
| 12 | Cancel during `Retry-After` sleep + async release | `race_ok`, `std.tasks.sleep`, `defer`, `http.Client.get` |
| 13 | 200 GETs, strictly 10 open | `std.tasks.for_n_unordered(200, 10)` |
| 14 | 100 items, strictly 10 open, 1 s timeout + retry | `std.tasks.all_n(100, 10)`, `with_timeout` |
| 15 | 5 GETs fail-fast (cancel 4 losers in <= 500 ms) | `all` |

Documented `RULES.md` exception for `http.ClientReactorCore`: scenario 3 drives 10,000 concurrent GETs on one OS thread directly through `http.ClientReactorCore` because `PoolTasks` caps parallel fan-out at `PAR_MAX_RUNS = 64`. Scenario 3 passes `.None` for the TLS trust store, so pass a plain `http://` base URL (matching EasyRacer's local server).

Scenario 10 reads process CPU ticks from `/proc/self/stat` (Linux) to stay zero-FFI. `src/easyracer_tests.blood` covers scenarios 1–9 and 11–15 offline over loopback (including real overlap on scenario 3, release counts on 8 and 12, release-before-after ordering on 12, peak concurrency on 13 and 14, and fail-fast cancellation on 15).

## Build and verify

From a checkout with `blood` on `PATH` (outside the root `workspace.blood`):

```sh
examples/easyracer/build.sh /tmp/easyracer
docker run --rm -d --name easyracer-srv --ulimit nofile=65536:65536 -p 8080:8080 -e EASYRACER_SEED=demo ghcr.io/jamesward/easyracer
ready=0
for _ in $(seq 1 100); do
    if docker logs easyracer-srv 2>&1 | grep -q "Started server"; then ready=1; break; fi
    if [ "$(docker inspect -f '{{.State.Running}}' easyracer-srv 2>/dev/null || echo false)" != "true" ]; then break; fi
    sleep 0.2
done
[ "$ready" = 1 ] || { echo "server failed to start" >&2; exit 1; }
ulimit -n 65536
failed=0
for n in $(seq 1 15); do
    printf '%2d: ' "$n"
    /tmp/easyracer "$n" http://127.0.0.1:8080 || failed=1
    if [ "$n" = 3 ]; then sleep 5; fi
done
docker stop easyracer-srv
exit "$failed"
```
