# scheduler-eval

Eight workloads that load a task scheduler the way real programs do, written once per language
with the same work and the same checksum: Blood under `std.tasks.PoolTasks`, Go, Rust (Rayon and
Tokio, plus a `std::thread` flavor), and C with pthreads. The suite records where Blood's scheduler
stands today, including the rows it loses and the row that never finishes.

It is opt-in: the Blood package is not a workspace member, and no CI job runs it.

## Run it

```sh
sh bench/scheduler-eval/run.sh --out /tmp/scheduler-eval.json
sh bench/scheduler-eval/run.sh --only w5,w7 --runs 6
sh bench/scheduler-eval/run.sh --list
```

The runner is written in pure Blood (`runner/`, launched via `run.sh`, zero Python required) and uses a single-threaded `poll` + `wait4(WNOHANG)` loop (zero helper threads per child, so tight `TasksMax` limits never fail mid-spawn or leak orphans). The benchmarks need `blood`, `go`, `rustc` with `cargo`, and `clang` (or `$CC`).
A missing toolchain drops its rows, the report says which, and the exit status is 3.

| Option | Meaning |
|---|---|
| `--out FILE` | Write the JSON report (every run, raw) |
| `--bin-dir DIR` | Build here (default: the system temp directory). A directory inside the repository is refused, symlinks resolved |
| `--runs N`, `--warmups N` | Timed and discarded runs per variant and row (default `6` and `1`). Fewer than 5 timed runs is a smoke test with no verdicts |
| `--only w1,w5` | Run a subset |
| `--rust auto\|rt\|std` | `auto` uses Tokio and Rayon when `cargo` can build them, else only the `std` flavor, and says why |
| `--blood PATH`, `$BLOOD` | The compiler to measure |
| `--blood-wrap CMD`, `$BLOOD_WRAP` | A prefix for every `blood` invocation, such as a build lock |
| `--timeout-s S` | Hard kill for one run (default `10`) |
| `--build-only`, `--skip-build` | Split building from measuring |
| `--list` | Print every row with each variant's CPU budget |

| Exit status | Meaning |
|---|---|
| `0` | Every row is complete and every digest is right |
| `3` | Nothing is wrong, but something is missing: a run timed out, a toolchain is unavailable, or a width is unsupported |
| `1` | A run printed a wrong digest or an invalid result, or crashed |
| `2` | Usage error |

Today the suite exits 3, because of the `w5` row described below.

The Blood sources are copied to `--bin-dir` before building, so the compiler sees a standalone
package and links the standard library it shipped with. `$BLOOD_DB` names the store for that
build; without it the runner makes a temporary one and deletes it.

A binary is reused only when nothing that shaped it changed: its sources, the compiler (for
Blood, the executable's SHA-256 and the standard-library store beside it), the flags, and the
environment variables that reach the compiler. The report gives each binary's SHA-256. Variables
that would change code generation behind the printed flags (`BLOOD_LTO`, `BLOOD_PGO_*`,
`CARGO_ENCODED_RUSTFLAGS`, `GOFLAGS` and the rest of `build_cleared_rules` in `runner/build.blood`) are cleared for
the build and listed; other `BLOOD_*` variables are passed through and named. The `blood` cache
key hashes the compiler binary, `std-store` file contents, `BLOOD_CPU`, build flags, wrapper, and
sources. Under `--skip-build`, a valid Rust `std`-only fallback stamp from `--rust auto` is reused
so split cgroup builds do not drop Rust.

On Linux, `run-cgroup.sh` builds first and then measures inside a cgroup v2 scope:

```sh
CPU_QUOTA=800% TASKS_MAX=512 bench/scheduler-eval/run-cgroup.sh --out /tmp/scheduler-eval.json
ALLOWED_CPUS=0-7 CPU_QUOTA=800% bench/scheduler-eval/run-cgroup.sh --out /tmp/scheduler-eval.json
```

The runner keeps instantaneous `parallelism` (affinity mask intersected with
`cpuset.cpus.effective`) separate from aggregate `quota_cpus` (`cpu.max` quota/period, never
rounded upward). Rows are sized to `min(parallelism, max(1, floor(quota_cpus)))`, and saturation
divides by `min(cpu_budget, quota_cpus)`. Without `ALLOWED_CPUS`, unrestricted variants can still
burst across all `parallelism` CPUs within a quota period (`burst_unbounded: true`), so pass
`ALLOWED_CPUS=...` whenever equal-width comparisons are desired. The defaults
(`200%`, 128 tasks) are deliberately tight: a task cap below the 256 threads that a thread per
blocked task needs in `w3` makes those programs fail, and the report records the failure.

## Workloads

Every CPU step is one splitmix64 finalizer applied to a running value (`mix`), chained so step
`i` needs step `i - 1`. `spin(seed, steps)` is that chain. Constants are the same in all four
languages.

| | Workload | What runs | Primary metric |
|---|---|---|---|
| `w1` | Compute scaling | 1,024 items, one forked task each, joined in index order. `balanced`: 24,552 steps per item. `skewed`: item `i` runs `48 * i` steps. Both total 25,141,248 steps. Threads 1, 2, 4, 8 and every CPU | wall time; also Mops/s, speedup over one thread, CPU saturation |
| `w2` | Fork-join micro | A Fibonacci-shaped tree of depth 26. Each internal node forks its deeper child, runs the shallower one inline and joins; a leaf runs 8 steps. 196,417 forks. Threads 1, 8 and every CPU | ns per fork |
| `w3` | Mixed blocking | 256 tasks, each 8 rounds of 8,192 steps then a 200 us blocking sleep system call | wall time; also how many sleeps overlapped |
| `w4` | Channels | `pingpong`: 5,000 round trips between two tasks over two capacity-1 channels, each timed. `mpmc`: 4 producers send 25,000 eight-byte values each through one capacity-64 channel to 4 consumers, forked producer, consumer, producer, consumer | wall time; round-trip p50 and p99, Mmsgs/s |
| `w5` | Server shards | `W` shard tasks each block on their own capacity-64 request channel and answer with 1,024 steps. One client task sends 40 bursts of 64 requests round-robin, reads the 64 replies, then sleeps 1 ms. The main thread parks until the client is done or a 2 s watchdog fires. `W` is half the scheduler width, then all of it | request latency p99; also p50, requests/s while a burst is in flight |
| `w6` | Mutex storm | 64 tasks each take one mutex 20,000 times to bump a counter and fold it into a digest | wall time; also peak RSS and peak OS threads |
| `w7` | Preemption | `N` hogs each run 15,000,000 steps (about 50 ms) with no sleep or yield, forked first. 16 probes follow an absolute 1 ms schedule for 50 periods: sleep until the deadline, record how late the wake was, run 15,000 steps (about 50 us). `N` equals the scheduler width: 8, then every CPU | wake lag p99; also p50, max |
| `w8` | Fork flood | 50,000 tasks of 32 steps forked and joined in index order, 200 ms idle, then 50,000 more. Threads 8 and every CPU | ns per task; also each burst, CPU time spent idle, peak RSS, peak OS threads |

`w7` measures lag against the deadline, not against the sleep it asked for. A probe that starts
50 ms late because every thread is running a hog reports 50 ms of lag and then catches up, so a
scheduler cannot hide starvation by never starting the probe.

`w5` reports `TIMEOUT` when the watchdog fires. Under `PoolTasks` with `W` equal to
`Tasks.width()` that is the expected result today: slot 0 belongs to the calling thread, which
is parked as the supervisor, so `W` shards and a client never all start. The program prints how
many requests were served and exits with status 3. The runner prints a note under any row that
ties up more threads than it has, from the row's shape alone: it never skips or special-cases a
variant.

### What a task is in each program

| Variant | `w1`, `w2`, `w8` | `w3` to `w7` | Width |
|---|---|---|---|
| `blood-pool` | `scope` + `fork` + `Task.join` on `PoolTasks` | the same; `std.sync.Channel`, `Mutex`, `WaitFlag`, `std.sys.Clock.sleep` | `BLOOD_THREADS` (at most 64) |
| `go` | goroutine + `sync.WaitGroup` | goroutines, buffered `chan`, `sync.Mutex`, `time.Sleep` | `GOMAXPROCS` |
| `rust-rayon` | `scope.spawn` (`w1`), `rayon::join` (`w2`) | | `num_threads` |
| `rust-tokio` | `tokio::spawn` (`w8`) | tasks, `tokio::sync::mpsc`, `tokio::sync::Mutex`, `tokio::time::sleep`, `spawn_blocking` | `worker_threads` (`unrestricted` on `w3`: `spawn_blocking` pool) |
| `rust-std` | a locked-queue pool with a helping join | one `std::thread` per task, `sync_channel`, `std::sync::Mutex` | pool threads; none in `w3` to `w7` |
| `c` | a work-stealing pool: per-worker deques behind spinlocks, helping join | one pthread per task, a mutex and condvar channel, `pthread_mutex_t` | pool threads; none in `w3` to `w7` |

`rust-std` runs in `w3` to `w7`, where an OS thread per task is the point; it replaces Rayon and
Tokio everywhere when they cannot be built. A row wider than 64 threads reports `blood-pool` as
`UNSUPPORTED`.

## CPU budgets

A variant with a width runs at most that many tasks at once. A variant without one
(`rust-tokio` in `w3` because `spawn_blocking` uses a separate blocking thread
pool defaulting to 512 threads, and `c` and `rust-std` in `w3` to `w7`) can use every CPU the
process has.
Comparing the two is only fair when both can keep the same number of CPUs busy, so every result
carries a **CPU budget**:

```
budget = min(width, tasks that can run at once, usable CPUs)      width-limited
budget = min(tasks that can run at once, usable CPUs)             unrestricted
```

`--list` prints it for every variant. Blood is compared only with rivals on the same budget:

- On an 18-CPU host, `w7 N=8` gives `blood-pool`, Go and Tokio 8 CPUs for 8 hogs and 16 probes,
  and gives the thread-per-task programs 18. Their probes run on idle CPUs, which says nothing
  about preemption, so they are compared with each other, never with
  the pool. `w7 N=every CPU` closes the gap: the hogs fill every CPU in every program.
- `w4 pingpong` has two tasks, so every variant's budget is 2 and all are compared.

Budgets are compared, not enforced: macOS has no CPU affinity. On Linux, `run-cgroup.sh` gives
every variant the same CPUs.

## How a row is measured

- **One process per run.** A program runs one workload once and prints one `RESULT` line. The
  runner waits for that process alone with `wait4` and takes its user time, system time and
  peak RSS from it, never a cumulative total for all children. Both output pipes are drained
  while it runs, and the process has its own process group, which the watchdog kills whole.
- **The measured region.** Each program reads the monotonic clock (`elapsed_ns`) and the
  process CPU clock (`cpu_ns`, user and system, every thread) at the same two points:

  | | Region starts | Region ends |
  |---|---|---|
  | `w1` to `w4`, `w6`, `w7` | immediately before the scheduler is created, or before the first fork where the runtime creates its threads on demand | after the last task is joined |
  | `w5` | the same | when the supervisor sees the client's completion signal; the shards are then shut down and every task is joined outside the region |
  | `w8` | the same, for the first burst; after the idle sleep, for the second | after each burst's last join. `elapsed_ns` and `cpu_ns` are the two bursts added, and `idle_cpu_ns` is the CPU time spent across the sleep |

  Rayon, Tokio and the two pools are built inside the region and report that part as
  `setup_ns`; Go and Blood start their threads on demand, also inside it (Blood reads
  `Tasks.width()` only after the workload finishes, or inside `w5`'s timeout path, so lazy pool
  initialization stays inside the timed region). Process start, runtime
  teardown, channel allocation and the final sort of latencies are outside. `w7`'s probe
  schedule starts immediately before the first hog is submitted, after any runtime is built.
- **Validation.** Standard output must be exactly one well-formed `RESULT` line. Its workload,
  runtime, thread count, task and message counts must equal the row's, its measured fields must
  be present, consistent with `wait4` wall/CPU accounting and latency percentile bounds, and its
  digest must equal the one pinned in `runner/matrix.blood` (`GOLDEN_W7` covers `N = 1..64` hogs;
  above 64 CPUs `w7` checks cross-variant digest agreement only). Every derived
  metric divides by the runner's constants, not by a number the program printed.
- **Palindromic order.** For variants A to D a row runs A B C D once as a discarded warmup, then
  A B C D, D C B A, three times over: six timed runs each, with drift spread evenly.
- **Statistics.** Median, nearest-rank p99, interquartile range, minimum and maximum of the
  timed runs. With six runs the p99 is the maximum.
- **Status.** `OK`; `TIMEOUT`, when the program's own watchdog fires or the runner kills it after
  `--timeout-s`; `INVALID`, a well-formed result that is wrong for the row; `ERROR`, anything
  else. A variant that fails twice in a row is retired from that row and its remaining runs are
  counted as skipped, so a deadlock costs two watchdogs, not seven. A variant with any failed
  attempt, warmups included, is `PARTIAL` and takes no part in comparisons. The rules are the
  same for every language.
- **Checksum parity.** Every run prints a 64-bit digest that depends on every task's result: an
  order-sensitive fold where results are joined in order, a commutative sum and xor where they
  arrive in scheduler order. A row is `PASS` when every variant completed every run, warmups
  included, with the pinned digest; `INCOMPLETE` when no digest is wrong but some variant did
  not complete;   `FAIL` when any completed `RESULT` line (including warmups and `ERROR` runs that exited nonzero
  after printing a non-`TIMEOUT` `RESULT`) printed a wrong digest. Missing toolchains mark a row
  `INCOMPLETE`.
- **CPU saturation.** `cpu_sat = cpu_ns / (elapsed_ns * budget)`: both clocks cover the measured
  region, and the divisor is the variant's own budget. `cpus_used` is `cpu_ns / elapsed_ns`. A
  thread that spins while it waits counts as busy. `cpu_sat_proc` in the JSON is the `wait4`
  view: the whole process's CPU time over its whole life.
- **OS threads.** For `w3` to `w8` the runner samples the process's thread count every
  millisecond (`proc_pidinfo` on macOS, `/proc/PID/stat` on Linux). The peak is a lower bound.
- **Load.** The runner records the 1-minute load average before and after. It does not refuse a
  busy host; read the spread before trusting a small difference.

The report ends with each Blood layer against every rival that completed the row on the same
budget. Runs are paired by round. It is a `WIN` or a `LOSS` when Blood is on the same side in
every round and the median of the paired ratios is beyond 5%, a `TIE` when every round stays
within +-5%, and `INCONCLUSIVE` otherwise (including zero or missing denominators, serialized as
`null` rather than `NaN`/`Infinity`). Six rounds
on one side is a two-sided sign test at p = 0.031. The first rival listed is the one with the
best median, which favors the rivals; treat the verdicts as a description of this run, not as a
claim of superiority. A row with a wrong digest gets no verdicts.

## Fairness

- **Same work.** No program uses SIMD intrinsics, a closed form, a table or a weaker digest.
  `mix` and `spin` are written the same way in each language, and the pinned digests prove the
  work was done.
- **Release flags.** `BLOOD_CPU=native blood build --release`, `clang -O3 -mcpu=native -pthread`
  (`-march=native` on x86-64), `cargo build --release` with `RUSTFLAGS="-C target-cpu=native"`
  and `opt-level = 3`, and `go build`. The report prints each compiler's version and command.
- **Same measured region**, as tabled above.
- **No tuning for one side.** Default allocator, default runtime settings, default mutex
  attributes. The environment variables that steer a runtime or its allocator (`run_cleared_rules` in
  `runner/build.blood`) are cleared before every run and listed in the report.

## What is not equal

- Go has no flag for the host CPU, so it targets its default architecture level.
- Blood keeps its integer-overflow and bounds checks outside `mix`; Rust and Go keep bounds
  checks; C has neither.
- The C pool forks intrusive tasks out of one allocation per burst. Blood, Go, Rayon's `spawn`
  and Tokio allocate per task.
- In `w7` the C probes write their 50 lags into storage allocated before the region; the other
  programs allocate that vector inside each probe.
- Neither `std::sync::mpsc` nor `tokio::sync::mpsc` has a cloneable receiver, so in `w4 mpmc` the
  Rust consumers share one receiver behind a mutex.
- Tokio's timer has millisecond resolution: the 1 ms idle in `w5` lasts about 2 ms (which
  lengthens `elapsed_ms`, not latency), and `w7` lag includes it.
- `w3` in Go calls the blocking system call directly (`nanosleep`, or `select` on macOS), not
  `time.Sleep`, so the runtime sees a blocked thread as the other programs do. Go and C resume
  an interrupted sleep; Blood and Rust rely on their standard libraries to.
- In `w8`, Tokio runs its burst coordinator inside `rt.spawn(...)` so the caller thread stays parked and does not add a `T+1`th active CPU.
- On Linux, `wait4` `ru_maxrss` inherits the runner's peak RSS floor across `posix_spawnp` (kept low via streaming SHA-256); runs at or near that floor record `rss_floored: true` alongside `rss_floor_bytes`.
- `w6` has no start barrier, because a barrier would deadlock a scheduler that runs tasks to
  completion on fewer threads than tasks. The first tasks begin before the last are forked.
- On macOS `CLOCK_MONOTONIC` ticks in microseconds, so Blood's and C's timestamps do too; Go and
  Rust read nanoseconds. It only shows in `w4 pingpong`, where a round trip is a few ticks. The
  process CPU clock ticks in microseconds there for every language.
- The step counts for 50 us and 50 ms in `w7` assume about 3.3 ns per step. `hog_ms` reports
  what each run actually took.
- Blood has no public reading of its own process's CPU time, so the package binds
  `clock_gettime` itself (`ffi` in `package.blood`).
- Blood 0.0.11 refuses to link a function that calls itself inside its own `fork` body
  (`unsupported link: bad_callback`), so `w2` forks through a one-line `w2_child`.

## Report

`--out` writes one JSON object (schema `4`): `host` (with any cgroup limits), `protocol`,
`toolchains` (version, build command, binary SHA-256, cleared variables, Rust flavor and crate
versions), `suite_seconds`, `suite_cgroup_cpu` (`null`, or the cgroup-wide Linux v2 `cpu.stat`
delta across the suite: `nr_periods`, `nr_throttled`, `throttled_usec`, `usage_usec`), `rows`, then `results` with one entry per row and variant (`class`,
`cpu_budget`, `status`, `detail`, `stats` per metric, `samples` per timed run, and every raw run
including warmups with its parsed `result`), `parity` per row, `verdicts` with every paired
comparison, and `outcome`. Digests are decimal strings. Paths under the build directory, the
suite and the home directory are written as `<bin>`, `<suite>` and `<home>`, in recorded error
text too.

## Layout

```
blood/   package `scheduler-eval`: main.blood, common.blood, w1..w8
go/      module `scheduler-eval`
rust/    cargo package; `rt` feature = tokio + rayon, without it only the std flavor compiles
c/       common.h, common.c (channel and pool), w1..w8, main.c
runner/         pure-Blood runner package (build, run, validate, parity, tables, JSON)
run.sh          POSIX sh launcher (builds runner outside repo when stale, then execs)
run-cgroup.sh   Linux cgroup v2 wrapper (zero Python)
```

## Brownout workloads (`w9`–`w16`)

Direct-CLI saturation and failure-mode workloads implemented across Blood, Go, Rust (`rt` and
`std`), and C with matching work and deterministic checksums. They are invoked directly against
the built binaries (not included in the default `w1`–`w8` `run.sh` matrix).

| ID | Default arg | What it stresses |
|---|---|---|
| `w9` | `64` (RPCs) | Dead connection pool: `n` waiters on an empty cap-128 channel, reconnect callback after 100 ms, 2 s watchdog (`status=TIMEOUT`, exit 3 on stall). |
| `w10` | `64` (waves) | Quota / PID cliff: 1 warmup + `waves` × 512 compute jobs (`spin(i, 8192)`); run under `CPUQuota=50%` / `TasksMax=128..512`. |
| `w11` | `16` (rounds) | Cancelled agents: 24 workers blocked sending into a prefilled cap-8 channel, cancelled at 10 ms with an independent reaper closing at 250 ms. |
| `w12` | `8192` (jobs) | Caller-runs backpressure: 8 waves of `n` jobs (every 32nd is 300k steps); tracks `inline_runs`, submission latency, and 32-job control gap. |
| `w13` | `lock` | Locked shards: 4 independent 24M-step shard rebuilds (with or without `nolock` mutexes) plus 64 1-ms health probes after 5 ms. |
| `w14` | — | Wakequake: 16 waves of 48 subscribers waking simultaneously on one broadcast to decode 2M steps; tracks `first4` and wave p99. |
| `w15` | `bitrev` | Join order: 32 waves of 4,096 × 256-step tasks joined in `fifo`, `rev`, or `bitrev` (12-bit reversal) order. |
| `w16` | `drain` | Bulk-drain poison: 3P1C cap-1024 channel, 10 epochs × 65,536 msgs/producer, with a 1,024-item bulk `drain` (vs individual `control`) before epoch 4. |
