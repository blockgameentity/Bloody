# tasks

[Register and build the benchmarks](../concurrency.md). From the
resulting workspace, run a fresh process for each shape and width, for example:

```sh
BLOOD_THREADS=4 SHAPE=nested WARMUP=8 ROUNDS=101 target/waves
```

Each wave returns 32 ordered shards of 128 objects each. Every object allocates a 768-byte
buffer, packs 64 mock instructions (opcode, registers and little-endian immediate), hashes it
and records the executing thread ID. That is 4,096 buffers and 3 MiB of payload per wave.
`packed` maps the shards with `par_map` and emits each shard serially. `nested` maps the
same shards with an inner `par_map` over each shard's objects.

The pool width, including the owner, must match `BLOOD_THREADS`. After **every** wave the
benchmark checks each byte and digest in order against a serial pass and checks the fixed
ordered checksum `12639980123957711825`. Warmups are checked but excluded from statistics.

Timing starts before dispatch and ends when the completed output returns. Setup, validation,
dropping the returned buffers and printing are outside the interval. The first stderr line
records `ns/distinct_threads` for each measured wave in order. The next line gives the pool
width, min/median/max distinct executing threads, and nearest-rank p50/p95/p99 times and
object rates. Thread counts measure participation, not simultaneous utilization. Rates rank
`4096 × 10⁹ / elapsed_ns` separately, so high rate percentiles describe fast waves.
