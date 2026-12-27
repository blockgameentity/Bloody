# ingress

[Register and build the benchmarks](../concurrency.md), then run
`target/ingress 4` from that workspace. The argument counts rounds, including warmup.

One `Poll.Live` loop drives both ends of a persistent TCP connection on `127.0.0.1`.
Each phase offers 64 one-byte requests on an absolute schedule. Late sends catch up without
waiting for replies. Latency starts at the scheduled arrival, so driver stalls count. The
same connection, poller and admission queue stay open across rounds. Statistics reset only
after the two `PoolTasks` handlers drain and join.

| Phase | Arrival interval | Service wait | Required outcome |
| --- | ---: | ---: | --- |
| Steady | 1 ms | 150 µs | At least 32 successes |
| Overload | 100 µs | 4 ms | Both successes and age refusals |
| Storm | 100 µs | Until cancellation (5 s watchdog) | All admissions cancelled |
| Recovery | 1 ms | 150 µs | At least 32 successes on the same gate |

The gate limits running plus queued requests to 32 and sheds when its oldest queued request
reaches 1 ms. **Overload starts with a controlled service pause.** Handlers wait through
request 13, which is offered no earlier than 1 ms after the first actual admission. This
keeps a real queued head below capacity even if a stalled driver receives all 64 frames at
once. Request 13 must be refused for age before service starts. The pause is timed. The
other phases have no such pause.

During the storm, the driver cancels the scope just after the 32nd offer. The handlers park
on cancellable waits, publish replies on a channel and wake the poller. The driver predicts
each reply from its original ID, admission and phase before accepting the handler result.
A queued or later storm admission must also return cancelled. Each ID must return to the
client exactly once with the predicted status; reserved statuses, duplicate replies,
unconsumed results and mismatched gate counts fail the run.

`PoolTasks` runs up to four CPU lanes concurrently, bounded by the sampled pool budget.
Each lane runs 16,384 xorshift steps per tile and checks a generation-tagged stop between
tiles. Every phase must see completed tiles.

## Reading a row

- `elapsed_ns` spans first scheduled arrival to last client receipt, including worker startup
  and excluding TCP setup and joins. `replies_per_s`, `ok_per_s`, `shed_per_s` and
  `cancelled_per_s` divide their respective counts by this same duration. Fast refusals can
  raise the reply rate even when successful throughput is zero.
- `all_ns`, `ok_ns`, `shed_ns` and `cancelled_ns` give nearest-rank p50/p95/p99 per round
  and phase from scheduled arrival to client receipt. `-` means no samples. With 64 or fewer
  responses p99 is the maximum.
- `age_shed` and `full` split refusals by age and capacity. Admission waits for the queue
  lock (`with` blocks on contention), so `busy`, the refusals left over, stays zero.
  `peak_queued` and `peak_oldest_ns` are maxima sampled after each offer, including the
  age probe before service resumes. `max_wait_ns` is the longest wait from enqueue to
  handler start.
- `cancel_at_ns` is the time from phase start to the cancellation request (`-` outside the
  storm). `cancel_drain_ns` measures from that request to the last cancelled reply among
  the first 32 offers. `first_ok_ns` measures phase start to first success.
- `pool_slots` and `cpu_lanes` describe available slots and the capped target. `active_lanes`
  counts lanes publishing tiles during the exchange, `cpu_tiles` counts completed tiles and
  `handlers_used` counts distinct replying handler threads. These describe this local load
  mix, not network capacity.
