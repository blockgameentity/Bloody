# DirectStorage `Submit` is asynchronous (2026-12-20, CPU-proved only)

## Why
A critical-path profile of a live load sampled the title's render thread (`guest-19`) inside
`dstorage::exec::execute_all` (a rayon `install`), called from `IDStorageQueueX::Submit`. `Submit` ran every
read of the submission (file read, inflate, write into title memory), stored the status entries and signalled the
fences before it returned. On the console `Submit` returns at once and the title polls statuses / waits on fences, so
our `Submit` kept the frame thread busy for the whole streaming I/O + inflate time.

## What changed
- `portable_queue.rs`: `Submit` takes the enqueued command list and hands it to the queue's **ordered worker**
  (`portable_async.rs`, thread `dstorage-submit-N`, made on the queue's first asynchronous `Submit`) and returns.
  The take and the hand-over happen under one lock, so two threads submitting on one queue cannot swap submissions.
- `portable_run.rs` (moved out of `portable_queue.rs`, code unchanged): `run_batch` runs one submission: segments
  between signals in order, reads of a span on the read pool (`exec::execute_all`), `store_status` in queue order with
  the same error accumulation, a fence `Signal` (vtable +0x50) and `Release` once everything before it completed.
  The synchronous mode and the worker both call it.
- Statuses: `EnqueueStatus` stores `E_PENDING` at enqueue time (unchanged) and `store_status` is the only later
  write, so a pending entry is never visible as complete early. A failed read bumps the error count *before* the
  status that reports it is stored (release/acquire), so a title that sees the failed status finds its error record.
- `Close` submits and then **waits** for the queue's in-flight submissions (`Executor::drain`).
  `Release` of the queue drops the worker, which runs what is still queued and joins its thread, before the queue
  object is freed. The worker holds only the queue's `Arc<ErrorState>`, never the queue object, so `Release` can drop it.
- Object lifetimes: files and status arrays keep the COM reference `EnqueueRequest`/`EnqueueStatus` took until the
  worker has used them (`finish_read` / `store_status`), as before.
- Threads: the fence is our own `victory-gpu` fence (host code: `fence::signal` -> the runtime's `SetEvent`, which
  GPU threads already call), the read pool already runs without a TEB, and nothing in the worker runs guest code,
  so the worker is a plain host thread (role `Background`) and needs no `attach_current`.

## Switch
`VICTORY_DSTORAGE_ASYNC` (runtime, no warm; default **on**). `=0` = the old behaviour byte for byte: `Submit` runs the
batch inline on the caller's thread and no worker thread is ever made. `VICTORY_DSTORAGE_SERIAL=1` (reads inline instead of
on the pool) still works in both modes; in async mode "inline" means on the worker.

## What to read in a run
The `dstorage(portable): reads so far` log line (powers of two and every 4096 reads) gained:

| field | meaning |
|---|---|
| `submit_ms`, `longest_submit_ms`, `submits` | wall time the title's thread spent inside `Submit` (async: only the hand-over, expect ~0) |
| `async_jobs` | submissions the workers ran |
| `async_wait_ms`, `async_longest_wait_ms` | time submissions sat queued behind earlier ones of the same queue |
| `async_run_ms` | time the workers spent running submissions (the cost that used to be in `submit_ms`) |
| `async_depth_max` | most submissions one queue had queued + running at once |
| `async_drains`, `async_drain_ms` | `Close` calls that had to wait, and for how long |

Profiles show the worker as `dstorage-submit-N`; reads still fan out on `dstorage-N`. Expect `submit_ms` to fall to a
few ms and `perf frame` CPU of `guest-19` to lose its `execute_all` stacks. If `async_wait_ms` grows large the worker is
the bottleneck (one submission at a time per queue, as on the console).

## Tests (`portable_queue_async_tests.rs`, `cargo nextest run -p victory-hle dstorage`)
Statuses complete in queue order (highest-first poll invariant, bytes checked); a fence is signalled only when the
reads' bytes are in the destination (checked inside `Signal`); `Close` drains; `Release` drains; error record follows a
failed status; `=0` completes (statuses, fence, bytes) before `Submit` returns and makes no worker; FIFO across
submissions. The old fused-submit test now ends with `Close` (it assumed completion on return).

## Risks (not measurable without a load)
- Title code that assumes completion when `Submit` returns (reads a destination, or a status, right after) now sees
  `E_PENDING`/stale bytes. The console never guaranteed that, and the title polls statuses and fences, but a load is the
  proof: if a world loads wrong or hangs on the legal/loading screens, test `VICTORY_DSTORAGE_ASYNC=0` first.
- `Query` (`query_queue`) counts only unsubmitted commands, as before; it does not count in-flight ones as occupying slots.
- `RetrieveErrorRecord` does not wait: it reports what has completed (errors of in-flight work show once their status does).
- Writes into title memory now happen concurrently with the title's own thread (they already did on the read pool). Frame
  capture/replay determinism and the stamp/texture paths that read streamed memory right after `Submit` should be
  watched on the first load.
- A panic in a read on the worker is caught and logged; that submission's statuses stay pending (the old path aborted the process).
