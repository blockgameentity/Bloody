# `set_pipeline`: a compute bind no longer takes the taint book's lock (2026-12-26)

Written without a build, a test or a run (the machine was under a live load). Nothing below is measured on this code.

**Evidence.** w309: `list_record.set_pipeline` 1.66 ms/frame on the path, 1121 calls, `.books` 0.53 (0.47 us a call), `.key` 0.54. About 675 of the
1121 are compute binds (446 calls have the graphics-only `.state` part). `taint::set_pipeline_facts` was benched at 24 ns on one thread and 381 ns
on five (`record-hooks-2026-12-25.md`, external blocker 3). `lock.taint_book.waits` is only 38 k in the whole run: the price is
cache lines moving between cores, not waiting.

**Changes** (runtime only, no warm):

- `taint/binds.rs`: the per-list compute binds are 64 shards outside the global `Mutex<Book>`. A list's shard follows its cell in the lock-free
  summary, so writers of one cell still exclude each other. Lock order: book, then shard. A repeated bind of one program leaves its `Arc` count
  alone. `VICTORY_TAINT_BIND_SHARDS=0`: a bind also takes the book's lock, as before.
- `pipeline/vulkan/made.rs`: a graphics bind stored `ever_bound = true` each time, on the slot's shared line; it now loads first, as the compute slot does.
- `pipeline/counters.rs`: `LOOKUPS`, one shared atomic a graphics bind, is `Sharded`.

**Expected.** At most ~0.23 ms/frame from the first (675 x 0.34 us, if the five threads always overlap as in the bench); the other two have no
measured price. `.books` should fall, `.key` a little. `pipelines-*.json` `lookups` keeps its meaning. `lock.taint_binds.*` is new and should be near absent.

**Left.** `.key` in `hrtimer_nanosleep` (141 ms, w309) is the bounded wait for a compile (`bind_wait`), kept on purpose.
