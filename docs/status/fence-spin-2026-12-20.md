# The title's `Sleep(0)` fence wait on the critical path (2026-12-20, CPU-proved only)

`w208-critpath-waitpatch` (11.0 fps, frame 90 ms, GPU 48 ms) put on the path
`job hle Sleep from game_scarlett_master.exe+0x4fb0c27: 8.08 ms/frame (24342 calls/frame, 0.33 us each)`.
This note says what that loop waits for, who writes it, what the recorder now records about it, and what the next diagnostic
load has to read. Nothing here has run on the title: proof is unit tests on synthetic streams, the loader's stub test with
real registers, and the fence tests of `victory-gpu`.

## What the counter is

`+0x4fb0ad0..+0x4fb0e84` is the title's **CPU wait on an `ID3D12Fence` value**. Its one caller is the 0x3a-byte wrapper at
`+0x4fb0a90` (reached by a `jmp` at `+0x4fb0a79`), which does `bzhi rdx, rdx, 0x38`: the title's fence values are 56-bit, and
the compare function it passes (`+0x10a330`) is `bt (counter - target), 55`. Arguments of the wait: `rcx` = the fence object,
`rdx` = target value, `r8` = a `{object, compare function}` pair (the default compare, no object), `r9b` = a mode flag.

```
mov rax,[rcx]; call [rax+0x60]      ; the counter's address -> rdi        (the vtable call)
...
+0x4fb0bd0:  mov rax,rdi; monitorx   ; arm the monitor on the counter
             mov rdx,[rdi]           ; the counter
             cmp rdx,-1  -> device removed
             sub rdx,rsi; test rdx,1<<55; je done     ; counter >= target (rsi = target)
             mwaitx (ecx=2, timer)   ; re-check
             call +0x4fb0e90         ; xor ecx,ecx; jmp [IAT Sleep]   = Sleep(0)
             call +0x10a0c0
             jmp +0x4fb0bd0
```

**The vtable call is our own `gpu_address`.** `victory-gpu/src/fence.rs` builds the fence's table with
`f[12] = gpu_address // 0x60` ("where the value lives: GPU addresses are CPU addresses") and `gpu_address` returns
`&Fence.value`, the `AtomicU64` inside our Rust `Fence` object. So **the counter is `Fence.value`: memory of ours (a heap box),
not title memory**, and every write the loop can ever see is made by our code. (Inferred from the vtable layout, IUnknown 3 +
object 4 + device child 1 + fence 3 + `GetGPUVirtualAddress`; the next load confirms it: the spin's address equals the address
of recorded fence writes, `matched` below.)

`monitorx` / `mwaitx` are patched into no-ops on Linux (`39838ea4`), so the loop is a pure spin on `Sleep(0)`: three calls a
microsecond, 8 ms a frame of one core inside our trampoline, with the title thread doing nothing else.

## Who writes it

All writers are in `victory-gpu`:

| writer | where | thread (default config) |
|---|---|---|
| queue `Signal` told at once (single lane, `VICTORY_FENCE_ASYNC=0`) | `queue.rs signal` -> `fence::signal` -> `fence::set` | the title thread that called `Signal` |
| queue `Signal` told once the GPU passed it (**the default**: `overlap` depth 8 sets `fence_async`) | `fence_async` worker `tell` -> `fence::set_if_live` -> `fence::set` | `fence-async` |
| a list's bottom-of-pipe value write at the fence address (and every label write) | `queue::Written::write` (calls `fence::written`: wakes events) | `fence-async` (`write_now`) or the issuing thread (`issue.writes`) |
| a title queue held behind a `Wait`, released | `record::xqueue` -> `fence::set` / `written` | the xqueue poll / release thread |
| CPU `Signal` on the fence object | `fence::signal` | the calling title thread |

By default the value only moves after the GPU passed the work (`fence-async`), so a spin on it is a wait for the GPU unless
the `Signal` is the title's own CPU-side one.

## What the recorder gets now (`VICTORY_CRIT_PATH=1`; no new switch)

- **`Kind::Spin` (9)** events (`critpath/spin.rs`). The loader's import trampoline now passes the caller's `rdi` / `rsi` to
  `trace_enter` (7th and 8th argument, two pushes in the stub template; Win64 keeps `rdi`/`rsi` callee-saved, so a loop that
  keeps its address and target there still has them at `Sleep`'s entry). For the `Sleep` (argument 0), `SleepEx(0)` and
  `SwitchToThread` imports `spin_call(t, return_address, rdi, rsi)` folds consecutive calls of one thread with the same site and
  words (gap <= 50 us) into one run, and writes one event when the run ends (another site or pair, a later gap, or any
  recorded wait / exact span / present of the thread): `a` = first call, `t` = last, `b` = address, `c` = target, `d` = calls,
  `x` = call site. Runs of one call are dropped. The words are never dereferenced. Cost: 24.7 ns per call for the run
  tracking alone (`trampoline_cost`, release, a loaded machine); with `all` the call is also an aggregated `hle.Sleep` span
  (64 ns), so ~85 ns per `Sleep(0)`, ~2 ms/frame at 24k calls: the diagnostic load pays it, read ratios.
- **`Kind::ValueWrite` (10)** events from the writers: `fence::set` (flag `FENCE`) and every `queue::Written::Value` write
  (labels and fence-address writes; address, value, bytes). A write made inside `critpath::fence_publication` carries flag
  `GPU`; the `fence-async` worker's whole `tell` is now inside one.
- **Analyzer** (`victory-soak --critpath DIR`, `perf crit` lines; `critpath/spins.rs`): runs of one loop a descheduled thread apart
  (<= 2 ms) are merged; a spin is matched to the first write at its address that passes the title's own test (`value - target`
  has bit 55 clear), stamped between 20 us before the spin's first call and 100 us after its last, by another thread. That
  write is the waker: a `GPU` write makes it a wait for the GPU (charged `GPU busy` / `GPU idle` with the queue timeline,
  walk stays on the spinning thread), another thread's write is a jump to that thread at the write's time (the wake latency,
  write to loop exit, is charged to the spinner). A spin with no matching write is its own category (`spin`, "no write to its
  counter seen"). New lines after the title-split lines:

```
perf crit     the title's Sleep(0) value waits on the path (its wait for a counter to reach a target): job +0x4fb0c27 8.1 ms/frame over 24342 calls, ended by a GPU completion (fence publication); ...
perf crit     value spins in the trace: R runs, C Sleep(0) calls, M matched to a write of ours (W value writes recorded)
```

  The second line is printed whenever the trace has a spin. The top segments list names an unmatched spin as
  `<role> Sleep(0) spin at +0x4fb0c27 (no write to its counter seen)`.

Tests: `victory-core` `critpath::tests_spin` (runs, splits, gaps, wait ends a run, exact import call does not, value writes with
flags, off = nothing), `victory-loader` `trace_crit::stub_tests::a_sleep_stub_hands_the_callers_rdi_and_rsi_to_the_spin_recorder`
(real `rdi`/`rsi` through the real stub; `Sleep(5)` is not a yield), `victory-gpu` `fence::spin_tests` (a `Signal`, a
publication and a list write leave `ValueWrite`s at the address `[vtable+0x60]` returns), `victory-harness`
`critpath::tests::spin` (GPU-ended, thread-ended with a jump, first qualifying write, no writer, same-thread write ignored,
other address, merged runs; the path stays whole in each).

## `VICTORY_FENCE_SPIN_PARK` (default OFF; `critpath/park.rs`)

`=1` (anything but unset / `0` / `off`) makes a spinning title thread sleep on a futex instead of burning a core; Linux/glibc
only; read once at import binding, so it needs no warm and is a runtime switch. `VICTORY_FENCE_SPIN_PARK_US` (default 1000,
50..100000) bounds one park.

- Only a run of >= 16 calls from one site at an address that is **a live fence's value** (`Fence::create` registers
  `&Fence.value`, `Drop` removes it) parks; any other `Sleep(0)` loop is untouched (a title spin on a lock never waits 1 ms).
- Every `value_write` (fence `set`, every `Written::Value`) bumps a global epoch and `FUTEX_WAKE`s when someone is parked.
- **No lost wake:** the call waits on the epoch read at the *previous* call's entry, not its own. The title read the counter
  after that call returned, so a write it missed happened after that entry and already moved the epoch: `FUTEX_WAIT` on the
  old value returns `EAGAIN` at once. The waiter count / epoch pair is `SeqCst` on both sides. A write nobody announces (the
  title storing into the counter itself) costs one timeout (1 ms), never a hang; a wake for another fence only makes the loop
  re-read its counter, as the `Sleep(0)` did. After a park the run's clock restarts, so the 50 us gap rule does not split it.
- Tests (`park::tests`, one process each): off by default; unregistered address and short run never park; a write between two
  calls is not waited for (`EAGAIN`, < 0.8 ms); with no writer a park ends at its timeout; a spinner thread makes < 400 calls in
  60 ms (vs millions) and leaves < 20 ms after a write.
- Counters in `counters-*.json`: `fence.spin_parks`, `fence.spin_park_wakes`, `fence.spin_park_stale`,
  `fence.spin_park_timeouts`, `fence.spin_park_us`.
- It does not shorten the wait: the frame waits for the GPU either way. It frees the core (8 ms/frame of the spinner's) for the
  title's workers and our threads. Judge it on a plain A/B (fps, `perf crit` unchanged), not on the spin's ms.

## What the next diagnostic load should read

Run as in `critpath-2026-12-20.md` (`VICTORY_CRIT_PATH=1`, plain otherwise), then:

1. `value spins in the trace`: `M matched` should be ~ `R runs`. `value writes recorded` 0 means the writers did not run
   under the recorder (wrong build); many runs and `M` 0 means the address polled is not what our writers write (then the
   vtable call is not `gpu_address`: check `--break 0x4fb0b03:5:[rdi+0]` and compare `rdi` with a fence's `[rdi]`).
2. The `Sleep(0) value waits on the path` line, per role and site:
   - **ended by a GPU completion**: the thread is waiting for the GPU (`fence-async` published). The frame is GPU-bound at this
     point: the fix is on the GPU side, or making the title not wait (the title's own `GetCompletedValue` poll, the value it
     targets); and the previous "CPU-bound" reading was partly this wait. Read the `GPU busy` / `GPU idle` split of it
     (`GPU idle` = the GPU was starved while the title waited: upstream cost).
   - **a write of `<role>`** (title thread or `xqueue` thread): the title waits on its own `Signal` order, the walk continues on
     that thread: the next segments say what *it* was doing (a submit, a hold).
   - **no write seen**: the loop waits on memory written outside the recorded writers; look at `spin` in the split.
3. The same site's `calls` per ms: ~3000 calls/ms = a pure spin; far fewer = the title does work between yields (then not a fence
   wait, and the match is a coincidence of two words).
4. If the spinner's CPU is wanted by others (`runnable` high on the job threads in `job title`), run the A/B
   `VICTORY_FENCE_SPIN_PARK=1`: `fence.spin_park_us` per frame ~ the freed CPU, `spin_park_timeouts` should be small against
   `spin_park_wakes` (many timeouts = writes the title polls that nobody announces: the park then adds up to 1 ms of latency).

## Limits

- Only `Sleep(0)` / `SleepEx(0)` / `SwitchToThread` loops are seen; a title spin with a `pause` loop or `mwaitx` alone is not
  (here `mwaitx` is a no-op, so it does not occur). A call from a DLL image is named by that image's offset.
- A spin whose counter is not written by `fence::set` / `Written::Value` (a title-side store, an in-list write we copy with
  `Written::From`) is `spin`, "no write seen".
- The writer's timestamp is taken right after the store; a match tolerates 20 us before / 100 us after the spin, so two writes
  of the same fence within that window may swap.
- `victory-gpu`'s tests that need the recorder set `VICTORY_CRIT_PATH` themselves (nextest: one process each).
