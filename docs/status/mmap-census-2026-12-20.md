# The mmap-lock holder census: `VICTORY_MMAP_CENSUS=1` (2026-12-20, CPU-proved only)

The biggest stall on the frame's critical path, load after load, is a title thread asleep in `vm_mmap_pgoff` (w218:
19x, 3.0 s, up to 249 ms; earlier `do_mprotect_pkey`, `vma_prepare`, `process_vm_rw`). That is the kernel `mmap_lock`: a
writer waits for the readers in flight, and every later reader queues behind that writer. The recorder's kernel-wait
sampler (`VICTORY_CRIT_WCHAN`, `stalls-2026-12-20.md`) only reads the `wchan` of the *stalled* thread, so the **holder**
was never seen (`mmap-lock-2026-12-20.md`, "Not proven"; `mmap-lock-r2-2026-12-20.md` guessed from counters). No root and
`perf_event_paranoid` = 2, so no tracepoints: the census finds the holder from `/proc/self/task/<tid>/{stat,wchan,syscall}`
and from tags our own sections leave in a thread-local cell.

Nothing here has run on the title. Proof: unit tests on synthetic samples, and a live convoy on this machine.

## How to run

```sh
# the recorder run already turns it on (VICTORY_MMAP_CENSUS=0 leaves it out)
scripts/gpu env VICTORY_CRIT_PATH=1 VICTORY_GPU_TIMESTAMPS=1 ./target/release/victory-soak --window --for 80 --out target/loop/m1 ... 
# or alone, no recorder (scans wchan itself):
scripts/gpu env VICTORY_MMAP_CENSUS=1 ./target/release/victory-soak ...
victory-soak --critpath target/loop/m1          # prints the table beside the stalls
```

`<out>/mmap-census-<suffix>.txt` is written beside `counters-<suffix>.json`; `victory-soak --critpath DIR` and `report.txt`
(`perf crit` lines) read it when `critpath-<suffix>.bin` has a twin. `VICTORY_MMAP_CENSUS=raw` also writes every non-idle
sample of an episode (`T` lines); `=<path>.txt` names the file.

| switch | default | meaning |
|---|---|---|
| `VICTORY_MMAP_CENSUS` | on exactly when `VICTORY_CRIT_PATH` is on | `0`/`off` off, `1` on, `raw` on + samples, a `*.txt` path = file |
| `VICTORY_MMAP_CENSUS_DETECT` | `crit` when the recorder's wchan sampler runs, else `scan` | who notices a waiter: the recorder's sampler (`poke`) or a scan of this thread |
| `VICTORY_MMAP_CENSUS_DETECT_MS` | 10 | period of the own scan |
| `VICTORY_MMAP_CENSUS_SAMPLE_US` | 1000 | period of the full samples inside an episode |

None is keyed (no warm).

## How it works

1. **Trigger.** `critpath/wchan.rs` already reads the `wchan` of every recorded thread whose ring is silent, every 10 ms;
   when it sees an address-space-lock function (`parse::is_lock_wchan`: `rwsem_down*`, `vm_mmap_pgoff`, `do_mprotect_pkey`,
   `vm_munmap`, `vma_prepare`, `process_vm_rw`, `do_madvise`, ...) it calls `mmap_census::poke()` (a relaxed store). The census
   thread (`mmap-census`, nice 19) wakes on it. Without the recorder it scans the `wchan` of every thread itself.
2. **Episode.** From the trigger on, every thread of the process is sampled every ~1 ms: `stat` (state), and for a sleeper
   `wchan` and `syscall` (number, six arguments, user `sp`/`pc`; `running` for a thread on a CPU, `-1 sp pc` for one blocked in a
   page fault), all through cached descriptors and `pread` (one to three syscalls a thread; a running thread costs one). The
   op tags (below) are joined by OS thread id. The episode closes when 3 samples in a row see no waiter (cut at 10 s).
3. **Attribution** (`track::classify`):

   | thread at the sample | role |
   |---|---|
   | asleep (`S`/`D`) in a lock function | **waiter** (summed per thread and function, with its blocked syscall: `mprotect(0x7f..,0x200000,0x0)`) |
   | running (`R`) inside a tagged section of ours | **holder**, kind = the op (`import.alloc`) |
   | asleep inside a tagged section in a wait that is not idle (an ioctl, I/O) | holder, the op |
   | untagged, asleep in `mmap`/`mprotect`/`munmap`/`madvise`/`mremap`/`process_vm_*` outside an idle wait | holder, `sys:<name>` |
   | untagged, `D` in a kernel function that is neither the lock nor an idle wait | holder, `D:<wchan>` (file I/O under a fault) |
   | tagged but parked in a futex / poll / timer / pipe | parked: holds nothing |
   | untagged `R` | running, unknown: counted per episode (`running=`), never named |

   A holder's consecutive samples of one kind fold into a **run** (centred on its samples, clipped to the episode). A queued
   thread is never a holder of its own queue; a writer that has just got the lock and is inside its `mprotect` is one for a
   sample or two (correct: it holds the write side then).
4. **Op tags.** `victory_core::mmap_census::enter(op)` / `enter_if_none(op)` return a guard that sets a thread-local atomic and
   restores the enclosing tag on drop (off: one relaxed load; on: a TLS access and two relaxed stores). `enter_if_none` keeps an
   enclosing, more specific name. Sites:

   | op | where |
   |---|---|
   | `import.pin`, `import.prefault`, `import.alloc` | `resource.rs::import_host_memory`: the tile pin + `demote_overlapping`, the `MADV_POPULATE_*` slices, `vkAllocateMemory` of the host pointer (the driver's pin under the read lock) |
   | `prefault` | `prefault::populate_sliced` outside an import |
   | `tile.mprotect` | `devmem/backing.rs::protect`, `vram_host.rs::reprotect`, `vram_tiles_seam.rs::open_for_write` |
   | `tile.map` | `phys/os.rs` `map_view` / `View::drop` (mmap / munmap of a memfd page) |
   | `process_vm` | `host_os::{read,write}_own_memory` |
   | `xmem.map`, `xmem.zero`, `xmem.unmap`, `xmem.window`, `xmem.probe` | `xmem/host_stats::timed`, the funnel of every `xmem.mmap.*` counter |
   | `xmem.decommit` | `xmem/mapping/decommit.rs` (populate-zero, `mprotect`) |
   | `virtual_alloc` | `victory-loader` `vm.rs`: `alloc`, `free`, `protect`, `map_view`, `unmap_view`, `alias`, `phys_map` |

   Not tagged (an untagged running thread shows only as `running=` in its episode): the title's own page faults, the driver's
   other pins, `devmem/retile.rs`, `dirty.rs`, `framereplay`, diagnostics. Add a tag where the `running=` count says holders hide.

## The file

```
# mmap-census v1 detect_ms=10 sample_us=1000
E id=1 begin_us=1766250000123456 end_us=1766250000223456 ticks=103 running=2
W ep=1 tid=4242 th=guest-24 wchan=vm_mmap_pgoff op=xmem.map sys=mmap(0x7f..,0x10000,0x0) us=99000 samples=99
H ep=1 tid=4243 th=tex-make-1 kind=import.alloc state=R sys=running pc=0x0 begin_us=.. end_us=.. samples=90
S ticks=5000 detects=0 busy_us=210000 episodes=12
```

Unix microseconds, so the analyzer lays it on the trace (`origin_unix_us`). `S` is the sampler's own cumulative cost.

## The table

`perf crit     mmap holders: ...` (after the stalls table; `victory-soak --critpath DIR`, `report.txt`):

```
perf crit     mmap holders: 38 episodes, 212 ms of lock waiters in all (longest 64); 14 of 19 lock-wait stalls (2.8 s) overlap an episode, 11 name a holder; 3 episodes had none (only untagged running threads); sampler 140 ms busy for 5200 samples + 0 scans
  #1   901.2 ms in lock-wait stalls (1103.0 ms in all)  import.alloc on tex-make-1, 9 runs, e.g. running
  #2   310.4 ms in lock-wait stalls (340.0 ms in all)  tile.mprotect on vram-promote, 22 runs
perf crit     mmap queued: guest-23 in vm_mmap_pgoff 1800, guest-20 in process_vm_rw 400
```

(Numbers illustrative; `harness critpath::mmap` tests show the real shape.) A stall is a *lock-wait stall* when the kernel-wait
sampler saw its thread in a lock function. Each holder run that overlaps a stall adds the overlap to its `(kind, thread)` row
(`lock-wait` ms for those stalls, `all` for every stall). `N of M ... overlap an episode` says how many stalls the census saw at
all, `name a holder` how many it could name one for: the gap is untagged running holders, or episodes the 10 ms trigger missed.

## Cost

Measured here (`mmap_census::tests_live`, this machine, load average ~22, 61 threads, nothing queued):

| | debug | release |
|---|---|---|
| own scan, 5 ms period: one `wchan` read per thread | 330-370 us a scan = 6.1-6.4 % of a core | 142 us a scan = 2.7 % of a core |
| piggybacking the recorder's wchan sampler | 0 (a flag read every 2 ms) | 0 |
| the 10 ms default scan | ~3 % | ~1.4 % |

During an episode the sampler takes ~50 us a sample for 10 threads; at 60 threads expect ~0.3-0.5 ms, so the period stretches to
twice its own cost (a third of a core at the most, at nice 19). A 250 ms stall is ~250 samples. The hot paths: a tag is one relaxed
load when off. No syscall is added to any title path.

## Tests

`cargo nextest run -p victory-core mmap_census -p victory-harness critpath`:

- `parse`: the three shapes of the `syscall` file, the state after the last `)`, lock vs idle `wchan` names.
- `track`: classification table, a populate holder named while a writer and a reader queue (synthetic 100 ms convoy: 90 ms to the
  holder), untagged running threads counted not named, a run split on kind change and clipped to the episode, the 10 s cut.
- `file`: round trip, orphan / malformed lines.
- `harness critpath::mmap`: holders summed per `(kind, thread)` over a stall, a non-lock stall only in the `all` column.
- **Live** (`tests_live`): a thread `MADV_POPULATE_WRITE`s fresh 256 MiB memfd mappings (tagged `prefault`), a thread `mprotect`s
  in a loop (queues for the write side), a thread `process_vm_readv`s (queues behind it). The census opens 17-38 episodes per run,
  names `cv-writer` in `do_mprotect_pkey` and `cv-reader` in `process_vm_rw` as waiters, and `prefault` on `cv-populate` as the
  top holder (6 of 6 runs; episodes are 1-60 ms: populate drops the lock between chunks). Also a piggybacking run (pokes from a
  helper thread, 0 scans) and the idle-cost measurement above.

## What it cannot say

- A holder that is neither tagged nor in a syscall the file names: the title's own page-fault `mmap_read_lock`, the driver's
  non-tagged pins. It shows as `running=N` in the episode. The first load answers whether that is the common case.
- Time resolution is one sample (1 ms) plus the trigger's latency (<= 10 ms from the recorder's sampler: a stall starts to be
  sampled up to 10 ms late; a holder that is already there is still seen at the first sample).
- `wchan` is the function above the rwsem slow path (`vm_mmap_pgoff`), which can mean a writer waiting for readers or a reader
  waiting behind a writer; the census names whoever is *not* queued. Which side of the rwsem a holder is on is not read.
- Linux/glibc only (`#[cfg(all(target_os = "linux", target_env = "gnu"))]`); elsewhere the tags are no-ops.

## What the next load should read

`perf crit     mmap holders` with `VICTORY_CRIT_PATH=1`: the top row names the op and thread that sat inside the lock while the title's
threads slept in `vm_mmap_pgoff` (w218: 19x, 3.0 s). Then act on it: `import.alloc` = split or move the long import pin
(mmap-lock-r2 section 2), `tile.mprotect` = the walk-wide protect (section 3), `process_vm` = more direct reads/stores, `xmem.*` =
the title's own mappings (batching), `sys:*` / `running=` = tag the missing site. If a stall has no holder, read `mmap-census-*.txt`
with `=raw` for that episode's samples.
