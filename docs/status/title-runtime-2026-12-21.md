# The title's own running time on the job threads: what we inflate (2026-12-21)

Question: `perf crit` charges ~21 ms/frame of the 76 ms path to "job title" (w221-translator-p2:
`title 21.25 = run 14.14 + runnable 0.27 + blocked 6.83`; w214 18.3 + 13.6 blocked; w220 21.4). The console
runs this code on 8 Zen 2 cores at ~3.6 GHz, we run it natively on an i7-14700K. Does anything we do to the
memory or the environment make that code slower than it should be?

CPU-only work: static disassembly (`victory inspect`), the folded profiles of w221
(`profile-guest-19.folded`, `profile-guest-23.folded`, 199 Hz over 62.3 s, 8,697 samples a thread, 13.1 fps
= ~816 frames, one sample = 7.2 ms), `counters-1-1.json`, a C micro-bench
(`scripts/microbench/title_runtime.c`, `nice -n 19`, pinned to one core; the machine was shared, so runs
vary +-30 %), unit tests.

## Result in one paragraph

**One real inflation, now fixed behind a switch: every pass of the title's `clzero` zeroing loops took a
`SIGILL` on Linux** (the Windows host has replaced them since run cpu-5; Linux only did so for
`monitorx`/`mwaitx`). It is ~1.7 ms/frame on the render thread (`guest-19`) in w221, ~2 % of that thread's
samples, about 12 % of its running time. **The memory is not inflated**: no title page is mapped
write-combined or uncached on the host, the title's data lives in ordinary cached `MAP_SHARED` memfd views
that read as fast as anonymous memory (measured), and TLB reach is not measurable at 256 MiB. The biggest
single piece of title code on a job thread is a 32-byte **descriptor copy** loop (`+0x4d9efd0`, 7.7 % of
`guest-23`'s samples, ~5.8 ms/frame on that thread): cold dependent-load latency of the title's own algorithm,
nothing we map differently from the console. Scheduling, HLE call stubs and faults add < 1 ms/frame together.

## 1. Where the title's running samples are (w221)

Leaf frames (the sampled `rip`) that are title code, by thread:

| thread | samples in title code | of which |
|---|---|---|
| `guest-23` (job) | 1,117 of 8,697 (12.8 %) | `+0x4d9f059` 410 + `+0x4d9f117` 256 = **666 (7.7 % of all its samples)**, the descriptor copy; `+0x4eeca8d`/`+0x4eec968`/`+0x4eeca12` ~50; `+0x4e8aa70..afc` clzero loops ~40 |
| `guest-19` (render) | 407 of 8,697 (4.7 %) | **`+0x4e8aa70..afc`: 194 samples (2.2 %) = the five `clzero` loops**; `+0x4fb0c02` 20 (the `mwaitx` wait, already patched); `+0x4e3b0c6` 19 |

The rest of both threads' samples are waits (`syscall` 71 % / 55 %, `sched_yield` 17 % on `guest-19`) and our
hooks (stamping, locks, atomics, `memmove`, `mi_page_malloc_zero`). Only `guest-19` and `guest-23` were
sampled; `guest-24..27` are the other four job threads and are **not** covered (next probe 1).

### 1a. `+0x4e8aa70..0x4e8aafc`: five `clzero` loops, one function (no `.pdata`; looks like an outlined `memset` of five blocks of 0xcc0-0x1b80 bytes)

```
4e8aa70: clzero rax / add rax,0x40 / cmp rax,r10 / jb 4e8aa70      ; 12 bytes, five of them
```

`clzero` is AMD-only (CLZERO, Zen); the 14700K raises `#UD`. `emulate.rs` handled it in the signal handler
(whole loop in one `write_bytes`, so one signal per loop, not per line) but **never replaced the loop**: each
execution of each loop is a kernel trap + xsave frame + handler + `rt_sigreturn`.

- Cost per `SIGILL` round trip measured here: **1.1-3.4 us** (1.2-1.7 us typical; `title_runtime.c`
  part 1), with the 3-7 KB `memset` on top (+0.05 us). The same 3.3 KB / 7 KB zeroed by plain 8-byte stores:
  **52-72 ns / 125-157 ns**: 15-25x less.
- The sampler catches the thread at the `clzero` address because that is the user `rip` while the kernel
  builds the signal frame; those 194 samples are the signal cost. 194 x 7.2 ms = 1.4 s over ~816 frames =
  **~1.7 ms/frame** on `guest-19` (the thread the path walks through at the end of the frame), i.e. about
  500-1,500 signals a frame (Windows measured 2,100/frame at run cpu-5).
- On the path: `guest-19` is in the "job" role set of `perf crit`; the w221 job-title running time is
  14.1 ms, so this is up to ~12 % of it if `guest-19`'s share is representative. `guest-23` has only
  ~40 samples (0.5 %) there.

**Fix** (`crates/victory-loader/src/linux/emulate_clzero.rs`, commit below; switch
`VICTORY_PATCH_CLZERO=0` = emulate every time, as before; default on, runtime only, no warm needed):

- The first `#UD` of a loop zeroes the whole loop (now also for an unaligned `rax` and for
  `rax >= limit`; a block over 64 MiB is done in pieces with `rip` left at the `clzero`, so nobody is ever
  left inside the loop's other instructions), then replaces the loop's first five bytes by `jmp rel32`
  to a stub, in one `cmpxchg16b` (`emulate_patch::patch_code`, the machinery `monitorx`/`mwaitx` use).
- Stub (99 bytes, in a 64 KiB RWX region within 2 GiB of the code, found with `MAP_FIXED_NOREPLACE` and
  entered into the region table with `vm::adopt`, so the title's `VirtualAlloc` leaves it alone):
  `test al,0x3f / jnz slow`, eight `mov qword [rax+8k],0`, `add rax,0x40 / cmp / jb|jbe`, `jmp loop+12`; `slow:`
  is the original loop (an unaligned `rax` is emulated as before). No register but `rax`, no stack, the flags
  are the loop's own `cmp`. Both `jb` and `jbe` forms. A thread that fetched the old bytes before the
  patch and takes its `#UD` finds `e9` there; `emulate_amd_only` recognises a patched site (`is_patched`) and
  re-runs it (`clzero.stale`). A site is tried once (a table of 1,024 sites), also when refused (no room,
  `(at & 15) + 5 > 16`, outside the title's code, a `--break` probe on the page).
- Counters (in `counters-*.json`): `clzero.emulated` (loops zeroed by a signal), `clzero.lines`,
  `clzero.patched`, `clzero.refused`, `clzero.stale`.
- Unwinding through a stub: it has no unwind info. The loops sit in `.pdata`-less thunks here and a fault
  inside them (a write to a guarded page) is retried in the signal handler, never unwound; no other case.
- Tests: `cargo nextest run -p victory-loader emulate` (15 pass): the first call takes a real `SIGILL` and
  patches, the next four calls run with `EMULATED` unchanged (aligned, `rax==limit`, limit not a multiple of 64,
  results and flags checked), an unaligned `rax` goes through the stub's slow loop, `jbe`, a site that
  cannot be patched stays emulated and is tried once, a stale `#UD` re-runs. `passes()` is checked against
  the loop run by hand on 196 start/limit/form combinations.

Expected: `clzero.emulated` stops growing after the first frame (a few dozen), `clzero.patched` = the number of
distinct loops (the 5 here + the title's other sites), `guest-19`'s leaf samples at `+0x4e8aa70..afc` vanish.

## 2. The descriptor copy loop `+0x4d9efd0..0x4d9f1f0` (the title's code, not inflated by us)

Callers `+0x321d8` <- `+0x3346d` <- `+0x445b` <- `+0x4e310c4` (a table-set function). It walks the indices
packed in a descriptor-table command (`[rdx+0x18...]`, count at `[rdx+0xb]` and `[rdx+0xf]`) and for each:

```
r15 = idx & 0x7ff ; if [rbx+r15*2-0xc580] (dirty) -> re-fetch
rax = [rbx+r15*8-0x12740]      ; the slot's descriptor object      (load 1, 16 KB table)
rax = [rax+0x18]               ; its data pointer                  (load 2, object somewhere in the heap)
ymm0 = [rax]                   ; the 32-byte descriptor            (load 3)
[rcx+rsi] = ymm0   ; dest = table base + ((idx>>11) & 0x7fe0)       (the root-table slice)
```

Three dependent loads per descriptor, the last two into title heap memory, the stall shows on the store after
the third. 666 samples x 7.2 ms = 4.8 s over 816 frames = **5.8 ms/frame on `guest-23`**, the largest named
piece of title code on a job thread. Per frame there are ~5k tables x ~10.7 slots (AGENTS.md), 53k copies
across five threads = ~110 ns per descriptor on one thread's share, or 3 hops at L3 latency (~20-40 ns each on
this CPU) to DRAM (140 ns, measured). This is the shape of the console's own cost for the same title
algorithm; nothing in it is memory we map differently (section 3). We cannot make the *title's* loads
cheaper, only avoid making them colder: lines our own stamp code rewrites between frames come back as
cross-core transfers (**29 ns** P-core from another P-core, **150-220 ns** P-core from an E-core, 4.5 ns SMT
sibling, `title_runtime.c` part 3). `tex-prep-N`, `stamp-defer-N` (off), `tex-lazy` and the
background compile workers are pinned to E-cores, but they read title memory (hashing) more than they write
it, and `heap-scan-N`/`heap-publish` are not pinned (they inherit the creating guest thread's P-core mask):
no E-core writer of title heap lines is known. **Unproven**, see probe 2.

## 3. Candidate 1: write-combined / uncached title memory: ruled out by construction and by measurement

- `phys.shown.wc.bytes` (3.09 GB), `phys.aliased.wc.*` and `smaps.tN.wc.memfd_xmem.*` are the console's
  **classes** (`counters/memory.rs`: `XMemVirtualAlloc` protection bit 0x400 = write-combined, 0x200 =
  uncached, else cached), not host mappings. `xmem/mapping.rs` (and `windows_virtual.rs`: "write-combining
  and uncached are dropped too") never passes a WC/UC attribute; every title page is `mmap`
  `PROT_READ|PROT_WRITE`, `MAP_SHARED` memfd (`/memfd:victory-xmem`, 11.1 GB RSS at t40) or `MAP_PRIVATE|MAP_ANONYMOUS`
  (+ `MADV_HUGEPAGE` for committed >= 2 MiB, `VICTORY_HUGEPAGES=0` off). Linux gives such mappings
  write-back PAT. A userspace mapping can only be WC/UC if a driver maps it (`remap_pfn_range` with a
  non-WB pgprot: BAR mappings, `vkMapMemory` of device-local memory); the title's pages are never those.
- **The GPU import path does not change the CPU's view**: `VK_EXT_external_memory_host` import pins the pages
  (`get_user_pages`, `own.phys.pinned_bytes` 6.5 GB) and the GPU reads them over PCIe; the CPU mapping's PAT is
  untouched. I could not read `/sys/kernel/debug/x86/pat_memtype_list` (needs root) to confirm on the
  running system: probe 3.
- What the console does with those classes does not matter for the CPU side on our host: on Zen 2 a CPU read of
  a WC page is slow, here every class is a cached read. The `memory.rs` note measured 1.1 ns (sequential) /
  7.4 ns (random) for a 12-byte descriptor read from "wc" memory: a cached read.
- Micro-bench (part 2, 38 MiB and 512 MiB, 32-byte loads): memfd `MAP_SHARED` view, a second alias view of
  the same pages, anonymous memory and `MADV_HUGEPAGE` anonymous: **0.25-0.35 ns sequential, 1.5-1.7 ns random**,
  all within noise of each other; dependent pointer chase over 256 MiB: **memfd 144 ns, anon 141 ns, THP 142 ns
  per hop**. (This host has `transparent_hugepage/enabled=always` and `shmem_enabled=advise`, so the "anon 4K" rows
  are THP-backed too: the comparison that matters is memfd = 4 KiB pages against anonymous = 2 MiB pages, equal
  within 3 %.) A WC/UC mapping cannot be made without a device; the textbook figure is 100+ ns per uncached
  line, which is what 666 samples would look like if the descriptors were uncached, but a cached chain
  already explains the 110 ns per descriptor above.

## 4. Candidate 3: TLB pressure from 4 KiB pages

The title's memory is mostly 4 KiB shmem pages with many aliased views (`phys.aliased.wc.extra_views` 43,341).
Measured: dependent chase over 256 MiB, 4 KiB memfd vs 2 MiB THP anon: **144 vs 141 ns/hop** (earlier noisy
runs showed up to 25 % in THP's favour, then equal on a quiet core). The page-walk loads hit L2/L3 on
this CPU (STLB 2,048 entries x 4 KiB = 8 MiB reach). Not proven material. To see it live,
`smaps.tN.huge_kb` / `smaps.tN.memfd_xmem.huge_kb` (new this change: `AnonHugePages + ShmemPmdMapped +
FilePmdMapped` of the child's smaps) say how much of the title's data is 2 MiB mapped today (expect
`memfd_xmem.huge_kb` ~0: `shmem_enabled=advise` and nobody calls `madvise(MADV_HUGEPAGE)` on a memfd view). A
shmem THP experiment is risky (tile PROT_NONE traps and VRAM tiles work at 4 KiB, aliased views at page
granularity, `mprotect` splits PMDs); do it only if probe 4 shows a TLB stall.

## 5. Candidates 2, 4, 5: faults, HLE stubs, scheduling: all small

From w221 `perf crit`: faults on the path (`guest-11` 0.14 + `guest-2` 0.11 + job 0.08 + `guest-12` 0.08) =
**0.4 ms/frame** (mostly `fault.vram_tile.*` service remainders). HLE imports on the job threads' path: **0.39 ms/frame
in all** (`Sleep` 0.27, `__stdio_common_vsprintf` 0.06, `SetEvent`/`ReleaseSemaphore`/`WaitForSingleObject` 0.02
each); `sinf`/`cosf` do not appear (they are the title's own CRT, not an import). Scheduling: guest threads are
pinned to the P-core CPUs (`thread.rs` `pin_preferred_cpus`, `VICTORY_GUEST_PIN`; default all P logical CPUs,
`smt0` = one per core); `runnable` is 0.27 ms/frame of the 21.2. SMT contention would show as `run` (53 title
threads on 16 P logical CPUs): not measurable offline; `VICTORY_GUEST_PIN=smt0` exists as a diagnostic but the
standing rule is no A/B for scheduling tweaks (memory: agent-cpu-rule).
`blocked 6.83` of the title's time is not CPU: `vm_mmap_pgoff` stalls behind `lock.reg.remap` and the mmap lock
(see `mmap-lock-r2`).

## What to run (main agent)

1. **After merging this branch** (no warm needed, runtime only): the next critpath load with
   `--profile-threads guest-19,guest-23,guest-24,guest-25,guest-26,guest-27` (adds the four unsampled job
   threads; the sampler costs 7 % per thread). Expect `clzero.patched` ~5-30, `clzero.emulated` tiny and
   flat, no leaf samples at `+0x4e8aa70..afc` on `guest-19`, `job title run` down by up to ~1.7 ms. If
   `clzero.refused` is not 0, read `clzero.*` against `run-*.log`: the site is at a 16-byte boundary crossing or
   no room (`VICTORY_PATCH_CLZERO=0` is the A/B switch).
2. To test the "dirty lines from another core" idea for the descriptor loop, print each thread's
   `Cpus_allowed_list` and last `processor` (`/proc/<pid>/task/<tid>/stat` field 39; the soak already snapshots
   these) for `heap-scan-*`, `heap-publish`, `tex-prep-*`, `stamp-defer-*`: any writer of title heap lines on an
   E-core costs a P-core reader ~150-220 ns a line.
3. As root once: `cat /sys/kernel/debug/x86/pat_memtype_list | rg -c write-combining` during a load; expect
   no entry inside the title's memfd/anonymous ranges (the only WC entries should be the driver's BAR/GPU memory).
4. Read `smaps.tN.memfd_xmem.huge_kb` and perf's dTLB-miss rate (`perf stat -e dTLB-load-misses` is blocked by
   `perf_event_paranoid=2` for other processes but works on a child; or the soak's sampler) before any
   shmem-THP work.

## Files

- `crates/victory-loader/src/linux/emulate_clzero.rs` (+ `emulate_clzero_tests.rs`): loop parser (moved from
  `emulate.rs`), whole-loop emulation, stub, region allocator, counters.
- `crates/victory-loader/src/linux/emulate_patch.rs`: `patch_code` (generic), `is_patched`, `in_code`.
- `crates/victory-loader/src/linux/emulate.rs`: the clzero arm calls the new module; stale-fetch guard;
  tests moved to `emulate_tests.rs` (file 801 -> 322 lines).
- `crates/victory-gpu/src/counters/{smaps,dump,winws}.rs`: `smaps.tN.huge_kb`, `smaps.tN.memfd_xmem.huge_kb`.
- `crates/victory-hle/src/modules/xmem/portable_alias.rs`: registers the `clzero.*` counters.
- `scripts/microbench/title_runtime.c`: the three micro-benchmarks (`gcc -O2 -mavx2 -pthread`).
