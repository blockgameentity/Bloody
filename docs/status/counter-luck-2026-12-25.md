# Counters that lost their place in video memory, and what system memory costs a kernel (2026-12-25)

## The luck of a run

`=1` marks per kernel, w303 against w301, w304 and w305 (same build but for docs and gates):

| kernel | w301 | w303 | w304 | w305 |
|---|---|---|---|---|
| `151fe94a` EvaluateRayRequests_RayBinning | 66 us | **2,502** | 82 | 78 |
| `993228c8` ClusterLightsWorldSpace | 20 | **966** | 21 | 21 |
| `6397c5b9` GenerateRayBins | 34 | **331** | 35 | 36 |

3.7 ms a frame. The 480-byte counters (`0x734ec8fcd0`, `0x734e7cf6a0`) had been in video memory and went home:

1. Once in a run every word of the host copy changes (w296, w298, w300, w303). Who writes it is not known: a clear by the CPU or a list with the old
   address. More than 64 changed runs meant "home, banned 4 s".
2. After the ban the range moved back **at once** if the watch happened to be armed for another range. The lists on their way had not been looked at,
   added to the old copy, and 295 ms later it went home again; four strikes = for the run.
3. The table of watched ranges held 512 and never gave one up. It was full in 8 of 9 runs (arena ranges at new addresses), and a range not in it cannot move.

**Changed** (`vram_shadow/counters.rs`, `edge.rs`; runtime, no warm): a range moves only when its lists were looked at for a second without a
break (`vram_shadow.shared.early` counts the moves put off); a full table drops its oldest ranges that have no shadow (`.evicted`); a small shadow takes over a
rewritten host copy whatever the number of changed runs (8 times at most, then home as before). `05a5cd9c`, `0e1636ad`, `4641096a` and `6336e4df` got trapped
shadows for their 16..256 KiB lists (w305: `6336e4df` 278 us a frame, was 419 and 468).

**w306** (`submit` marks, all of it): 29.4 fps, 34.4 ms/frame, GPU 29.0 ms; at the same scene -8.7 % against w302, -4.5 % against w299. No counter
was banned by a rewrite; no Xid. One load.

## Gate G29: constants in system memory cost nothing

Kernels that read 6 KiB of constants, 1 to 57,600 groups: 0.2 to 1 us a dispatch more from system memory, up to 5 us for 64 groups with 64 dependent
loads. The GPU caches them. So **no video-memory mirrors of the constant buffers** that nearly every heavy kernel reads from the host
(3,072 B at `0x734c42eb00`, 4,100 B at `0x734da93000`, ...). Reads spread over 2 MiB do cost: +25 us at 64 groups, +104 at 2,560, +178 at 57,600.
What is worth moving is GPU-*written* host ranges and the 2 MiB instance buffers.

## Gate G24: the title's heap cannot live in video memory

First run of it: a 2,304 MiB placed map works (BAR1 +4.6 GiB of 32), the CPU writes 6.6 to 10.8 GB/s, but reads 55 MB/s (memcpy) or 79 (movntdqa), a `lock add` takes 25 us,
`process_vm_readv` answers EFAULT, and sparse buffers refuse the ReBAR memory type. By the plan's own criteria (`placed-title-2026-12-22.md`) that is a no.

## Do not

`VICTORY_PLACEMENT_KERNELS=name:cs_` on a load: 4 GB of log, and the soak ran past its limit reading it (w305).
