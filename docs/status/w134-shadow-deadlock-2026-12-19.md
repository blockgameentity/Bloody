# VRAM shadows: the watchdog deaths were a self-deadlock on `REG` (w133, w134, 2026-12-19)

Runs: `target/loop/w133-census` (two shadow sides, census on), `target/loop/w134-shadow` (plain, shadow,
shadow+SMALL+MIN_KIB=128, plain; `--dump-at 66`). The machine was loaded by another project's builds (load 20-37), so
fps is noisy: the two plain sides of w134 read 5.52 / 4.92 fps and GPU 93 / 111 ms/frame.

## Cause

Every shadow side since w131 ended on the title's 30 s hang watchdog with a shadow op "still waiting" in
`ReadbackWrite` (w132). With the demote's later steps named (`Unprotect`, `Unlist`, `Retire`) and a thread census
(`vram_shadow/wchan.rs`: each thread's `wchan`, state and syscall once a mark is open 3 s), w133 showed:

- `guest-19` parked in `Unlist` of a straddle demote; every other shadow op queued behind it in `Unlist`/`GateWait`.
- All 170 threads in `__futex_wait` or sleeps: no thread in `mprotect`/`mmap`, no `rwsem` wait. Not the kernel lock.

`check_view` and `on_remapped` demoted inside `if let Some(sh) = REG.lock().by_id.get(&id).cloned() { ... }`. The
guard lives through the whole `if let` body (edition 2024 too), and `demote` takes `REG` again to unlist the shadow:
a parking_lot mutex is not reentrant, so the thread parked on itself. Fixed in `2115add3` (`shadow(id)` releases
`REG` before the caller goes on).

## After the fix (w134)

| side | steady fps | GPU ms/frame | GatherCopy ms/frame | host read / write MB/frame | lit / final |
|---|---|---|---|---|---|
| 0 plain | 5.52 | 93.2 | 7.1 | 439 / 235 | 91 % / 89 % |
| 1 `VICTORY_VRAM_SHADOW=1` | 5.33 | 109.7 | 9.6 | 516 / 111 | 91 % / 89 % |
| 2 shadow + SMALL + MIN_KIB=128 | 1.37 | 151.6 | - | 146 / 36 | 91 % / 89 % |
| 3 plain | 4.92 | 111.3 | 7.3 | - | 91 % / 89 % |

- Side 1 ran the full 80 s: 74 shadows made, 59 live (317 MB), 0 lost, 0 abandoned, picture unchanged. Host writes
  halved, but GPU time did not fall (inside the plain sides' own 18 ms spread). Shadows stay off.
- Side 2 collapsed on the CPU: `execute 462 ms/frame (xqueue-release 378)`, the same shape as w132's
  `VICTORY_QUEUE_OVERLAP=8` side (execute 262, stamp 1691). Being looked at (queue agent).
- The host bytes that matter are `not_promoted` (396 MB read, 226 MB written per frame in plain side 0), not the
  seam pages the shadows cover.
