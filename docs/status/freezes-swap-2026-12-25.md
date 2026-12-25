# The freezes were memory shortage (w296..w299, 2026-12-25)

**What was wrong.** The game's job held 21 GB at 90 s: 10.9 GB title memory pinned by our imports, 6.4 GB anonymous (mostly the driver's
pipeline code, cold) and 3.6 GB *kernel* memory. 2.7 GB of that last part was compressed swap: 3.7 GB swapped out took 2.7 GB of RAM (zswap),
so swapping gained 1 GB, and `MemorySwapMax=4G` was reached. The kernel then had nothing left to evict and stopped the game's threads while it
looked (w297: 10,632 reclaim stalls; tile readbacks waiting in `shmem_file_write_iter` / `shmem_file_llseek`, 5 of the 8.9 s of freezes).

**Second cause, ours:** the soak read `smaps_rollup` every second near its ceiling, 250-400 ms each with the address-space lock held. It now
reads the job's cgroup (`victory_core::job_memory`).

**Fix:** `scripts/heavy` gives the slice 10 GB of swap (`HEAVY_SWAP`) and keeps none of it compressed in RAM (`HEAVY_ZSWAP=0`).

| | w290 | w297 (soak fix) | w298 (census) | w299 (swap to disk) |
|---|---|---|---|---|
| stretches >= 50 ms on the critical path | 34 | 44 | 4 | 8 |
| their share of the path | 7.0 % | 14.8 % | 1.7 % | 3.1 % |
| reclaim stalls | 3,730 | 10,632 | 3,259 | 212 |
| cgroup kernel memory at the end | 3.3 GB | 3.6 GB | 3.6 GB | 0.7 GB |
| fps steady | 26.2 | 23.5 | 26.3 | 27.5 |

One load each. At the same scene w299 is 3 % slower than w290 and 4 % faster than w297: noise. No Xid, pictures as before.

**Who uses the pinned pages** (`VICTORY_PHYS_ZERO_CENSUS=1`, now also `smaps.t<N>.chunks.use.*` and `idle_<N>m.*`; w298 at 90 s, of 10.1 GB):
3.6 GB no sampled shader, import or texture build ever touched (1.4 GB of it all zero), 2.2 GB only sources of textures already uploaded, 0.33 GB
only render targets, 0.57 GB only stale copies of VRAM tiles. So `VICTORY_PHYS_SKIP_RT` could return at most 0.33 GB: not worth a load. Imports of
2 / 8 / 64 MiB on demand would leave 3.2 / 2.5 / 1.2 GB unpinned, 1.7 / 1.4 / 0.5 GB of that never resident. Not done: with swap fixed it buys no speed.
