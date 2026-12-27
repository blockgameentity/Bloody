# The kernel interrupts every core of the game 1 to 4 million times a second (2026-12-26)

**Seen.** `VICTORY_HOOK_PMC=1` (w365): 17-20 % of the on-CPU time of the recording threads is in the kernel, the same share in every
span, the title's own code included. So it is no call of ours: something interrupts them all.

**What.** During w366 (`/proc/interrupts`, `/proc/vmstat`, whole machine, 5 s to 20 s samples):

| pages moved /s | could not be moved /s | TLB interrupts /s | per page tried |
|---|---|---|---|
| 9.7 k | 87 k | 1.41 M | 14.5 |
| 28.5 k | 268 k | 4.02 M | 13.6 |
| 8.5 k | 160 k | 2.33 M | 13.8 |
| 2.1 k | 65 k | 0.87 M | 12.9 |

The kernel compacts memory (`compact_migrate_scanned` 125 k to 442 k/s, about half of it by `kcompactd0`). It unmaps a page of the title,
interrupts every core that runs the process so that it drops its translation, finds that the graphics driver has pinned the page
(`VK_EXT_external_memory_host`: most of the title's memory), and puts it back. Up to 10 tries a page.
Each interrupt costs the core it hits, and the translations dropped have to be walked again (w365: 52 walks a `table_stamp`, 13-17 % of cycles in walks).

**Who asks.** 120-310 huge-page faults a second are refused (`thp_fault_fallback`): `transparent_hugepage/enabled` is `always`, `defrag` is
`defer+madvise`, and we advise huge pages on the title's memory. Of 13 GiB the run had 0.1 GiB in huge pages (w361). Which share of the refusals is the
game's own and which other programs' is **not known** yet.

**Switch.** `VICTORY_NO_THP=1` (off, runtime, no warm, flips inside a load: `--ab-switches VICTORY_NO_THP=1 --ab-switch-block 60 --ab-switch-settle 8`): the
process tells the kernel to look for no huge pages (`PR_SET_THP_DISABLE`), and our advice on the title's memory is left out. With
`VICTORY_HUGE_TABLES=1` only the blocks advised for the tables stay (`PR_THP_DISABLE_EXCEPT_ADVISED`, Linux 6.18).
Read `perf memory ... pages/s could not be moved | ... M TLB interrupts/s` (new in every report).

## w370: flipped inside one load (paired, 16 cycles)

`VICTORY_NO_THP=1`: frame -1.6 % [-7.9, +5.1], title and hooks 0: not told apart. In its blocks failed page moves halve (87k -> 44k a second) but the interrupts
only fall from ~1.1 to 0.8-1.0 M a second, and the blocks of the other arm (no change to huge pages) read the same 0.8-1.0 M. Other programs ask for huge pages too, and
the machine had 27 GiB in swap. It stays off. What would answer the question for good is the whole machine without huge-page faults, which needs root:
`echo madvise > /sys/kernel/mm/transparent_hugepage/enabled`.

## Who asks (2026-12-27, agent 402): `kcompactd` moves the pages; who wakes it in the world is only partly proved

**Read beside w417 (its world, 5 s samples, no load of our own):**

| | in the world | at boot |
|---|---|---|
| CPU of `kcompactd0` | 266 to 790 ms a second | 429 to 736 |
| pages that could not be moved | 58 k to 329 k a second | 202 k to 420 k |
| TLB interrupts | 0.64 to 4.76 M a second | 2.0 to 3.9 M |
| direct compactions (all programs) | 0 to 70 a second | 5 to 84 |
| huge pages refused, anonymous first touch | 93 to 256 a second | 119 to 826 |
| huge pages refused, memfd | 0 | 4 to 118 |
| huge pages given | 0 to 2 a second | 0 |

In five of the ten world samples there was no direct compaction to speak of (0 to 8 a second) and the interrupts went on at 0.6 to 1.3 M.
The game's own cgroup lost 0.5 to 14 ms a second to memory, far too little for that many failed moves.

**Stand-alone programs, each in a cgroup of its own** (`own stall` = time its threads stood in direct compaction or reclaim; median of 3 rounds;
the machine's counters are too noisy beside other agents' builds to charge to one case):

| suspect | own stall, ms/s | note |
|---|---|---|
| (a) `pread` of a pack, 256 KiB, `WILLNEED` / `RANDOM` / 16 KiB / `O_DIRECT` | 0 / 0 / 0 / 0 | btrfs, this kernel without large folios for it |
| (b) memfd, populate / `fallocate` | 0 / 0 | |
| (b) memfd with `MADV_HUGEPAGE`, populate | **87 to 120** | 200-300 MB/s against 970 without the advice, 4 times the CPU |
| (c) anonymous / with `PR_SET_THP_DISABLE` / `MADV_NOHUGEPAGE` | 0 / 0 / 0 | plain anonymous memory does not stall; by the source it wakes `kcompactd` and goes on |
| (c) anonymous with `MADV_HUGEPAGE` | **78** | |
| (c) thread stacks, `malloc` | 0, 0 | |
| (d) pipes of 1 MiB, unix sockets, io_uring rings | 0, 0, 0 | |

**Why the title's pages in particular** (read in `mm/compaction.c`, v7.3): `isolate_migratepages_block` leaves out a page with more
references than mappings only `if (!mapping && ...)`, that is where it is anonymous. The title's memory is memfd, which has a mapping, so a pinned
page is isolated, unmapped (the interrupts), found pinned and put back. `mlock` does not help: `compact_unevictable_allowed` is 1.
There is no flag a program can set on a memfd to be left out.

**What it costs a frame is still not known.** w417 and w418 ran the same locked cutscene with different interrupt rates. At presents 825 to 1124
(2.1-2.9 M against 0.5-1.1 M a second) title + hooks on the critical path took 1.5 to 7 ms more with more interrupts, but at 1350 to 1424,
where both had 0.05 M, they differ by 7 ms too: noise of that size. w370 (paired) did not tell the frame apart either.

**The switch now:** `VICTORY_NO_THP=world` (off) stops the game's asking at the first world frame, when requests are refused anyway (93-256 a second against
0-2 given), and keeps the huge pages the boot got (600-900 MiB, `smaps.t<N>.huge_kb`). It stays off because the only paired run shows no gain in the frame, and the game is
not the only one who asks: T3 Code's server took 45 k to 90 k faults a second beside w418. `perf memory   compaction` now shows `kcompactd`'s CPU and the refusals.

**The machine-wide cure needs root and is the user's decision:** `echo madvise > /sys/kernel/mm/transparent_hugepage/enabled`. No program's plain first touch then
wakes `kcompactd`; what is advised still asks. If the interrupts stay, the asker is something else (below).

**Who wakes `kcompactd`** (no game running, 3 rounds of 3 s, medians of the whole machine a second):

| case | anonymous refused | direct compactions | pages not moved | `kcompactd` ms/s |
|---|---|---|---|---|
| nothing | 317 | 0 | 5 | 13 |
| one plain mapping emptied and touched again | 662 | 0 | 9 | 29 |
| the same, `PR_SET_THP_DISABLE` | 355 | 0 | 1,023 | 81 |
| anonymous, advised | 349 | 162 | 6,224 | **329** |
| memfd, advised | 225 (and 70 files) | 66 | 4,034 | **293** |
| memfd, advised, `PR_SET_THP_DISABLE` | 373 | 0 | 499 | 63 |

Proved: advised memory drives it, and the process switch ends that, for advised memfd too. **Not proved:** that plain refused faults keep it at 266-851 ms/s
in the world. Here 345 more of them a second cost it 16 ms, inside the noise (the third row had none and read more); the game's machine is fuller and more
fragmented, which this does not copy. In half the world samples there was next to no direct compaction, so advised memory is not the asker there.
Left as candidates: plain refusals on a full machine, `kswapd` after a failed high-order request, and high-order requests of the graphics driver, which cannot be tested without the GPU.
