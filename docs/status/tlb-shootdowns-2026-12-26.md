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
