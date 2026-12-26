# Hot tables on 2 MiB pages, `VICTORY_HUGE_TABLES=1` (2026-12-26)

Off by default, runtime, no warm. Bench and unit tests only: never run with the title.

## What finished runs hold (measured, `smaps.t60.*`)

| run | RSS | on 2 MiB entries | of it XMem memfd |
|---|---|---|---|
| w348 | 24.4 GiB | 874 MiB | 558 MiB |
| w354 | 24.6 GiB | 652 MiB | 362 MiB |
| w357 | 21.1 GiB | 58 MiB | 52 MiB |
| w358 | 20.3 GiB | 86 MiB | 66 MiB |
| w359 | 23.9 GiB | 156 MiB | 70 MiB |
| w360 | 25.0 GiB | 34 MiB | 30 MiB |

(RSS counts aliased memfd views twice.) So 0.1-3.5 % is huge, and how much differs by run: the machine has few free 2 MiB blocks.

## Why (proved from the code and `profile-maps.txt`)

- The advice is given at `mmap`, before the first touch. What fails is alignment, and the supply of free blocks.
- w360: 18.9 GiB of memfd views have address = file offset modulo 2 MiB, 16.3 GiB do not and can never have a 2 MiB entry. Arenas are
  placed on 64 KiB (`range::mmap_in_range`), for example 0x732d500000, 2.2 GiB. 64 KiB scatter maps and tile `mprotect`s split the rest.
- Our own arrays come from mimalloc without advice; the statics are `.bss`, 66 MiB of which ~10 MiB is resident.
- The title's 32-bit arena is one memfd in five views. The descriptor heap 0xf4700000..0xf6d00000 (which holds the root tables) is
  congruent; its 1 MiB piece at 0xf5100000 had no advice (under 2 MiB), which split the block of the root tables at
  0xf5100000/0xf511de00. 0xf6d00000..0x100000000 (147 MiB) is 1 MiB off and cannot be huge.
