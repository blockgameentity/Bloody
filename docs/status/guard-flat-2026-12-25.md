# The guard's answer is one word, and loads are as wide as their alignment (2026-12-25)

Follows `guard-dir-2026-12-25.md`. Found by reading the driver's machine code of five top kernels (`scripts/sass`) against the
same kernels without a guard (`VICTORY_PTR_CHECK=0`, offline only): the directory build still paid 13-31 % of the longest path.

| switch (all keyed, all on by default) | what changes | off |
|---|---|---|
| `VICTORY_GUARD_FLAT` | one `u32` per 64 KiB page of the first 64 GiB: bytes to the end of its range | `=0`: hot ranges, bucket cell, search |
| `VICTORY_WIDE_LOADS` | descriptor records and constant-buffer rows are read 16 bytes an instruction | `=0`: `Aligned 4` |
| `VICTORY_ELEMS_DIV` | (off) an indexed load is checked by `(index + 1) * stride <= len`, not `index < len / stride` | `=1`: the division |

## The flat table (`victory_shader::guard_flat`, `emitter/ptr_flat.rs`)

`reach(addr) = max(word - addr % 64 KiB, 0)`. One load, no registers held for hot ranges, no search. The table is changed in place, each word once
and with its final value: a word is a whole answer, and memory is freed only after a publish without its range and the end of
every submission issued before it. A range that starts inside a page loses its bytes up to the next page (none does on a load;
the host warns once), one past 64 GiB is refused, and so is an access more than 2 GiB past its pointer.

Two details of NVIDIA's compiler decide its cost:

- the table must lie within 8 MiB of the header, the reach of a load's immediate offset, or each lookup adds it in two instructions;
- `max(word, low) - low` is recognised as a saturating subtraction and made of eight 64-bit instructions. The signed form is two.

## Wide loads (`emitter/wide_loads.rs`)

Hand-made modules: two `uvec4` reads are eight `LDG` at `Aligned 4` and two `LDG.128` at `Aligned 16`; `readonly`, `restrict` and the memory
model change nothing. Records are 32 bytes on 32. A constant buffer is on 16 (D3D12: 256; all the views stamped with
a 16-byte stride in the dumps of w243 and w251 are), and the container names its table slots. The address is rounded down first, so a broken promise reads
wrong words and cannot fault; `create_cbv` warns once if one is off a row.

## Measured offline

Longest path through the driver's machine code, instructions:

| kernel | directory build | flat, 24 MiB off, unsigned | + near, signed, no division | + wide loads | no guard at all (before the last two columns' other savings) |
|---|---|---|---|---|---|
| `225f7456` TAA2_Resolve | 3638 | 3181 | 3129 | 3064 | 3083 |
| `5f4a8014` FinalGather | 6077 | 4663 | 4408 | 4377 | 4705 |
| `8a807bf7` GenerateMaterialMasks | 6904 | 5382 | 5139 | 5193 | 5393 |
| `8c496945` TemporalResolve | 4373 | 3317 | 3199 | 3164 | 3025 |
| `b2c93c42` shadow masks | 13969 | 11546 | 11078 | 11060 | 10854 |

G21 (seven small kernels, us per dispatch, a table like a live load's, hit and miss now alike):
directory, miss: 1.66 1.63 0.95 2.81 2.56 3.49 6.58; flat: 1.28 1.28 0.95 2.28 2.17 3.05 6.00; final: 1.28 1.28 0.95 2.18 2.00 2.94 5.83.

Wide loads take 14-23 % of the load instructions out of the five big kernels (`225f7456`: 225 -> 181) and change neither their path nor the
small kernels' time beyond noise: kept because they cost nothing, no gain is claimed.

## The first warm crashed the driver's compiler: our bug

The warm for w274 ended with SIGSEGV in `libnvidia-gpucomp` on every try. Three of the 28 pipelines in flight did it alone, all quad-masked
twins (`9e93b8cb9fa4a3a8` masks 7 and 8, `6962456be98f6e75` mask 4). `quad_mask_spirv::masked` splits the entry block for its test and left
phis naming the old block as their predecessor: an invalid module (`spirv-val`: "is not a predecessor"). The old guard always ended the entry block
with a branch of its own, so no phi ever came from it. Fixed: such a phi now names the block the mask rejoins. All 28 compile; 1,004 rewrites
of 502 cached pixel shaders validate. A compiler crash is worth a `spirv-val` of the module *as the driver gets it* before anything else.
`warm-inflight.txt` beside the built index lists what a warm is compiling; `scripts/warmd` prints it after a crash.

## w274: 31 % faster because the world was gone

w274 (25.2 fps, -31 % against w270 at the same scene) is void. Its picture held eyes and a few props; the G-buffer at 100 s covered 5.8 %
(w272: 88 %). The flat table answers for the first 64 GiB of device addresses, and the sparse window (512 GiB from `0x5e_fdfe0000`, where every
VRAM tile is shown) lies past it, so all of it read 0. The warning that said so was printed once, as a warning; it is an error now. The offline
tests had no pointer past the top except one that asserted the refusal.

Fixed: the window needs no table (unbound pages read 0, `residencyNonResidentStrict`). The header's word at +56 names it; an address whose high
dword is one of the window's reaches as far as any access goes, with no table read. The buffer has 4 GiB + 1 MiB never bound after the window, so an
access from its last bytes ends inside the buffer, and the window starts on a 4 GiB boundary of the buffer (`lead`, added at the one bind call and
in `buffer_info`), so the test is one 32-bit subtraction and one compare. With a 64-bit subtraction instead the longest paths were 3423 5544 6337
3912 13046; as built: 3341 4543 5261 3204 11164 (TAA, FinalGather, MaterialMasks, TemporalResolve, ShadowMasks).

## w275, live: the picture is whole, 12.9 % below w270 at the same scene

G-buffer 88 %, lit 94 %, final 89 % at 100 s (w272: 88, 95, 88), same shot by eye; no Xid, 0 refused, no "refuses" line. `scene-diff` against w270:
w272 -7.3 %, w273 -9.2 %, w275 -12.9 % (quartiles -16.8 .. -6.4). Against the directory build that is 4-6 %, at the edge of the noise of single
loads. 21.0 fps, 47.5 ms on the critical path (GPU wait 14.8, job hooks 18.5, title 8.7), GPU 42.0 ms/frame at 84 % busy; 3.1 GB of the game was
in swap, so its fps is not comparable with other days.
