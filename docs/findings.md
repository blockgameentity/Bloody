# What was learned on the RX 7900 XTX (2026-11-23 to 2026-11-25)

One PC: i9-12900K (8 fast cores, 8 slow ones, 24 threads), 64 GB, Radeon RX 7900 XTX
24 GB, Windows 11, 1440p, Series X profile. Figures are of diagnostics builds with a
screenshot a second. Scenes are not the same from run to run, so read differences
under about 5 % as nothing. What a switch does is in the comment where it is read.

## Where a frame goes

Median of whole runs, same part of the prologue: 280 ms, then 124, 103, 75, now 46-65.
On the water (first boat mission) 46-53 ms.

The title needs 33 ms. Of a 55 ms frame on the water:

- **The thread that prepares submissions: 48 ms.** It is the wall. Steps of the lists
  18 (refreshes of host copies 10), steps done on the card 7, waiting for descriptor
  records 6, asking the write watch 5, copies in the card's memory 4, the title's bytes
  under shader writes 4.
- **The card: about 41 ms busy**, the next wall.
- **List calls: 36,000 a frame, 230 ms of work** spread over eight threads. In a street
  chase 67,000 calls and 430 ms.
- Descriptor records copied as plain bytes: 400,000 slots looked at, 40,000 mirrored a
  frame, most of them empty.
- Landing what shaders wrote: 16 MB a frame put as dwords, on a thread of its own.

## The one idea behind most of it

On the console the CPU and the graphics processor share memory. Here they do not, so
everything one writes and the other reads must be noticed and moved. Every large cost
is one of four: **noticing** writes of the title (write watch, guards), **noticing**
writes of shaders (hashes on the card, compares on the CPU), **moving** them, and
**waiting** until an order is safe. Gains came from making each of them narrower
(dwords, not pages), wider (threads, AVX2) or later (on the card, behind the frame),
in that order of size:

| What | Frame before | after |
|---|---|---|
| Descriptor records of draws' tables left to the draws | 280 ms | about 124 |
| Our hash passes over card copies, 64 threads a piece | card 79 ms | 66 |
| Preparing on a thread of its own, refreshes and records spread | 103 | 75 |
| List calls written down and translated by eight threads (`VICTORY_THIN`) | 75 | 68 |
| Submissions joined, card steps, textures sent ahead | 68 | about 63 |
| Title bytes under shader writes compared with AVX2 on six threads | 14 ms of it | 4-7 |
| Stores into guarded memory looked at first, fewer guards reset | 69 ms of threads' time | about 6 |

(Each figure is from the run in which it was measured; they overlap and do not add up.)

## Faults found, and what they were

- **Boats sank, the sea plane went under.** The ocean's height and displacement maps are
  textures that compute passes write and the title's physics sample on the CPU. They were
  never brought back to title memory. Fixed by Geckomacabre's read-back as merged in
  fxceless/victory-fork f5c03f3b; on by default here (`VICTORY_TEXTURE_BACK=0`: off).
  With it the boat stays up through a whole run; without it sank in every one.
- **A device loss about every 16 minutes**: a page fault inside a texture made in the same
  tenth of a second. A slot showed it before its upload had run.
  `VICTORY_SHOW_AFTER=1`; none in the sessions since (likely fixed, not proven).
- **A rare lost write** (6 of 200 runs of a stress test): a view was mapped between our
  look at its guards and our lock, and views were opened one after another. None in 603
  runs after.
- **Blocky patches**: indirect dispatches cut at 65,535 groups.
- **Square holes and dashed edges in shadows**: pixel shaders that read their quad's
  neighbours with wave reads; on AMD helper lanes take no part in them.
- **Cube reflections too blurred, wrong materials**: DXIL's `Log` is base 2, and
  normalized buffer codes were one step off.
- **Every ray missed**: the dispatch flag that says counts are threads, not groups.

## Measured and not worth it

- Unordered early pipelines for everything (AMD's compiler crashed).
- Series S profile, smaller textures, a second drawing queue, `ASYNC_SUBMIT` off.
- Mapping pages on sixteen threads: no more pages mapped, frames longer.
- Scalar buffer loads four dwords a call (`VICTORY_SHADER_OPT=127`): no gain on this card.
- Wave sizes, fused multiply-adds, fast reciprocals, raw picked buffers, leaving out
  barriers: nothing to 0.1 ms each. Exact RDNA float rules (`VICTORY_RDNA_FLOAT`): 0.8 ms.
- Running the console's shader code natively on the card: the Windows driver takes no raw
  code, the two generations differ, and a Vulkan host layer ends at the same compiler. What
  is left to gain from shader code was guessed at under 1 ms.
- An on-screen panel of numbers (`VICTORY_PANEL`): it helps finding where a frame goes but
  costs some, so it is off and F3 shows it.

## What is next

1. The preparing thread: split what one submission does over two threads in a row; ask
   for the next submission while this one is sent; view the card's own buffers where fills
   copy them now.
2. The card: small buffers' copies in its own memory (`VICTORY_CARD_BUFFERS_MIN_KB=64`,
   after fxceless c36971b2; not measured here yet), and the passes that run for nothing
   without rays.
3. Stalls: 270-660 s of a session were full of frames over 200 ms, almost all while new
   pipelines were made. `victory warm`, and a quarter of the workers for the slow ones.
4. Outdoor flicker: suspected to be one bad indirect record that uses up its list's
   budget, so that every later draw of it is empty. The log's frame line counts them;
   `VICTORY_INDIRECT_REST=0` is the experiment.
5. Memory, 40-46 GB private: lists' allocators 9 GB, windows 7, uploads 4
   (`VICTORY_MEMORY_MAP=1` lists it).

## The other repositories, compared

Read up to 2026-11-25: Marvisak/VIctory, fxceless/victory-fork, DexNom/VIctory,
Belobug/VIctory-Belobug-AMD, FQY55kai/ZJOU-VICTORY. What was taken is in the history,
each commit naming its source. In short:

- Marvisak's commits hardly apply any more; nearly all of what they fix is here, often
  another way. Taken: nearest normalized codes, d16 views, shader model flags.
- fxceless: the base. Newest taken: texture read-back, small buffers on the card, hashes
  over a buffer's own bytes.
- DexNom: thread counts of ray dispatches, cube gradients, joined sparse ranges.
- Belobug: pipeline workers for screen passes, the ambient stand-in's idea, pipeline and
  constant buffer bookkeeping (romainhedouin).
- ZJOU: render targets not set again; some shader corrections are being looked at.

# What was learned on an RTX 5070 Ti Laptop (2026-11-27 to 2026-11-28)

One PC: i9-14900HX, 32 GB, RTX 5070 Ti Laptop 12 GB, Windows 11 26100, Series X profile
(and Series S for the DLSS runs), release and diagnostics builds. Windows are aligned by
index and kept only where `draws/frame` agrees within 5 %, and medians are used, never
means — the same run's own fps average has read 7.76 where its median read 2.44.

## Where a frame goes here

Series X, in the world: **383-410 ms median**. Of it, `preparing` on the submitting thread
161-375 ms, the card 177-290 ms, copying back 57-85 ms, and the three overlap.

Inside `preparing`, the largest single item is a settle waiting for the card — **226-326 ms**
— and a microsecond breakdown by what was read (added while measuring this) shows it is
**all one thing: a fill of upload memory**. The blame line then names the blocker: a fill of
`0x20` bytes waits for shader writes declared over `0x11600000+0xae00000` — 174 MB. That
range is the view's own extent (`descriptor/host.rs` `buffer_copy`), not an over-wide guess,
so tightening it is not available; `VICTORY_ROOT_UAV_MB` only bounds the root path and
changes nothing here (310.5 / 334.5 / 341.8 ms at default / 4 MB / 1 MB).

`card_steps.rs` describes the same phenomenon from the AMD side (a 480-byte constant buffer
waiting on eleven skinning dispatches that write through one 174 MB heap view).
`VICTORY_FILL_TITLE=1` moves the wait — read-wait 310 -> 226 ms and preparing 236 -> 117 ms
— but the frame median stays at 404 ms: the buckets trade places.

## Five things that did not move this frame, and the numbers

Each of these shortens work the frame does not wait on here. Reporting them so the next
person does not spend the days again:

| What was tried | What it changed | Frame |
|---|---|---|
| Leaving both shadow masks out | GPU -44 ms, fps 5.02 -> 6.46 | interiors and hair go dark, so not a fix |
| Halving the non-hair mask's dispatch | nothing measurable | the switch was not reaching that pass (indirect), retracted |
| Another branch's pipeline group (`-Fast`) | GPU -21 % (389 -> 308 ms) | 2.40 -> 2.40 fps |
| Striping the mapping lock, 4 stripes | GPU -24 %, and submit lock wait 202 -> 23 ms | 2.44 -> 2.36 fps; the win is only in **loading** frames: 499 -> 258 ms |
| DLSS Super Resolution, once the files were complete | 1.00 upscalings a frame, 375 done, none failed | 400 ms against 399 without it |
| The title's own upscaler set lower (`fsrQuality` 2 -> 4) | internal resolution clearly lower | 406 ms against 400 |

The last two make the point best: **lowering what the card renders changes nothing**, so
this frame is not limited by pixel work, and the `on the GPU` figure is not pure execution
time either — it moves with the queue.

## Faults found

- **No DLSS at all, for days, without a word.** `victory.exe upscaler-check` said
  "DLSS NOT supported ... feature missing" against a Streamline folder that had
  `sl.dlss_g.dll` but no `sl.dlss.dll` or `nvngx_dlss.dll`. `victory.exe get-dlss` fixed it
  and the same check then said "DLSS supported, frame generation supported". Worth having
  the check say which file is missing, not just which feature.
- **A MiB count that wrapped.** `VICTORY_UPLOAD_QUEUE` parsed a MiB count with
  `mebibytes << 20`, so a large enough setting became a small gate. `checked_mul` now, with a
  test, found by ANDREANIADS reading the pull request.
- **A pad that was never there.** The title's XInput slot asked the system `XInputGetState`,
  which answers 1167 on all four slots for a GameInput synthetic pad; loading
  `Microsoft GameInput\x64\XInput1_3.dll` first makes the pad appear.

## The one lever left

Since neither GPU work nor internal resolution moves the frame, what is left is the
submission pipeline itself: every submission is prepared, sent, waited for and copied back
before the next is looked at (`VICTORY_LATE_WAIT` off by default, and its two stages moved
preparing 105 -> 69 ms while the frame stayed put). Two frames in flight end to end —
`settle`, the relay that lands flights, `copied_read`, the queue behind — is the next thing
worth measuring, and the only one of these that can plausibly reach 15 fps at Series X.

# What was learned on an RTX 5080 (2026-11-27)

One PC: Ryzen 9 9950X3D (16 cores, 32 threads), 64 GB, RTX 5080 16 GB (driver 621.24),
Windows 11 26300, NVMe SSD. Series X profile, 2560x1440 output, DLSS Performance, frame
generation off, diagnostics build at `df2daaf`, pipelines made ahead with `victory warm`.
Two runs over the same stretch of the title, from the same save: the cutscenes of Lucia's
arrest, the café and the prison interview, then Jason's introduction on the boat and a
minute standing still on it. Run A with the launcher's settings, run B the same plus
`VICTORY_BVH_BUILDER=1` (and `VICTORY_BVH_TRACE=1`). Figures are the log's ten-second lines;
"steady" is the last 70 s of each run, on the boat, where `draws/frame` agrees within 5 %.

## Without the builder: the card waits for us

| Run A | Median of the run | Steady (boat) |
|---|---|---|
| Frames a second | 35.2 (p10 26.1, p90 45.2) | 34-38 |
| Frame | 28.4 ms | 26-29 ms |
| `preparing` | 21.1 ms | 20-22 ms |
| The card busy, by its own clock | 71 % | 68-87 % |
| Draws dropped without a host pipeline | 127 a frame | 80-90 |

The card is idle 8-9 ms of a frame, and the log names that time as "while the submitting
thread was working (the card idle behind us)". On this card the frame is the submitting
thread's, as on the 7900 XTX.

## With the builder: the cost is on the CPU here, not on the card

| Steady, on the boat | A | B (`VICTORY_BVH_BUILDER=1`) |
|---|---|---|
| Frames a second | ~35 | ~23.5 |
| Frame | ~28 ms | ~42 ms |
| `preparing` | 20.5 ms | 31 ms |
| The submitting thread worked | 26.5 ms | 44.4 ms |
| The card busy | 68-87 % | 62-84 % |
| The card idle behind us | ~8 ms | 8-15 ms |
| Copies (frame line) | 10.0 ms, 37 MB | 15.1 ms, 41 MB |
| Copying back (relay) | 5.2 ms | 9.1 ms |
| Landing: merging what was fetched | 1.6 ms | 4.9 ms |
| Landing threads waiting for the title's bytes going in | 1.1 ms | 9.5 ms |
| Draws dropped without a host pipeline | 80-90 a frame | 1 |

On the 7900 XTX the builder cost some 40 ms of the card a frame (`fork-ray-tracing.md`).
On the RTX 5080 the card keeps its headroom and is still idle behind the submitting thread;
what grows is our side of title memory by address (23,810 pages, 1.5 GB in 25 arenas, about
24 pages a frame touched with no copy): copies, copying back and landing. So here 30 fps
with the title's ray tracing is the same problem as 30 fps without it, the submitting
thread, plus about 10 ms of landing and copies.

The 127 draws a frame dropped in run A are 1 in run B: they are passes that need the
builder's pipelines.

## The first minutes with the builder

Run B was made twice; the second time after a `victory warm` that found nothing left to
make (88,605 pipelines known, all made before). Both times the first three minutes of the
cutscenes ran at 1-4 frames a second (frames of 270-930 ms), and both times the boat settled
at the same figures (second run: 21-25 fps, 39-47 ms, `preparing` 27-31 ms). So the slow
start is not pipelines missing from the driver's cache. What the log shows in it:

- The builder unpacking the shipped static structures: 700-1,040 builder dispatches a
  frame, 30-75 MB of packed structures arriving every ten seconds, 500-1,050 pages a frame
  touched that had no copy yet. After about two minutes it falls to 180-280 dispatches.
- Pipelines still being made: about 1,100 in flight at the start, drained after 3.5 min
  (run A, same build and book: about 830, drained in one minute).
- The card 6-20 % busy and, of a 270 ms frame, about 190 ms "while the title had not
  submitted": the title itself is not giving us work then. What it waits for is not shown
  by these lines.

Cutscene audio ran on meanwhile while the picture stood still for seconds (for less time in
the second run). The picture, both times: blown-out light and black patches, more broken
than without the builder; milder in the second run.
## The structures' sizes

Of the copies of dynamic structures `VICTORY_BVH_TRACE` recorded, 175 of 2,972 (first run)
and 63 of 2,967 (second) were of a structure whose compacted size it had seen arrive; it saw
each size arrive one frame after it was asked (`0x0 -> 0x21300`). Whether the other copies
used a stale size, or the trace does not tie them to their ask, is not settled by these runs.

## Shaders on 32-lane waves

`victory shaders` with `VICTORY_HOST_WAVE=32`: 25,760 in the cache, 225 do not translate:
198 containers without a vertex, pixel, compute or mesh program, 22 wave64 programs with no
wave32 lowering, 5 with a descriptor read only as data. Two of the 22 were created in these
runs (`3e7600ef850250df`, `78a1547e5327a659`, both compute).

# What was learned on an RTX 5090 D (2026-11-28)

One PC: Ryzen 7 9800X3D (8 cores, 16 threads), 48 GB, RTX 5090 D 32 GB (driver 621.14),
Windows 11 28000, NVMe SSD. Series X profile, 3840x2160 output, DLSS Balanced (Preset K),
DLSS Frame Generation 4x (Streamline 2.14.16, NGX 310.9.16), release build at `a4d05e7`,
25,758 shaders translated ahead (`victory shaders`) and 4,010 used pipelines warmed ahead
(`victory warm --used`) on one shared `victory.exe` path so every run hits the same driver
cache.

Three runs over the same outdoor stretch from the Jason's House post-first-mission save
(discussion #573), restored from an identical snapshot before each start and driven by the
same 120 s `VICTORY_KEYS_FILE` camera and walk sequence. Run A is unmodified `a4d05e7`;
run B adds #666 (splitting `VIEW_SHAPES` out of `VIEWS`, 64-bit `FxHasher` maps and a
read-check in `forget`); run C combines #548 (gating the `Counting` global allocator on
`diagnostics`) with #542 (`VICTORY_CARD_AWAKE=0`). All 51 `VICTORY_*` switches are identical
across A and B; only `VICTORY_CARD_AWAKE` differs in C.

Run A ran first while `host-pipelines.bin` grew from 17 KB to 35.5 MB; runs B and C loaded
the saved 35.5-36.0 MB library at start. To keep first-run library saves out of the frame
comparison, "clean" figures below skip the first 25 s and exclude every five-second line
within 10 s of a library save or with GPU wait >= 1.0 ms (0 pipeline waits >= 50 ms in all
three runs).

## At 4K on a 32 GB card, the submitting thread and locks hold the frame

In this 7,500-10,000 `draws/frame` outdoor stretch at 3840x2160, the card wait reported on
the frame line stays at 0.0-0.2 ms in clean windows (`preparing` 35.9-38.9 ms, `copying
back` 6.9-8.9 ms). In the warm tail (last 100 s of each run), the submitting thread averages
47.6 ms a frame in A, 46.5 ms in B, and 42.8 ms in C:

| Submitting thread work (warm tail, per frame) | Run B (`a4d05e7` + #666) | Run C (`a4d05e7` + #548 + #542) |
|---|---|---|
| Total in submissions | 46.5 ms | 42.8 ms |
| Lists' steps (refreshes inside it) | 24.6 ms (16.7 ms) | 23.0 ms (15.0 ms) |
| Planning steps done on the card | 7.8 ms | 6.7 ms |
| Copies in the card's memory | 7.0 ms | 6.5 ms |
| Asking the write watch | 4.7 ms | 4.2 ms |
| Putting the title's bytes under flights' writes | 3.4 ms | 2.5 ms |
| Sending the lists | 1.5 ms | 1.3 ms |

Roughly 85-88 % of the refresh flushes (6,100-8,400 of 7,150-9,600 per frame) are logged as
"known to copy nothing".

## What moved the outdoor frame (#666 and #548 + #542)

| Clean metric (no library save within 10 s, GPU < 1.0 ms) | A (`a4d05e7`) | B (+ #666) | C (+ #548, #542) |
|---|---|---|---|
| All clean ticks (avg 7,513 / 7,517 / 7,651 draws) | 20.15 fps / 51.1 ms (med 18.60) | 21.78 fps / 47.7 ms (med 19.70) | 22.07 fps / 46.8 ms (med 21.45) |
| Heavy `draws >= 9,000` (avg 9,642 / 9,542 / 9,539) | 18.16 fps / 55.3 ms (max 62.6) | 19.06 fps / 52.5 ms (max 57.4) | 18.93 fps / 53.1 ms (max 57.8) |
| Medium-heavy `7,000-8,999` draws | 17.60 fps / 56.9 ms | 18.77 fps / 53.4 ms | 21.39 fps / 46.8 ms |
| `the views' lock` wait (warm last 100 s) | 38.3 ms / 5 s (max 96) | 18.4 ms / 5 s (max 83) | 29.9 ms / 5 s (max 92) |
| DLSS FG 4x output (warm run average) | 72.3 fps | 80.4 fps | 86.7 fps |

The two changes hit different bottlenecks. In B, splitting `VIEW_SHAPES` and switching
`VIEWS` maps from `BTreeMap` to 64-bit `FxHasher` halves `the views' lock` wait (-52 % in the
warm tail, -51 % over the full run) and gives the largest drop in the heaviest `9,000+`
bucket (-2.8 ms). In C, removing the unconditional `Counting` global allocator from release
builds (#548, paired with `VICTORY_CARD_AWAKE=0`) cuts submitting-thread work by 4.8 ms a
frame (-10.1 %) while leaving `the views' lock` at 29.9 ms / 5 s — confirming the lock
reduction in B is independent of library warmth and that B and C are complementary.

## The biggest lock left: the texture queue

In the same outdoor runs, `the texture queue's lock` (`TextureQueue` in
`crates/victory-gpu/src/descriptor/host.rs`) dwarfs `the views' lock` by 6-10x:

- Warm tail average wait: **226.4 ms / 5 s** in run B (73.0 ms pass + 153.4 ms other
  threads, peak **666 ms**) and **277.6 ms / 5 s** in run C (75.3 ms pass + 202.3 ms other
  threads, peak **593 ms**).
- In busy five-second windows, the lock is taken **34,000-78,591 times** (up to 63,666
  `noting a slot's record` calls even with `QueueMarks` skipping ~2.0 million no-op calls).
- Most of the wait (up to 286 ms of 365 ms in a single 5 s window) is recording threads
  piling up behind `due_and_census`, which holds the `Mutex` for **51-70 ms / 5 s** (~200
  calls) scanning `BTreeMap<u32, Waiting>`. Replacing `BTreeMap` with a contiguous dense
  array and `O(1)` index (and separating the cold 40-byte `Checked` tuple from the hot scan
  fields) is an uncontested next target.

## Shaders on 32-lane waves (`a4d05e7`)

`victory shaders` with `VICTORY_EARLY_DEPTH=1` on RTX 5090 D (`Wave32`): 25,758 in the
cache, 227 do not translate (198 non-graphics/compute containers, 24 wave64 programs with no
wave32 lowering, 5 with a descriptor read only as data), finished in 155 s on the 9800X3D.
`victory warm --used --jobs 8` compiled 4,010 used pipelines in 567 s (0 crashes, 6 without
a host pipeline; median 202 ms, p90 2,977 ms, p99 10,764 ms, max 19,421 ms).

## VoxelizeGeneric's 195 refusals: the spilled user-data table, in a geometry stage

`victory translate shaders.rpf` refuses every `*_VoxelizeGeneric_*_Wrapped` geometry
program with `resources: an address in an SGPR that is no root parameter` at
`0x44`: translating only the 390 `*VoxelizeGeneric*` hashes refuses 195 programs,
every one of them `Gs` and every one at the same offset (e.g.
`GS_VoxelizeGeneric_f406ea93_Wrapped #00a892a0547f6493 ~50a54768 Gs at 0x44`).
All 13 `VS_VoxelizeGeneric` halves of those containers translate, and nothing else
of the effect is refused, so one construct is the whole 195. TrailmapDeformData's
refusals are a different reason.

The instruction is one SMEM load, three instructions into the prologue:

```
000030: 8701FF09 000000FF   s_and_b32 s1, s9, lit(0x000000ff)
000038: BE800308            s_mov_b32 s0, s8
000044: F4000000 FA0000B8   s_load_dword s0, s[0:1], 0x0000b8      <-- refused
000084: F4080208 FA000920   s_load_dwordx4 s[8:11], s[16:17], 0x000920   (fine)
```

`s8` is user-data dword 0 of the stage (`HwStage::user_sgpr` = dword + 8 for a
merged stage) and `s9` its dword 1; the compiler wrote the stage's root parameters
into a table in memory and the prologue rebuilds its 40-bit address as
`s8 | (s9 & 0xff) << 32`, exactly the pointer `victory_shader::spill` already
recognises — but `spilled` requires `StageIo::Cs` and `stage == HwStage::Cs`, and
`user_data` looks for the halves at `Reg::S(0)`/`Reg::S(1)` and only at
`s_load_dword*` with offsets measured from table index 16. In a geometry stage the
same two dwords are `s8`/`s9`, and nothing records how many user SGPRs a graphics
stage has, so `spill` never runs.

The SPIR-V the load needs is the one `smem` already emits (three `OpLoad`s of a
`PhysicalStorageBuffer` through the table pointer, as `s_load_dword*` through a
root parameter); what is missing is where the table is. That is a design decision
(stage-relative pointer pair, which stage data gives a graphics stage's user-SGPR
count, and whether the index-16 base holds for graphics), so it is not started
here.


## The descriptor a ray-tracing program rebuilds in a loop (2026-12-04)

**Finding.** 35 of the title's 64 ray-tracing compute programs are refused on
`a descriptor that changes in a loop`, and 5 more on `a descriptor partly read
from the first lane`. Neither is the BVH node test and neither is the
address tracker: both are a resource descriptor whose registers the program
recomputes as it walks.

**Where.** `crates/victory-shader/src/resource.rs`, `Tracer::phi` and
`Tracer::lane_phi`, both at `if joins.contains(&block)`. `joins` is the stack
of phi blocks the trace is currently inside; a block appearing twice on that
stack is a loop back edge, and the trace stops there rather than unfolding
it.

**Why it is a refusal and not a bug.** `classify` answers "which descriptor
is this" for one *place* in the program, by multiplying the sources over the
predecessor edges of each join it crosses (`MAX_JOINS` bounds the
multiplication, which is exponential in the number of joins). A loop's back
edge makes that set infinite: the descriptor at the top of iteration 7 is a
function of iteration 6, and there is no one answer for the emitter to emit.
So the refusal is honest -- what is missing is a decision about what to
answer instead.

**The decision, and the three candidate answers.** Any of these is a change
to what a translated module *is*, so it wants a measurement behind it:

1. **Hoist the invariant part.** If some of the descriptor's dwords are
   defined before the loop and never redefined in it, those can be traced
   once and only the varying dwords refused (or lowered another way).
   Cheapest, and it is measurable: count, per program, how many of the four
   dwords a loop-phi actually changes. If it is one, this is the whole
   answer.
2. **Emit a per-iteration descriptor.** Read the dwords through the loop
   each pass rather than resolving them once at translation time -- the
   emitter already does this for buffer addresses it cannot fold
   (`emitter/register_address.rs`). This is the general answer and the most
   work; it also removes the `MAX_JOINS` ceiling, which is the same problem
   in a different shape.
3. **Unroll.** Not recommended: the loop bounds are the title's data, and the
   shadow traces' loops are the traversal itself.

**What to measure first.** Per program, for each dword of a loop-phi
descriptor: is it loop-invariant? A one-off analysis in the tracer, printed
by `cargo xtask shaders --rt` behind a flag, answers whether (1) is enough
before anyone writes (2).

**The five `first lane` ones** are a different shape and probably easier:
`CS_TraceShadowRays_{Checkerboard,Eighth,Half,Quarter,FullAdaptive}` and two
`CS_RTDistantShadowTrace*` read some descriptor dwords uniformly
(`v_readfirstlane`) and others per lane. `lane_phi` already has the lanes'
paths; what it lacks is a way to say "these dwords are uniform, those are
per lane" -- which is the same split answer (1) is.

**Not measured, and cannot be from here:** none of the 24 that do translate
has run on the card. The boot's GPU guard refuses a GPU run (11 faults,
limit 2), so the node test's operand map -- assumed from the open-source
compiler's order, see `emitter/bvh_node.rs` -- is still unproven against the
title's own output.

### Measured: the loop shortcut does not apply (2026-12-04)

Candidate answer (1) above -- hoist the loop-invariant part -- was written
and measured rather than argued. `Tracer::loop_invariant` recognised a back
edge whose phi hands every word back unchanged and, in that case, carried
the words as they were before the loop instead of refusing.

**It changed nothing.** With `VICTORY_REGISTER_ADDRESS=1`
`VICTORY_BVH_NODE_TEST=1` `VICTORY_DESC_LOOP=1` and a fresh cache: still
**40 of 64 refused, 24 translated** -- the same programs, at the same
offsets. So every loop-phi descriptor in these programs really is rebuilt
each iteration; there is no invariant part to hoist, and answer (1) is
spent. The shortcut was reverted rather than left in as dead code.

That leaves answer (2): emit the descriptor per iteration, reading its
dwords through the loop the way `emitter/register_address.rs` already reads
a buffer address it cannot fold. It is the general answer and the larger
piece of work, and it is the only one left standing.


### Measured: 56 of 64, and the two refusals were not what they said (2026-12-04)

`VICTORY_RT_DISASM=1` on `cargo xtask shaders --rt` prints the instruction
each refusal stops at, and it disproved the entry above: **every one of the 35
`a descriptor that changes in a loop` refusals was the node test itself**, not
a descriptor the traversal rebuilds:

    image_bvh_intersect_ray v[38:41], [v38,v25,v24,...], s[0:3] dmask:0xf ...

The tracker resolved that instruction's description into a host binding and
refused it for being a loop-phi. Nothing consumes that resolution: the node
test reads its dwords as plain registers, because the traversal is the
program's own code over raw addresses. A refusal over a descriptor nothing
reads is a bug (`e4e13ac`).

That exposed the next one, also mine: a typed or scalar access whose base is a
register address. The console's memory is one address space, so such a
descriptor names a place in title memory and not a Vulkan binding.

| | refused | translated | invalid |
|---|---:|---:|---:|
| before | 40 | 24 | 0 |
| after | **8** | **56** | **0** |

The 8 are `s_setpc_b64` -- a handover to the next merged stage, which has no
SPIR-V form. That is the last refusal in the pack's ray-tracing work, and it
is its own piece of work.

**The lesson worth keeping:** two thirds of what looked like a deep design
problem (per-iteration descriptors) was two refusals firing over data nobody
reads. Printing the offending instruction would have saved the whole
`loop_invariant` attempt above; it is in the survey now.


## The 195 refusals are `[Gs]`, and what that means (2026-12-04)

Measured, with the stage list printed beside each refusal: **all 195 of `a
container without a vertex, pixel, compute or mesh program` are `[Gs]`.** Not
merged-stage (`Es Vs`), not empty, and never a list containing a stage the
finder accepts. They are the `GS_VoxelizeGeneric_*_Wrapped` geometry programs,
and `victory translate --list` on three of them shows the next refusal is
already different: `Gs at 0x44 resources: an address in an SGPR that is no
root parameter`.

So the finder is not what refuses them. Widening `driver::translate` to accept
`HwStage::Gs` would move the refusal, not remove it. Three walls stand behind
it:

1. **No geometry execution model.** `victory_spirv_emit::module::Stage` has
   `Vertex`, `Pixel` and `Compute`. Geometry SPIR-V exists in this tree only as
   the hand-written `rect_gs.rs`, which completes a rectangle list; it is not an
   emitter target for a title program.
2. **`io::raise` does not raise a `Gs` program.** It ends in
   `_ => Err("I/O of this stage")`, and `native.rs` says outright that merged
   stages' stage data is a layout it does not read -- so a `Gs` program's I/O
   and its 8 system SGPRs have no reader.
3. **Its root layout parses as garbage.** Measured on the real bytes: the layout
   records for these `Gs` programs hold `ImmediateSampler` entries at
   `base_register` 322, 455, 376, ..., which is why `resource::track` stops at
   `0x44`. That is the layout-model decision `PLAN.md` §15 has been waiting on
   since the fork, now confirmed against the real bytes instead of guessed.

**What this changes.** 195 of the pack's 308 refusals are one feature -- a `Gs`
stage -- and not one bug. Zero refusals therefore needs four pieces of work in
this order: read a merged stage's layout and stage data, give the emitter a
geometry execution model, raise `Gs` I/O, then translate the program. Nothing
short of that moves these 195, and none of it is provable without a GPU run.

The other 113 are ordinary: 38 first-lane descriptors, 28 phi addresses, 15
waterfall compares, 13 `s_setpc_b64`, 8 control-flow joins, 5 LDS outside
compute, 3 branch conditions, 3 descriptors neither loaded nor built.


### Measured: the phi addresses are 28 -> 4 (2026-12-04)

`register_base` in `crates/victory-shader/src/resource.rs` carried a *computed
dword* as `REGISTER`. It now also carries a **phi whose every edge is such a
dword** (through `v_mov_b32` copies), because that is the same address on every
path and the lowering already reads it. An edge naming a root parameter, the
program counter, a load or an undefined register keeps the refusal: those say
nothing about what the address is.

Behind `VICTORY_ADDRESS_PHI`, off by default, in `SWITCHES` and in
`shader_cache`'s `KEYED`.

**Measured with one full-pack survey, not by the change's author:**
`an address from a phi` **28 -> 4**, pack **308 -> 284**, the same nine reasons
and no new one. 200 tests pass, `scripts/gate.sh` exit 0.

It stays off by default for one reason only: the *count* is measured, the
*behaviour* of those 24 modules is not, because nothing has run on the card.
One GPU run makes it a default.

Remaining after it, 284: 195 `[Gs]` (a geometry stage, not a bug -- above), 38
first-lane descriptors, 15 waterfall compares, 13 `s_setpc_b64`, 8 control-flow
joins, 5 LDS outside compute, 4 phi addresses, 3 branch conditions, 3
descriptors neither loaded nor built.


### Ruled out: per-word descriptor joins (2026-12-04)

Attempted and reverted: relaxing `Tracer::phi`'s `a descriptor joined in
several blocks` so each of a descriptor's four dwords could join in its own
block.

**It was not a change.** The original check is `words.iter().filter_map(phi_of)
.any(|(b, _)| b != block)` against the block of the *first* phi word -- it
already permits every word that is not a phi, and the rewritten version
(`blocks.len() != 1`) accepted exactly the same inputs. A no-op dressed as a
fix; reverted, and the file is byte-identical to the commit before it.

What the 8 actually need is different: a descriptor whose dwords join in
**genuinely different blocks** (two phis, two blocks), which the per-block
`Source::Phi { block, args }` cannot express -- it would need one `Source` per
word rather than one per descriptor. That is a change to `Source`'s shape, not
to this check, and it wants its own measurement.


### The 38 first-lane descriptors and the 15 waterfall ones (2026-12-04)

Read, not measured to a number -- and the conclusion is that there is no
one-line fix here, for a reason that is not obvious from the refusal:

**A descriptor whose dwords are computed per lane has no host slot to be.**
`crates/victory-gpu/src/descriptor/host.rs` says what a host heap is: a slot is
made from what the *title* wrote at that slot, when it writes it (view creation
and descriptor copies). The title's descriptor heaps are memory the title fills;
a `v_readfirstlane` onto computed VGPRs produces a descriptor that never existed
in that memory, so `Source::Fetched` and `Source::LanePhi` -- which the tracker
already produces for these shapes -- have nothing on the host side that could
bind them. That is why `resource.rs` stops where it does: the refusal is
downstream of a missing mechanism, not of a missing case.

**What would actually be needed**, in the order that makes each testable:

1. **A per-lane descriptor path in the emitter**, like
   `emitter/register_address.rs` did for buffers: the dwords are read at the
   lane's own address through the address path, so no heap slot is involved.
   For a sampled image that means a non-uniform descriptor index, which needs
   `ShaderNonUniform` and a descriptor array the emitter can index per lane -- a
   change to the binding model, not to the tracker.
2. **The waterfall model itself** for the 15: a loop whose compares select a
   lane per iteration, which `Known` (a vector of lane conditions) does not
   express. Same shape as the per-iteration descriptor problem recorded above.

**A cheaper question first, not yet measured:** `varies()` decides per-lane by
the register a value was written to -- any VGPR counts, and a dword written to a
VGPR by a uniform computation is uniform in fact. If some of the 38 are that,
`classify` would take them through its ordinary path with a uniformity check and
nothing else would change. Worth one measurement before the binding work, and
it is a read-only change to `varies()` behind a switch.


**Measured, and it does not apply:** `VICTORY_UNIFORM_VGPR=1` -- letting
`varies()` treat a VGPR written by a wholly uniform computation as uniform --
was written and run on the full pack. **No change at all: 305 refusals either
way, the same eight reasons, the same 38.** So those 38 descriptors really are
per-lane; their dwords come from values that differ between lanes, not from
uniform arithmetic that `varies()` mislabeled. The switch was reverted rather
than kept as dead code, and `resource.rs` is byte-identical to the commit
before it.

That closes the cheap route to the 38. What is left is the binding work in
item 1 above, which is a change to the descriptor binding model and wants a GPU
run behind it.


**Measured and spent: words 2 and 3 of a `Built` descriptor.** The `Built`
form takes those two as `u32`, so a descriptor whose stride a program sets
through a `v_mov_b32`/`s_mov_b32` of a constant looked unbuildable. A
`two_constants` helper that follows one move chain was written and run:
**no change, 305 refusals either way.** The 3 `neither loaded nor built` are
not that -- their words are not constants behind a move at all. Reverted;
`resource.rs` again byte-identical to the commit before.

Two cheap hypotheses for two buckets, both wrong, both measured. That is the
useful outcome even though no count moved: the 3 remaining in that bucket and
the 38 above are not classification mistakes.


### The phi addresses are the default now: 305 -> 281 (2026-12-04)

`VICTORY_ADDRESS_PHI` is **on by default**. Measured with no switch set at
all, fresh cache: `an address from a phi` **4**, pack **281 refusals**, eight
reasons where there were nine. `VICTORY_ADDRESS_PHI=0` restores the refusal,
and two tests hold the line that an edge naming a root parameter, the program
counter, a scalar load or an undefined register is still refused.

The pack has gone 373 -> 281 in this stretch. Both switches that closed the gap
are now defaults, both with a measured off path.

Remaining 281: 195 `[Gs]` (a geometry stage), 38 first-lane descriptors, 15
waterfall, 13 `s_setpc_b64`, 8 control-flow joins, 5 LDS in merged stages, 4
phi addresses, 3 unloaded descriptors.


### The `s_setpc_b64` chain: three hypotheses, all measured, all wrong (2026-12-04)

I got this wrong twice in a row before measuring it, so it is written down
properly.

**The arithmetic.** The chain in every one of the 8 ray-tracing cases is
`s_getpc_b64 s[0:1]` at 0x188, `s_add_u32 s0, s0, 0x37014`, `s_addc_u32 s1, s1,
0`, `s_setpc_b64 s[0:1]`. `s_getpc_b64` yields 0x18c, so the target is
`0x18c + 0x37014 = 0x371a0 = 225,696` -- **inside** the program's 226,048
bytes, 352 short of the end. Twice I wrote that it was past the end; both
times the arithmetic was mine and wrong.

**Hypothesis 1, the look-back window.** `far_jump` looks back over 4
instructions. Widened to 16: no change. The chain is 3 instructions, so the
window was never the question. Reverted.

**Hypothesis 2, the operand order.** The guard requires the literal in
`src1` (`s_add_u32 s0, s0, lit`). A reassociated `s_add_u32 s0, lit, s0` puts
it in `src0`, and the disassembly prints the literal without saying which.
Relaxed to accept either order: **no change, 281 either way.** Reverted.

**What is actually true:** the instruction at 0x19c -- where the chain implies
execution continues -- is `s_cbranch_execnz label_019C`. The branch is the
instruction *before* `s_getpc_b64` in the listing, and its target is 0x19c,
which is itself. That is a self-branch, not a far jump to 0x371a0: the
decoder's linear `before()` cannot reach a target it has not decoded, and
`s_getpc_b64`'s operand is read there as 0x18c by assumption.

So the next question is not the window or the operand order but **what the
instruction at 0x19c decodes to when the decoder is told to start there** --
which needs a decoder change that seeds a second entry point at the far
target, and that is worth doing only with a way to check the result.


**A device-free reproduction was attempted and abandoned.** The plan was to
copy the real chain into a unit test at the same offsets and see whether
`decode` follows it. Three attempts, three malformed fixtures -- each decoded
exactly one instruction -- so the fixture, not the decoder, was the thing
under test. Removed rather than committed broken: a test that fails for a
reason in the test is worse than no test.

What that leaves: the real program's listing needs to be read exactly (the
words at 0x184-0x19c, not the disassembly summary), and the fixture built from
those words rather than re-derived. `VICTORY_RT_DISASM=2` already prints them.


**Resolved, device-free: the 8 decode from offset 0 as one `s_endpgm`.**

A test built from the *real* words (`VICTORY_RT_DISASM=2` printed them) at
their real offsets in a 226,048-byte program says:

    decoded [(0, "s_endpgm")] -- target 0x371a0 present: false

One instruction, at offset 0, and nothing else. So the chain at 0x184 is
never reached -- not because the far jump fails to resolve, but because
`decode` stops at the first instruction and everything after it is
unreachable from offset 0 as far as the decoder is concerned. Offset 0 of
these programs is an `s_endpgm` (or a word that decodes as one), which is why
the whole program reduces to a single instruction and the emitter then
refuses the `s_setpc_b64` it can see at 0x198 by name.

Five hypotheses came before this (look-back window, add operand order, two of
my own arithmetic errors, and the IR dropping a resolved `Flow::Jump`). All
were measured, all flat. This one needed the real words and a device-free
test, both of which existed by the end.

**What it means.** These 8 are not a far-jump problem at all: they are a
*program start* problem. Either the code these containers hold does not begin
at a real entry point (a second entry point exists -- `s_cbranch_execnz` at
0x184 says control arrives there from elsewhere), or offset 0 is data that
happens to decode as `s_endpgm`. Deciding which wants the same measurement
that resolved this: dump offset 0's word and check it against the first
instruction of a program whose entry is known.


**Correction to the entry above: the decoder is healthy; my test program was not.**

Offset 0 of these programs is real code, not `s_endpgm`: the words are

    program[0] d5807fc8 03ff5567 808ce8cd d58023f7

and `0xd5807fc8` is VOP3 (`>>26 == 0x35`) with VOP1 opcode `0x180 >> 8 == 0x000`,
which is `v_nop`. A small program starting with exactly those words decodes
fine -- `[(0, "v_nop"), (12, "s_endpgm")]` -- so `decode` walks past a
`v_nop` start as it should.

So the earlier `decoded [(0, "s_endpgm")]` was **my 226 KB fixture being
malformed**, not the pack's program: filling the rest with `S_ENDPGM` and
placing the chain at 0x184 puts the start of the listing somewhere the
decoder reaches before the chain, and the first word it reads was a filler.
Six attempts at that fixture, each wrong for a reason in the fixture.

**The real state of the 13 is therefore unchanged and still open:** decoding
reaches 0x198 in the actual program (the survey prints the instruction
there), and the emitter refuses the `s_setpc_b64` by name. Whether `far_jump`
resolves it is not settled by anything tried here, and cannot be settled by a
synthetic fixture I keep getting wrong -- it needs a debug print inside
`far_jump` for that one program, which is a two-line change to the survey and
no change to the decoder.


**The trace, and what it shows (2026-12-04).** `VICTORY_FARJUMP_TRACE=1` (now
removed) printed every look-back step for the real programs. Three of the
333 steps:

    prev at=0x371ec s_sub_u32  w0=8088ff08 sdst=8  ssrc0=8  ssrc1=255 delta=-204820
    prev at=0xe660  s_add_u32  w0=800cff0c sdst=12 ssrc0=12 ssrc1=255 delta=166856
    prev at=0xe668  s_addc_u32 w0=820d800d sdst=13 ssrc0=13 ssrc1=128 delta=None  n=12

So the machine **does** resolve far jumps in these programs -- two of them,
forward and backward, with deltas computed. The two that fail do so on the
carry: `s_addc_u32 s13, s13, 128` is the carry into the high dword of a
`s_getpc_b64 s[12:13]`, and the look-back's `n` is 12 while the carry writes
register 13.

Teaching the walk to pass over the carry (`sdst == n` for `s_addc_u32`/
`s_subb_u32`) changed nothing: **281 either way.** Reverted.

**What that leaves.** Not the window, not the operand order, not the carry,
not the IR. The trace is the instrument that answers this and it is a few
lines away from being the answer: the next step is to print the *resolved
target* beside the `s_setpc_b64` and check it against the block the emitter
then refuses, rather than inferring from the deltas.
