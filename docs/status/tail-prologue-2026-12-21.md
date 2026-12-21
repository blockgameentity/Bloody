# Tail pipelines: what every module executes before the console program's first instruction (2026-12-21)

Status: **CPU-proved only.** No device, no game load. Whether any of this moves GPU time is **not measured**:
the first measurement is the main agent's (`victory shader-stats`, list at the end).

## Why

w220 (13.2 fps, GPU 63.3 ms/frame): pipelines ranked 41+ are 48 % of GPU time (1,227 pipelines, 30.2 ms/frame,
1,907 binds/frame, 15.8 us/bind). Question: how much of that is a fixed cost our translation adds in front of
(and behind) the console program, and what can go without changing the answer?

## Method

- `VICTORY_PROLOGUE_STATS=1` (diagnostic, no effect on the module, `emitter/prologue_stats.rs`): while `main` is
  emitted, marks the instruction count after each piece of the head and prints
  `prologue|<hash>|<Stage>|lanes= inputs= exec= rootc= guard= pagedir= sparse= addr= head= total= vars=`
  as `insts/loads/global-loads`. "head" = everything before the first console instruction's own code.
- `crates/victory-shaders/examples/prologue_census.rs`: translates every container of `shaders.rpf` as a run does
  (PSV-aware, wave 32, `translate_full`) on 8 threads and prints `modstats|` of the **final** module
  (instructions, `main` size, guard calls, loads of the guard snapshot, empty selections, unused ballots,
  NonWritable) and `refused|`. Run as
  `VICTORY_HOST_MAX_WAVE=32 VICTORY_HOST_WAVE=32 RAYON_NUM_THREADS=8 VICTORY_PROLOGUE_STATS=1 HEAVY_EXCLUSIVE=1 HEAVY_JOB_MAX=12G scripts/heavy nice -n 19 prologue_census <rpf>`
  (about 25 min). Baseline = same binary with the four new switches `=0`.
- The tail was joined to the census by container hash (1,253 of the 1,254 pipelines ranked 41+ in
  `w220-critpath-hooks/gpu-time-all-1-1.tsv`).

## What a module executes before the console program (static, wave 32, 26,503 programs, 195 refused = the known GS)

Mean SPIR-V instructions of `main`'s head, by origin (the emitted module, before any clean-up pass):

| stage | n | head insts median | inputs | root constants | **guard snapshot** | lane setup | access addressing |
|---|---|---|---|---|---|---|---|
| Compute | 3,477 | 106 | 10.5 | 13.7 | **40.0** | 50.4 | 6.1 |
| Mesh | 9,524 | 73 | 11.0 | 14.5 | **40.0** | 1.6 | 5.1 |
| Pixel | 12,514 | 71 | 5.3 | 11.4 | **40.0** | 9.3 | 4.9 |
| Vertex | 2,236 | 77 | 10.4 | 16.3 | **40.0** | 0.9 | 7.9 |

The guard snapshot (`ptr_regs::init_guard_regs`) is the same 40 instructions and **7 loads, 6 of them global
(PhysicalStorageBuffer), a 3-level dependent chain** in every module: root[62] (SSBO) -> header table pointer ->
current table -> 4 hot-range words + count, behind `if (table != 0)`, executed by every invocation before the
program's first instruction. Root-constant decode is a 2-deep SSBO chain (11-22 instructions).

Head share of the module, by total size (all stages): `<100` insts 86 % (521 modules), `100-300` 23 % (1,403),
`300-1000` 13 % (3,237), `1000-5000` 2 % (8,385), `>=5000` 1 % (14,205).

**The head is about 1 % of the instructions of the median tail pipeline** (median module: 14k insts at <10 us/bind,
2.4k at 10-20 us, 6.8k at 20-50 us, 14.8k at 50-100 us, 9k at 100-300 us; head median 122, share 0.9-2.7 %).
The tail is not slow because of its prologue. The prologue matters in two ways only:
(a) latency, not count: ~4 dependent global-load round trips before the first useful instruction (one per
dispatch of a tiny kernel, 1,907 binds/frame); (b) for the ~1,900 modules under 300 instructions, where it is
23-86 % of the code (tail: 648 modules < 300 insts in the whole archive; in the tail the fullscreen-pass VS/PS
pairs).

Tail composition (ranks 41+): 517 compute, 376 mesh, 361 vertex pipelines.

### The guard snapshot is never read in 2.5 % of the archive

`private_loads == 0` (nothing reads the snapshot: the program makes no guarded access): **637 modules**, 5 CS,
435 PS, 197 VS, 0 MS (a mesh program always makes a guarded read). In the tail ~55 pipelines, but
they are cheap ones (0.5-1 % of the tail's ms per us/bind bucket); biggest: `VS_TAA2_SpatialUpscale` pair (12.7
ms/frame, 185 us/bind), `VS_BlurFilter` pairs, `VS_Passthrough` pairs, `VS_Blit`, `VS_AlphaTransmissionFullScreenTri`
(full list at the end). Before this change those 40 instructions and 6 global loads were still emitted for them.

## Cuts (all keyed: change the translator hash, need a warm; each `=0` = old)

| switch | default | what |
|---|---|---|
| `VICTORY_PRIVATE_DEAD` | on | `emitter/private_dead.rs`: removes `OpStore`s into module-scope `Private` variables nothing reads (a store of the variable as a value counts as a read; entry-point interface, names and decorations ignored). The guard snapshot of a module with no guarded access, and register/scratch variables nothing reads, lose their stores, then `dead_calls` removes the now-unused loads, access chains and calls behind them, and the empty selections fold. |
| `VICTORY_DEAD_SUBGROUP` | on | `dead_calls`: an unused `OpGroupNonUniformElect..ShuffleDown` (ops 333-348) result is removed like any pure value (ballots/votes have no effect beyond their result). |
| `VICTORY_ROOT_NONWRITABLE` | on | decorates the root-parameter block's member `NonWritable` (the block is host-written, shaders never store to it), so the driver may treat its loads as constants/hoist them across stores. Costs one decoration word group, no instruction. |
| `VICTORY_DEAD_BRANCHES_ALL` | **off** (`=1` opt in, recommended for the live A/B) | runs `dead_branches::fold` (empty selection bypass, fall-through block fusion) on every module and not only >= 512 KiB or those that lost a private store. **Default off because 17 CPU-simulator tests break with it** (`tests_mbcnt`, `tests_lane_groups`, `tests_lane::vertex_shader_declares_instance_index...`). Cause found: fusing the block of the register zero-initialisation with the block of the program's write lets the existing in-block dead-store removal drop the zero store, and the harness (`archdiff/wg.rs`) accepts an *input* register only when the simulator saw >= 2 stores to it (seed + write); it then compares 0 registers (`Match { registers: 0 }`). The fused module is the better one (one store instead of two); it is the oracle's counting that is brittle, and I did not loosen the oracle inside this change. Evidence the fold is sound: archdiff of 1000 compute programs (368 end to end) gives the identical report with it on, the census validates all modules, and it has its own 3 unit tests. Extra saving over the default (census, `=1`): total insts Compute -0.24 %, Mesh -1.6 %, Pixel -0.95 %, Vertex -1.8 % (vs -0.02 / -1.1 / -0.35 / -0.9 % by the default), modules with empty selections Pixel 11,531 -> 6,857, Vertex 1,993 -> 627. |
| `VICTORY_PROLOGUE_STATS` | off | diagnostic, not part of the translator hash. |

`dead_calls::run` order: strip dead private stores -> dead pure calls/loads -> fold (if >= 512 KiB, `ALL`, or a
store was stripped) -> dead pure calls again.

## Before / after, whole archive (census, wave 32, same binary, switches `=0` vs default)

25,889 distinct `(hash, stage)` modules, 195 refused both sides (no new refusal; every module still passes the
translator's own validation, which is the check `refused` counts). Every module changes by the NonWritable
decoration (+1 instruction in the census count); real changes:

| stage | modules | total insts base -> new | `main` insts base -> new | guard unused | empty selections (modules) | modules with a dead ballot |
|---|---|---|---|---|---|---|
| Compute | 2,682 | 90,910,599 -> 90,888,591 (-0.02 %) | 83,749,225 -> 83,724,574 | 5 | 2,616 -> 2,193 | 1 -> 0 |
| Mesh | 8,765 | 44,454,110 -> 43,951,586 (-1.1 %) | 37,021,214 -> 36,509,925 (-1.4 %) | 0 | 8,765 -> 8,765 | 0 |
| Pixel | 12,056 | 105,579,726 -> 105,213,506 (-0.35 %) | 92,771,133 -> 92,396,713 | 435 | 11,531 -> 7,493 | 826 -> 71 |
| Vertex | 2,191 | 5,444,677 -> 5,393,527 (-0.9 %) | 4,168,607 -> 4,115,274 | 197 | 1,993 -> 978 | 0 |

(Gs: not used by the runtime; the census translates them, +1 instruction each = the decoration.)

- Among changed modules the instruction cut is median 1.2 %, mean 2.1 %, max 35.7 %; 5 modules got larger.
- **Guard-unused modules (637): `main` 42,360 -> 15,973 instructions (-62 %), whole module 102,010 -> 76,243 (-25 %).**
- **Tiny modules (< 300 insts, 648): 100,805 -> 75,288 instructions (-25 %)**; all 648 change.
- Samples (insts total, `main`): `ac698957adb72812` (tiny PS, guard unused) 137 -> 97, `main` 44 -> **3**;
  `2bdef562bb44647e` (VS) 150 -> 110, `main` 59 -> **18**; `566c60ac30af5b01` (PS_LinearDepthOpaque) 416 -> 364;
  `11be6dc9afc5454b` 320 -> 313 (`CS_InitBatchCullDispatchArgs`); `e3067809f2e485cc` 2300 -> 2227.
- Tail (1,253 pipelines found): 894 pipelines (1,009.7 of 1,940 ms/frame in the tsv's units) have fewer instructions;
  sum of pipeline instruction counts 15,242,469 -> 15,188,594 (-0.35 %). Honest reading: for the big tail
  pipelines this is noise-level (0.7-4.7 %); the cut is real for the ~55 fullscreen-pass pipelines (-8 .. -36 %).

## Proof the cuts keep the answer (CPU)

- Full nextest of `victory-spirv-emit victory-spirv victory-shader victory-shaders`: **1122 passed** (the 17 failures
  of `VICTORY_DEAD_BRANCHES_ALL` default-on are what made it opt-in). `private_dead` has 4 unit tests (write-only
  loses its stores, a read keeps them, a stored-as-value use is a read, non-Private untouched).
- Archdiff (`archive_report`, 1,000 compute programs of `shaders.rpf`, 368 compared end to end against the console
  program on the CPU, 6 threads): **old (all four switches `=0`) and new give the identical report** (287 match / 81
  mismatch both; the diff of the two outputs is empty bar run ids and timings). The 81 mismatches are older and
  unchanged. `ARCHDIFF_STAGE=ps|ms` finds no program under the default `ARCHDIFF_FILTER=:`; pixel and mesh
  equivalence rests on the archdiff tests in the suite (`tests_wedge`, `tests_mbcnt`, mesh/pixel guard tests), which pass.
- The translator validates every module (`validate::validate`) before it is returned: all 25,889 census modules
  validate, none newly refused. 23 sample modules were also run through `spirv-val --target-env vulkan1.4`: valid.

## Findings to act on (not done)

1. **`PS_LinearDepthOpaque` (566c60ac30af5b01, bf5e6012e8dc0b65, 3cc11c0088a76e5f, afaa60363308f5c1, ...) looks
   like it lacks its dither kill.** It translates with `DepthReplacing`, no depth store and no `OpKill`; the only
   thing left of the kill path was three `OpGroupNonUniformBallot`s whose results nothing used, so after
   `VICTORY_DEAD_SUBGROUP` the whole dither computation is dead. A `v_cmpx` that shrinks exec without an export
   probably has no translation. 826 -> 71 pixel modules lose dead ballots; the 826 are the candidates to check on
   the CPU (`archdiff` a PS that discards with `v_cmpx`). This is a correctness question, not a speed one.
2. **Latency chain, not instruction count, is the real prologue cost.** Ideas that were rejected because I could not
   prove them without the runtime: write the 5 hot-range words into the root block at publish (removes 6 of the 7
   head loads and the 3-level chain; needs the runtime to keep them in step with table swaps, stale-table lifetime
   risk), merge the range words into two vector loads (alignment), flatten header -> current (race with the title's
   table swap). Lazy/sunk snapshot (first guarded access) is not provable for loops with many early accesses.
3. Unproven on the GPU whether NVIDIA already removes the dead snapshot of guard-unused modules (likely for the
   stores, less certain for the PhysicalStorageBuffer loads feeding them).

## What to measure (main agent, `victory shader-stats`, switches `=0` vs default; translator hash changed, warm needed)

Compare `sass_insts`, `regs`, `spill` for the same hash with `VICTORY_PRIVATE_DEAD=0 VICTORY_DEAD_SUBGROUP=0
VICTORY_ROOT_NONWRITABLE=0` against the default (the SPIR-V cache folder differs by key, so two warms).

Guard-unused, biggest first (expected visible change; vertex+pixel pairs, pass both hashes):
`60c43fd9567d59a5 6f24dace17c31035` (TAA2 SpatialUpscale), `fa3a798ba6e82b22 570d9e402cd6dd8b`,
`51f524b30506d0bf f3ac2a75307788f5`, `c280097ea531cab1 1ac3287381e88e40`, `911d86eaf1d7651c 69e4a36f22cd1dd8`,
`911d86eaf1d7651c 352ef42bdd03cb04` (VS_BlurFilter), `f960d1d963f3c10a 8ad2b84fa0e0bce8`,
`a2f19afaa3c20ae3 fd8826c7952f5d8f`, `bb5254fbdbd63b5d 2216768b43814a61`, `bb635d67cc44b0dd a0755c7ab89d8398`,
`f8ff2676b8817171 b13bdb0370ebb5f9`, `cb5dee2ed2f3c93c a14587618b573878`, `6680c0b015379d90 9d5b113b442680ba`,
`5799653bf8e855b5 dbc8068b4ca08a02` (VS_Passthrough), `3f94614c19050113 b2beb9f6795bd0eb`,
`2bdef562bb44647e 4a719acb6ea232aa`, `9aaf612b8fe5eb9b e1d767f10bc7b7fa`, `d0d412510c3a637d 7ab8b6968e97cdd5`,
`534658e436504df3 28fad37cd7040dc5`, `df2fe06c6fdb8f4b`, `5ec2693730a52cba`, `ac698957adb72812`.

Largest tail pipelines with a measurable cut (control group, expect ~1-5 %): compute `8d6cc102e8ab7926`,
`b6e5a09409c57519`, `9cb19a0f2bf1a952`, `b1494cee7aa9e350`, `4de1ae2668d2d882`, `3036945a8f6aeccb`; mesh+pixel
`940d1be4e0144d87 a0300095e41fc7cd`, `2dc1adb56c344218 17d5a2171355801e`, `e3067809f2e485cc 566c60ac30af5b01`,
`b89c24c520aa830a bf5e6012e8dc0b65`, `2a671741df131924 bb2eec6d462ddbbc`.

Small kernels where the head is a large share (compute, sampled earlier): `11be6dc9afc5454b`
(`CS_InitBatchCullDispatchArgs`, 6.0 us/bind, 8.8 ms/frame, head 38 % of 122 insts), `1272562a74595d7d`
(`CS_ZeroOperation`), `edb332aa23271cbc` (`CS_ResetTilesMask`), `5c2aea34de44d827`, `05a5cd9cf95884a8`,
`4641096a9ebe016b`, `682e3ecc7c05a276`, `93f414528560bb2d`, `947e0722e680b1fb`, `43dfbbb955a0f3f3`,
`814e62c4f60efed3`, `f4dabcf4e3d04083`, `03d74b4dabdf24bb`, `9239231235d269b1`.

Reproduce: `prologue_census` (above); tail join and tables came from the run's `gpu-time-all-1-1.tsv`
(ranks 41+) joined to the census by container hash.
