# AGENTS.md

Notes for anyone — human or agent — working in this repository.

## Ground rules

- **Wait on a PID or an output marker, never `until ! pgrep -f <pattern>`**: `-f` matches the waiting
  shell's own command line and other agents' loops holding the same text, so the loop never ends (2026-12-10: six
  such shells hung 17-60 min). Use `tail --pid=<pid> -f /dev/null`, `wait`, or the job in the foreground.
- **Search with `rg` and `fd`**, never shell `grep`/`find` (slow). Renai is
  exempt: it runs inside luau functions anyway.
- **Disassemble with `victory inspect`**, never `objdump` or another decoder.
  It already annotates `-->` targets, `.pdata` bounds, IAT symbols and `.rdata`
  strings; hand-derived RVA-to-file-offset arithmetic cost this project hours.
  If something is missing, extend `apps/victory/src/disasm.rs`.
- **Line caps:** `.rs` max 500–600 (prefer 400) — split above that. `.luau`
  max **400, no exceptions** — split into modules that `require` each other
  (`perf-loop` plugin is the reference: `keys`, `config`, `core`, `harness`,
  `limits`, `brief`, `tools/*`, `docs`, merged by `init.luau`). Check with
  `scripts/gate.sh` (create it if missing) plus `cargo check` as the final gate;
  don't run it excessively.
- **`parking_lot`, never `std::sync::Mutex`.** A poisoned std mutex disables
  shared state for the rest of the process after one panic. Writing
  `unwrap_or_else(|e| e.into_inner())` is the tell you picked the wrong lock.
  `std::sync` only for a condvar or an API that requires it by name — say so in
  a comment.
- **Platforms:** internals stay platform-independent; host-specific code lives
  in `victory-windows` / `victory-linux`, and portable crates must build and
  test anywhere. Graphics is Vulkan everywhere: `victory-shaders` → SPIR-V,
  `victory-vulkan` draws it.
- **Pinned component constants:** SDK versions, URLs, verified SHA-256 digests,
  and exact byte sizes (for both Linux and Windows) live in
  `crates/victory-settings/src/constants.rs`. Never ship zero-placeholder
  SHA-256 digests or byte sizes.
- **Blood and Rust (user, 2026-12-26).** Consider Blood for CPU and memory
  work. It is pre-alpha and the faster implementation depends on the kernel.
  Measure the Rust baseline and compare identical inputs, results, runtime and
  memory use before adopting a port. Record build times separately.
- **Blood compiler (user, 2026-12-28).** Always the fork in `blood/fork`, built by
  `blood/build-toolchain.sh`. Never download Blood or use an official release. The
  installed copy in `~/.blood/toolchains/v0.0.25-bloody` does not follow the source:
  after a change under `blood/fork`, run the script again before measuring or
  building kernels. `blood-stage0-only-compiles-the-fork` (the Nix package) is an old
  build that only compiles the fork; never use it for anything else.

## RAM: 31 GB shared with the desktop, never OOM it

A game load takes 9-16 GB, a 19f092b5-class compile up to 20 GB, and every worktree builds its own
target dir. On 2026-12-09 20:57 a soak started with `--max-rss 32768` (more than the machine has) plus
a shader gate and compile A/Bs from other agents OOM-killed the session. Rules:

- **Every heavy job runs through `scripts/heavy <cmd>`** (game loads, `cargo xtask shaders`, warms,
  `precompile`, compile A/Bs, giant single-shader compiles). It puts the job into the shared
  `victory-heavy.slice`, capped at 24 GB in total across all worktrees, so the kernel kills one of the
  jobs and not the desktop or the agents. `scripts/gpu` already goes through it. `HEAVY_JOB_MAX=12G`
  caps a single job further.
- `--max-rss` / `--max-pss` at most 20480 for a game load (user decision 2026-12-09: the title's own streamed XMem
  pages reach ~7.5 GiB by 90 s and a load passes 16 GiB PSS at ~90 s), never above physical RAM. The slice is
  24 GB and `scripts/heavy` starts a job only while it has 6 GB left (`HEAVY_NEED`), so nothing heavy starts
  beside a big load.
- `scripts/heavy` gives the slice 10 GB of swap and keeps none of it compressed in RAM (`HEAVY_SWAP=10G`, `HEAVY_ZSWAP=0`, 2026-12-25): at 4 GB, compressed, the kernel had
  nothing left to evict and froze the game (`docs/status/freezes-swap-2026-12-25.md`). Swap in use is fine; `reclaim` stalls in `perf memory` are not.
- At most one game load and one archive-wide job at a time across all agents: run gates, warms,
  precompiles and compile A/Bs as `HEAVY_EXCLUSIVE=1 scripts/heavy ...` (one shared lock);
  `CARGO_BUILD_JOBS=8`, `--jobs 8` for gates, `nice -n 19` for CPU jobs.
- Check `free -g` before starting a heavy job; wait while `available` is under 12 GB.

## Project Goal

Accelerate progression as fast as possible — optimizations and performance
improvements, bug fixes, crash fixes, no black screen, and no GPU freezes,
stalls, or faults.

- **Memory optimization rule:** memory optimizations must **never defect or
  degrade where it is actually useful and good to keep data in memory** —
  optimize host/driver overhead and reclaim truly freed/dead allocations, never
  shrink or cripple the title's live streaming/asset pools.

### Priorities (user, 2026-12-10) and the mistakes that wasted a 9-hour session

The goals, in this order: **(1) a lit 3D world on screen** (passes #4 G-buffer, #63 lit HDR, #80-#86,
#108-#113, #119 final fully drawn), **(2) translated shader code that beats the console's own**, not
merely "near-native" (user, 2026-12-10: quality and performance better than the console game; Vulkan
1.4, Rust and the CPU are the means), **(3) title GPU buffers in GPU memory** (not read over PCIe).
Target: well beyond the console's frame rate: **300+ fps on this machine** (user, 2026-12-10; 3.3 ms per frame). **Natively** (user, 2026-12-12): at the console's own resolution and settings, no lower internal resolution, no upscaler, no generated frames; the end goal of the project.
**True end goal (user, 2026-12-10): the game at a solid 60 fps on the Steam Deck.** The Deck is an RDNA2 APU
(the console's own GPU ISA, 8 CUs, ~1.6 TFLOPS, ~7x below Series X), 4 Zen2 cores (about half the console's
8), 16 GB LPDDR5 *shared* by CPU and GPU (~88-102 GB/s), Vulkan through RADV/ACO, 1280x800. Consequences
for every design choice: host wave 64 is native there (no split-wave emulation); unified memory makes
zero-copy title buffers the right design on the Deck (VRAM placement is a discrete-GPU-only option, off on
UMA); every byte we duplicate (texture copies, mirrors, our heaps) comes out of the title's 16 GB; our CPU
overhead competes with the title for 4 cores. NVIDIA-only workarounds stay NVIDIA-only. **No Deck is available yet (user, 2026-12-10): work toward 300+ fps on the RTX 4090 now**, keeping these rules so the Deck stays reachable. Judge every translation change
by the generated NVIDIA code against the RDNA original, never by "it works".

**Why the Deck (user, 2026-12-10): optimizations must scale down AND up the hardware price range.** Targets:
RTX 4090 300+ fps; a **GTX 1060 6 GB (Pascal) ~120 fps**; and **memory better than the Series X itself**
(the console gives a title ~13.5 GB of 16 GB GDDR6; DDR5 is expensive). So: (a) every fast path keeps a
fallback that works on Pascal (no mesh shaders, no descriptor heap, Vulkan 1.4 driver, 6 GB VRAM, 192 GB/s) and the
fallback must itself be fast, not merely correct; (b) count host RAM + VRAM *together* against the console's
budget: no byte held twice (a title buffer in host memory and in VRAM, a texture in title memory and as a
VRAM image, staging/mirror copies), our own heaps (mimalloc ~2.5 GB, glibc arenas ~1.5 GB, measured) are
overhead to cut, and the title's live pools still stay whole (memory rule below); (c) VRAM is a budget to
fit (6 GB), not an assumption of 24 GB.

- **Work backwards from the black screen first.** On 2026-12-10 the G-buffer drew real geometry for
  hours while nobody looked at why every pass after it was 0%; the cause (one refused lighting-feeder
  compute, `CS_GenerateShaderBinOffsets` fc788bafe4e1a25e, `v_readlane` of lane 63 at host wave 32, so
  its consumers are taint-skipped and #63 stays empty) took one agent ~15 minutes to name. Always keep
  someone on the *first empty pass after content* (`passes.md`, `blocker`, `zero_pass_triage`) while
  others chase artefacts or speed. An artefact in a pass nobody can see is not the top priority.
- **A game load is a slow, noisy detector: prove on the CPU first.** The spike-fan hunt burned ~12
  four-minute loads, one hypothesis each. Silent miscompiles (4 GiB carry, typed-fetch clobber,
  half-wave cross-lane ops) are found in minutes by `emitter/archdiff` (whole-workgroup mode:
  `ARCHDIFF_WG=<hash>`, `capture_wg` on a `.vcap` with the real guard table) and the split-hazard census.
  What a CPU model cannot see is the driver: the fans were **NVIDIA returning junk from `DontInline`
  helper calls to host subgroups 1-3 of mesh workgroups** (found by a per-subgroup probe in a
  *replay*, fixed by `Inline` helpers in mesh, now default; `VICTORY_GUARD_INLINE=0` = old).
- **Replay is for pictures, not for absolute cost.** `victory replay` is deterministic at picture level
  (per-stream digests), but sort/scan kernels read element counts from captured memory and ran >= 100x
  their live cost (bece/d523/c92d: 0.5-1 s per bind in replay, < 6 ms live). Use replay for 0-px picture
  diffs and per-kernel *direction*; decide perf defaults only on a live A/B.
- **Count the machine, not only the slice.** The user runs other apps (VRChat grew to 20 GB): two
  capture loads were OOM-killed by the 24 GB slice and two runs had to be stopped at 3-4 GB available.
  Check `free -g` *right before* each start (>= 14 GB for a load, >= 10 GB for a replay or build); judge
  a run by PSS, not RSS (memfd views count twice in RSS). Frame capture now streams to disk
  (`VICTORY_CAPTURE_RAM_MIB`, default 512); `VICTORY_CAPTURE_MAX_MIB` bounds the file, not RAM.
- **Known costs of the current design (measured 2026-12-10, use them instead of re-deriving):**
  all title buffers are host-memory imports read over PCIe (7.5 GB pinned; textures alone are VRAM
  images). Plain-VRAM placement cut replay GPU time 41% (tiny dispatches 50x). The pointer guard costs
  ~6 dependent table loads per access, ~300 checks per pixel in `PS_Textured_Eight`; every compute
  declared a 64 KiB LDS array. Replay of wcap-10, 0 px changed: `VICTORY_LDS_EXACT=1` 5386 ms/frame,
  `+ VICTORY_GUARD_TABLE_REGS=1` 4702 (default on since 2026-12-13, keyed; `=0` = per-access table reads), `+ VICTORY_GUARD_INLINE=auto` (compute <= 256 KiB inlined, +15%
  cold build) 3333 (-38%). The world was ~1.6 fps live, GPU-bound (~340 ms GPU per frame; the title
  waits on us, we wait on the GPU).
- **One owner per area, one GPU runner.** Agents edit only their own worktree/branch; exactly one agent
  runs GPU loads/replays and takes A/B requests from the others. Never rerun something that ran away
  or was OOM-killed without changing the cause first.

## Visual correctness: state at 2026-12-14 (measured, do not repeat)

Runs `target/loop/b37..b45`, windowed, warm cache, `VICTORY_PIPELINE_STORE=binary VICTORY_RAYTRACING=off`. Run scripts are in
the session scratchpad and are lost on reboot; each run's `report.txt` banner lists its switches.

- **New defaults this session.** Every one has `=0` to restore the old behaviour, and every translator one is keyed:
  - **Runtime:**
    - `VICTORY_VRAM_POOL` is **off** (`=1` = old). See the first bullet below.
    - `VICTORY_HUGE_TABLES=1` (2026-12-26, **off**, no warm, never run live): 2 MiB pages for the recent root tables' array, the statics a stamp reads and
      the title's 32-bit arena (descriptor heap, root tables, constants; `low_arena.rs` moves unshown pages to fitting file offsets). Read `huge_tables.blocks_{asked,made}` (made far under asked = the machine had no 2 MiB
      blocks to give) and `smaps.t<N>.huge.*` (kB on 2 MiB entries by class, `low4g`, `statics`; written with the switch off too).
      `docs/status/huge-tables-2026-12-26.md`.
    - `VICTORY_IMAGE_SLABS` (default on since 2026-12-26, no warm; `=0` = old): images under 60 KiB share 64 KiB classes (`blocks/slab.rs`);
      rounding 2,458 -> 306 MiB of VRAM (w360, w361: pictures right, no Xid). Read `image_block_{needed,rounding}_bytes` (counted with the switch off too: the most it can give).
    - `VICTORY_STAMP_FILL` on, with `VICTORY_STAMP_FILL_WINDOW_MIB=1` and `_MAX_MIB` bounding the live bytes.
    - `VICTORY_BG_PRECOMPILE_POLICY=book` (`=auto` = old archive-wide speculation during a load).
    - `VICTORY_PLACED_VOLATILE_ORDERED` (default on 2026-12-26, CPU-proved only, no warm; `=0` = old): a small placed texture is hashed before its
      upload, not after, so a CPU rewrite in between is no longer lost; an image reused from another address that shows old bytes is
      replaced in the same bind. Read `placed_volatile.{hashes,hash_bytes,rewritten,reused_old}`.
      The same switch makes the record and hash behind `target::stale` before the upload, for textures of any size (`target/made_fill.rs`): a
      reported write during an upload was lost. A reused image has no hash, so a mark on it always costs a remake (`dirty.unhashed`).
    - `VICTORY_COPY_SETTLE` (default on 2026-12-26, CPU-proved only, no warm; `=0` = old): a texture the GPU copies into (the title's baked ped skin) no longer loses
      the copy to a write or remap of its memory from *before* the copy, to an upload still running, or to eviction. Read `copied.{remade_before,kept,remade_after}`;
      `remade_after` (also logged: `the copy is lost`) = made again for a change after the copy, still possible. `target/made_copied.rs`.
    - `VICTORY_PLACED_VOLATILE_SUBMIT=1` (2026-12-26, **off**, CPU-proved only, no warm): small placed textures the CPU keeps rewriting (the occlusion
      buffer) are compared with their memory again before each submission and written again in place. A bind compares once per `frame::current()`,
      which counts the title's frame-origin waits, not recorded frames. Read `placed_volatile.submit.{checks,rewritten,refused}`.
    - `VICTORY_PLACED_VOLATILE_UNREAD=1` (2026-12-26, **off**, no warm; needs the ordered rules): a small placed texture filled while the CPU could not
      read its memory (a page in a VRAM tile) is compared again later; without it, it never is. `placed_volatile.unread` counts such images with
      the switch on or off (0 = the case does not occur), `unread_remade` the ones made again.
    - `VICTORY_MAP_READBACK` (default on 2026-12-26, CPU-proved only, no warm; `=0` = title memory): a read lock of a texture the GPU
      writes (the exposure value) is answered with a host buffer filled behind each writing submission; it never waits. Read
      `map_readback.{map_buffer,copied,written}`. The water's CPU views do not use `Map` and still read old memory.
    - `VICTORY_VERTEX_FIT` (default on 2026-12-27, CPU-proved only, runtime, no warm; `=0` = old): vertex attributes are joined with the input elements by component count
      where position in the list is wrong, and a pipeline that states no elements takes the title's 24 or 36 byte vertex (position, [normal,] colour, uv). `VS_Bink` read its colour from
      the uv: the cutscene's movies were a blue tint. Also moves the uv of `vs_moon`, `PS_BrightPass`, `PS_PostFXFootage_*`. Check: `the vertex input a list sets` log lines. `pipeline/vertex_fit.rs`.
    - `VICTORY_DEPTH_BIAS` (default on 2026-12-26, CPU-proved only; `=0` = old): the depth bias, clamp and slope of stream pipelines, read and dropped
      before (~8,600 pipelines a run, shadow casters by their values). Dynamic state: no key and no translation moves, but every graphics pipeline
      needs **one warm** (`warm-state-5`); the switch itself needs none. Read `depth_bias.*` and the `depth bias: constant=...` log lines (first 32); a
      frame dump's `depth:` tag ends in `bias=constant/clamp/slope`.
    - `VICTORY_DEPTH_CLIP` (default on 2026-12-27, CPU-proved only; `=0` = old): `DepthClipEnable` of stream pipelines (`D3D12_RASTERIZER_DESC` offset 24,
      ~4,271 pipelines with 0). Dynamic state (`VK_EXT_extended_dynamic_state3` `depthClampEnable` + `VK_EXT_depth_clip_enable`): no key and no translation
      moves, but every graphics pipeline needs **one warm** (`warm-state-6`); the switch itself needs none. Read `depth_clip.*`.
    - `VICTORY_INDEPENDENT_BLEND` (default on 2026-12-27, CPU-proved only, **no warm**; `=0` = old): targets 1..7 of stream pipelines when
      `IndependentBlendEnable != 0` (`D3D12_BLEND_DESC` offset 4, ~2,263 pipelines). Carried in `blend_rest` as dynamic EDS3 blend state;
      `hot_pipelines.rs` records no blend equations, so stored pipelines and warm books stay valid. Dual-source RT0 still suppresses RT1..7;
      requires core `independentBlend` (fallback leaves RT1..7 off). Read `independent_blend.*`.
    - `VICTORY_DEPTH_BOUNDS` (default on 2026-12-27, CPU-proved only; `=0` = old): `OMSetDepthBounds` + `DepthBoundsTestEnable` of subobject 21
      (`D3D12_DEPTH_STENCIL_DESC1` offset 52, ~112 pipelines). Dynamic state (core `DEPTH_BOUNDS_TEST_ENABLE` + `DEPTH_BOUNDS`, gated on `depthBounds`;
      list reset restores `0.0..=1.0`). No key or translation moves, but every graphics pipeline needs **one warm** (`warm-state-7`). Read `depth_bounds.*`.
    - `VICTORY_ALIAS_CENSUS=1` (2026-12-26, **off**, a count, frees nothing, no warm, not run yet): which render-target images share console pages, which are idle,
      and which the title's own barriers gave up (`LayoutAfter = UNDEFINED`, not begun again). Read `alias_census.*` and `<out>/alias-census.tsv` (one line an image).
    - `VICTORY_FORMAT_STAND_IN=1` (**off**, not run yet, no warm): a B5G5R5A1 / B4G4R4A4 / R9G9B9E5 texture with unordered access is made as RGBA8 /
      RGBA16F where the device cannot store to it. The title has one such full-screen target (86); without the switch its compute writes are lost.
      And the shadow of a CPU-mapped texture (glyph cache, `target/mapped.rs`): copied before the upload and, for packed linear rows,
      uploaded from that copy; where the image's bytes are not known (reused image, crossed uploads) mip 0 is written once in full.
    - `VICTORY_TURN_LIMIT=0` (2026-12-26, title patch, runtime, no warm, never run): a fast camera turn is not taken for a camera cut, so it keeps its motion vectors. Unset = the title's own limit.
  - **Emitter (keyed, so a change needs a warm):**
    - `VICTORY_LANE_EXACT_LOOPS=narrow`. The default; `=0` = old split plan, `=1` = every region.
    - `VICTORY_ROTATED_LOOPS` (default on 2026-12-19; `=0` = node splitting): a rotated loop entered at two blocks by one
      uniform SCC test gets one fused header. Four archive programs change (`CS_ReconstructRaymarch{ClassifiedNoAlpha,
      ClassifiedFull,_Low,_High}`) and all leave the per-lane state machine: `8e2d5008` 23.6k -> 18.0k lines, hot loop
      21.4k -> 2.5k lines and 285 -> 15 global loads per trip (static, `scripts/kernel-static`).
    - No switch (2026-12-26, CPU-proved only, needs a warm): an LDS barrier due under an open lane guard of the entry block is emitted (d2c25592: `ds_write`, then
      `ds_or` raced between the halves); in other blocks with `VICTORY_LDS_NO_SKIP` (keyed, default on since w362, `=0` = old:
      no more dark squares on car doors; about 0 ms a frame in sum). `VICTORY_BARRIER_CLOSED=1` (off) also sends nine programs with an `s_barrier` to the per-lane state machine: +1.0 ms. `VICTORY_MASK_LANE_BITS` (default on) handles EXEC halves written from
      registers and 64-bit constants whose dwords differ. `VICTORY_MASK_LANE_BITS_QUAD` (default on 2026-12-26, keyed, CPU-proved only; `=0` = old) computes `Atom::Quad(_)` mask bits directly from source operands before writing and keeps `quad_fix` sources observed (4,879 sites across 1,510 `s_wqm` programs, 0 plan/emit skips; shard `0/20` PS 38/357 changed, 0 regressions). `VICTORY_SAVEEXEC_EXEC` (default on 2026-12-26, keyed, CPU-proved only; `=0` = legacy `S0 op S0`) fixes `s_and_saveexec_{b32,b64}` and `s_or_saveexec_{b32,b64}` to combine per-lane truth of `S0` and `EXEC` (`0`/`1`).
    - `VICTORY_MASK_HALVES` (default on 2026-12-27, CPU-proved only, needs a warm; `=0` = old): half a wave64 lane mask copied by `s_mov_b32` / `s_cselect_b32` and then used as a number is the
      wave's 32 bits, not the lane's one. Two archive programs change, `CS_ClusterLightsWorldSpace` `993228c8` and `..IntensityBased` `e7f24940` (which lights reach which cluster): they kept no light but the first of
      each 32. Barriers in the module 11 -> 43; GPU cost not measured.
    - `VICTORY_LANE_EXACT_FAR` and `VICTORY_WATER_REJECT` (both default on since 2026-12-26, `=0` = old, CPU-proved only, need a warm): exact wave counts in two
      cascade shadow writers whose body is past a branch's reach (3 -> 40 / 49 barriers), and no radiance from invalid rays in the water resolve. `docs/vodka-rules.md`.
    - `VICTORY_WRITELANE_NO_EXEC` (default on 2026-12-26, CPU-proved only, needs a warm; `=0` = old): `v_writelane_b32` writes its lane whatever EXEC holds (RDNA2 ISA). `e0679769` and
      `2cb99cc6` (ptfx `CS_FarScatter_*`) spilled a mask with it under a narrow EXEC, read 0 back and lost every store of such a group.
    - `VICTORY_SPILL_MOVREL` (default on 2026-12-27, keyed, CPU-proved only, needs a warm; `=0` = old): an indexed register move (`v_movrel*`) no longer turns off the per-lane spill
      slots of the whole program. EXEC saved in such a VGPR came back as one lane's bit for every lane (`650ebbd7`, `eb745a0b`: billboard `CS_RaytracingResolve`). `emitter/spill_lanes.rs`.
    - `VICTORY_STALE_LANES=1` (2026-12-26, **off**, CPU-proved on a test program): a lane that skips an `s_cbranch_execz` region sees the words
      `v_writelane_b32` left there. No archive program is known to need it; 12 vehicle `CS_RaytracingResolve` programs change.
    - `VICTORY_LDS_TABLES` (default on 2026-12-27, keyed, CPU-proved only, needs a warm; `=0` = old): a table each lane fills and its neighbours read behind one mask skip is ordered between the
      two halves also where the program fills it in a loop or ends twice (`CS_TemporalResolve{Alpha,Water}`, `CS_EntityMaskEdgeFade`: five programs read entries the other half had not written). None is bound in w381 or w400.
      `ARCHDIFF_LDS_OPEN=<hash>` (test `lds_open_runs`) runs a program half after half, either half first (`ARCHDIFF_UPPER_FIRST=1` elsewhere), and names the LDS words that race.
    - Five faults the console census found in bound compute programs (2026-12-26, all keyed, default on, `=0` = old, need a warm, CPU-proved only, GPU cost not measured):
      `VICTORY_LDS_READ_FIRST` (a barrier between LDS reads and a write after them: water `CS_Sweep`), `VICTORY_LDS_LOOP_BARRIERS` (LDS phases inside a loop every
      invocation runs together: water foam `b8f16acb`), `VICTORY_SDWA_SOURCES` (`v_mul_u32_u24`, `v_cmp_class_f32` ignored their SDWA selection: hair strands),
      `VICTORY_WAVE_REDUCE_SMALL` (a wave64 reduction in a group of at most 32 threads: `5f7acb70`), `VICTORY_UNSET_SGPR` (a phi with an SGPR nothing ever set lost the
      root table and with it the stores behind it: `CS_Alpha_Schedule` `667cc1a5`, light probes).
    - No switch (2026-12-26, CPU-proved only, needs a warm): in a wave64 compute program on a 32-lane host an SGPR (or SCC) the hardware does not load, read before it is written, starts as 0
      (`emitter/unset_words.rs`). Each half had its own leftover word, and a loop bounded by one hung in its barrier. `sim::with_poison` shows such a hang on the CPU.
    - `VICTORY_LANE_FF1_REUSE`, `VICTORY_LANE_UNIFORM`, `VICTORY_INLOOP_RESOLVE_LCA` = `auto` (2026-12-26, off; nothing left to save in 3971f541 and 8301c3da since `VICTORY_LDS_NO_SKIP` is on): on only in programs where one
      exchanged wave mask answers three or more later ones: 8 of 1,021 compute programs, 39 barriers fewer. `docs/status/lane-auto-2026-12-26.md`.
    - `VICTORY_LANE_EXACT_WAVES`: the exact plan for k x 64-thread groups (tiled shadow writers).
    - `VICTORY_LDS_BARRIER_UNIFORM`.
    - `VICTORY_INTERP_F16`: `v_interp_p2_f16` writes an f16 into op_sel[3]'s half.
    - `VICTORY_INTERP_F16_KEEP` and `VICTORY_INTERP_MOV_F16` (both default on 2026-12-27, keyed, CPU-proved only, need a warm, GPU cost not measured; `=0` = old): `v_interp_p2_f16` keeps the other half of its register,
      and `v_interp_mov_f32` of a half-precision row copies the parameter's halves, not a full float (`ptfx_PS_alphathreshold_mv_uvdistort` `4ef2821e` computed -7.7e13).
    - **Pixel and mesh programs against the console (2026-12-27):** `CONSOLE_LIST=<file> ARCHDIFF_SAME_MATH=1 ARCHDIFF_BOOLMASK=1 ... --lib pixel_census --no-capture`; `PIXEL_SETTLED=<file>` goes on where it stopped, `PIXEL_FOR=<s>` ends it, `CONSOLE_FIRST=1` names the first
      difference. No faults: `image:missing` in `PS_*AlphaPrepass*` (the simulator has no interlock), `mrtN: no such output` (outputs are packed by `CB_SHADER_MASK`; the module routes them), one or two pixels of `PS_DeferredTextured_{4dbafe93,9e3a1555}` (a wave-wide branch: which pixels share a wave).
    - `VICTORY_CVT_RPI`: round half up.
    - `VICTORY_BLOOD_SPIRV_DCE` (2026-12-27, default on, `=0` = the Rust walk; not keyed, as it changes no word: 3,235 cached modules three ways): `guard_coalesce::pure_dce` runs in
      Blood, 4.5-7.9 times faster than before (the same walk in safe Rust ties); translation time only, whole-translation gain not measured. The emitter's source changed, so the next load needs a warm. `emitter/pure_dce_blood.rs`.
    - `VICTORY_LATE_FOLD=1` (2026-12-28, **off**, keyed, CPU-proved only, needs a warm, never run on a device): the last look at a finished module. Helper functions nothing calls any more leave it (size only: the driver drops them, so no
      GPU time), then the guard's snapshot variables and the range algebra the expanded resolves left are folded. `1e0c7e3e` 1,064 -> 731 ops (849 without the uncalled ones), with the nine switches of `ab-emit-all` 923 -> 660 (708); 599 compute modules
      -4.7 % (-1.2 %) in what runs, 1,306 graphics -3.6 %. Judge it by a paired A/B, not by the `tax` line, which counts uncalled functions. `emitter/{late_fold,late_fold_parts,uncalled}.rs`; a sweep over cached modules: `LATE_FOLD_SPV=<dir>`, test `late_fold_sweep`.
    - `VICTORY_LEGACY_MUL_OPT=1` (2026-12-27, **off**, keyed, CPU-proved only, needs a warm): pixel and vertex programs drop the DX9 zero test
      beside a finite factor, as compute and mesh do. Static, from cached SPIR-V: at least 0.3-0.8 % of the ops of the top pixel programs. Do not expect
      more from the legacy multiply: the guards left test factors nothing can prove finite, NVIDIA offers no `f32` flush-to-zero mode, and the console's
      MAD is not fused. `emitter/legacy_facts.rs`.
    - `VICTORY_BRANCH_FUSE=1` (2026-12-28, **off**, keyed, CPU-proved only, needs a warm, never timed on a device): two selections in a row on one condition become one
      (a texture view's 2D/3D branch, once a tap). 13-18 a tiled-lighting pixel program, 16 in `8a807bf7`; static: -1.6 % (`TL_PS_*`) and -0.6 % SPIR-V instructions, `OpSampledImage` 63 -> 49 in
      `000d0757`; guarded loads unchanged. Nothing is speculated or copied. `emitter/branch_fuse.rs`; before and after of a run's modules: `BRANCH_FUSE_CACHE=<SPIR-V folder>`, test `cached_tiled_lighting_programs`.
    - `VICTORY_PACK2_CHANNELS` (2026-12-22, CPU-proved only): the high halves of a packed 16-bit parameter row travel in their own
      `Location` 0..=6, which pixel *inputs* and vertex *outputs* now use (colour outputs keep theirs). 1,169 pixel programs (ped, vehicle,
      particle, glass families) read a wrong value before. `docs/status/pack2-row2-2026-12-22.md`.
    - `VICTORY_SAMPLER_HEAP` (default on 2026-12-26; `=0` = old): samplers a program takes from the sampler heap are read from the heap, not from
      root table 0 (870 of 3,092 modules; wrong ped cap, fence, wall and lens textures). `docs/status/sampler-heap-2026-12-26.md`.
    - `VICTORY_READFIRST_WIDE` (default on 2026-12-26, CPU-proved only; `=0` = old, `=chains` = no buffer loads): a `v_readfirstlane` of a word that is
      the same in every lane (loop counters, words made by other lane reads, loads at one address) makes no workgroup barrier. 117 archive programs
      change, 69 leave the exact plan; `9e89c994` (fog volumes) 28 barriers -> 0.
    - `VICTORY_SAMPLER_PICK_REUSE=1` (2026-12-26, **off**, CPU-proved only, needs a warm): one sampler hash for all samples through the same
      sampler. 272 cached modules: 8,541 -> 1,678 hashes, SPIR-V -7.5 %; `emitter/pick_reuse.rs`.
    - `VICTORY_GUARD_ROW_SHARE=1` (2026-12-27, **off**, keyed, CPU-proved only, needs a warm; only with the flat guard and `VICTORY_ZERO_REDIRECT`): loads of one record behind one
      check (the 16-byte rows of a descriptor) share one guarded address instead of a zero-page select each. 25 top cached modules: guard selects 2,603 -> 2,287, SPIR-V ops -0.35 % (ped pixel
      programs -1.4 %, -27 % selects). Static counts only; GPU time not measured. `emitter/guard_row_share.rs`.
    - `VICTORY_TAA_WIDTH` (2026-12-26, on only with a `VICTORY_OUTPUT` that is not 16:9; `=0` = the title's 2560) and `VICTORY_PYRAMID_4X3`
      (the same rule; the 4x3 depth pyramid reads all 12 texels, so nothing seen through a gap is culled): CPU-proved only. `VICTORY_OUTPUT` is in the key as the width written, so an
      ultrawide run warms a folder of its own and a normal run's does not move. `docs/ultrawide.md`.
    - `VICTORY_POS_W` (default on 2026-12-26, CPU-proved only, needs a warm; `=0` = old): the position w of a pixel program (`POS_W_FLOAT`) is clip w, the linear
      view distance, as on the console; we passed `gl_FragCoord.w`, its reciprocal. 4,553 of 12,101 pixel programs read it (G-buffer view rays,
      distance fades, glass depth for the depth of field). `POS_W_CENSUS=list ARCHDIFF_STAGE=ps ... pos_w_census` lists them. `emitter/pixel_inputs.rs`.
    - `VICTORY_QUAD_SWIZZLE=1` (2026-12-26, **off**, CPU-proved only, needs a warm): the title's hand-made `ddx`/`ddy` (`ds_swizzle_b32` quad broadcasts) in
      pixel programs are one quad operation where the quad is together, and share one ballot a block elsewhere. Terrain -12 %, foliage -7 %, ped -1 %
      SPIR-V instructions; more with `VICTORY_QUAD_KILL=1`. `emitter/quad_swizzle.rs`.
    - `VICTORY_SAMPLE_C_PCF`: z-compare of `image_sample_c*` when `SAMPLER_STATE` is off; it used to return raw depth.
    - `VICTORY_GATHER_LEVEL`, `VICTORY_CS_SAMPLE_GRAD`, `VICTORY_A16_BIAS`, `VICTORY_CUBE_FACE_COORD`.
    - `VICTORY_QUAD_MASK_DYNAMIC` (2026-12-26, **off**, not run yet; not keyed): one quad-mask pixel twin a program, the mask in a push-constant word
      at offset 124, instead of one a mask. Every pipeline layout gains the range, so the first use may need a whole pipeline warm (no
      retranslation). Old `|quad:<hex>` book lines read as `|quad:dyn`; the shared book then holds both kinds, each run reads its own.
    - `VICTORY_INTERLOCK`: fragment shader interlock for the 10 POPS programs, found by `DB_SHADER_CONTROL` bit 16.
    - `VICTORY_IMAGE_ATOMIC64` (default on 2026-12-26, CPU-proved only, never loaded, needs a warm and `fragmentShaderPixelInterlock`; `=0` = old): the 64-bit
      `image_atomic_umax` of the glass prepass (nearest depth with normal and roughness, `6472fd7a`, `7636118b`; 683 pixel programs) is done under the interlock; it was skipped, so the
      alpha reflection tile list stayed empty and glass had no reflection. Read the indirect words of `12349d67` / `d3d87b4f` in a frame dump (were `[0,1,1]`). GPU cost not measured.
      Its 14 bound programs are 0.15-0.23 ms a frame in all (w406), so it is not the cause of a slower frame.
    - `VICTORY_ATOMIC64_TIGHT=1` (2026-12-27, **off**, keyed, CPU-proved only, needs a warm): the critical section of those programs is the atomics alone and
      unordered, not the whole program in primitive order. Same instructions otherwise; the POPS programs keep the whole one. `emitter/interlock_tight.rs`.
    - `VICTORY_QUAD_KILL` (default on (`1`) since 2026-12-26, `=0` = old, keyed; w369b: hair and fence edges clean, w381 paired: +0.017 ms a frame over 154 programs, whole frame +0.0 %): an alpha-killed pixel runs on while its quad has a live one
      (`=1`, a quad vote at the kill) or to the export (`=all`), so implicit derivatives, texture levels and quad reads of its neighbours stay
      defined at cutout edges (hair, foliage, fences). Programs whose stores are not proved silent keep the old form. `docs/vodka-rules.md`.
      4,859 of 12,056 pixel programs change, 205 of the 1,105 bound ones sample or read the quad past a kill; median +1.8 % (`=1`) / +0.5 % (`=all`) SPIR-V.
    - Device-detected: `VICTORY_MAX_RECONV`, `VICTORY_QUAD_CONTROL`, `VICTORY_COMPUTE_DERIV` (`VICTORY_SPV_FEATURES=0` = none).
  - **Cache folder:** the device's SPIR-V feature bits and the interlock bit are part of the SPIR-V cache folder name
    (`-sf<hex>`, `-il`). A new driver or GPU means a cold warm.
  - **Warming:**
    - **Loads w340 to w353 (2026-12-26, 11:11 to 15:00) ran shaders translated by the 10:43 emitter:** the translator id was taken from another
      checkout's sources (a build script reused with its `env!` path), so no emitter change after `34e513ad5` was live in them. Fixed; `scripts/warmd` now
      refuses a binary whose id is not from its own checkout (`victory translate --translator-from`; `WARMD_ANY_SOURCE=1` = go on).
    - **The driver's own disk cache is off for a run with the binary store (2026-12-26, `VICTORY_DRIVER_DISK_CACHE=1` = old).** With it on, every stored
      pipeline carried a 2 MiB dictionary, on disk and in host memory (~5 GiB a load). The driver also trains one inside a process after 300-400 compiles: the store
      refuses such entries and the offline warm goes on in a fresh process (`round N done`). `docs/status/driver-dictionary-2026-12-26.md`.
    - **`scripts/warmd` must run with the load's own `VICTORY_CACHE_DIR`, `VICTORY_PIPELINE_STORE` and
      `VICTORY_RAYTRACING`** (2026-12-16: a warm into the config's `~/gta6/cache` left the load on
      `~/.cache/victory/cache` with 788 queued, 114k null binds and a black world). With them it takes 7 min
      after a translator change (`WARMD_JOBS=28 WARMD_MAX=22G WARMD_RAMP_MIB=384`: 25-28 compiles at once).
    - `scripts/warmd` counts the keyed switches that are set as part of "up to date" (since 2026-12-25), and four that
      are no translation switches: `VICTORY_QUAD_MASK_DYNAMIC`, `VICTORY_WG_FOLD`, `VICTORY_WG_FOLD_MAX_KIB` and `VICTORY_WG_FOLD_SUBGROUP`
      (since 2026-12-26; the soak's `warm-built*.idx` names the fold's three too, so an older index is dropped once), so
      `scripts/load --warm <name> VICTORY_X=1` builds that switch's shaders.
    - A/B top-up warms now run one translate thread per 768 MiB of the ceiling (26 at 20 GiB).
- **The VRAM pool cut big views: proved, the cause of the black probe lighting.**
  - **What:** the title scatters a GPU buffer's pages over pool chunks, so a stamped view reached only its first
    device-contiguous run.
  - **Proof, b38d (pool on) vs b39d (pool off):**

    | | pool on | pool off |
    |---|---|---|
    | screen-probe ray list | 15 % | 100 % |
    | ray directions | 26 % | 100 % |
    | ray radiance | 88 % | 100 % |
    | ray radiance words non-zero | 0 | 576k of 1M |
    | lit at 75 s | 0-8 % | 27 % |

  - **Tried and failed:** growing pool views over later runs (`VICTORY_POOL_GROW`, off): no contiguous VRAM to grow into.
  - **Real fix:** per-buffer chunk placement. Not started.
- **Small cut views, pool off: fixed by `stamp_fill`.** 4.9k views of 4 MiB or less had readable tails that were never
  imported. Now `clamped_short` is 6-372.
  - The first version (b43) made 12k host imports, one per growth step: 2.4 s/frame CPU.
  - Now 1 MiB grid windows double a continued import: 1.6k made in b44.
  - `import.live_bytes` was never decremented for displaced imports; fixed.
- **Lighting came back (b43, narrow + stamp_fill):** the tiled-lighting target was 61 % lit at 75 s, RGB max 0.48/0.75/1.
  - Without `narrow` (b42): ambient only, max ~4.5e-4. The ray-bin offset kernels gave half-wave sums and scans.
  - `SAMPLE_C_PCF=0`: worse (10 %, red-only).
- **The blocker now: skinned-mesh wedges at depth 0.**
  - Flat-coloured triangles next to characters. RT0 is written, and the material twin reads scene depth 0, so the
    pixels count as sky.
  - b44 per-draw `depth:` tags (new, `frame_dump/draw_ds.rs`): every G-buffer draw is `T1 W1 GREATER_OR_EQUAL`
    (reverse-Z, cleared to 0). So the fragments are rasterised at z == 0: the vertices are broken.
  - At 75 s one draw (`b9adf17360a237a7` MSNC_VS_TransformSkinD + `9e93b8cb9fa4a3a8`, `draw_mesh(3x1)`) covered the
    whole frame and lit was 0 %. **The wedges are why lighting comes and goes between captures.**
  - Its `[VIEWS]` show `table0+0x0` (stride 64) holding `ffffffff` at +0x18 and `-5.9e36` at +0x3c.
  - The mesh programs match the console on the CPU on random data and on word patterns (`archdiff/tests_wedge.rs`). A
    killed console vertex is `(x, y, -1, 1)`, beyond the far plane in reverse-Z.
  - Suspects: input data (wrong view/offset), or the console's primitive assembler discarding non-finite vertices
    where NVIDIA rasterises them.
  - **b45, A/B plain vs `VICTORY_MESH_PROBE=wcull:far` (`--dump-at 60,75,90`, `target/loop/b45/ab-live.txt`):**
    - Plain: G-buffer RT0 at 75 s is only wedges, flat brown/grey planes. Lit is 23 / 0 / 32 % at 60 / 75 / 90 s.
    - wcull:far: RT0 at 75 s shows the real scene (faces, hands, a cap, buildings, palms;
      `docs/status/b45-wcull-gbuffer.png`). One red wedge remains, fanning out of a mouth, so some broken vertices are
      finite and inside the FAR bound.
    - wcull:far lit: 8 / 18 / 1 %, not better. The cull alone does not restore lighting.
    - wcull:far GPU time: -18 %, mostly lightAtlas, -52 ms/frame.
    - Conclusion: discarding broken vertices removes most wedges. The source is still a bad position, likely bad input.
      Next, find why the skinned mesh reads those words before making a cull the default.
  - An uncommitted, unreviewed WIP of a mesh NaN-cull switch is in the worktree `.claude/worktrees/agent-aa0be070e6073c5c0`.
    Re-derive it; don't merge it blind.
  - **2026-12-16, ruled out as the wedge cause (runs b86-b97, `--dump-at 55..95`, streak = draw-local ped RT0 rows with
    skin id 29 wider than 75 %).** Plain b86: 2 of 8 snapshots streak. Early fences (`VICTORY_FENCE_SERIALIZE=1`, b87):
    2 of 8. Value-wait ordering (`VICTORY_VALUE_WAIT_HOLD=1`, b96): 4 of 8. Skipping the skinning programs found only in
    the second skin batch (`VICTORY_SKIP_SHADERS=32763db3,296a6bf9,043bea6c`, b97): 6 of 8.
  - **On Linux `host::read_into` is a stub that always says "not readable"**, and a value wait counted that as met, so
    every in-list `WaitOnValue` looked met. Waits now read through `process_vm_readv`. Measured with real reads
    (b92, serialized): 1,899 waits unmet at submit, all met later by a list not submitted yet.
  - **The title orders its five queues with in-list value waits** (`value_wait.*` counters; `value wait events of a list`
    log lines; queue `Wait` is never called). One graphics queue and four rotating compute queues. Per frame, the
    compute list waits for labels `fb10`/`fb68`/`fbe8`, writes `fb18` after 5 commands and `fbf0` at its end. The
    graphics lists wait for `fbf0`/`fb08` and write `fbf8`. Labels hold the frame number.
  - **`VICTORY_VALUE_WAIT_HOLD=1` (off, runtime, no warm): console order for those waits.** A submission is cut at lists
    whose wait is not met. Each list's label writes go out at issue, in recorded order between its waits, so a write
    recorded before a wait is not held behind it. The queue holds through `record::xqueue`, and label fences are read
    by its poll.
    - Whole-submission holds (b93): 0.44 fps, 61 holds hit the 2 s limit (cycles).
    - List cuts only (b95): 66 hit the limit.
    - Ordered write segments (b96): 1.78 fps steady, 2,366 holds, 9 hit the limit.
    - Streaks unchanged, so it stays off.
    - shortcut: a mid-list wait holds its whole list's commands.
  - **`VICTORY_SKIN_ALLOC=1` (off) logs each ped skinning dispatch's output range** at record time (`skin alloc overlap`,
    `skin_alloc.*`). The title records frame N+1's skinning before frame N's present, and packs ranges tightly in a
    ring. So present-count "same frame" overlaps are not evidence of a clobber.
- **Also open:**
  - **Skin and hair unlit:** class 29/6 pixels 0 while cloth (class 7) is lit. The skin/hair TL pipelines are made; tile
    classification or their inputs are the suspects. Dump `TL_PS_PBR_MATERIAL_SKIN/HAIR` with the TL args snapshot.
  - **Lit vs. sky:** the lit scene is ~1000x dimmer than the sky (sky paraboloid 1017, TL ~1.5). A double exposure is
    suspected: `PS_ResetExposure` writes buffer elements 0/1, `PS_CompositeNMB` loads an image at x=2.
    `VICTORY_UAV_TEX_BUFFER` (2026-12-19: default = the three exposure pixel programs only, `=1` the old wide form that
    branched 651 pixel programs incl. `PS_PedAlphaPrepass_*` and every skinning kernel and broke `at-92` ped clothing, `=0` off;
    CPU-proved, see `docs/vodka-rules.md` "Exposure texture, narrowed").
  - **TAA:** the output alternates between a black and a washed-out frame.
  - **lightAtlas** (`5b5e531f`) is the top GPU cost, 110-256 ms/frame, and still hits the 65,535 loop bound.
    - Its loop runs from the wave-min to the wave-max depth slice of a LUT at table0+0x240. It is never infinite on
      legal data.
    - Suspect: the LUT's typed-format code is stamped 0, so R16G16_UINT pairs are read as dwords. The log now prints
      `code=`/`stamped=`.
    - vodka's `shaders/replace/2561af9577c47289.compute.hlsl` header documents the program.
- **vodka (skuza-oss/vodka, GPL-3.0):** ported rules are listed in `docs/vodka-rules.md`, per family.
  - vodka has nothing on the screen-probe RayMiss/Inject/ActivateProbes chain.
  - Its replacement-shader headers are region-by-region console semantics: use them as specs (user policy: no HLSL).
- **Measured cost of tooling:** `VICTORY_DUMP_IMAGES`/`--frame-dump` runs are not perf runs. b44's 0.65 fps had dumps on.

## Lighting and frame time: state at 2026-12-11 (measured, do not repeat)

Warm cache, street scene, `--window`, `--max-rss 20480` (`target/loop/{oc1..oc4,bs1..bs3,rr1,tl1}`).

- **Fixed: opaque world culled away by a 64 MiB offset clamp** (`db11c364`). The emitter clamped SMEM/MUBUF byte
  offsets to 64 MiB; the title's instance buffer is 174 MB, so `CS_*_BatchCull` read every batch header past
  64 MiB as zero (found on the CPU with `archdiff::capture_cs`). Unclamped under the pointer guard
  (`VICTORY_OFFSET_CLAMP=1` = old): indirect mesh draws with non-zero args 6.3 % -> 12.9 %, palm tree and street
  detail in G-buffer RT0. Building walls are still black in RT0.
- **Native write masks (`CB_TARGET_MASK`), 2026-12-12, CPU-proved only.** Archive-built pipelines wrote every channel of
  every target, so blended G-buffer overlays (pass #23) could overwrite RT0.a = the material id. Where the mask sits in
  the `0x4005d8xx` block is not known offline (state blocks are made at run time: not in `shaders.rpf`, its unpacked
  containers, the exe or a vcap). Each run's **write-mask census** finds it per block layout (`tail_end` 0x11c vertex,
  0x170 mesh) against each pixel program's own `CB_SHADER_MASK` (native header 0x13c) and applies it (dynamic
  `vkCmdSetColorWriteMaskEXT`; no pipeline key, no retranslation, no re-warm). Read the log: `write-mask census:` lines
  (per-layout rates and verdict), `CB_TARGET_MASK found at tail_end - N` (applied) or `not located` (every channel),
  `write mask: a multi-target pipeline keeps RT0 channels: ...` (G-buffer pipelines with RT0 != 0xf), `write masks:`
  summary (RT0 histogram). `VICTORY_TARGET_MASK=0` = old (every channel), `=<N>` = fixed position; frame dumps show
  each pass's `writes=[...]`.
- **Dual-source blending, 2026-12-12, CPU-proved only.** Transparent draws into the lit HDR target (`PS_Textured_Eight`,
  `PS_Textured`, `PS_AlphaTransmission`, ptfx, glass; `bs3` capture) blend `[ONE, SRC1_COLOR, ADD, ONE, SRC1_ALPHA, ADD]`:
  the CB takes `mrt1` as source 1 of target 0, and our `mrt1` was `Location 1`, so source 1 was undefined. Now
  (`victory-gpu/src/pipeline/dual_source.rs`): a bind whose RT0 blend reads `SRC1_*` on a device with `dualSrcBlend` is
  its own pipeline key, GPL fragment part (`<hash>|dual`) and warm entry (`hot-pipeline|g|...|dual`); its pixel module is
  rewritten at pipeline creation (`dual_source_spirv.rs`, word-level: `Location 1` -> `Location 0 Index 1`, outputs at 2+
  become `Private`), targets 1..7 get write mask 0. Translations, the translator hash and every other pipeline key are
  unchanged (no re-warm). No `dualSrcBlend` or `VICTORY_DUAL_SOURCE=0`: `SRC1_*` read as `SRC_*` (`dual_source.fallback`).
  Log: `dual-source blending: SRC1_* factors ...` (once), `dual-source variant: pixel shader mrt1 is Location 0 Index 1`;
  counters `dual_source.{rewritten,unchanged,refused,fallback}`.
- **Update 2026-12-12 (`dl1`, `bs3` capture; supersedes "tile classification" below as the first thing to fix).**
  (1) **The lit HDR target holds only red**: pass `VS_TiledLighting`/`TL_PS_*` (`#72`) has channel maxima R 1, G 0, B 0
  in every plain run since at least 2026-12-11 15:50 (and `#88..#92` copy it); with `VICTORY_FRAGMENT_TEST=id` all
  channels show, and other FP16 targets dump all channels, so the TL shaders output G = B = 0 (cause being looked for).
  (2) **Pass PNGs keep alpha: `magick x.png -alpha off` before judging coverage** (a transparent RT0 looks like a full
  white scene in a viewer). With alpha off, `dl1` RT0 at 105 s shows road, palms, awnings and the building's floors
  (47.9 % non-black); `bs3`'s capture at 3675 had scene depth 0.0 on ~94 % of pixels and the material twin 93.4 % sky,
  so the TL band there is downstream of missing geometry, not of the mask shader. (3) A pass close now moves depth
  to GENERAL too (`7fa5e1cb`; was left in DEPTH_STENCIL_ATTACHMENT_OPTIMAL while compute read it as GENERAL): lit
  5.4-7.0 %, unchanged. (4) `archdiff::capture_cs` on `bs3` is starved: the cull kernels read 4k-671k addresses the
  capture does not hold since the clamp fix, so its "620 of 4597 draws visible" is not evidence yet.
  (5) **Test-only edits no longer re-warm**: the translator fingerprint skips `#[cfg(test)]` modules (`b6770cd9`;
  before it, an `archdiff` edit started `dl1` on an empty SPIR-V cache with 372 big computes never compiled).
- **Lighting blocker: tile classification, not the TL shader math.** With every `TL_PS_*` painted red (`tl1`,
  `--dump-at 75,105`), the lit target is 4.7-9.9 % non-zero while the G-buffer is 42-54 %: the `VS_TiledLighting`
  draws cover only one horizontal band of 16x16 tiles. `VS_TiledLighting` draws a tile only when
  `CS_MaterialTiles` set its material bit; that comes from `CS_GenerateMaterialMasks` (8a807bf7cf216f60), which
  treats a pixel as sky (mask 1.0, no material) when its depth SRV (table `+0xdc0`) loads exactly 0.0, or when a
  per-8x8 flag image (`+0x680`) is non-zero. **Next:** check what that depth SRV resolves to (the GPU-written depth
  image, or a texture made from title memory that is zero); the planned tool is `VICTORY_DUMP_VIEWS=<hash>`
  (every view of a shader's root tables in the frame dump, with its shape and whether `hazard::placed_owner`
  maps it to a GPU-written image). The `exp ... compr` decode (`export.rs`) and the D16-in-D24 EQUAL depth
  (`depth_copy`, same `0x37800080` scale as the VS) were checked and are right. The shown frame goes black, then
  flat cream: the auto-exposure scales up a nearly empty lit target.
- **Replay does not reproduce the world for lighting**: `oc3`'s capture replays with the G-buffer at 0 % (live 42 %)
  and 20 targets unreadable; use live runs with `--dump-at` for this chain.
- **Frame time: measure only on plain loads.** A plain load (`rr1` side 0) is GPU-bound: 418 ms/frame wall, GPU busy
  308 ms (74 %), ~2.3 fps steady. With `--capture` + `VICTORY_PASS_TARGETS` (`bs1`/`bs3`) the same scene reads
  0.8 fps and GPU 31 % busy: the tooling, not the title. Top GPU costs: `smh_sim_*` hair solver (~60 ms/frame),
  `CS_Gather_Classified_0` 34-40 ms/bind, `CS_UpdateParticles` 15-25 ms, `CS_ScreenProbes_TraceRays*` 10-15 ms.
  **`--dump-at` is not plain either**: it sets `VICTORY_PASS_TARGETS=1`, so every `--screenshot last` capture also
  read back ~16 pass targets; at ~1 fps that was every frame, 550-630 ms of `dl1`'s 941 ms frame on the present
  thread with the GPU idle (its "GPU idle 646 ms"). Periodic captures are now held to 10 % of wall time
  (`VICTORY_SCREENSHOT_DUTY`, `63dccd9c`). Counter rows past the 64th thread name were all charged to that name
  (`guest-32` in `dl1`): fixed (`f7ee9822`, `other-threads` row).
- **Queue path** (`1756a49d`, `8f68ae53`): every submission waits for the previous one to finish on the GPU before
  recording (one in flight), and a queue `Signal` sets the title's fence at the call, so that slot wait is the title's
  only throttle against rewriting in-flight memory. `perf queue` lines (from `queue-timeline-*.txt`, needs
  `VICTORY_GPU_TIMESTAMPS=1` for the second line) split GPU gaps into *serial* (after a slot wait: what ring depth
  recovers) and *starved* (nothing handed over). Opt-in A/B: `VICTORY_RING_DEPTH=2` (banks, submission k waits for
  k-2) together with `VICTORY_FENCE_ASYNC=1` (Signal told when the GPU passed it); depth without async fences risks
  the title overwriting in-flight data (the likely end of the 2026-12-11 rotating-ring run).
  **VRAM shadows default on (w137, 2026-12-19):** `VICTORY_VRAM_SHADOW` (`=0` = off; discrete GPUs only) gives a
  GPU-written range at a page offset its own device buffer. w137: 10.5 fps, GPU 77.3 ms/frame vs plain 8.3 / 9.4 fps,
  91.4 / 88.1 ms; GatherCopy (eed314ce, 7-10 ms) left the top list; picture unchanged (lit 90-91 %). `_SMALL=1` adds nothing (10.1).
  **Shadows lost by luck (2026-12-26, runtime, no warm; w332, w345, w379: no window lost, `993228c8` kept its shadow, picture right, frame time the same as a lucky run):** `VICTORY_SHADOW_WINDOW_HOLD` (default on, `=0` = old): a host import no longer
  displaces a live shadow's window until the next 250 ms tick (`993228c8` 0.02 or 0.95 ms a frame by luck; read `vram_shadow.window.hold.*`, `window.lost` should fall to ~0).
  `VICTORY_SHADOW_EDGE_REWRITES=<n>` (default 2, `=0` = old): a large shadow adopts n whole-edge rewrites before it goes home with a ban (`edge.rewrites_adopted`, `demoted.edge_write`).
  `VICTORY_SHADOW_CANDS_EXPIRE=1`: the table of candidates was full of ranges seen once in every run since w300, so a range whose ban had ended often never came back
  (read `vram_shadow.cands.{turned_away,expired}`; `unripe` over 4,096 = full). In w332 it kept the trace of the small ranges armed to the end of the run
  (`execute_indirect.flush` 1.1 -> 13.2 ms a frame); since then a range is looked at only when ripe and possible (`cands.obstructed`, `shared.armed` must end 0; w345 still ended at 1, `flush_bind` 6.2 us against 1.3: do not use `=1`).
  `VICTORY_SHADOW_CANDS_EXPIRE=home` (off; w379: no case came up): only large ranges an edge write sent home get past the full table; arms nothing (`cands.home_{kept,taken}`).
  **`VICTORY_SHADOW_CANDS_LARGE` (2026-12-26, default on, `=0` = old; runtime, no warm, CPU-proved only, never loaded): ranges of 256 KiB and more have room of their own among the candidates.** w401: the table was full 8 s after the first world
  frame, the skinning rings (25 + 50 MiB) were first written at 22 s and never got a shadow: skinning 15 -> 380-730 us a dispatch, 157 W, GPU 50-73 ms a frame where w400 took 15-33. Arms nothing. A range that comes while the table is full needs 8 frames, not 2.
  Read `vram_tiles.ring_host.shadows` (must be 2; `unshadowed` a few hundred, not a million), `vram_shadow.cands.large.{taken,moved_late,turned_away}` (the last 0) and `attempts.budget` (0). `cands_large.rs`.
  **`VICTORY_SHADOW_LARGE_REPAIR` (2026-12-26, default on, `=0` = old; runtime, no warm, CPU-proved only, never loaded): a list recorded before a range of 256 KiB or more moved and issued after it no longer writes the
  old copy.** Such a range moves only after its lists were looked at for a second; for 2 s after the move table slots, root pointers, indirect arguments, buffer copies and index buffers are turned to the shadow at issue. The trace
  is armed only meanwhile. Read `vram_shadow.large_move.{moved,forced,unsealed}` (the last two must be 0), `vram_shadow.shared.armed` (0 at the end). Vertex buffers and moves home are not covered. `large_move.rs`.
  **`VICTORY_SHADOW_BATCH` (2026-12-27, default 64 members, `=0` = old: one range at a time; runtime, no warm, CPU-proved only, never loaded): ripe ranges move into VRAM together, behind one GPU wait.** The first 9-15 s of the world ran
  at 55-83 ms of GPU a frame because ~240 ranges moved one after another in random order, each behind a wait of ~40 ms (`gpu_wait.create.us` 9.8 s in w403); until its range had its turn a kernel wrote over PCIe (`19f092b5` 20 ms a dispatch, then 0.1). Only watched
  ranges share a wait, all of them sealed; a batch whose seal breaks moves nothing, is tried again and the next is half as large (each that goes through doubles them again). w407: it works (GPU 91 -> 41 ms a frame in the first 5 s, 39 waits), but one batch
  held the title for 500 ms. Since then (CPU-proved only, never loaded): a batch starts in a calm moment (`calm.rs`: nobody is held while it looks, 100 ms at most), holds a submission 150 ms and copies 60 ms at most (the rest goes with the next
  one, `batch.later`), 250 and 180 while 48 MiB or more wait, leaves the title 10 ms between two, takes the short ranges first (w419 and w421 cut the start into 83 and 66 small batches, the longest range first: GPU 60-90 ms a frame for 15 and 10 s, against 5 s in w411 with 31 batches), and under eight small ranges wait up to 0.9 s for company. Read `vram_shadow.batch.{moves,members,most,broken,later,gathered,longest_us,copy_bytes,copy_us,copy_max_us}`, `vram_shadow.seal.{held_max_us,late}`
  (`held_max_us` ~250,000 at most, `late` 0; w411: 125 ms, 0.54 s in all), `vram_shadow.calm.{waits,us,given_up}` and `vram_shadow.gpu_wait.create.{calls,us,max_us}`. `vram_shadow/{batch,making,calm}.rs`.
  **`VICTORY_SHADOW_COPY=1` (2026-12-27, **off**, `=<n>` from 2 = that many helper threads, 1 = 6; runtime, no warm): the bytes of a whole batch go to VRAM in one submission.** Off as a precaution: with it on, one run of two (w427, w433) had a head mesh broken for the whole run, not seen in w432, w434 (both `=0`) or the recorded runs of older builds that were looked at. That does not prove it is the cause, which is not found; w427 also had `VICTORY_FORMAT_STAND_IN=1`.
  w421 copied 600 MB at 417 MB/s with submissions held: each piece made, mapped and freed its own staging buffer, pool and fence, and waited on the queue of the texture uploads. Now E-core threads (`shadow-copy-N`) read the backing straight into one staging
  buffer (up to 64 MiB, made before a gate is taken, freed after 10 s unused), one submission on the tile copy queue, one wait. Read `vram_shadow.batch.{copy_read_us,copy_staging_us,copy_wait_us}` (split with `=0` too), `copy_sends`, `copy_alone` (must be 0 with the
  switch on) and `copy_bytes / copy_us`. `vram_shadow/together.rs`, `victory-vulkan/src/scatter.rs`.
  **A move into VRAM may not skip the GPU drain (2026-12-27, read from the code; gate G38, never run on a device).** A copy only ordered on the queue carries every list's writes, but a shader fetches its descriptor when it *runs*, and
  publishing a shadow rewrites the live heap records in place (`list/stamp_cas.rs`): a list still in flight would write the shadow before the copy, which then puts the old bytes over it. It would need a heap version a submission.
  `scripts/gpu env VICTORY_GATES=G38 cargo nextest run -p victory-vulkan g38_ordered_copy --no-capture`: `restamp lost N` over 0 confirms it, 0 proves nothing. The GPU doing the copy *behind* the drain is sound (not built).
  The armed trace takes its global lock once a flush, not once a sample (`trace_pending.rs`; `vram_shadow.trace.{flushes,samples}`).
  **`VICTORY_PREFAULT_BACKING` (2026-12-27, default on, `=0` = old; runtime, no warm, CPU-proved only, never loaded): the 256 MiB chunks of title pages are made resident through their file (`fallocate`) before they are populated.** In w407 `heap-publish` slept in the
  populate for page allocation and swap-in with `mmap_lock` held; the title's `mmap` calls waited 95-363 ms at a time. Read `import.prefault_backing_{bytes,us,max_us,refused}`, `import.prefault_slice_{max_us,over_1ms}` (should fall) and `perf crit     mmap holders`. `prefault/backing.rs`.
  `VICTORY_TRACE_TABLES=1` (2026-12-26, **off**, runtime, no warm, never loaded, CPU-proved only): the armed trace keeps, a thread, which slots of a table name a watched range, and looks only at those
  while the bytes stay the same. For loads with `VICTORY_SHADOW_CANDS_EXPIRE=1`, which stay armed (w345, w372: about 6.5 ms a frame), and the first seconds of any load. Bench, five threads: -58 % a flush with no new table of four, -13 % with two, +16 % with
  all new. Read `vram_shadow.trace.tables_{hit,miss}`: under half hits = not worth it. `CANDS_EXPIRE=home` arms nothing and does not need it.
  **`VICTORY_TABLE_FILL_AHEAD` (default on since 2026-12-26, `=0` = old; runtime, no warm, flippable, a prefetch only, never loaded):** the table fill hook asks for the line of the title's next table, which lies below
  this one by its size (`+0x4d9d9a0`); the size is guessed from the layout before. Read `table_fill.ahead_{hit,miss}` (few hits = no use) and `perf crit job hook table_fill`. At most ~0.1 ms a frame. `list/table_fill_ahead.rs`.
  `VICTORY_TRACE_ONCE=1` (2026-12-27, **off**, runtime, no warm, never loaded): the armed trace looks at a bound table once a recording, not at each dispatch that keeps it. Bench beside streaming, a dispatch: one table kept 1,077 -> 816 ns, four kept 2,531 -> 916.
  Read `vram_shadow.trace.{once_skipped,once_looked}`. `list/roots/trace_once.rs`.
  **`VICTORY_LAYOUT_CACHE_FAST` (2026-12-27, default on, `=0` = old; runtime, no warm, never loaded):** the size and layout of a texture description come from 64 shards, not from one map behind one lock (7.7 to 8.2M look-ups a run, 607 -> 42 ns each with five
  threads). Read `layout_cache.{hit,miss}`. `resource/layout_cache.rs`.
  `VICTORY_TRACE_MEMO` (default on, runtime, no warm, CPU-proved only; `=0` = old): the armed trace remembers what a record names instead of locking the view table twice a slot (bench, five threads: 13 -> 1.2 us a dispatch).
  **`VICTORY_SHADOW_SKIP_TILED=1` (2026-12-26, off, runtime, no warm, CPU-proved only, never loaded): a small range that VRAM tiles already serve gets no shadow.** The shadow of a 1 KiB luminance histogram took
  its page off the tiles, and through shared edge pages five 245 KB work queues of the lens flares went to system memory: `f24fe5c6` CS_ResetWorkQueue ~18 -> ~145 us in every 16:9 run since w279 (the marks charge it to
  `dd820b6c` before it, `VICTORY_SHADOW_EDGE_REWRITES` cannot help: the queue has no shadow). Read `dd820b6c` us/bind (~75 -> ~9) and `vram_shadow.tiled.{left,made_over}` (`made_over` counts with the switch off too). `vram_shadow/tiled.rs`.
  **Update 2026-12-19 (w135):** depth 8 with honest fences and held writes is the default (`=3` = the previous default; w135 depth 8: 9.55 fps vs plain 7.75/8.50, GPU idle 35 -> 21 ms/frame; the w132 depth-8 collapse was a fault-path backlog stall, cut by `VICTORY_DEVMEM_BACKLOG_STALL_MS`, default 250). Before w135: depth 3 was the default (`overlap.rs`; `VICTORY_QUEUE_OVERLAP=<n>` up to 8,
  `=auto` grows 3 -> 8 while the ring runs the GPU dry); 6 and 8 ran clean live but only title-bound. The most a ring can give on
  w123 is 19 of 109 ms/frame (replay K=8 99, K=inf 90). Read `perf queue    ring:` (`ring.in_flight_*` counters) for the depth a
  run really had; the clock join over-reads title-bound runs. Details and the A/B: `docs/status/queue-inflight-2026-12-19.md`.
- **The hold limit (`VICTORY_QUEUE_HOLD_MAX_MS`, 2 s) counts one hold, not a queue's run of holds (2026-12-26, default on, runtime, CPU-proved only;
  `VICTORY_QUEUE_HOLD_CLOCK=0` = old).** Slow runs forced 3-21 holds out of order while frames went on. Read `xqueue.hold_timeout_real` (one hold outlived the
  limit and was ended), `xqueue.hold_timeout_false` (the old age would have ended a hold that was moving) and `xqueue.poll_read_max_us` (a late poll).
- **Retired imports are freed on a `retire-free` thread (2026-12-22, CPU-proved only; runtime switch, no warm).** `VICTORY_RETIRE_FREE_THREAD`
  (default on, `=0` = the submitting thread frees; `remap_free.rs`): w232 spent ~4 ms/frame of the submitting thread in `issue.free_retired`,
  ~2.4 of it with the GPU idle. What may be freed is decided as before. Read `phys.retire_free_{handed,inline,us,max_us}` (`inline` > 0 = the
  4096-entry queue was full). `perf queue    before the turn` (new) splits the time before the lane turn into the call's own work, queued and
  prologue. `docs/status/submission-2026-12-22.md`.
- **The mapping count grows with VRAM tiles (read from w252, not fixed).** `smaps.t20/40/60/90`: 25.2k / 29.3k / 33.4k / 47.9k
  mappings against 6.9k / 11.2k / 17.8k / 26.2k live tiles (+1.18 per tile overall, 0.6-1.7 per interval); anonymous VMAs grow
  by 1.5k only. `profile-maps.txt` (partial read) shows 3.7k `r--s` memfd VMAs, each splitting an `rw-s` view: the read-only
  `mprotect` of a tile. Imports make no VMA. A fix would be write protection that does not split (userfaultfd-wp): not tried.
- **`VICTORY_VRAM_TILES_SEAM_HOLD=1` (2026-12-27, off, runtime, no warm, CPU-proved only, never loaded; only with `VICTORY_VRAM_TILES_SEAM_WT=1`):** a mixed view's demotion takes the seam mark off
  the page and the hold keeps it unmarked, which ends the demote/promote storm that kept the seam mode off. Read `vram_tiles.seam_held_off`; `keep_whole.fallback_demote` must not rise.
  What still keeps views in `cooling`: `docs/status/vram-tiles-cooling-2026-12-24.md`, last section.
- **Tried and removed (2026-12-24): copying private detile sources to staging instead of importing them.** w253/w254: 0 copies;
  of ~13.7k offers 6,967 were already imported in part, 6,233 lay on a tile or shadow, 388 were physical pages, 68 too big.
- **w254 (2026-12-24, all of wave 30, quiet machine): 17.5 fps, 57 ms/frame on the critical path** (w252: 13.1 fps, 76 ms, on a busier
  machine: load 15-22 against 7-11, E cores 76 % against 15 %, so not all of it is ours). `set_pipeline.key` 8.7 -> under 1 ms.
- **Runs of one build spread from 10.9 to 17.5 fps, so w254 alone is not the speed.** w255 (`VICTORY_GPU_TIMESTAMPS=submit`, 15 minutes
  later): 10.9 fps, 92 ms/frame, GPU 57.4 ms, so the per-pipeline drains do not explain the ~50 ms of GPU time. Between 40 and 60 s its
  anonymous memory in RAM fell by 2.4 GB (w252: 1.3 GB; w253, w254: it grew) with the slice limit never hit, and threads sat in
  `mmap`, `__rmap_walk_file` and `softleaf_entry_wait_on_locked`. Suspects, neither proved: swap (the desktop held ~20 GB there), or
  compaction by our own `MADV_HUGEPAGE` (`VICTORY_HUGEPAGES=0` = off). Read the new `perf memory` line (`perf_memory.rs`) of the next
  load first: swap and compaction are counted apart.
- **w256-w258 (2026-12-25, `docs/status/w256-w258-2026-12-25.md`): the GPU draws 192 W of 450 while "87 % busy", memory controller 5 %, PCIe under
  1 GB/s: it waits on drains and latency, not on arithmetic or bandwidth. With all our hooks free the title still needs 19.2 ms a frame.**
- **Never give the CPU memory of `Class::Upload` to read** (uncached, ~1 us a read). The title's descriptor heaps were in it until 2026-12-25: half of
  the title's own time (20 -> 10.6 ms/frame on the critical path). `docs/status/descriptor-heaps-uncached-2026-12-25.md`.
- **Four switches loaded on 2026-12-25 (w293..w295), none a gain, all off:** `VICTORY_FAST_TABLE_FILL`, `VICTORY_WAIT_SPIN`, `VICTORY_TITLE_ADDR(_FAST)` (VRAM tiles are not tagged:
  34k of ~55M), `VICTORY_VRAM_TILES_UFFD_WP` (35k registrations take the lock it was to spare). Do not rerun unchanged. `docs/status/{title-code,table-stamp,mmap-lock}-2026-12-25.md`.
- **Since 2026-12-26 use `--vs` or `--rereport B --vs A` (`delta scene` lines, see the soak flags): matched by the title's own first binds, void windows left out.** `scripts/scene-diff` fits the frame-time curves instead and knows of no void windows.
- **Compare two runs with `scripts/scene-diff <run A> <run B>`, never by whole-run means** (2026-12-25): ms/frame follows the cutscene (28 to 75 ms in one
  run). By it w254..w264 lie within ~6 % of w261 and no switch tried showed a gain. `docs/status/w259-w264-scene-aligned-2026-12-25.md`.
- **The pointer guard finds its range with one read (2026-12-25, `VICTORY_GUARD_DIR`, default on, keyed; `=0` = binary search).** The search was half of a
  small kernel's GPU time (G21 `guard-hit` against `guard-miss`); w272 is 7 % shorter a frame than w270 at the same scene, one load a side. Every table slot
  now holds a bucket directory (`victory_shader::guard_dir`); a test that lays out a table by hand has none. `docs/status/guard-dir-2026-12-25.md`.
- **The guard is now one word a page (2026-12-25, `VICTORY_GUARD_FLAT`, default on, keyed; `=0` = the directory above).** Longest path of five top kernels
  16-28 % shorter, small kernels up to 23 % faster (offline). NVIDIA rules learned: keep a table within 8 MiB of its base register; write `max(a - b, 0)` signed (the unsigned
  form is eight 64-bit instructions); a vector load below its natural alignment is split into 32-bit loads (`VICTORY_WIDE_LOADS`, default on). `docs/status/guard-flat-2026-12-25.md`.
  A device whose buffers lie past 64 GiB or off a 64 KiB page gets the directory by itself (`victory_vulkan::guard_form`, 2026-12-26, CPU-proved only, never run on such a
  device): the log says `the guard's flat table cannot serve this device`. On a fit device later memory the table cannot name is an error (`memory refused: ...`), not zeros.
- **A counter many workgroups add to must be in video memory (2026-12-25, gate G27, `VICTORY_SHARED_COUNTERS`, default on, runtime): 28 ns an add in system memory, one after the other.**
  91 kernels of a frame did that. New prices, the first valid paired A/B inside one load (`--ab-variants`, with `VICTORY_WARM_RUNS`) and its verdicts (legacy multiply, cheap bounds: not worth more work):
  `docs/status/shared-counters-2026-12-25.md`.
- **`VICTORY_ATOMIC_FOLD=1` (2026-12-27, off, keyed, needs a warm, CPU-proved only, never run on a device): the lanes of a host subgroup that add to one dword do it as one atomic** of their sum, and each works out
  its own old value. The culling kernels (`88b0aa88` CS_Prop_BatchNoCull, `5c2aea34`, `e72257ea`, `0dd93c5a`, `c174a0d8`, `ba9a2f0c`) add once a *lane* on one counter in the title's low arena, which cannot move into video memory (the
  CPU writes beside it). Compute only, `buffer_atomic_{add,sub}` at an address the wave shares; with `glc` only on a device with maximal reconvergence. `emitter/atomic_fold.rs`. Judge it with
  `scripts/load --warm <name> -- --for 240 --ab-variants 'VICTORY_ATOMIC_FOLD=1' --ab-hashes <the hashes above>`: `ab total` decides, as these kernels overlap.
- **`VICTORY_RESOLVE_BATCH` (keyed; default since 2026-12-26: every stage but pixel; 283 compute kernels -0.21 ms a frame in sum, w354, two mesh depth pipelines -1 to -5 %, w359; pixel programs +0.03 ms a frame, w363, so left out; `=all` = every stage, `=0` off, `=1` = mesh programs only, `=<n>` = dwords a group, default 40):** the view records a mesh program needs
  are fetched side by side, as on the console, not one after another behind branches. Skinned depth draws are that chain: 15520833 147 -> 87 serial load rounds on its longest path, 8b5761c2 40 -> 19.
  `=all` (or `all:<n>`) does the same for compute and pixel programs: 40 small compute kernels 1,208 -> 723 serial rounds in all, 20 pixel programs 2,679 -> 1,725 (static count). What may pass a write
  is decided in `resolve_batch_order.rs`: root slots and guard words always, a view record only where the console never loads that table offset after a write, barrier or cache invalidation of its own, data never.
  No `auto`: no rule the emitter can evaluate separates winners from losers of `=all` (w354; `docs/status/resolve-batch-auto-2026-12-26.md`).
  Needs a warm; read the `mesh` column of `scripts/repeat-probe`. archdiff with the flat guard: `VICTORY_GUARD_FLAT=1 VICTORY_GUARD_TABLE_REGS=1`, `ARCHDIFF_FLAT_HOLES=<n>` refuses pages,
  `ARCHDIFF_SWITCH_ON=<value>` is the A/B of a switch that is off by default.
- **Indexed register moves (2026-12-26, `VICTORY_MOVREL_NARROW=1`, off, keyed; never run on a device).** `v_movrels/v_movreld` chose among every register up to the program's last, in a loop over the lanes' indices.
  With the switch each lane uses its own index at once (`movrel_own.rs`) and only registers the index can name stay (`movrel_range.rs`). `61cbb9df` CS_PrescalarizeLightLoop: 12 of 33 registers, 142 -> 100 selects, both lane loops gone; needs a warm.
  Of 23 archive programs with such a move 11 change (7 compute, 4 `MS_VS_OctaSLOD*` mesh; 0 of 3 pixel).
- **`VICTORY_BOUNDS_UNSWITCH` (keyed; default since 2026-12-26: `outer` in compute programs; `=0` off; w363: five fog and sky kernels 1.43 -> 1.36 ms a frame in sum):** a loop that tests the sizes of views it does not change is
  emitted twice, loops inside it included, and one test before it picks the copy without those tests (`=1`: innermost loops only, measured before as no gain). In the march loop of `30c0886e` 181 -> 1
  address selects a trip; the console makes no such test in code. 22 of 1,327 compute programs under 12,000 bytes change, and `30c0886e`, `390928c0`, `627e7923`, `e93df671`. SPIR-V of a changed program grows by
  up to 85 %. Judge it by `--ab-variants`: the longest path of `scripts/sass` runs through the slow copy.
- **What a keyed switch changes in the archive (2026-12-26):** `CENSUS_OFF='VAR=0' CENSUS_ON='VAR=1' cargo nextest run -p victory-spirv-emit --lib switch_census --no-capture` lists every program it changes with
  its counts, `spirv-val`, old against new on seeded workgroups and against the console. `CENSUS_CODE=0..12000` leaves the giants out; more switches at the top of `archdiff/tests_switch_census.rs`.
  Image descriptors are real views and image writes are compared by lane, slot, coordinate, texel and order (2026-12-26). `COMPARES NOTHING` = no seed made the program write anything: its match proves nothing.
  Run three kinds of data (default, `ARCHDIFF_FLOATS=1`, `CENSUS_SMALL=1`): `e484f336` has a store block only a constant 0 reaches. `CENSUS_SPV=<dir>` compares modules taken from a run's SPIR-V cache.
- **Is a program the console's? (2026-12-26):** `CONSOLE_LIST=<file of hashes> CENSUS_CODE=0..16001 cargo nextest run -p victory-spirv-emit --lib console_census --no-capture` runs each compute program
  on 3 seeds against the RDNA2 reference. `STORES` = the shipped module stores something else (look at it); `registers only` = a dead leftover. `CONSOLE_FIRST=1` names the first differing instruction.
  Pixel programs: `ARCHDIFF_STAGE=ps ARCHDIFF_PS_AS_CS=1 ARCHDIFF_PS_OPEN=1` (guards forced open) with `ARCHDIFF_NEAR=1 ARCHDIFF_SAME_MATH=1` (last bits of `sin`, `cos`, `exp2`, `log2` are no
  difference). `ARCHDIFF_IGNORE=Scc,ub:` lets `CONSOLE_FIRST=1` pass over dead SCCs and simulator notes. With `ARCHDIFF_TEXEL` a first difference at a d16, gather, 1D or 3D image read is the texture model: run again without it.
- **Refused loads read a zero page, and compares with a known answer are gone (2026-12-25, `VICTORY_ZERO_REDIRECT`, `VICTORY_KNOWN_RANGE`, default on, keyed;
  `VICTORY_SPILL_LANES` and `VICTORY_IMAGE_QUERY_NESTED` are on now too).** ~7 % less machine code in the heavy kernels; frame time not proved (one load, void). Which other
  switches were priced and left off: `docs/status/zero-redirect-known-range-2026-12-25.md`.
- **A run could lose 3.7 ms a frame by luck (2026-12-25, fixed): counters whose host copy was rewritten once went back to system memory for the run.** Read `vram_shadow.demoted.edge_write` and
  `vram_shadow.shared.*` before you compare two runs. Constants in system memory cost nothing (gate G29), and the title heap cannot live in video memory (G24: CPU reads 55 MB/s). `docs/status/counter-luck-2026-12-25.md`.
- **Whoever writes the parameter ring tells `pipeline_slice_lines.rs` (2026-12-26).** `VICTORY_SLICE_LINES=1` (off, runtime, not run live) writes only the lines of a
  slice that are non-zero in the ring or in the new slice; a writer that does not say so leaves an old root address in a later slice. Judge it by
  `flush_slice + flush_bind + record` together. `slice_lines_copied / slice_lines_writes` in the GPU stats = lines of 16 a slice.
- **`cargo xtask build-pgo` gave no gain (w281/w282, 2026-12-25): the record hooks wait for memory, not for instructions.** Exact execution counts of our own functions: load its
  `generate` build, then `llvm-profdata show --counts --all-functions`.
- **Looking inside a kernel:** `scripts/sass <out> <hash>...` = the driver's machine code, its mix and longest path. `VICTORY_REPEAT_PROBE=<n>
  VICTORY_GPU_MARKS=1` on a load, then `scripts/repeat-probe <run>` = cold / warm / doubled time of each dispatch (that load is ~14 % slower: no speed claims from it).
  Depth-only mesh draws are probed too (2026-12-26, never run on a device; `VICTORY_REPEAT_PROBE_DRAWS=<n>`, default the same n, `=0` none): mesh / raster / miss / doubled per pipeline.
  Take an odd n, or the same draw of a pipeline is sampled every frame. Which depth and stencil states may be repeated, and why: `repeat_probe/draws.rs`.
  `scripts/gpu-counters/run` = hardware counters; sampling needs root and has never been run.
- **Why a record hook is slow (2026-12-26): `VICTORY_HOOK_PMC=1`** (off, runtime, no warm, no game load yet; `=<n>` = one span in n, 1 = 64). Hardware counters of the title's recording
  threads around `table_stamp`, `root_argument.stamp`, `execute_indirect.flush`, `set_pipeline.key`, `dispatch.hooks` and the title's code between hooks; `report.txt` gets a `perf pmc` line a span (steady window):
  wall and on-CPU ns, kernel share, GHz, SMT sibling, IPC, L2 and DRAM misses and TLB walks a call, share of cycles in walks, load stalls and a starved front end. Counters `hook_pmc.<span>.<event>`.
  Needs `perf_event_paranoid` <= 2 and a hybrid Intel CPU; samples on E cores are dropped (`lost`). Misses are retired loads only: no stores, no prefetches. `title` needs `VICTORY_CRIT_PATH=1` (it drops
  stretches with a wait) and holds our hooks that have no guard. Do not run `perf` on the title meanwhile: all eight counters of a P-core thread are in use.
- **What a draw's time follows (2026-12-26): `VICTORY_DRAW_STATS=<n>`** (off; **needs its own warm**: the query features are in the driver's pipeline keys, w337 found 33 of 937 parts; run `scripts/load --warm <name> VICTORY_GPU_TIMESTAMPS=1 VICTORY_DRAW_STATS=31`) puts pipeline
  statistics queries around the draws of one frame in n. `<out>/draw-stats.tsv`, and in `report.txt` the `draw stats` table: the 30 dearest draw pipelines of the steady window with ms/frame,
  ns per fragment, ns per mesh workgroup, us per draw and frag/px (fragments per pixel of the whole target: the least the overdraw can be). `--rereport` prints it again from the file (second half of the run).
  Off together with `VICTORY_REPEAT_PROBE`, `VICTORY_GPU_MARKS=kinds` and `VICTORY_GPU_TS_HOT`; not with `--repeat` (one file per out dir). The queries may slow the measured frames: no speed claims from such a load.
- **The broken head of w427 was a one-time write to a page that left video memory (2026-12-27, `VICTORY_VRAM_TILES_RARE_KEEP`, default on, `=0` = old; runtime, no warm, CPU-proved only, never loaded).** `CS_ComputeBlendshapeMappings` (`10c8e11b`) runs once a head;
  a CPU touch of the same 64 KiB sent the tile home between its recording and its submission, so the map went to a slot nobody reads (`page=0x7342e60000`, logged in w427 and w354 only). The tile now stays until the write has run and the CPU's bytes go up before the
  next submission. Read `vram_tiles.rare_writes.{kept,sent_home}` (`sent_home` must be 0) and `vram_tiles.seam_{write_faults,upload_failed}`. Proof in a run: `VICTORY_OUT_WITNESS=10c8e11b` (no map all ones). `phys/vram_tiles_rare.rs`.
- **A dispatch the title makes once must not be lost (2026-12-25, fixed; the slab heads).** `cold_evict` dropped idle compute pipelines and the reload lost the next head's only
  dispatch. Used ones are now kept, and a compute bind waits up to `VICTORY_COMPUTE_BIND_WAIT_MS` (400); `compute_bind_wait.late` must be 0 on a warm cache. For "written once, wrong for good"
  use `VICTORY_OUT_WITNESS=<hash>` first. `docs/status/lost-dispatch-2026-12-25.md`.
- **Draws lost on a warm cache (2026-12-26, CPU-proved only, not loaded yet; both default on, runtime, no warm).** `VICTORY_DRAW_BIND_WAIT_MS` (50, `0` = old): the submissions of a frame may wait
  that long together (or a tenth of the frame before, at most 400 ms) for graphics pipelines of the warm book, queued ones too; read `draw_bind_wait.{made,late,longest_us,no_share}`. `VICTORY_SHADOW_ARGS_REPAIR`
  (`=0` = old): indirect arguments recorded before their range moved into VRAM are read from there; bad records `0xf2ede8e3 e6e1fcf7 faf5f0eb` are our own edge poison. Read
  `vram_shadow.args.repaired`. `docs/status/late-pipelines-args-2026-12-26.md`.
- **What the last loads bound is in memory before the world (2026-12-27, `VICTORY_RECENT_BOOK`, default on, `=0` = old; runtime, no warm, CPU-proved only, never loaded).** w405 and w406 lost 109 and 42 draws and waited for 963 and 487
  pipelines that were nearly all in the store: the boot prefetch took 1,024 entries of the *waited* book, which a served pipeline leaves again, and the cold eviction dropped what it had linked 5 s into the world. Each soak now writes
  `<cache>/recent-pipelines.txt` (`<loads ago> <token>`, newest load first, dropped after 8 loads; made from the sibling runs when missing); the prefetch links all of it, quad twins and single stages with colour too, and it is kept until its first bind.
  Read `recent_book.{graphics,compute,kept_graphics,kept_compute}`, `store_prefetch.{planned,prelinked,missed,stopped}` (`prelinked` near `planned`, `stopped` 0) and the `waits` lines. `pipeline/recent_book.rs`, `victory-harness/src/recent_book.rs`.
  With it (each default on): `VICTORY_BIND_INLINE_MS` (8, `0` = old): a first bind whose parts are loaded links on the binding thread while links average under 1 ms, at most that long a frame; `bind_inline.{linked,us,longest_us,over_limit,over_frame,failed}`.
  `VICTORY_DRAW_BURST_WAIT` (`=0` = old): with 8 or more stored pipelines on the way (a cut, the first world frame) a frame may wait 400 ms, not 50; `draw_bind_wait.burst`. `VICTORY_SLOW_STORED=1` = old: the slow list judges pipelines the binary store holds.
- **`t.pipe_wait` counts every `Slot::wait_for_mode` / `once.rs` wait (2026-12-27, w407..w419):** includes `pipeline/vulkan.rs:584` (`post_or_present`: up to 500 ms outside the 50 ms frame cap), `vulkan.rs:783` and `once.rs:30`. w407 (178 waits, 1,268 ms, max 54.7 ms) and w411 (153 waits, 599 ms, max 27.0 ms) ran before `VICTORY_RECENT_BOOK` (`dc6eca7c8`, 2026-12-27 01:58). With `recent_book` (w413..w419), `t.pipe_wait.all` fell to 5-6 waits / 19.5-41.2 ms; all 15 remaining `store_prefetch.no_container` entries were 7 shader hashes absent from `shaders.rpf` (cached in `store-prefetch-absent.txt`, including 5 `post_or_present` pipelines, `PS_BlitColourAndDepth`, `PS_DistantLights`, and `PS_DeferredTextured` + 6 quad twins).
  `VICTORY_STORE_PREFETCH_BOOK_SHADERS` (2026-12-27, default on, `=0` = old; runtime, no warm, `store_prefetch_book.rs`): fills hashes missing from `native_unpacked`/`shaders.rpf` (including `store-prefetch-absent.txt`) from `pipeline-book/known-shaders.bin`, verifying each XXH3-128 prefix. Read `store_prefetch.{book_found,no_container}` and `t.pipe_wait.all.*`.
- **Programs no load has bound yet: `scripts/warmd --parts <seconds>` (2026-12-27, opt-in, a plain warm and `scripts/load --warm` never do it; CPU-proved only, never run on a device).** A scene nobody reached translated at the
  first bind (`ptfx`: 6 s). The step makes the translation and the pipeline-library part (compute: the pipeline), so that the first bind only links; which pipelines they will be in is not guessed. Order: `ptfx_PS*`, other ptfx, unbound siblings of
  bound programs (families by how often a load brought them a new member, for each program left), then families no load touched. It goes on where the last call stopped (`warm-parts.idx` in the translator's SPIR-V folder); a new translator starts
  afresh. Run it with the load's own switches (`VICTORY_CACHE_DIR`, `VICTORY_PIPELINE_STORE=binary`, `VICTORY_RAYTRACING=off`) and no translation switch. It stops for a GPU run, at `VICTORY_WARM_PARTS_MAX_MIB` (2048, all builds
  together, ledger `warm-parts.bytes` in the store) and under `VICTORY_WARM_PARTS_MIN_FREE_GIB` (40). It deletes nothing and is in no book: the boot prefetch and a load's memory do not grow. Read the soak's `warm parts` line
  (prepared by group, given up, MiB on disk split into parts/SPIR-V with B/part, how many of them this run bound). `pipeline/warm_parts.rs`.
- **A draw made once waits as a compute bind does (2026-12-26, `VICTORY_ONCE_DRAW_WAIT`, default on, `=0` = old; runtime, no warm, CPU-proved only, not loaded yet).** A pass whose target is not
  output-shaped and that has not yet been drawn into in 120 frames in a row (texture bakes, cached shadow maps) waits up to `VICTORY_COMPUTE_BIND_WAIT_MS` for a pipeline, outside the 50 ms a frame; `once_draw_wait.{made,late,longest_us}`,
  `late` must be 0 on a warm cache. Lost draws are named: log `draws are lost: ...`, counters `lost_draw.{once,again,at.*}`, report line `lost draws` (programs, target size, frame, `once` = not made again). `pipeline/once_draw.rs`.
- **A texture bake waits for its sources and its pipeline (2026-12-26, `VICTORY_BAKE_WAIT_MS`, default 500, `0` = no wait for sources; runtime, no warm, CPU-proved only, not loaded yet).** Bakes
  (`BakeDecorations`, `DecorationBlend`, `CS_Compress*`) read textures by heap index; the heap is stamped behind the title, so a bake could keep a stand-in for good. That this is the brown ped face of w400 is a
  hypothesis: read `bake.{source_late,stand_in}` (a source with no image at the bake), `bake.source_rewritten` (its memory changed within 2 s after; a lead only), `bake.expired`, and the log lines `a bake is submitted`.
  Whatever the switch says, their pipelines come first in the boot prefetch, are waited for again at the submission (`bake_draw_wait.{made,late}`, `late` must be 0) and in depth-only passes too. `list/bake.rs`, `list/heap_settle.rs`.
  **A bake also makes sources again whose image is older than their memory (2026-12-27, same switch, CPU-proved only, not loaded yet).** A write only marks an image; the next bind remakes it, not within 40 ms, and a texture read by
  heap index has no next bind. The title bakes right after it streamed the sources. The sources looked at before were mostly junk too (the 256 lowest numbers of the buffers). Read `bake.{source_old,source_unreported,capped}` and `a bake's source had an image older`.
- **What a baked texture holds is read back (2026-12-27, `VICTORY_BAKE_WITNESS`, default on, `=0` = off; runtime, no warm, never run on a device).** A few KiB a bake: its target, each level behind the copy (inside the copied rectangle, not always the middle of an atlas), all levels again 1, 5 and 20 s later, 24 sources.
  Read `bake_witness.{zero,flat,replaced,mem_other,retired,covered,source_zero,unread}` and the log lines `a baked texture` (`what=` target, copy, later, source). `covered` = an image was filled from console memory that a baked texture stands for; `replaced` = the baked resource's own image changed or vanished; `mem_other` = a different placed image sits at its memory address (`same_shape`). Empty/flat warnings are capped per `(what, key, held)` so one atlas burst cannot silence later bakes; `holds a picture` logs `target` at any level too. `list/bake_witness.rs`.
- **A placed texture lookup by address checks the existing image's description (2026-12-27, `VICTORY_PLACED_DESC_CHECK`, default on, `=0` = old; runtime, no warm, never loaded, not compiled).** `sampled_placed_view` previously reused `TARGETS[addr]` without comparing `(width, height, layers, mips, format, layout)` when `PLACED_SLOTS[addr]` was absent (e.g. after `storage_placed_view`, `target::copied::destination_key`, or races around `PLACED_SLOTS` removal/insert). Read-only images now require exact `phys_signature()` or are retired and remade (no `TARGETS`/`DESCRIPTIONS`/`hazard` lock held; `made::retire` uses the usual retire ring `crate::remap::retire`). GPU-written images are **never** retired on shape/format mismatch (their content exists nowhere else): compatible uncompressed format aliases keep working (`placed_cache.target_format_alias`), and mismatches are served as before, counted apart (`placed_cache.written_desc_mismatch`), and logged (first 32 with both descriptions, `last_write_frame`, and release/remap/rewrite status). Read `placed_cache.{target_desc_mismatch,written_desc_mismatch,target_format_alias}`. `target/placed.rs`, `target/placed/views.rs`.
- **A sampled view ends at its `MipLevels` (2026-12-27, `VICTORY_VIEW_MIP_COUNT`, default on, `=0` = old: every level from the first on; runtime, no warm, CPU-proved only, never loaded).** The title's mip generator (`CS_Texture2DMipmap*`) most likely views one level
  and passes its number in the image as LOD; the console clamps that to the view's last level, we read twice as deep: every level of w410's baked ped maps below the first was empty (from level 5 on for a 2048 map). Array and cube views: next bullet.
  Read `imgview.ended_views` (> 0) and `bake_witness.lower_empty` (copies of lower levels that hold nothing; `first_empty` = of level 0). The witness's `target` line now reads the level the bake drew into (a 256 map is level 3 of the shared 2048 target).
- **A 1D, 3D, array or cube view starts at its `MostDetailedMip` and ends at its `MipLevels` (2026-12-27, `VICTORY_VIEW_MIP_ARRAY`, default on, `=0` = old: every level from 0; runtime, no warm, CPU-proved only, never loaded).** Merges `61be258be` (`VICTORY_VIEW_FIRST_ALL`, dropped). The image is still filled whole (3D volumes too: `bytes_from` returns `size`), so memory
  of a layer that cannot be read still refuses it. Read `view_first.{d1,d3,cube,array}` and `imgview.layered_late` (stamps of views that start past level 0, counted with the switch off too; all 0 = the switch changes no first level) and the log line `a 1D, 3D, array or cube view starts past level 0`.
  Suspected behind the black patches on faces: the ped head program `4768db2bb62abfb1` blends a wrinkle normal array by expression and darkens the albedo where it reads zeros. `resource/view_first.rs`.
- **A texture only the resource heap names is made again after a late write (2026-12-27, `VICTORY_HEAP_FRESH`, default on, `=0` = old; runtime, no warm, never loaded).** A write marks an image and the next bind remakes it; a heap-indexed texture has no next bind,
  and the sweep behind it ran only while VRAM was short (`dirty.abandoned_*` = 0 in w410, w413, w417). The thread `heap-fresh` compares such marks with their memory ten times a second. Placed textures only. The face that was dark in w417
  is right in w420. w421 made 69,934 images again, about 67,000 more than binds do. Since then (CPU-proved only, never loaded) a texture has 4 remakes at once, then one in 0.5 to 2 s; a pass hashes 64 MiB and remakes 16 MiB (up to 64 saved up), oldest write first; one no descriptor
  names is left to its next bind; it reads title memory through the kernel. Read `heap_fresh.{same,remade,gone,again,remade_bytes,hashed_bytes,arrays,kept,unmapped,unnamed}`, `waiting` and `held` (as they are now), `a heap texture is made again often` (once a minute) and the log line `a heap texture was older than its memory` (`layers`, how late). `target/heap_fresh.rs`.
- **Is a wrong face a map, the mesh or a light? (2026-12-27; diagnostics, no warm, never run on a device).** `VICTORY_DUMP_IMAGES=PS_DeferredPedTexturedNC:all` now holds the block-compressed maps too, every level, as `.dds` with a hash and the share of
  zero blocks a level in `images/index.txt` (they were skipped before; `VICTORY_DUMP_BLOCKS=0` = old). `VICTORY_DRAW_COVERAGE=1 VICTORY_SKIN_ALLOC=1`: the section `skinning outputs` of `coverage-f*.txt` lists every pre-skinned ped draw, shadow maps of any
  size included, with a hash of the positions it read: caster and visible head of one frame must agree. `bake_witness` lines `holds a picture` carry `hash=`, to compare two runs. A dark patch that keeps its red is a red albedo or a missing light: only the G-buffer albedo pass tells.
- **1D and 1D-array UAVs keep `MipSlice` (2026-12-27, `VICTORY_VIEW_UAV_1D_MIP`, default on, `=0` = old: 0; runtime, no warm, CPU-proved only, never loaded).** `uav_first_mip` previously matched only dims `4 | 5 | 8`. Read `imgview.uav_1d_mip` (counted with the switch off too). `list/stamp_view.rs`.
- **Committed depth/stencil SRVs keep `MostDetailedMip` (2026-12-27, `VICTORY_VIEW_MIP_PLANE`, default on, `=0` = old: 0; runtime, no warm, CPU-proved only, never loaded).** Placed SRVs already passed it; `view_from_rel` and `ImageView::for_shape` already support `base_mip_level = rel` for `Depth`/`Stencil` (`twin_stencil` stays on `mips == 1`). Read `imgview.plane_mip` (counted with the switch off too). `list/stamp_view.rs`, `list/stamp.rs`.
- **`DispatchX` counted in threads (flag 0x20; 2026-12-26, `VICTORY_THREAD_DIMENSIONS`, default on, `=0` = none recorded; runtime, no warm, CPU-proved only).** Whole groups are recorded, a last group in part is not (counted and
  logged as lost). In w300..w383 only four BVH builder kernels call it, all left out by policy; the `LOST n DispatchX` of those reports was most likely a miscount (two lists sharing a cell of `taint::quick`: reproduced in a test, not seen in a run), fixed. `list/barriers/threads.rs`.
- **Guarded memory is never freed by its last owner (2026-12-25): dropped while the guard table lists it, it goes back to the retired list (`remap.orphans`).** Used graphics
  pipelines are kept too (`VICTORY_PIPELINE_KEEP_USED`). `docs/status/orphan-memory-2026-12-25.md`.
- **Draws inside a pass overlap; the first draw behind a pass open pays its whole latency (2026-12-26, read from the w336 marks).** 40-60 us for a shadow or G-buffer pass's first
  bind, 0 for 63-85 % of the later ones. `VICTORY_MERGE_HELD_BARRIER=1` (off, runtime, no warm, never run on a device) keeps a pass open when the title binds the same views again with only a
  depth -> depth barrier between: 13 of 28 shadow passes of one w301 frame are candidates. Read `barrier_same_target_merged_held`. Gate G33 (never run yet) prices each separator between two mesh draws.
- **Passes and layouts, two switches (2026-12-27, both off, runtime, no warm, CPU-proved only, never loaded).** `VICTORY_PASS_SKIP_EMPTY=1`: a target bind with only state, barriers, copies or dispatches behind it opens no pass (it loaded
  and stored for nothing). Read `barrier_empty_pass_{seen,skipped}`: `seen` counts with the switch off too, so any load says what it can save. A pass that binds a graphics pipeline, clears, or has a target without contents opens as before. `stream_opt/pass_lean.rs`.
  `VICTORY_ATTACHMENTS_GENERAL=1`: title targets stay in `GENERAL` while drawn into, so only the first use of an image is a layout transition. It removes transitions, not barriers: as many `vkCmdPipelineBarrier2` calls, the same dependencies. AMD before
  RDNA3 may compress a `GENERAL` target less: judge it by GPU ms. Read `barrier_image_{to_attachment,to_general,same_layout}` (the first must be 0). Not for `--ab-switches`. `command/attach_general.rs`.
  Both against the plain recorder on 3,000 random submissions, call for call: `stream_opt/pass_lean_tests.rs`. A pass "closed early" in a report is reopened only if a draw follows; no counter says how many are.
- **Tighter indirect-clamp tracking (`VICTORY_CLAMP_PRE_TIGHT=1`, off by default, runtime, no warm, CPU-proved only, never loaded).** Feeds `copy_memory::record_run`'s post-run `ALL_TRANSFER -> gpu`
  barrier back to `indirect_clamp::ahead` from `flush_copies`, stops dirtying `Ahead::since` on commands that write no title buffer (image copies/clears, pass edges, non-copy queries), and lets
  `hoist::merge` and `dedup` cross `CopyBufferToImage`/`CopyImage`/`ClearColorImage`/`BeginRendering`. Read `indirect.clamp_pre_tight_{elided,copy_noted,skipped,merged}`. Safe alongside `VICTORY_INDIRECT_READ_EXACT`, `VICTORY_BARRIER_SYNC_NONE`, and `VICTORY_MERGE_HELD_BARRIER`.
- **How much could overlap (2026-12-25): at most ~2.4 ms by perfect reordering; a chain of 13-20 ms of dependent jobs remains, so jobs on it must get cheaper.** `VICTORY_FRAME_JOBS=1` with
  `--frame-dump` writes every job of the frame with its buffers and images (`frame-jobs.txt`). `docs/status/overlap-bound-2026-12-25.md`.
- **Timestamped runs before w302 carry ~1.5 ms a frame of GPU gaps that were the measurement** (8,192 queries cleared per command buffer, gate G28); fixed: gaps inside a submission 9.2 -> 2.0 us.
- **A barrier syncs only the depth/stencil planes it names** (`VICTORY_TWIN_PLANES`, default on, runtime; `=0` = both). Check: `a barrier names a depth resource ... range=`.
- **The submission's searches no longer walk every command (2026-12-26, both default on, `=0` = old; runtime, no warm, same results, CPU-proved only, never loaded).** `VICTORY_STREAM_INDEX`: a stream notes while it is
  recorded where its image commands and indirect calls lie (`victory-vulkan/src/stream/index.rs`); the stencil twin, the shadow arguments, the read-back copies and the pass count look only there. A new search over a stream's
  commands should use it, and a new `Command` about images or indirect arguments must be added to `index::class`. `VICTORY_STUCK_LATER`: what a submission holds is counted only if a stuck GPU is reported, not under the submit
  lock each time. Read `stencil_lazy.walk_us` (0.31 ms a world frame in w379) and `exec_phase.*`. Bench: `walk_cost` tests, `--release --run-ignored all`.
- **Sparse binds leave before a submission asks (2026-12-26, `VICTORY_SPARSE_AHEAD`, default on, `=0` = old; runtime, no warm, CPU-proved only, never loaded).** `exec_phase.pre_sparse` was ~1.8 ms a world frame in w379, 68 % of it inside
  `vkQueueBindSparse` (~200 us a call) on the submitting thread. The thread `sparse-ahead` now sends binds as they are queued, and all unbinds. The submitter sends what is still queued, waits for a send under way that holds binds, and alone sends
  binds that replace a live page (their GPU wait needs the newest issued submission). `victory-vulkan/src/sparse_window/ahead.rs`. Read `exec_phase.pre_sparse.sum_us` and `sparse.{submit.{sent,send_us,waits,wait_us,overdue},worker.{sent,send_us,left}}`;
  `submit.overdue` must stay ~0, and `exec_phase.submit` and `record` must not grow (the driver may serialise calls inside).
  With either value (a fix): a queued bind that was dropped before it left had cancelled the unbind of the tile below, which then stayed mapped after its slot was reused.
- **`VICTORY_STENCIL_LAZY` (default on since 2026-12-26, `=0` = old; runtime, no warm; w373b, w379: ~2 copies a frame left out, no demand, pictures right, clamps and barriers 1.74 -> 1.48 ms):** stencil views of the lighting mask show its `R8_UINT` twin, and the
  real plane is filled only before a draw that may test it, a copy or a partial clear (`target/twin_stencil.rs`; ~0.5 ms a frame to save). Expect
  `stencil_lazy.left_out` ~2 a frame and `views_served` > 0; `kept.*`, `demand.*`, `back` near 0. Off with async compute, the isolator, `VICTORY_DISPATCH_REOPEN=0`
  and `VICTORY_CAPTURE`. A dump of the attachment itself may show an old stencil; the dump of a stencil *view* follows the twin.
- **`VICTORY_DEPTH_ARRAY_TWIN` (default on since 2026-12-27, `=0` = old; runtime, no warm; w426: pictures right, no Xid, GPU time the same as w424):** the >8k-16k refused `no twin, no slot` UAVs in w421/w422 are real writes by `shadowSmartBlit:CS_DepthCopy_7de143e1_Wrapped` (`84afb98dfd92e887`, Z=3/6, 128-1024 px `D16_UNORM`, 6-36 slice copies / 1.5-13.5 MiB a frame); `docs/status/ceiling-2026-12-17.md` showed no fault of the switch. `target/depth_twin_array.rs` classifies refusal reasons, accepts 1-layer `IMAGE_DIM_2D_ARRAY` UAVs with dedicated `TYPE_2D_ARRAY` storage views (`ImageView::depth_twin_array_storage_views`), and exports `depth_twin.{served.{plain,array},refused.{switch_off,stencil,mips,partial_array,single_face,wrong_kind,no_spec,create_failed},copies,bytes,array_copies,array_bytes}` (counted only on barrier-exit emissions in `sync_depth_uav_twins`). Latent bug: `target_layout/clear.rs:137` clears all layers when `ClearArea` targets `(0, 0)`.
- **The scene is GPU-bound (w288):** a hook cut of 2 ms on the critical path moved into the GPU wait. `docs/status/dead-dispatch-2026-12-25.md`.
- **`VICTORY_RECORD_INPLACE=1` (2026-12-27, off, runtime, no warm, never loaded; flippable with `--ab-switches`):** a parallel recording keeps the longest list on `xqueue-release` and wakes `vk-record` only for
  other lists of 64+ commands. Same calls a buffer (mock test). Read `exec_phase.record` and `record_inplace.*`. `docs/status/record-inplace-2026-12-27.md`.
- **`VICTORY_RECORD_LEAN=1` (2026-12-27, off, runtime, no warm, CPU-proved only, never loaded):** the replay of a list asks the indirect clamp's plan through a flat index, not a hash map, starts the barrier ledger
  from a constant and stops at the first stage column that fits, and reads dispatch hints in place. Same `vkCmd*` calls (random lists on the mock device). Mock bench, our own CPU a command: about -9 to -14 % (dispatch and
  pass lists). The driver's part and the clamp passes are not in that figure; the live gain is unknown and likely small. Read `exec_phase.record`. `exec_phase.pre_submit` already holds `pre_urgent`, `pre_sparse` and `pre_seam`: do not
  add them up; in `ab-rt-cpu` it was mostly waiting. Bench: `RECORD_THREADS=1 scripts/shell cargo nextest run --release -p victory-vulkan --run-ignored only the_cost_of_a_recorded_command --no-capture`. `record_lean.rs`.
- **Async compute with real work (w266, 2026-12-25): 6.5-10 % slower at the same scene, and it lost the device (Xid 13/109/31). Off; do not rerun
  before the fault and the label-wait cycle are explained.** `docs/status/w259-w264-scene-aligned-2026-12-25.md`.
  **Explained since (2026-12-27, CPU only, not loaded):** the fault is most likely the memory freed by its last owner (`86b9a0d93`); the hold
  timeouts at 08:11:01 were the age of a queue's run of holds (`403e0a49a`); the compute ring held one submission, so the release worker of
  both queues waited for each to finish (28.7 ms/frame of `slot_wait`). The compute ring is now as deep as graphics (only with
  `VICTORY_ASYNC_COMPUTE=1`; `VICTORY_ASYNC_COMPUTE_DEPTH=1` = old). The next load is a test for faults first.
  **Textures are remade in place beside it (2026-12-28, `VICTORY_ASYNC_REMAKE_IN_PLACE`, default on, `=0` = old; runtime, no warm, CPU-proved only, never loaded).** `VICTORY_REMAKE_IN_PLACE`
  was off with async compute, as a barrier does not reach the other queue: in `ab-rt-winners` each rewritten texture was a new image (171 GB made against 8.6) and the old one waited ~1,000 submissions, 12.3 -> 22.9 GiB of VRAM and
  `bind_placed` 6 -> 60 ms a frame. Now the rewrite waits on the GPU for the newest compute submission and later compute work waits for it (`device/lane_order.rs`). Read `remake_in_place.{done,compute_waits}` (`done` was 0), `image.made_bytes`,
  `placed_cache.stale` (near 0) and the graphics lane's idle time: many `compute_waits` cost overlap. Still open: rows of a CPU-mapped texture written again through staging (`staging/mod.rs`) do not wait for the compute queue.
- **Async compute** (`VICTORY_ASYNC_COMPUTE=1`, off; CPU-proved only, 2026-12-12): title queue `Signal`/`Wait` go
  through `record::xqueue` (per-lane timeline points; a `Wait` before its `Signal` holds that queue's later calls in a
  backlog, issued by `xqueue-release`; fences told when the GPU passes the signal's point while the compute lane runs).
  Root-parameter slices are stamped by the submission that carries them (`slice_carry`). Read `xqueue.*` in
  `counters-*.json`, `slice_skips_pending`/`slice_abandoned`/`slice_forced_pending` beside `slice_overwrites_inflight` in
  the GPU stats (`VICTORY_GPU_STATS`), and the third `perf queue` line (compute lane ms, ms beside graphics, cross-lane
  waits). On the bs3 capture the 20 leading compute submissions are all needed by direct sub 21 (image hazards): expect
  little overlap on that frame.
- **Committed textures made ahead, never shown unfinished** (2026-12-12, CPU-proved only; `target/prep.rs`). b10:
  `heap-scan-N` made committed textures inline while stamping (`t.texture.heap-scan-*` ~22 s, `t.detile` 20-28 ms per
  3.2 MB, p99 117 ms; the same detile is ~1 ms in `benches/detile.rs`, so most of it is not the detile arithmetic: look at
  `t.texture` vs `t.detile` vs `t.upload` per thread). Now a descriptor written into the shader-visible heap queues its
  slot for `tex-prep-N` workers (2, E-cores), which make the image with the stamp's own code (`sampled::make`) after
  hashing its memory (xxh3); the first stamp re-hashes under a claim: equal = `tex_prep.hit`, else retired and made
  inline (`tex_prep.stale`). Every maker of a committed texture's image holds a claim until its upload is issued and
  `sampled_view` waits for another thread's claim (`VICTORY_TEX_PREP_WAIT_MS`, 2000; past it `tex_prep.wait_expired`
  and the old behaviour), so a stamp never gets an image still uploading (that race existed between stamp threads).
  A resource release waits for a worker's claim (`prep::dying`). `VICTORY_TEX_PREP=0` no workers, `VICTORY_TEX_CLAIM=0`
  no claims. Check `tex_prep.{made,hit,stale,waits,wait_us,wait_expired}` and `t.texture.{heap-scan,tex-prep}-*`.
- **Resolve numbering and hoisting, default on (2026-12-13, CPU-proved only; needs a re-warm).** `VICTORY_GVN_ROOT`
  (`=0` old) numbers root-block loads and `resolve_table_view_root`/`ptr_check_root_reach` calls across stores;
  `VICTORY_RESOLVE_LICM` (default `spec`, `=1` only blocks that run every iteration, `=0` off) hoists them out of loops,
  now under a per-loop register cap `VICTORY_LICM_REGS` (default 96 dwords, `=off` none; `licm_pressure`: live-in dwords of
  the loop and of every loop inside it). Under `VIEW_DIRECT` `VICTORY_GVN_SMEM`/`VICTORY_LICM_SMEM` find nothing (SMEM reads
  are no guard calls any more) and stay opt-in. Static, wave 32, calls per hot-loop trip old -> new: `627e7923`
  (Gather_Classified_0) 85 -> 0, `30c0886e`/`390928c0` 114 -> 0, `5b5e531f` (lightAtlas) 52 -> 0, `3476ab18` 4 -> 0,
  `821d3abe`/`bb2eec6d`/`03cec562`/`7638ef47` 4 -> 0; SPIR-V instructions 0.0-1.9 % fewer. Hoist alone, without
  `GVN_ROOT`, would keep 374 dwords live in Gather_0's outer loop (cap 96 trims it to 94); with both, 74. `VICTORY_LICM_TRACE=1`
  prints `live_in_words` per loop. A GPU run must check register counts (pipeline executable properties) of those kernels.
- **Stamp memo, shared level (2026-12-19, CPU-proved only; runtime switches, no warm).** Read from w92 (4.7 fps):
  `stamp_memo.miss_absent` 3.1M and `miss_frame` 452k were whole stamps (3.58M, `t.stamp` 62.7 s over all threads): the
  `heap-scan-N` threads stamp what the title creates and never read the per-thread memo, and the five Subrender job threads
  then met each record copied into a root table cold, in a memo of their own, and again once per frame per texture.
  `VICTORY_STAMP_MEMO_SHARED` (default on; `=0` = per-thread only; `_LOG2`, default 16 = 2^16 sets x 2, 12.5 MiB) is a
  seqlock table every whole stamp fills and every L1 miss reads (`stamp_memo_shared.rs`); `VICTORY_STAMP_MEMO_REFRESH`
  (default on): the first lookup of a frame for a non-volatile texture record touches its image (as `table_shared` does)
  instead of stamping again; `VICTORY_STAMP_MEMO_HEAP=1` (off) also lets the heap scan's `stamp_heap` hit the memo (then
  `mirror_buffer` as the whole stamp ends). Counters: `stamp_memo.{shared_hit,frame_refresh,heap_hit,readdress_unfixed}`;
  expect `miss_absent`/`miss_frame` and `t.stamp.guest-2x` down. `readdress_unfixed` = hits that ask the import tables
  again every time (never "fixed": a tile-window address or no covering import; 2.3M `readdress` in w92). Bench:
  `bench_kind0_frames` now prints CPU time and a primed-shared-level line (4 threads: 20.3 -> 16.2 ms/frame/thread, 60k
  whole stamps -> 0). The live per-record cost (~1 us per table slot, vs 75 ns in the bench) is not explained by the code:
  profile it with `--profile-threads guest-23,guest-24,heap-scan-0,heap-scan-1`.
- **Compaction interrupts every core 1-4 million times a second (2026-12-26, measured beside w366).** The kernel tries to move the title's pages, which the driver has pinned: ~14
  interrupts a try, about a fifth of each recording thread's time. The mover is `kcompactd` (27-85 % of a core in w417, w418), not
  the game's threads. Memory advised `MADV_HUGEPAGE` asks for sure; file reads, pipes and `malloc` do not; that plain refused huge-page faults (of any program, T3 Code's server included) keep it going in the world is likely, not proved. `VICTORY_NO_THP=world` (2026-12-27, off, runtime, no warm, never loaded):
  the game asks for none from its first world frame on and keeps what the boot got; `=1` = none at all (w370 paired: failed moves halved, frame not told apart). It cannot stop other programs; `echo madvise > /sys/kernel/mm/transparent_hugepage/enabled`
  (root, the user's decision) is the test of that. Read the `perf memory   compaction` line: `kcompactd` ms/s, direct stalls, huge pages refused and given (whole machine), and `pages/s could not be moved | M TLB interrupts/s`.
  Never advise `MADV_HUGEPAGE` for memory filled during play: populating it took 3 to 5 times as long, inside direct compaction. `docs/status/tlb-shootdowns-2026-12-26.md`.
- **DirectStorage: `VICTORY_DSTORAGE_PIPE=1` (2026-12-27, off, runtime, no warm, never loaded).** A submission waited for all its file reads before it decoded any, its worker took up other queues' submissions meanwhile (rayon), and workers slept in
  our own page-cache drops (the kernel drains every CPU's page lists) and on `mmap_lock` inside `pread` (`mmap-census` of w381). The pipe decodes a span as soon as it is read, never waits inside a worker, copies plain reads itself and turns
  `VICTORY_DROP_BATCH` on; its threads run on the E cores unless `VICTORY_DSTORAGE_CPUS` is set (`=inherit` = P cores as before). Statuses and fences as before. Read, with the switch on or off, the last `reads so far` line: `lat_{p50,p90,p99,max}_us`
  (`Submit` to status), `busy_ms` (any queue had work: `in_mib / busy_ms` is the rate; the rest of the time the title asked for nothing), `fetch_ms` and `tail_ms` (waits the pipe removes; `fetch_ms` 0 with it). `dstorage/portable_pipe.rs`.
- **DirectStorage: `VICTORY_DSTORAGE_DIRECT=1` (2026-12-27, off, runtime, no warm, never loaded).** Reads the portable pipe's files with `O_DIRECT` (4 KiB-aligned buffers, outward-aligned head/tail windows, zero extra copy for spans) instead of going through the page cache and dropping pages again.
  On this machine's real packs (btrfs `compress=zstd:1` on dm-crypt, 79 files / 208.17 GiB), 99.8 % of bytes are uncompressed extents and 73/73 uncached 4 KiB-aligned reads bypassed the page cache (`mincore`/`cachestat` 0 -> 0); non-4 KiB alignment or zstd-encoded extents silently fall back to buffered.
  Stand-alone on E cores (realistic ~93 KiB mix, 3 alternating rounds): 1/4/8 readers +11/+13/+14 % MB/s, p99 -36/-31/-19 %, process CPU -58/-61/-58 % (`kcryptd` unchanged). Unaligned file tails, `EINVAL` on open/read, or 3 consecutive `cachestat`-detected silent fallbacks fall back to buffered + `drop_range_pressed` per file.
  Read `direct_mib`, `direct_fallback_mib`, `direct_reads`, `direct_fallback_reads` on the `reads so far` line. `dstorage/portable_direct.rs`.
- **`VICTORY_BLOOD_BCPACK` (2026-12-27, default on, `=0` = the old decoder; runtime, no warm, CPU-proved only, never loaded):** BCPack textures of DirectStorage reads are decoded with all
  rANS lanes stepped at once (`blood/kernels/bcpack.blood`, AVX2). Bench on streams made from the shipped models: 2.0-2.8 times faster a block, all six formats; same bytes and same refusals, damaged streams too (tests).
  Read `busy_ms` against `in_mib` on the `reads so far` line. `dstorage/portable_codec.rs`, `victory-blood/src/bcpack.rs`.
- **DirectStorage threads are held on the P cores by accident (2026-12-26): `VICTORY_DSTORAGE_CPUS=e`** (`=all` = every core; off, runtime, no warm, never loaded) moves them. They are made on a guest thread and
  inherit its P-core mask; in w364's heavy stretches they use 109-113 % of a core beside the critical path (light: 17-59 %). Expect about 1.4 ms (at most 3.5) of a 47 ms frame there, 0.2-0.7 ms elsewhere (arithmetic, not measured). Boot reads have fewer cores with `e`: compare
  the time to the first world frame too. The log says `VICTORY_DSTORAGE_CPUS: where DirectStorage threads run`. `victory-core/src/helper_cpus.rs`.
- **Recordings from before 2026-12-26 22:00 misreport "blocked" and "run" of short stretches:** they read the CPU time from `/proc/thread-self/schedstat`, which lags by up to one tick (1 ms) on a running thread;
  the missing time is booked as "blocked" and shows up as run time of the next wait. `critpath/sched.rs` now reads `CLOCK_THREAD_CPUTIME_ID`, and schedstat (for "runnable") only after the thread was off its core.
  On the title's job threads that was ~0.2 ms a wait, about an eighth of their "blocked"; the rest (12-19 % of their time, 7 runs) is not explained: it does not follow the runs' TLB interrupt rates.
- **`VICTORY_HOST_SLIM` (default on since 2026-12-26; saves about 100-200 MiB: the 11.6 GiB of w365 was mostly swap, w403 and w406 read 14.6 and 15.7 GiB with it on; `=0` = old; runtime, no warm): four cuts of our own host memory, no answer changes.** Each has its own variable that wins (`=0`/`=1`):
  `VICTORY_VIEW_NUMBERS` (views table keeps each shape once; read `views.{shapes,index_bytes}`: the map is ~970 MiB at the 4,194,304 shapes a half hour of play reaches, the slim index ~72),
  `VICTORY_SHADER_BORROW` (stream pipelines' containers read from the kept file; `shader_bytes.{owned_bytes,borrowed_bytes}`, counted with it off too), `VICTORY_CRIT_RING_LAZY` (`critpath.ring_bytes`, ~53 MiB
  of the standard load) and `VICTORY_TABLE_STORE_SMALL` (24 MiB for the 96 MiB array while `VICTORY_TABLE_RECENT` is on; `table_store.used`, `table_store.evicted` must stay near 0).
  `VICTORY_DROP_SKIPPED` is on since w411 (1.66 GB dropped, reclaim stalls 1,112 -> 524; `=0` = old); `VICTORY_TWIN_INDEX=1` is off (w411 had no twin). `VICTORY_HOST_SLIM=1` written out turns on both and the pool below. `VICTORY_DROP_SKIPPED`: pack reads whose page cache was kept
  while memory was free are dropped once it is short (they stayed for good: w406 about 3.5 GiB at 20 s, 1.3 at 90 s); read `pagecache.skipped.{held_bytes,held_peak_bytes,dropped_bytes,refused_bytes}`. `VICTORY_TWIN_INDEX=1`: the vignette
  twins are found in the boot index, not by hashing every kept container on the binding thread, which left 185 MiB resident; read `shader_bytes.twin_{found,missed}` and the `shaders.rpf.containers` entry of `smaps: top file VMAs`.
  A fifth is still off (not measured, its bench is not settled): `VICTORY_SCRATCH_POOL=1` (tile upload buffers in one pool of `VICTORY_SCRATCH_POOL_MIB`, 32, instead of four of up to 16 MiB a thread: 112-118 MiB in w361;
  `phys.scratch.{held_bytes,held_peak_bytes,made_bytes}`, counted with it off too).
- **Our Vulkan objects hold a reference to the device's function table, not a copy (2026-12-27; no switch, no warm, CPU-proved only, never loaded).** `ash::Device` is 1,640 bytes by value and sat in every buffer, module,
  pipeline, import and title resource (1,848 -> 216 bytes); `Target` 624 -> 272. About 26 MiB of known objects, plus 1.6 MB a thousand title resources: read `resource.{live,live_bytes}`.
  A new wrapper keeps `crate::device::DeviceTable::of(device.device())`, never `device.device().clone()`. What else holds our heap (tile upload buffers: 161 MiB): `docs/status/own-structs-2026-12-27.md`.
- **mimalloc's "rss" is not memory (2026-12-26).** On Linux it is its commit counter, which a purge never lowers (w361: 4,351 MiB against 1,445 in smaps). Read `smaps.t<N>.other.mimalloc.{pss_kb,swap_kb}`; every
  smaps class has `swap_kb` now, and PSS alone shrinks when the machine swaps. `VICTORY_MI_STATS=1` or `VICTORY_HEAP_SAMPLE=256` logs `heap-walk split` every 10 s: live, never touched, free inside held
  pages, outside pages, abandoned; `heap-sample` lines carry `res_mib` (what the kernel holds of a site's blocks).
- **`VICTORY_SLICE_SAME=1` (2026-12-27, off, runtime, no warm; not compiled or tested yet, never loaded):** a flush whose words are those this list's recording last wrote at that bind point keeps the slice (no ring turn,
  no 1 KiB write-combined copy; `list_record.execute_indirect.flush` was 1.00 ms in w433). How often the words are equal is unknown: read `roots.slice_same.{hit,miss}`; few hits = no use. Off under slice stamping,
  the mesh probe, the descriptor heap, dumps and the table mirror. `list/roots/slice_same.rs`.
- **Filled root tables have a small array of their own (2026-12-26, `VICTORY_TABLE_RECENT`, default on, runtime, no warm, CPU-proved only; `=0` = the 96 MiB array).** w335: 16M look-ups of
  tables the title had just filled read four cold lines each to find nothing. Read `list_record.other.root_argument.stamp`, `table_store.recent_evicted` and `table_shared.{hit,fill_hit}` (hits must not
  fall: a lost entry is a stamp made again). `_LOG2` = 15 (32,768 entries). `VICTORY_TABLE_SLOT_SKIP=1` and `VICTORY_TABLE_REFILL_SAME=1` turn it off.
- **Stamping cost, read from w116 (2026-12-19, CPU-proved only; runtime switches, no warm).** Job threads `guest-23..27`: whole stamps
  are 1.2 s of each thread's 5.0 s `table_stamp` (360k whole stamps, 3.4 us); the other ~76 % is ~10.7 memo hits a table and the scan.
  The 65 s of `t.stamp.all` is mostly the heap-scan threads (41 s) and `heap-publish` (14.5 s), off the job threads' path. New:
  `VICTORY_TABLE_SLOT_SKIP` (off since 2026-12-22, `=1` on: it skipped ~0.02 % of slot visits in w220..w232 while every miss paid its digests; `table_slots.rs`): a table that misses on content takes per-slot xxh3 digests of its
  old entry, validates the entry as for a hit and stamps only changed slots (`table_shared.slot_{tables,skipped,stamped}`; bench
  `bench_table_slot_skip` x1.2-1.46 per table at 1-2 new slots of 12). `VICTORY_TABLE_REFILL_SAME` is off (63 same vs 921k diff).
  `VICTORY_ROOM_CACHE` (default on; `resource/room_cache.rs`) and `VICTORY_COVERED_FAST` (default on) answer a whole stamp's room and
  `fixed` checks from the thread's last run instead of 5-6 shared guards (`bench_whole_stamp`, 4 threads 908 -> 469 ns).
  `stamp_memo.whole_{entry,constant,placed,other}` split whole stamps by record kind.
- **`VICTORY_LOW_STAMP` (default on since 2026-12-26, `=0` = old; runtime, no warm, flippable; w380 paired: `t.table_stamp` -11.5 % [-20.1, -1.9], frame not told apart):** root-table views of the title's low arena (`0xf4700000` to 4 GiB,
  one import for the whole run, ~99 % of the views really stamped in w361) are stamped by adding a constant, before the memo is asked. A shadow, tile, mirror or gap goes the old way, and low
  ranges are no longer offered for VRAM tiles. Read `low_stamp.{tables,whole_tables,stamped,written,left,no_head,moved,looked_up}`. `list/stamp_cbv/low.rs`, `resource/low_arena.rs`.
- **The notes of a dispatch have one memo, and its root tables one question about how far they are readable (2026-12-26, `VICTORY_CH_NOTE_GROUP`, `VICTORY_CH_END_MEMO`,
  runtime, no warm, flippable with `--ab-switches`; the first is off since w362: both off against both on -1.4 % [-3.6, +0.9], no gain; the second is on).** Read `note_group.{shadow,tiles}_{hit,miss}`, `t.ch.{shadow,written,walk_roots}`.
  With the first on, `vram_shadow.quiet.*` stays 0 and `note_repeat.skipped` falls: its hits never reach those memos. `taint/note_group.rs`, `readable_memo.rs`.
- **`VICTORY_STAMP_FRAME_KEEP` (default on since 2026-12-26, `=0` = old; runtime, no warm, flippable; w370 paired: `t.stamp` -51 % [-65, -31], `table_stamp` -10 % [-18, -2], frame not told apart):** the first stamp of a frame for a texture of a
  resource object (`stamp_memo.miss_frame`, ~950 a frame in w359, 16 % of `table_stamp`) touches the image and gives the kept answer instead of going the whole way. Read `stamp_frame_keep.{hit,absent,changed,no_image}`,
  `t.stamp.*` and `t.table_stamp.*`; `stamp_memo.whole_entry` counts its hits too. A global "nothing changed since" epoch was priced first: it moves ~46 times a frame, so no table would pass. `list/stamp_frame_keep.rs`.
- **`VICTORY_STAMP_WRITE_BATCH=1`, `VICTORY_LOW_KEYS_FAST=1` (2026-12-27, both off, runtime, no warm, CPU-proved only, never loaded):** the first keeps the `mem.write.stamp.*`
  tally per thread (it cost two locked adds a written slot, between the stamp's own compare-and-swaps; a dump lags by under 1,024 writes a thread); the second tells a low buffer
  SRV's table key with the shape the walk already has and reads the description only when the GPU may have written the address. Same bytes and keys (tests). They are small
  (leaf samples of w423/w433: the counters and `note_keys` are about a tenth of `table_stamp`, and not all of it goes). Stack-scanned *inclusive* shares of `profile-*.folded`
  hold stale frames: use leaf samples (`maybe_request_promote` read 5.6 % and has 8 of 19,268).
- **`VICTORY_STAMP_LATE=1` (2026-12-26, off, runtime, no warm; flippable with `--ab-switches`; w404 paired: hooks on the critical path -20 % [-28, -11], GPU wait +2.7 ms, frame -1.1 % [-3.9, +1.8], not told apart: the
  scene was GPU-bound; try again when the GPU is cheaper):** the hook only queues a root table; one helper thread a recording thread (`stamp-late-N`, E cores, `VICTORY_STAMP_LATE_CPUS=p` = P cores) stamps behind it in the same order.
  Submissions, copies, depth-twin barriers, the shadow trace, unmaps and last releases, and the `Reset` of a list never submitted wait for what is queued; clears and new targets only when their image is not there.
  A view that first writes a texture waits up to 2 ms for tables other threads set before it (`first_write.*`); an image retired late is looked up again at the submission (`again.*`).
  Bench at load 40-55, live rate: a set 2.8 -> 0.35 us, joins 1.6 ms a frame, process CPU +6 ms a frame. Judge it by the `frame` row alone. Read `stamp_late.{queued,helped,behind_most,helper_cpu_us,wait.<why>,wait.<why>_us}`:
  in w404 waiting threads stamped a third of the tables themselves; the longest waits, summed over threads and the run, were clears (37 s, narrowed since, not loaded) and the trace (35 s). `panicked`, `conflict_refilled` and `again.lost` must be 0.
  Not with `VICTORY_SHADOW_CANDS_EXPIRE=1` (the trace stays armed and every flush waits) or `VICTORY_DEFER_RECORD=1` (no effect). `list/stamp_late.rs`.
  The older `VICTORY_STAMP_DEFER=1` (w195, w197: slower, single loads) spreads tables over shards, loses their order, and keeps shared counters out of VRAM (`stamp_trace::covers`): do not load it.
- **`VICTORY_TEX_PREP_LINGER` (2026-12-26, default on, `=0` = old; runtime, no warm, flippable with `--ab-switches`, CPU-proved only, never loaded):** a descriptor written into the heap no longer wakes a
  sleeping `tex-prep` worker with a system call each time (about 40 % of the descriptor hooks' samples in w400, ~0.2 ms a frame of the path, computed): one worker looks at the queue every 250 us while writes keep coming.
  Read `tex_prep.wakes` against `tex_prep.queued` (must be a small share), `tex_prep.{made,hit}` as before, and `perf crit job hook descriptor.copy`. `target/prep_queue.rs`; bench `bench_descriptor_live`.
- **`VICTORY_PROMOTE_FRONT_KEEP=1` (2026-12-27, off, runtime, no warm, CPU-proved only, never loaded; flippable with `--ab-switches`):** a thread's memory of its own tile promotion requests outlives the
  title's remaps. Each remap (~430k in w406) emptied it, so 11.4M of 18.7M requests took the one global queue lock to learn nothing. The queue ends up as if every request had asked it (test).
  Read `vram_tiles.async.requests_covered` (11.4M in w406, must fall far) against `requests_ring_hit`; `vram_tiles.async.ranges_promoting` must not fall. `phys/vram_tiles_front.rs`.
- **`VICTORY_ROOT_RANGES_WIDE=1` (2026-12-27, off, runtime, no warm, CPU-proved only, never loaded; flippable with `--ab-switches`):** a flush of root parameters looks up its addresses in 512 more import ranges a thread
  (by 64 KiB page, one line each, 32 KiB) before the 16 of `ROOT_LAST`. Bench, a flush of 8 addresses: over 40 allocations 7,227 -> 3,522 instructions (4,036 -> 2,036 cycles); over 8 about -9 % instructions and no fewer cycles; with the import
  tables changing every 5 flushes -4 %. Same words as without it (test). About 3,000 instructions a flush are left that it does not touch. Read `roots.wide_{hit,miss}` and `perf crit job hook list_record.execute_indirect.flush`,
  `list_record.dispatch.roots`. `resource/root_ranges.rs`; bench `bench_flush_instructions`.
- **`VICTORY_BLOOD_XG_TILE` (2026-12-27, default on, `=0` = Rust; runtime, no warm, CPU-proved only, never loaded):** the title's own texture copies through `xg_xs.dll` (`copy_into`, `copy_from`) go through Blood's
  `tile_fast` and, up to 2 MiB, `detile_fast` (above that `Layout::detile` splits over rayon and is faster). What they refuse goes to `victory_formats`. `victory-hle/src/modules/xg/copy.rs`, numbers in `blood/README.md`.
- **`VICTORY_BLOOD_ROOT_SCAN` (2026-12-27, default on, `=0` = the old walk; runtime, no warm, CPU-proved only, never loaded):** the 16 import ranges a thread keeps for root arguments are looked at all at once
  (`blood/kernels/root_scan.blood`, AVX2), a flush in one call. Bench of a whole flush: 1.6-5.8 times faster over 4 to 14 ranges, about the same over one. Not used where `VICTORY_ROOT_WORD_REUSE=1` or `VICTORY_ROOT_RANGES_WIDE=1` ask first (they
  look one address at a time). Read `perf crit job hook list_record.execute_indirect.flush` and `list_record.dispatch.roots`. `resource/root_last.rs`, `resource/root_resolve.rs`.
- **`VICTORY_EI_EARLY_DEAD=1`, `VICTORY_TILES_OWNS_GEN=1` (2026-12-27, off, runtime, no warm, CPU-proved only, never loaded):** the first lets a dead compute `ExecuteIndirect` with no count buffer (429 of 1,312 calls a frame in w423) leave before its
  arguments are looked at; the second gives `list/ei_notes.rs` a generation that moves only when the set of tiled pages changes, not at each change of page protection (125,658 in w423). At most ~0.1-0.2 ms a frame of the path (computed). `span_memo` could use it too (`dd4329443`, held).
- **Slot witnesses, read from w123 (2026-12-19, CPU-proved only; runtime switches, no warm).** w123: `table_stamp` 67-70 ms/frame over
  five job threads, ~5k tables/frame, ~10 of a table's ~10.7 slots are copies of stamped heap records (`unwritten` 16.6M of 23.5M hits)
  and every address-keyed layer misses (`table_shared` miss_new 1.04M + miss_content 1.27M; `table_slots` applied to 1.9 % of the content
  misses, its 64k direct-mapped digests thrash against ~1M distinct transient table addresses). The remaining cost per table is the memo
  hit's chain of cold dependent loads, ~10 a table. `VICTORY_SLOT_WITNESS` (default on, `=0` old; `list/stamp_witness.rs`): a per-thread,
  address-independent 2-way table keyed by a 64-bit mix of a slot's 32 bytes (stamp words and seal included). A slot whose bytes match a
  witness made *this frame* (no frame rule for a record with no texture key, as the memo hit has none), at the same `gens_now`, whose
  keys' retire counts and dirty marks and kind-0 entry free count are unchanged, is left alone and still tells the table entry its
  textures (`note_texture`). Witnesses are made after a settled non-heap stamp from the thread's own memo entry
  (`stamp_memo_policy::peek`: fixed device address of this generation, no missing buffer, `stamp_cas::holds`). The scan prefetches witness
  lines instead of memo sets when witnesses are on. Bench (`bench_witness`, load 15-45, alternating 6 runs, slowest 1 % of tables left out,
  `COLD_MIB` 0/4/48): ns/slot off -> on 99-109 -> 70-80 (x1.36-1.42), 219-227 -> 173-184 (x1.23-1.26), 716-762 -> 566-570 (x1.26-1.35);
  91 % of slots skipped in the bench's shape. Tests: `stamp_witness_tests` (skip across frames for buffers, import move, rewritten slot,
  retired key, same bytes on/off over a random run). Counters `stamp_witness.{skip,miss,record,refused}`. Not an
  address-keyed table-content cache: a table with a per-draw constant buffer view has no twin by bytes, and a slot the title copied
  without the stamp words needs its writes replayed. `VICTORY_STAMP_MEMO_L1_LOG2` (default 13; 14-15 = more records a thread, 4-8 MiB each)
  and `VICTORY_STAMP_MEMO_SHARED_LOG2` (default 16, 18 = 50 MiB) are the thrash tests for `stamp_memo.miss_absent` 2.47M.
  Two tests fail on a clean HEAD, unrelated: `heap_sweep::tests::only_views_that_are_not_unordered_access_are_deferrable` (SIGSEGV) and
  a flake of `shared_tests::a_texture_record_of_an_earlier_frame_is_touched_not_stamped_again` (once in 7 full runs).
- **The title's root tables lie inside the resource heap (read from w131, 2026-12-19, CPU-proved only; runtime switches, no warm).**
  `table=0xf511de00`, `0xf54df340 + n * 0x20000` against heap `0xf4700000..0xf6d00000`, so every table slot took the *heap*
  path (`stamp_index::note_dev` + `heap_owners::note` per slot, shared by 13 threads) and `stamp_witness::record` refused it
  (`stamp_witness.record` 0 against 10.1M misses live: the witnesses never ran). No bench had its page inside the heap
  range. `VICTORY_TABLE_TRANSIENT` (default on since w135: table_stamp 93 -> 43 ms/frame, 8.62 fps vs plain 7.75/8.50, same picture; `=0` = old; `list/heap_transient.rs`) marks the slots of every hooked table fill and gives
  them the root-table path (coarse `UNINDEXED` note, witness, heap-scan jobs dropped); bench (tables inside the heap range):
  1 thread 182 -> 80 ns/slot warm, 245 -> 167 at 4 MiB cold, no gain at 48 MiB; 5 threads 745-977 -> 120-137 (x6-7).
  `VICTORY_TABLE_CENSUS=1` (diagnostic) counts distinct records and repeat tables a frame. 80 % of the run's whole-stamp
  time is on the heap-publish/heap-scan threads (77-106 us a stamp, texture making inside), the job threads' stamps are 6
  us: read `docs/status/w132-table-transient-2026-12-19.md` before touching the table path again.
- **Table stamping on the job threads, read from w103 side 4 (2026-12-19, CPU-proved only; runtime switches, no warm).**
  - **What `table_stamp` is.** `table_stamp.count` 1.65M = `table_fill.noted` 1.63M = `miss_new` + `miss_content`: it times the
    tables the title filled, not the 722k `hit`s (those cost one compare and carry no timer). Per such table: ~10.7 memo hits
    (17.7M `stamp_memo.hit`, 73 % `unwritten`: the title copies stamped heap records) + ~1 whole stamp (`fill` 1.69M, the
    per-draw constant-buffer record, new every time; 5.5 us mean, p50 2 us).
  - **Why 1.5 us a hit live against 75-110 ns in the bench.** Not a missing cost in the code. (1) Wall timers on a machine at
    load 45 (28 threads): `t.table_stamp` p50 9 us, mean 22.5 us, p99 147 us, max 260 ms; the ~13 us/table between median and
    mean is time spent waiting to run again (a table is ~10 us, a timeslice ~3 ms, a wait several ms: 0.3 % x 5 ms = 15 us).
    The same factor shows on every stamp timer (whole stamp of a committed buffer view: 0.56 us bench, p50 2 us, mean 5.5 us).
    `VICTORY_STAGE_TIMERS=cpu` (new, a syscall per timer) makes every `t.*` row this thread's CPU time: read `table_stamp`
    again with it before cutting more. (2) Cold caches: a hit is a chain of dependent loads (memo set, entry free count, dirty
    filter and retire epoch per texture key, then the shared set on an L1 miss); `bench_prefetch` reads `COLD_MIB` of memory
    before each table and gives 107 ns/slot warm, 290-340 at 4 MiB, 1.4 us at 48 MiB (the live figure; part of that is the
    code itself going cold, which a live thread's does not). The job threads' CPU is 46 ms/frame each in all, `table_stamp`
    27 ms/frame wall: expect ~11 ms of it to be CPU, so a cut saves at most that per thread, and the threads are not the
    critical path (submit thread: slot-wait 75 + execute 41 ms/frame).
  - **`VICTORY_STAMP_PREFETCH`** (default on, `=0` off; `stamp_memo_prefetch.rs`): `stamp_table` runs two stages ahead of its
    stamps (the memo set of slot i+4, the entry's free count / dirty word / retire epoch, or the shared set, of slot i+2) and
    reads the shared generations once. A hint: `a_scan_with_prefetch_leaves_the_bytes_of_a_scan_without`. `Memo` is now
    `repr(C, align(64))`, the checks in its first line. Bench (`bench_prefetch`, alternating 6 runs, slowest 1 % of tables
    left out): x0.97 warm, x1.17 at 4 MiB, x1.04 at 48 MiB; runs vary +-15 %.
  - **`VICTORY_TABLE_REFILL_SAME`** (default on, `=0` off; `table_shared::refill_same`): a table the title filled again
    (new fill generation) whose bytes are the bytes its entry stamped (`Entry.hash` is now kept on the fill path too) is a
    hit under the new generation: counts `table_shared.refill_same` / `refill_diff`; same `validate` (meaning log, texture
    epochs, frame) as any hit, and the scan's count rule (same count, or a count that reaches the slot that ended the scan).
    Unknown live rate: the per-draw CBV record differs each frame, so tables with one probably never match; if
    `refill_same` stays near zero, drop it (cost per miss: one xxh3 of the table + 3 generation reads).
  - **Not done:** moving the stamps to a worker (the stamp words must be in the table before the list's next flush, and a draw's
    `parameters_in` reads them: no CPU proof of that ordering); a `(buf, size)` second memo level for the fresh per-draw
    CBV (the whole stamp is 1 per table, the biggest single piece: 5.5 us of ~10).
- **Descriptor stamping** (`ac2768de`): the root-table cache now goes stale only where a descriptor write lands
  (was: any write anywhere). Stamp calls 50.3M -> 25.7M, 1631 -> 746 ms/frame over all threads; fps unchanged
  (off the critical path). Counters: `table_cache.*`, `placed_cache.*` in `counters-*.json`; most remaining
  misses are `miss_new` (the cache is per list and cleared on barriers; a shared cache is the next step).
  **b10 (2026-12-12), CPU-proved only:** the cost was not the table cache. (1) `readable_end` (739k calls, 19.9 s,
  p50 20-30 us on the job/tex-make threads, also under `tex_lazy`'s queue lock) walked every 2 MiB bucket of the
  fault trap across the title's adjacent 24 GiB arenas once a VRAM chunk was live, with `victory-devmem` at
  opt-level 0: now one count per GiB group (`1203840a`, bench 9.6 us -> 40 ns; `VICTORY_READABLE_SCAN=1` = old).
  (2) 942k of 1.25M whole stamps were kind-0 records (views of resource objects), which the stamp memo refused:
  now remembered while their table entry is not freed (`337a4ca1`, `VICTORY_STAMP_MEMO_KIND0=0` = old). Read
  `frame readable` (new) and `frame stamp` in `perf frame`, `t.readable.*.p50_us` (expect ~0), and
  `stamp_memo.{kind0_hit,miss_entry,refused,kind0}` in `counters-*.json`. `VICTORY_TABLE_SHARED=1` stays off.
- **Tried and reverted: rotating ring slots** (submissions always record into slots `0..n` and wait for the
  previous submission). A live A/B (`rr1`): steady fps 2.2 -> 2.3 (noise) and the rotating side ended
  `GPU TIMELINE FROZEN` (8 s, no Xid). The frame is GPU-bound, so overlap buys nothing yet; don't retry it
  before the GPU cost is down.
- **Tile promotion upload, pipelined (2026-12-19, CPU-proved only; runtime switches, no warm).** w107: 3,050 batches of ~8 tiles
  spent 76.7 s wall / 63.4 s CPU in `phase.upload_*` (~25 ms per 512 KB copy): the fence wait sat behind the texture staging
  ring on the shared transfer queue and spun in the driver on the worker. `VICTORY_TILE_COPY_QUEUE` (default on; `=0` = shared
  queue): a 2nd queue of the dedicated transfer family (RTX 4090: family 1 has 2) for tile copies, also used by the blocking
  tile copies. `VICTORY_TILE_PIPE` (default on; `=0` = blocking upload on the worker, `_DEPTH` 4): the worker submits
  (`TileSlabPool::submit_tiles_async`, bytes are in staging before it returns) and goes on; `vram-finish` sleeps on the fence
  then binds, publishes and sets `ready` (`vram_tiles_finish.rs`), so a tile is never bound before its copy completed;
  `pipe::barrier` runs before the heap-import retires of a drain. Read `vram_tiles.async.pipe.*` (`fence_wait_us`,
  `full_wait_us` = backpressure, `inflight_max`, `barrier_us`) and `phase.upload_*` (now staging + submit only), `placement rt`
  `not_promoted` MB/frame. Gate `G17` (`g17_tile_async_upload`) times blocking vs pipelined batches on the device.
- **Heavy-loop cost, CPU-proved only (2026-12-13, b13 outliers `5b5e531f` lightAtlas_Sprite, `298a2e62` SkyRadianceCache,
  `70cd2610` CloudMultiScatteringCache, `7638ef47` PS_BakeDecorations).** Their hot loops make 78 / 67 / 21 / 27 serial
  `DontInline` guarded loads per trip (a call boundary the driver cannot schedule loads across; the console issues the
  `s_buffer_load`s back to back and waits once). `VICTORY_GUARD_INLINE_LOOPS=1` (off, keyed; `emitter/inline_loops.rs`) makes
  the calls *inside entry-point loops* reach `Inline` copies of the helpers (closure, fresh ids, `NoContraction` copied) and
  leaves every other call outlined: loop `DontInline` calls -> 0, expanded size lightAtlas 28.9k -> 39.9k instrs
  (`VICTORY_GUARD_INLINE=1`: 76.7k), Sky 6.8k -> 18.7k (full: 23.8k). Composes with `auto`/`gfx` (they inline small
  modules whole first). With `VICTORY_RESOLVE_LICM=spec VICTORY_GVN_ROOT=1 VICTORY_GVN_SMEM=1 VICTORY_LICM_SMEM=1`
  (all four exist, off) the *invariant* loads leave the loops: Sky 67 -> 13 calls per trip (`=all`: 0), Cloud 21 -> 2 (`=all`: 1),
  lightAtlas 78 -> 46, BakeDecorations 27 -> 26 (its loads depend on the loop index: inherent). `LICM_SMEM=all` took
  `CS_Gather_Classified_0` to 255 regs, so the default budget stays 32. Live A/B: `--ab-live` with those switches.
- **Warm after an emitter change**: `scripts/warmd` took ~80 min on 24 jobs; ~15 giant computes (InstanceCulling,
  lighting) take 15-21 min each to compile, one 33 min. Any translator source edit (even a comment) changes the
  translator hash and needs this again: batch emitter changes.
- **Compile queue while a load runs (`dl1`, read from its log, 2026-12-12).** `queued=372` at 111 s was the
  `BigCompute` lane *translating* (translator changed; driver compiles were cache hits, p50 0.37 ms, p90 9.6 ms):
  3 workers at 80-94 % drained ~8 jobs/s. Not CPU competition: `bg-precompile-*` are `SCHED_IDLE` on E-cores and
  the run used ~10 of 28 CPUs; they did speculative archive work while wanted jobs queued. Of 894 bound computes,
  254 were never made; **195 of those were `CS_RaytracingResolve`** (deferred tier, by design last), the rest screen
  probes / temporal resolves / emitters. New report lines: `waits` (bind->made p50/p99 per family, open waits, from
  `pipeline::waits`' `pipeline-wait|` lines; `<out>/waited-pipelines.txt` + `<cache>/waited-pipelines.txt`, put first
  in the next `--warm-auto` list) and `pending at ... (W wanted by a bind, D deferred ray-tracing/probe tier)`.
  Default fix: a `GiantCompute` worker takes its giant permit *with* the job and passes permit jobs over while none is
  free (`VICTORY_GIANT_PERMIT_POP=0` = old: up to 4 workers parked in the permit wait). Off-by-default switches to
  A/B live: `VICTORY_BG_PRECOMPILE_HOT=1` (bg-precompile + warm lane translate wanted computes first),
  `VICTORY_DEFERRED_LAST=1` (deferred tier after primed lit-world jobs), `VICTORY_PRIME_WAITED_FIRST=1` (boot
  primes the waited book first), (`VICTORY_PRODUCER_WAIT_MS` is gone: `VICTORY_COMPUTE_BIND_WAIT_MS`, default 400, covers every compute bind),
  or more translators: `VICTORY_LANE_WORKERS=bigcompute=6`. Driver time in `dl1` was 3.3 s for 732 computes (136 giants
  28-44 ms, cache hits): the compute lanes' time is **translation on the lane thread** (a big container translates in
  `BigCompute`, then moves by SPIR-V size). `waits` lines split each p50 into `(queue X s, work Y s)` (work = a worker on
  it: translation, probe, compile); the compile's own `ms=` includes the probe and permit wait.
  `VICTORY_GIANT_PERMIT_SIZED=1` (off): permits charged by SPIR-V size (1.5 GiB up to 1.4 MiB, then 1 GiB + 1.4 GiB/MiB,
  max 6 GiB) instead of a flat 3 GiB each, so three ~1.3 MiB resolves run at 6 GiB free and two 3.8 MiB culling modules
  need 12 GiB. The offline compute warm builds the deferred tier (`CS_RaytracingResolve*`, ~200 of ~245 cold giants) last.
- **Unmade pipelines after a full warm are the driver, not the warm (`b11` vs `b10`, 2026-12-12).** `b11` made 410 of 619
  keys (`b10` 683/691) after `scripts/warmd` built 3166 of 3167. Audit: (a) not in the book: **0** (all 1305 `b11`
  `hot-pipelines.txt` tokens, `|dual` variants included, were in `<cache>/hot-pipelines.txt` before the run); (b) warm/run
  key mismatch: **0** (same `spirv-67cc...-w32` dir; `gpl_pre_raster` 274/274 and `gpl_fragment` 304/304 were cache hits, no
  `not in the pipeline cache` line); (d) refused by the driver: **43**, every one `vkCreateGraphicsPipelines: unknown error`
  after 0.4-7 s, from 18:01:01.8 (the world's first seconds; NVRM `can't update VA space` at :03), the same keys made in
  6-26 ms in `b10`; (c) still queued at device loss: **~166**, 159 of them `TL_PS_*` on `Lane::Lighting` (169 queued): its 2
  workers sat 3 + 3 s in refused creates, then 5-6 s in two creates that returned only when the device was lost (01:14.94),
  after which the queue drained at ~25 ms each. `b10` had the same refusal burst (18 lines, 47:03-05) but its `TL_PS_*`
  were bound and made (179) at 47:00.8, before it. The ~3.5k null **compute** binds in one second are taint policy drops
  (`taint.dropped_by_policy` 4673; `b10` 9697), not pipelines. Next: the driver's failure (VA space / the
  `draw_indirect args=[4293655596,...]` hang), not warm coverage.
- **Warm memory (2026-12-12):** `warmd --jobs 20` under `WARMD_MAX=12G` was OOM-killed 5 min into compiling, 5 s after its
  first checkpoint was due (inferred, not measured: the caches it opens are 2.1 GB graphics + 2.8 GB compute on disk, and
  a save holds one more copy);
  `--jobs 10` finished. `scripts/warmd` now clamps `--jobs` to `(cap - cache files - 2 GiB) / WARMD_JOB_MIB` (512), and
  `translate --warm-pipelines` sizes its compile workers to the cgroup headroom it measures once the caches are open, less
  one cache copy and 1 GiB, at `VICTORY_WARM_JOB_MIB` each, and starts a compile only while that much is free
  (`pipeline/warm_memory.rs`; `warm-up      N compile workers of M asked: ...`).

## The GPU is the user's desktop: never take it down

The RTX 4090 that runs the title also runs the user's Wayfire session (all four
monitors are on it; the i7-14700K's Intel iGPU drives none). It was lost
**twice on 2026-12-04**, both times after earlier trouble *in the same boot*:

- ~02:55: a session kept soaking after repeated Xid 109/31/13 faults and 3.6M
  BAR1 `can't alloc VA space` lines, saw `vkCreateDevice` fail and reran the
  test that had just MMU-faulted the card (G3); five seconds later the card
  locked (`RC watchdog: GPU is probably locked`, `FAULT_UNBOUND_INST_BLOCK` for
  every client). Reboot, NixOS rollback.
- 07:24: BAR1 ran out at 03:46 (STOP written); the STOP was removed at 07:08;
  07:12 Xid 31 (copy engine `FAULT_PDE`, `st-load1`), 07:17 Xid 109 + 31
  (`ab-new1`), STOP written again, removed by the user at the agent's request,
  `gpu-check`'s 10-min cool-down waited out, and at 07:22:50 the next game load
  (`ab-off2`) started. Its timeline froze 3 s in **with no Xid**; at 07:24:08 a
  TLB invalidation timed out -> Xid 175 (memory subsystem) -> GSP timeout ->
  Xid 154 (needs a reset). Desktop gone, reboot. The soak itself hung joining
  an `nvidia-smi` stuck in the driver and never wrote a report.

**No reboot is required** after Xids or MMU faults earlier in the boot (user
decision, 2026-12-08): keep working, don't tell the user to reboot. Per-boot
lockouts (`gpu.STOP` / `gpu-check` blocks) were **removed** by user decision so
earlier mistakes do not block subsequent work; `scripts/gpu`
now does **`flock`-only serialization** across worktrees (recording `gpu.holder`
and delegating to `scripts/shell`), while `report.txt` still logs any
`kernel Xid` lines that occurred during the run's time window.
Rules:

- During a run the soak stops the child at the first card-level kernel line or
  a fault of its own process, stops asking `nvidia-smi` once the run is in GPU
  trouble (every `nvidia-smi` call has a 10 s deadline; one that does not
  answer is card-level), and a child still alive 5 s after SIGKILL (stuck
  tearing down a hung channel) is card-level.
- **A stuck submission is named by pipeline only unless the run had `VICTORY_BREADCRUMBS=1`** (off by default since 2026-12-26: two markers a
  command cost 6.5 % of a frame, w358, paired). Turn them on for a load that is meant to find a hang; an `--ab-switches` side needs them on in the base.
- **Card-level signs get reported to the user at once**: `vkCreateDevice`
  failing, Xid 8/62/79/119/120/154/175, `GPU is probably locked`, `can't alloc
  VA space`, `FAULT_UNBOUND_INST_BLOCK`, `TLB invalidation failed`, `GSP
  Timeout`, a frozen or flickering desktop the user mentions.
- **Never rerun something that faulted or froze the GPU** unchanged, and never
  start another run of the same *class* (e.g. another game load on a branch
  whose last load faulted) until the cause is named, changed and proved on the
  CPU side (SPIR-V, address arithmetic, unit tests). An A/B of a different
  switch is not a fix: `ab-off2` was the "safe" side of an A/B and took the card.
- **One GPU run at a time unless measured otherwise**; no `--parallel` above 2,
  never two agents with GPU runs at once. **Agents run every GPU command
  through `scripts/gpu <cmd>`** (in place of `scripts/shell`) to hold the
  shared `flock` across all worktrees.
- **Gate tests are opt-in** (`VICTORY_GATES=G1,G2`); G3 (dma-buf alias of ReBAR)
  is `#[ignore]`d: it faulted the card. **Host image copy runs BAR1 out after
  ~26k textures** (every game load past ~40 s, and one at ~23 s: `rd-on1`, 2026-12-04 03:46 -- no game loads until BAR1 growth is fixed); the guard stops the run at the
  first `can't alloc VA space` line. It stays on because `VICTORY_HOST_IMAGE_COPY=0`
  blanks the picture (mapped textures are only refreshed through host copy,
  `target/loop/readme`, 0 non-bg px); fewer BAR1 mappings is PLAN P4/P5.
- The kernel log is readable without root: `journalctl -k -b 0 --since -30min |
  rg NVRM`.

## Run everything inside the dev shell, or there is no Vulkan device

Outside the Nix shell there is no Vulkan loader/NVIDIA ICD: `victory` boots
with **no device** (`record.rs` logs "no Vulkan device on this machine ...
recorded and not submitted"), and every symptom after that is an artefact.
Every command that *runs* something — soak, test, bench, build — is prefixed.
Only static `victory inspect|config|census|descriptions` are fine without it.

- `scripts/shell <cmd>` — cached `nix print-dev-env --impure` (in
  `target/devshell`, keyed on Nix files + `flake.lock`), same env as
  `nix develop --impure --command`, 1.8 s → 0.05 s per call. Prefer it.
  `SHELL_REFRESH=1 scripts/shell true` rebuilds the cache; fall back to
  `nix develop --impure --command ...` if in doubt.
- **Tests: never `cargo test`.** Always `cargo nextest run [-p <crate>]` inside
  the shell — crates need shell-only libs (`libX11`, `libudev`, Vulkan loader,
  `spirv-tools`), and nextest isolates a panicking test. Same for `build`,
  `clippy`, `bench`, and `cargo xtask …` (alias for `cargo run -p xtask --`).
- `-p victory-vulkan` / `-p victory-gpu` tests skip cleanly without a driver.
  **Run CPU suites with `VK_ICD_FILENAMES=/nonexistent`**: with a driver, `vram-promote` opens the device while a
  short test process exits, and tests that passed end as SIGSEGV/SIGABRT or hang (2026-12-24: 8 of 5441).
- `cargo xtask shaders --strict` is the shader gate: fails on any refused
  container *and* on finding none. **It now runs once per host subgroup width
  (`--wave 32`, `--wave 64`, default both, 32 first, each in its own process
  with its own cache/manifest under `w32/`) and prints `host wave: N lanes`**:
  the runtime sets `VICTORY_HOST_MAX_WAVE=32` for NVIDIA, and a 64-lane-only gate
  said "0 refused" while a game load logged `v_readlane_b32 of lane 63`.
  **At wave 32 (2026-12-09, `shaders.rpf`, 26,503 containers): 3 refused**, all
  `v_readlane_b32 of lane 63`, the one examined being `vfx_triangleClip:CS_DefragHeap_ComputeRelocations`, in a
  look-back loop (no workgroup barrier is uniform there). Cold wave-32 run: ~87 min
  debug, 8 jobs, `nice`. **Wave 64 (older figure): 580 refusals of 26,503
  containers in the title's `shaders.rpf`** (21,513 before the `Operands` spill
  bug in `victory-spirv` was found: an instruction with more than eight operands
  emitted only its tail, so `OpSwitch` was refused by `spirv-val`). What is left
  is all `GFX10 code` -- `VoxelizeGeneric` 195, `TrailmapDeformData` 95.
  It finds containers like `victory precompile` (`victory_shaders::sources`: SGD5 records unpacked, others by
  magic; every shader here is packed in `shaders.rpf`). `victory precompile`
  translates each container as a run would and lists failures by reason.
- **Every hash has a name when the title gave it one** (PLAN §24 R2):
  `victory shader-names [rpf] [hash...]` builds the hash -> name table beside
  the shader cache (`<cache>/shader-names/shaders.names`, stamped with the
  archive's length and mtime) and answers for a hash. A run installs the same
  table on a thread of its own, so a frame dump or a refusal prints
  `5983e7a1cb6cacb2(PS_IntegrateEnvBRDF)` rather than bare digits, and
  `cargo xtask shaders` prints its refusals a second time by effect. Until the
  table loads (or without `shaders.rpf`) a log keeps the bare hash.
- `cargo xtask tune` prints the allowed `-C target-cpu` (opt-in, never default).
  `cargo xtask keys dump|scan|verify` is the remapper's toolkit.

## NEVER run `victory` directly — always through `victory-soak`

**Game runs are windowed on the real desktop (user, 2026-12-09):** always `--window`, never headless, never on a private sway / `WAYLAND_DISPLAY=wayland-2`, so the user can watch progress and how it looks. Replays that can show a window do too.

No exceptions for `victory run`: not a quick probe, not "checking if it's
flaky", not under `timeout`, backgrounded or `env VAR=...`. A bare run gives an
exit code and can hang *you* (no stall timer, RSS/VRAM guard or report); the
soak gives a verdict, fault site, stacks and call trace. Only static
subcommands (`inspect`, `config`, `census`, `descriptions`) may run bare.

The sole exception is a run that *must* be interactive (window, input, live
frame time) — state that decision out loud in the message that runs it.

```sh
scripts/shell cargo build -p victory -p victory-harness
scripts/shell ./target/debug/victory-soak --for 20 --stall 5 --out target/loop/probe \
    --vram 1024 -- ./target/debug/victory run <title.exe> --execute
```

**Read the soak output before running separate `inspect --disasm` calls.** By
default it sets `VICTORY_SEH_TRACE=1`, captures GPRs + fault-safe memory/stack
string previews, disassembles the top 3 fault frames (2 stalled guest frames;
`--no-disasm` to opt out), prints the last 20 RLE-compressed HLE calls, and
writes `probes`, `disasm`, `calls_tail`, `stall_kind` to `report.json`.

### The standard load: `scripts/load`

Use `scripts/load <name> [VAR=value ...] [-- soak flags]` for a normal game load instead of typing the soak line (2026-12-22; it
replaces per-session scratch scripts that were lost on reboot). It holds the switches every w2xx run used (since 2026-12-26 without `VICTORY_STORE_PREFETCH_MAX_PSS_MIB=1536`, which kept the boot prefetch from importing anything: about +1.2 GiB of host memory early; and also `VICTORY_DROP_HOST_AVAIL_MIB=12288`: files read once leave the page cache while under 12 GiB are available), so runs stay
comparable; waits until the machine is quiet (>= 14 GiB, load < 14, no compiler); prints the score lines. When other programs took over 20 % of the P cores or the kernel stopped threads over 5,000 times to free memory, it prints `whole-run means VOID` if at least 5 scene windows are clean (compare only those, with `--vs`), else `SPEED VOID` (compare nothing). `--warm` first warms
with the load's own environment, overrides included, which a hand-started `scripts/warmd` got wrong on 2026-12-16. `--dry` prints
the commands. Since 2026-12-26 it sets `VICTORY_SHADOW_AUDIT_EVERY=0`: the audit of the named kernels' views cost 8-15 us a hair-solver dispatch on the title's
recording threads, 19-57 ms in some frames (`docs/status/prefault-turn-2026-12-26.md`). `VICTORY_SHADOW_AUDIT_EVERY=1` brings the `shadow-audit|` lines back; runs before that carry the cost. Since 2026-12-26 `--warm` waits up to `LOAD_WARM_WAIT_MIN` (90) minutes for a GPU run (or a full heavy slice) to end, says so
(`waiting, not skipping: ...`), starts the warm again when a GPU run stopped it, and exits 4 without a load when the warm did not run or failed
(w325 loaded after a skipped warm). By hand: `scripts/warmd --wait MIN` (exit 75 = not warmed); without it `warmd` still skips with exit 0.
It also samples `nvidia-smi dmon` once a second (`<out>/gpu-dmon.txt`) and prints `gpu power ... W, MHz, memory controller %, PCIe`
(`scripts/gpu-power`, 2026-12-25): 192 W of 450 at 87 % busy = the GPU waits on drains; a change that lets work overlap raises it. Examples: `scripts/load --warm w240-merged`; `scripts/load w241-rt VICTORY_RAYTRACING=on -- --dump-at 60,90`.
**`--strict`** (2026-12-26, opt-in, no live load yet) replaces the quiet gate by `scripts/load-quiet`: 6 checks 10 s apart with >= 20 GiB
available, load <= 12, memory pressure (PSI avg10) some <= 1 % and full <= 0.5 %, IO full <= 2 %, swap in + out <= 64 MiB/s and no compiler. It prints
why it is blocked and exits 3 after `LOAD_WAIT_MIN` (90) minutes. The plain gate lets a run start at 14 GiB, less than a load's own 17-19 GiB, and such runs
were void with a quiet CPU (w320, w322). Limits: `LOAD_QUIET_*` (listed in `scripts/load-quiet`; a mistyped one exits 2 before any warm). Not with `--now`.
**`--now` skips the quiet gate but not the memory** (2026-12-26): it waits for 14 GiB available too. w369 started at 12.7 GiB beside an 11 GiB analysis outside `scripts/heavy`, and the kernel ran out of memory on the whole machine: run `victory-soak --critpath` and every other analysis through `scripts/heavy` as well.
`LOAD_VOID_OTHERS_PCT` (20) and `LOAD_VOID_RECLAIM` (5000) move the two whole-run VOID limits. Fixtures (no load, no lock): `scripts/load-quiet-test.sh`.
**True GPU frame time:** the default `VICTORY_GPU_TIMESTAMPS=1` writes one `ALL_COMMANDS` timestamp at every pipeline bind. That is not a
drain (corrected 2026-12-26): later commands do not wait for it, and it costs ~0-0.3 ms a frame in all (matched windows of w308/w309
against w314). An interval runs from one completion to the next, so with overlap the *share* of a pipeline is attribution; the total
holds. `scripts/load <name> VICTORY_GPU_TIMESTAMPS=submit` marks only list ends: GPU ms/frame and fps, no per-pipeline table. Use `submit` for fps claims and `1` to find what is expensive.
**When you change victory-soak, `scripts/load` or `scripts/gpu`, update this file in the same commit** (user, 2026-12-22).

`perf memory   cgroup pressure` reports the child's own cgroup in the steady window. Linux PSI `some` measures
time when at least one task stalled on memory. `full` measures time when all active tasks stalled. The report
includes the worst interval between valid adjacent samples (usually 5 s). Missing or rotated samples make the
window total unavailable. Compare with the machine-wide reclaim line separately. The speed validity limits still apply.

### Soak flags

| flag | what it does |
|---|---|
| `--break <rva[:count[:[reg+off]]],...>` | live `int3` probes logging regs, string previews and `[reg+off]` reads, up to `count` hits (default 5). **Use instead of statically reversing callers.** Every hit, with time and tid, lands in `<out>/run-*.log.probes` (stderr keeps only a tail). (`VICTORY_BREAK_RVA`) |
| `--watch-write <[*]0xVA\|+RVA[+off][:len[:count]],...>` | hardware **write** watchpoints (max 4, `len` 1/2/4/8, default 8 bytes, 20 hits): logs old -> new, the instruction *after* the store, regs and image addresses on the stack to `run-*.log.probes`. `*+0x98448a8+8` follows the pointer at that RVA (armed once it is set, re-armed if it moves). **The way to find a writer when xrefs only show a getter.** (`VICTORY_WATCH_WRITE`) |
| `--hle-ret <Sym=hex,...>` | override an import's return value (`VICTORY_HLE_RET`) |
| `--patch <rva:old:new,...>` | patch guest code at load (`VICTORY_TITLE_PATCH`) |
| `--build` | rebuild first; otherwise it warns when the binary is older than any `.rs` |
| `--repeat N --parallel N --baseline <prev-out>` | batch boots, tally fault sites, diff gone/new/still-there; writes `repeat.json`, `faults.txt`. With `--screenshot`, each run captures into `<out>/shot-<n>/` and the batch prints `N different frames` grouped by non-bg px -- **how to measure a picture that comes and goes** |
| `--stop-on <substr>` / `--fail-fast` | exit `PASSED` on a milestone line / abort `--repeat` on first crash or stall |
| `--watch +0xRVA,0xADDR` | sample mappings and distinct 64-bit values live |
| `--speed N` | scale the title's clock (`VICTORY_SPEED`, 1..=1000, default 1): QPC/QPF, `GetTickCount64`, `Sleep` (`w32_base.rs`). Host waits and GPU work stay real-time |
| `--skip-movie all\|1\|boot` / `--no-skip-movie` | default `all`; `1` = play-once movies only; `boot` (2026-12-27, never loaded) = the first movie only (the boot logo), so the opening cutscene's own movies play. **With `all` seconds 0-7 of the scene are a dark green picture: a flat green card that a 7.2 s movie covers. It is no rendering fault** (`docs/vodka-rules.md` "Cutscene movies"). Skips the *movie*, not Bink2 — DLL loaded, exports bound, movie set to its last frame (`modules/bink.rs`). (`VICTORY_SKIP_MOVIE`; old name `VICTORY_SKIP_BINK`) |
| `VICTORY_PAD=<t:BUTTON,...>` (env) | scripted pad on Linux. **On by default** (`DEFAULT_PAD`, `modules/gameinput.rs`: A every 0.7 s from 2.8 s to 24.5 s; it was 1.2 s to 14.8 s, which left slow boots on Brightness). A clock misses its screens when the machine is loaded: **`scripts/walk.sh <out> <padfile> [secs]`** looks at `<out>/current.png` and presses through `VICTORY_PAD=off VICTORY_PAD_FILE=<padfile> --screenshot last --out <out>`: A until FINISH SETUP? (the one near-black screen), then MENU (`WALK_FINISH=A` for A) -- Settings/CONTROL SCHEME reached at 22 s on a loaded run. Previous: (`DEFAULT_PAD`, `modules/gameinput.rs`: A every 1.2 s from 2.8 s): a plain run walks past the prompt to the legal screen. `VICTORY_PAD=off` keeps a run on the prompt -- what the "Already measured" baselines below were taken with. **`VICTORY_PAD=legal`** (`LEGAL_PAD`) adds the legal walk, see "legal screen Next: the real cause" below: it reached the loading art 4 of 4 at `87203f39`, **no longer** (Dec 3, after the 0.7 s pad: one run sat on Terms & Policies with Confirm focused, the other froze at ~45 s); a clock-driven legal walk needs a screen-driven driver like `scripts/walk.sh`. |
| `--window` | **interactive**: the child is not told `VICTORY_HEADLESS`, so it opens a real window and a swapchain on the desktop, with every guard (stall timer, RSS/VRAM) and the report intact; `--parallel` must stay 1. `report.txt`/`report.json` gain a `window` section from `VICTORY_WINDOW_STATS` (the presenter rewrites it once a second): frames, present mode, frame time p50/p99/max (gap between presents), time blocked in the acquire, present-call p99, swapchain recreations, worst resize wait, out-of-date/suboptimal counts. `victory run` itself opens a window whenever `VICTORY_HEADLESS` is unset: the title's own `Present` (no swapchain on the console) hands the shown target to `victory_gpu::window::Sink`, which `apps/victory/src/windowed.rs` implements by blitting it (scaled to fit, bars for another aspect, `UNORM` so the title's display-encoded values pass through) into a swapchain on the title's queue; a vsynced present paces the title (`frames presented` falls: 16.8k headless vs 4.8k in 25 s on a 240 Hz panel, by design). With `--screenshot`, `window.png` beside `current.png` is the swapchain image itself, once a second (`VICTORY_WINDOW_CAPTURE`): look at it for what the window got (size, bars, channel order). `VICTORY_WINDOW_RESIZE=<s>:<w>x<h>,...` asks the window for sizes from the moment it opens (the hand a soak has; 3 recreations, worst wait 2.8 ms). Keep each run <= 30 s and say "interactive run" in the message that starts it. `victory-soak --window -- victory frames --for-seconds 5` is the smallest check |
| `VICTORY_OUTPUT=<W>x<H>` (env, default off; for windowed runs) | native output size, e.g. `scripts/load <name> VICTORY_OUTPUT=3440x1440`. The title draws scene and output at that size (`docs/ultrawide.md`; a size it cannot serve ends the run); the display mode it is told stays 4K, as it reads only the refresh rate there. The window opens at that size, or scaled down to fit the monitor with the aspect kept (Wayland names no primary monitor: the one that shows it largest is assumed). `blocker` follows the presented target's aspect; without `--frame-dump` it takes this size's aspect, or 16:9 with the switch off, and says so (`--blocker-of` on an ultrawide run: set the variable again). One parser, `victory_core::output` (even sides, 640..=7680 x 360..=4320, 1:1 to 4:1; anything else is logged and off); read from the environment only, not from `victory.toml`. |
| live input (windowed runs) | with a window and `VICTORY_PAD` **unset** (or `live`) the title's GameInput reads the real devices instead of the scripted pad: gamepads through `victory-input` (gilrs; a device with no gamepad layout, such as a keyboard's joystick interface, is ignored), keys from the window's own events while it has focus. Headless runs and any `VICTORY_PAD=<script>` keep the scripted pad, so a windowed measurement that needs the legal screen sets `VICTORY_PAD` (e.g. the `DEFAULT_PAD` string). Default keyboard map, the title's stand-in pad (`FALLBACK_BUTTONS` in `gameinput.rs`): Enter A, Backspace B, X, Y, arrows d-pad, Esc MENU, Tab VIEW, Q/E bumpers, F/H stick clicks, W/A/S/D left stick, I/J/K/L right stick, Z/C triggers; keys are by physical position (`victory_window::keys`). Log lines: `gamepad connected`, `first gamepad input`, `first keyboard input`, `live input: ...` |
| a private compositor for windowed runs | the user's desktop may be asleep (a locked or blanked Wayfire stops frame callbacks and a vsynced present blocks after frame 1: `window 1 frames in 0.0 s`). Run a headless sway and point the run at it, so no window opens on the desktop at all and the refresh is a steady 60 Hz: `WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=gles2 sway -c <conf with 'output HEADLESS-1 resolution 1920x1080'>` (sway is in /nix/store; it takes `wayland-2` next to the desktop's `wayland-1`), then `WAYLAND_DISPLAY=wayland-2 victory-soak --window ...` |
| `--frozen-after S` | default 8 (0 = off): a GPU timeline stuck on one value ends the run as `GPU TIMELINE FROZEN` |
| `--cpu` | profile the *harness* with `hotpath` (off by default) |
| `--diff <report.json>` | before/after of verdict, device lost, picture colours, etc. — use it for commit messages. With captures on both sides it also prints `diff picture  N px moved ... bbox` (RGB as shown, alpha ignored) and writes `picture-diff.png` (moves in magenta) |
| `--bisect-hidden default\|VAR=v;VAR=v` | the ladder for content that is drawn but missing: baseline, a second baseline (the run's own noise), one run per switch (default `DEPTH_TEST=off`, `SCISSOR_TEST=full`, `BARRIER_TEST=skip`, `HEAP_SYNC=0`), `--parallel` at a time; each diffed against the baseline; verdict in `bisect-hidden.txt`. `INCONCLUSIVE` = two plain runs already differ: measure the flake with `--repeat` first |
| `--max-pss MiB` | alias for `--max-rss MiB`: enforces the child memory ceiling in MiB. PSS is read from the job's own systemd scope (`anon + shmem` + `RssFile`, no lock; 2026-12-25); outside `scripts/heavy`/`scripts/gpu` it is walked (`smaps_rollup`, 0.2-0.4 s with the child's `mmap_lock` held) every 5 s, and every second while RSS moves by 512 MiB or PSS is within 2 GiB of the ceiling (`pss_clock.rs`) |
| `--seed-data <dir>` | copies a saved data/profile directory into a fresh temp `VICTORY_DATA_DIR` outside the repo (keeps the seed clean and bypasses first-run setup) |
| `--capture <frame\|needle\|auto>` | **capture once, replay A/Bs** (below): the child writes one frame as `<out>/capture/frame-<n>.vcap` (`VICTORY_CAPTURE`, `_FRAME`, `_KEEP`, `_AUTO`, `_MAX_MIB` 4096); `auto` = first lit-world frame (>= 200 draws+dispatches with `MS_VS_Transform*` and `PS_DeferredTextured*`, needs the shader-names table); ends the run on `frame capture written` unless `--stop-on` is set; `report.txt`/`report.json` (`frame_capture`) give path, size, `replayable: yes/no` |
| `VICTORY_FREE_HOOKS=t:<s>[:<len>]` (env, default off; `docs/status/free-hooks-2026-12-22.md`) | **how fast the title's own CPU code runs when recording and submitting cost nothing.** Normal until the first Present past `<s>` s (from the first present) whose frame made >= 200 draws+indirect calls (`VICTORY_FREE_HOOKS_MIN_DRAWS`); then lists `Reset` from there on return at once from draw/dispatch/indirect/set/barrier/copy/clear, submissions carry no command (value waits, label writes and fences as ever, in order), Present skips the blit and dumps: **the window keeps the last picture**. It never renders again; with `<len>` the soak stops on `free hooks: window done` (an explicit `--stop-on` wins). `report.txt`: every `perf`/`score` line is of the normal part only; `free hooks`/`free normal`/`free window`/`free frame`/`free threads`/`free crit` are the window. Run: `scripts/load <name> VICTORY_FREE_HOOKS=t:60:20`. |
| `--warm-from <path\|latest>` | pre-warms the shader cache across all CPU cores (`victory translate --warm`) from a `hot-shaders.txt` file, `run-*.log`, previous `--out` directory, or `latest` (newest sibling dir under `--out`'s parent with shader hashes); every soak writes `<out>/hot-shaders.txt` |
| automatic pipeline warm (`--warm-auto`, `--cold-cache`) | **opt-in since `8a930fb7` (2026-12-09): a plain soak does NOT warm** (world loads crawl-1/crawl-3/wcap-10 all ran unwarmed; 70 cold mesh pre-raster parts made each world pipeline ~620 ms vs ~34 ms warm). Warm explicitly with `scripts/world-warm` or `--warm-auto` (skipped with an explicit `--warm-from`/`--warm-all-used`): before the child (and before the wall-clock watchdog arms) the soak merges `hot-pipelines.txt` of the newest 40 sibling `--out` dirs and the persistent book `<cache>/hot-pipelines.txt` (every run appends its own), drops what `<pipeline cache dir>/warm-built.idx` already lists (index keyed by pipeline token + the cache files' header bytes + "not shrunk"; a replaced/purged cache invalidates it), and runs `nice -n 19 victory translate --warm ... --warm-pipelines ... --jobs <all cores>` for the rest. Nothing left to build = no translate at all. `report.txt` gets `warm  N built, M already cached, K refused, T s` (`warm` in `report.json`). A `VICTORY_PIPELINE_CACHE_DIR` that holds no cache yet is **seeded by copying the shared `<cache>/vulkan-pipelines`** (graphics + `compute/pipeline.cache` + `compute/too-big.txt` + the index) unless `--cold-cache`. `--no-warm` is a no-op |
| `--max-wall <s>` | cap on the run counted **from child start** (so no outer `timeout` is needed; the watchdog budget is `max(--for + --stall, --max-wall)` + 60 s); stops gracefully, `stopped: ran past --max-wall`, report written |
| SIGTERM/SIGINT/SIGHUP to the soak | no longer kill it: the run is ended gracefully (cache write grace) and `report.txt`/`report.json` are written from what it has (`stopped: interrupted by a signal`). `scripts/gpu` forwards TERM/INT/HUP to the soak. A signal while still **waiting for the flock** has no soak to report: use `--max-wall` instead of an outer `timeout` |
| `gpu lock  waited N s (holder: ...)` | `scripts/gpu` exports `VICTORY_GPU_LOCK_WAITED_S`/`VICTORY_GPU_LOCK_HOLDER`; the soak prints and reports them (`gpu_lock` in `report.json`). The wait happens before the soak starts, so `--for`/`--stall`/`--max-wall` never include it |
| `blocker` section (`report.txt`, `blocker` in `report.json`; `--blocker-of <out>` re-runs it on an old dir) | with `VICTORY_PASS_TARGETS=1`/`--frame-dump`: the frame-sized targets of `passes.md` with the presented target's aspect in pass order with non-zero %, draws and shaders; `>>` marks the **first empty one after content existed upstream** and says why from the dump pass that drew it (matched by shader hashes, not pass number: `passes.md` and the dump number differently): N draws dropped for no pipeline (pending vs refused, by shader family), `[INDIRECT AUDIT]` args zero with the producer compute (bound or `pipe:0x0`), 0 draws, else "all draws bound, input X is n% non-zero: the loss is inside this pass". Then the end-of-run compile queue by lane, null binds total, **top 15 families still pending** (null-bound in the last 10 s) and null binds by family, from the log's `unbound-top|` batches (`victory_gpu::pipeline::unbound`, every 10 s; older logs fall back to the first 200 distinct "binds as no pipeline" lines) |
| `work` lines (`report.txt`, `work` in `report.json`; `victory-harness/src/report_work.rs`, counters `work.*` of `victory-gpu/src/work_books.rs`, 2026-12-26) | **Was every draw and dispatch run?** Three lines: asked against run; `left out by a switch (harmless)` = ray tracing off (`rt.<hash>`), no BVH builder (`builder.<hash>`), skipped movies (`work.movie_draws`, counted at draw time on lists with a skipped movie bound; `work.policy_draws` for `VICTORY_SKIP_PIPELINES`; older runs without `work.movie_draws` fall back to `work.movie_binds`), with the binds of each program; and **`LOST`**: `none`, or how many by cause (no pipeline yet, skipped for a lost producer, indirect arguments the clamp refused, indirect calls not recorded). Non-policy compute drops are counted unbatched in `taint.dropped_non_policy` and the first 32 are logged with hash, name, list, frame and pipeline state (`taint/dropped.rs`); before this fix, `drop_fast::bump(Dropped)` flushed before `Policy`, so `dropped_dispatches - dropped_by_policy` drifted by +1 per recording thread (`5` in w300..w374, `1` in w373). `report_work.rs` prefers `taint.dropped_non_policy` when present. Look at `LOST`, not at the null binds. A few asked calls are still in flight when a run ends, so asked - run is not a loss by itself. Before 2026-12-26 an indirect dispatch was counted as a draw, so `drawn/draws` read 0.6-0.8 on runs that lost almost nothing: do not compare that column across the change. |
| `--validate` | enables `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` + `--fail-on-vuid`, and writes a deduplicated `vuids` table/summary (`[ VUID-... ]` names + counts) in `report.txt`/`report.json` |
| `--vs <dir\|latest>` | prints a compact 3-line `delta vs <prev>` progress scoreboard (verdict, VUIDs, PSS peak, VRAM peak, Top-1 slowest shader `ms/dispatch`) at the top of `report.txt` against `<dir>/report.json` or the newest previous sibling dir (`latest`) |
| `--ab-live 'SIDE,SIDE,...'` (+ `--ab-skip-warm`, `--ab-warm-only`, `--ab-passes`, `--ab-need-gib N`, `--ab-ram-wait S`, `--ab-max-misses N`) | **live A/B in one command**, same side syntax as `victory replay --ab` (`VAR=v;VAR=v` per side, sides split on a comma followed by `NAME=`; `plain` = no switch; a lone side is compared against a plain baseline). Per side, one after another, into `<out>/<index>-<switch>-<value>/`: wait until `MemAvailable` >= `--ab-need-gib` (default 14) for up to `--ab-ram-wait` (900 s, then the A/B aborts), **warm with the side's env** (`warm_auto::auto_with_env`: the side's env goes to `translate --translator-id` and `translate --warm`, its own `warm-built-<fnv>.idx` index, so every side's hashes are warm and no side's warm masks another's), then the load with the same flags and `VICTORY_GPU_TIMESTAMPS=1` (unless a side says otherwise), then the side's own `report.txt`/`report.json`. Writes `ab-live.txt`/`ab-live.json` after every side: verdict, frames, fps p50 / 1% low / steady fps, GPU ms/frame, PSS peak, Xid, the lit-world score per side, and the **top-40 pipelines by \|delta GPU ms/frame\|** with ms/bind and ms/frame per side and per-hash deltas, named from the log / the shader-names table. ****Per side: first-bind translations (graphics library misses from `gpl_*_cached`, compute `cached=false` compiles) and bind->compile latency (first bind to "now a Vulkan pipeline", p50/p99/max); a side with more than `--ab-max-misses` (50) misses is flagged INVALID (its warm did not serve its run, so its deltas measure the cache).** Any card-level sign ends the whole A/B** (any kernel Xid of the run, device lost, `GPU is probably locked`, `can't alloc VA space`, `FAULT_UNBOUND_INST_BLOCK`, `TLB invalidation`, `GSP Timeout`, vkCreateDevice failing, Xid 8/62/79/119/120/154/175 in the log): the sides that ran are written, the process exits non-zero. A cold warm is 16+ min per side and is CPU work: run it first off the GPU lock, `HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19 ./target/release/victory-soak --ab-live ... --ab-warm-only --max-rss 20480 --out X -- victory run <exe> --execute`, then the loads under `scripts/gpu` with `--ab-skip-warm` (same `--out`). `--ab-passes` also dumps pass targets (`passes.md`) so the lit-world column fills; it costs frame time on both sides, so leave it off for an fps A/B. |
| `--ab-variants 'SIDE,SIDE' --ab-hashes <h1,h2\|@file>` `[--ab-variant-block 4]` | **paired A/B of shader translations inside ONE load** (`victory-gpu/src/ab/`, `docs/status/paired-soak-2026-12-22.md`; compute, and since 2026-12-26 vertex, mesh and pixel programs, CPU-proved only). A side is keyed `VAR=v;VAR=v` (checked against the translator's keyed list; runtime-coupled ones refused); the base is implicit. The soak warms each side into its own SPIR-V folder (since 2026-12-26 only the pipelines of the warm book that hold a listed hash; a hash no run bound is named), then the base. The run holds base + variant pipelines of the listed hashes and alternates them in blocks of N frames in ABBA order; a command list keeps the arm of its first bind until reset, also for the binds its submission puts in. An arm whose pipeline is missing, refused or still compiling runs the base and is counted (no dispatch or draw is dropped). **Graphics:** every pipeline that holds a listed program is a row of its own, `v1 af41f5f8+3e15e653@1234abcd mesh NAME + pixel NAME [c97 d126 dual quad]` (`@` = its key: another pass, mask or blend is another row); only the listed stages are swapped. A switch that moves a location between the stages is refused by name unless both programs are listed; other vertex attributes or colour outputs always are. ms/bind of a draw pipeline runs from completion to completion, so overlapping draws share it: judge the `frame` time of a plain run before a default changes. Example: `scripts/load --warm ab-gfx -- --for 240 --ab-variants 'VICTORY_RESOLVE_BATCH=1' --ab-hashes af41f5f825a9a42f,3e15e6530c6fa914,155208331182899f,11bde1439fd98505`. Not with `--ab-live`. `@file` takes every 8+ digit hex word of the file (e.g. a `hot-shaders.txt`). `report.txt`: `ab            v1 3476ab18 NAME  2.000 -> 1.800 ms/bind  -10.0 % [-11.2, -8.8]  faster  (pairs 40, intervals 400/396)` = base -> variant, 95 % interval of the paired (per cycle) ratio, both a 20 % trimmed mean since 2026-12-26 (before: a plain mean, which one compile stall could swamp; `--rereport` reads old runs the new way), the two times are medians; `not told apart` = the interval spans 0; `too few pairs` = under 8 cycles. **The result is `ab total`, `ab family` and `ab total frame` (2026-12-26); the per-kernel rows are attribution**: an interval runs from completion to completion, so among overlapping jobs time moves between neighbours (w354: two nearly equal kernels read -10 % and +12 %). `ab total      v1  18.350 ms/frame  -0.214 ms/frame [-0.272, -0.157]  -1.2 %  faster  (cycles 293, 283 programs)` = base, change and its 95 % interval, from the sums of a cycle over all listed programs; `ab of which   v1 2b1c3480 CS_FormulaOperation ...` under it = the three programs with the largest change in ms/frame, either way; `ab family` the same per shader file (base or change over 0.1 ms/frame, largest change first, either way; until w362 only the base counted, which hid w362's compute_graph_ops, 0.05 -> 1.07 ms; graphics pipelines go by `MS_X+PS_Y`); cycles whose arms ran interval counts over 3 % apart are left out. `ab total frame` is the time the graphics queue was busy (union of command buffers) over whole frames, so it also holds what the variant does to unlisted neighbours; a frame is what the title submitted between two presents, whenever it was recorded; the first frame after a change of arm is not counted, so it needs a block of 2 or more; cycles in which no listed program ran (boot, menu: 1,377 of w362's 1,772) are left out and a note says how many. Its columns in the run file are `frame <cycle> <arm> <ms, sum of the frames> <frames>`. Run files up to w362 charged a buffer to the frame it was recorded in, one or two presents after the call, so each arm holds some of the other's work: their `ab total frame` change is too small (w362: +0.62 instead of about +0.75) and about three times as noisy. Older ones have none and say so in a note. `--rereport` prints the total and family lines of old runs too; `report.json` has them in `ab.totals`. `ab            note:` lines name hashes that ran the base (not warmed / refused / compiling) or whose module the switch does not change: read them before the numbers. About 1 in 20 edge verdicts is chance; confirm a small one with a second run. Example: `scripts/gpu ./target/release/victory-soak --window --warm-auto --max-rss 20480 --for 120 --ab-variants 'VICTORY_GUARD_INLINE_LOOPS=1' --ab-hashes 5b5e531f,298a2e62 --out target/loop/abv -- ./target/release/victory run <title.exe> --execute` |
| `--ab-switches 'SIDE,SIDE'` `[--ab-switch-block 60] [--ab-switch-settle 5] [--ab-from S]` | **paired A/B of runtime switches inside one load**, side = `VAR=value[;...]` (0 or 1 unless said otherwise), only the switches audited for a live flip (`victory_core::ab::live::SWITCHES`: `VICTORY_CH_{SKIP_EMPTY,EXTRA_COUNT_FIRST,ROOTS_POOL,BOOK_LEAN,PARAMS_ONCE,NOTE_GROUP,END_MEMO}`, `BREADCRUMBS`, `TABLE_MIRROR` (only `=0`, over a run with `=issue` or `=issue-all`; the soak refuses other bases), `TAINT_DROP_FAST`, `STAMP_PREFETCH`, `STAMP_FRAME_KEEP`, `TABLE_FILL_AHEAD`, `PROMOTE_FRONT_KEEP`, `ROOT_RANGES_WIDE`, `CRIT_TSC`, `BIND_KEY_CACHE`, `BIND_FACTS`, `ROOM_CACHE`, `COVERED_FAST`, `PRECISE_DEEP`; since 2026-12-26, CPU-proved only: `ISSUE_AHEAD` (0 to 16; what was marked ahead is taken in its turn, nothing new is marked), `LOW_STAMP` (refused over a base where no table takes it: `HOST_RT=1`, `TITLE_ADDR_FAST=1`, the stamp memo off, view dumps), `SHADOW_NOTE_QUIET`, `INDIRECT_READ_EXACT`, `BIND_ONE_LOCK`, `BARRIER_KEEP_STATE`, `MERGE_HELD_BARRIER`, `DEPTH_COPY_LAYOUTS`, `SLICE_LINES` (biased against `=1`: a slice gains only from its second lap in a block, take blocks of 60 or more), `GPU_TIMESTAMPS` (`1` against `submit`, over a run with marks on; judge the `frame` row, GPU tables cover part of the run), `QUEUE_OVERLAP` (2 to 16, fewer banks than the run made)); others are refused by name before launch, `SHADOW_WINDOW_HOLD`, `SHADOW_EDGE_REWRITES` and `STENCIL_LAZY` because shadows, bans or descriptors of one arm live on in the other. A base under which a side would do nothing is refused too (`inrun_base.rs`). Base (the switches' own env) and sides alternate in blocks of presents in ABBA order. A recording thread takes the new values only when it resets a list (submit threads and the release worker at a submission, and the `vk-record` threads record under the arm the submission was planned in), so no list changes arm midway; the first `settle` presents of a block are not measured. Blocks before `--ab-from` (default: the first half of the measured time) are left out. A verdict needs 8 cycles; a cycle is block x arms x 2 presents (3 arms of 60 at 12 fps = 30 s), so size `--for` and `--ab-switch-block` for it. `ab            s1 frame  105.0 -> 108.2 ms/frame  +3.0 % [+1.9, +4.1]  slower  (pairs 20)`, then the same per `crit title/hooks/gpu wait/other` (needs `VICTORY_CRIT_PATH=1`) and per hook timer `t.<name>` >= 0.3 ms/frame. `--vs` adds `delta ab`, `--rereport` rebuilds the section from `ab-run-<n>.tsv`. Both `--ab-*` kinds can be given in one run; then the variant numbers include the switch arms equally (balanced order), the frame rows include the variants' effect in every arm. Example: `scripts/gpu env VICTORY_CRIT_PATH=1 ./target/release/victory-soak --window --warm-auto --max-rss 20480 --for 240 --ab-switch-block 20 --ab-switches 'VICTORY_BIND_FACTS=0,VICTORY_CH_PARAMS_ONCE=0' --out target/loop/abs -- ./target/release/victory run <title.exe> --execute` |
| `perf` section (always on; `report.txt` `perf ...` lines, `perf` in `report.json`) | fps p50 / 1% low from the window stats; over the run's **steady window (second half)**: frames and fps, GPU ms/frame (`gpu_ms` of each `GPU time by pipeline` window over the frames presented in it, `VICTORY_GPU_TIMESTAMPS=1`), **ms/frame and % of a core of each busy thread** (child `/proc/<pid>/task/*/stat` snapshots every 5 s, frames from the window stats file), and the top-40 pipelines (`VICTORY_GPU_TIME_TOP`, default 40) with ms/frame, ms/bind, binds/frame and names. `--vs` gains a `delta perf` line. Not a per-frame trace: GPU ms/frame is the sum of timestamped pipeline intervals, and a run with no `--window` has no frame count except the log's sparse `frame presented` lines (interpolated). |
| `perf scene` lines (`perf.scene` in `report.json`, `scene-<n>.tsv`; `victory-harness/src/scene.rs`) | **The run in 5 s windows of the scene, counted from the first world frame**, as ms/frame follows the cutscene (28 to 75 ms within one run). Header: `perf scene    20 windows of 5 s from the first world frame (frame-rate collapse): 17 clean, 2 void, 1 unchecked`; then per window ms/frame, GPU ms (graphics submissions, overlap counted once), critical path = CPU (title, hooks, other) + GPU wait (`VICTORY_CRIT_PATH=1`), and `VOID: <why>`. **Void is per window**: a 5 s host sample touching it had other programs over 20 % of the P cores (P-core busy time less that of the child's threads last seen on a P core; before 2026-12-26 its E-core threads were taken off too, so `others` read too low, here and in `perf host`: do not compare that figure across the change) or over 83 reclaim stalls a second (the limits of `scripts/load`). `unchecked` = no host sample there (the last seconds; every window of a run from before this). The first world frame is good to 2 s, so do not compare `+30 s` of two runs by eye: use `--vs`. No lines = no world was seen. CPU tests on synthetic runs only; not yet seen on a live run. |
| `delta scene` lines (`--vs PREV`, `--rereport DIR --vs PREV`) | **Two runs at the same moments**: `delta scene  : frame 35.1 -> 34.0 ms, median -3.1 % (quartiles -4.0 .. -2.2) \| GPU ... \| critical path CPU ...`, then how many windows matched, by what and what was left out (void in either run, no match), then every window. The clock is the title's own timeline: the `first bind` log lines of shaders both runs bound first in the world; the offset at a moment is the one most marks within 10 s (20 s) agree on, so a run that falls behind is followed and a stretch without agreement is `without a match`, not guessed. With under 8 shared marks the first world frame alone is used, and the line says so. Quartiles show the spread over windows of **these two runs**; two loads of one build differ too (w307 against w309: median +1.4 %, quartiles -3.4 .. +4.4, by a prototype of this matching), so a change inside that is no result. A run from before 2026-12-26 is read from its timeline and log (some seconds; no critical path, all unchecked). `unchecked` windows of a run that has host samples elsewhere are left out (`N without host samples`); a run with none at all is used whole and the line says `used unchecked`. |
| `score` lines (**first two lines of `report.txt`**, `score` in `report.json`; `scoreboard.rs`) | the FPS race: `score  1.07 fps steady, 300 fps is x282 to go \| CPU-bound (GPU busy 31%): stamp 615.7 ms/frame` and `score  frame 941.7 ms \| CPU guest-20 577.3 ms/frame (61% core) \| GPU 295.6 ms/frame \| top CPU stamp 615.7 \| top GPU 37.7 ms 3476ab18 smh_sim_1:CS_...`. **Bound:** GPU busy (`perf frame` GPU ms / wall ms) < 80 % = CPU-bound, culprit = the biggest `perf frame` stage timer that is not a wait (`slot_wait`, `timeline_wait`, `guest_wait`, `pipe_wait`, `fence_block`, `submit_lock` left out; `submit (own)` = submit less its children; an outer stage names its inner one when that is >= half of it: `bind_placed 845.5 ms/frame, stamp 745.9 of it`); >= 80 % = GPU-bound, culprit = the top `perf gpu` pipeline. CPU thread = the `submit` stage's top thread, else the busiest `guest-*`/`title-*`. Stage timers are summed over threads, so a bucket can exceed the frame. Built from report.json's `perf`, so `--vs` (`delta score  : fps 0.80 -> 1.07 (x1.34) \| to go x377 -> x282 \| ...`), `--history` and `--rereport` read any older report the same way. |
| `tax` section (`report.txt` `tax ...` after `perf gpu`, `tax` in `report.json`; `victory-soak --tax DIR [--top N] [--vs PREV]` offline) | **translation tax of the top 10 GPU pipelines**: `tax  #1  3476ab18 smh_sim_1:CS_X  native 1234 \| spirv 9876 (8.0x) \| loop calls 33 (33 DontInline) \| sass 96 regs 0 spill 42 KB \| 37.7 ms/frame`. `native` = console RDNA2 instructions of the container's program for that stage (`victory_shader::gfx10::decode`; the whole `shaders.rpf` is scanned once on all cores into `<cache>/shader-tax/console.tsv`, stamped with the archive's size+mtime, then instant); `spirv` = instructions inside function bodies of the module the run loaded (labels/merges/debug lines left out; graphics = stages summed); `loop calls` = `OpFunctionCall`s (guard `guarded_*`/`ptr_check_*`, resolve `resolve_*`) per iteration of the entry point's hottest loop (calls charged to the innermost loop holding them; the loop with most calls); `sass` = `shader stats` lines of the same log (`VICTORY_GPL=0 VICTORY_SHADER_STATS=1` runs only, else `?`). The SPIR-V folder comes from the log's `the SPIR-V cache of this translator build dir=...` line (runs since this tool); older logs take the newest plain `spirv-<build>-w<wave>/<xx>/<hash>.zst` written before the run ended. Computed after the run exits (zero run-time cost); `SOAK_TAX=0` leaves it out. `--tax DIR` writes `DIR/tax.txt` + `DIR/tax.json` (read by `--rereport` and `--vs`); `--vs` gains `delta tax    : spirv/native 8.00x -> 6.50x \| loop calls 120 -> 80 (shared pipelines) \| <hash> spirv a -> b loop c -> d`. |
| `sass-stats.tsv` / `victory shader-stats [--top-from <run dir>] [hash...]` (`apps/victory/src/shader_stats/`, `docs/status/sass-stats-2026-12-20.md`) | **The generated NVIDIA machine code of chosen pipelines, offline: a device, no title, no game load.** Reads each pipeline's translated SPIR-V from the translator cache (`<cache>/spirv-<build>-.../<xx>/<hash>.zst`, the folder the run's log names), builds it the way the run's `compute::make` does (same layout, create flags, robustness) with `CAPTURE_STATISTICS_KHR`, no pipeline cache and no stored binary, and reads every executable's `VK_KHR_pipeline_executable_properties` statistics. `--top-from DIR` takes the top `--top` (10) pipelines of `DIR/report.json` `perf.pipelines` and writes **`DIR/sass-stats.tsv`** (+ `.json`; rewritten after every pipeline, rows of earlier invocations stay): per executable the console RDNA2 instruction count (`<cache>/shader-tax/console.tsv`, else one pass over `shaders.rpf`), our SPIR-V instructions (the `tax` tool's count), `regs`, `binary_b`, `sass_insts`, stack/local/scratch/shared bytes, vgprs/sgprs and spills where the driver gives them, and a `status`. **NVIDIA reports no instruction count**: `sass_insts` is binary size / 16 (`sass_src=est`) unless `--dump DIR` captured a text internal representation to count (`text`); `--dump` also writes every representation (`<label>.<exe>.<n>.<name>`). `victory-soak --tax DIR` and a run's own `tax` section read `DIR/sass-stats.tsv`: the `sass` cell becomes `sass 2688 insts (0.4x native) 96 regs 0 spill 42 KB`. `--list` prints the selection with its console and SPIR-V costs and no device. **Hand-made modules:** `--spirv-dir D` with `D/<xx>/<hash>.spv` (any 16-digit hash starting `xx`) beside an empty `<hash>.zst` measures plain SPIR-V: ask what the driver makes of a pattern before building an emitter rule (2026-12-22: no spelling of the legacy multiply becomes one instruction, `docs/status/shadowmask-2026-12-22.md`). Guards: a compute SPIR-V over `--max-spirv-kib` (1024) is recorded as skipped, not compiled (a giant is minutes and tens of GB: run it deliberately, through `scripts/heavy`); `--cold` turns NVIDIA's disk cache off; `--graphics` builds mesh/pixel pairs through the runtime's own warm path (`hot_pipelines::build`, `VICTORY_GPL=0`, a private pipeline cache, formats from the run's `hot-pipelines.txt`): **untested on a device**. CPU-proved only: the tables, parsing, selection and tax join; the one device test (`shader_stats::measure::tests::a_trivial_compute_module_reports_statistics`) is `#[ignore]`d, run it through `scripts/gpu`. |
| `perf crit` lines, `victory-soak --critpath DIR [--frames N] [--window A:B[,C:D]]... [--threads]` (`VICTORY_CRIT_PATH=1`, `docs/status/critpath-2026-12-20.md`) | **what bounds the frame**: a per-thread event recorder (waits with their wakers, sleeps, our hook spans, fence polls, presents; off = one load) and an offline walk back from each present along the chain of waits, charging the frame to thread x category (title, hooks by family, GPU-wait split busy/idle, wake, sleep, wait?) with the top segments on the path. **Record hooks have their own rows** (2026-12-22): `perf crit     job hook list_record.<hook> ms (calls, us each)`, then one `job hook   list_record.<hook>.<name>` row a part (`set_pipeline.{books,key,state,alloc,delta,roots}`, `dispatch.{hooks,roots,hint}`, `(rest)` = in no part) or, under `other`, a method (`reset`, `vertex_buffers`, `index_buffer`, `root_constants`, `root_argument`, `render_targets`, `topology`). Calls are those on the path; a part's us is per hook call that had it. The headline keeps one `list_record.<hook>` term, so it compares with older runs; a recording without parts gives the hook rows only. Stage spans and lock waits inside a part are their own rows, not the part's. Since 2026-12-26 the small hooks have rows too: `list_record.{barrier,copy}`, `list_record.other.{dynamic_state,root_signature,heaps,close,labels}`, `descriptor.{create,copy}` and `table_fill` (the title's fill hook); older recordings count them as title code (about 2.5 of w380's 7.7 ms by its profile). `VICTORY_CRIT_PARTS=0` leaves them and the parts out. `VICTORY_CRIT_TSC=1` (2026-12-27, off, runtime, no warm, flippable, never loaded): the recorder reads a plain `rdtsc` tied to the clock once a millisecond, not the ordered vDSO clock (about eight reads a root table). A part may take a few tens of ns of its neighbour; `crit` rows do not compare with a run without it, judge `frame`. New parts: `OWN_FAMILIES` in `victory-core/src/critpath/event.rs` + `record_part`. CPU-proved only. **`--window 5:20,65:70`** (2026-12-26): one analysis over those spans, in seconds from the first world frame (the clock of `perf scene`), instead of the second half of the run; `--threads` prints it again by thread. Each window reads the file as a stream and holds only its own events and 2 s around them; **without `--window` the events of the whole run are held (some 8 GB for w367's 3.2 GB; before the stream it took 11.5 and ran the machine out of memory beside a load)**, so use windows, one job at a time, as `HEAVY_JOB_MAX=6G scripts/heavy nice -n 19 taskset -c 16-27 ...`. `table_stamp` has a row with calls and us too. |
| `mmap holders` lines (`perf crit     mmap holders`, `mmap-census-<suffix>.txt`; `VICTORY_MMAP_CENSUS=1`, `=raw` adds every sample, `=0` off; implied by `VICTORY_CRIT_PATH=1`; `docs/status/mmap-census-2026-12-20.md`) | **who holds the address-space lock (`mmap_lock`) while the title's threads sleep in `vm_mmap_pgoff` / `do_mprotect_pkey` / `process_vm_rw`.** A `mmap-census` thread (nice 19) is triggered by the recorder's kernel-wait sampler (`VICTORY_MMAP_CENSUS_DETECT=scan` scans `wchan` itself, every `_DETECT_MS` 10), then samples **every** thread every ~1 ms (`_SAMPLE_US`; `stat`, `wchan`, `syscall` = number, arguments, user pc) until 3 samples in a row see no waiter, and names the **holders**: threads running or in a non-lock wait inside a section of ours that takes the lock (thread-local op tags: `import.pin/prefault/alloc`, `prefault`, `tile.mprotect`, `tile.map`, `process_vm`, `xmem.*`, `virtual_alloc`) or inside `mmap`/`mprotect`/`madvise`/`process_vm_*`, or `D` in file I/O. `victory-soak --critpath DIR` / `report.txt` print the top holders by op kind and thread with the ms of lock-wait stalls their runs overlapped. Idle cost: 0 with the recorder (it pokes), 1.4 % of a core scanning 60 threads (release). CPU-proved only (live convoy test: the populate thread is named). |
| `history.tsv` / `--history [N]` / `--history-add DIR...` | every report with a steady fps appends one row (time, out dir, revision, verdict, fps, frame/CPU/GPU ms, busy, bound, culprit, top GPU pipeline, gbuffer/lit/final %, switches = the overrides banner without lock/cache/seed-data entries) to **`<main checkout>/target/loop/history.tsv`** (found through `git rev-parse --git-common-dir`, so every worktree writes the main checkout's file; `SOAK_HISTORY=<path>` elsewhere, `=0` none). `victory-soak --history [N]` (default 20) prints the last N oldest first, each `vs prev` against the previous run **with the same switches** (a `--capture` run is not compared with a plain one), `REGRESSED` below 85 % of it, and the best run with its `x to go`. `--history-add DIR...` backfills old runs from their `report.json`. |
| `placement` section (`report.txt` `placement ...`, `placement` in `report.json`; `victory-soak --placement DIR [--top N] [--dump FILE]` offline, writes `placement.txt/json`; `SOAK_PLACEMENT=0` off) | **Which views of the top GPU pipelines cross PCIe, and what that costs.** From the run's `--frame-dump` (`frame-dump.txt`, else the newest `at-*/`) `[VIEWS]` blocks (`VICTORY_DUMP_VIEWS=top[:N]` dumps the busiest N, default 40, of the last `GPU time by pipeline` window; needs `VICTORY_GPU_TIMESTAMPS=1`; combine with hashes: `top:20,CS_X`) joined to the console program's `UsedResource` list (whole archive decoded once, `<cache>/shader-tax/placement_used.tsv`): per pipeline `x<dispatches> \| host R/W MB \| vram R/W MB \| est lo..hi of ms \| W table1+0x20 6.0 MB ...` and `recoverable by placement lo .. hi ms/frame`. Model (a model, not a measurement): `0.325 ms per host MB` (g14 `fa264909`: 3.9 ms over 12 MB) as the estimate, `4.57 ms per written MB` (GatherCopy byte-scatter, 27.4 ms over 6 MB) as the pessimistic end, each pipeline capped at its own ms/frame (`SOAK_PCIE_MS_PER_MB`, `SOAK_PCIE_SCATTER_MS_PER_MB`). Bytes are stamped view lengths (an upper bound); slots the program does not name (heap-indexed) are not counted. **Runtime, no dump needed:** `placement.*` counters (`victory-gpu/src/placement.rs`; one census frame in 16, `VICTORY_PLACEMENT_EVERY=N`, `VICTORY_PLACEMENT_STATS=0` off): per dispatch (draws 1 in 8, weighted) the view bytes by access (`read`/`write`, a UAV is written) and placement (`tile`, `pool`, `host.<why>`; why = `tiles_off`, `mixed` (seam), `gpu_written`, `cooling`, `banned`, `pinned`, `excluded`, `no_run`, `not_promoted`) plus `placement.stamp.*` (stamps by answer, batched per thread); the report's `placement rt` lines divide by `placement.frames`. **Raw pointers of unknown size are counted as 16 MiB each** (`taint::RAW_SPAN`; 83 % of w250's sampled `cooling` view bytes): read the `host bytes of known size` line (`placement.unsized.*`), not the total, before starting placement work **`pool` cells of runs before 2026-12-27 prove nothing:** a view in the title's pool was counted as VRAM without a look (w411: 14.6 GB a frame of view bytes); now it is `tile` where a shadow or tile serves it, else `host.pool`. A census "frame" is not a present, and the average runs over the whole run (w433: `pool` 174 MB of writes a frame, while the filtered kernels' big views were shadows 3 s after the first world frame). What keeps a view in `host.pool`: `placement.pool.why.<read|write>.<shadow>.<tile>_bytes` and `placement.pool.range.<read|write>.<address>+<len>.<shadow>.<tile>_bytes` (top 12 each) in `counters-*.json` (`placement_pool.rs`; never loaded). Dumps say `shadow=true` too; in older ones a shadowed view reads as host. (`docs/status/vram-tiles-cooling-2026-12-24.md`). |
| `lit-world` line (`report.txt`, `lit_world` in `report.json`) | `lit-world: gbuffer 31% \| lit 12% \| post 4.1% (3/9) \| composite 0.0% \| final 0.2%` from `passes.md` (needs `VICTORY_PASS_TARGETS`: `--dump-passes`, `--frame-dump`, `--capture`, or `--ab-passes`), classes found by **shader-family names** (`PS_Deferred*`/`*_VS_Transform*`, `TL_PS_*`/`VS_TiledLighting`, `PS_Composite*`, post names, the largest target = final), falling back to "frame-sized sRGB / FP16 target with no shaders" for a capture without names; plus `first empty pass after content`. `--vs` gains a `delta lit` line. |
| picture checks (`passes.md` channel columns, `picture checks` in `report.txt`, `--rereport DIR`) | every `passes.md` row now ends `\| RGB % / A % \| max R/G/B/A \| mean R/G/B/A \| flags \|` (8-bit as in the PNG, alpha ignored for RGB %; flags `RED-ONLY` = R written and G, B exactly 0, `ALPHA-ONLY` = RGB 0 and alpha varies, `CONSTANT` = one non-black colour on a frame-sized target, `NAN`/`INF`). The lit cell of `lit-world` and of each `--dump-at` line carries the lit target's balance (`lit 7.0% RGB max 1/0/0 RED-ONLY`), so does `delta lit`. `picture checks` = first empty pass after content, first **degenerate** pass after content, every degenerate big target; `srv mapping` counts the log's `an SRV asks for a component mapping` lines (total = largest `n=`, top DXGI formats and swizzles like `RRR1`). `victory-soak --rereport <out> [--vs PREV]` reruns all of it on an old dir (no command; older dumps are read from their PNGs) and diffs `delta lit` against that dir's own `report.json`. |
| `footprint` section (`report.txt`, `footprint` in `report.json`) | host PSS by owner at the latest `smaps.t<N>` sample of the child's counters (only `<class>.<backing>` totals for `wc`/`uc`/`cached`/`other` — detail breakdowns `other_anon_vma.*`, `anon_sig.*`, `anon_top.*` are excluded so they are not double-counted into `glibc main heap + other`: title memfd, title anon, other anon, glibc arenas when split, mimalloc, files, heap) against the 13.5 GiB Series X budget, and VRAM (`footprint.vram.*` ledger: textures duplicated in host memfd, GPU-written images, other; the driver's usage figure) against 6 GiB. **`VRAM by allocation at N s`** (2026-12-26, not yet seen on a live run): every live `vkAllocateMemory` by the source file that made it (`victory_vulkan::vram_ledger`, counters `[smaps.t<N>.]vram_alloc.<owner>.{bytes,n}`; `vk_host.*` = driver allocations in host RAM, `vk_import.*` = imported pages, never to be added), and what the driver's figure holds beyond them. New code allocates with `Ledger::{allocate,import,free}_counted`; a test refuses a plain `allocate_memory` outside the gates. `smaps::attribute` also logs the six largest file mappings by PSS (`smaps: top file VMAs`) alongside `smaps: top other.anon VMAs` in the same pass. |
| `warm` slowest-10 (`report.txt` `warm slow #N ... ms name`, `warm.slowest` in `report.json`) | `victory translate --warm-pipelines` now prints `pipelines     slow <ms> ms <compute:HASH / stage:HASH+...>` for its 10 slowest compiles (`Report::slowest`, `warm_build.rs`); the soak parses them, names them from the shader-names table and prints them under the `warm  N built, M already cached, K refused, T s` line. **`--ab-live` shares warms**: `victory translate --key-vars` (static; the translation-key lists of `fast_cache`/`emitter`) plus GPL/wave/BVH switches say which env vars a warm depends on; sides with the same keyed env are warmed once (`warm shared with side N`), a side differing only in runtime switches (`VICTORY_PTR_CHECK`-free, e.g. pacing/probe switches) builds nothing. Sides with different keyed env cannot share one translate process (one env per process): each distinct set is one warm, with its own built index. |
| `--lit-threshold PCT` and "first lit" (`perf lit` line, `perf.first_lit_s`) | seconds from child start to the first `passes.md` (`<out>/passes.md` or `capture/passes.md`, polled once a second) whose lit HDR target is >= PCT % non-zero (default 1). Needs pass dumps (`--dump-passes`, `--frame-dump`, `--capture auto`); resolution = the dump cadence. `perf lit  no pass dump ...` = polled, never lit; no line = no dumps. `--vs` shows `first lit s a -> b`. |
| `--capture settled`, `--dump-at settled`, `pending at capture` | **settled frame** (child-side, `victory-gpu/src/settled.rs`): `--capture settled` (`VICTORY_CAPTURE_SETTLED=1`) takes the first lit-world frame (the `auto` test) after every compile lane has been empty, no bind has waited on a worker, null binds are <= `VICTORY_SETTLED_MAX_NULL` (10) per 10 s and the frame size (draws+dispatches) is within 10 % of the previous one, all for `VICTORY_SETTLED_HOLD_S` (2) s. `--dump-at settled` (`VICTORY_DUMP_AT=settled`, implies `VICTORY_PASS_TARGETS=1`, ends the run on the dump) writes `passes.md` and the pass PNGs on that frame instead. Every capture (any latch) and settled dump logs `pending at capture|dump: frame=N queued=Q pending_binds=P null_binds=B`; `report.txt` prints `pending at capture  frame N: Q queued, ... -> picture complete / PICTURE INCOMPLETE` (with the blocker's `pipe:0x0` dispatch count when `--frame-dump` ran; `pending_at` in `report.json`). CPU-proved only (unit tests); a settled frame may never come on a run that keeps compiling: `--max-wall` bounds it. |
| `--dump-at 75,105` (seconds) | **pass targets at fixed times of one load** (`VICTORY_DUMP_AT=t:75,105`, implies `VICTORY_PASS_TARGETS=1`): at the first present past each time (counted from the first present) the pass targets and `passes.md` go to `<out>/at-<s>/`, and the run goes on (no `--stop-on` needed). `report.txt` gets one `lit-world     at-<s>: ...` line per dump. Use it instead of `--capture` when the question is "what do the passes hold at 75 s vs 105 s" (a capture latches early green frames and costs 2-3x frame time). Combine with `VICTORY_FRAGMENT_TEST=1,0,0,1 VICTORY_FRAGMENT_TEST_ONLY=<hash,...>` (scoped: only the named programs bypass the cache) to see where a shader family covers pixels live. |
| `VICTORY_FRAME_CLOCK=<ms>` (env, 2026-12-26, **off**, runtime, no warm, CPU-proved only, never loaded) | **the same shot at the same time in every run**: from the first world frame on (the first present whose frame recorded >= 200 draws) the title's clocks (QPC, `GetTickCount64`, dates, `Sleep`, wait timeouts, timers, the sound's 10 ms periods) move by exactly `<ms>` a present, whatever a frame costs; use `33.333`. Between presents a query moves the clock by 1 ns (50 ns for a spinner), never past the next present; after 1 s without a present it runs on at a quarter of real time (a *stall*). Sound is discarded in title time (no device). Not locked: boot, GameInput timestamps, disk, streaming, compiles, so textures may still differ. Which clock a cutscene follows is not known; simulation and sound both follow this one. `report.txt` `scene clock` lines (`scene_clock` in `report.json`): first world frame, title seconds after it, real seconds, stalls (**must be 0** to compare times with another run). **Runs before 2026-12-27 (w400, w401, w403) show the cutscene at 0.36 of its speed:** three or four sound periods were asked for in a row, the title answered 64 % of them with silence, and its cutscene follows the sound it really rendered (sky title shots of 4.0 / 7.4 / 4.1 s took 11 / 21 / 11 s; they are the title's own, not a wait for streaming). Now periods are `VICTORY_FRAME_CLOCK_SOUND_MS` of real time apart (default 10; `0` = old) and a present waits for them (CPU-proved only), **so a locked run is at most 30 fps at 33.333: take GPU ms, not fps, from it.** `scene clock ... % of the title's sound was silent` must be under 30. Compare frame times at the same title second. Not with `VICTORY_FRAME_STEP`, which locks from the boot on and returns from `Sleep` at once. `victory-core/src/world_clock.rs` |
| `--dump-at w:0.4,0.8,4.2` (`VICTORY_DUMP_AT=w:..`) | pass targets at these seconds **after the first world frame** (title time with `VICTORY_FRAME_CLOCK`, else real time), into `<out>/at-w0.4/`. With the clock locked a present waits up to 10 s for the dump before it, with the clock held, so a slow dump moves no later one. A Bink movie frame is still passed over (`VICTORY_DUMP_AT_MOVIE_CAP_S`) |
| `--shots <from>:<to>:<step>` (`VICTORY_SHOTS`, 2026-12-26, off, never loaded) | only the shown picture, half size, at each step of the same time: `<out>/shots/w0012.400.png` and `shots/index.txt` (`time file frame`), no pass dump. One load = a contact sheet of the scene. Read back and written by a thread of its own; a 4K picture still costs a copy, so no speed claims. Example: `scripts/load w400-shots VICTORY_FRAME_CLOCK=33.333 -- --dump-at w:0.4,0.8,4.2 --shots 0:60:0.5` |
| `--max-vram MiB` | **VRAM ceiling for the running child** (the older `--vram` is only the launch-time admission check of `vram.rs`: it refuses to start on a full card and never looks again). Every 2 s `nvidia-smi` gives the whole card's `memory.used` (desktop and VRChat included) and the child's own `used_memory` (`--query-compute-apps`; not listed for some Vulkan processes, then only the card is judged); the run is stopped gracefully when either passes the ceiling, `stopped: past its VRAM ceiling` (like `--max-rss`). Peaks of both are the `footprint     VRAM peak (--max-vram)` line and `vram_peak_card_mib`/`vram_peak_own_mib` in the footprint json. Every call goes through the guarded `gpu_strikes::nvidia_smi` (10 s deadline); the watch stops querying for good once the card is in trouble (a kernel Xid line in the run's window, a card-level line in the child's own log by the same matcher `--ab-live` uses, a GPU timeline wait in the child, or an `nvidia-smi` that stops answering). Off unless given (no extra nvidia-smi spawns). |
| `--profile-threads <glob,...>` `[--profile-hz 199]` | **where a named thread spends its time, with host call stacks and no perf**: in the second half of `--for` a sampler of the soak seizes each matching thread (`comm` glob, e.g. `title-main,guest-20`) `--profile-hz` times a second (`PTRACE_SEIZE`+`INTERRUPT`, no SIGSTOP so its syscalls are not interrupted; stops it ~90 us, reads `rip` and the stack's return-address candidates as the stall report does, detaches). Stacks are folded (`a;b;c N`, outermost first) into `<out>/profile-<thread>.folded` and a `profile` section in `report.txt`/`report.json` gives the top-30 self and inclusive % per thread, symbolised by addr2line (`ptrace_frames`: host PIE and shared libraries by their load base; title frames as `game_scarlett_master.exe+0xRVA` from the log's `image mapped` lines + PE `SizeOfImage`, `guest_images.rs`); the child's maps are saved as `<out>/profile-maps.txt`; threads sharing a name are split as `name-<tid>` (before this, pl1's frames were all raw: the last refresh read the exited child's empty maps; and its two `title-main` threads were merged at exactly 50 %). **Overhead is measured and printed** (`profile  ... stopped N ms = P% overhead per thread, 0% elsewhere`): ~0.9 % of the sampled thread at 99 Hz, ~1.7 % at 199 (default), ~4.4 % at 499; other threads are not touched. Frames are scan-derived (like stall stacks), so a stale return address can show up; use `perf` is not an option here (paranoid 2, no call graphs). CPU-proved only (a live sample of a `sleep` child, folding/table tests). |
| `--idle-probe 5,15,30` | at the `--for` midpoint writes `1` to `/proc/<child>/clear_refs` (referenced bits only; **never 4**, which clears soft-dirty bits that devmem may use), then at +N s sums `Anonymous - Referenced` of `smaps` per class (title VirtualAlloc anon, mimalloc, glibc arenas/`[heap]` by a 64 MiB-alignment heuristic; memfd/imported ranges and files excluded) into `footprint     idle after N s ...` lines and `footprint.idle` in `report.json`. Clearing accessed bits makes the kernel's page aging see everything as cold once; harmless when not swapping. |
| `--golden <ref.png>` | compares captured `shown.png` against `<ref.png>`, reports `golden diff` pixel delta + bbox in `report.txt`/`report.json`, and writes `golden-diff.png` |
| `VICTORY_PASS_TARGETS=1` / `passes.md` | dumps offscreen render-pass targets on frame captures and writes `<out>/passes.md` with per-target `non-zero %`, `NaN`/`Inf`/`neg` pixel counts, and min/max channel + luma stats (`VICTORY_SCREENSHOT_KEEP=1` keeps `frame-*.png`) |
| `VICTORY_SKIP_SHADERS=<hash,...>` / `VICTORY_STOP_AFTER_PASS=<N>` | zero-rebuild draw/dispatch isolator: skips draws/dispatches matching bound shader hashes or occurring after pass `#N` |
| `VICTORY_DUMP_BUFFER=<0xADDR:count[:f32\|u32],...>` | inspects guest buffer words during `--frame-dump` |

- **Progression & triage telemetry:**
  - **`report.txt` / `report.json` Top-10 GPU triage (`triage`):** summarizes the 10 slowest shaders (with `VICTORY_GPU_TIMESTAMPS=1`) plus null/uncompiled pipelines.
  - **`indirect_stats`:** logs `execute_indirect` total vs non-zero call counts every 10 s and in `counters-*.json` (`VICTORY_INDIRECT_STATS=0` disables).
  - **100%-coverage RDNA2-vs-SPIR-V differential fuzzer:** `crates/victory-spirv-emit/src/emitter/tests_diff*.rs` fuzzes scalar, vector, bitfield, 16-bit/packed, double, compare, SDWA, and DPP/cross-lane instructions against `victory-isa-ref` / ISA semantics (`scripts/shell cargo nextest run -p victory-spirv -p victory-spirv-emit -p victory-isa-ref`).

- **Stalls** are classified `DEADLOCK (0% CPU)` / `SPIN-LOOP` / `BUSY` from a
  150 ms CPU/disk sample; thread stacks (`.pdata`-resolved, host frames via
  `addr2line`, deduplicated) and `/proc` wait channels are dumped on `SIGUSR2`.
- `VICTORY_TRACE_QUIET_YIELD=1` (2026-12-27, **off**, runtime, no warm, never loaded): `Sleep(0)` and `SwitchToThread` stay out of the call ring (no shared ring index, no return
  trampoline; the export, spin recorder, park and crit spans run as before), so `calls-*.txt` holds other calls than the title's value wait. Bench, ns a yield: 1 thread 31 -> 12, 6 threads 242 -> 25.
- **Call trace** (`VICTORY_TRACE_CALLS`, on by default; `=0` when
  benchmarking): ring of the last 4096 HLE calls with return values and
  string args, flushed to `<out>/calls-*.txt` on crash/exit/stall.
  `VICTORY_HLE_TRACE` is slow and changes timing — targeted use only.
- **GPU side:** on a failed submission `victory-gpu` logs "the commands in
  flight when the card went away" with handles — that names the faulting
  command when no validation layer does.
- `report.txt` starts with an **`overrides`** banner (every `VICTORY_*` probe,
  `VK_*` layer, non-default flag, or `none (plain run)`), collapses `last output`
  by shape (numbers dropped, last 40 distinct, `(xN)`; the whole log is
  `run-*.log`), quotes a `kernel Xid` only from the run's own time window
  (`none during the run` otherwise), and ends with **`message classes`** — WARN/ERROR lines collapsed
  to shapes. Scan that before reading the tail.
- **`BLIND`** verdict = the device was lost; it outranks the stop reason.
- `--parallel N` reserves `--vram`/`--ram` budget per run in flight and warns
  up front if they can't fit — check that warning before chasing a parallel-only
  freeze.

### Capture once, replay A/Bs (`victory replay`)

A hypothesis about one frame should not cost a game load. Capture the frame once, then replay it in seconds.

```sh
scripts/gpu ./target/debug/victory-soak --capture auto --for 60 --max-rss 16384 --out target/loop/cap1 -- ./target/debug/victory run <title.exe> --execute
./target/debug/victory replay target/loop/cap1/capture/frame-<n>.vcap --inspect          # no device; "replayable: yes"
scripts/gpu ./target/debug/victory replay <vcap> --out target/loop/rp1                    # one replay, pass targets as PNG
scripts/gpu ./target/debug/victory replay <vcap> --ab VICTORY_SPIRV_OVERRIDE=<dir> --out target/loop/ab1
```

- `--ab SIDE,SIDE`: each side runs in a fresh process, one after another, then per pass target the non-zero %, changed pixels, `picture-diff.png` (magenta = moved) and `ab.txt` land in `--out`. A side is `VAR=value` entries joined with `;`; sides split on a comma followed by `NAME=` (so `VICTORY_FRAGMENT_TEST=1,0,0,1` is one value); one side = against the plain replay; `--override` applies to every side. A side that fails stops the A/B (no rerun of a faulted run).
- Shader switches: `VICTORY_SPIRV_OVERRIDE=<dir>` (`<stage>-<hash>.spv`, from `VICTORY_SPIRV_DUMP`) now applies to whole pipelines, GPL parts and compute alike, and to replays; the replay prints `shaders: N overridden` and warns when the variable is set and matched nothing. Emitter probes (`VICTORY_FRAGMENT_TEST`, `VICTORY_VERTEX_TEST`) act at translation time, which a capture has already passed: add `--retranslate <shaders.rpf>` (stages `--retranslate-stages`, default `pixel,compute`). Stream-level switches (`VICTORY_CLEAR_TEST`, ...) just work.
- Replay refuses loudly: an incomplete capture (`--allow-incomplete` to force), an import that does not start its buffer or cuts a range short, overlapping captured device ranges, an image layout with no handoff rule, unmapped descriptor slots (warning). Unverified on a device until the first run: layout handoff after upload, relocation on real memory.

### Pictures: a report counts frames, it can't show one

A wrong-colour clear and a wrong-stride vertex buffer both present frames.
Whenever the question is visual, capture:

- `--screenshot <N>|all|first-drawn|last` (`last` keeps `current.png` updated
  ~1/s so a stall-killed run still has its final frame); `--screenshot-dir`.
- The harness reports `picture` (64x64 colour sample) and `picture stats`
  (full scan: non-bg pixel count + bbox) in `report.txt`/`report.json` — you
  don't need to open the PNG to know if it's blank.
  Those numbers can stay the same while text appears (non-bg 7,928,230
  before and after the glyph fix): compare pictures with `--diff`, not stats.
- **Look at `shown.png`, not `current.png`**: the capture keeps the title's
  alpha (the legal screen's background is `#00000000`, a transparent sheet in
  a viewer); `shown.png` beside it is the frame as a display shows it, half size.
- `--frame-dump` (`VICTORY_FRAME_DUMP`): every pass/draw/dispatch of the
  presented frame to `<out>/frame-dump.txt`, `[PRESENTED]` table in
  `report.txt`, `.spv` of the pipelines that touched it in `<out>/frame-shaders/`.
- `--bisect-blank`: **first thing to reach for on a flat/blank frame.** Ladder
  `baseline` → `VICTORY_CLEAR_TEST=1,0,0,1` → `VICTORY_FRAGMENT_TEST=1,0,0,1` →
  `VICTORY_VERTEX_TEST=colour`, names the stage that broke. Red from the clear
  test proves pass, transitions, copy and readback; black means readback reads
  the wrong attachment.
- **Gates** (non-zero exit on failure): `--assert-picture drawn|not-blank`
  (use on any change claiming to fix the picture), `--fail-on-vuid` (real
  `Validation Error` lines only), `--min-frames N` (fewer → `INCONCLUSIVE`).
- The capture is part of the measurement: don't compare a `--screenshot` run
  with a no-capture run and call the difference a fix.
- Say what the image showed in the commit that fixes it.

## Diagnosing faults

**Read the freeze before the fault.** A guest crash (`0xc0000005` in
`game_scarlett_master.exe`) is often the title's watchdog aborting on a GPU
timeline value that never arrived. Check first:

```sh
rg "still waiting for a timeline value" target/loop/<out>/run-*.log
journalctl -k | rg "NVRM: Xid"   # 109 = ctx switch timeout, 13/31 = MMU fault
```

`--repeat` prints this correlation (`timeline waits Nx, worst T ms`). No
timeline waits → genuine crash. With them → queue freeze; the fix is in
`victory-gpu/src/record.rs` / `record/shared.rs`, not guest code.

**When no layer names a GPU fault** (`BLIND`, device lost, no VUID), bisect
with a zero-rebuild switch rather than reading code: `VICTORY_BARRIER_TEST=skip`,
`VICTORY_HEAP_SYNC=0`, `VICTORY_SCISSOR_TEST=full`, `VICTORY_DEPTH_TEST=off`,
`VICTORY_SKIP_PIPELINES=<hash>`.

**Runs that load the game need `--max-rss 16384`.** Past the key art the
title's RSS is ~9 GB at 38 s (`target/loop/past-freeze2`); the soak's default
8 GiB ceiling stops it at ~20 s as `STOPPED (past its RSS ceiling)`
(`past-freeze`), which is not a crash.

**Every baseline below needs an empty data dir.** The title writes a profile
save (`<data>/<title>/saves/...`: `Player~`, `SettingsProfileSettings~`) when
its first-run flow completes; with it present the next boot skips the flow and
the default pad walks into the post-setup wipe (white-to-purple panels, dark
bars, 0.7-4.8M non-bg px) instead of LEGAL NOTICES (7.94M). Measured at
`6960b6f3`, 60 s (`target/loop/reg-*`): shared `~/.cache/victory/data` with saves
= wipe frames; the same copy with `saves/` deleted = legal, 7,941,973 px;
fresh `VICTORY_DATA_DIR` x2 = legal, 7,941,973 px both; with only
`settings.xml` seeded = legal (or Brightness when lagging). The soak prints a
`data dir ... holds saves` line when it sees this. Use
`VICTORY_DATA_DIR=<empty dir outside the repo>` (one per parallel run).

Already measured on this tree — don't repeat these:

| experiment | result |
|---|---|
| `--screenshot last --frame-dump --fail-on-vuid` (HEAD) | 532 frames/20 s, 0 VUIDs, 0 lost devices; 4K loading UI (`#2c2020ff` bg, bottom-right prompt, `(Y)` icon, spinner; 20,243 non-bg px, bbox (2461,2044)..(3761,2104)) |
| `VICTORY_DEPTH_TEST=off` | unchanged — depth rejection isn't why bottom-right glyphs fill black |
| legal screen, `VICTORY_DEPTH_TEST=off` (before `3c55039`) | COPYRIGHT body appears -> Scaleform stencil mask; fixed by the title's depth/stencil state (`victory_vulkan::depth_stencil`) |
| legal screen, mapped glyph cache (before `3f4b83d`) | menu glyphs missing; fixed by in-place row refresh (`target::refresh_mapped`, `VICTORY_GLYPH_REFRESH=0` turns it off) |
| `--repeat 6 --parallel 3 --screenshot last` (`b0c0a99`) | COPYRIGHT body draws in 5 of 6 runs (7,930,433 vs 7,928,230 non-bg px): a flake, fixed by per-list draw state (`89bbd8c`): 6 of 6 runs pixel-identical, body drawn, 0 black frames (`target/loop/verify-state`) |
| `--bisect-hidden default` (`e8b48b7`) | INCONCLUSIVE: baseline was a body-less run, the second baseline moved the same 66,083 px |
| legal screen background (before `d100681`) | black, alpha 0..0.11: D3D12 *stream* pipelines (overlay `c68fe7ddd58938cd`) drew opaque, their blend/depth subobjects unread; now a magenta-to-plum gradient |
| `VICTORY_SKIP_PIPELINES` (before `e30131a`) | did not skip on Linux: topology/stride/queue re-binds restored the pipeline. Results with it from before that commit are void |
| copyright body letters: who draws what | visible letters = vector meshes, pixel `971d2a2e56a8536e` (`VICTORY_FRAGMENT_TEST_ONLY` paints them); missing letters = exactly the glyphs in the 2048x2048 A8 cache, drawn through rect lists in pass #3 |
| copyright body letters: ruled out | cache image stale (full re-upload every frame), depth/stencil (`DEPTH_TEST=off`), A8 sampled black (views forced to `(1,1,1,a)`), placed views aliasing the cache, SRV component mappings, rect-list right-angle corner chosen by geometry (2 of 3 runs went black; reverted) |
| copyright body letters: cause (`a6da596`) | a pass re-inserted the list's *final* bind; the cached-glyph draws (pixel `e075e00d08c6acfb`, stride 20) ran under the composite's pipeline and drew nothing. Fixed by a snapshot at each pass open. `VICTORY_SKIP_DRAW=774,870,dN` drops draws by index/vertex count |
| draw state edges (`target/loop/corr-rep-{base,fix}`, `--repeat 3 --parallel 2 --for 30`) | The ~1-per-frame "lists submitted without a pipeline ran with the previous list's" were **empty lists** (stream `counts={}`), so inheriting changed nothing; a pass opening with no recorded bind never happened on the legal screen either. Now a list without its own bind is not given another's, and a pass that opened with none starts with none (D3D12: a fresh list has no pipeline); draws there are refused at recording (`command::issued` asked vs issued) and counted by `pipeline::inject::edges` (WARN "a list drew without ever setting a pipeline", "a pass opened with no pipeline set"). Legal screen: 18-19 warnings per run -> 0, same two frames (`eaa0..`, `6cec..` sha; 7,941,973 / 7,930,453 non-bg) in base and fix, 0 VUIDs. The two frames differ only in *when* `--screenshot last` took them. |
| post-setup wipe on a data dir with saves (`target/loop/corr-wipe-{16,20,25,fd,dt,nm}`, a copy of `~/.cache/victory/data` per run) | **Not only the title's dither: solid black rectangular holes, in the same places in every wipe frame.** Frames at 16/19/20 s (`--screenshot last`): a white-to-purple gradient (stride-12 meshes, pixel `6403c419fd4a4a1b`, vertices at +-32750 scaled by root constants, plus `8a75610ffc5f603f`) on the left, dark bars top and bottom, and axis-aligned **black** blocks with stepped edges (x ~957..1520, y ~80..980, a step at x~857,y~455 in half-size coordinates) that nothing paints (the pass clears to black). The speckled white/black dots at the gradient's lower edge and in one right-hand tile are the title's stipple (dots, not blocks). `VICTORY_DEPTH_TEST=off`: same holes, so not depth/stencil. `--no-skip-movie` at 20 s: a different dark frame (8.0M px, R/G<=16): movie skipping changes the timeline, but the holes are not proven to be the Bink surface. 25 s and 40 s: flat grey `#cacacd` with dark corner tabs (the wipe's end). Each capture is a different moment, so `--bisect-hidden` and per-pixel `FRAGMENT_TEST_ONLY` are inconclusive (the targeted pixel was not in the captured frame). Next: `--screenshot all` over 14-22 s, find a frame with the holes, `--frame-dump` it, and check whether a draw covering a hole exists and is dropped (`VICTORY_SKIP_DRAW`, asked vs issued) or is never recorded. |
| CONTROL SCHEME (Settings) left-list letters missing ("On Foot" -> "O F t", "Aiming Preferences" -> "A.ni g a er e ces") | **FIXED by `c8f8b311` (`v_lshl_add_u32` was `(b+c)<<a`, now `(a<<b)+c`): `target/loop/walk-s1/shown.png` shows On Foot, Aiming, Melee, Land / Water Vehicles, Aircraft, Bicycle complete (reached with `scripts/walk`, below). The rest of this row is the history of the hunt.** Was: cause not found; four wrong leads ruled out, and the earlier reading of the red squares was backwards. Reach it with `VICTORY_DATA_DIR=<dir outside the repo>` (a fresh first-run flow; a settings.xml left in the shared data dir by any run skips first-run, and every walk lands on the loading art instead) and `VICTORY_PAD=2.8:A,4:A,5.2:A,6.4:A,7.6:A,8.8:A,10.5:MENU,11.5:MENU,...16.5:MENU` (MENU on FINISH SETUP opens Settings): 7,533,706 non-bg px = the screen; measured reach 2 of 4, 3 of 6, 4 of 6, 4 of 6 (`--parallel 2`, timing-lucky; `--frame-dump` lowers it, it perturbs timing). **Pixel `93a1e79e6f5cca38` (vertex `71750ccacfb46dd9`, `draw_indexed(144)`, 24 quads) draws the letters that ARE visible** (a e r e c e s n): `VICTORY_FRAGMENT_TEST_ONLY=93a1...` paints red on them, not on the missing ones. Missing = glyphs no draw of the frame paints. Sources seen: pixel `971d2a2e56a8536e` vector meshes (O F t, A, g, M I, L d / W t V h i l, the title text), `93a1` stride 24 and `e075` stride 20 (cached glyphs, A8 cache slot 9), `366306aac11fe21f` is the red highlight border. Everything on the `93a1` path is correct: `VICTORY_SPIRV_OVERRIDE` with output `(s.x, s.w, s.y, 1)` shows the glyph shapes (sample = ink), `(s.w, mask, colour.a)` shows cyan quads with white letters (all three factors 1), uv (`loc0.zw` = vertex `loc1`) varies per quad as `(u,v)` boxes in cache row 0 and the cache memory holds ink at every box (`ink=` per quad, `target/loop/c13`). Index byte (`loc3.x`) = string 0..5 (the CB entry), correct; `retype_as_uint` changes nothing (loc3 never reached 0x3f800000-style garbage on this draw: UINT into a float input converts 5 -> 5.0 only if the driver converts; the picture is identical at 7,533,706 / 7,533,707) and its first version (u32 type declared after the variable) crashed the NVIDIA compiler. Also ruled out: ramp (slot 11 is a 2x2 mask `(1,1,1,1) (6500,0,6500,0)`, sampled at 1), vertex colour alpha, `GLYPH_EVERY` per-frame refresh (7,533,706), forced texture index 9. Next: find the draw/vertices that should paint the missing glyphs (count glyph quads per string vs letters; the string split `971d`/`93a1`/`e075` per row; does the title skip the cached glyph because its CPU lookup of the cache cell failed?). `VICTORY_SPIRV_OVERRIDE=<dir>` (hand-edited `<stage>-<hash>.spv`), `VICTORY_TEXTURE_DUMP=a8|ramp:<dir>`, `VICTORY_SPIRV_DUMP` (+ `*-uint.spv`) are the tools. |
| legal screen: Next never takes focus (`1c35c71`) | **superseded, see the next-but-one row; the tracker chain below is real but is not what held Next.** not input: d-pad, UP-wrap, RIGHT, X/Y, RS scrolling, `VICTORY_XUSER_EVENT=0@12000` all leave it. Chain: slot tracker `0xe79510(slot)` runs for slot 0 once at +1.5 s, finds our XUID but `0x1b13310` → `0x3df430` → `0x4ec4db0([g+8] != -1)` is false, where `g = *0x1498448a8` (getter `0x5250e70`, only reader) is still all -1 (`000000ffffffffff, ffffffffffffffff`). So it posts state 0 (`0x654d458` event → handler `0x2206150`), never state 2 (site `0xe7988c`), and is never re-run |
| legal screen Next: the real cause (`target/loop/next-*`, HEAD `b9e2d67b`) | **Not the network and not the slot tracker. Next is time-locked by a read countdown, and the default pad stops at 14.8 s, before it can be used.** The first-run flow is Navigation -> Subtitles -> Brightness -> FINISH SETUP? (~11 s) -> LEGAL NOTICES (~12-13 s); FINISH SETUP? is *before* legal, so the 1-of-3 runs that showed it at 60 s were runs that lagged, not runs that passed. Measured: default pad `--for 60 --repeat 4 --parallel 2` = 0 of 4 pass (all four pixel-identical, Copyright focused, Next enabled but unfocused; and 0 of 4 on the earlier binary). Pressing DOWN on the page list moves to the other page and a **~7 s countdown starts** (lock icon on the other page, Next greyed, a spinner with `3`..`1` bottom right) that **ignores all input**; DOWN does not leave the list during it (3 DOWNs 1.2 s apart = one step), and the next DOWN after it ends focuses Next, A passes. RIGHT, UP, X/Y, START, LB/RB, LT/RT, sticks, a 2.5 s A hold change nothing. Pass = DOWN, wait ~8 s, DOWN, A. Tracker probes (`--break 0xe79510,0xe7988c,0x2206150,0x41e66ac,0x1dec210 --watch-write *+0x98448a8+8:8:5,+0x9a43970:4:10`, `next-probe`, `next-slot`): net state 0->1->2 at +0.9..1.0 s (`0x1dec210`), socket stored at +1.0 s (`0x41e66ac`), tracker `0xe79510` runs for slots 0-3 before, between and after (slot 0 with the XUID at +1.3 s, rAX=rSI=1) and **does reach `0xe7988c`** (state 2) in 2 of 2 runs, handler `0x2206150` runs; the pad-slot global `0x146c31b50` goes -1 -> 0 from that handler chain (`+0x2206320`) at +1.5 s. So the earlier network/XUID chain is fixed and was never the blocker. **`VICTORY_PAD=legal`** (`LEGAL_PAD`: DEFAULT_PAD, then 16 DOWN, 17.2 DOWN, 26 DOWN, 27.4 A, then Terms & Policies: 32 A, 33.2 DOWN, 34.4 A, 35.6 DOWN, 36.8 A, 38 A): `--for 80 --repeat 4 --parallel 2` = 4 of 4 reach the loading key art (`next-legal3`); legal-only variants 7 of 7 reached Terms & Policies. Next screen: ROCKSTAR GAMES LEGAL TERMS & POLICIES (Privacy + Terms of Service checkboxes, Confirm greyed until both are ticked) -> loading key art slideshow. After the walk (`next-legal4`, rebuilt binary on `87203f39`: 4 of 4 again) the title sits on the loading key-art slideshow; a single `legal` run to 240 s (`next-long`) is still on it, no stall, no VUID, no queue freeze, only the null-pipeline-bind WARN class, ~8 `CreateTicketXbl3` token requests (all answered `FAILED_TO_GET_TOKEN`). Untested hypothesis for what it waits on: the Rockstar ROS sign-in behind those tickets. Retry DOWN/A pairs in the pad script were tried and dropped (they untick Terms boxes). The title also writes `settings:\settings.xml` (a RAGE device name, not a drive): unmapped it created a file literally named `settings:\settings.xml` and a dir `settings:` in the cwd; `volumes::settings_root` now maps it to `<title data>/settings/` (unit-tested; the live write did not recur in 7 later runs, so the trigger is unknown). |
| legal screen Next: cause (`--watch-write`, `target/loop/ww-record2`, `net3`) | `g` is **not** a player record: it is the network transport's UDP endpoint (`obj+0x78`, obj `[0x147134920]`), `[g+8]` its SOCKET, -1 = `INVALID_SOCKET`. Writer `+0x41e66ac` in socket opener `0x41e6680`, reached only when net state `[0x149a43970]` goes 1→2 (setter `0x1dec210`, from `0x5bf0410`/`0x266ea0`), both gated by `0xf9d80`: XNetworking connectivity hint level must be 3 or 4. We answered level 1; **default is now level 3** (`VICTORY_NET_LEVEL=1` = offline). The first level-3 runs faulted at ~2.5 s in `libHttpClient.GDK.dll+0x6ece7`: that is `__chkstk` (probes `gs:[0x10]` = TEB.StackLimit `0x7e8f49e76000` from a worker stack, rsp `0x7e8024a1e130`); XTaskQueue/XAsync/threadpool workers were plain `std::thread::spawn`, which inherits the creator's GS base (TEB). Fixed (`fb2cefce`): they `attach_current()` first (`xasync::guest_thread`). Measured (`target/loop/http-{before,after}`, 90 s, `--repeat 2 --parallel 2`, default pad): level 1 = 2 of 2 on the legal screen, 24.5k/26k frames; level 3 = 2 of 2 on the legal screen, 28.8k/28.3k frames, no crash, `CreateTicketXbl3` token request logged 5x per run (0 at level 1). Single 60 s level-3 runs: 1 of 3 reached "FINISH SETUP?" (`http-fix60`), 2 stayed on legal; level 1 at 25 s showed the Brightness screen, at 60 s legal. So the socket opening is not sufficient: Next still does not reliably take focus. Online calls still answered: `XUserGetTokenAndSignature` -> `FAILED_TO_GET_TOKEN` (0x89245111), security info -> `ERROR_NETWORK_UNREACHABLE`, name lookups fail. Next: what else the legal screen waits on (watch `[0x149a43970]` and the Next widget's enable flag), or answer the token request with a success |
| loading key art: **RESOLVED, it was the audio endpoint** (`target/loop/prog-{w1,w2-*,w3,ep-*,nf-*,rep1}`, saved-profile copy + default pad) | The title's audio engine (`0x43aea20`) creates `IMMDeviceEnumerator` with `CoCreateInstance`, activates an `IAudioClient`, then `ISpatialAudioClient` (Windows Sonic) and opens an `ISpatialAudioObjectRenderStream` whose event the engine thread waits on. We answered `REGDB_E_CLASSNOTREG`, the init took its failure path, the engine never ticked, the frame-buffer ring below starved and `title-main` parked at `0x2250c0`. **Now `linux/wasapi.rs` + `linux/wasapi_spatial.rs` (COM objects over `combase`) serve the enumerator, collection, device, property store, `IAudioClient/2/3`, `IAudioRenderClient`, `ISpatialAudioClient` (static mask 0xFFF, 32 dynamic, 48 kHz mono float objects, 480 frames), its stream (event set every 10 ms on absolute deadlines while started) and objects (buffers dropped).** `VICTORY_AUDIO_ENDPOINT=0` brings the old answer back. Measured: `[engine+0x1548]` 2 -> 0x15 in 100 ms (was 0 writes in 20 s), `0x6d8da0` 6+ hits in 33 ms, no `title-main has waited` line, and the title opens `pack/story000/data/ttdb/*` through DirectStorage (never reached before). Boot to the prompt (first bind of `5983e7a1cb6cacb2`, `--stop-on`, fresh data dirs, default boot patches): 3.72 s without the endpoint, 3.2-3.5 s with it; with `VICTORY_BOOT_PATCHES=pairs,loading-sleep` (no frame-sync) 3.9-4.2 s without it, 3.5-3.7 s with it, one outlier 7.9 s (not understood); the frame-sync patch is therefore not needed for correctness but still helps a little. The ACP HLE is **not** what paces it: the title still only registers mask 0xC0 and never polls messages. **What happens next (4 runs, `--for 60`):** 2 die 10-13 s in a title allocator free-list pop (`0x209e606`, via `0x3e20e55`: a free-list entry points into a 64 KiB page with a zeroed header, i.e. a foreign or stale pointer was freed; source not found, not shown to be audio), 2 reach 33 s and die in the title's own DXR layer: `D3D12 XDXR Error: DestAccelerationStructureData can not have more than 40b...` (address `0x2004bd20ff0`, 2^41: a ray-tracing build destination above 40 bits; `XMemVirtualAlloc` keeps title memory under 2^40, this one comes from somewhere else) followed by a C++ throw `0x80070057` from `XboxBvhBuilder.dll`. Earlier analysis kept below. |
| disk writes (16 GiB in 38 s) and 9 GB RSS (`target/loop/io-{base2,fix1,rss2,fresh}`, saved-profile copy, `--for 40-45`) | **Writes: the 845 MB `vulkan-pipelines/pipeline.cache` was rewritten once a second** (`vk_cache::save_soon`, from the `pipeline-N` compile threads: per-thread `/proc/<pid>/task/*/io` showed 1.7 + 2.5 + 2.5 GB on three of them). The soak's `disk ... written` is `/proc/<pid>/io` `write_bytes`, and `wchar` agreed (16.5 GB vs 15.8 GB), so it is real `write()`s, not tmpfs/memfd (memfd pages do not count). Not the cause: `run-*.log` 4-8 MB, `calls-*.txt` 180 KB, spirv `.zst` files (tiny), data dir (2 MB profile, 9 MiB written on a fresh dir), NVIDIA's `~/.cache/nvidia` (1.1 GB, not touched in the run). Also found: killed runs leave `pipeline.cache.<pid>.new` of 810-830 MB each, and runs sharing the cache dir race on the rename (`renaming into ...: No such file`). Fix: spacing `max(1 s, 20 x last write time)`, no write when the driver's byte count is unchanged, a failed write removes its `.new`, `Cache::open` deletes `.new` files of dead pids (Linux). Same run: **16273 MiB written -> 822 MiB** (`io-base2` -> `io-fix1`, `VICTORY_PIPELINE_CACHE_DIR` private copy); fresh data dir at the legal screen, 40 s: 9 MiB written, 2.4 GiB read (DirectStorage pack reads). Cost: a run killed inside the spacing loses up to ~20 s of new pipelines. **RSS (smaps at ~35 s, 10.0 GiB total)**: title `XMemVirtualAlloc` physical pages (`/memfd:victory-xmem`, shared, 3.5-3.8 GiB; `Pss_Shmem` counts them once, smaps `Rss` twice for aliased views) + title `VirtualAlloc` heaps (unnamed anon, 4.3 GiB: three adjacent top-down blocks of 2.2 / 1.2 / 0.6 GiB hold 2.5 GiB resident -- inferred title heaps, not proven) + our Rust heap (`[anon:mimalloc]` at 0x200_0000_0000, 1.1-1.9 GiB) + glibc arenas (25 x 63 MiB = 1.5 GiB, NVIDIA/compiler threads) + `[heap]` 0.46-0.84 GiB + `shaders.rpf.containers` 185 MiB (file-backed). Fresh dir at the legal screen: 5.2 GiB (memfd 1.0, anon 2.2, mimalloc 0.65). **No doubling on our side found**: mirror heaps (`victory-vulkan::mirror`) are 8 allocations / 1.1 MiB total, host copies 84 MB, VRAM 0.7 GiB. Ruled out: Vulkan import mirroring title memory (tiny), staging buffers. Inconclusive: `GLIBC_TUNABLES=glibc.malloc.arena_max=2` cut arenas 25 -> 1 but total RSS was the same 9.4 GiB at a different stage (the run died at 23 s). Next: find who holds the 25 arenas (`pipeline-N` threads are my guess), and name the title's 2.2 GiB block (`--break` on the VirtualAlloc that returns 0x7d8db14c0000-class bases). |
| loading key art: what it waits on (`target/loop/{base,sec1,http8,resp-*}`, `VICTORY_PAD=legal`) | **Unproven; ROS is a retry loop on the side, the main thread is parked elsewhere (see the last paragraph).** Streaming stops ~9 s in (dstorage reads stop at 20,480), then the title retries one ROS task on a backoff (~1.5, 8.8, 18, 38, 63 s). The chain, found with `--break`/`--watch-write` on `0x3dc5dc0` (body builder `ticket=&platformName=xboxsx&xuid=..&gamertag=Invalid+Name`, vtable `0x14654db70`), callback `0x41e0b10`/`0x41e0bd0` (WinHTTP status callback; wants a non-null context and `info` for WRITE_COMPLETE) and the generic async wrapper `0x41e1bd0`: (1) `XUserGetTokenAndSignature` for the CreateTicket request (then for `https://ros.rockstargames.com`, then achievements) -> offline `FAILED_TO_GET_TOKEN`; (2) with a token, `XNetworkingQuerySecurityInformationForUrl` -> `ERROR_NETWORK_UNREACHABLE` (async-wrapper hit with edx=0x800704cf, 16 ms after the token); (3) with that answered, WinHTTP: `WinHttpConnect` refused, so no request existed (only one WinHttpOpen/Connect in 40 s, the achievements one from libHttpClient). **`VICTORY_ONLINE=fake`** (off by default; `modules::online_fake`) answers 1-3 locally: made-up token+signature (`xuser/token.rs`: `{tokenCount, signatureCount, token*, signature*}` -- a swapped layout faults reading w2 as a pointer, so this one is right), empty security allow list, own host name -> loopback, and a local WinHTTP server (`linux/winhttp_fake.rs`) that logs every request and answers `VICTORY_ONLINE_HTTP=<status>[:body]` (default 503). Now the title sends `POST https://auth-arc-prod.ros.rockstargames.com/arc/11/gameservices/auth.asmx/CreateTicketXbl3` (Authorization `XBL3.0 x=..;..`, Signature, `User-Agent: ros <random>`, 71 B body) and reads the answer. **503, 401, 200-empty all give the same thing**: close, retry on the backoff, same loading art (pixel-identical `resp-200`/`resp-401`), 5 of 5 fake runs on the art, none past it. Not forgeable here: ROS answers are XML encrypted with a key derived from that `ros <random>` User-Agent and signed; a real response needs ROS crypto, not a shape. Side findings: `BCryptOpenAlgorithmProvider("RNG")` was refused (now a handle; no visible effect alone, `VICTORY_BCRYPT_RNG=0` restores); WinHTTP `SENDREQUEST_COMPLETE` is `0x400000` (0x400 is HANDLE_CREATED and the title's callback ignores it); the gamertag the title sends is `Invalid Name` (`0x5972b50` falls back when the user's gamertag is not usable; ours is `Player`). Dead ends: answering the CreateTicket request with other statuses; the generic loading art is unchanged by token/RNG/DNS changes alone. Untested: ROS never started (no switch found). **Follow-up (`target/loop/{stk,w2..w7,p1}`):** `--stacks-at 35,42` shows `title-main` identical at both, parked from ~12 s in `0x2431600` (caller `0x542680d`) -> `0x2250c0` -> `0x225110` = `WaitForSingleObject(INFINITE)` on its own per-thread semaphore (handle `0x1718`, made in `0x4c10`, slot from `gs:[0x58]+0x10e0`), **identical with `VICTORY_ONLINE` off and fake**, so it does not depend on the ROS answers. `VICTORY_WATCH_HANDLE=0x1718` (logs every SetEvent/ReleaseSemaphore on it with thread and title frame; sanity-checked on `0x14b4`, 100k signals) saw **zero signals in 25 s**: nobody sends what main waits for. 25 guest worker threads are all parked on their own semaphores too (`VICTORY_WAIT_TRACE=1` prints each wait with where its object was made), so the title is idle, not busy. `--patch 0x2250c0:48:c3` (that wait returns at once) lets main move on to a deeper wait, picture unchanged (so that one park is not the whole story). `gamertag=Invalid+Name` is the title's own logic: `0x5972b50` validates the name (ours `Player` passes, rBX=1) but then takes the "Invalid Name" branch whenever `0x5972bb0()` (platform id) returns 2, which it does here; not an HLE answer. Next: find who should signal `0x1718` (a job or async completion the main thread queued: break the creator of the job whose completion releases a thread sem; the wait graph of the parked workers). **Follow-up (`target/loop/prog-{br*,wa4,pt1,au*}`; a copy of the saved-profile data dir + the default pad reproduces the park at ~12 s with no legal walk; a fresh dir sits in the first-run Sleep loop `0x21b7530` instead):** the park is a *tick of the game-flow state machine*, not a lost job. `0x53ebfe0(obj,state,_,phase)` (state/phase table, state in `obj+0x12`) runs state 1 phase 1 = `0x812620`. It takes the **else branch** because `0x450920()` (`[0x147453ed4]`, loading-screen request pending, set 1 at +2 s by `0x1c996b0`, cleared by the render thread's `0x2257700` 6 ms before the tick) and `0x38d7c0()` (`[[0x14aae3b70]+0x1b3]`, an object made by skeleton init mode 2, so 0 this early) are not both true. The else branch emits events 1 then 2 on emitter `0x147127458` (`0x54267a0`), and the event-2 handler `0x2431600` starts with `0x2250c0`: *if the audio engine exists (`[0xa924088]`, made at +0.5 s) and the init flag `[0x147593e88]` is 0, wait on this thread's own semaphore*. The flag is set only at the end of `0x242f430` (`0x242ef70` with ecx=1, registered with `0x1bb1c30`, run by the mode runner `0x2225cc0`, which has **0 hits** before the park), and that runs in states 5/6 *after* this tick. `0x2250e0` is the same wait the **audio thread** (`0x25a57b0`, "audioFrameTimer") makes once per frame: it passes 3 times 14.5 ms apart (semaphore made with count 3), then parks too, and the audio engine's `[+0x3cdfa]` ("running", read at `0x25a57f9`) stays 0 (its watch-write shows only `+0x3cdf9` written, once, from `0x25a4e47`). So main, the audio thread and the render thread's `0x3a80b0` adoption (it sets its slot to `[[0x149f13f20]+0x112c]` = 2 with `0x3a80e0`, waits, restores -1) all wait on one **audio frame-buffer ring**: `0x2250e0` waits on the semaphore of the ring slot named by the thread's `gs:[0x58][0]+0x10dc` (audio thread = slot 1, TLS default -1 = no wait; ring `[0x149ae9950]`, 3 credits at start). A slot is released only by `0x43a6b40` (called from the engine update `0x6d8da0`, via `0x4daa220` = ReleaseSemaphore), which needs the engine tick `[engine+0x1548]` >= the buffer's start + 3; the tick is `inc`'d once per update at `0x6d9128`, and updates are triggered by the audio engine thread `0x1e95040` (waits on `engine+0x3ced0`) which the audio timer thread `0x25a57b0` triggers at the end of *its* frame (`0x25a5924`), after *its* `0x2250e0` wait. A closed loop with 3 credits: the audio pipeline runs exactly 1-3 passes (`--break 0x6d8da0,0x43ae230`: 1-3 hits) and starves, `[engine+0x1548]` never changes (`--watch-write '*+0xa924088+0x1548:4'`: 0 writes in 20 s). The ACP HLE (`modules/audio.rs`) sees only command 2 (REGISTER_MESSAGES, **mask 0xC0: message kinds 0x40 and 0x80; we only ever post 0x02, 0x10, 0x80**) and the title never calls `pop_message`/`message_count` (logged now): no flowgraph, no XMA command, no output frame is ever submitted, so no hardware completion is ever reported. **Not proven:** which hardware event (a kind-0x40 message, a notification word, a timestamp read from the 401 MB ACP heap) is meant to feed the ring; `+0x3cdfa` is a pause-request flag (`0x5a65430` sets `+0x3cdf9`), not "engine running" (an earlier version of this row said so; wrong). `--patch 0x2250c0:48:c3` lets main on to `0x23cf6a0` -> `0x3d97350`, a wait on event `0x1c30` (made `0x258ae06`, signalled twice by a job worker, then never): main waiting for the render thread's frame hand-off; forcing both `0x450920`/`0x38d7c0` true runs the mode runner (`0x2225cc0` mode 4) and ends in the title's `__debugbreak` at `0x810bc2` (assert); patching `0x2250e0` too faults at `0xb2e4e3`; skipping audio init (`0x25a4c60` -> true) faults at `0x4e7e1d8` (engine pointer used unchecked). Next: find what feeds `+0x1548` / the buffer start (`[desc+0x2c]`, `[desc+0x30]`, `[desc+0x28]&1` read in `0x43a6b40`) -- watch-write those descriptors and `0x1e95040`'s trigger, then make the ACP/audio-out HLE report frames at 375/s (`FRAMES_PER_SECOND` is already there) in whatever form the title polls. Tools added: `VICTORY_WATCH_HANDLE=all` (first 3 signals of every handle), probe hits now end with `stack: +rva ...`, blocked-wait lines go to `run-*.log` (they were `eprintln!`, lost). |
| allocator free-list fault `+0x209e606` after the key art: **RESOLVED** (`32fd464f`, `target/loop/align-{1..4}`) | `XMemVirtualAlloc` returned 4 KiB-aligned `mmap` bases; the title's pool allocator (`+0x209e230`) finds a page header at `address & !0xffff`, so it read zeros 4-60 KiB before the page. Bases now land on the 64 KiB granularity (`mmap_aligned`). Saved-profile copy, default pad, 60 s, 4 runs: 0 of 4 fault there (was 2 of 4 at 10-13 s), 0 of 4 hit the DXR >40-bit error; **all 4 now end `GPU TIMELINE FROZEN` at 40-54 s with Xid 109**, ~16 s after loading starts (a submission with 22 dispatches never completes; 7 compute pipelines are refused by the translator: `v_movrels/movreld_b32`, `ds_swizzle_b32` pattern, `buffer_atomic_umin`, `ds_cmpst_rtn_b32`) |
| DXR `DestAccelerationStructureData can not have more than 40b of address set` + C++ throw `0x80070057`: **RESOLVED (`xmem/mapping/range.rs`)** (`target/loop/dxr-{1..7}`, saved-profile copy, default pad, `--for 120 --max-rss 16384`) | Throw site is `XboxBvhBuilder.dll+0xc8f0` (frame `+0xca0d`): the batched build (title call site `+0xfe4fec`, `--break 0xfe4fec:300:[r9+0]` reads element 0's destination) checks every element's destination (and scratch/source) is `< 2^40` and 256-byte aligned, else `OutputDebugStringW("D3D12 XDXR Error: ...")` and `throw E_INVALIDARG`. The destination was `0x763d2a338700`: inside a 2.3 GB `XMemVirtualAlloc` graphics reservation (attributes `0x283`, no address field) that the **Linux** `xmem/mapping.rs` mapped with plain `mmap` (near 2^47) and ignored the attribute's range; the 40-bit rule (`address_range`, decision 0001) existed only in the Windows `xmem.rs`. (The older `0x2004bd20ff0` case is the same thing: the 116 TiB heap arena.) Now `mmap_in_range` places a null-address reservation by hand, from the highest free gap in `/proc/self/maps` inside `[4 GiB, 2^40)` (or the 46..40-bit field at attribute bit 12; 32-bit flag = low 4 GiB); a reservation too big for the range (the 116 TiB arena) falls back to anywhere. `VICTORY_XMEM_RANGE=0` = old placement. Measured: before 3 of 3 runs `CRASHED` with the XDXR error + throw at 18-27 s; after 2 of 2 runs have no XDXR line and reach 50 s (scene rendering: first mesh pipeline binds at frame ~9.4-10.2k) and **die at `game_scarlett_master.exe+0x23cf683`**: a deliberate `mov dword ptr [0],0x4d8bd421` after an obfuscated-string check (`0x23cf620`: calls `0x2483ea0`, `0x2215950`, tests a byte), i.e. a title self-check/anti-tamper trap, not an emulator fault yet understood (also seen before the fix in `dxr-1`, so it was masked on runs that threw first). The frame at the end (`dxr-7/shown.png`): flat grey `#bdbdc1` with dark corner tabs, the post-setup wipe's end (see that row), 734k non-bg px. Prebuild sizes/GPU VAs we return were not the problem. Real acceleration structures are not built (no Vulkan RT; the builder's compute programs run as plain dispatches, see `victory-gpu/src/dxr.rs`, Windows-only hook); Vulkan RT would need `VK_KHR_acceleration_structure` + a decoder of the XDXR node format (`XDXR_NODE_TYPE_*`), the builder's output being the console's own BVH. Next: what `0x2215950`/`0x22154e0` check (the byte at `[rsp+0x34]` must be 1). |
| GPU timeline freeze / Xid 109 once the title loads (`target/loop/frz-*`, saved-profile data copy, default pad, `--for 60`): **RESOLVED, `s_cmpk_*` was untranslated as an SCC write (`703346fd`)** | Same submission every time (`begin_target=6,bind_pipeline=17,dispatch=22,...`, 12 draws of VS `e091a8f901b41891` with 256x256 LUT targets, frame ~10-13k, ~16 s after the key art). Each run's Xid pid is its own victory process (the soak quotes a Xid by time window; with 3 agents sharing the GPU check the pid, other runs' Xid 13/31 are theirs). **Not it:** `VICTORY_SKIP_PIPELINES` of the first compute (d91c/63cac, then 4e6c, f545: the submission just shows the next compute), all three computes, `BARRIER_TEST=skip`, `HEAP_SYNC=0`, `GPL=0` (all still freeze, 8 of 8 runs, 26-44 s). **Bisect:** skipping VS `e091...` = no freeze (run dies later in the DXR error); skipping pixels `e09dbe0f,e5053cb2,f8a31675` together = no freeze, each alone or `2e1c,0796,53d6` = freeze. Those pixel shaders are `PS_IntegrateEnvBRDF_*` (`VICTORY_SHADER_ONLY=<hash> victory shader-info --disasm shaders.rpf` names and disassembles one in 2 s): 1024-sample loop ending `s_add_i32 s2,s2,1; s_cmpk_eq_i32 s2,0x400; s_cbranch_scc0`. `VICTORY_SPIRV_DUMP` + `spirv-dis` (with `VICTORY_GPL=0`, GPL parts are not dumped): the SCC bool variable the branch reads had **no store at all**; the compare went into a throwaway int variable, because `scalar.rs` had `s_cmp_*` arms only (SOPK `s_cmpk_*` has a different prefix) so the loop never exited. Fix: `s_cmpk_*` arms (imm sign/zero extended) storing SCC. Measured: 8 of 8 freeze before; after, 4 of 4 `ran past --for` (60 s x2 saved profile, 120 s x2 saved profile and fresh+`VICTORY_PAD=legal`), 51k frames at 60 s / 100k at 120 s, no Xid, no timeline wait, no DXR >40-bit error seen (not reproduced in these runs). Lesson: a loop that never exits on the GPU is Xid 109; look for an SPIR-V variable that is read and never stored. |
| legal screen lower-left panel black again (after `6546917a`) | **Not a regression: the panel is a time-animated element, and black is one of its early states.** Same binary, same default pad, fresh dirs, `--for 22..24`, `--screenshot last`: the panel is **pink** vertical band (`pnl-old22`, `pnl-fa1`), **black** (`pnl-od2`, `pnl-a1`, `pnl-a2`, `pnl-fa2` with a garbled row at its top edge) or **purple** horizontal gradient (`pnl-nd1`, `pnl-s1`, `pnl-s2`, `pnl-fs1`, `pnl-fs2`), whichever moment the capture catches; at `--for 45` all four runs (`pnl-l{a,s}{1,2}`, async pipelines on and off) show the settled purple gradient. The title's vertex colours of the `c68fe7ddd58938cd` overlay draws change per frame in the frame dumps (`ff2c20ff`, `ff028eff`, `ffa0d1ff`, `ffa9ffff`...). Ruled out as the cause: `c8f8b311` (`v_lshl_add_u32`: the *old* operand order also gave a black panel, `pnl-od2`, and the new one a drawn one, `pnl-nd1`), the draw-state change (`2c5bdb5c`), `VICTORY_ASYNC_PIPELINES` (black with it on in 2 of 2 and drawn with `=0` in 2 of 2 at 24 s, drawn in both at 45 s, so it is not the switch either). Method: compare captures taken at the **same late time** (>= 40 s), never `--screenshot last` of a 20-30 s run; a `last` capture at 22 s is a different animation frame per run. The vertical black lines at x~55,105 of the lower-left in `pnl-oldlshl` (Terms screen, `--for 40`) are a separate artefact. Open: why the panel starts black (a fade-in the title drives from its clock?) was not looked at. |
| GPU work the recorder dropped once the title loads (`target/loop/drop-{before,after1,after2,val,legal-old,legal-new}`, saved-profile copy, default pad, `--for 40`; the scene is not reached in 40 s on these, the picture is the wipe's flat grey) | **Dispatch inside a pass: fixed.** `Stream::record` closes the pass (attachments to GENERAL), runs the dispatch, and reopens it over the same targets with LOAD, the bind, sets and stencil reference (the `ClearTarget` path); `VICTORY_DISPATCH_REOPEN=0` is the old drop. "dispatch inside a rendering pass is not recorded": 5 -> 0, no VUID on a validation-layer run (`drop-val`, 34 s; its only VUID is the expected `pCode-08742` notice). **Texture copies: texture-to-texture is now a stream command (`CopyImageRegion`, `victory_vulkan::copy_region`, `list/copy_images.rs`: subresource -> mip/layer, box, GENERAL barriers, a pass is closed around it)** but it never fires here: all ~600 left out (14 logged, power-of-two throttle; n=512 reached) are `dst 2048x2048 BC7 (fmt 78, 12 mips) <- src 512x512 R32G32B32A32_UINT (fmt 3, 10 mips, flags 0x300004 = UAV)` and smaller siblings (the title's GPU texture compressor: a compute pass writes BC blocks as UINT texels, `CopyTextureRegion` lands them in the BC texture, mip by mip). **The source has no Vulkan image: its texels are written by address into console memory**, so a copy needs a GPU memory copy (`CopyBuffer` of the two mips' bytes, tiled layouts equal) *and* a re-upload of the destination image after the GPU wrote it (an image made from memory reads it on the host at the first sample, before the copy ran). Not done; the reason now says so (`the source has no Vulkan image: its texels are in console memory`). Texture to buffer (read back) is still left out on Linux. **Null host pipeline binds** (`pipeline::unbound` now asks the pipeline cache): of the first 1024 binds of no pipeline, 688+71 (74%) = still being made on a worker (async compiling, expected, they run after a frame), 264+1 (26%) = refused; every refusal is the translator (compute: `v_movrels/movreld_b32`, `ds_swizzle_b32 0x041f`, `buffer_atomic_add/umin`, `ds_cmpst_rtn_b32`, `ds_min_u32`, constant table, `buffer_load_format_d16_xyzw`; pixel: spirv-val dominance) plus one mesh-shader pipeline (`no vertex or pixel stage`, no mesh support). Nothing was dropped for formats or for a missing recorder. **"root table's first four slots" is a probe, not a loss** (first 3 publishes of 24 tables; `views=[false..]` tables hold plain floats, view records show the `VIEW` magic `45495676`): now `info`, 72 warnings -> 0. Legal screen on a fresh empty data dir, default pad, `--for 45`, reopen on vs `VICTORY_DISPATCH_REOPEN=0`: `compare -metric AE` 0 on `current.png` and `shown.png` (7,930,453 non-bg px both). |
| crash at `+0x23cf683` (`mov [0], 0x4d8bd421`) ~30 s after scene rendering starts (`target/loop/trap-{4,7,8}`, saved-profile data dir, `dxr-6`) | **Not DRM and not an integrity check: it is the title's hang watchdog.** `0x2215a60` (thread start `0x2215ea0`) sleeps 1 s per tick, compares `[0x1471b6338]` (a QPC heartbeat stamped by `0x22159f0`, called from the per-frame updates `0x120790`, `0xc9e350` and the modal-wait loop `0x1c82b20`) with the last value, and after 30 unchanged ticks calls the handler registered in `[0x1471b6348]` (`0x22161f0`) and then writes null itself (`0x2215c35`; so does the handler, whichever way `[rsp+0x34]` falls: the obfuscated string/hash in `0x23cf620` is only a crash label). Handlers are bracketed around waits (pause counter `[0x1471b6334]`, flags `0x330/0x331/0x340`). The one that fires is `0x23cf620`, installed by `0x23cf6a0` (main's frame hand-off with the render thread). Main (`title-main`, stack `0x8126a7` -> `0x23cf730` -> `0x23ceeb0` -> `0x569f0`) is in `WaitForSingleObject(INFINITE)` on semaphore `[0x14a210cf8]` (handle `0x16c0`), which only the render thread's per-frame job `0x23cf210` releases (`0x23cf274`, from the loop `0x23cefe0`). Measured (`--break 0x23cf274:200000`, `trap-7`): releases ~800-3000/s until 22.9 s into the run, none after, crash 30.2 s later. Frames are still presented while it waits. `VICTORY_WAIT_TRACE=1` (`trap-8`): the render thread (`guest-19`) is parked INFINITE on events `0x17f4`/`0x17f8` that nobody has ever signalled (`signalled 0x`), alongside the other workers; cause of that wait not found. **RESOLVED: the cause is ours, a synchronous compute compile (`pipeline/compute.rs`; `target/loop/wd-{a1,a2,base1,base2,fix1..4,sk1,sk5}`).** "Events nobody signals" was a symptom. With `--stacks-at 30,40` (now lists all 53 guest threads: the harness waits 8 s for the dump and the ptrace fallback has no 16-tid cap) the five Subrender job threads (`guest-23..27`, workers of the `0x43c38a0` job system: 128 slot events at `0x149c3be60`, stride 0x30) sit in *our* frames, `set_pipeline` -> `OnceLock::get_or_try_init` -> `futex_wait`, while `guest-24` is inside the driver (`create_compute_pipelines`, `libnvidia-gpucomp`) at both snapshots. The first dispatch burst (frame ~9.2k, ~90 compute pipelines bound at once) compiled **on the binding guest thread**, 0.5-17 s each (slowest `5c2aea34de44d827` 17.4 s; several compiles at once fight for the CPU), and every thread binding the same pipeline blocks on the same `OnceLock`. Then the render thread `guest-19` waits on its job events (`0x1780`/`0x1788`, made at `0x43c39e1`, `signalled 0x`), `title-main` on the semaphore of `0x23cf210`, 30 s without heartbeat, watchdog. Graphics pipelines were already async (`pipeline/async_make.rs`); compute was not. Tools: the `has waited` line (`VICTORY_WAIT_TRACE=1`) now names the title's call chain, call-checked (`diag.rs`; it used to print a `.data` word inside a `.pdata` range, `+0x9c3bf48`); `VICTORY_WAIT_TRACE=raw` dumps the stack's image words. **Fix:** a compute bind starts the compile on the async worker and binds nothing until it is done (`VICTORY_ASYNC_PIPELINES=0` = the old blocking compile). Measured, `--for 90`, 2 parallel, saved-profile copies, default pad: before 2 of 2 `CRASHED` at `+0x23cf683` (frames stop ~25 s in, crash ~55 s); after 0 of 4 hit the watchdog and the render thread still submits 15 s after the burst. **Next blocker, 4 of 4:** `GPU TIMELINE FROZEN` at 45-56 s (own pids: Xid 109 CTX SWITCH TIMEOUT, then Xid 31 MMU fault, `vulkan-init`) on the first submission using compute `43dfbbb955a0f3f3 11be6dc9afc5454b 947e0722e680b1fb 682e3ecc7c05a276 93f414528560bb2d` (`682e...` is `meshlet_culling:CS_BatchCullBatchCSMeshlets`: 3856 B, 64 threads, `buffer_atomic_add`, `s_load` through `[s8:s9]` pointers; the title never got to submit these before because the watchdog hit first). `VICTORY_SKIP_PIPELINES=682e3ecc7c05a276` alone: no freeze, 4.34M non-bg px drawn at 35 s (`wd-sk1`), then SIGSEGV inside `libnvidia-glcore` under a `create_*_pipelines` call (driver crash, not looked at); skipping all five: freezes later on another submission with 28 dispatches (`wd-sk5`), so more than one compute shader does it. Not tried: validation layer on the frozen submission, `VICTORY_BARRIER_TEST=skip` / `HEAP_SYNC=0` on it, the faulting GPU address `0x1813f5_0042dc39` (non-canonical-looking: a bindless `s_load` base that was never written?). Ruled out: any wrong answer of ours to a wait/HLE call (every wait in the chain is a job-system park behind the compile), DRM/anti-tamper, audio, the render thread's own events (`0x17f4`/`0x17f8` were signalled by a worker once the compile finished, `wd-a2`). |
| world-load crashes `+0x4da6315` / `+0x1f6e7fe` / `+0x4faf6eb` / `+0x32629bb`: INT_MAX AABB words (`0x7fffffff7fffffff`) in the title's 0xfa / 0xfe heap arenas (`target/loop/{skipA,skipB,skipC,odd1,odd2,bvh1,bvh2}`, saved-profile copy, `--window --for 180`) | **Cause: the `XboxBvhBuilder.dll` compute programs (52 in the DLL, not in `shaders.rpf`), translatable since `0acb18d1`.** Off: 182 s clean (`odd1`, `ww1`); on: dies at 53 s (`odd2`), 64 s (`bvh1`), 45 s (`bvh2`); skipping all 30 candidate hashes survived 122 s, halves crashed. Ruled out: the stamp overwrite (`stamp.odd_old`, 0 fires), the register-address carry/sign bug (fixed in `9dbd09eb`, did not cure it), the late compacted-size answer (the Linux port of `dxr.rs`, `f8033a07`, answered 16/16 at the call, still corrupt; the bounds check never fired). **Default: off** (`binary_shaders_enabled()`: `VICTORY_BVH_BUILDER=1` or `VICTORY_BINARY_SHADERS=1` opts in); costs nothing visible since the RT consumer shaders are skipped (`pc_graphics::is_rt_shader_skipped`). Next, if ever needed: per-dispatch write ranges (`taint.rs`) compared with the corrupted pages. |
| translator ops merge (`7dbfd5d8`, `c0820248`) checked on the driver (`target/loop/vf-*`, old = `61e9ef73`, HEAD `c95c81dd`) | **No regression found.** `cargo xtask shaders --strict`: 26,599 containers, 661 refused (207 computed barycentrics, 195 no vertex/pixel/compute/mesh program, 73 + 52 address not from a root parameter / SGPR, 38 descriptor from computed VGPRs, 29 no DXIL, 28 address from a phi, 15 waterfall, 8 descriptor partly joined, 5 LDS outside compute, 5 `s_setpc_b64`, 3 + 3 misc); 5m27 on a warm cache. `victory precompile` GPL step is ~3 libraries/s (25,321 translations = hours): 948 built in 6.5 min, no driver error or crash; stopped. Legal screen, fresh dirs, default pad, `--for 45`: 3 of 3 old/HEAD pairs pixel-identical (`compare` AE 0, 7,930,453 non-bg); the first pair differed only by a transient (HEAD a hard-edged teal panel lower left, old a garbled glyph row there, 7,941,973 px both): captures at 45 s still catch animation states. Game load (saved-profile copies, `--for 60 --max-rss 16384`): HEAD `GPU TIMELINE FROZEN` at 50.0 s and 53.4 s (Xid 31, `vulkan-init`), old at 48.9 s and 42.7 s: same known hang. **Both also die in 1 of 3 runs at 27-30 s with SIGSEGV in `libnvidia-glcore+0xdae2ab` (null+0x138) inside `vkCmdPipelineBarrier` (`CommandBuffer::barrier` <- `Stream::record`), grey wipe frame, no Xid: a driver flake that is not from the translator.** |
| `VICTORY_VERTEX_TEST=slice` + `VICTORY_SLICE_STAMP=1` | block bound, slot 0 non-zero; painting draw reads a slice published hundreds of writes back |
| `queue.rs::refresh_offsets` (current slice for dynamic offsets) | frame stops drawing → recorded offsets aren't stale; reverted |
| `VICTORY_SKIP_PIPELINES=5983e7a1cb6cacb2` | validation-layer stall moves frame 170 → 380; that pixel shader's draws bound it |
| `VICTORY_BARRIER_TEST=skip`, `VICTORY_HEAP_SYNC=0` | historical: barriers and heap syncs ruled out |
| 46 faulting runs in 35 minutes (2026-12-05 03:27-04:00) | Every one `Xid 109 CTX SWITCH TIMEOUT` + `Xid 31` (the hung compute submission of the game load), then `RC watchdog: GPU is probably locked` took the desktop. Don't loop an unchanged hung submission: change something and prove it on the CPU side (SPIR-V, unit tests) between attempts. |
| the 04:29 game load on `37bf785` (`target/loop/fix-barrier-1`) | Same stop, and it is **not** a per-lane barrier: the barrier-unguard fix of that commit changed nothing, because `s_barrier` counts once in 437 instructions of the hung pack and the 5 meshlet-culling compute programs (`CS_ClearCulledMeshletOffsets`, `CS_InitBatchCullDispatchArgs`, `CS_AllocBatchCSCullOutput`, `CS_BatchCullBatchCSMeshlets`, `CS_PackInstances`) hold no `ds_*`, no `s_barrier` and no backward branch at all. 38.5 s, frame 5732, `Xid 109` then `Xid 31` at `0x1813e1_010316c6`. |
| the 04:32 game load on `337f522` (`target/loop/fix-dump-1`, `--frame-dump`) | Same stop a third time in three runs, 39.1 s, frame 6212: 71 passes, 56 draws, **871 dispatches** in the frame, then `Xid 109` and `Xid 31` at `0x1833ce_01619b0f` (a different page each run, so not one bad pointer). |
| `345c869` bounds the **structured** loop, not just the dispatcher | `VICTORY_LOOP_LIMIT` (65,535) now bounds every `Merge::Loop` back edge, zeroed on the preheader edge, bumped in the continue block's body, tested at the back edge; a bounded loop stays structured (no state-machine fallback). 104 emitter tests, `scripts/gate.sh` 0. The bound had only ever counted *dispatches*, which a back edge never reaches. |
| the 04:59 game load on `345c869` (`target/loop/fix-loopbound-1`, `VICTORY_GPU_STRIKES=3`) | **Further, but still hung.** 44.9 s, frame 6136 presented (was 5732), 40 pipelines / 0 translation refusals / 0 overwritten in flight, then the **same** `dispatch(1x1x1)` of the same five compute programs hangs with `Xid 109` then `Xid 31`. So the hang is **not** a runaway loop -- the loop bound is in the modules and they validate. |
| **`VICTORY_PTR_CHECK=1` stops the fault** (`target/loop/fix-ptrcheck-1`, `674a964`) | **`kernel Xid: none during the run`** -- the first load with no GPU fault at all. 6370 presented frames, **32,567 accesses refused by the pointer guard** (which would otherwise have faulted the card). The ~38 s hang is **out-of-range device-address accesses**: a non-zero but unmapped device address faults the card (`Xid 31`), and the `s_waitcnt` on the access never resolves (`Xid 109`). |
| **The 3D world renders** (`target/loop/fix-final-1`, `0684ef9`) | **`kernel Xid: none`, `0 accesses refused`, picture drawn: 2206 colours, 7.17M non-bg pixels (86.42%)** with the default build, no opt-in switches. Two defaults did it: the pointer guard on (`0f544e0`) so an out-of-range access is the console's zero instead of a fault, and physical-page import on (`0684ef9`) so the culling shaders' UAV descriptors land inside an imported range instead of reading zero. `VICTORY_PHYS_IMPORT=0` and `VICTORY_PTR_CHECK=0` are the A/B opt-outs. |
| Deeper loads, and the guard's table size (`d129761`) | A 63.9 s load hit the guard's **8-range** limit: **91M** accesses refused (black), then `Xid 31`. The table is now **64 ranges** (a world imports its pages in 256 MiB chunks). A cover-span instead of per-range was tried and **reverted** (`f9a0ea8`): it admitted accesses in the *gaps* between imports, which are unmapped, and faulted. With 64 ranges a 37.8 s load runs with **`kernel Xid: none`, 56 ranges, 431 refused** and builds 39 pipelines / 421 VS/PS pairs. |
| **The remaining crash is the title's own code, not the GPU** (`target/loop/fix-deep-3`) | The 37.8 s load ends in **`0xc0000005` (guest access violation, read of `0x1f`) at `game_scarlett_master.exe+0x55ae14c`, immediately after `token and signature: offline url=...CreateTicketXbl3`** -- an **auth/network** path. `kernel Xid: none`, `device_lost: 0`, `stalled: false`. This is the title's watchdog/SEH on a service response the HLE layer does not produce the way it expects, not a GPU fault. The GPU goal (no hang, world renders) is met; the next blocker is HLE auth/token handling. |
| `VICTORY_ONLINE=fake` gets past the auth crash, into a later one (`target/loop/fix-online-1`) | With `VICTORY_ONLINE=fake` the auth call returns a made-up token and the game runs **82.2 s** (was 37.8), 4308 frames, 55k resources, 5081 draws, then crashes at a **different** address: `0xc0000005` **read of `0x19b05e94f`** at `game_scarlett_master.exe+0x54d0a0a` -- the title dereferencing game data (a resource that did not load, or an HLE stub where it expects real data). `kernel Xid: none`, `device_lost: 0`. The GPU is healthy throughout; these are guest-side HLE gaps (auth token, then asset/service data), each deeper than the last. `VICTORY_ONLINE=fake` is the switch that moves past the auth one. |
| `VICTORY_PAD=legal` + `VICTORY_ONLINE=fake` (`target/loop/fix-legal-1`) | **52.8 s**, 4275 frames, then `0xc0000005` **read of `0xc39c`** (a struct field off a null/near-null pointer) at `game_scarlett_master.exe+0x50b89a2`, `r12/r14 -> [vtable +0x4fe9d1d]`. `kernel Xid: none`, `device_lost: 0`. Each pad/online step reaches a new guest crash on a new HLE structure; the GPU never faults. The GPU goal is met; the remaining work is HLE service implementation, one structure at a time. |
| `VICTORY_VERTEX_TEST=triangle`, `VICTORY_FRAGMENT_TEST=1,0,0,1` | historical: coverage/fragment writes worked before `d2fd01f`..`c6864c4` |
| world-load picture noise, watchdog and empty world passes (`target/loop/mips-{1..7}`, saved-profile copy, `VICTORY_ONLINE=fake`, `--max-rss 28672`; 2026-12-05 evening, uncommitted) | **Four causes, all fixed in the working tree.** (1) **Rainbow BC7 noise on distant decals** (the `renai-async-final` status frame): `target/placed.rs` uploaded mip 0 of layer 0 only, the image had the whole chain and its view all of it, so mips 1+ held recycled image-block bytes. Every level is now detiled and uploaded in one staged submission (`staging/levels.rs`, `upload::upload_levels`); `mips-3`: textures coherent. (2) **Title watchdog `+0x23cf683` again**: `pipeline::vulkan::bind_in_at_submission` waited *unbounded* on the title's submitting thread for an async compile (`guest-20` in `made::Slot::wait` at `--stacks-at 42,52`, `pipeline-0` in `create_compute_pipelines`). Now bounded (`VICTORY_SUBMIT_PIPELINE_WAIT_MS`, default 20) and a slot that timed out is not waited for again; `mips-4`: no watchdog, 11 give-ups. (3) **`draws=4864 drawn=0`, 95 % of null binds "still being made"**: the 4-worker FIFO was full of compute compiles that never ended. The translated `InstanceCulling:CS_*_BatchCull` kernels were **10-22 MB of SPIR-V** because `ptr_check_admits` unrolled the 64-entry range table at every guarded access (~1,800 instructions each; 280 KB compressed before `0f544e08`/`d1297618`, 3.9 MB after). The scan is now a structured loop (`CS_Tree_BatchCull` 22 MB -> 2.1 MB, `CS_Prop_BatchCull` 15 -> 1.6 MB; 14 of 18 computes done within 10 s, most < 200 ms), and the async pool has lanes (graphics / compute / background relinks, `async_make::Lane`). Graphics made 37 -> 151 per run. (4) **Garbage on whole surfaces once streaming gets going** (`mips-6`): a streamed texture's SRV starts at mip `first` (`resource::first_mip`) because only the small levels are resident and another texture lies where mip 0 would be; Linux made the image from mip 0's bytes and viewed all levels. Now the image is filled from `read_from(layout, first)` on and the view handed out starts there (`Target::firsts`, keyed in `PLACED_SLOTS` with `first`); `mips-7`: terrain, rock, normal-map and aerial-tile textures where `mips-6` had noise. **Still open:** world passes still draw only flat cards (mesh/world pipelines refused or pending: 595 keys, 151 made, 120 refused in `mips-7`); 4 culling kernels (1-2 MB) still compile > 10 s; runs now end in guest crashes on corrupted title state: `+0x55ae14c` (49 s), `+0x4e9b4b2` list node `0x93ca` (37 s), `0xc000001d` 5 bytes past `fn 0x21b9c10` (80 s). |

- **A validation-layer run is a different run** — it can stall where a plain run
  doesn't. Check the `overrides` banner / "a validation layer is enabled" log
  line before comparing runs.
- `env VAR=... nix develop ...` passes env through; a `job`-started run does not
  (it silently ran without the layer).

## Toolkit

- `victory inspect <exe> --disasm <rva[:len],rva2[:0xlen],...>` — batch several
  functions in one call. `--find-string <text>` (ASCII/UTF-16LE → RVA).
  `--xrefs <symbol|rva>` (functions referencing an import or RVA).
- `victory descriptions <dump-dir> [--block 4005d8] [--words 184,188,192]` —
  reads a `VICTORY_DESCRIPTION_DUMP=<dir> VICTORY_DESCRIPTION_DUMP_MAX=5000`
  run (static, no shell): distinct pipeline state blocks, which word offsets
  vary and with what values, or how chosen offsets occur together. Where a
  register lives: `0x4005d8xx` block, 184/188/192 depth/stencil, 208 blend.
- **GPL is the default** (`VICTORY_GPL=0` makes pipelines whole, the old way):
  title pipelines are linked from pipeline-library parts, relinked optimised on
  a worker (`VICTORY_GPL_RELINK=0` off). A run that compares against the old
  path says so in its `overrides` banner.
  **Async compiling is the default too** (`VICTORY_ASYNC_PIPELINES=0` = the
  binding thread waits for the compiler): a bind whose pipeline is not made
  yet starts it on a worker and binds nothing, so its draws are dropped until
  it is ready -- a picture missing a draw for the first frames after a new
  pipeline appears is that, not a bug. Compare pictures after the pipelines
  settled, or A/B with `=0`.
  `victory precompile` (in `scripts/shell`) builds every translation's parts
  into the cache file a run reads; the soak's `libraries` line says how many a
  run found there (`N (M cached)`), and the log names each part it had to
  compile. Measure cache effects with `__GL_SHADER_DISK_CACHE=0` and
  `VICTORY_PIPELINE_CACHE_DIR=<dir>`, or NVIDIA's own cache hides them.
- `scripts/perf-boot <secs> <title.exe>` — `perf` on the title inside a soak;
  samples per 250 ms by title / zlib / hash / other, plus busy guest threads.
  No call graphs (`perf_event_paranoid=2`). Boot-to-prompt = first log line →
  `first bind ... hash=5983e7a1cb6cacb2` (use `--stop-on` with that hash), from
  log timestamps.
- `perf-loop` plugin: `boot` (repeat/parallel/watch/patch/hle_ret/stop_on/
  fail_fast/rebuild, auto-baseline diff), `probe_ret` (parallel HLE return
  sweep), `milestone`, `checkpoint`, `measure`, `ab`, `add_candidate`,
  `record` (refuses unmeasured claims). **When you stop**, run
  `perf-loop.context` (handover brief) and `perf-loop.checkpoint` (fault,
  what's ruled out, next hypothesis).

- Shader refusals left: see the "translator ops merge" row above (`cargo xtask
  shaders --strict`: 661 of 26,599 containers; cube ops, f16/packed ALU and LDS
  atomics landed in `61aad998`, 4,328 -> 678). LDS read-modify-writes are atomics
  (`emitter/lds_rmw.rs`: SPIR-V atomics where they exist, a CAS loop otherwise). Data dirs for soaks must be outside the
  repo (policy error otherwise). Unmeasured at run level: the 60 s saved-profile
  run logged 8 "no Vulkan pipeline" lines vs 10 before; it did not reach compute.

## Gates (device tests, `crates/victory-vulkan/src/gates/`, opt-in with `VICTORY_GATES`)

Run one at a time through `scripts/gpu env VICTORY_GATES=G4 cargo nextest run -p victory-vulkan
g4_descriptor_heap --no-capture` (the verdict is the `GATE Gn ...` line). Every new path built on a gate
must feature-detect and keep a working fallback for older GPUs (no ReBAR, no descriptor heap).

- **G4 `VK_EXT_descriptor_heap`: PASS** (RTX 4090, 2026-12-04, `98d95280`). Needs the extension +
  `VK_KHR_shader_untyped_pointers` + `descriptorHeap`; fallback = today's descriptor buffer + stamping (P1 off).
  Image descriptors are written from a `VkImageViewCreateInfo` (a struct holding the `VkImage`): **no
  `VkImageView` object**, but the image must exist. Buffers: a `VkDeviceAddressRangeKHR` into
  `vkWriteResourceDescriptorsEXT`, no `VkBuffer` in the descriptor (the range must lie in a buffer made with the
  matching usage, validation VUID `type-11462`). Limits here: resource heap <= 32 MiB, heap address aligned 64,
  `minResourceHeapReservedRange` 96,768 B (reserve it at the end), sampler heap 128 KiB (reserved 512 B,
  align 32), descriptors 32 B image / 32 B sampler / 16 B storage buffer (8 B uniform buffer, 24 B texel buffer),
  push data <= 256 B. Heap buffer usage `DESCRIPTOR_HEAP_EXT | SHADER_DEVICE_ADDRESS`; pipelines take
  `PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT` (flags2 node) and **no layout**. SPIR-V: caps `UntypedPointersKHR` +
  `DescriptorHeapEXT`, exts `SPV_KHR_untyped_pointers` + `SPV_EXT_descriptor_heap`, built-ins `ResourceHeapEXT` /
  `SamplerHeapEXT` (`OpUntypedVariableKHR UniformConstant`), `OpTypeRuntimeArray` of the descriptor type with
  `OpDecorateId ArrayStrideIdEXT <const>` (the constant must be defined *before* the array type;
  `OpConstantSizeOfEXT` or a plain 32 both work), `OpUntypedAccessChainKHR` + `OpLoad` for images/samplers,
  `OpBufferPointerEXT` (`OpTypeBufferEXT StorageBuffer`) then `OpUntypedAccessChainKHR` over a Block struct for
  data. glslang 16.6 has no `GL_EXT_descriptor_heap`: the test assembles by hand (`g4_shader.rs`). Indices 2,
  341,410 (title's highest) and 1,045,551 (last user slot: 1,045,552 fit below the reserve at 32 B) read
  correctly with both strides; the 1,245,184-descriptor heap (38 MiB) does **not** fit whole. Write cost without
  the validation layer: image 373 ns single / 446 ns batched, buffer 10 ns (BAR heap), image 300 ns in RAM (the
  validation layer made it 1-3 us).
- **G34, first read of a new root table and constants (2026-12-26, not run yet):** system against video memory, every dispatch reading lines
  none read before. G21 and G29 repeated one table, so they timed cached lines. It decides `VICTORY_TABLE_MIRROR=issue` (off, runtime, no warm,
  CPU-proved only): compute tables and constants up to 512 B copied into video memory at the submission; read `table_mirror.issue.*`. `=issue-all` (off, CPU-proved only)
  does draws too, in the same 64 MiB; `table_mirror.issue.audit.late_write` must be 0. w353 copied nothing
  (one view over the title's whole pool); tables are now held back only by programs that write there, and with `VICTORY_TABLE_MIRROR_DWORDS=1` (off, not run yet) not by those that store single dwords
  (`CS_*_BatchCull`): without it expect 14-32 % of the tables. Read `table_mirror.issue.{tables,gpu_written,under_dwords,writes.*}` and the `heap write:` log lines. Do not use
  `=1` (long tables are cut). `docs/status/small-dispatch-latency-2026-12-26.md`.
- **P4B image blocks on the RTX 4090: PASS** (2026-12-04). BAR1 is charged
  per memory object (256 MiB block), not per image: 256 x 4 MiB images in
  blocks cost 1.2 MiB of BAR1 held (4 KiB per image,
  `bufferImageGranularity`), one block; 256 more make no new block; the
  dedicated path costs 1,024 MiB (4 MiB per image). So suballocation ends the
  per-image BAR1 charge that ran the card out at ~26k textures; the old P4
  probe's 2x-per-image figure was dedicated allocations.
- **Staging + P4 + the image-keep race fix on saved-profile game loads: 3/3
  clean** (RTX 4090, 2026-12-04, `--for 30`, staging default, lazy off):
  39,705 / 40,324 / 47,430 uploads, 3 mapped refreshes each, 0 host copies,
  0 VUIDs, 0 Xid, no kernel lines, still running at 30 s; VRAM 14.5-14.7 GiB,
  RSS 13.6-14.2 GiB, 6,984-7,069 presented. The old `can't alloc VA space`
  BAR1 exhaustion at ~26k textures is gone. Also: a 20 s validation run is
  clean for the staging path (the only VUID is the pre-existing dynamic
  color-write-mask one, `VUID-vkCmdDrawIndexed-None-08608`).
- **The black frame was the Set 1 slot mask, not the texture path**
  (`2bc90ef`, 2026-12-05). `memory_guard.rs` masked a descriptor's texture
  slot with `& 255`, but Set 1 has `SAMPLED_COUNT = 65,536` entries and the
  texture rings use slots 128 and up: the full-screen composite
  (`331104cb50a9654b`) sampled slot 319 and read slot 63, a different
  texture. The mask is `SAMPLED_COUNT - 1` in both paths. Verified: the
  saved-profile game load draws 3840x2160 with 2,185 colours, 6,915,806
  non-bg px (83.38%), 6,243 presented in 20.6 s, 0 VUIDs, 0 Xid. README's
  Status picture is now `docs/status/game-load.png`.
- **The 60 s game-load hang was the root-parameter ring** (`3fdcc78`,
  2026-12-05). `write_slice` wrapped at 4,096 slices with no throttle, so a
  scene load rewrote slices that draws the GPU had not executed still read:
  the 60 s run recorded a submission with 31,807 slices and 39,547 rewritten
  in flight, then Xid 109 CTX SWITCH TIMEOUT at 41.6 s. The ring is now
  65,536 slices (32 MiB) and `write_slice` waits on the submission timeline
  for the value that last named a slice (first lap free, 2 s bound). Same
  run after the fix: 106,166 slices, 32,405 max per submission, **0
  overwritten in flight**, no Xid 109. It now ends at 37.9 s on a different
  fault: Xid 31 MMU at `0x1813f8_009262ff`.
  **Not the meshlet pipeline, and not the heap range**: `VICTORY_SKIP_PIPELINES=682e3ecc7c05a276`
  on the same run still faults (39.1 s, `0x1813f3_01f32ce0`), and the fault
  address is nowhere near the resource heap (`0xF4700000..0xF6D00000`,
  1,245,184 descriptors) or our device addresses (`0x53f0_40000`). Three
  runs fault at a stable `0x1813f?` base with a small offset, which is the
  shape of a value used as a pointer rather than a real address: the next
  step is to name which shader's `s_load` produces it (per-pipeline bisect
  or a range probe over the bindless descriptors), not another full soak.
- **P5(a) lazy textures: on by default** (`b0b025b`, 2026-12-05). The first
  integration-branch runs faulted the card (Xid 109 + 31); that was the slot
  mask above, not the lazy path. With it fixed, three 20 s saved-profile
  loads with `VICTORY_TEX_LAZY=1` ran clean: 6,382 / 6,465 / 6,402 presented,
  69.7-86.7% non-bg, 0 Xid, 0 VUIDs; `lazy.made` 31,513-33,461,
  `lazy.stored_zero_address = 0`, `lazy.dropped = 0`, `lazy.superseded = 0`,
  queue drains to 0. `VICTORY_TEX_LAZY=0` is the inline A/B path.
- **G5 block-texel views: PASS** (RTX 4090, 2026-12-04, first run after the
  reboot). BC7 via `R32G32B32A32_UINT`: 336 blocks over 3 mips, image 7,680 B,
  167.6 us; BC1 via `R32G32_UINT`: 336 blocks, 5,120 B, 118.3 us; sampled and
  copied bytes 0 wrong in both. Needs `textureCompressionBC` and
  `BLOCK_TEXEL_VIEW_COMPATIBLE | MUTABLE_FORMAT | EXTENDED_USAGE` with STORAGE on a BC image (core since 1.1);
  fallback = detile on the CPU into a staging buffer and `vkCmdCopyBufferToImage`, or a GPU detile into an
  `R32G32B32A32_UINT` image then `vkCmdCopyImage` (P5 b off). CPU side: `cargo nextest run -p victory-vulkan
  g5_cpu g5_blocks` (shaders pass `spirv-val`, every slot/offset/extent is inside its buffer).

### The ~40 s fault with `VICTORY_PTR_CHECK` on: measured, and not the guard

(`target/loop/pc{1,2,3,4}` + `base1`, saved-profile copies in
`/home/desu/gta6/agent-data/main-load-fix`, default pad, `--max-rss 16384`,
revision `05898cf` and `03030e1`.)

- **The guard never fired, and then it never ran.** The first checked runs
  reported 99-103 table publishes, 8 admitted ranges and **0 refusals**: the
  switch was not in `shader_cache`'s `KEYED` list *or* in `fast_cache`'s
  `PROBE_VARS`, so the cache served the module translated without it. Both are
  fixed (`05898cf`, `a4b7e52`). No checked run has been made since.
- **What the kernel log said was the probe, not the title.** 24 of this boot's
  first 28 Xid 31s were `device::fault::` at `0x1813fe_000dead0` -- the
  `VICTORY_PTR_CHECK`-independent fault probe in `device/fault.rs`, run by a
  plain `cargo nextest run -p victory-vulkan` -- and the probe's own module was
  invalid (a pointer constant that cannot exist). It is now the validated form
  and `#[ignore]`d with the reason.
- **The blocker reproduces without the guard and unchanged**: `pc4`
  (`VICTORY_PTR_CHECK=1`), `base1` (no switches) and `async0`
  (`VICTORY_ASYNC_PIPELINES=0`) all end on `Xid 109 CTX SWITCH TIMEOUT` at
  30-42 s, 6,512 / 6,723 / 6,749 presented, blank final frame. **Not the
  dropped bind**: `async0` waits for every compile on the binding thread and
  still faults, so "a draw with no pipeline because the worker had not
  finished" is ruled out as the cause (the null binds are a real gap, just not
  this one).
- **What the hung submission is**, from `base1`'s report and the queue's own
  dump: the submission in flight carries **1,996 `push_descriptor_buffer`,
  172 `bind_pipeline`, 91 pass opens, 28 dispatches and ~31,800 parameter
  slices**, and the record thread logs `still waiting for a timeline value
  wanted=13498 at=13497 waited_ms=2000` just before the driver gives up. The
  ring is not overrun (`slice_overwrites_inflight: 0`, `slice_waits: 0`) and
  there are 0 VUIDs, so this is one submission the GPU cannot finish inside
  the driver's context-switch budget, not a lost barrier: a plain
  `s_memtime`/loop-bound runaway (`Xid 109`) or a submission too large to
  retire. Next: bound one submission's size (split a recording into several
  submissions at the same ordering points) and, in parallel, take the
  submission's own pass/dispatch list and bisect it with `--break`/
  `VICTORY_SKIP_PIPELINES`.
- **Not lazy textures either, and not the async wait**: `lazy0`
  (`VICTORY_TEX_LAZY=0`, 6,548 presented) also ends on `Xid 109` at 38.4 s.
- **New, from `lazy0`'s log at the moment it dies**: the resource-heap publish
  is `n=121843 count=1245184 looked=8567 stamped=297 ... us=2363004` -- **2.36 s
  in one publish**, on the thread the title uses, while the GPU has 91 pass
  opens and 1,996 descriptor pushes outstanding from the submission before it.
  And `victory_gpu::list::stamp: a descriptor slot's stamped address did not
  survive slot=0xf4ac6080 tag=0x45495676 stamped=0x520190000
  read_back=0x521630000 tagged=true` -- the title's word came back holding a
  *different* imported address than the one we stamped (5 times). Both point
  the same way: our stamping writes a descriptor word the title rewrites, and
  the reader path takes whatever is there. That is a candidate for the real
  fault, and the 2.36 s publish is a candidate for why a submission's
  timeline cannot be met.
- **2026-12-05 02:21-02:35:** `base1`, `async0`, `lazy0`, `loop1024`, `pc2`,
  `pc3`, `pc4`, `hang1`, `serial1` all ended on the *same* line
  (`Xid 109, channel 0x21, Info 0x2?02b`); every switch tried
  (`ASYNC_PIPELINES=0`, `TEX_LAZY=0`, `LOOP_LIMIT=1024`, `PTR_CHECK=1`)
  changed nothing about where or how it dies. The
  cause to prove on the CPU is the one `lazy0` printed: a heap publish costing
  2.36 s on the title's thread, and a stamped descriptor whose title word came
  back holding another imported address.
- **The address in an Xid 31 line is a page index in its low dword, and the
  high dword is not part of it.** The probe's store to `0xdead0000` is
  reported as `0x1813fe_000dead0`, and `0xdead0000 >> 12` is exactly the low
  dword `0x000dead0` -- shifted as a whole word the page overflows 64 bits, so
  the `0x1813fe` half cannot be one. The title's `0x1813f8_009262ff` is
  therefore the page `0x009262ff`, the bytes at **`0x9262ff000`** (36.6 GiB),
  not the `0x1813f800_00926000` the printed form reads as. The conclusion is
  unchanged (a title word used as a pointer, nowhere near an import or the heap
  at `0xF4700000`), but every earlier note's "small offset from a stable
  `0x1813f?` base" was reading the engine's half of the word. `kernel_fault`
  decodes it and the report now spells the page out beside the driver's digits.
- **`hang1` (02:33, `--stacks-at 20,30,36`, 6,934 presented) holds the whole
  picture of the hang**: the GPU and every job thread are idle, and **the
  title's own thread is inside our `read` of its event**
  (`guest-20 -> victory_hle::w32_synch::ready (w32_synch.rs:213) -> futex_wait
  <- game_scarlett_master.exe+0x56a0d <- +0xa1c2d7`). `guest-19` is waiting on
  a rayon worker of **our DirectStorage pool** (`dstorage::exec::execute_all`
  -> `install` -> futex), and the pool's own threads (`dstorage-0..10`) are in
  `kevent`/`futex` with no work outstanding -- so the title is blocked on a
  completion we owe it, with nothing computing it.
  Two candidates, both cheap to separate on the CPU:
  1. `w32_synch::ready` must be woken by whoever completes the event and it is
     not (a lost wakeup or a timeout that never fires);
  2. nothing is left to complete a DirectStorage request whose result
     `execute_all` never returned.
  **`serial1` (02:35, `VICTORY_DSTORAGE_SERIAL=1 VICTORY_WAIT_TRACE=1`,
  7,684 presented -- the most frames of any run this session) rules the pool
  out and names the wait**: a DirectStorage read pool is not needed for the
  hang, and the blocked wait line says which object it is --
  `guest-15 has waited 4294967295 ms on handle 0x14ac (event count=0 auto,
  signalled 47x (last by guest-3), made in game_scarlett_master.exe+0x1ad10fe
  ... ) in game_scarlett_master.exe+0x8a849f, called from +0x2215eca`. So the
  title waits, with no timeout, on an **auto-reset event it created itself**
  that has been signalled 47 times and is at zero now -- a normal
  producer/consumer handshake whose producer (`guest-3`) had already signalled
  47 times before. That is not obviously our bug: the question is whether the
  48th signal was ever made, which is a title-side ordering question. The
  frames also went **up**, not down, with reads inline.
- **The parked event's create site, read statically** (`victory inspect`, no
  card): the `made in game+0x1ad10fe` half of the blocked-wait line points into
  a **thread-spawn wrapper**, `0x1ad0fd0..0x1ad1135`: it calls `CreateThread`
  (`0x1ad1070`, retrying on `Sleep(250)` after `0x1ad108e`), stores the handle
  at `[rax+0x10]`, then `SetThreadPriority`, `GetThreadGroupAffinity`,
  `SetThreadGroupAffinity` and `ResumeThread` (`0x1ad10f8`, so the recorded
  return address `0x1ad10fe` is `ResumeThread`'s). The thread's entry is
  `0x2215ea0` with `r9 = esi` and `rdx = thread params`. So the event
  `guest-15` waits on is part of the title's **job-thread start/finish
  handshake**, signalled 47 times by `guest-3` — a worker pool, and the 48th
  signal is the one a worker or the pool owner never makes.
  The next step is a **wait-channel trace, not more RE** — and it already
  exists: `w32_synch/diag.rs`'s `watched` logs every signal on a handle with
  the thread and the title frame that sent it, for each handle named in
  `VICTORY_WATCH_HANDLE=<hex>,...`. So the run is
  `VICTORY_WAIT_TRACE=1 VICTORY_WATCH_HANDLE=all` (three signals per handle,
  against a roughly uniform signal rate) and then a second run with the one
  handle's hex from the waiter line, which logs **all** of its signals
  uncapped. The 47 that arrive and the 48th that does not are then named by
  thread and by return address, which is the whole difference between "a
  worker or the pool owner stopped signalling" and "our `SetEvent` lost one".
- **`VICTORY_PTR_CHECK=1` is not free of risk on a cached tree** until
  `05898cf` + `a4b7e52` are both in the build: a guarded module cached under a
  hash a *plain* run then loads would have its guard read slot 62, which an
  unchecked run does not write.

## Ray tracing: switches and load order (2026-12-22, CPU-proved only; `docs/status/rt-traversal-2026-12-22.md`)

- Three switches, all off: `VICTORY_RAYTRACING=on`, `VICTORY_HOST_RT=1` (builds; `VICTORY_HOST_RT_BUDGET_MIB`),
  `VICTORY_BVH_RAY_QUERY=1` (the walks as ray queries). Load in this order, each only after the one before is clean:
  1. `scripts/load --warm rt-miss VICTORY_RAYTRACING=on -- --dump-at 60,90`
  2. `scripts/load --warm rt-host VICTORY_RAYTRACING=on VICTORY_HOST_RT=1`
  3. `scripts/load --warm rt-query VICTORY_RAYTRACING=on VICTORY_HOST_RT=1 VICTORY_BVH_RAY_QUERY=1 -- --dump-at 60,90`
- Must be 0 in `counters-*.json`: `dxr.over_budget`, `dxr.alloc_failed`, `dxr.unpublished`, `dxr.views_no_cell`,
  `dxr.views_async_compute`, `dxr.instance_tally_bad`. Never add `VICTORY_BVH_BUILDER=1`.
- **Is the scene complete?** `report.txt` `dxr` line (`report.json` `dxr`; below the blocker): `dxr  N instances/frame: R resolved,
  M missed, D degenerate, E empty (F frames, Br of B top levels read) | refused n | MUST BE 0: dxr.x=n`. Averages over the
  frames that had a top level read back; counted by the host instance pass and read when its submission retired (the last
  submissions of a run are not read). A complete scene has 0 missed. `run-*.log` names up to 32 missed addresses once each:
  `dxr: missed instance, no bottom level at 0x...: never built | refused: ... | over budget | released: ...`. `degenerate` = a
  transform with no inverse (made inactive), `empty` = address 0, `refused` = structures not made (a 0-instance top level
  counts there). No line = no `dxr.*` counters (host RT off).

## Commits and README Status

**Commit as soon as a change measurably moves a number** the report prints
(frame reached, fault gone, stall reason, RSS) — not at session end. One
change, one soak, one commit, with the measurement in the message:

```sh
git commit -m "vulkan: enable timelineSemaphore, the lost device's first VUID

VUID-VkSemaphoreTypeCreateInfo-timelineSemaphore-03252 is gone from a
VK_LAYER_KHRONOS_validation run (8 VUIDs -> 7)."
```

**Every 10th unpushed commit** (`git rev-list --count @{u}..HEAD`), or before
any non-emergency push:

1. Run the boot (`victory-soak --for 20 --stall 8 --out target/loop/readme
   -- ./target/debug/victory run <title> --execute`) and take numbers from the
   report, plus the machine from `lscpu`, `free -g`, `nvidia-smi`.
2. Rewrite only `README.md`'s Status section: frames presented, what's drawn,
   where it stops, what crashes.
3. Add a screenshot of **what is blocking now** — from the run that fails
   (its `--out`; under `--repeat` keep the seed that faulted), the frame where
   the picture goes wrong, not a black frame 8. Caption the defect concretely
   ("solid magenta", "half the screen black").
4. Commit the README with the measurement in the message.
5. Push.

## Texture copies from console memory (`VICTORY_COPY_MEMORY=1`, off by default)

Measured at 9c3a8403 + this branch (`target/loop/tc-*`, saved-profile data copies, `--max-rss 16384`):
the dropped copies are two classes. (a) whole mips of a UAV `R32G32B32A32_UINT`/`R16G16B16A16_UINT`
texture (layout `0x102` = `256B_D`) into a BC7/BC1 texture (layout 0 = `4KB_S`): the swizzles
**differ**, so a byte copy is wrong; ~156-320 per run, now recorded as a GPU snapshot into a staging
buffer (`CopyMemory`) plus host retile after the queue completes (`texcopy.rs`, `list/copy_plan.rs`).
(b) ~480 per run: 330x330 `R16G16B16A16_UINT` into a 5808x5808 BC1 atlas at an offset ("a rectangle inside a
larger mip"): still left out (rect tiling needs a per-element `Layout::offset` walk; too slow in debug).
Every snapshot read back **all zero** (0 of 128 mips non-zero): UAV *texture* views stamp address 0 in
`list/roots.rs` and `image_store` is emitted as `image_sample`, so the compressor writes nothing yet; no
destination image existed at completion either (`NoImage`). Texture-to-buffer read backs (`copy_readback.rs`,
unit/device-tested only) never occurred in 52 s. **Why off:** at `--for 40`, 7 of 12 runs with it on ended on a
pure black frame, 0 of 6 with it off (`VICTORY_COPY_MEMORY` unset); `VICTORY_DISPATCH_REOPEN=0` and
`VICTORY_COPY_MEMORY_PART=gpu` runs were not black, `host`/`VICTORY_COPY_NO_TILE=1` were still black sometimes; cause
not found (suspects: the host half on the submitting thread, imports of source memory). Watchdog crash
(+0x23cf683) time with it on/off: 52.3/66.3 s vs 48.5/63.5 s, no difference outside noise.

**Correction (2026-12-12, CPU-proved, no GPU run yet):** the premise above was wrong twice. (1) `image_store` *is*
`OpImageWrite` (`tests_guard`); the sample was **`image_gather4*`**: the compressors
(`texturecompression:CS_Compress{BC1Mip0,BC1Mip0Fast,BC3Mip0,BC5Mip0,BC7Mip0}`, e.g. 586bfc5ab2fef008,
521df83f655726e1) read each 4x4 block with 12 `image_gather4_lz[_o]` of the R/G/B planes, which were emitted as one
filtered sample, offsets ignored -> flat blocks. Fixed (`emitter/gather.rs`, `OpImageGather`, `_o` as a coordinate
offset, `_c` compared per texel; `VICTORY_GATHER=0` = old, keyed; needs a warm). (2) The compressor's UAV is a
*placed* view, so its writes are in the image keyed by the scratch texture's **address**
(`target::storage_placed_view`); `CopyTextureRegion` names the resource **object** over that memory, and
`target::has(object)` said "no image". The texels never were in console memory, so a memory snapshot can only read
zeros. `VICTORY_COPY_PLACED=1` (off by default, `list/copy_placed.rs`, `target/copied.rs`) finds the source by its
address and records one `CopyImageRegion` (GPU only, rectangles inside the 5808x5808 atlas included); check
`copy_placed.recorded[.<vkfmt>-><vkfmt>]` (107->145 RGBA32UI->BC7, 95->133 RGBA16UI->BC1), the tally path
`texture to texture (placed image)` and that "a texture copy left out" drops. `VICTORY_COPY_MEMORY` is superseded.

## GPU freeze on the first meshlet-culling submission: RESOLVED (resource-heap root slot)

(`target/loop/frz-*`, saved-profile copies, default pad, `--max-rss 16384`.) The "Next blocker" of the watchdog row
(`GPU TIMELINE FROZEN`, Xid 109 then Xid 31, first submission using `682e3ecc7c05a276` meshlet culling) was
**not** a loop and not barriers: `VICTORY_BARRIER_TEST=skip` + `HEAP_SYNC=0` and a validation-layer run
(0 VUIDs) still froze. Every Xid 31 fault address had the form `0x1813f?_00xxxxxx`: a base plus an offset
below 32 MiB. Cause: shaders with a `ResourceHeap` root param (SM 6.6 bindless, `s_load ... [s8:s9]+idx<<5`)
have layout `slot 0`, the same slot as the title's table, so the emitter read block[0] (the table pointer)
and added `idx*32` (clamped to 64 MiB) -- past the 64 MiB import window, so the GPU faulted.
`SetDescriptorHeaps` was ignored on Linux; the heap base was never published. Fix: `list/heap_roots.rs`
(captures the view heap in `heaps`, publishes its device address at block slot
`victory_shader::emit::RESOURCE_HEAP_SLOT` = 60, the emitter reads that slot for `ResourceHeap`) and stamps
the heap's descriptors (1,245,184 x 32 B here) like a table's: from `descriptor::record`/`copy_simple`
(`heap_roots::wrote`) plus an 8192-slot round-robin for raw byte copies; a full scan per publish costs 5-7 ms
(debug) and starved the title (200 frames in 70 s), so it is only done once per heap.
Measured: before 4 of 4 `GPU TIMELINE FROZEN` at 35-48 s (Xid 31); after 6 of 6 runs (70/100/200 s) no Xid,
no timeline wait, `ran past --for`. **New state:** the title then loads slowly (dstorage decode) and presents only
~5.6k frames, then stops presenting (5857 frames at 200 s, 5600 at 100 s); the frame is black (0 non-bg px) --
next blocker, not looked at (`frz-l1`, `frz-l2`). Stamped views from raw copies without a create call are only
covered by the round-robin.

### After the heap-root fix: presents stop at ~5.5k frames, black frame (`target/loop/pr-*`, saved-profile copies, default pad, `--max-rss 16384`)

**Presents: it is our cost, on the stamping path, not a title wait.** Frame counter vs time (`pr-a`, 100 s): 5084 frames at 9 s,
5315 at 24 s, 5986 at 37 s, 6001 at 90 s, while submissions go on (12,001 in 98 s): the title is not parked, it is *slow*. Stack
dumps every 3 s (`pr-d`, `pr-l`, `--stacks-at`) show the same two threads each time: the record thread `guest-20` inside
`heap_roots::word` -> `Heap::look` -> `stamp_slot` -> `bind_placed_texture` -> `sampled_placed_view` -> `linear_mip0` /
`readable_end` (a title texture becoming a Vulkan image, one per streamed texture, 20k+ images), and the render thread `guest-19`
**blocked on the `HEAP` mutex in `heap_roots::set`** (`SetDescriptorHeaps` of every list) behind it in 11 of 11 samples. Per-thread
CPU over 20 s at ~30 s: guest-20 51 %, guest-19 47 %, nothing else above 4 %. Instrumented (`dirty_us` in the "descriptors stamped"
line; lines over 100 ms are logged): the publishes that stamp new textures take 5-200 ms each and one took **3.06 s for 545 stamps**
(`pr-m`), all in the dirty-range part (descriptors the title just created), not in the 8192-slot round-robin (~40 us when idle).
Two costs inside a stamp: `resource::readable_end` re-read and parsed `/proc/self/maps` (tens of thousands of lines) for every
texture; now a 20 ms snapshot (`maps.rs`, unit-tested): the same burst took 2.03 s for 1858 stamps (`pr-n`). The rest is image
creation (tiled read of mip 0, debug build ~1 ms each) while holding the heap lock.
Not a fix: turning heap textures off (`stamp_slot(.., textures=false)`: VRAM 7.2 GB -> 0.5-0.8 GB, but frames the same 5.4-6.0k in 90 s,
and 3 of 6 such runs ended `GPU TIMELINE FROZEN` with Xid 31 at `0x1813f?_00xxxx` again, vs 0 of 8 with stamping on; so the freeze fix
needs the texture stamps or is timing-dependent -- not understood, reverted). Next: do the texture binds off the lock and off the
record thread (collect indices under the lock, bind outside it, or a worker with the slot written when ready), or a per-publish time
budget; check a release build first (`cargo build --release` soak) to see how much of the 1 ms/texture is debug.
**Black frame: the title's composite draws it, nothing is dropped.** `pr-p` (`--frame-dump`): the presented frame is pass #2, one
full-screen draw (pixel `331104cb50a9654b`, vertex `26de5b61e0038b84`, 4K, 0 non-bg px); `VICTORY_FRAGMENT_TEST=1,0,0,1` +
`VICTORY_FRAGMENT_TEST_ONLY=331104cb50a9654b` (`pr-s`) paints the whole frame red, so the draw covers every pixel and the
screenshot path is right (`--bisect-blank` says READBACK MISMATCH because that last pass overwrites its own clear: invalid here).
`..._ONLY=7ab8b6968e97cdd5` (the pass #1 draw, `pr-r`): frame stays black, so the composite's result does not depend on that pass's
pixels. The shader samples one texture (index from an 8-word block it reads through a pointer, slot 0) times an interpolant colour:
black = a black/stand-in texture or a zero fade factor. Not told apart; "loading screen faded to black" is still the likeliest
reading (the title is still streaming 20k textures). Next: dump the composite's sampled texture (`VICTORY_TEXTURE_DUMP`) and its colour
interpolant, and look at it again once presents are not starved.

### Presents after the heap-root fix: the heap lock is not the limit (`target/loop/hr-*`, release + debug builds, saved-profile copies in `/home/desu/gta6/agent-data/hr-*`, default pad, `--max-rss 16384`)

**Release is no better than debug:** `hr-rb1/b2/b3` (base `895b15c5`, `--release`, `--for 90`) present **6389 / 5676 / 4099** frames
(about 2.1k at 6 s, then 1-6/s from ~30 s); the stamping takes 0.3-4 s per publish in release too (583 stamps = 4.1 s), so ~7 ms
per placed texture, not the 1 ms of debug. Run-to-run spread is 50 %: compare 3+ runs.
**Done (`heap_roots.rs`):** `SetDescriptorHeaps`/`wrote` no longer wait on image creation. A publish only *gathers* under the lock
(compares 12 bytes per descriptor, `Heap::gather`, unit-tested), stamps outside it and re-locks to record the result.
`VICTORY_HEAP_DEFER=1` (off by default) additionally stamps placed textures with texture slot 0 and no buffer import
(`roots::Stamp::Owed`, 3 `heap-stamp-N` threads make the images from a queue and write the slot).
**Measured: neither moves the frame count.** Default (off-lock, inline images; `hr-n1/n2`) 2845 / 4666 at 90 s; deferred 2244, 2296,
3838, 4148, 4388 (`hr-rf2..rf8`); `HEAP_DEFER` off, lock released (`hr-rf11..13`) 3821 / 4942 / 4885. **Deferring is not safe:**
2 of ~8 deferring runs froze (`GPU TIMELINE FROZEN`, Xid 109, `hr-rf6`, `hr-rf10`) and 2 died in the driver in `vkCmdCopyImage`
(`libnvidia-glcore+0xdb9571`, `hr-rf9/rf14`), vs 0 of 8 for the base: the skip-freeze of the previous section reproduces with a
**stand-in texture in a descriptor a shader reads** (my reading: a compute pass reads a texture as data and a white stand-in changes
a data-dependent loop; the `0x1813f?_00xxxx` faults of the unstamped case are the title's raw words read as a pointer). A
`View::Shader` (render-target) texture with slot 0 froze at the first submission (`rf6`), so only `View::Placed` ones may ever be owed.
**Why the lock was not the limit:** at the crawl the render thread `guest-19` waits in `fence::written` / its job events
(`0x43c39e1`, as in the watchdog row) and the five Subrender job threads `guest-23..27` are inside `descriptor::view` ->
`roots::device_words` -> `stamp_slot` -> `bind_placed_texture` -> `sampled_placed_view` -> `maps::readable_end` (`hr-rf15`, `hr-rf13`
with images inline): the **table** publishes (`stamp_table_slots`, 16 slots per root table) make the same images inline on the
job threads, which the heap change does not touch; and `readable_end` is at the top of 4 of 5 of those stacks (it holds the
`SNAP` lock while it reads and parses `/proc/self/maps`, and re-reads on *every* "unreadable" answer, so memory the title has
reserved and not backed yet costs a full read per question). A version of `maps.rs` with a shared `Arc` snapshot, one refresher
at a time and a 5 ms floor on re-reads for misses did not raise frames in 2 runs (4379; one run stalled at 26 s on the key art,
which the base does too) and was reverted. Imports are the other cost: one `vkAllocateMemory` per texture mapping (64-128 KiB
each, 8409 in one run, ~1.7 ms apiece, `mirror::import`).
**Next:** (1) take the per-thread CPU of the Subrender threads at the crawl (`--stacks-at` every 2 s, count frames per `bind_placed_texture`
caller) before changing anything else; (2) make the *table* path share one decision with the heap path: a texture that no draw of
the submission samples needs no image (bind lazily from the draw's `bound_slots`, not at publish); (3) one import per 64 MiB
window of texture memory instead of one per texture (`import_at` slices by `CHUNK`, but each texture mapping is its own small
mapping); (4) a ring of 32k slots wraps after 32k binds, so with 20k+ streamed textures eager stamping is mostly work whose slot is
overwritten before a draw reads it.

### Readability from the XMem books, not `/proc/self/maps` (P3 step 2; `target/loop/rd-{off1,check,on1}`, saved-profile copies, default pad, `--for 30`, `--max-rss 16384`, base `c6981809` + this change)

`victory-hle` registers a probe (`victory_gpu::set_title_memory_readable`, `xmem/portable_readable.rs`): an address inside an
`XMemVirtualAlloc` arena is answered from `MAPPINGS` (adjacent arenas run together) minus recorded *holes* (a `PROT_NONE` remap of
unmapped physical pages, scatter unmap, a `VirtualProtect` without read, a whole arena under `VICTORY_RESERVE_NONE`); anything else
(host heap, images, stacks) still reads the file. `VICTORY_READABLE_PROBE=0` = old path, `=check` asks both, answers as the file does
and counts disagreements (`readable.check_shorter/longer/probe_no/probe_yes` in `counters-*.json`; `readable.probe`/`readable.file`
count who answered).
- **Check run (`rd-check`, 16,188 questions): 0 disagreements of any kind.** A unit test compares the probe with the real
  `/proc/self/maps` for arenas with a real `PROT_NONE` hole.
- **Cost of the checks, `t.readable.all`:** file path 21,612 questions = 4.47 s (p99 7.9 ms; `rd-off1`); probe path 33,382 questions =
  **0.007 s** (p99 < 1 us).
- **It made the title load much faster, which brought the BAR1 limit forward in wall time:** `rd-off1` presented 2,489 frames in 30 s
  and made 18,360 images; `rd-on1` presented 5,707 frames and made 24,240 images (859,699 texture stamps vs 307,964) in the ~23 s
  it lived, then **ran BAR1 out at 03:46:51 (4,725 `can't alloc VA space` lines, `mapping_reuse.c:274` NV_ERR_NO_MEMORY asserts),
  no Xid, desktop fine**; the guard stopped the run and `scripts/gpu` wrote `gpu.STOP`. That is the known ~26k-texture limit
  (see "Presents after the heap-root fix"), reached at ~23 s instead of "past 30 s" because the title is no longer starved by the
  file reads. **So with this change a game-load soak is bounded by BAR1 at ~23 s, not 40 s: use `--for 20` until P4/P5 land.**
- One run per side only (the STOP file ended GPU work): treat 2.3x frames as indicative, not a measurement of spread (earlier
  runs spread 50 %).
- The window between a `VirtualProtect`/unmap and the book update is as wide as it ever was (the old snapshot was 20 ms stale):
  a hole is added *before* the host call, removed *after* it.

### G6 and P3 (chunked physical imports): G6 PASS, P3 not measured

- **G6 PASS** (RTX 4090, 2026-12-04, first run after the reboot): imports
  64 KiB / 1 / 16 / 256 MiB of a `MAP_SHARED` memfd view with
  `VK_EXT_external_memory_host`, GPU transform through a second mapping and
  CPU readback all byte-exact (`Ok(())` at every size). `minImportedHostPointerAlignment`
  4,096 B, `maxMemoryAllocationSize` 2^64-1. **The driver faults the whole
  range in at import**: memfd `st_blocks` and `RssShmem` grow by exactly the
  import size at `vkAllocateMemory` (before any touch), so a P3 chunk is
  pinned and resident from the moment it is made. First import: 57 us (64 KiB),
  254 us (1 MiB), 3.71 ms (16 MiB), 52.2 ms (256 MiB); median re-import:
  23 us / 47 us / 422 us / 6.13 ms; buffer + bind + address ~0.1-2.2 us. A
  GPU pass over the imported range costs 0.16-0.59 ms.
- **P3** (`crates/victory-gpu/src/phys.rs`, `VICTORY_PHYS_IMPORT=1`; **off by default**; `=check` is CPU-only): the XMem books
  (`xmem/portable_alias.rs::Books::run_at`, registered with `victory_gpu::set_title_memory_runs`) say which backing and byte offset a title
  address shows and how many bytes continue (adjacent views of consecutive pages are one run). The backing is mapped privately in
  256 MiB chunks, each imported once; the part of the run inside the chunk is entered in `resource::IMPORTS` as
  `(chunk buffer, device address, offset in the buffer)` -- `import_at`, `device_place`, `device_address_of`, `imported_base`, `import_covers`
  work unchanged (`IMPORTS`' value gained the offset; 0 for a per-mapping import). A remap removes the window only; the chunk stays.
  Chunks of backings nobody holds go through `remap::retire`. `phys.*` counters in `counters-*.json` (chunks made, places, one counter per
  fallback reason, check ok/bad, pinned bytes).
- **Proof so far (CPU, unit tests):** the plan resolves every sampled title address of scattered runs, aliases of one backing, several
  backings, chunk boundaries inside a run and odd backing tails to the same (backing, offset) the old per-mapping import means, with windows that
  never leave their run or chunk and never overlap or leave a gap; `compare` reads the same bytes through the chunk view as through the
  title address on real memfd mappings and flags a translation one page off; the import table answers a chunk window like a plain
  import (buffer, offset, device address, reach) and a remap removes only that window. `=check` runs this comparison on live addresses.
- **Known limit (why it is off):** a run is contiguous only where the title's pages are consecutive in one backing. A shader that reads
  past the end of a run (root-parameter pointers with arithmetic, a vertex buffer the title scattered over pages of two pools) gets
  less than the old 64 MiB window of host-contiguous virtual memory would have given it; `import_covers` says so at a vertex bind, a raw root
  pointer cannot. Measure with `=check` first (`phys.check_bad` must be 0), then `=1` for one `--for 20` soak, then compare import
  count/time and frames before anything is made the default.
- **Older GPUs (e.g. GTX 1060, Pascal):** needs `VK_EXT_external_memory_host` (Pascal has it); the chunk is cut to the adapter's
  `maxMemoryAllocationSize` and to its `minImportedHostPointerAlignment` (`mirror::host_import_limits`; the view is aligned to it, a backing
  tail that cannot be aligned is not served); without the extension, with a refused chunk (marked bad for the run), over the pinned cap
  (`VICTORY_PHYS_IMPORT_MAX_MIB`, default 6144) or for any address the books do not show as physical pages, the old per-mapping import
  stands. Nothing else here is modern-GPU-only. The readable probe needs nothing from the GPU.
