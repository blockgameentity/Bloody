# PLAN: memory homes, textures and a stall-free GPU path on Vulkan 1.4

Status: revision 6, 2026-12-05. **P0, P4, P5(a) and the staging-upload
fallback of P5(b) are done; P1's plumbing is done; P2/P3 and the remaining
rendering/memory phases are open.** The default asynchronous world path now
passes the non-black picture gate with no Xid or validation errors. Its latest
bounded run later exits on a guest null-pointer write, so stable gameplay is
therefore **not** checked off.

**Current completion checklist** (verified against code, tests and the latest
bounded runs; historical sections below retain their original measurements):

- [x] P0: counters, `VK_KHR_device_fault`, GPU safety tooling and profile work.
- [x] G1 placed ReBAR mapping, G2 unmap-reserve, G4 descriptor heap, G5 block-texel views, G6 shared-memfd imports.
- [x] G3 refused and documented as card-faulting; it is not marked passed.
- [x] P4 image suballocation and BAR1-safe staging uploads.
- [x] P5(a) lazy image creation with valid stamped addresses.
- [x] P5(b) staging-buffer upload fallback, including mapped-texture refreshes.
- [x] Black Set 1 composite slot-mask fix and root-parameter in-flight overwrite fix.
- [x] P1 device plumbing: mirror heap, descriptor writers, per-pass bindings and untyped-pointer prerequisites.
- [x] `VICTORY_PTR_CHECK` wired end to end and enabled by default; no Xid in the latest runs.
- [x] Physical-page imports enabled by default for the world path.
- [x] R0 GPU guard, R1 frame-clock/input plumbing, R2 shader names and R3/R4 CPU-side dump/range tooling.
- [x] R5 reference interpreter and edge corpus; device differential fuzzing remains open.
- [x] R6 initial sampler/depth/format conformance tables and BC decode tests.
- [x] R7 wave-width CPU work and opt-in BVH-node lowering; full device/RT support remains open.
- [x] Console FP state, `--trace-dt` emission, HLE parking_lot sweep and arena bound.
- [x] Fake online token/security results sufficient to advance past the original authentication blocker.
- [x] World-load fixes: realloc ownership, owned WinHTTP callback payloads, DirectStorage `Signal` slot, and description-aware texture-image reuse.
- [x] Latest verification: 230 GPU and 104 emitter tests pass; default asynchronous rendering records 5,444,437 non-bg pixels with no Xid/VUIDs.
- [x] Non-black world rendering with default asynchronous pipelines (stable progression still open).
- [ ] Next world-progression blocker: guest null-pointer write at `game_scarlett_master.exe+0x23cf683`.
- [ ] Render-watchdog/job-progress fix in the synchronous diagnostic path.
- [ ] P1 translator and full heap-indexed shader path.
- [ ] P2 write-combined memory in VRAM and P3 remaining cached-memory work.
- [ ] P5(b) GPU detile and P5(c) residency feedback.
- [ ] P6–P12 remaining budgets, GPU DirectStorage, write-back, precompile and device conformance work.

**State on 2026-12-05** (trust this over older bullets):
- **GPU STOP at 02:29, 2026-12-05: 37 faulting runs this boot, 10 game loads
  in 14 minutes all `Xid 109`.** No game load runs again until a reboot and a
  clean `victory-soak gpu-check`; `gpu-check` refuses to lift it by any edit
  (the ledger is per boot). The measured failure is unchanged from the README:
  6.5-7.7k presented frames, blank last frame, ~30-47 s. What this session
  added is the map of what it is *not*: `VICTORY_PTR_CHECK=1` (the guard
  refuses 0 accesses -- the bad address is produced off the guarded path),
  `VICTORY_ASYNC_PIPELINES=0`, `VICTORY_TEX_LAZY=0`, `VICTORY_LOOP_LIMIT=1024`,
  and DirectStorage reads inline (`VICTORY_DSTORAGE_SERIAL=1`, the *most*
  frames of the session at 7,684), plus a stack dump taken during the stall:
  the GPU and every job thread idle, the title's own thread inside our `read`
  of an **auto-reset event it created itself** (`handle 0x14ac`, count 0,
  signalled 47x, `VICTORY_WAIT_TRACE=1`). So the target is the producer of the
  48th signal, not a bad GPU address. The hung submission also carries 1,996
  `push_descriptor_buffer`, 172 `bind_pipeline`, 91 pass opens, ~31,800
  parameter slices, with `slice_overwrites_inflight: 0` and 0 VUIDs.
- **CPU-only work landed while the card was stopped** (`225a2a7`, `e9bc4bb`,
  `0e5d407`, `6889080`, `62b014a`): `VICTORY_TRACE_DT`'s child half writes one
  `<frame> <dt_ns>` line per present (the harness had the parser and the report
  and nothing wrote the file); a child that exits on its own records a
  `stopped` reason instead of `still running`; the range probe's first NaN is
  a `hint` line; and `frame_dump::dump` makes R3/R4's readback a capability
  (`Texels`) and runs the whole reduction over it, with the Vulkan-vs-DXGI
  format mapping passed explicitly instead of guessed. `Channel` now keeps a
  finite sum, count and non-zero count, so the table's `mean` and `nonzero`
  columns are measurements rather than zeros. Workspace: 1,691 tests passed;
  `scripts/gate.sh` exits 0, with all five inherited over-cap files split.
  Resource-heap publishes measured across five runs: 34 ms typical, one at
  **2.36 s** (`lazy0`, where the inline image path was on), and `lazy0` also
  logged five slots whose stamped address came back as a *different* imported
  address -- the one lead that has not been chased.
  **The next session's order**, after the reboot and `gpu-check`:
  1. one 30 s legal-screen run to prove the build is healthy;
  2. one 70 s load with `--frame-dump --stacks-at 10,20,30` to catch which
     pass the frozen submission is inside, before the device is lost;
  3. bisect that pass with `VICTORY_SKIP_PIPELINES=<its shaders>` and
     `--break` at the pass's RVAs, one change at a time, never two.
- Gates G1, G2, G4, G5, G6 **PASS**; G3 still refused (it faulted the card).
- **CPU-only fan-out, eight workers, no card** (`16e9dae`, `da77abf`,
  `fe8461e`, `e019dae`, `75387b0`, `c12c9f5`, `376d1d4`, `089bd35`,
  `5315888`): every step below is proven by a `cargo nextest` count, not a
  frame.
  - **R4's CPU half**: `victory_formats::range_probe::probe` reduces a buffer
    to per-channel min/max and NaN/Inf counts with the format class deciding
    (`75387b0`); the harness prints the pass table, names the first NaN and
    `--diff` names the first pass that differs (`e019dae`).
  - **R3's image rules**: `victory_gpu::frame_dump::image` answers one `Kind`
    per target from the recorded VkFormat, or `Refused::NoPicture`, never a
    zero-filled picture (`fe8461e`).
  - **R6**: a new `victory-conformance` crate holds D3D12 sampler state as
    Vulkan rows, refusing what Vulkan cannot express (`c12c9f5`).
  - **R5**: `victory-isa-ref` has a fixed-seed edge corpus and the fixtures
    the ops without one needed (`089bd35`).
  - **P5(b)**: `victory_formats::block_view` decides a console texture's
    block-texel view per format and size, with every fallback row (`376d1d4`).
    The live upload path does not consult it yet.
  - **P11.1**: `victory_pipeline::BinaryStore` keys a driver pipeline binary
    by driver, translation and description (`5315888`); the card half is not
    wired.
  - **`VICTORY_PTR_CHECK` is now readable end to end**: the atomic and the
    `d16` load count a refusal as well as refuse it, so all four sites tally
    (`16e9dae`), and the tally reaches `report.json` as `pointer_refused`
    (`da77abf`) -- nothing read that word before, so the switch's own number
    was missing from every report.
- P4 image suballocation **merged and measured** (P4B: BAR1 per 256 MiB block).
- P5(a) lazy textures and P5(b) staging uploads **merged and on by default**
  (staging is the BAR1 fix).
- The black composite frame is **fixed** (Set 1 slot mask, `2bc90ef`), and the
  root-parameter ring no longer overwrites slices in flight (`3fdcc78`).
- **P1, plumbing done and measured** (2026-12-05): the extension and its
  feature bit (`53eb6d8`, `a84c34a`), the mirror heap and its writers
  (`b033b88`), the heap bind per pass (`68dd5e8`, `dcd2ab5`), and heap
  descriptors written into the mirror instead of the title's bytes
  (`7861265`). Proved on the card, 8 s saved-profile run: **11,574 heap
  binds** with `VICTORY_DESC_HEAP=1`, none without, no Xid, no VUIDs.
  `VK_KHR_shader_untyped_pointers` is now enabled on the real device
  (`66b5e87`), which only the G4 gate had asked for.
- **P1's remaining step is the translator**, and its prerequisite is now in
  `victory-spirv`: the opcodes and capabilities (`0fb2d93`, numbers read back
  from `spirv-as` and pinned by `the_numbers_match_the_assembler`), and
  `Builder::untyped_access_chain` in G4's operand order (`c12958f`).
  **There is no validating test for a builder-made heap module**: it needs
  its header, entry point, types and function in the spec's section order,
  and repeated attempts did not get that right. Copy the structure from
  `victory-spirv`'s `parse::tests` (`build_trivial_compute`), which already
  produces one, rather than reassembling it by hand.
- **`VICTORY_PTR_CHECK` is wired head to tail, with a count read back**: the
  table is published (`9643ebb`, 65 publishes / 8 ranges on the card), reads
  it from the parameter block's slot 62, the layout declares the guard's range
  only when the switch is on (`f3455e3`), all four emitter sites are guarded
  (`ee0b484`) and each one tallies (`16e9dae`); every site has a fixture. The
  counter is read from the table's mapping into `pointer_refused`
  (`da77abf`).
- **Not done:** P2, P3, P5(c), P6-P12 and stable gameplay. The latest
  world-load soak (`target/loop/world-owned-callbacks`) survived 90.7 s with
  4,336 presents, no crash and no Xid, but ended on a black asynchronous
  frame. `target/loop/world-owned-sync` measured a non-black 3D scene before
  the title's render watchdog fired. The old Xid 31/109 failure is historical,
  not the current blocker.

Labels used throughout: **[device]** = read from `vulkaninfo` on this machine
(2026-12-04); **[measured]** = from a soak, with its output dir; **[code]** =
read in this tree; **[unverified]** = my understanding, to be confirmed by the
gate test named next to it.

---

## 0. Progress and what comes next (2026-12-04)

### Done in P0 (on `main`)
- **(a) `VK_KHR_device_fault`** (`9b2ad0ec`): KHR form preferred, EXT fallback
  (`VICTORY_FAULT_FORM=ext`); a provoked store to `0xdead0000` is reported with
  its address and `WRITE_INVALID`; a non-empty report counts as a device loss
  (verdict `BLIND`).
- **(b) Counters** (`86d4d123`): per-texture stage times by thread, imports and
  images made/live, ring overwrites, heap high-water, title memory by cache
  class, our CPU reads/writes of it, aliased pages, smaps PSS by class, all in
  `report.json`. Overhead brought back to ~main (5.9k vs 6.4k frames, same
  window).
- **(c) Gates G1 and G2: PASS** (`57559f1e`). G1: type-4 placed at
  `0xa000000000` (< 2^40), byte-exact both ways; BAR writes 5.8 GB/s (memcpy) /
  10.7 GB/s (memset), BAR **reads 52 MB/s** (130x slower than RAM). G2: an
  unmap with RESERVE keeps the range (`---p`), a second allocation re-places
  there, 300 cycles against a racing claimer: 0 claims won.
- **GPU safety** (`d145ccc8`, `8ce4bcf9`, AGENTS.md "The GPU is the user's
  desktop"): soaks refuse to start on a failing card and stop at the first
  card-level kernel line; `victory-soak gpu-check` before any other GPU work;
  gates are opt-in (`VICTORY_GATES`). This binds every phase below.

### What P0 answered (§22)
- **Q2, where textures live:** 92% of texture bytes are in write-combined
  memory (814 textures, 3.4 GiB, `p0c-7`); cached 7.8%. P2 alone would home
  almost all of them.
- **Q3, our CPU reads of WC memory:** yes, and a lot: descriptor tags ~5 GiB
  (444M reads), detile 3.4 GiB, upload 2.2 GiB, mapped-texture compares
  2.5 GiB per 90 s load. At G1's 52 MB/s BAR read speed, **P2 must not land
  before P1 (descriptor reads) and P5 (GPU detile/upload) remove those reads.**
- **Q4, aliasing:** common: WC 10.6k pages carry 43k extra views; cached 65k
  pages. **G3 (dma-buf alias of type-4 memory) is not answered: its GPU
  transform MMU-faulted the card, and its rerun preceded a lockup of the whole
  GPU that took the desktop down.** It is `#[ignore]`d; until it is redone
  safely (no dispatch on the alias, CPU-only coherence first), aliased pages
  stay RAM-homed (§7).
- **Q5, heap size:** 1,245,184 descriptors, highest index written 341,410: a 1:1
  mirror fits 32 MiB, no remap table needed.
- **New, BAR1:** every host-image-copy (`HOST_TRANSFER`) image keeps its own
  BAR1 mapping on NVIDIA; ~26k textures run BAR1 out (`can't alloc VA space`),
  ~20-90k image creations are then refused, and 7 of 10 game loads froze
  (Xid 31) 20-40 s later. With host copy off there is no Xid, but mapped
  textures are no longer refreshed and the picture is blank, so host copy stays
  on and the guard stops the run at the first BAR1 line. **This moves P4 and
  P5 up:** fewer `VkDeviceMemory` objects and GPU uploads are the fix, not a
  switch.

### 2026-12-04 03:35-06:40: fan-out, then a BAR1 STOP
- `scripts/gpu` (`c6981809`): one GPU run at a time across agents, STOP file.
- Five agents (G4+G5, P4, P3+G6+P10, P5(a), P12). G4 **PASS** (`98d95280`
  in its worktree). P10 parking_lot locks committed in the P3 worktree.
- **A `--for 30` game load ran BAR1 out ~23 s in** (`rd-on1`, P3 worktree,
  03:46:51, 4725 `can't alloc VA space` lines, no Xid, desktop fine; the guard
  stopped the run). The 30 s cap is not safe: **no game load until P4 (or a
  staging-buffer upload path) is measured to end BAR1 growth**; legal-screen
  runs only. GPU work stopped until the user clears `gpu.STOP`.
- User requirement: fallbacks for older GPUs (§2.1); every phase brief now
  carries it.
- **G4 PASS** (merged `854e0102`): `VK_EXT_descriptor_heap` reads at indices
  2 / 341,410 / 1,045,551, stride 32 for every kind via `ArrayStrideIdEXT`.
  **Q6: no `VkImageView` object** (the descriptor is written from a
  `VkImageViewCreateInfo`; the `VkImage` must exist); buffers from an address
  range, no `VkBuffer`. Heap max 32 MiB, reserve 96,768 B -> 1,045,552 slots at
  32 B: the title's 341,410 high-water fits, **§8.2 (a), no remap table**.
  Image descriptor write 0.30-0.45 µs, buffer ~10 ns. Translator: emit SPIR-V
  directly (`SPV_KHR_untyped_pointers` + `SPV_EXT_descriptor_heap`,
  `OpUntypedAccessChainKHR`, `OpBufferPointerEXT`; glslang has no GLSL for it);
  pipelines without a layout, root constants by `vkCmdPushDataEXT` (256 B).
- **BAR1 answered (P4 probe, `gates/p4_bar1.rs`, 3 runs before the STOP):
  BAR1 is charged per `VkDeviceMemory` at allocation, 2x its size for memory
  type 4 (the only type HOST_TRANSFER images may use), 1x for plain VRAM
  (type 1); bind, layout transition and host copy add 0; a 256 MiB block costs
  ~512 MiB of BAR1 however many images it holds.** So suballocation does not end
  the exhaustion; **fewer HOST_TRANSFER bytes does**: textures uploaded through a
  staging buffer into plain type-1 images (the §2.1 "uploads" fallback is also
  the BAR1 fix), host copy kept only where it is needed, if anywhere. The
  catch: mapped textures are refreshed only through host copy today
  (`target::refresh_mapped`), which is why `VICTORY_HOST_IMAGE_COPY=0` blanked
  the picture; the staging path must refresh them too.
- **P4** on branch `worktree-agent-a3acf350eb5a54542` (`833bff08`), not merged:
  64 KiB-class best-fit blocks 16 -> 256 MiB (cap heap/8), dedicated above
  64 MiB or when the driver prefers it, maintenance4 sizing with a
  create-then-query fallback, `VICTORY_IMAGE_BLOCKS=0`, 19 unit tests (incl. a
  GTX 1060-style memory layout). Probe `P4B` (µs/image, BAR1/image, both sides)
  ready to run once the STOP is cleared.
- **P3 step 2 merged (`2405b730`): readability from the XMem books**, not
  `/proc/self/maps` (`VICTORY_READABLE_PROBE=0|check`): check run 16,188
  questions, 0 disagreements; check cost 4.47 s -> 0.007 s per 30 s run; one run
  per side 2,489 -> 5,707 frames (n=1). **The faster load is why BAR1 ran out at
  ~23 s.** Also merged: P10 parking_lot xmem locks, G6 gate (unrun), P3 chunk
  imports (`VICTORY_PHYS_IMPORT`, off; `=check` is CPU-only, `phys.check_bad`
  must be 0; known limit: a window is only as long as its run of pages).
- **Staging uploads: MERGED to main** (`7c8233e`, ported onto main's P4
  image-block allocator). Images get `HOST_TRANSFER` only with
  `VICTORY_HOST_IMAGE_COPY=1`; uploads and mapped-texture refreshes (changed
  row band only) go through a 128 MiB system-RAM ring
  (`VICTORY_STAGING_MIB`), `vkCmdCopyBufferToImage` on the title's queue,
  sync2 with a v1 fallback; ring full on a guest thread = a one-off buffer
  (cap `VICTORY_STAGING_OVERFLOW_MIB`), never a wait. 23 unit tests pass. The
  P4B gate is ported too. Verified on the RTX 4090: 20 s legal screen 1,125
  uploads / 3 refreshes / 0 host copies / 0 VUIDs; 45 s run 1,182 uploads / 8
  refreshes, 0 VUIDs, no kernel faults. The frame is black on this main base
  with `VICTORY_HOST_IMAGE_COPY=1` too (pre-existing; no picture A/B). The old
  branch `worktree-agent-a8af966992844b79f` also carries P4 `833bff08` +
  P5(a) `75b3ed06`; its staging/P4 commits are now superseded by main.
- **First GPU runs of the integration branch (07:05-07:17, `target/loop/{st-*,ab-new1}`
  in its worktree):** staging works (≈1.1k uploads per boot, 0 refused, mapped
  refreshes reach images). **BAR1, same 3.4 GiB of textures at 20 s: host copy
  10.7 GiB peak, staging 6.5 GiB.** Saved-profile load 30 s (`st-load2`): **38,860
  textures, BAR1 peak 16.4 GiB, no Xid** (host copy ran out at ~26k). Boot frames
  are black on main's old binary too (pre-existing; no picture A/B possible).
  Two GPU faults, both from these branches: (1) `st-load1` Xid 31 CE0
  `FAULT_PDE` write = two threads made one key's image, the second insert dropped
  the first under its staged copy -> fixed `bbcd01ed` (`target/keep.rs`, never
  replace); (2) `ab-new1` Xid 109 + 31 at `0x1813da_...` on compute
  `947e..`/`11be..` (meshlet set, reads heap descriptor words) with lazy
  textures -> **`VICTORY_TEX_LAZY` made opt-in** (`adfd7c7f`); also a slot is
  never stored beside address 0 (`281537a2`). gpu.STOP written (2 faulting runs
  in 30 min). Next once cleared: 3 saved loads with lazy off (staging + P4 +
  race fix) -> merge; then why the stand-in breaks those shaders (integer
  textures read through the white UNORM stand-in return `0x3f800000`?).
- **G5 PASS** (2026-12-04, first GPU run after the reboot): BC7 via
  `R32G32B32A32_UINT` 336 blocks / 3 mips / 167.6 us, BC1 via `R32G32_UINT`
  118.3 us, 0 sampled and 0 copied-byte errors. **G6 PASS**: shared-memfd
  imports 64 KiB..256 MiB byte-exact; the driver faults the whole range in at
  `vkAllocateMemory` (RSS grows by the import size before any touch), so P3
  chunks are pinned and resident from creation; first import 57 us..52.2 ms,
  median 23 us..6.13 ms, min alignment 4 KiB. 
- **P5 (a)** on branch `worktree-agent-a88285162665c6cb2` (`504e293b`), not
  merged: address stamped first, `View::Placed` textures owed to `tex-make-N`,
  H1 counters (`lazy.refused_no_address`, `lazy.stored_zero_address` = 0),
  `VICTORY_TEX_LAZY=0`, `VICTORY_HEAP_DEFER` removed. One pre-STOP pair at
  `--for 45`: 2641 -> 9037 presented, Xid none (n=1, not a result). Needs: legal
  screen diff, >=3 runs per side, stacks; 15.6% of owed stamps refused for no
  address (those textures never show: decide an inline fallback).

### Next, in order
1. **Gates G4-G6** (P0 c, one at a time, `gpu-check` before each, never two
   GPU agents at once): G4 `VK_EXT_descriptor_heap` (P1's go/no-go), G5 BC
   block-texel views (P5 b), G6 host-pointer import of a memfd view (P3). G3
   only redone CPU-side first.
2. **P0 d, the profile runs**, now with the guard (they stop at BAR1 instead
   of freezing).
3. **P4 image suballocation** (256 MiB blocks): first measure whether NVIDIA
   maps BAR1 per block instead of per image; if so it ends the BAR1 exhaustion
   on its own.
4. **P5 (a)** workers make images, the address always valid (H1), no guest
   thread creates anything: the present crawl.
5. **P1** after G4, then **P2** after P1 + P5 (b) remove our WC reads.

Rendering-feature tooling (lighting, shadows, AO, post, physics): **§24, R0-R8**.
R0 (per-boot GPU guard) is done; R1-R8 are the order to build in.

### 2026-12-04 (later): a CPU-only fan-out, eight agents, no card

No GPU run was made in this stretch by design (the guard's strikes are still
spent), so nothing here is a frame or VRAM number. Each item is proven by a
CPU test and committed on its own.

- **R5, the oracle grew** (`25cf205`): `half.rs` (two-round f16 arithmetic,
  denormal/NaN modes, conversion rounding), `alu/packed.rs` (the VOP3P `v_pk_*`
  faces, `op_sel` per lane, 16-bit wraparound and shifts),
  `v_frexp_mant_f32`/`v_frexp_exp_i32_f32`/`v_ldexp_f32`/`v_med3_*`, and
  `run_one` documented and complete for every op the interpreter supports.
  `victory-isa-ref`: 58 tests.
- **R7, wave width** (`bcdfc30`): `v_readlane_b32` is its own emitter face
  (`OpGroupNonUniformShuffle` to `s[src1] & (wave64 ? 63 : 31)`) instead of
  sharing `v_readfirstlane`; DPP `row_bcast15`/`row_bcast31` are known and
  indexed and `row_shl`'s row base is no longer counted twice.
  `docs/decisions/0009-wave64-lane-width.md` lists every site that assumed 32
  and what is left (`bound_ctrl`, `row_shr`, no `SubgroupSize` mode, and that
  `VICTORY_HOST_WAVE` is stored but read by nothing). `lane.rs` and
  `tests_lane.rs` replay the ISA-manual permutations at 64 lanes.
  `victory-isa-ref` 74 tests, `victory-spirv-emit` 98 (+1 pre-existing ignore).
- **P4, the allocator exists** (`b6ed040`): `victory-vulkan`'s `image_alloc`
  suballocates from 256 MiB blocks with plain-data requests, an alignment-aware
  best-fit free list, coalescing, dedicated placements and a fragmentation
  report. `blocks.rs` takes its constants from it, so the two cannot drift. It
  is **not on the image path** — switching it in is a device change.
- **24 R6, depth and shadows** (`1c646b2`): `raster/bias.rs` translates a
  D3D12 bias to Vulkan units (UNORM vs float scaling, slope scale and clamp
  unscaled, `D3D12_DEFAULT_DEPTH_BIAS_CLAMP` = no clamp) and asks for the
  exact `depthBiasExact` form only where `VK_EXT_depth_bias_control` is
  present; `raster/shadow.rs` maps compare ops, the opaque-white border and the
  atlas clear. Recording it on the command stream is the named next step.
- **Physics, the FP state** (`1c646b2`): guest threads start in the console's
  state (x87 `0x007F`, MXCSR `0x9FC0`) instead of inheriting the host's, with
  `VICTORY_FP_STATE=1` logging each distinct MXCSR once.

- **R6, the BC decode table** (`64886f1`): `bcn.rs` decodes BC1-5, BC6H
  and BC7 mode 6 with the `bcndecode` dependency removed; BC6H UF16/SF16 and
  BC7 modes 0-5/7 are refused by name rather than zero-filled. 79 format
  tests.
- **2.1 rule 3, the caps mask** (`b54eccd`): `device::caps` carries one
  `Feature` per row of the fallback table, the comma-separated
  `VICTORY_CAPS_MASK`, the `pascal` preset, an unknown name as a loud error,
  and the canonical banner entry; `ray_tracing.rs` goes through the same mask.
  Features with no `Extensions` field yet flip no bit, and `hides()` says so.

- **P10, the mutex sweep** (`a4d8e59`): `victory-hle` has no
  `std::sync::Mutex` left (the pad statics, the window and UCRT test fixtures,
  and two dead imports). The `gameinput::Hub` mutexes stay std because their
  partner is a `std::sync::Condvar` whose `wait` returns the guard - converting
  that is a `parking_lot::Condvar` rewrite of `deliver`, not a swap - and every
  `victory-gpu` site the plan names already carries its reason in a comment
  (`descriptor.rs`, `host.rs`, `land.rs`, `list/thin.rs`, `pipeline/make.rs`,
  `shadow.rs`, `texture/ahead.rs`, `watch.rs`). 269 HLE tests.

- **BC7, all eight modes** (`bf86f77`): `bc7/modes.rs` is the specification's
  mode table as a `Layout` per mode with one decoder pass over a block's bit
  order, and `bc7/tables.rs` holds the partition tables, their anchor texels,
  the subset lookup and the `aWeight2/3/4` tables. `tests_bc7.rs` builds each
  fixture with an LSB-first writer in field order: one case per mode 0-7, a
  three-subset partition, a rotation, both index selections, and the short
  anchor-texel index. 83 format tests.
- **R7's `bound_ctrl` and `row_shr`** (`b3df324`): `dpp16` takes `bound_ctrl`
  in the reference, the emitter clamps a shift's source into its row instead of
  reading the next row, and one `dpp_write` applies the row/bank masks *and*
  `bound_ctrl` (zero when it bounds a lane out, the old word when the masks
  skip it). `v_permlane16/x16`'s own `bound_ctrl` is the remaining half, named
  in decision 0009.
- **P10 finished for `victory-hle`** (`b3df324`): `gameinput::Hub`'s state and
  source mutexes and its `Condvar` are `parking_lot`, so `deliver` waits on
  `&mut guard` with no poison channel. 270 HLE tests.
- **Physics, `--trace-dt`** (`442e041`): `VICTORY_TRACE_DT` gives the harness a
  per-run file, a tolerant parser for the child's `<frame> <dt_ns>` lines, and
  a report of min/median/max dt, zero deltas, spikes above twice the median and
  the first five spiking frames. The child-side emission is a named TODO; no
  delta has been measured yet.

- **BC6H: still refused, deliberately** (`14ee1fd`): three attempts
  wrote the mode table and none reached a first test — the last could not reach
  mode 1 or the two-subset codes above 9, and unquantized a delta endpoint at
  the delta's width instead of endpoint 0's. Both are the silent-failure class
  the module exists to refuse, so the unproven decoder is discarded. The module
  now records what a fourth attempt needs first: the hand-worked fixture set
  (one block per endpoint format), before any decoder.

**The CPU-only stretch is finished.** Everything else it set out to do is
landed and green: `cargo nextest run` over formats, harness, isa-ref,
spirv-emit and hle is 628 tests, 628 passed, 6 skipped. What remains in this
plan needs the card, and the card is in STOP from 07:24 today (Xid 154, PF FLR,
same boot) — so the next step is a reboot, then `scripts/gpu gpu-check`, then
gate G4.


## 1. Goals

1. **Performance, no stalls.** No guest thread (render thread `guest-19`,
   record thread `guest-20`, Subrender job threads `guest-23..27`) ever waits
   on driver object creation, `/proc` parsing, decompression or CPU texel work.
2. **Small RAM and VRAM.** RAM -> the title's CPU working set plus a bounded
   overhead of ours. VRAM -> the title's GPU memory plus what is drawn.
3. **Zero-copy where the console's semantics allow it; exactly one copy where
   the hardware forces one; every copy made by the GPU.**
4. **Correctness never traded silently.** Every new path has an off switch,
   shown in the soak's `overrides` banner.

## 2. The machine [device]

`vulkaninfo` (GPU0), driver 620.73.4, **Vulkan 1.4.357**, RTX 4090, 31 GiB RAM.

**Memory**
- Heap 0: 23.99 GiB `DEVICE_LOCAL`.
- Heap 1: 23.26 GiB host.
- Memory type 4 is `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` on heap 0,
  the full VRAM heap. That means **Resizable BAR is on: the CPU can map all
  24 GiB of VRAM.**
- `minImportedHostPointerAlignment` 4 KiB.

**Descriptors**
- `VK_EXT_descriptor_heap` (`descriptorHeap = true`):
  - image descriptor 32 B, buffer descriptor 16 B, sampler 32 B;
  - `maxResourceHeapSize` 32 MiB, `maxSamplerHeapSize` 128 KiB,
    `minResourceHeapReservedRange` 0x17a00.
- `VK_EXT_descriptor_buffer` (already used by `victory-vulkan`).

**Placed maps**
- `VK_EXT_map_memory_placed`: `memoryMapPlaced = true`,
  `memoryMapRangePlaced = false` (whole allocations only),
  `memoryUnmapReserve = true` (unmap can keep the VA reserved),
  `minPlacedMemoryMapAlignment` 4 KiB.

**Copies, decompression, addresses**
- `VK_KHR_device_address_commands` (`deviceAddressCommands = true`).
- `VK_KHR_copy_memory_indirect` / `VK_NV_copy_memory_indirect`
  (`indirectMemoryCopy`, `indirectMemoryToImageCopy` true).
- `VK_EXT_memory_decompression` / `VK_NV_memory_decompression`: method
  **GDeflate 1.0 only**.
- `VK_EXT_host_image_copy` (core in 1.4); `optimalTilingLayoutUUID`
  7c7a36c8-...; `identicalMemoryTypeRequirements = false`.

**Sparse**
- `sparseBinding`, `sparseResidencyBuffer`, `sparseResidencyImage2D/3D`.
- `residencyStandard2DBlockShape` (64 KiB tiles).
- `residencyNonResidentStrict` (unbound reads return 0).

**Diagnostics and memory management**
- `VK_KHR_device_fault` / `VK_EXT_device_fault` (`deviceFault = true`,
  `maxDeviceFaultCount` 1).
- `VK_EXT_memory_budget`, `VK_EXT_memory_priority`,
  `VK_EXT_pageable_device_local_memory` (already wired:
  `victory-vulkan/src/budget.rs`, `device/extras.rs`).
- `VK_EXT_zero_initialize_device_memory`.

**Pipelines and shaders**
- `VK_KHR_pipeline_binary`, `VK_EXT_shader_object` (feature-detected in
  `device/features.rs`), `VK_EXT_mesh_shader`.
- `VK_EXT_device_generated_commands`, `VK_KHR_ray_query`,
  `VK_KHR_acceleration_structure`.
- `fragmentShaderBarycentric = true`.
- `shaderStorageImageWriteWithoutFormat = true`.
- `VK_KHR_maintenance1..11`, `VK_KHR_dynamic_rendering_local_read`.

## 2.1 Older GPUs: every fast path has a fallback (user requirement, 2026-12-04)

The architecture is built for modern GPUs and stays that way: the fast paths
below are the default wherever the device has them. **But nothing may require
them.** A GTX 1060 (Pascal, 6 GB, no ReBAR: a 256 MiB BAR) or an RX 580 must
still run the title, with the best path *it* has. Rules:

1. **Capabilities, not vendors or tiers by name.** Device creation fills one
   `Caps` struct (`victory-vulkan/src/device/features.rs` already
   feature-detects): each phase asks `Caps` for exactly the features it uses,
   never "is this an RTX". ReBAR = a `DEVICE_LOCAL | HOST_VISIBLE` type whose
   heap is >= 90% of the largest device-local heap; the 256 MiB BAR type of an
   old card is *not* ReBAR and is never used to home title memory.
2. **Every phase names its fallback in its own section and keeps it working.**
   The fallback is today's path unless a better portable one exists (table).
3. **Fallbacks are tested on this machine.** `VICTORY_CAPS_MASK=<feature,...>`
   (or `=pascal`, a preset of everything a GTX 1060 lacks) hides features from
   `Caps` at device creation, so the fallback path runs on the 4090. Shown in
   the soak's `overrides` banner. Each phase's measurement includes one
   legal-screen run with its features masked (pixel-identical to the fast path
   at the same late capture) and one masked game load (no Xid). Device tests
   that need a feature skip cleanly when it is masked or absent.
4. **The fallback is a path, not a crash and not a refusal at startup.** A
   missing feature that only some shaders need (barycentrics, mesh shaders)
   refuses those pipelines as today; everything else runs.
5. **Budget by the device, not by this one.** VRAM 6 GiB on a 1060: P6's
   budget is derived from `VK_EXT_memory_budget` (or heap size when absent),
   never a constant tuned on 24 GiB.

| phase | fast path needs | fallback (no feature) |
|---|---|---|
| P1 descriptor heap | `VK_EXT_descriptor_heap` | descriptor buffer + stamping (today); without `VK_EXT_descriptor_buffer` too: descriptor-indexing sets (`VK_EXT_descriptor_indexing`, core 1.2), same index semantics, written with `vkUpdateDescriptorSets` |
| P2 WC memory in VRAM | ReBAR (rule 1) + `VK_EXT_map_memory_placed` (+ `memoryUnmapReserve`) | WC memory stays RAM-homed and goes through P3 imports (today's home); P0's "our CPU reads" work still pays off |
| P3 chunk imports | `VK_EXT_external_memory_host` (Pascal has it; honour its `minImportedHostPointerAlignment`, import size limits) | per-mapping imports (today), then staging-buffer copies of the ranges a list reads |
| P4 image blocks | nothing special; `maintenance4` for sizing before creation | create-then-`vkGetImageMemoryRequirements`; the allocator itself is portable |
| P5 GPU detile | compute + buffer device address (core 1.2) | **into the final BC image:** block-texel views (`maintenance2`/1.1 `BLOCK_TEXEL_VIEW_COMPATIBLE`) -> else detile into an `R32G32B32A32_UINT` image and `vkCmdCopyImage` to the BC image (size-compatible copy, core) -> else CPU `linear_mip0` + staging upload (today minus `hostImageCopy`) |
| uploads | `VK_EXT_host_image_copy` | staging buffer + `vkCmdCopyBufferToImage` on the uploads queue (also the BAR1 fix candidate on NVIDIA, §0) |
| P6 sparse huge textures | `sparseResidencyImage2D` | dense image at a lower mip that fits the budget |
| P7 GPU decompression | `VK_EXT/NV_memory_decompression` (GDeflate) | CPU zlib/BCPack (today) or the GPU BCPack compute port (portable) |
| P11 pipeline binaries | `VK_KHR_pipeline_binary` | pipeline cache (today) |
| P12 barycentrics | `fragmentShaderBarycentric` (Turing+) | refuse those pipelines (today); later, a geometry stage passing the three vertices' attributes flat |
| P12 mesh shaders | `VK_EXT_mesh_shader` | refuse (today) |
| device fault | `VK_KHR/EXT_device_fault` | the soak's kernel-log reading (today) |
| GPL | `VK_EXT_graphics_pipeline_library` | whole pipelines (`VICTORY_GPL=0` path) |

[unverified] what a GTX 1060 on the current NVIDIA Linux driver exposes
(Pascal moved to a legacy branch): the `pascal` mask preset starts from the
table above and is corrected from a real `vulkaninfo` dump when one exists
(gpuinfo.org reports are an acceptable source).

These change the design. Revision 1 of this plan treated the GPU as "a card
behind PCIe that we feed copies". With ReBAR, placed maps, descriptor heaps and
address-based copies, the GPU's memory can be **the title's memory** for the
part of it the title itself says it does not read.

## 3. What is measured today [measured]

From AGENTS.md and the agent runs of 2026-12-03/04
(`target/loop/{frz,pr,hr}-*` in their worktrees).

**Stall**
- Since `af1cc74e` the title presents fast for 10-30 s, then crawls at 1-10
  presents/s while still submitting ~120 lists/s.
- 90 s totals: 2.8k-6.4k frames, debug and release alike. Before the heap fix
  the same load presented ~51k frames in 60 s.

**Per-texture work** runs inline on the five job threads
(`roots::device_words` -> `stamp_slot` -> `bind_placed_texture` ->
`target::sampled_placed_view`), whether or not a draw will ever sample the
texture. 20k+ textures per run.
- **Import:** a host-pointer import per small XMem mapping, ~8.4k per run at
  ~1.7 ms each [measured].
- **`/proc/self/maps` readability check:** the top frame in 4 of 5 job-thread
  stacks [measured].
- **Image memory:** a dedicated `vkAllocateMemory` per image
  (`victory-vulkan/src/image.rs:231`) [code].
- **Detile and upload:** CPU detile (`linear_mip0`), then a `hostImageCopy`
  upload [code].
- **Slot ring:** results go into a 32k-slot ring (`PLACED_BASE..65536`), so
  much of the work is overwritten before use [code].

**Freezes when textures are deferred**
- Deferring textures with a stand-in froze or crashed 4 of ~8 runs.
- The deferred path also skipped the import, so the descriptor's address word
  was 0.
- H1 (unproven): the freezes are that zero address, not the stand-in.

**Memory** (smaps at ~35 s, 10.0 GiB RSS):

| holder | size |
|---|---|
| XMem physical pages (memfd) | 3.5-3.8 GiB |
| title `VirtualAlloc` heaps | 4.3 GiB |
| `[anon:mimalloc]` (ours) | 1.1-1.9 GiB |
| glibc arenas (25) | 1.5 GiB |
| `[heap]` | 0.5-0.8 GiB |

- VRAM: 7.2 GB, against 0.5-0.8 GB without heap texture images.

**Already in the tree [code]**
- Write-combined title memory is recorded: `XMemVirtualAlloc` protection bit
  0x400 -> `victory_gpu::title_memory_write_combined`
  (`victory-hle/src/modules/xmem.rs:198`, `victory-gpu/src/shadow.rs:2556`).
- The console bits are 0x200 uncached, 0x400 write-combined, 0x800+ GPU.
- DirectStorage requests decode **zlib** and **BCPack** on the CPU
  (`victory-hle/src/modules/dstorage/portable_exec.rs`, `zlib-rs`,
  `victory_formats::bcpack`).

## 4. The architecture: the title's own cache attributes pick the home

The console has one memory, but the title tells us, allocation by allocation,
how its CPU reaches each one: cached, uncached (0x200) or write-combined
(0x400). Console titles keep GPU data (textures, meshes, constant uploads,
command data) in write-combined memory precisely because CPU *reads* of it are
slow there too. That is the same contract ReBAR VRAM has on a PC: CPU writes
stream fast, CPU reads are slow, and the GPU reads at full VRAM bandwidth.

So:

| title memory | home | how the title's CPU reaches it | how the GPU reaches it |
|---|---|---|---|
| write-combined / uncached (0x400 / 0x200) | **VRAM** (memory type 4, ReBAR) | `vkMapMemory2` with `VkMemoryMapPlacedInfoEXT` **at the title's own address** | its own device address, no import, VRAM bandwidth |
| cached, read by the GPU (readbacks, CPU-built data, descriptor heaps) | RAM (memfd / anon) | directly | host-pointer import, in chunks of physical memory (§7) |
| cached, CPU only | RAM | directly | never |
| our derived copies: detiled images, render targets | VRAM, suballocated | never (written back only on demand, §11) | images |

Consequences:
- **RAM stops holding GPU data at all.** The bytes are never in RAM: the title
  writes straight into VRAM through the BAR, and DirectStorage decompresses
  straight into it. Revision 1's "punch the RAM pages out after upload" is no
  longer needed for this memory.
- **GPU writes to buffers land in title memory by construction** (it *is* the
  same memory). That direction of unified memory works again, at VRAM speed.
- **No imports** for this memory, so no 1.7 ms each and no pinning.
- **Duplication moves to VRAM.** A texture exists as the title's tiled bytes
  plus our detiled image, both in VRAM. That is 24 GiB we have plenty of, and
  P8 can still drop the tiled bytes of textures if VRAM ever binds.

What can break it (each has a gate in §6):
1. **CPU reads of WC memory.** By the title they are rare by contract. By
   *us*, more likely: our HLE and recorder read title memory on the CPU
   (descriptor parsing, `heap_roots` reading descriptor words, DirectStorage,
   copy commands). Every such read of a VRAM-homed range is an uncached BAR
   read, roughly 100x slower than RAM [unverified; measure]. We must know and
   remove each one.
2. **Aliasing.** `XMemMapPhysicalPages` can map the same physical pages at
   several addresses. A `VkDeviceMemory` maps once, whole
   (`memoryMapRangePlaced = false`). Aliased physical pages cannot be VRAM-homed
   with placed maps, unless dma-buf export plus `mmap` of the fd works on this
   driver [unverified; gate G3].
3. **Placement range.** Title graphics memory must stay below 2^40 (the DXR
   rule, AGENTS.md). Placed maps go wherever we place them, so they follow the
   existing `mmap_in_range` placement.
4. **Zero fill.** Console allocations read as zero. Use
   `VK_EXT_zero_initialize_device_memory` rather than a clear pass.

## 5. Dependency graph

```
P0 profile + device_fault + gates G1..G6
 ├─> P1 descriptor heap mirror (VK_EXT_descriptor_heap) ────────────┐
 ├─> P2 WC title memory in VRAM (ReBAR + placed maps) ──────────────┤
 ├─> P3 cached title memory: physical-chunk imports, no /proc ──────┤
 └─> P4 image suballocation ────────────────────────────────────────┤
                                                                   v
                       P5 lazy textures: feedback + GPU detile into BC images
                        ├─> P6 VRAM budget, priorities, sparse for huge textures
                        ├─> P7 DirectStorage on the GPU (BCPack decode, zlib, GDeflate)
                        ├─> P8 drop duplicate tiled bytes (only if VRAM binds)
                        └─> P9 GPU texture writes reach title memory
P10 our own overhead (independent)      P11 pre-steps (after P5)
P12 side wins (independent): device_fault tooling, barycentrics, pipeline binaries
```

P1-P4 touch different files and can run in parallel, two agents at a time
(GPU sharing). P5 needs P1 and P4; it is much simpler with P2/P3.

## 6. Phase 0: profile, device-fault tooling, and the gates

### 6.1 Counters (always on, cheap; lifted into `report.json` by the soak)
- Per texture: time in import, readability check, image create + allocate,
  detile, upload, by thread class. Count, sum, p50, p99, max.
- Imports (count, bytes, live) and images (count, bytes, live). Ring
  overwrites.
- Title memory by protection class (0x400 / 0x200 / cached), split into
  virtual and physical, with byte totals. The `note_protection` log already
  prints the shape; make it a counter.
- **Where texture bytes live:** for every texture made, the protection class
  of its range. This decides how much of the texture problem P2 solves alone.
- **CPU reads of WC ranges by our code:** temporarily `mprotect` WC ranges
  `PROT_WRITE`-only. That is impossible on x86, so use `PROT_NONE` on a copy
  under a debug switch, or simply instrument our known readers (descriptor
  parsing, `heap_roots`, DirectStorage, copy commands) to count reads by class.
- smaps PSS by class at 20/40/60/90 s; VRAM by `VK_EXT_memory_budget`.
- How often the title aliases physical pages: `XMemMapPhysicalPages` of pages
  already mapped elsewhere, by protection class.

### 6.2 `VK_KHR_device_fault` (tooling, do it first)
On `VK_ERROR_DEVICE_LOST`, call `vkGetDeviceFaultInfoKHR` (or the EXT form) and
log the fault's address, its type (read, write, execute) and vendor info. Put
it in `report.json` under `device_fault`.
- Today an Xid 31 is diagnosed by guessing from `dmesg` (the
  `0x1813f?_00xxxxxx` hunt).
- Every phase below risks GPU faults, so this pays for itself immediately.

### 6.3 Gate tests (device tests in `victory-vulkan`, skip without a driver)

| gate | question | pass |
|---|---|---|
| G1 | Placed map: allocate type 4 (ReBAR), `vkMapMemory2` + `VkMemoryMapPlacedInfoEXT` at a VA we reserved below 2^40; write via CPU, read via GPU (device address); GPU write, CPU read | bytes equal both ways; record CPU write GB/s (sequential, WC) and CPU read MB/s |
| G2 | `memoryUnmapReserve`: unmap keeps the VA reserved; re-map another allocation there | works, no window where the VA is free |
| G3 | Aliasing: export type-4 memory as dma-buf, `mmap` the fd at a second VA, coherent with the first? | if yes, aliases can be VRAM-homed; if no, aliased physical pages stay RAM-homed (§7) |
| G4 | `VK_EXT_descriptor_heap`: write an image descriptor and a buffer descriptor (device address range, no `VkBuffer`) at chosen heap indices; sample and load from a shader by index | correct reads; record write cost per descriptor (expect ~100 ns, no objects) |
| G5 | Block-texel view: BC7 image with `BLOCK_TEXEL_VIEW_COMPATIBLE` + `EXTENDED_USAGE`, `R32G32B32A32_UINT` storage view, compute writes blocks, sampling the BC7 view gives the texels | byte-exact |
| G6 | Host-pointer import of a `MAP_SHARED` memfd view (P3), and whether the driver faults in the whole range | works; RSS growth per import recorded |

Gate results go into AGENTS.md before any phase that depends on them starts.

### 6.4 Runs
4 x `--for 90`, `--parallel 2`, saved-profile copies, default pad, debug and
release, plus `--stacks-at 20,40,60,80` once.

## 7. P3 (described first, it is the fallback for everything): cached title memory read by the GPU

Unchanged in spirit from revision 1, now the path only for cached and aliased
memory:
- **Import physical pages, not views.** Map the XMem memfd once more into a
  private view. Import it in 256 MiB chunks, made on first need (G6 decides the
  size). Never import the whole sparse pool.
- **Address translation:** title VA -> (backing, offset) through the xmem page
  table (`portable_pages.rs`) -> chunk device address.
- **Readability** from the page table, not `/proc/self/maps` (`maps.rs` stays
  only for non-xmem addresses).
- Non-xmem `VirtualAlloc` heaps keep today's per-arena imports.
- Switch: `VICTORY_PHYS_IMPORT=0`.
- Measure: import count (8.4k -> tens), time in `import_at` (~14 s/run -> ~0),
  Xid 0 over >= 6 runs, pinned bytes.

## 8. P1: the title's descriptor heap as a Vulkan descriptor heap

### 8.1 Why
- The title's shader-visible resource heap has 1,245,184 descriptors of 32 B
  [measured, `heap_roots`]. Console T# image descriptors are 32 B and V# buffer
  descriptors 16 B; this device's image and buffer descriptors are 32 B and
  16 B [device].
- Today we parse each title descriptor on the CPU and "stamp" it into a 32k
  sampled ring plus block slots (`heap_roots.rs`, `roots.rs`). That is the
  machinery that stalls: it creates objects inline and overwrites its own work.
- `VK_EXT_descriptor_heap` is D3D12's model. A heap is memory, a descriptor is
  bytes written at an index with no `VkImageView` or `VkBuffer` objects needed
  for buffers [unverified for images; G4], and shaders index it directly.

### 8.2 Design
- One Vulkan resource heap mirrors the title's heap **index for index**, so a
  title index *is* our index. No ring, no slot reuse, no LRU of slots.
- **Size problem:** 1,245,184 x 32 B = 38.0 MiB, over `maxResourceHeapSize`
  (32 MiB) less the reserved range. Options, decided by P0's high-water count:
  - (a) If the title never uses indices above ~1.04M, mirror 1:1.
  - (b) Otherwise use a **remap table**: a 4 B-per-title-index buffer (4.75 MiB)
    from title index to our heap index. Shaders do one extra load; our heap
    holds only populated indices, from a free list. Most heaps are sparsely
    used.
- **What the title writes is what we write.** A `CreateShaderResourceView`,
  copy, or raw byte write of a title descriptor (the `heap_roots::wrote` hooks
  exist) becomes:
  - buffer view -> a buffer descriptor from the device address range. This
    makes rule 1 of P5 ("the address is always stamped") automatic.
  - texture view -> **the stand-in image descriptor**, plus a record "index i
    wants texture T". The real image comes from P5, which then overwrites
    index i.
  - sampler -> the sampler heap (128 KiB / 32 B = 4096 samplers; dedupe by
    value).
- **Translator:** heap-indexed loads (`s_load` through `[s8:s9] + idx<<5`, the
  `RESOURCE_HEAP_SLOT` path from `af1cc74e`) become heap-index accesses
  instead of reading descriptor words from title memory. This also removes
  CPU-side parsing of raw words for these shaders.
- **Root tables** (descriptor tables) are offsets into the same heap, as in
  D3D12. `stamp_table_slots` disappears.
- **Switch: `VICTORY_DESC_HEAP` — off unless it is `1`/`on`/`yes`/`true`/`heap`.**
  Unset (and `0`/`off`/`false`, and every typo) is today's descriptor buffer +
  stamping, untouched.
- **Step 2 exists and defaults off** (`crates/victory-vulkan/src/desc_heap/`): one
  host-visible resource heap of `maxResourceHeapSize` (32 MiB) less the reserved
  range (`Layout`: 96,768 B -> 33,457,664 B of user range, 1,045,552 slots of
  32 B, the title's 341,410 high-water fits) plus the sampler heap, each placed so
  its device address is a multiple of the driver's heap alignment and bindable
  with `vkCmdBindResourceHeapEXT` / `vkCmdBindSamplerHeapEXT`. Index `i` is
  `i * 32`; writers for a buffer descriptor (device address + size, no
  `VkBuffer`), an image descriptor (from a `VkImageViewCreateInfo`, no view
  object) and a sampler descriptor; and a per-index record of what index `i`
  wants (the staleness hook P5 needs — no image is created). Inert when
  `extensions.descriptor_heap` is false or `VICTORY_CAPS_MASK`-hidden. Tested
  CPU-side only: **none of it has run on the card**, and no draw, translator or
  stamping code calls it.

### 8.3 Measure
- Stamping time -> descriptor write time (expect from ms per publish to µs).
- Job threads absent from our frames in `--stacks-at`.
- Frames at 90 s; Xid 0 over >= 8 runs.
- The legal screen pixel-identical at 45 s.

### 8.4 Risks
- The extension is new. Validation-layer coverage may lag; run one validation
  soak.
- Title shaders that read descriptor *words* as data (raw `s_load` of T#
  fields, e.g. reading width from a descriptor) need the title's words, not
  ours. Keep the title's heap bytes intact in title memory (we never overwrite
  them), and only the *sampling* path goes through our heap. Count such reads
  in the translator.

## 9. P2: write-combined title memory lives in VRAM

### 9.1 Design (after G1, G2, G3)
- `XMemVirtualAlloc` / `XMemAllocatePhysicalPages` with 0x400 or 0x200:
  - reserve the VA range as today (below 2^40);
  - allocate memory type 4 in blocks (start 256 MiB; large allocations get
    their own), zero-initialised;
  - `vkMapMemory2` placed at the title's address (`memoryUnmapReserve` for
    teardown and remaps).
- **Physical pages with WC:** the physical pool for WC pages becomes VRAM
  blocks; `XMemMapPhysicalPages` of a WC page places the block's map at the VA.
  - **If G3 passes:** aliases are further `mmap`s of the dma-buf.
  - **If G3 fails:** a page that gets a second VA is **migrated** to RAM-home.
    Copy VRAM -> memfd on the GPU, replace the placed map with the memfd map,
    then switch to P3 imports. Count migrations; P0 says how common aliasing is.
- **Device address:** one `VkBuffer` over each block with `DEVICE_ADDRESS`, or
  the block's address directly through `VK_KHR_device_address_commands`. Title
  VA -> block -> device address is a table lookup.
- **Our CPU readers of title memory** (from P0's count) are moved off WC
  ranges:
  - **descriptor parsing:** P1 makes most of it unnecessary;
  - **DirectStorage:** writes only (P7);
  - **copy commands:** become GPU copies (address commands);
  - **CPU detile:** replaced by GPU detile (P5).
  - Any remaining reader gets a "read through the GPU" helper: a small GPU
    copy into host-cached memory, counted.
- Priorities: `VK_EXT_memory_priority` high for these blocks.
  `VK_EXT_pageable_device_local_memory` lets the driver page them out under
  pressure instead of failing.
- Switch: `VICTORY_WC_IN_VRAM=0` = today's RAM home + imports.

### 9.2 Measure
- RSS by class: the memfd and anon share of WC memory -> ~0 in RAM.
- VRAM (rises by the same, expected).
- Frames, GPU time per frame (timestamp queries): buffer reads move from PCIe
  to VRAM.
- Title CPU time: WC writes over BAR. If the title's frame time rises, P0's
  counters say which ranges the CPU reads.
- Xid 0 over >= 8 runs; legal screen identical.

### 9.3 Risks
- A title that does read WC memory sometimes (a read-modify-write of a
  constant buffer) pays BAR read latency on each. Detect via title CPU frame
  time and `perf` sampling of guest code with high latency on WC addresses.
  Fall back per range (migrate to RAM-home).
- **Driver map limits:** many placed maps. Blocks keep the count in the
  hundreds.
- **Fault semantics:** an access to a placed map after the memory is freed
  faults like any unmapped page, which is the console's behaviour too.

## 10. P4: image suballocation

- Block allocator for optimal-tiling images in `victory-vulkan`:
  - 256 MiB blocks per memory type;
  - segregated size classes from 64 KiB;
  - dedicated allocations above 64 MiB or when `prefersDedicated`;
  - keep `bufferImageGranularity` (images only in these blocks);
  - `parking_lot::Mutex` per type.
- Use `vkGetDeviceImageMemoryRequirements` (maintenance4) to size without
  creating the image first.
- Switch: `VICTORY_IMAGE_BLOCKS=0`.
- Measure: µs per image create (from ms); 10k-image device test; VRAM waste.

## 11. P5: lazy textures, GPU detile straight into the final image

### 11.1 Rules from measurements
1. **The address is always valid.** With P1, a buffer descriptor is written
   from its device address at once, and a texture's index points at the
   stand-in until its image exists. H1 is tested here.
2. **`View::Shader` resources** (render targets read as data) already have
   images and are never deferred. A stand-in there froze the GPU (`hr-rf6`).
3. **No guest thread creates anything.** Writes record intent; workers make
   images.

### 11.2 Knowing what is needed: residency feedback
- A **residency bitmap**: 1 bit per heap index, 152 KiB for 1,245,184 indices.
  Every translated sample of a heap-indexed texture first tests a "resident"
  bit (cached read). If it is not resident, the sample does an `OpAtomicOr` of
  its bit into a per-frame "wanted" bitmap.
- After the frame's timeline value, a worker reads "wanted" (host-cached
  memory, 152 KiB), queues those textures, and clears it.
- **Non-heap textures** (root tables) are known when the list is recorded and
  are queued then.
- First use shows the stand-in for >= 1 frame. That is the standard
  virtual-texturing loop.

### 11.3 Making the image (worker threads `tex-make-N`)
1. **Allocate:** P4 block, µs.
2. **One compute dispatch per texture (batched: one dispatch for many
   textures, a table of jobs):**
   - Reads the tiled bytes from the title's address: a device address, in VRAM
     under P2, or through P3's chunk.
   - Detiles all mips. Port `linear_mip0`'s swizzles (4KB_S, 64KB_*, 256B_D,
     ...) to one shader with a mode table.
   - Writes **directly into the final BC image** through an
     `R32G32B32A32_UINT` (BC7/BC2/BC3/BC5/BC6H) or `R32G32_UINT` (BC1/BC4)
     storage view of it: `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` +
     `EXTENDED_USAGE` (G5). Uncompressed formats write their own storage
     format.
   - No staging buffer, no CPU touch, no `hostImageCopy`.
3. Recorded on an "uploads" command buffer on the title's queue. The title
   submission that first samples the texture waits on its timeline value (a
   GPU wait, never a CPU wait).
4. **Publish:** write the real image descriptor at the heap index (P1),
   set the resident bit.
5. **Verify:** a device test per tiling mode and format class compares the GPU
   output with `linear_mip0` byte for byte. Keep the CPU path as
   `VICTORY_TEX_GPU_DETILE=0`.

### 11.4 Identity and staleness
- **Key:** (address, description, generation of its pages).
- **Under P2,** the title writes its texture bytes through the BAR, so CPU
  write-watch on VRAM-homed pages is not available through `mprotect` tricks
  the same way [unverified]. Staleness then comes from:
  - DirectStorage completions (P7 knows the destination);
  - title copy commands;
  - descriptor re-creation;
  - a cheap GPU-side checksum of a texture's first/middle/last 4 KiB, compared
    when its descriptor is written again.
  Measure how many textures change with no such signal.
- **Under P3,** the existing write-watch (`target::stale`) stays.

### 11.5 Measure
- Frames at 60/90/200 s: presents keep pace with submissions.
- Job threads never in our frames.
- Textures made per run, much fewer than 20k (only the sampled ones).
- Stand-in frames per texture, p50/p99.
- VRAM; Xid 0 over >= 8 runs (H1).
- The black composite frame (`pr-p`: pixel `331104cb50a9654b`) re-checked.
- Legal screen identical at 45 s.

## 12. P6: VRAM budget, priorities, sparse for the huge

- **Budget:** `VK_EXT_memory_budget` once per frame on a worker;
  `VICTORY_VRAM_BUDGET_MB` cap. Evict least-recently-wanted images (the
  feedback bitmap gives recency). An evicted texture's index goes back to the
  stand-in, and its source bytes are still in title memory, so re-making it is
  just P5 again.
- **Priorities** (`VK_EXT_memory_priority`, already wired): render targets and
  P2 blocks high, textures by recency.
- **Sparse residency for huge textures** (the 5808 x 5808 BC1 atlas seen in the
  texture-copy work):
  - image created with `SPARSE_RESIDENCY`, 64 KiB pages bound on demand;
  - the translator emits `OpImageSparseSample*` for these and writes "wanted"
    from the residency code (`residencyNonResidentStrict`: unbound reads are 0);
  - fallback to a resident lower mip.
  - Binds go through `vkQueueBindSparse` on a worker. Measure bind latency on
    this driver before relying on it.
  - Only above a size threshold (e.g. 32 MiB). Everything else is dense.

## 13. P7: DirectStorage on the GPU

Today: synchronous `pread`, then `zlib-rs` and/or a CPU BCPack decode, then a
CPU write into title memory, all on our threads (`portable_exec.rs`). With P2
the destination is VRAM.

**Steps, in order of payoff:**
1. **Decode into the placed map directly.** Inflate and BCPack output written
   sequentially into the destination (WC writes to VRAM are fast; never read
   back). No intermediate buffer.
2. **Parallel I/O:** `io_uring` with `O_DIRECT` into a pinned, imported staging
   ring, so reads overlap.
3. **BCPack on the GPU:** port `victory_formats::bcpack` to a compute shader
   that reads compressed bytes from the staging ring (device address) and
   writes BC blocks to the destination address. It is byte-exact against the
   CPU decoder in device tests. This removes CPU decode for BCPack textures
   entirely.
4. **zlib stays on the CPU** (no GPU zlib in Vulkan). If P0's `perf` shows
   zlib dominating, see P11's GDeflate re-pack.
5. **Provenance:** every request records (source file, offset, size, format) ->
   destination range. P5 uses it for staleness; P8 uses it to refetch.

Measure: CPU time in zlib and BCPack (`scripts/perf-boot` already separates
zlib), DirectStorage request latency p99, title load time (key art -> first
scene frame).

## 14. P8: drop duplicate tiled bytes (only if VRAM binds)

After P2 and P5, a texture exists twice in VRAM: the title's tiled bytes and
our image. With 24 GiB this probably never matters. If P6 measures pressure:
- for textures with DirectStorage provenance and no CPU writer, back the
  title's range with a **sparse buffer**;
- unbind its pages after the image is made;
- on a title access, rebind and refetch from provenance.

This conflicts with placed maps (sparse memory cannot be host-mapped), so it
is a separate class of title memory. Only if measured necessary.

## 15. P9: GPU texture writes reach title memory (correctness)

- **The bug:** UAV texture views stamp address 0 and `image_store` is emitted
  as `image_sample` [code; AGENTS.md "Texture copies from console memory"].
  The title's GPU texture compressor therefore writes nothing.
- **The fix with this hardware:**
  - emit real `image_store` (`shaderStorageImageWriteWithoutFormat`);
  - descriptors via P1;
  - the compressor's `R32G32B32A32_UINT` UAV -> `CopyTextureRegion` -> BC7
    texture becomes a block-texel view (G5), or a GPU copy, with no CPU step.
- **Write-back to title memory** (a GPU retile from image to title address)
  only for resources the title later reads by address: copies that name
  them, and readbacks.
- Unblocks `VICTORY_COPY_MEMORY`.

## 16. P10: our own overhead (~3 GB, independent)

- **glibc arenas:** find their owners; `mallopt(M_ARENA_MAX, 2..4)` before the
  driver spawns threads; compare at the same stage.
- **mimalloc 1.1-1.9 GiB:** `dhat` profile of 40 s; name the holders (shader
  caches, SPIR-V, maps, trace ring); cap them.
- **Pipeline cache (845 MB file):** see P11's pipeline binaries. Do not hold it
  in RAM.
- **Our std mutexes:** `std::sync::Mutex` with `unwrap_or_else(|e|
  e.into_inner())` in `xmem.rs` (`note_protection`, `LOW_RESERVATIONS`)
  breaks the AGENTS.md rule. Switch them to `parking_lot` in passing.

## 17. P11: pre-steps (what a precompile can take)

1. **Pipeline binaries** (`VK_KHR_pipeline_binary`):
   - `victory precompile` stores driver binaries, keyed by the driver's UUID
     and the translation hash;
   - a run creates pipelines from binaries in µs: no compile, no async
     stand-in draws, no 845 MB cache rewrite;
   - mismatched UUID -> compile as today.
2. **Native-layout texture cache:**
   - after P5 makes an image, `vkCopyImageToMemory` with
     `VK_HOST_IMAGE_COPY_MEMCPY` (the driver's own tiled layout) to a cache
     file, keyed by (provenance, description, `optimalTilingLayoutUUID`);
   - next run: `vkCopyMemoryToImage` with `MEMCPY` straight from an `mmap` of
     the file, with no detile and no decode;
   - only for textures with DirectStorage provenance;
   - a budget on disk;
   - invalid when the UUID changes.
3. **GDeflate re-pack** (only if P0/P7 show zlib CPU time dominating):
   - a one-time pass transcodes the title's zlib streams to GDeflate into a
     side cache keyed by (file, offset, size, hash);
   - DirectStorage then uses `VK_EXT_memory_decompression`: file -> staging ->
     GPU decompress -> VRAM destination, with zero CPU decode;
   - costs disk roughly equal to the compressed packs, rebuilt per game update.
4. **Texture warm list:**
   - record which textures were wanted in the first N seconds;
   - next boot, make them (from 2. if cached) before the title asks.

## 18. P12: side wins this hardware gives (independent, small)

- **`VK_KHR_device_fault` tooling:** done in P0.
- **`fragmentShaderBarycentric = true`:** the 207 "interpolation with computed
  barycentrics" refusals [measured, `ec6ceba1`] can be translated.
- **`VK_EXT_shader_object`:** compile stages separately, no pipeline linking.
  It removes most async-compile stand-in draws; compare against GPL plus
  pipeline binaries before choosing.
- **`VK_EXT_mesh_shader`:** the mesh pipelines refused as "no vertex or pixel
  stage".
- **`VK_EXT_device_generated_commands`:** `ExecuteIndirect` without CPU
  replay, if indirect paths show in profiles.

## 19. Switches

| switch | phase | 0 / off means |
|---|---|---|
| `VICTORY_DESC_HEAP` | P1 | descriptor buffer + stamping (today) |
| `VICTORY_WC_IN_VRAM` | P2 | WC memory in RAM + imports (today) |
| `VICTORY_PHYS_IMPORT` | P3 | per-mapping imports (today) |
| `VICTORY_IMAGE_BLOCKS` | P4 | dedicated allocation per image |
| `VICTORY_TEX_LAZY` | P5 | images made when descriptors are written (on a worker) |
| `VICTORY_TEX_GPU_DETILE` | P5 | CPU `linear_mip0` + `hostImageCopy` |
| `VICTORY_VRAM_BUDGET_MB` | P6 | driver budget |
| `VICTORY_TEX_SPARSE` | P6 | dense images only |
| `VICTORY_DSTORAGE_GPU` | P7 | CPU decode into title memory |
| `VICTORY_PIPELINE_BINARIES` | P11 | pipeline cache as today |
| `VICTORY_HEAP_DEFER` | exists (`953d19c8`) | superseded by P5; remove after it |
| `VICTORY_CAPS_MASK` | §2.1 | (unset) = every feature the device has; `<feature,...>` or `pascal` hides them so fallbacks run here |

## 20. Measurement protocol (every phase)

- **Data dirs:** a saved-profile copy of `~/.cache/victory/data` per run,
  outside the repo; a fresh empty dir for legal-screen checks.
- **Run settings:** `--max-rss 16384`, default pad, `--parallel` <= 2.
- **Builds:** debug and release whenever performance is claimed.
- **Run counts:** >= 4 runs per side for frames, >= 8 for any Xid claim.
- **Pictures:** compare at the same late capture time with `--diff`; never
  compare a capture run with a no-capture run.
- **Xid:** check that a quoted Xid's pid is our own. With P0, read
  `device_fault` instead of guessing.
- **Recording:** numbers go in the commit message and in AGENTS.md "Already
  measured".

## 21. Success criteria

| metric | today | target |
|---|---|---|
| frames, 90 s game load | 2.8k-6.4k, crawl after 10-30 s | presents keep pace with submissions |
| guest threads in our frames | 5 of 5 job threads | 0 |
| host-pointer imports per run | ~8.4k | tens (cached memory only) |
| descriptor work per publish | up to 4.1 s | µs (byte writes) |
| textures made per run | 20k+, eager | only the sampled ones |
| CPU texel work (detile, decode) | all of it | none (GPU) |
| RAM at 60 s | ~9-10 GiB | title CPU working set + < 1.5 GiB of ours; WC memory not in RAM |
| VRAM | 7.2 GB | title WC memory + drawn images + render targets, under budget |
| Xid / driver crashes | 7 of 10 game loads froze (Xid 31) after BAR1 ran out; one session locked the whole card | 0 in >= 8, every fault explained by `device_fault`; never a card-level line |
| last frame | black | the title's picture |

## 22. Open questions (each names who answers it)

1. Are deferred-texture freezes the zero address (H1)? P1/P5.
2. How much title memory is WC, and do textures live in it? P0.
3. Do our own CPU readers touch WC memory, and how often? P0.
4. Does the title alias WC physical pages; does dma-buf aliasing of type-4
   memory work (G3)? P0.
5. Does the title's heap high-water fit 32 MiB, or is the remap table needed?
   P0/P1.
6. Do `VK_EXT_descriptor_heap` image descriptors need `VkImageView` objects?
   G4.
7. Cost of `vkQueueBindSparse` on this driver? P6.
8. Is the black composite frame a loading fade or a stand-in? P5.
9. Who owns the 25 glibc arenas? P10.

## 23. Agent briefs (Sonnet, worktree, no push, no README)

Every brief starts with:
- read AGENTS.md and this PLAN.md; the branch must include main;
- AGENTS.md "The GPU is the user's desktop": `victory-soak gpu-check` before
  any GPU work, stop and report on any refusal or card-level sign, never
  rerun a GPU fault unchanged, one GPU agent at a time;
- `scripts/shell`, `victory-soak` only, `cargo nextest`, `rg`/`fd`, line caps,
  `parking_lot`;
- data dirs outside the repo, `--parallel` <= 2;
- commit each measured step; update AGENTS.md and tick the phase here;
- §2.1: feature-detect through `Caps`, keep the fallback working, measure it
  with `VICTORY_CAPS_MASK` (legal screen identical, masked game load clean).

- **P0:**
  - (a) `device_fault` logging;
  - (b) the counters of §6.1;
  - (c) gates G1-G6 as device tests;
  - (d) the profile runs.
  Report the tables, then stop.
- **P1:** G4 result first; heap size decision (a)/(b); mirror and translator
  change behind `VICTORY_DESC_HEAP`; measure.
- **P2:** G1-G3 results first; WC allocations into placed type-4 blocks; our
  CPU readers moved off; measure RAM, VRAM, frames, title CPU time.
- **P3, P4:** as written; can run alongside P1/P2.
- **P5:** three commits: (a) workers make images with the address always
  valid (H1); (b) GPU detile into block-texel views (G5) with byte-exact
  tests; (c) residency feedback in the translator. Measure after each.
- **P6..P12:** as written, after P5.

## 24. Rendering-feature tooling: lighting, shadows, AO, post, physics (R0-R8, 2026-12-04)

Why: once the game renders, "wrong lighting" in a translator is almost never a
lighting bug. It is a translated instruction, a format, sampler/depth state or a
sync/copy we got wrong, and it shows up passes later (a black square, a NaN
bloom, acne). There is no PC version to compare against, so every tool here
answers **which pass, which draw, which shader went wrong first**, and ground
truth comes from invariants and from a reference interpreter of the ISA, not
from reference screenshots. Rejected: moving risky runs to the Intel iGPU
(user decision, 2026-12-04: the 4090 runs everything, made safe by R0 and R8).

Order: R0 (done) -> R1 -> R2 -> R3 + R4 -> R5 -> R6 (tests, any time) -> R7 -> R8.
Each item: one commit per measured step, status line updated here.

### R0. GPU guard per boot: **DONE** (`7f87b48f`)
`gpu-check` refuses until a reboot after card-level trouble or 2 faulting/
frozen runs in a boot (`gpu_strikes.rs`, ledger `~/.cache/victory/gpu.strikes`);
frozen timelines count; `nvidia-smi` has a 10 s deadline; an unkillable child is
card-level. AGENTS.md "The GPU is the user's desktop" has the incidents.

### R1. Frame-exact determinism (`--frame-step <ms>`, `VICTORY_FRAME_STEP`): **DONE**

`victory-core/src/frame_clock.rs` holds the virtual clock and the present
counter, the soak's `--frame-step` sets `VICTORY_FRAME_STEP`, and `VICTORY_PAD`
takes `f120:A` beside `2.8:A`. The measurement below (3 runs, AE = 0) is still
owed: it needs the card.
- **Problem:** every capture is a different moment (the legal-screen panel row
  in AGENTS.md: pink/black/purple by capture time). TAA, auto-exposure, motion
  blur, AO/SSR denoisers read history; nothing is diffable without this.
- **Design:** the title's clock (QPC/QPF, `GetTickCount64`, `Sleep`, already
  scaled by `VICTORY_SPEED` in `victory-hle/src/linux/w32_base.rs` `speed()`)
  becomes a *virtual* clock that advances by exactly `<ms>` per title present
  (`victory-gpu` present path signals the HLE through a shared atomic frame
  counter). Between presents the clock moves only by tiny monotonic ticks (1 us
  per query) so spin-waits still terminate. `Sleep(n)` returns at once and
  advances nothing (the frame boundary does). Input scripts (`VICTORY_PAD`)
  then key on frame numbers (`f120:A`) as well as seconds.
- **Limits, say so in reports:** thread scheduling and async pipeline compiles
  are still real-time; with `VICTORY_ASYNC_PIPELINES=1` early frames differ.
  For a deterministic capture: `--frame-step 16.667 --screenshot f<N>` with
  async compiles waited for (`=0`) or a warm pipeline cache.
- **Measure:** 3 runs, `--screenshot` at frame N, `compare -metric AE` = 0 on
  the legal screen (today they differ).

### R2. Shader names everywhere: **DONE** (`crates/victory-shaders/src/names.rs`)

`victory shader-names [rpf] [hash...]` builds (or reuses) the table beside the
shader cache and names the hashes given; a run installs the same table on a
thread of its own and every frame-dump pipeline label and refusal prints
`hash(name)`; `cargo xtask shaders` prints the refusals a second way, by the
effect the title names (barycentrics 207, …). The index is a text file stamped
with the archive's length and mtime, so a changed `shaders.rpf` rescans.

**Done, with numbers** (2026-12-04): 25,889 names in the title's archive, built in
116 ms and read from the cache after that. The gate went from **21,513 refusals of
26,503** to **374**, in two steps, and neither was a missing instruction:

1. `victory-spirv`'s `Operands` spill kept only the tail past eight operands, so
   every wide instruction lost its leading words and `spirv-val` refused the
   module (`OpSwitch`'s case literals became its selector). One bug, 20,934
   refusals.
2. `v_interp_p2_f32`'s barycentric operand was recognised by the value in its
   register rather than by the register, so a shader that clears `v0`/`v1` as
   scratch for a branch's lanes and interpolates through them afterwards was
   refused as "computed barycentrics" (`TrailmapDeformData`, 95).

**What is left, and why it is not a translator bug:** `VoxelizeGeneric` (195) is
one `Gs` program duplicated, refused at `s_load_dword s0, s[0:1], 0xb8` because
`S(8)`/`S(9)` -- user-data dwords 0:1, a 40-bit GPU address -- have no root
parameter in the GS record's layout (only immediate samplers at dwords 0..7), so
there is no binding to emit. Deciding what those dwords hold (a CBV root
descriptor as a raw VA, or a descriptor-table base) is a layout-model decision, and
with one GS program in the corpus no gate observation can falsify a guess. Written
down rather than guessed at; `Tracer::address`/`why_no_base`/`high_half`
(`crates/victory-shader/src/resource.rs:625-720`) is where it goes.

Original brief follows.
- `shaders.rpf` SGD5 records carry names (`victory_shaders::sources`,
  `Source::Packed(r).name`, e.g. `PS_IntegrateEnvBRDF_*`,
  `meshlet_culling:CS_BatchCullBatchCSMeshlets`). Build a hash -> name index
  (hash = `victory_core::hash::hash(container bytes)`, the 16-hex form logs use)
  once per `shaders.rpf` (cache file next to the pipeline cache), and print the
  name beside every hash: frame dump, pipeline made/refused lines,
  `report_pipelines`, refusal tables of `victory precompile`/`xtask shaders`.
- **Refusals by effect:** group the 661 refusals (`cargo xtask shaders --strict`:
  barycentrics 207, no program 195, address not from a root parameter/SGPR 125,
  descriptor from computed VGPRs 38, ...) by name prefix, so "which
  effects are missing" is a table, not a reversing job.
- **Measure:** `victory shader-names <rpf> <hash>` answers; the frame dump of a
  legal-screen run names every pass.

### R3. Per-pass dumps (`--pass-dump <frame>`, `VICTORY_PASS_DUMP`)
- For one presented frame (R1 makes it the same frame every run), after each
  pass copy every colour/depth target and every UAV image the pass wrote to a
  host buffer and write `<out>/passes/NNN-<shader name>-<target>.png`:
  depth linearised (reversed-Z aware), normals remapped to 0..1, HDR formats
  tonemapped (Reinhard, plus the raw `.exr`/`.f32` beside it), integer targets
  as false colour; shadow maps/atlases, AO, G-buffer channels split.
- `passes/index.html`: thumbnails in pass order with shader names, formats,
  sizes and the R4 stats, the first NaN highlighted.
- Builds on `victory-gpu/src/frame_dump.rs` (already records passes, draws and
  which pipelines touched the presented target) and the readback path of
  `--screenshot`. Costs a device idle per pass: diagnosis only.
- `--diff` gains per-pass diffs between two runs: first pass that differs.

### R4. NaN/Inf and range probes (`VICTORY_RANGE_PROBE=1`)
- After each pass (or each dispatch with `=dispatch`), a tiny compute shader
  reduces every written target to min/max per channel + NaN count + Inf count
  into a ring buffer read at completion. Report: `first NaN: pass 22
  CS_Bloom_Down (R11G11B10, 4211 px)`, and a per-pass table in `report.txt`.
- Typed-format aware (sRGB, UNORM, UINT skip NaN, depth).
- **Measure:** an injected NaN (`VICTORY_SPIRV_OVERRIDE` with 0/0) is found
  in the right pass.

### R5. Instruction-level differential tests (the biggest lever): **STARTED**

`victory-isa-ref` is on `main`: one wave, EXEC/SCC/VCC, the scalar and vector
integer ALU our translator accepts (including the carry pairs and the whole
compare predicate table), with `run_one`. Writing it found three real bugs
before it had an emitter to compare against: `v_cndmask_b32` had its sources
reversed, a carry cleared every other lane's VCC bit, and `sign_extend(v, 0)`
shifted by 32. The word fuzz and the whole-shader replay below are the next
steps.
- A CPU **reference interpreter** for the RDNA2 subset the translator accepts
  (`victory-shader` IR, one wave, exec mask, SGPR/VGPR/SCC/VCC, LDS), written
  from the ISA manual, never from our emitter. Crate `victory-isa-ref` (pure,
  portable, tests anywhere).
- **Op fuzzing:** for each op the emitter supports, random inputs (incl.
  denormals, NaN, +-0, Inf, f16 edge cases, shift counts >= 32) -> run the
  emitted SPIR-V for that one op as a compute shader -> compare bit-exact (or
  ULP-bounded for transcendental ops, bounds from the ISA doc). Runs on the
  4090 through `scripts/gpu`; the shaders are tiny, bounded, no pointers, so
  they cannot fault. Past bugs this would have caught: `s_cmpk_*` (no SCC
  store), `v_lshl_add_u32` operand order.
- **Whole-shader replay:** with R3's captured inputs, run a title shader on the
  interpreter for a handful of pixels and compare with what the GPU wrote: the
  first mismatching instruction is the bug.
- Priority ops for lighting/post: `v_cubema/sc/tc/id`, `v_*_f16` and packed
  `v_pk_*`, `v_mad_mix*`, `v_frexp*`, `v_ldexp`, `v_rcp/rsq/sqrt/exp/log`
  (precision), `v_med3`, `v_cvt_pk*` (pack/round modes), denorm/round mode
  from `s_setreg`/`s_denorm_mode`, `v_ffbh`, `v_bfe/bfi`, `v_perm_b32`.

### R6. State and format conformance tests (CPU unit tests, no GPU needed)
Each is a translation from D3D12/console state to Vulkan with a table test:
- **Shadows:** depth bias (D3D: UNORM `bias * 2^-24`-style vs float
  `bias * 2^(exp(max z) - 23)`; Vulkan `depthBiasConstantFactor` is
  implementation-scaled, check `VK_EXT_depth_bias_control` for exact
  representation), slope-scaled bias, bias clamp, depth clamp/clip,
  reversed-Z compare ops, viewport `minDepth/maxDepth`, comparison sampler
  `compareOp` mapping, border colours (opaque white for shadow atlases),
  shadow-atlas viewports/scissors.
- **Formats:** R11G11B10_FLOAT, R9G9B9E5, sRGB views of UNORM, typed UAV loads/
  stores per format, D32S8 vs console depth layout, MSAA resolves, BC1-7
  block decode (CPU detile already has tests: extend to every BC format).
- **Samplers:** address modes, mirror-once, LOD bias, min/max LOD, anisotropy,
  gather4 component, texel offsets, min/max reduction filters.
- **Blend:** dual-source, blend factors incl. constant alpha, logic ops,
  per-target write masks.

### R7. Compute features AO / culling / exposure depend on
- **LDS read-modify-writes: already atomic** (`emitter/lds_rmw.rs`, `61aad998`:
  SPIR-V atomics, CAS loop for rsub/inc/dec/mskor/float). Left: R5 tests with
  64 lanes on one address to prove it on the device.
- **Wave size:** console shaders are wave32 or wave64; NVIDIA subgroups are 32.
  Audit `ds_swizzle`, DPP, `v_readlane`, ballot/exec-mask width for wave64
  programs on a 32-wide host (`VICTORY_HOST_WAVE`), with R5 tests per op.
- **Refused compute ops** (`v_movrels/movreld`, `ds_swizzle` patterns,
  `buffer_atomic_umin`, `ds_cmpst_rtn`, `ds_min_u32`): R2 names which effects
  they are.
- **Ray tracing (DXR, `XboxBvhBuilder.dll`): STARTED, CPU side only.**
  The console's one hardware instruction, `image_bvh(64)_intersect_ray`, now
  has a real SPIR-V lowering (`emitter/bvh_node.rs`, `71d2e97`): the slab
  tests and sorting network for a box node, the watertight ray/triangle test
  for a triangle node, kinds 6/7 as all ones, and the node read once through
  the guarded physical address. Behind `VICTORY_BVH_NODE_TEST=1`; off, the
  instruction is refused exactly as before. It validates with `spirv-val`
  from a program shaped like the title's own; it has **not** run on the card.
  Before it can be on by default it needs two things:
  1. **The operand map is assumed.** Which address dword is the pointer, the
     extent, the origin, the direction and its reciprocal is taken from the
     open-source Vulkan compiler's operand order for this instruction (11
     dwords, the count `gfx10::fields::names` gives it). An R3 pass dump of one
     of the 64 traversal programs settles it.
  2. **The other refusals in those programs.** `docs/decisions/0008` lists
     `buffer_load_format_x`, `s_and_saveexec_*`, `v_bfrev_b32`,
     `v_add_lshl_u32`, `s_mulk_i32` and `v_perm_b32` ahead of the node test
     for the programs that carry it, so the node test is not what blocks them.

  The Vulkan side is asked for rather than assumed: `device/ray_tracing.rs`
  (`8038209`) enables `VK_KHR_acceleration_structure`, `VK_KHR_ray_query` and
  `VK_KHR_ray_tracing_pipeline` only when the extension is listed *and* its
  feature bit is true, names them in the device line and the report, and
  `VICTORY_CAPS_MASK=ray_tracing` (or `ray_query`) hides them so the fallback
  is measurable on this card. `VICTORY_BVH_RAY_QUERY` -- in
  `victory-shader`'s emit switches, in the shader cache key, and on the panel
  beside RAY TRACING -- is the switch a ray-query lowering will sit behind;
  it changes no translation yet. RT shadows, reflections and AO are still
  missing, so the report keeps listing the effects whose pipelines need RT.
### R8. Shader safety nets (keep the 4090 alive while all of the above runs)
- **`--gpu-av`:** Khronos validation with GPU-assisted validation
  (`VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT`, buffer-device-address
  checks on): an out-of-range pointer access is reported and *skipped*. Every
  rerun of something that faulted goes through it first. A GPU-AV run is a
  different run (slow): say so in its banner.
- **Breadcrumbs:** `vkCmdWriteBufferMarker2AMD` (NVIDIA exposes
  `VK_AMD_buffer_marker`) or `VK_NV_device_diagnostic_checkpoints`: write
  (submission, pass, dispatch index, pipeline hash) into host-visible memory
  per pass/dispatch. On `GPU TIMELINE FROZEN` the soak reads the last marker
  from the mapping (no device call) and names the dispatch that hung, with its
  R2 name.
- **Pointer sanitizer (`VICTORY_PTR_CHECK=1`):** every `PhysicalStorageBuffer`
  address checked against a small GPU table of imported ranges (sorted
  `(base, len)` pairs, linear scan of at most eight entries -- not a binary
  search: a bounded scan is control flow the emitter can prove structured);
  outside -> zero and bump a counter. The `0x1813d?_00xxxxxx` faults (title
  words read as pointers) are exactly this. Note: `victory-vulkan/src/robust.rs`
  says `robustBufferAccess2` bounds device-address accesses; Vulkan does **not**
  bounds-check `PhysicalStorageBuffer` pointers, so the emitter's clamps must
  never be dropped on that basis.
  - **The host half is now real:** `victory-vulkan/src/sanitize.rs` owns the
    table type (sorted, merged, `MAX_ENTRIES = 8`), its `(base, len)` lookup, the
    34-word encoder of the 136-byte buffer the module's push constant names, and
    the push-constant words. `mirror::import` and `mirror::Mirror::new` register
    every range they import (so a `resource::import_at` range and P3's `phys`
    chunk are both in it) and `Held`/`Mirror` retire it when the address goes
    away. Unit-tested without a device: merge/coalesce order, hit, miss, empty
    table, an address past every range, and a range that ends exactly at the
    address.
  - **Still missing, so the switch is not yet usable end to end:** (a) the
    upload. No site sets a push constant for a draw --
    `stream::Command::PushConstants` has no producer, and
    `pipeline::Layout::from_signature` declares a range only for a title's
    inline blocks, which does not cover `module::pointer_check`'s block -- so a
    `VICTORY_PTR_CHECK=1` module's guard reads an unwritten word and
    `sanitize::table()` + `sanitize::push_constant_words()` are called by
    nobody. (b) three of the four emitter sites: only `guarded_load_u64` is
    wired; `guarded_store_u64`, `buffer_atomic` and `d16`'s load still take the
    null-address test alone.

### Physics
The title's CPU code runs natively (x86-64), so physics bugs come from what we
feed it, not from translated instructions:
- **Time:** `--trace-dt` logs the delta the title derives per frame (from the
  QPC reads between presents); spikes or zeros break integrators. R1 fixes dt.
- **FP state per thread:** MXCSR (FTZ/DAZ, rounding) of every thread we create
  must be what the console's runtime gives a new thread (we already had threads
  inherit the wrong TEB; `xasync::guest_thread`). Check: a probe that reads
  MXCSR at each guest thread start, logged once per value.
- **Thread count / affinity:** what `GetSystemInfo`/`GetLogicalProcessorInformation`/
  `XThreadSetTimeSensitive` answer decides the job system's shape.
- GPU physics (cloth, particles, destruction) is compute: R3-R5 cover it.
