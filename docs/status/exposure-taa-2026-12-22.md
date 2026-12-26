# Exposure, TAA, bloom, final composite (2026-12-22, CPU only)

## Which of the reported faults are still true

| Report (AGENTS.md, 2026-12-14) | Now |
|---|---|
| Lit scene ~1000x dimmer than the sky | Gone. `visual-parity-w141-2026-12-19.md`; w223 at 90 s: sky paraboloid max luma 0.016, lit target 91 % non-black |
| TAA output alternates black / washed out | Never reproduced since (12-19 audit, w141, w223). The w223 frame is coherent. No consecutive-frame capture exists, so it is not ruled out |
| Exposure swing: lux vector `(1,1,8,0.125)` | Open, not proved either way. That vector is what `c112edc0eb599dcb` stores when `lum <= s2` or `lum` is NaN |

Ruled out on the CPU side:

- UAV clears: the list vtable has no `ClearUnorderedAccessView` slot, and w223 logs no unimplemented list slot.
- Sub-view render-target and depth clears carry their mip and layer (`state::clear_target`).
- In-queue ordering: every title `ResourceBarrier` is a full memory barrier.
- History aliasing: w223 has `hazard.stale_image_read` 0, `gpu_written_retired` 0.

## Found: the title's CPU never sees what the GPU renders into a mapped texture

A GPU write lands in a Vulkan image. `Map` answers with the texture's title memory
(`resource.rs map`), which nothing writes. On the console both are the same bytes.

vodka (GPL-3.0, same exe build; `crates/larp-gpu/src/copyback.rs`, read, nothing copied) documents
that the title read-locks, through `Map`, "the exposure value targets, the trail map's byte grids,
the 1k block", a frame after writing them and with no fence; the exposure targets alternate between two.

So our CPU-side exposure reads whatever the memory held at creation. That this causes a visible
fault is **not proved**: no run has counted the Maps.

## Change

`VICTORY_MAP_READBACK=1` (runtime, **default off**, no SPIR-V change, no warm), `list/map_readback.rs`:
a submission that opens a pass on a mapped **1x1** 2D texture (one mip, layer, sample, uncompressed)
ends with `CopyImageToBuffer` into the texture's title memory, and the glyph-refresh shadow of that
image is dropped so the copied bytes are not uploaded back.

Off by default because it writes title memory on a claim taken from another project, and no load has
shown the title reading there.

Not covered: larger textures (trail map grids, the 1k block: they need the console's surface layout),
compute (UAV) writers, and copy destinations.

With the 8-deep submission ring the title may read a value several frames old, not one.

Cost when on: one 16-byte copy per submission that writes such a target. Not measured.

## What to read on the next load (counted with the switch off too)

`counters-*.json`:

- `map_readback.textures`: 1x1 textures the title mapped. 0 = the premise is wrong for this path.
- `map_readback.written`: submissions that render into one.
- `map_readback.copied`, `map_readback.no_place`: with `=1`.

The log names the first eight (`the title mapped a 1x1 texture`).

A/B with `=1`: the exposure over consecutive frames (`--dump-at`), and `PS_ResetExposure`'s target.

## Update 2026-12-26: on by default, through a buffer of our own

- The premise holds. `tex_lock` (rva 0x5121690) passes its 64-byte lock as `Map`'s out pointer, and the exposure
  reader (rva 0xb96aa0) takes mode 1 (read) locks. Every run w310..w325 counts two such textures, written once a frame
  by `PS_CalculateExposure`. With title memory as the answer the CPU always read the memory's first content.
- The copy into title memory is gone: that memory can be a VRAM tile, and the title's read of one waits for the GPU.
  Each read-locked texture now has a host-cached buffer, filled behind each submission that writes it, and the read
  `Map` is answered with the buffer. Nothing waits. The rule is vodka's (`larp-gpu/src/copyback.rs`, GPL-3.0).
- `VICTORY_MAP_READBACK=0` = title memory. CPU-proved only: the design has not run on a device (w236 ran the old copy).
- Read `map_readback.map_buffer` (reads served), `map_readback.copied` (about `written`), and `map_title`, `map_write`,
  `map_no_lock`, `map_offset`, `map_shape`, `full`, `no_buffer` for the Maps of GPU textures that keep title memory.
- Not covered: the water's CPU views (region maps, sets A and B, query targets). The title takes those addresses without
  `Map`; vodka replaces the title's functions for them.

## Translator evidence

`ARCHDIFF_WG` ran with no image comparison: an `image_store` was dropped on both sides, so a
"Match" of an image-writing program compared nothing. `ARCHDIFF_IMAGES=1` (new, `archdiff/wg_images.rs`)
compares 2D stores by coordinate and dmask channel.

One whole workgroup each, host wave 32, seed 7, every image read `(0.25, 0.5, 0.75, 1)`, buffers random.

| Program | Compared | Result |
|---|---|---|
| TAA2 Resolve, UnpackEntityMask, Disocclusion, ComputeShadingChange, FilterShadingChange, SceneColorTemporalResolve (DOF) | 64-512 image stores each | match |
| TAA2 PrepareFrameStats | 128 image stores | match, once the reference converts `d16` loads (it answered 0; ours loads the half) |
| LuminanceMinMax Init / CS / Final | 3, 3, 4 image stores | match |
| ColorDownsample Init / CS | 1 image store each | match |
| ClearHistogram, ComputeSceneHistogram | 512 buffer stores each | match |
| AverageLuminanceFromHistogram | 1 image store | match |
| ComputeLuxCompressionInfo (`c112`) | 4 buffer stores | match |
| Bloom downsample Karis, TAAHistory, OpticalMask | 196, 392, 196 image stores | match |
| ReconstructSurfaces, ComputeLuminanceBilateralGrid | nothing (no 2D store on this input) | **not proved** |

- `ColorDownsampleInit` (3 variables) and `AverageLuminance` (1) read registers before any store. With random
  bits in them (`ARCHDIFF_POISON`, 3 seeds) the stored texels still match.
- `PrepareFrameStats` has no `s_barrier`: on the console one 64-lane wave fills the LDS and then reads it.
  At host wave 32 the halves need a barrier, and the module has one (`OpControlBarrier` after the write
  loop's merge, `lds_barrier.rs`). The simulator's "workgroup read before any store" is the atomic
  and/or pair that writes one half of a dword.

Not run at all: the exposure pixel programs (`PS_ResetExposure`, `PS_CalculateExposure`,
`PS_SetExposurePrevious`), bloom upsample and the pixel Karis, the composites and the TAA spatial upscale.
The whole-workgroup harness takes compute programs only.

So: no translator fault found in the compute chain, on a weak input (constant images, one path).

## Tests

- `cargo nextest run --no-fail-fast -p victory-gpu -p victory-spirv-emit`, after merging `main`
  (572c91f0): 2677 run, 2676 passed, 158 skipped. The failure is
  `list::ei_phase::tests::every_call_is_timed_and_a_slow_one_is_counted_as_a_stall`, a timing assertion in
  code this branch does not touch (alone: 2 of 3 runs pass).
- `cargo clippy` stops on an existing error in `victory-core`, so this branch was not linted.
