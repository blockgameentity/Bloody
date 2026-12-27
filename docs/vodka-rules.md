# vodka per-program rules and code patches: what we do instead

vodka ([skuza-oss/vodka](https://github.com/skuza-oss/vodka), GPL-3.0, a fork of larp, cloned
2026-12-12) fixes programs by hash: `crates/larp-shader/src/emit/by_hash/*.rs` (rules), `code.rs`
(`CODE`, GFX10 words replaced, keyed by code length + FNV-1a) and lowering tables. This file has one
row per rule and per patch with our answer. Hash map: `docs/vodka-map.md`.

**Policy (user, 2026-12-12):** the translator has to be right on its own, with no hand-written
shaders and no per-program rewrites for speed. A vodka rule turns into **general emitter behaviour**
wherever the console semantics can be worked out. A per-program `code_patch` entry is allowed only
when the title's own GFX10 code depends on something about the console that we cannot work out in
general (a correctness fix). Each such entry says below why it could not be general.

Status codes:

- **a**: already handled by us in general.
- **b**: a console-semantics fix we lacked, now ported or pending.
- **c**: specific to vodka's design (DXIL, its split-wave lowering, its D3D12 driver), so nothing
  for us to do.

Evidence tool: `archdiff/tests_vodka.rs`, which runs on the CPU with no device.

- `ARCHDIFF_VODKA=1|<name or hash substring>` runs every program `docs/vodka-map.md` lists through
  a 32-lane host translation plus `spirv-val`. For each program it prints:
  - the cross-half hazards by kind;
  - whether the exact lane plan (`lane_exact.rs`) applies;
  - whether each wave-wide `execz`/`vccz` skip is kept or walked skip-free.
- `ARCHDIFF_VODKA_HZ=1` adds each hazard's instruction.
- `ARCHDIFF_VODKA_AT=<from>:<to>` disassembles a byte range.
- `ARCHDIFF_VODKA_SKIPS=1` runs the skip census over the whole archive.

Results at `b04b761e` + this branch: all 175 mapped programs translate and validate at host wave 32.

## Rendering parity review, 2026-12-16

Compared with [Vodka 0f331e0](https://github.com/skuza-oss/vodka/tree/0f331e0875b1fec4acfb663a098a4d4bd7bc0fdc).
The strict census found all 175 mapped rows and validated their translations on the RTX 4090
feature mask. This checks generated SPIR-V only. The first run exposed a refusal in
`CS_ProjDecalResolve_Scalarized` at 0x23bc because the exact plan removed descriptor branches.
On that specific class of tracking error, translation retries with lane branches intact and all
safety checks enabled. The successful retry still reports split-wave hazards, so it needs
a picture check.
Run the strict check with the local archive and the RTX 4090 feature mask after checking available RAM.

```sh
HEAVY_EXCLUSIVE=1 CARGO_BUILD_JOBS=8 ARCHDIFF_VODKA=1 ARCHDIFF_VODKA_STRICT=1 VICTORY_SPV_FEATURES=1f \
  scripts/heavy nice -n 19 scripts/shell cargo test -p victory-spirv-emit --lib vodka_census -- --nocapture
```

- Vodka's `emit_indices` rejects a whole triangle when one index is invalid. The mesh and compute
  paths now degenerate all three indices together. Following upstream `mesh_pre_cull`,
  each invocation also initializes its allocated primitive slots to (0, 0, 0)
  before any deferred export. A 64-lane simulator test allocates 65 triangles
  over nonzero index memory and checks the unexported slot and both boundaries.
- [Upstream descriptor fixes](https://github.com/skuza-oss/vodka/commit/b3fd722) prompted tests for
  missing committed SRV slots and zero buffer addresses. Those results now request a retry.
  The stamp index already invalidates cached host pointers on import.
- The b45 lightAtlas LUT does carry format 53. Its 4,100-byte view should report 1,025 elements.
  The translator now removes the packed format bits before dividing. View dumps use the actual
  SRV or UAV offset and preserve the packed stride for the replay parser.
- Vodka's sun-tile workaround disables its promoted D3D12 bindings. Its Phase 11 synchronization
  change targets its own split renderer. Neither change maps directly to this Vulkan backend.

### Live checks after the typed buffer fix

The b45 skinned mesh used an R16_UINT view at a device address ending in
`dd2`. Typed loads and atomic updates now include the low address bits in
the field offset before accessing an aligned dword. The simulator checks
three consecutive halfwords against a sentinel prefix. The strict census
passed again on all 175 mapped rows.

In `target/loop/b47` the pipeline queue drained and all 973 requested keys
were built by shutdown. There were 120,442 null binds over the run. At 75 s
the G-buffer shows the characters and street, but large wedges still obscure
the scene at 60 and 90 s. The tiled lighting image has blue stripes at 75 s
and is nearly white at 90 and 105 s. Nonzero coverage alone overstates progress.

The frame dump now includes `post.r0+128` for the composite draw. In b47 the
first four floats were 218.5725, 0.004575142, 8 and 0.125. Compare these
reciprocal pairs across consecutive frames before changing exposure math.
Use `--frame-dump` alongside `--dump-at` for descriptor data, and
`VICTORY_ARGS_SNAPSHOT=1 VICTORY_ARGS_SNAPSHOT_DRAWS=90` for all three
sets of tiled lighting arguments.

The b47 before-draw snapshots include 127 complete sets. Count argument
slots by 16-byte offset from the buffer range start, not draw order. Skin
(29, 59, 89) had nonzero counts in 74, 61, 0 sets and hair (6, 36, 66)
in 65, 59, 0. Both first and second variants were nonempty throughout
frames 8961–8970. A nonzero indirect command still needs tile coverage
and passing depth tests to shade pixels.

In b48 (`--skip-movie 0`), at 125 s, the luminance, reset and composite
snapshots all name the same 5x1 image and have identical bytes. Texel 0
is approximately (209.678, 0.106, 214.719, 1), texel 1 is zero. At 155 s
blue stripes persist with decoding enabled. Mixed Bink and world frames
are now marked separately in the soak report.

Old timed dumps excluded the presented image. The log treated every
offscreen read as a present, so the final percentage could describe the
4K UI layer. For example, b48 frame 10315 presents 0x20001ec0800 in
passes 113 and 115, while pass 114 writes the UI layer at 0x200783c5800.
Use the frame-local `Presented RGB` measurement and `shown.png` in new
timed dumps. A black UI texture alone does not establish a black screen.

### Sampler state on Vulkan

With `VICTORY_SAMPLER_STATE=1`, a sampler with no mip filter allows a quarter
level above the console minimum. Equal limits, as in vodka's D3D12 layer, make
Vulkan use the magnification filter for every footprint.
Plain minimum and maximum filters use Vulkan sampler reduction when the
device enables it. Comparison samplers retain weighted averaging. Mirror
clamp now requires the enabled feature and falls back to mirrored repeat.

The RTX 4090 reported both features and created the plain and comparison
variants under Vulkan validation. Reproduce with `VICTORY_SAMPLER_STATE=1
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test -p victory-vulkan
--lib device_creates_reduction -- --ignored --nocapture`. Cached modules now publish literal sampler
words during both graphics and compute pipeline creation. Plain and
comparison objects have distinct keys even when the comparison is NEVER.
The warm b56 run created 71 samplers, learned 14 literals and reported
zero collisions or pending entries. Both sampler settings still produced
dark frames in b56–b58, so the sampler path remains opt-in.

### Linear writes to sRGB attachments

Vodka (`6a4f304`, `crates/larp-gpu/src/resource.rs`) creates a typeless
resource for an sRGB texture with unordered access and uses a linear UNORM
UAV. Victory keeps the sRGB attachment and uses a compatible linear view
of the same mutable Vulkan image. Only the linear view needs storage support.

In c16 the hair resolve (`5ec293de`, table 1 slot 12) had descriptor slot
zero. In c17 all 621,441 visible strand pixels across three images carried
material 6. The capture test `visible_strands_have_hair_material` compares
the visibility and albedo images independently of the CPU tile classifier.

### Reading a writable image

A stamped UAV has one slot number. The translator uses Set 1 for
`OpImageFetch` and Set 2 for `OpImageWrite`. Both slots now refer to the
same image and mip in GENERAL layout. A shared allocator protects sampled
textures from collisions with these pairs. Retirement clears both views
before returning a slot. `VICTORY_UAV_READ_ALIAS=0` restores separate rings.

For a draw-local check, set
`VICTORY_DUMP_IMAGES=ps_stars:rt0,4de1ae2668d2d882:6,PS_DistantLights:rt0`.
Check the frame and Vulkan image in `images/index.txt` before comparing raw
FP16 data. In b60, HDR writes went to storage slot 3 while sampled slot 3
held an unrelated alpha texture. At 55 s, the fraction of sampled pixels
with mean RGB above 0.01 fell from 23.32% to 1.90% across
`CS_ApplyCombinedDeferred`. With paired slots in b61 at 55 s it went from
2.79% to 2.80%. Those are within-frame comparisons sampled every 67 pixels.
The scene varies between runs and final exposure remains unstable.

The default b63 warm built 3,245 pipelines with zero refusals. No compute
bind waited for compilation during the run. In frames 5580 and 5614 the
fraction above 0.01 stayed at 1.40% and 0.57% respectively across the
dispatch. Most pixels were already dark at the stars draw. The 85 s dump
spans two frames, so it cannot establish a before/after pair. Check the
presented key as well as the frame number when comparing an upscaled image
with `shown.png`. At 70 s the keys differ. Leave `VICTORY_SAMPLER_STATE`
unset for the default warm. An explicit `0` selects a separate SPIR-V cache.

### Separating movie overlays from world rendering

With `--skip-movie all`, the Bink player can submit a conversion draw even
though it never decoded the YUV planes. The renderer now skips those
`PS_Bink*` draws when the player confirms that all movies are disabled.
Normal playback and playlists with looping movies keep their conversion
draws. Decoded video uploads still need separate verification.

The blue stripes disappeared in all four b71 captures. The binary store
loaded 2,061 pipelines and compiled none. At 85 s the image still had a
horizontal wedge and bright bloom. The HDR target reached 65,280 in red
before presentation. Check the reused targets in `passes.md` before
attributing an end-of-frame image to its first draw.

The b68 CPU sample covered 16,292 primitives across 174 workgroups with
no missing reads. All 74 primitives touching a far vertex clipped to zero
area. The largest clipped triangle covered 1.60% of the viewport. This
sample does not establish the cause of the wedge in a different frame.

### HDR peaks at the emissive material draw

In b72 frame 4702, the G-buffer and the draw-local HDR snapshot after
`PS_SSSResolve` agree on pixel coordinates. Of 17,277 pixels with finite
red at least 57,344, all had material ID 4 in the low five bits of RT0
alpha (17,248 bytes of 4 and 29 of 36). The peaks line up with windows.

To isolate the writer, use `VICTORY_DUMP_IMAGES_FRAMES=1` and
`VICTORY_DUMP_IMAGES=4c0d189a10266e1e:rt0,e9fcae9326c3e9bf:rt0,135e925c2acdf721:rt0,edcdace060c6f5d6:rt0,PS_SSSResolve:rt0`.
In b73 frame 7760, the red maximum was 29.03125 after the ordinary
emissive draw. Immediately after `TL_PS_NoDir_PBR_MATERIAL_EMISSIVE`
(`135e925c2acdf721`), 61,995 red samples were exactly 65,280. Both copies
used the same Vulkan image. Frame 7719 also gained 331 samples at or
above 57,344 in this draw. The 79 s presentation dump was frame 7759,
so its exposure cannot be paired with frame 7760. Check the draw's own
inputs before changing exposure or clamping emissive output.

### Packed emissive color correction

The native program loads table 0 slot 158 at PC `0x184`, scales its four
UNORM components by 255 at `0x514..0x534`, and packs them into a dword
with four `v_cvt_pk_u8_f32` instructions. The instruction rounds a float in
byte units to nearest even and saturates to 0..255. The old emitter scaled
it again, so any source with four nonzero bytes became `0xffffffff`.
The shader masks each mantissa with 510 and uses the top five bits for
the exponent. That gives `510 * 2^(31 - 24) = 65,280` for all three colors.
The emitter and CPU reference now preserve byte units. The regression
test reconstructs `0x68204182` through the full multiply and pack sequence.

In b74, `VICTORY_DUMP_IMAGES=e9fcae9326c3e9bf:rt0,135e925c2acdf721:rt0+158+73,PS_SSSResolve:rt0`
captured zero red samples at or above 57,344 on the NoDir draw in all four
frames. In frame 7415, pixel (108, 673) had source `0xd9151f35`. Its
decoded RGB and the GPU result were both (2464, 1136, 544). No exposure
or bloom adjustments were made. Frame 7443 still presented black despite
50.41% nonzero RGB in the composite target at pass 139. Pass 152 was a
separate 3840x2160 image with zero RGB and opaque alpha.

### Cutscene movies (2026-12-27)

The opening cutscene opens movies of its own. With `--skip-movie all` their
conversion draws are left out and their surface is cleared to transparent, so
what lies behind them is shown. At 0-7 s that is a card with the constant
albedo (0, 255, 18) over all of G-buffer RT0 (w400 at-w0.4, at-w4.2). A movie
of 217 frames (7.23 s) opens with the shot in all six runs w400..w410. Movies
of 127, 256, 84 and 85 frames open 4-6 s before the empty sky shots at 22, 38
and 64 s; that they belong to those shots is inferred.

`--skip-movie boot` skips the first movie only (the boot logo). A timed dump
waits while a movie is shown: set `VICTORY_DUMP_AT_MOVIE_CAP_S=0` with it.
Decoded video has not been checked on a picture of this title yet.

w418 is the first run that played them. The DLL decodes on the CPU and the
planes arrived; the quad was drawn wrong. `VS_Bink` (`3dd54c557d5b49aa`)
declares position, uv, colour, the 24-byte vertex holds position, colour, uv,
and its pipeline states no input elements. We read the colour at byte 20, the
uv's v: 1.0f as RGBA8 is (0, 0, 0.5, 0.25). The movie was thus multiplied by
blue and blended at up to 25 %, and sampled along its left column only.
Fixed by `pipeline/vertex_fit.rs` (`VICTORY_VERTEX_FIT=0` = old).

### Opaque overlays from skipped movies

In b76 frame 8197, skipping the Bink conversion left its initialized
2560x1440 sRGB output opaque black. The source of `ps_srgb_write` was
that same image (key `0x200baa62000`). Its 3840x2160 UI output and the
final `default_ps_tex` draw both had zero RGB and alpha 1 everywhere.

With `--skip-movie all`, a skipped movie quad now clears the conversion
surface to transparent black. The check requires a single sRGB color
attachment without depth and three R8 planes in the conversion table.
In b77 frames 6254 and 6274 the conversion and UI both had zero alpha,
and the final draw retained scene color. Frame 6298 used a 512x512
surface for the same 2560x1440 planes and stayed opaque. The check now
compares chroma dimensions to luma and allows downscaled output.

With movie-frame deferral disabled, all ten b78 screenshots contained
scene color. Frame 6093 confirmed zero alpha on the 512x512 output.
The UI sampled a different, opaque 2560x1440 image that frame. The
draw-local final target (`0x2000c001000`) was black while the presented
buffer (`0x2000c000800`) contained color. Match the image handles as
well as the frame labels before concluding a black draw was presented.

The horizontal streak in b77 frame 6281 is present in G-buffer pass 10.
All 144,000 pixels in the 960x150 rectangle at (1250, 530) have material
ID 29 (skin). This artifact precedes lighting and UI composition.

### Horizontal skin streaks

The streak was already present at the first sampled `MSNC_VS_TransformSkinD`
draws in b79. In b80, compare the draw-local RT0 raw images at 49 and 58 s
using `(alpha & 31) == 29`. Both rounds captured the character's body on
`44b57380d8c21435` (`MS_VS_PedTransformPreSkinD`) with `7620bbb6b693aec1`
(`PS_DeferredPedTexturedNC`). In frame 7367 the widest skin row went from
527 to 1,190 pixels. In frame 7376 it went from 399 to 2,502 pixels, and
137 rows exceeded 1,920 pixels. The latter image shows strips running from
the character's shoulders to the screen edge. Each snapshot is the first
match for its shader in that round. Intervening draws are still possible.

The mesh census reports clipped horizontal span alongside projected area.
Set `CENSUS_MESH=44b57380d8c21435` and raise `CENSUS_GROUPS` to cover the
entire draw. A triangle spanning at least half the viewport is reported even
when its area is below 5%. This is diagnostic only and never culls geometry.

In b82 frame 8810, the snapshot at `7620bbb6` already contained 2,952,328
skin pixels. All three of its indirect draws had zero groups in both the
submission records and the frame-end bytes (`CENSUS_POST_ARGS=1` with
`CENSUS_MESH` compares them). The snapshot alone cannot identify the writer.

Submission 60 command 280, mesh `2eb961c49a94f0ba`, reproduced a triangle
covering 20.69% of the viewport in the CPU simulator with zero missing reads.
Its indices were 30, 32, 31. To trace a vertex, run `capture_skin_positions`
with `ARCHDIFF_DRAW=1 ARCHDIFF_GROUPS=1 ARCHDIFF_TRACE=1 ARCHDIFF_TRACE_VALUES=1`,
that mesh hash in `ARCHDIFF_MESH`, a file in `ARCHDIFF_TRACE_OUT` and the
vertex number in `ARCHDIFF_TRACE_LANE`.

The draw record at +84 contained `0x61024a72`. Following the layout in
vodka's `ped_mesh_common.hlsli`, the current positions start at table 0
slot 84 plus `0x24a720 + 32`, with 12 bytes per vertex. The trace confirmed
that vertex 31 read `0xd2760076` for X and vertex 32 read `0xd482d489` for Y.
Both values were already extreme before projection. Inspect the buffer with
`capture_skin` and `ARCHDIFF_PALETTE_AT=0xa80 ARCHDIFF_VIEW_OFFSET=0x24a720`.
The 4,238-vertex range contains another allocation header at offset
`0x24eea0`, inside its positions. The next two headers at `0x25b190` and
`0x25c640` exactly follow 1,781 and 188 records of 28 bytes, aligned to 16.
With `ARCHDIFF_KEPT=after`, the original header is gone and the same draw
has zero extreme positions. Frame-end data cannot establish which bytes the
GPU read. Check the producer and draw on the GPU before changing skin math.

### Isolating a G-buffer writer

Use `VICTORY_DUMP_IMAGES=2eb961c49a94f0ba:rt0pair,44b57380d8c21435:rt0pair`
with `VICTORY_DUMP_IMAGES_REPEAT=8 VICTORY_DUMP_IMAGES_FRAMES=1` for up to eight
pairs per shader per round. Each `rt0` file is followed by its own `rt0-before`
file. Compare these two files, since other draws can run between matches.
The index counts changed pixels and the most changed pixels on any row.
An equal write is invisible to this test.

For these pre-skinned meshes, `VICTORY_DUMP_IMAGE_PRESKIN=1` saves the draw
record and up to 1 MiB starting at the selected allocation in `constants/`.
The index compares CPU and GPU selectors at +84 before interpreting the
window. For float positions it counts non-finite components or magnitudes
above 512 as suspect vertices, excluding the three-word kill sentinel.
This threshold is diagnostic only. The renderer never rejects a vertex on
that basis. A missing header alone does not establish that a draw ran.

In b100 frame 7144, the 2,912,067 skin pixels at snapshot 008 were already
in 009, its before-image. Across 16 pairs in that round only one pixel
changed. The ten pairs in frame 7165 changed up to 90,851 pixels per draw
and added no skin pixels. The two selected mesh hashes did not produce the
large streak in these samples. Other shaders between matches still need
to be checked.

## Rules (`by_hash/*.rs`)

| vodka rule | what theirs does | ours | status | evidence |
|---|---|---|---|---|
| `stripped_gone` (66 programs, e.g. `CS_Tree_BatchCull`) | keeps the title's `s_cbranch_execz` skips that their lowering would strip | Structurisation is per lane: a mask skip becomes a per-lane branch, and a lane outside EXEC still takes it (`structure/mod.rs` `mask_skip`). Skips are walked skip-free only under the exact plan, and only where that is the console's own semantics. | a | `vodka_census`: `CS_Tree_BatchCull` e72257eabafce4b8 and `_ImposterOnly` 2bca053e5ead6444 keep all their skips ("kept"). `vodka_skip_census` over the archive: 425 wave64 64-thread programs with a collective, 141 on the exact plan, 0 with a loop or a scalar store inside a skip-free region. |
| `idle_lds_reads` (46) | bounds LDS reads of lanes outside EXEC | General: the LDS index is bounded inside the declared array (`c12c7c07`), and with `VICTORY_LDS_EXACT` (default) a read past the allocation returns 0 | a | `c12c7c07`, `lds_size.rs` |
| `swizzle_exec` (table) | `ds_swizzle`/`ds_bpermute` read 0 from a source lane outside EXEC | General, `VICTORY_SWIZZLE_EXEC` (on by default) | a | `9123f6c0`, `archdiff/tests_swizzle.rs` |
| `unread` edges (table: `CS_RaytracingResolve` x7, `CS_PrescalarizeLightLoop`) | their structuriser refused join edges whose values nothing reads | Ours translates them unchanged | c | `vodka_census` rows: tr ok |
| `chosen_samplers` (47) | treats a sampler the branch picks from literal S#s as the S# itself | General: `VICTORY_SAMPLER_STATE=1` (host Set 1 sampler array + `sampler_pick.rs`). A hash list would not work because the host side has to change too. | b (ported, off) | `8dc0a389`; all 40 of their programs validate. The warm b56–b58 runs did not establish a consistent visual improvement. |
| `bounded_scalar_reads` (Gaussian decoration blur) | out-of-range scalar buffer reads return zero | `VICTORY_SMEM_BOUNDS=whole` by default, `exact` for individual dwords across a view boundary | b (ported) | `smem_bounds.rs`, `archdiff/tests_bounded.rs` |
| `counted_views` (`CS_MinTimestepReduce` f85a2c1918c69d74) | dword 2 of a buffer view loaded from table `+0` is its record count, so `s_cmp_eq_u32 s2, 0` exits on an empty view | **General now**: `VICTORY_COUNTED_VIEWS` (on unless `0`, keyed). Any 4-dword scalar load from the start of a table slot carrying our view tag gets console `num_records` in dword 2: `+12 size / decoded +24 stride` for a stride in 1..=2048, else the size. A null view stamps size 0. Before, dword 2 was the record's generation, never 0, so empty-view exits never fired and buffer `GetDimensions` returned a generation. | b (ported, default on) | `emitter/counted_views.rs`. `tests_counted_views.rs` runs on the interpreter: empty view takes the exit (old reading does not), structured view counts elements, raw/texel views count bytes or texels, untagged slot unchanged. 175 of 175 mapped programs still translate and validate. Not covered: this program also reads image width/height bits straight from a T# (`s9`/`s10`/`s11` at 0x7c-0xa8); our image record has no such fields (see "Open"). |
| `own_barriers` (`CS_CollectTriangles_Meshlets`, `BuildProjDecalTrail*`) | their per-program barrier placement for 1024-thread groups | Ours translates both. The append idiom (`s_ff1` + `mbcnt` + `ds_add_rtn` on dword 1) is correct per host half: each kept triangle still gets its own slot, in a different order among waves, which vodka's own comment allows. The other LDS traffic is atomics or behind the title's barriers. | a | `vodka_census` rows: tr ok (CollectTriangles 32 KiB LDS; BuildProjDecalTrail on the state machine) |
| `exchanged_adds` (`CS_BeginUpdate` b3bb432f8a0102ab) | rewrites an LDS `atomicrmw add` of a negated operand because NVIDIA's **D3D12** driver refused the pipeline (0x8007000E) | Ours emits a SPIR-V atomic (`lds_rmw.rs`, with a CAS fallback). That driver refusal is a DXIL/D3D12 matter, and no Vulkan run has logged it. | c | `vodka_census`: tr ok; no run log names b3bb |
| `half_wave_lds` (`CS_IrradianceCache_IntegrateIrradianceSH` 4aca98a22d97d995) | proves one LDS reduction needs no barrier because every lane of each round is below 32 | Ours emits the title's code per lane. Every reading and writing lane of each round (K = 32..2, then lane 0) is in host subgroup 0, so the order the console has is the order we have. The rule exists for vodka's "halves meet" lowering. | c | disassembly 0x1114-0x2760 (`ARCHDIFF_VODKA_AT`) |
| `batched_lane_reads` (same program) | 27 x `v_readlane_b32 s, v, 0` done in 2 barriers instead of 54 | A speed rule for their exchange form, so it is not ported (policy: no per-program speed rules). The general path is the exact lane plan (`lane_exact.rs`), which exchanges cross-half reads wherever its graph conditions hold. Under `VICTORY_LANE_EXACT=all` this program is "exact" (skip-free, no loop, no scalar store). | c (general alternative: `VICTORY_LANE_EXACT=all`) | `ARCHDIFF_VODKA_HZ=1`: 31 readlane (27 of lane 0 at 0x2878-0x2a3c, 4 after cross-row min reductions), 3 readfirstlane (addresses from the loop counter v45) |
| `alike` (IntegrateIrradianceSH, `CS_IrradianceCache_Shade`, `_ShadeSecondary`) | asserts that some `v_readfirstlane_b32` values are the same in every lane | The general form is our uniformity analysis (`split_hazard`'s `uniform`). It already clears the scalar-made ones. The 3 left read addresses built from a loop counter through a phi ("input or phi"), which the analysis cannot follow yet. | b (general extension pending) | census hazard lists. A loop-counter-through-phi uniformity rule would clear them for every program. |
| `ordered_views` (10 builds of `PS_PedTexturedCutOutTint_Zero`) | rasterizer-ordered UAVs | `DB_SHADER_CONTROL` bit 16 selects pixel interlock for the entire invocation on supported devices | b (ported) | `interlock.rs`, `tests_interlock.rs` |
| `whole` (151 programs: `WaveWide`, `LanePairs`, `ConsoleBranches`, `WaveWideMade`, `LocalWaves`) | their per-program choice of a wave64-on-wave32 form | The general equivalent is the exact plan, chosen by program shape (`lane_exact::exact_wanted`). The default includes loops with narrow exchange regions. `VICTORY_LANE_EXACT=all` gives it to every 64-thread program with a collective. | a/b (general, wider coverage behind a switch) | `VICTORY_LANE_EXACT=all ARCHDIFF_VODKA=whole`: 34 of 34 rows; every 64-thread one is "exact" with 0 loops/scalar stores in skip-free regions (e.g. `CS_IrradianceCache_Shade`, `CS_Gather`, `TV_Tiled_LocalLights`, `CS_GenerateShaderBinOffsets` fc788bafe4e1a25e with only 2 lane-count hazards left). The tiled shadows (128/256 threads) keep their skips. `CS_ProjDecalResolve_Scalarized` 05f9df04655dd2d4 uses the descriptor-branch retry. **Live A/B wanted.** |

### Tiled-lighting chain and general rules (vodka HEAD 1891845, 2026-12-13; full notes in the session's `vodka-lighting.md`)

| vodka rule | what theirs does | ours | status | evidence |
|---|---|---|---|---|
| `replace:compute` `CS_GenerateMaterialMasks` f0c91b4d (ours 8a807bf7) | speed rewrite; writes the class twin `matClass/65535` (`+30/+60/+90` for wet/water/env when `cb5696+0x3c & 2`), sky store 1.0 when `depth == 0` or the tile flag image (read only if `cb+0x9d8 != 0`) is set | the title's own code, translated; same outputs | a | `mm-bits.md`: archdiff native == translated, alphas 0..0.99 |
| `replace:vertex` x4 `VS_TiledLighting` | zero-GS rectangle expansion; culled tile = `position.xy` NaN, `z = d * 0x37800080` | the title's VS translated, rect expansion in `rect_gs.rs`; same z and NaN cull | a | `class29.md` / `depth_class_tests.rs` |
| depth + stencil twin (`resource.rs` `Twin`, `host.rs` `record_plane_pass`, `PLANE_STEPS`) | the D16/S8 class resource the compute pass writes as UAV gets an R16 (depth) and an R8 (stencil) colour twin, copied at the UAV barrier; the depth plane is redrawn from the twin as `float(step) * asfloat(0x37800080)`; TL draws with depth EQUAL against it | `target/depth_twin.rs` + `victory-vulkan/depth_copy.rs` `Steps16`, same constant, same sync points | a | `twin-depth.md`: separate images, equal arithmetic |
| `formatviews.rs`, `resource::alias_of` (R32_UINT written, R9G9B9E5 read through a placed view) | the placed view is a view of the written texture (also multi-level, array and volume ones) | `hazard::written_alias` / `placed_owner` (needs the writer's Storage bind to have happened) | a | `lit-empty.md` (3 TL E5 inputs alias their writers); watch `hazard.placed_view_aliased` |
| `indirect.rs` `OVER`/`BOUNDED` ("indirect lighting dispatch limit to cover native 4K") | splits dispatches above D3D12's 65535 groups per dimension | not needed: our clamp keeps 2^31-1 x 65535 x 65535, 4M total (`indirect_clamp/tests.rs`) | c | |
| `lower.rs` `Lower::med3` | `v_med3_f32` with a NaN operand returns `v_min3_f32` (ISA pseudo-code) | **now ported** as `VICTORY_NAN_MINMAX` (default on, `=0` old; keyed; `emitter/trans.rs`; `victory-isa-ref` `VMed3F32`) | b (ported, default on; needs a re-warm) | `differential_vector_high_risk_opcodes` passes, fails with `=0`; `tests_float::float_median_of_three` |
| `shader.rs` `USER_ZERO` (LarpCity #2811, NVIDIA) | every user-data row read of a graphics stage adds a host zero so the driver cannot return a stale constant-bank value (black/flashing objects, mesh pipelines) | root constants come from the per-draw parameter slice (storage buffer, `root_constants.rs`), another mechanism; not ported | c (A/B idea: make the slice index non-constant if mesh pipelines still draw black) | |
| launcher: `Ray Tracing: Off` removed ("RT Off causes broken indoor lighting and blown-out bloom") | the title relies on RTGI/RT reflections | our runs b13..b28d used `VICTORY_RAYTRACING=off` (title-code patch + RT shaders skipped); default is `on`, but the BVH builder is off, so RT consumers miss | open | A/B RT on vs off and count the non-zero texels of the three E5 TL inputs |
| `larp-game/src/hooks.rs` `turn_limit` (SASKOMANDO's launcher, GPL-3.0) | the title treats a frame whose camera turned faster than a tunable (degrees a second) as a camera cut, so reprojecting passes lose their motion vectors in quick mouse turns; the `ja` at +0x8752d4 becomes `nop`s | ported as a title patch checked by hash (`victory-loader/src/turn_limit.rs`), **`VICTORY_TURN_LIMIT=0` takes the limit out; default = the title's own code**, no warm | open | compare a fast turn with and without it; it also lengthens motion blur there |
| no `SignedZeroInfNanPreserve` in our SPIR-V (their `strict_fp_insts`, `v_mul_legacy` guards) | keep NaN/Inf/0*Inf as the console | `SignedZeroInfNanPreserve` on the entry points (`float_controls.rs`, `VICTORY_INFNAN_PRESERVE`, `9cefdaf3`); the earlier "not emitted" here was stale | a | `rg SignedZeroInfNanPreserve crates` |

## Code patches (`CODE`, 28 entries)

Ported entries live in `crates/victory-shader/src/code_patch.rs` and its submodules
(`VICTORY_CODE_PATCH`: `0` off, `all` adds the opt-in ones). `crates/victory-shaders/tests/code_patch.rs`
checks every `was` word against the archive and validates the patched translation.

| vodka entry | program | ours | status | why it is not a general rule |
|---|---|---|---|---|
| `0x89a2_528d_b866_59d0` | `meshlet_tessellation:CS_CalcChunkOffsets` 9881dad7309f821a: stores the mesh record `(x, 0, 0)` | ported (`630ae2b3`), default | b | A console mesh dispatch has one dimension, so `(x, 0, 0)` means x groups there; on the host it means 0. **A general rule exists:** treat every indirect mesh record as `(x, 1, 1)` in the indirect pass (`victory-vulkan/src/indirect_clamp`, a precompiled GLSL shader whose 64-byte push block is full). Not done here (needs the shader rebuilt plus a mesh-vs-dispatch flag; every other writer the patch's comment names already stores `(x, 1, 1)`). Until then the patch stays and is a correctness fix. **Follow-up:** move it into the clamp pass and drop the patch. |
| `0xbb0a_7864_d480_5479`, `0xd18d_1f34_9527_02ae` | `CS_DefragHeap_ComputeRelocations` (two builds): a scan that needs one 64-lane wave | ported (`e91e6bf1`), 32-lane hosts only | b | The scan walks blocks with wave 0's 64 lanes as one unit, through LDS, inside a loop. The exact plan cannot exchange inside a loop, and without the rule the program is refused at wave 32 (`v_readlane_b32 of lane 63`, test `the_defrag_scan_is_refused_at_wave_32_without_its_rule`). A general form would be a loop-capable cross-half exchange (the rendezvous form, `VICTORY_LANE_XCHG=rendezvous`), which is not proven safe. |
| `0xdd96_..`, `0x8ea4_..` (x2), `0x19f9_..` (x2), `0x3167_..` (x2) | water `CS_TransmissionVolumetrics*`: thread 0 alone writes the tile's LDS min/max identities, even when it is a dry pixel outside EXEC | ported (`a532a575`), default | b | This is the title's own latent bug. When thread 0 is dry, nobody writes the identities: the console reads stale LDS left by an earlier group, and we read zero, which is the wrong identity for the min. The visible result is black 16x16 blocks along the waterline. No general rule can reproduce stale LDS contents. The patch makes every lane store the same constants (valid console code, same result where thread 0 is water). |
| `0x377a_8d97_4fb8_631f` (x2) | `TV_GenerateTiles` 1104342644cb7aa0: the tile-list allocation's elected lane | ported, **opt-in**, not recommended | c | Fixes vodka's split-wave lowering. Ours runs the election and the `v_readfirstlane` over the whole console wave in general (the program is exact under `=all`). Kept only as `VICTORY_CODE_PATCH=all`; a candidate for removal. |
| `0x8ea4_..` (third entry) | `TV_Tiled_LocalLights` 75e5d4a9ba704312: a light-bit loop that carries its bits through `v_readfirstlane` | ported, **opt-in**, not recommended | c | Same as above: a fault of vodka's lowering that ours does not have. |
| `0xc0b5_..` .. `0x3865_..` (10) | `PS_PedTexturedCutOutTint_Zero` x10: the POPS wait (collision wave id in s18, `src_pops_exiting_wave_id`) | ported (`85d211bc`), default | b | The host has neither hardware value. Without the patch the wait loop runs to the loop bound. A general rule would be: "`LOAD_COLLISION_WAVEID` → s18 = the no-overlap id, operand 239 = 1", which is exactly what the patch's words encode. These 10 builds are the only programs with that RSRC2 bit, so a general emitter rule and the patch cover the same set. The proper general fix is fragment interlock (`ordered_views` above), which would replace this patch. |
| `0x38bf_6bf8_a176_2414` | `VS_WaterResolveTiled_Variant` 3310e46021bf3bd7: `v_cmp_lt_u32 vcc, 2, v3` at 0x1cc then `v_cndmask_b32 v0, v0, v7, vcc` at 0x1d8 | not ported | c | Their translation rebuilt vcc at 0x1cc from earlier mask tests (a chain of i1 selects), and the host ran it as false. Ours keeps the compare's own per-lane bit (a `Lane` atom in the structured form, read by `v_cndmask`). The title's code needs no change. |
| `0xa936_ffd2_ae90_59be` | `PS_VoxelizeVisiblity` (3 builds): `v56` lanes used as a park for scalars | not ported | c | It was their refusal ("an opaque lane mask" at a join). Ours translates all three (`vodka_census`). |
| `0x40c3_10aa_bce1_82f4` (x2), `0x342a_9848_c7dc_1377` (x2) | `CS_TraceShadowRays_ScreenSpaceOnlyFullRes` eb9a057a81d18c42 / `_Checkerboard` e6ac855a4cddb16d: shift a stored value for their shadow atlas layout | not ported | c | These encode their own atlas layout, matching their hand-written HLSL replacements of the atlas readers. We keep the console's layout. |
| `by_hash.rs` invalid-ray rejection (TibixDev, iceboerg00/larp-amd #720) | `sr_denoising:CS_TemporalResolve2_Water` 220dec4770fa2d94: the two fallback 5-tap searches take the radiance of rays whose ID has bit 29 (invalid) | ported as our own GFX10 detour (`code_patch/water_reject.rs`), **`VICTORY_WATER_REJECT`, default on since 2026-12-26 (`=0` = the title's code)**, CPU-proved only: the detour's registers are dead at all ten loads and its table pointer is the program's own (`victory-shaders/tests/code_patch.rs`); the whole program was not proved in archdiff (the stock program already differs there from the reference, and every texel it writes is 0) | b | The console's own code has this fault (the centre and guided taps test the bit, these ten loads do not), so it is an improvement on the console, not a translation fix. |
| the same program's coordinate, history and store words (Nerr/larp-nerr f73e22b, aqu1nex #533, PoolBoyVI #1285) | `CS_TemporalResolve2_Water` with reflections traced at full resolution | not ported | c | At half resolution, the console's setting, they compute what the title's words compute; the faults need full-resolution tracing, plus vodka's redirected dispatch record. |

## Open, found on the way

- **T# fields read as numbers**: done (`VICTORY_TSHARP_FIELDS`, `emitter/tsharp.rs`), see "Translation-semantics items" at the end.
- **Mesh records as one dimension**: the general rule exists as `VICTORY_MESH_ONE_DIM=1` (opt-in, indirect clamp pass), see the same section.

## G-buffer and surface programs (`PS_DeferredTextured*`, `PS_TexturedDeferred*`, `PS_TexturedLit*`, ped PS, `MS_VS_PedTransformPreSkinD`, hair)

Source: vodka `shaders/replace/{43e24028d4a1faef,43fc2af1f70920f1,2d0cace65bc05bb2}.pixel.hlsl` (headers + bodies, read as a
spec of the console program), `ped_mesh_common.hlsli`, `prop_foliage_gbuffer.hlsli`, `larp-shader/src/emit/interphigh.rs`.
Census: `ARCHDIFF_STAGE=ps ARCHDIFF_SURF=<name,...> scripts/shell cargo nextest run -p victory-spirv-emit surfaces_census --no-capture`
(`archdiff/tests_surfaces.rs`: translation + spirv-val at host wave 32, instruction classes per program; `ARCHDIFF_SURF_DIS=1` lists the
code, `ARCHDIFF_SURF_SPV=<dir>` writes the SPIR-V).

| claim (vodka) | ours | status |
|---|---|---|
| `v_interp_p2_f16` result is a half: low half of the dword (high with `op_sel[3]`), clamp and output modifier honoured (`interphigh.rs`) | **was wrong**: the f32 bit pattern was stored, so `v_fma_mix_f32 sel_lo` / `v_cvt_f32_f16` read mantissa noise (PS_DeferredTextured's TBN normal ~0 before the `v_rsq`, ped cut-out and `PS_DeferredPedTexturedNC_Packed` the same). Fixed: `VICTORY_INTERP_F16` (default on, `=0` old, keyed), `tests_interp_f16.rs` (4 tests; all fail with `=0`) | b (fixed, re-warm) |
| discard = clear the lane's EXEC bit, helper lanes keep deriving ("sample LOD before the discard so derivatives stay valid across quads"; vodka drops two 13-op WQM quad-ballot kill emulations for native `discard`) | the kill sits at the `exp ... vm` of the lanes EXEC lost (`guard.rs` `Shape::Kill`); image samples and cross-lane ops run for every lane of the guard (`Shape::Select`), so a dead lane still feeds its quad | a |
| `ddx_coarse` / `ddy_coarse` replace `QuadReadLaneAt` (DPP `quad_perm`, `ds_swizzle` quad mode) | same operation by quad swaps (`dpp.rs`, swizzle tests `archdiff/tests_swizzle.rs`); a coarse derivative is `quad[1] - quad[0]` for all four lanes | a |
| `CalculateLevelOfDetail` = `image_get_lod` (`lodLeZero` picks dither vs alpha-ref cut-out in `PS_DeferredTexturedAlphaClipNC`) | `OpImageQueryLod` x (`image_lod.rs`) | a |
| `v_cvt_u32_f32` of a float constant buffer value (matId) saturates, NaN -> 0 | `trans.rs` bounds the input before conversion and selects the exact integer maximum on overflow. Signed, floor and RPI conversions use the same rule. The differential test poisons undefined conversions in the simulator. | b (ported) |
| 9 x `v_cvt_pkrtz_f16_f32` export `compr` to RGBA8 / R16G16 targets | RTZ f16 pair (`half.rs`), then unpacked into the float output | a |
| 67 x `v_mul_legacy_f32` (0 * Inf = 0) | `finite.rs` lift / legacy product | a |
| 32-bit offset carry `(sum < base) ? off : sum` and 2^31-64 clamp of the raw views | `register_address.rs` carry fix + `VICTORY_VIEW_BOUNDED_LOADS` family | a |
| `chosen_samplers` for `PS_TexturedDeferred`, `_MirrorReflection*`, `_TexturedLit_8/ReflectionMap`, `PS_PuddleDetect` | `VICTORY_SAMPLER_STATE=1` is still **off by default** (b56–b58 were inconclusive); every program of this family translates with it (census) | b (off) |
| `ordered_views` for the ten `PS_PedTexturedCutOutTint_Zero` | POPS wait patch and device-gated fragment interlock | b (ported) |
| `PS_HairStrandVBuffer`: early discard on the 2x2 mask word, `raw_off = min(max(off,sum),..)` | same dataflow in our translation of the title's code | a |
| `MS_VS_PedTransformPreSkinD` | `mesh_alloc.rs` supplies counts. Invalid indices give (0,0,0) in both mesh export paths. Finite bad positions still need a live check. | CPU tested |

## Semantics compared against vodka HEAD 1891845 (2026-12-13)

Source: vodka (D3D12 port of the same title, GPL-3.0), `crates/larp-shader/src/emit/`. Ported behaviour
carries their attribution in the file headers. Full notes: the session's `vodka-semantics.md`.

| topic | vodka | ours | status |
|---|---|---|---|
| `v_mad_f32`, `v_madak/madmk`, `v_mad_legacy` | two roundings (`lower.rs` mad arms; CHANGELOG "Release Polish": EQUAL-depth z-fighting) | was `Fma` (one rounding), contradicting `victory-isa-ref` `VMadF32`. **Now unfused** (`emitter/mad_unfused.rs`, `VICTORY_MAD_UNFUSED`, keyed, `=0` old). Census: 893 CS/4920 PS/169 VS programs hold `v_mad_f32`, 4149 PS `v_mad_legacy_f32`. | a (CPU-proved vs isa-ref) |
| MODE round bits 3:2 = 3 (f16/f64 toward zero), 390 pixel programs | `round16` dataflow over `s_setreg MODE`, f16 narrowing truncates | ignored. **Now tracked** (`emitter/round16.rs`, `VICTORY_MODE_ROUND`, keyed, `=0` old); `v_cvt_f16_f32`/`pk` paths truncate where the site's mode is 3. | The cvt, mixlo/mixhi and interpolation paths all use MODE-aware `pack_halves` directly or through `half_of_f32` |
| `v_interp_p2_f16` op_sel[3] / clamp / omod (`interphigh.rs`, default live) | omod then clamp before the one f16 rounding; op_sel[3] picks the written half, the other is kept | `interp.rs` applies output modifiers before `half_of_f32`, then `finish_half_field` merges the selected half | b (ported, see G-buffer table above) |
| per-stage loop limit (128 PS / 256 VS+MS / 4096 CS; counted loops exempt) | a shortcut, not console behaviour | `VICTORY_LOOP_LIMIT` 65535 bound, total factor 4 | not ported (not console-correct); no per-hash rule for lightAtlas, `PS_Textured_Eight`, `CS_Primary_Shade`, `CS_IrradianceCache_ShadeVerify` exists in vodka: they rely on null views reading 0 (= our `VICTORY_UNTAGGED=zero`) and the limits above |
| `BOUNDED_SCALAR_READS` (makeup blur, `PS_GaussianSeparable*RGBA` fdf8e3c6, 8abddb04) | a scalar load past its view reads 0 per dword | our default (`smem_bounds`, whole access) gives the same here: three single dwords, and one pair at `i << 3` from 8-byte elements, which cannot straddle the end (`archdiff/tests_bounded.rs`) | b (done) |
| reflection `TemporalResolve`/`SpatialFilter` quality patches, `LDS_BYTES` | their lowering faults and quality choices | | c (not applicable) |
| `helper_reads_own` | a helper lane takes its own value at `v_readfirstlane`, or a waterfall loop runs to the loop limit (AMD: helpers take no part in wave operations) | not ported: it would break the uniform descriptor index the loop is for; no such long draw is known on the RTX 4090, which was not measured | open for AMD / the Deck |

Re-warm: yes. Both switches change the SPIR-V of every program with a `v_mad*` or a MODE write, and any
emitter edit changes the translator fingerprint anyway.

## Family: indirect_diffuse_lighting / indirect_light_probes (CPU, static; 2026-12-13)

Vodka has **no entry of any kind** for `CS_ScreenProbe_RayMiss` (edd83d08), `CS_ScreenProbes_Inject` (ffdf73bd),
`CS_ScreenProbes_ActivateProbes` (80bde45d), `CS_Primary_Shade`, `CS_Primary_ShadeVerify`,
`CS_IrradianceCache_ShadeVerify`: no replacement, no rule, no code patch (`rg` over `shaders/replace`, `by_hash*`, `code.rs`, `lower.rs`).
They run as plain translations there, so vodka is no spec for them. What vodka does say about the rest of the chain:

| program (ours) | vodka | claim | verdict |
|---|---|---|---|
| `CS_GenerateRayBinOffsets` c92ddcce890b0838 (`2809db6c31de483d`, `stripped_gone`) | 13 `s_cbranch_execz` skips kept (console takes them when no lane is left, in front of scalar code) | the console runs none of the scalar code behind a skip; a form that strips skips walks it with stale scalars | **fixed upstream of this note**: the real defect is the half-wave scan (ray-chain.md: `VICTORY_LANE_EXACT_LOOPS=1`, opt-in). Skips themselves: c92d is wave64, so a host half with no lane takes the skip alone: part of the same hazard. |
| `CS_ScreenProbes_GenerateRayBins` 6397c5b9f3ba17cf (`dd411d22d78b3625`, `stripped_gone` + `idle_lds_reads`) | 4 skips kept; LDS reads by lanes outside EXEC must not run | native wave32, 32 threads: no split. Read statically: the two `ds_read_b32` (0x1dc, 0x26c) sit under `exec = vcc (lane < 8)` / `exec = s8 (bin valid)`, the skips at 0x1cc / 0x230 are plain `s_and_saveexec` + `s_cbranch_execz` | already right (general `mask_skip`, LDS index bound + `VICTORY_LDS_EXACT` zero). No barrier is emitted between the lane<8 `ds_write` zeroing and the `ds_add_rtn_u32` (single wave): relies on in-order shared memory within a warp; not checkable on the CPU. |
| `CS_ScreenProbes_TraceRays_*` x8 (`replace:compute`) | their rewrite uses host ray queries, caps the walk with `T5+0x1c0` byte `0x78` (title sets 0xFFFF); `+0x140` store is written only where the hit shader id is not 0xffff | a no-hit ray writes nothing; hit id starts at 0xffff | already right (ray-chain.md `bvh::miss` returns the console's no-child answer); no per-program action. |
| `CS_ScreenProbes_FinalGather_0/1` (`replace:compute`) | probe-grid reservoir loops, L2 SH, RGB9E5 pack: a speed rewrite | no semantic difference named | already right (fg-chain.md: native E5 output is 0 / dust on the same inputs). |
| `CS_IrradianceCache_Shade` / `_ShadeSecondary` (`WHOLE` WaveWide + `ALIKE`) | wave OR over 64 lanes (volume loops, 2 or 8 rounds, bit walks of 33 rounds at most) | both host halves must walk the regions together | covered by the exact plan (wave64); not re-run here. |
| `CS_Primary_Shade`, `ShadeVerify`, `IrradianceCache_ShadeVerify` | none | n/a | cause of the loop limit is `VICTORY_UNTAGGED` table reads (primary-shade-limit.md), not a vodka rule. |
## Misc families vs vodka HEAD 1891845 (sr_tracing, scattering, water, decals, lens flares, ...; 2026-12-13)

Method: `vodka_census` for the 44 mapped programs of these families, then `ARCHDIFF_WG=<hashes>` (whole
workgroup, native wave64 reference vs our host-32 SPIR-V) at host 32, host 32 + `VICTORY_LANE_EXACT_LOOPS=narrow`
and host 64, seeds 7-10, and the same without `ARCHDIFF_NO_UB` to read the `ub:race` notes (a host-32-only
race is a cross-half LDS exchange with no barrier: the console runs it in one wave, so no `s_barrier`).
Values at default seeds: all programs that can be run match at host 32 except those that also differ at host 64
(so not split-wave: `CS_GatherDensityAreaForReadBack` 6128837e, `CS_ProjDecalReduceClassification_Vectorized`
679f9d1b seeds 7/10, the two `CS_DefragHeap_ComputeRelocations`, which need their code patch).

| program(s) | vodka claim | ours | status |
|---|---|---|---|
| lens_flares `CS_GeneratePowerOfTwoMips` d66b15a0, `CS_GenerateNonPowerOfTwoAlongYMips` dd820b6c (and the same shape in `CS_ScanMip*`/`MergeQuads`: no race) | `idle_lds_reads`: the mip chain writes LDS and reads it back across lanes 0-63 in one wave | **Was a real race**: `ds_write` by lane 32, `ds_read` by lane 0 with no barrier (host 32 `ub:race %1896[160]`, none at host 64). `lds_barrier.rs` only placed barriers at blocks post-dominating the entry, and the program's early `s_cbranch_scc1` to `s_endpgm` (uniform: s16 from the constants) made every later block "not uniform". **Fixed**: blocks that are not control dependent on a workgroup-uniform-divergent branch (`barrier_flow::workgroup_uniform_blocks`, the taint analysis `classify` already uses) and sit behind no guarded exit are uniform points too. `VICTORY_LDS_BARRIER_UNIFORM=0` = old (keyed). Race gone at host 32 in both programs; 602 `victory-spirv-emit` tests pass, new test `a_uniform_scalar_early_exit_does_not_lose_the_lds_barrier`. | b (fixed, default on, re-warm) |
| vfx_proj_decal_vbuffer `CS_ProjDecalReduceClassification_Vectorized` 679f9d1b | one real inter-thread dependence: LDS word 4 zeroed, each in-target lane `ds_add`s its hit, thread 0 reads the sum (0x16a0-0x16b8) and stores -1 to the tile word when 0; one barrier | **Still a race at host 32** (`ub:race %863[4] written by invocation 63, read by 0`, `ds_write; ds_add; ds_read` back to back with no barrier). The blocks stay "not uniform": the group-level early exits are tests on a `v_readfirstlane` of lane-derived values (tile word, "lane 0 outside"), which the taint analysis must treat as per-subgroup (host half 2's first lane is lane 32). Proof needed to clear them: the readfirstlane source is a buffer load at a workgroup-uniform address (the tile word) or a function of group ids only. | open (the exact plan / a readfirstlane-of-uniform-load rule would do it) |
| vfx_proj_decal_vbuffer `ProjDecalReduceClassification_Scalarized` 8d6cc102, `Resolve_*` 05f9df04/4a83c5f4, `Classify` 0ec65b01 | waterfall loops = one descriptor per pass; wave sums as a pairwise tree (DPP8, row_mirror, permlanex16, readlane 32); barriers only for the hit mask | Match at host 32 (seeds 7-10); `Scalarized` has readlane/readfirstlane hazards but its sums matched at default seeds. `Resolve_Scalarized` now translates after the descriptor-branch retry. | translation verified, picture open |
| scattering `CS_Gather*`, `GatherDiffusion` d7ad61fc, `GatherDensityAreaForReadBack` 6128837e, `SortRayTiles` bece2cf6, `DensityShadowMapMips` | wave ORs of the lights' masks (`meet[pass%3]`), 64-thread LDS radix sort with console LDS bounds | `GatherDiffusion`, `SortRayTiles` (seeds 7-9), `DensityShadowMapMips` match; `CS_Gather*` (29-30 KB) and `TV_Tiled*` are over archdiff's 16,000-byte bound (census only: hazards readlane 150/128, loops, not exact). `GatherDensityAreaForReadBack` differs by value at host 64 as well as 32 (model limit: the native loop does not stop on the fake inputs), so not a split result. `SortRayTiles` LDS reads past 2560 B return 0 via `VICTORY_LDS_EXACT` (default). | a / not checkable (size, model) |
| sr_tracing `GenerateRayBins`, `RayPrePass_*`, `RayBudgeting_Cull_RayBinning`, `Tiling_Generate_Opaque`, `CS_GenerateRayBinOffsets` d523a49e | rules `stripped_gone`, `idle_lds_reads`; `Tiling_Generate_Opaque` quality patch for the reflection filters | all match at host 32 except `GenerateRayBinOffsets` (native does not stop at default seeds): its half-wave scan/readlane bug is the ray-chain finding (`VICTORY_LANE_EXACT_LOOPS`). The `CODE` entries for the reflection filters are their quality choice (c). The RT trace/shadow replacements (`RaytraceVBuffer_*`, `RaytraceShadows_*`) are host ray-query rewrites of walks we do not build (BVH builder off). | a / c |
| water `CS_TransmissionVolumetrics*`, `GenerateTiles`, `CS_Transmission`, `ClassifyTiles*`, `CombineFacingCount*` | per-wave slot reservation, thread-0 LDS identities (patched), T# size reads | `GenerateTiles`, `Tiled`, `CS_Transmission` match at host 32; the big `TransmissionVolumetrics`/`VolumePortalsOnly`/`Tiled_LocalLights` are over the size bound (census: readlane 62-182, loops). The T# numeric reads are already served (`VICTORY_TSHARP_FIELDS`). `ClassifyTiles*`, `CombineFacingCount*`, `WindNew:CS_ProjectionIteration`, `CS_CloudDensityField`, `CS_Gather_Classified_4`: replacement-only in vodka (speed/DXIL), not in the rule census. | a / not checkable |
| ambient_map, DepthOfField, GpuParticleUpdate, InstanceCulling `CS_Tree_BatchCull*`, vfx_triangleClip `CollectTriangles` | `idle_lds_reads`, `stripped_gone`, `own_barriers` | `AmbientMap*`, `DepthOfField:*`, `Tree_BatchCull_ImposterOnly`, `GpuParticleUpdate:Visibility` match at host 32 (seeds 7-10); `Tree_BatchCull` (34 KB), `DrawBatch`, 1024/512-thread `CollectTriangles`/`BuildProjDecalTrail*` are outside the archdiff bounds (census only). | a / not checkable |
## Shadows family (2026-12-13: shadowmask, cascadeshadows_rendering/classify, rtdirectionalshadows)

Source: vodka `by_hash/whole.rs` (`LanePairs`: `CS_ShadowRenderTiled*`; `WaveWide`: `CS_GenerateShadowMasks*`), CHANGELOG
0.7.0 "allocation of local ray-traced shadow samples and shadow masks on 32-lane GPUs" and 0.2.2 "dark square sun/hair
shadows / 16x16 staircase local-light shadows on 32-lane NVIDIA GPUs".

| program(s) | vodka claim | ours | status |
|---|---|---|---|
| 19 `CS_ShadowRenderTiled*` (8x16 / 16x16 threads = 2 / 4 console waves) | `s_bcnt1_i32_b64 vcc` ("some lane of the wave is on a shadow edge", `s_cbranch_scc0`), the first lane's tile word and the flag-word epilogue are the whole console wave's | **Was wrong**: the exact plan covered only a workgroup of exactly 64 threads, so these programs kept half-wave counts (hazards `lane-count` 364-4516 per program) and the two halves of a console wave took different paths. **Fixed**: `VICTORY_LANE_EXACT_WAVES` (default on, keyed) extends the plan to whole numbers of console waves (slots by `index & !63`, partner `index ^ 32`; no per-wave region skips, `exact_regions.rs`). The 8 loop-free ones are exact (Cascades, CascadesAlpha, Misc, MiscAlpha, MiscCB, MiscHair, MiscHairAlpha, ClearRaster); the 12 with loops need `VICTORY_LANE_EXACT_LOOPS=1` (then 6 of 12 hazard-free, the 6 Alpha/Cascades PPPC/CB variants still have mask exchanges outside uniform points). **2026-12-26, vodka `LOOPS_OPEN` (its nine programs, 0.2.2):** in the cached default translation seven hold their exchanges; `CS_ShadowRenderTiledCascadesCBPPPC` 761c7957 (vodka 20b78ee1) and `CascadesAlphaCBPPPC` 02765e48 (f133e35e) had 3 barriers, all before their first branch: the body is over 128 KiB, so `s_cbranch_execz end` is `s_cbranch_execnz body` over `s_getpc; s_add; s_addc; s_setpc end`, which `structure::mask_skip` does not take, and every block behind it was per-lane. `VICTORY_LANE_EXACT_FAR` (keyed, default on since 2026-12-26, `=0` off; `structure::far_skip`) enters that region with every lane too: 3 -> 40 and 3 -> 49 barriers. Of the 12 archive programs with such a skip only these two change at host wave 32. Not seen on a device. | b (fixed) |
| `CS_GenerateShadowMasks{,_HairOnly,_Raytraced}` (7e89f4ad, 0c9f3d9e, 48f5bc83) | wave-wide: six reductions, lane-per-list-entry loop, `s_bcnt1` tile paths, first-lane atomics | 8x8 = one console wave, looped, so the default plan keeps half-wave counts (hazards 524-531 `lane-count`). `VICTORY_LANE_EXACT_LOOPS=narrow` is the general answer (candidate default, needs the live A/B). archdiff: fake memory never leaves the early bounds exit (0 registers, 0 stores compared), so this is **not proved either way on the CPU**. | a/b open |
| `CS_DenoiseShadowMaskPoissonDisc{,Packed}` (7110fafa, 77dce52a) | readlane/readfirstlane of 8 lanes at dx,dy = +-2 (v_readfirstlane/v_cmpx/v_readlane waterfall) | 64 threads, hazards 8 readfirstlane + 8 readlane, kept half-wave plan (loops). Same status as above. | open |
| `CS_TraceShadowRays_*` (9) and `rtdirectionalshadows:*` (25) | replaced by HLSL with a host ray query | RT consumers; skipped with `VICTORY_RAYTRACING=off`, no Vulkan RT walk here | c |
| shadow-mask atlas byte layout (issue #2806, `code.rs` `0x40c3_10aa_bce1_82f4`, `0x342a_9848_c7dc_1377`) | their layer stores `round(63 sqrt v) << 2 \| min(class,3)` because TL reads `byte/255` | their own layout choice; we keep the console's (TL here is the title's own code). Not ported. | c |
| `CS_CalcRasterClassificationListCounts` / `CS_WriteRasterClassificationResults` / `CS_ShadowUnifiedClearRaster` | stripped, LDS reads, 1024-thread console waves exchange counts | classify: 1024 threads, "machine" form, hazards `lane-count` 13-14, not covered by the plan (state machine); ClearRaster: exact now. 2026-12-19 census (`ARCHDIFF_VODKA=Raster ARCHDIFF_VODKA_HZ=1`): all three translate `exact` with no hazard lines. | a (census exact) |

Evidence: `archdiff/tests_exact_waves.rs` (hand-assembled `v_cmp; s_bcnt1_i32_b64; s_cbranch_scc0` and `v_readlane_b32 .., 40` in 128 / 256-thread
workgroups: match the console with the plan, `=0` differs from it in lanes 0-31).

## Lowering audit part 2: image ops, typed formats, exports (CPU, 2026-12-13)

Source vodka `larp-shader/src/emit/lower.rs` (`image`, `read_bias`, `cube_direction`, `format_load`), GPL-3.0. Report: scratchpad `vodka-images.md`.

| vodka claim | ours | verdict |
|---|---|---|
| `image_gather4_l[_o]`: four texel reads at the named level | OpImageGather read level 0 (culling depth pyramid) | **fixed** `VICTORY_GATHER_LEVEL` (`gather_level.rs`), 232 insts / 16 CS, re-warm |
| `image_sample_c*`: comparison | skipped without `VICTORY_SAMPLER_STATE` (raw depth) | **fixed** `VICTORY_SAMPLE_C_PCF` (`pcf.rs`: gather + per-texel compare + bilinear weights), 15.2k insts / 3.7k programs |
| CS implicit sample: gradients from quad lanes | level 0 | **fixed** `VICTORY_CS_SAMPLE_GRAD` (`image_cs_grad.rs`), 1.8k insts / 761 CS |
| a16 `_b` bias is an f16 in a whole dword | read as f32 | **fixed** `VICTORY_A16_BIAS`, 112 insts |
| cube s,t in [1,2] (+1.5) | passed to the 2D-array alias unchanged | **fixed** `VICTORY_CUBE_FACE_COORD`, 19.6k insts |
| `format_load` all GFX10 formats | title uses tbuffer 24/50/56/60/69 only; `typed.rs` has them | already right; scaled/float/565 formats not served and not used |
| compr / null / mrtz exports | no compr in the archive, mrtz depth-only, null stores nothing | already right |
| rcp/rsq/sqrt/log/exp edges | `rcp_round.rs`, isa-ref fuzzer | already right |

The `_cl` minimum mip now uses `shaderResourceMinLod` for ordinary and native depth-comparison samples on supporting devices. Software PCF, gathers and heap comparison sampling remain open.

### Packed lane counts and saved masks

Vodka's `larp-shader/src/emit/lower.rs` counts the bits below the lane in the supplied
`v_mbcnt` word. Both halves have independent addends. At lane 33, LO counts all 32 bits
of its word and HI counts only bit 0 of its own word. A combined lane ID can look
correct even when both intermediate results are wrong.

Our emitter now keeps ordinary integer masks local, reconstructs comparison and saved
masks through `MaskWords`, and selects the correct ballot word for two wave32s on a
64-lane host. An unchanged compute entry EXEC has every predecessor enabled, even in a
short last wave. That case needs no ballot. For narrowed EXEC on a 32-lane host, HI
only needs the local ballot because its contribution in the lower half is zero.

CPU checks live in `archdiff/tests_mbcnt.rs`. The SPIR-V checks in `tests_lane.rs`
and `tests_lane_xchg.rs` cover bit counts, ballots and exchange atomics. These checks
measure generated work. Live frame time still needs a combined run after warming.

### Light atlas word loop

Vodka's `2561af9577c47289.compute.hlsl` describes a wave-wide mask OR per
word. In `5b5e531f`, the reduction reads lanes 32 and 0 at 0x3920 and
0x392c. A fixed upper-half read requires the two halves to agree on the
loop branch at 0x612c. Treating it as a lane election allowed the upper
half to keep walking words after the lower half exited.

CPU reproduction for `archdiff::tests_lightatlas::lightatlas_loops` uses
`LA_REC=7 LA_FIRST=12 LA_SEEDS=5` and the following `ARCHDIFF_CB` value.

```text
5:1c0:10:0x0;5:1c0:c:0x0;5:1c0:24:0x64;5:280:4:0x4;5:220:2bc:0x0;5:e0:0:0x3,0x1;5:40:0:0x3*8;5:120:8:0x22000000*300
```

With a matching R16G16_UINT LUT and a diagnostic limit of 32, seed 14
went from 33 outer and 66 inner header entries to 1 and 2. At the normal
limit, seeds 12–16 entered neither header more than twice. The simulator
still reports undefined inputs on seeds 14–16. These are loop counts on
synthetic inputs, with no live timing or image comparison.

### Texture sampling, lighting and ray queries, 2026-12-17

The archive has 31 constant-offset samples in four shaders. Three volumetric
reconstruction programs account for 28, and shallow water accounts for three.
The emitter recovers the signed six-bit spatial offsets from a literal move,
checks EXEC coverage and uses ConstOffset for portable offsets. The array
layer stays unchanged. Dynamic offsets and values outside the portable range
remain a limitation for ordinary samples. The archive sweep disables the
extra array alias so each console instruction counts once.

Image loads now merge typed results before selecting channels. Store operands
come from the dominating block. Both array aliases inherit the incoming
register cache and join the instruction's output words. Zero masks, atomics
and queries retain the conservative path. Legacy multiply and multiply-add
omit a zero test only when the corresponding operand facts permit it.

For 13 shaders selected from recent GPU reports, the generated modules total
8,482,816 bytes, down from 8,733,432. All 13 passed Vulkan 1.4 validation.
This measures generated code size. The previous live run, lighting17, predates
these changes. Its dark street remains an open visual issue. See
[the ray tracing plan](rt-plan.md) for what the independent GPU gate covers
and what still prevents the title from using host ray queries.

### Local-light marching when hardware ray tracing is off (2026-12-17)

Vodka [removed the replacement for classified variant 16](https://github.com/skuza-oss/vodka/commit/a3afc7a9efc494d1eb05b530003071f0ca55211d)
after bright blocks appeared in nightclub fog. Our matching program is `e93df6716fe499af`.
The title dispatches `CS_ReconstructRaymarchClassifiedNoAlpha` even with hardware RT disabled.
Our policy had suppressed all the gather passes feeding that reconstruction. The archive test
`local_light_march_sweep` checks the native code for BVH instructions and validates translation
of all 33 gather variants. Every one passed. These programs now run under both RT settings.
This addresses a missing lighting input. The contribution to street brightness and the added
frame cost must be measured separately from ray-traced GI.

The 100-second 4K run in `target/loop/streets17` used the same RT-off configuration as
`target/loop/lighting17`. The driver loaded variant 16 from its cache and the title bound it.
Compare the old 60/65 s shots with the new 55/60 s shots by camera angle. Blue haze around the
police car is visible in the second run, while the pavement stays dark and streaked. The shots
are from different frames and emergency lights flash, so this does not isolate a cause.
Steady wall time went from 431.5 to 469.0 ms, GPU busy time from 398.4 to 403.2 ms and
GPU idle time from 33.1 to 65.7 ms. Primary_Shade went from 31.2 to 24.1 ms. The two
runs include other translation changes. Neither exercised the experimental host RT path.

### Early exits and maximal reconvergence

After the street run, a final structured retry preserved the common block of the continuing
lanes when other lanes return early. That block need not postdominate the branch. This leaves
the maximal reconvergence and quad guarantees in place. The archive test in
`victory-shaders/tests/reconvergence.rs` reads an older warm directory through
`VICTORY_OLD_SPIRV`. Against the street build with host wave 32 and feature mask 1f,
11 of 106 cached programs with a large switch and maximal reconvergence validated in
structured form. Combined module size for those 11 went from 2,917,820 to 2,483,392 bytes.
Six were PS_PedAlphaPrepass variants. This is a code size measurement only.

## Vodka 0.7.7 visual parity (2026-12-18)

Source: Vodka `6a4f304` (v0.7.7, grafted: 50 commits). Status: a = same behaviour already here,
b = fixed here, c = Vodka HLSL replacement or D3D12/AMD-driver specific (not portable under these
rules), open = not compared or not proved.

| Vodka change | Status |
|---|---|
| Secondary sampler LOD bias (#1099), `EarlyFragmentTests`, `CS_GenerateRayCoords` fog tile bounds | a (`bd77d869`, `c1aba575`) |
| sRGB targets written through linear UAV views | a (compatible linear view) |
| Array-texture detail query excludes the layer (#893) | a (`image_lod.rs`) |
| Pixel `discard` = EXEC clear; discard dedup (#2512) | a / perf only |
| Wave32 pixel lane-id mask on wider waves (#2573) | a on a wave32 host; unchecked on wave64 hosts |
| Placed-resource aliasing: a typed buffer view over a texture UAV (`PS_ResetExposure`) | **default, narrow** (2026-12-19): `VICTORY_UAV_TEX_BUFFER` unset/`exposure` = the three exposure pixel programs only; `=1` = old wide form (opt-in); `=0` off |
| Water transmission (#2585), invalid-ray flag (#720), car glass (#1928), join-edges, sun-tile guard (#2571), lighting/P11 split (#2696/#2862), instance-list guard (#3217) | c |
| 3D textures spanning several depth blocks (#991) | a (`victory-formats/src/texture.rs`: `slice_size * slab`, `slices / block[2]`, `mip_depth`) |
| Cube/subresource bounds saturation | a (no title-barrier replay; view requests saturate: see "Translation-semantics items" below) |
| Precision through divisions (#1141) | a (no fast-math, `NoContraction`, inf/NaN preserve; fuzz cases added) |
| Zero-check skipping (#1065) | b (`VICTORY_LIFT_LEGACY_POS`, default on, keyed) |
| Photo mode, launcher, HDR settings | n/a to rendering |

**Dark scene.** `PS_ResetExposure` (`11fb74ca366b6960`) writes the exposure and grade vectors with
`buffer_store_format_xyzw` through a buffer descriptor over a 5x1 `R32G32B32A32_FLOAT` texture
UAV. `VICTORY_UAV_TEX_BUFFER=1` (since `6e1da4f7`) branches those accesses to image accesses at
run time. Live GPU A/B (`w55-final-plain` vs `w56-ab-texbuf0`) showed that turning it on by default
produced identical exposure (`PS_ResetExposure` luma 0.129 / R=155 at 72 s, `PS_CalculateExposure`
0.133 / R=160 at 82 s, 0.157 / R=188 at 88–92 s), bloated hot compute SPIR-V by +17–30%, and broke
ped-clothing geometry in `pass-6` at 92 s (detached hoodie, crumpled tank top, missing cop uniform;
placed `dev_addr != 0` texture UAVs also needed a guard in `list/texbuf.rs`). It stays opt-in (`=1`)
until tagging is restricted to proven linear layout-258 textures without regressing geometry. The
`w43-basepic` run also had Ray Tracing patched off (BVH build zeroed), which removes RT GI/probe
input; Vodka dropped that option for the same reason (see above). That part needs the host RT path
(`docs/rt-plan.md`).

**Hair fringe: root cause not proven.** The frame renders hair through `VS_HairStrandGeometry` +
`PS_HairStrandVBuffer`, `CS_ResolveToGBufferTiled_0..7` (native wave32; only `_0` and `_4` have
work), `CS_GenerateShadowMasks_HairOnly` and `TL_PS_PBR_MATERIAL_HAIR*`. The census
(`vodka_census`, exact lane plan) shows every one of those programs translating and none with a
reported lane hazard. The bright fringe is tile-shaped (8x8 blocks), which points at a tile-level
decision (HairOnly shadow-mask `s_bcnt1` tile paths, or tile variant classification) rather than
at per-pixel hair shading. Settling it needs a GPU frame with the hair G-buffer and shadow mask
dumped, and a Vodka reference. The exposure fix may change how the fringe looks. Bloody and Vodka
both render hair without MSAA or alpha-to-coverage. `VICTORY_LANE_EXACT_LOOPS=narrow` is already
the default (older rows above that call it a candidate are stale).

## Vodka delta since 0f331e0 and the quad sample mask (2026-12-19)

Source: Vodka `6a4f304` (2026-12-17, shallow clone). `crates/larp-shader/src/emit/by_hash*.rs` is
unchanged since `0f331e0`; the commits after it are AMD/D3D12 or opt-in (`b487da3` wave32 lane mask,
glass kill exclusions, water transmission replacements `6871d6e4b3ac9a10` / `6f225b641c5b0708`;
`fca2777` translator policy and per-profile digests; `f87f5a6` lighting/P11 split opt-in), so none
is portable here (status c above). Stale in earlier docs and AGENTS.md: "skin and hair unlit"
(README: fixed since 2026-12-14; the `w91`/`w93` pictures show lit skin and hair).

**The one unported rule that reaches the screen: `OMSetSampleMaskX`.** The title cross-fades an
object's LODs by drawing the old and the new one with complementary quad masks (16 sample bits per
pixel of an aligned 2x2 quad; pixel order (x even, y even), (x odd, y even), (x even, y odd),
(x odd, y odd)). Vodka kills the pixels whose bit is clear in the pixel program
(`larp-gpu/src/draw.rs` `set_quad_mask` / `quad_class` / `quad_pipeline` / `masked_out`;
`larp-shader/src/emit/{mod.rs,lower.rs}` `translate_quad_masked`, `quad_mask_ps`, `USER_QUAD_MASK`),
drops early depth for the variant, resets the mask at each `SetPipelineState`, and draws the plain
pipeline until the variant is built. Our original D3D12-era port (`0938dd9b`, `with_pixel_mask`) was
deleted with the host retirement; `sample_mask_x` only logged. Both LODs were therefore drawn whole
(overdraw / z-fight of a fade pair; a plausible but unproved contributor to the cop's head slabs).

Now (`VICTORY_QUAD_MASK=1`, default off, CPU-proved only; no GPU run): `pipeline/quad_mask.rs` keeps
the mask in the list's draw state (`State::quad_bits`, reset by `SetPipelineState`), re-binds the
pipeline in force when it changes (`list/state.rs::rebind_in_force`), and a bind with a pixel stage
takes a *twin shader* (the pixel shader under a mixed hash, translated as its source). Its module is
the translation with a word-level entry-block splice (`pipeline/quad_mask_spirv.rs`: `FragCoord`,
`place = (x & 1) | (y & 1) << 1`, `(mask >> place) & 1`, `OpKill`) and `EarlyFragmentTests` removed.
Twins are kept out of the persistent warm book; a bind whose twin is not built yet is a null bind of
that pipeline, so the list keeps the previous (plain) bind. Counters `quad_mask.*`. Proof: unit tests
(mask decode, complementary masks cover each pixel once, twin naming, `spirv-val` of rewritten
modules with and without an existing `FragCoord`, early-test removal) and 186 real cached fragment
modules x 2 masks validated (`QUAD_MASK_ZST_DIR=... --run-ignored only real_cache_entries_rewrite_and_validate`).
Not covered: depth-only pipelines (no pixel stage: vodka synthesises a discard-only stage; drawn whole
here, `quad_mask.no_pixel_stage`), and the first-use compile of each (shader, mask) variant.

## Exposure state is the lux-compression vector, not the 5x1 texture (2026-12-19, CPU-only read of dumps)

Static reading of the console programs (`victory shader-info --disasm`) and of the saved frame dumps
(`target/loop/c16-bin`, `c17-bin`, `w40/42/45/47`). Vodka has no per-hash rule or replacement for any
program named here (`rg` of its tree for the hashes finds nothing); its host answers the title's CPU
read Maps of GPU-written exposure targets with a readback buffer (`larp-gpu/src/copyback.rs`).

- **What `post.r0+128` is.** The 16-byte buffer SRV of the `PS_CompositeNMBNoise` draw (frame dump
  line `post.r0+128 ... f32=[a, b, 8, 0.125]`) is written by the `avgLuminanceCompute` kernels, one
  per frame, as `(x, rcp x, z, rcp z)` with a single `buffer_store_dwordx4`:
  `c112edc0eb599dcb` `ComputeLuxCompressionInfo` (what every dumped frame ran) reads the 1x1
  average-luminance image (`image_load`, t135) and writes
  `x = s1 + (s0 - s1) * sqrt(saturate((lum - s2) / (s3 - s2)))`, `z = s10`; `b740d348...`
  `...Smooth` blends with the previous frame's `x`; `b72d76b5...` `SetLuxCompressionInfo` writes a
  constant pair. Two buffers alternate (`0x3563fff0` / `0x3576ff50` in c17), so a dump at record
  time shows what the frame before last wrote. The composite reads element 0 with
  `buffer_load_format_x/xy` unless a CB flag supplies constants (`s_buffer 0x3e8/0x3ec`).
- **`(1, 1, 8, 0.125)` is `lum <= s2`** (saturate or NaN gives 0, so `x = s1 = 1`), i.e. the
  average-luminance image read 0, NaN or a value under the lower bound. It appears in 4 of the ~50
  dumped frames (c16 f7761, c17 f8092 and f8094, w47 on 12-18 04:13, after fences were told late by
  default), between frames of `x` = 6.7..16: a 7-16x brightness swing on one frame. `x` also
  reaches exactly 16.0 (`d1`) and 20.1 (c17 f8109), so the CB range differs by frame.
- **`PS_CalculateExposure` / `PS_ResetExposure` / `PS_SetExposurePrevious`** are a different
  chain: they write the 1x1 R32G32B32A32 target `(e, log2 e, lum.g, lum.a)` (the dumped
  `passes.md` R/G/B/A) and, through `buffer_store_format_xyzw` elements 0 and 1, the 5x1 texture;
  they *read* `x` (SetExposurePrevious: `s_buffer_load` first dword of the same 16-byte buffer).
  Those typed buffer stores were the target of `VICTORY_UAV_TEX_BUFFER`, which is therefore not
  what produces `x`: `x` lives in a buffer with a real address and is stored correctly (dumped
  values are non-trivial).
- **The average-luminance chain per frame** (frame dump, one submission, then the lux kernel in the
  next): `LuminanceMinMaxDownsample{Init,,Final}CS` (20x12 -> 2x1 -> 1x1, LDS `ds_min/max_u32`, 9
  barriers), `ClearHistogramDepthWeightedCS` (typed `buffer_store_format_xyzw ... idxen`),
  `ComputeSceneHistogramDepthWeightedCS` (20 groups of 16x16, `ds_add_u32` + global
  `buffer_atomic_add ... idxen`), `ComputeAverageDepthWeightedLuminanceFromHistogramCS` (256
  threads, typed buffer loads, `image_store` of the result), `ColorDownsample{Init,}CS`.
- **Not shown to be wrong (nothing measured on the GPU):** the translator on these programs (no
  `.vcap`/`cs_oracle` dump with the images exists: `capture_cs` answers image samples with zero, and
  the avg-luminance inputs are images), the barrier between the 1x1 `image_store` and the lux
  kernel's `image_load`, and the title's own choice of `SetLuxCompressionInfo` for a frame.
- **TAA.** No consecutive-frame picture sequence exists after 12-17 (`w91`, `w93` dumps are 6-8 s
  apart and show a plausible dark night cutscene at every sample; `road18`'s black frames are the
  boot fades). The "black / washed-out alternation" is not reproduced in them. The exposure swing
  above is the only per-frame brightness jump found, and `TAA2:CS_TAA2_Resolve` /
  `CS_TAA2_PrepareFrameStats` (`225f7456a170b50e`, `4fecd871af82b928`) read the exposure.
- **Next GPU run (one load):** `--frame-dump` on 30 consecutive frames (as c17-bin did) and read
  `post.r0+128`; any `(1, 1, ...)` frame names a submission to dump: the 1x1 avg-luminance image
  (`VICTORY_DUMP_VIEWS=b740d3486f402983,c112edc0eb599dcb` for t135 and the CB at +0x40..+0x50) and
  the histogram buffers before and after `726bf9027d3260c4`.

## Temporal chain audit: TAA, history, velocity, exposure (2026-12-19, CPU only: dumps, logs, console disassembly)

Question: is anything in the temporal chain wrong in our translation or runtime, so that TAA flickers
(black / washed out) or leaves chromatic dots? Sources: `target/loop/w93-cpuopt-dump` (report, counters, log,
`hot-shaders.txt`), `w45-views` (`[VIEWS]` of the `bvh_skinning` kernels), the console programs
(`victory shader-info --disasm`) and the cached SPIR-V (`spirv-6e16...-w32`). **No defect was found and no
code changed.** What was ruled out, and what stays open:

- **The chain that runs** (w93 hot list, all translated and compiled, 0 refused): `TAA2:CS_TAA2_PrepareFrameStats`
  4fecd871af82b928, `TAA2:CS_TAA2_UnpackEntityMask` 21d8d549e1eacbea, `TAA_Utilities:CS_Disocclusion`
  fdec2a4f5a462aae, `CS_ComputeShadingChange` 1b4d4c55119596ab, `CS_FilterShadingChange` 43c56342714873a2,
  `CS_ReconstructSurfaces` 819a5b86b1593890, `TAA2:CS_TAA2_Resolve` 225f7456a170b50e (8x8, 18 `image_sample_lz`, 10
  `image_load`, 1 `image_gather4_lz`, 6 UAV stores, LDS + one `s_barrier`), `CS_SceneColorTemporalResolveDualOutputWithLumaDOFAware`
  6616931cb43413f8, `Bloom:CS_BloomDownsampleKarisTAAHistory`, then `PS_TAA2_SpatialUpscaleWithDithering` 6f24dace17c31035
  (final: five `image_sample_lz`, one `image_load` of a 2D-array noise texture, f16 export). The plain
  `CS_SceneColorTemporalResolve*` 041b488dc616e64f and `TAA2U:CS_TAA2_Resolve` 2f243d4da691b194 are not used in this
  scene (no cached SPIR-V).
- **Not dropped.** The 50,419 `taint.dropped_by_policy` dispatches of w93 are `CS_RaytracingResolve` (ray tracing off) and
  the XboxBvhBuilder "binary shaders off" programs; none is a TAA, motion-blur, exposure or velocity program, and the
  null binds are graphics `PS_Textured_Eight`-class plus 16 movie binds. `TAA2:CS_TAA2_Resolve` binds 12 times per window.
- **Split-wave LDS races: handled.** Every TAA program above is an 8x8 group (one console wave64, two host wave32 subgroups).
  The console code needs no `s_barrier` for `ds_write` -> `ds_read` in 4fecd871 (`ds_write_b16`/`ds_read_u16`) and
  6616931c; the cached SPIR-V has `OpControlBarrier` 1 (4fecd871), 4 (6616931c), 2 (fdec2a4f), 1 (225f7456): the
  `lds_barrier` pass placed them. Not proved here: a barrier at every uniform point for 6616931c (needs `archdiff` WG mode
  with a captured group; no capture holds these images).
- **Legacy multiply** (`v_mul_legacy_f32` x193 in the resolve, 0 x inf = 0) is emitted (`finite.rs`, `legacy_mul`), so a
  NaN from a history sample cannot leak through the weights the way an IEEE `fmul` would.
- **History ping-pong and image aliasing look healthy in w93:** `hazard.placed_view_aliased` 59, `placed_alias_other_texel_refused` 0,
  `gpu_written_retired.*` 0, `stale_image_read.srv_after_uav` 0. The two `uav_after_srv` warnings are 128x128 / 64x64
  fmt 42 committed UAVs, not a TAA history. A history SRV that were refused or retired would show in those counters.
- **bvh_skinning velocity kernels vs TAA / motion blur:** the screen velocity that TAA and `PS_MotionBlur*` read is written by
  `PS_VelocityFill` / `PS_2GBufFixupAndClearTemp_Velocity` / `PS_AlphaVelocityDepthResolve` / `CS_CombineVelocityTextures`
  (none is skipped). The `bvh_skinning:CSComputeSkinning*Velocity` kernels write one UAV of float3 positions (stride 12, 37.7 MB
  host range `0xf0f2120000..0xf0f4520000` in w45, `PedVelocity` + `RigidVelocity`) for the BVH build; their consumers are
  the BVH builder (skipped with ray tracing off). `scripts/range_consumers.py w45-views/frame-dump.txt bvh_skinning` finds
  **NO CONSUMER among 5 other programs**, but that dump only holds views for those 5, so `VICTORY_SKIP_BVH_SKINNING=1`
  is **neither proved safe nor unsafe**: keep it opt-in until the all-named dump below says `NO CONSUMER` over the mesh
  (`MSNC_VS_TransformSkin*`) and the velocity-fill programs too.
- **Exposure swing** (`(1, 1, 8, 0.125)`, section above): still open; it is the only per-frame brightness jump found.
  w93 also shows the world at ~1 presented frame per second (frames 12964 -> 12992 in 30 s), so `Smooth` lux blends and
  every history weight see a huge dt there: compare TAA pictures only on a run whose world frames are fast.
- The w93 dark picture with coloured discs around lights is depth of field bokeh of night lights and the title's own
  vignette; `PS_TAA2_SpatialUpscaleWithDithering` adds one noise texel (monochrome: one `image_load` replicated) so its
  dither cannot be chromatic unless that 2D-array texture is wrong (layer or format): look at it first in the view dump.

**GPU commands for the runner** (one load each, `scripts/gpu`, windowed, `--max-rss 20480`; warm with the load's own env first):

```sh
# 1. pictures over ~20 s of world: TAA output, history and exposure per second (passes.md + PNGs in at-<s>/)
HEAVY_EXCLUSIVE=1 scripts/gpu ./target/release/victory-soak --window --for 100 --stall 30 --max-rss 20480 \
  --dump-at 62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82 --out target/loop/t1-seq \
  -- ./target/release/victory run <title.exe> --execute
# read: scripts-free: for each at-<s>/passes.md the rows of PS_TAA2_SpatialUpscaleWithDithering (final), PS_CalculateExposure
#       (1x1 R,G,B,A) and PS_MotionBlurLowRes; a black / washed frame shows as a jump in the final row's mean or in exposure R.
# 2. the views of the temporal programs on one world frame (history/velocity/noise placement, whether t135 etc. are images)
VICTORY_PASS_TARGETS=1 VICTORY_FRAME_DUMP_KEEP=TAA2:CS_TAA2_Resolve \
VICTORY_DUMP_VIEWS=225f7456a170b50e,4fecd871af82b928,fdec2a4f5a462aae,6616931cb43413f8,819a5b86b1593890,6f24dace17c31035,b6b3aebcbe16b51f,c112edc0eb599dcb,b740d3486f402983,726bf9027d3260c4 \
HEAVY_EXCLUSIVE=1 scripts/gpu ./target/release/victory-soak --window --for 100 --stall 30 --max-rss 20480 --frame-dump \
  --out target/loop/t2-views -- ./target/release/victory run <title.exe> --execute
scripts/shell python3 -I scripts/kernel_views.py target/loop/t2-views/frame-dump.txt 225f7456a170b50e
# 3. is bvh_skinning unconsumed? (all views of the frame, then the audit tool)
VICTORY_DUMP_VIEWS=all-named HEAVY_EXCLUSIVE=1 scripts/gpu ./target/release/victory-soak --window --for 100 --stall 30 \
  --max-rss 20480 --frame-dump --out target/loop/t3-allviews -- ./target/release/victory run <title.exe> --execute
scripts/shell python3 -I scripts/range_consumers.py target/loop/t3-allviews/frame-dump.txt bvh_skinning --show 20
```

## Complete sweep of vodka's special cases (2026-12-19)

Source: `/tmp/bloody-vodka-current` (vodka `6a4f304` + HEAD notes). Everything vodka does that is specific
to this title is one of four kinds. This section is the index; the per-family evidence is in the
sections above and in `docs/vodka-map.md` (hash map, 300 rows). Columns: **picture** = can it change
what is on screen (y/n/AMD-only), **ours** = file or switch, status as above (a/b/c) plus **MISSING**.

### 1. Translator rules by hash (`emit/by_hash/*.rs`, 20 lists) and `lower.rs` tables

All 20 lists are accounted for in "Rules (`by_hash/*.rs`)" above: `stripped_gone` (66), `idle_lds_reads`
(46), `swizzle_exec`, `unread`, `chosen_samplers` (47), `bounded_scalar_reads`, `counted_views`,
`own_barriers`, `exchanged_adds`, `half_wave_lds`, `batched_lane_reads`, `alike`, `ordered_views` (10),
`whole` (151), `lds_bytes`, `fog_tile_bounds`, `defrag_scan`, `profiles`, `rules`, `reflection_tests`.
No row is MISSING; the only status-b rows that stay opt-in are `chosen_samplers`
(`VICTORY_SAMPLER_STATE=1`, dark frames in b56-b58) and `ordered_views` on devices with no fragment
interlock.

### 2. `CODE` patches (28 entries) and the two opt-in code tables

The 28 default entries are in "Code patches" above (ported: `CalcChunkOffsets`, `DefragHeap`,
`TransmissionVolumetrics*`, `PS_PedTexturedCutOutTint_Zero` POPS wait; c: vodka's split-wave fixes and
the atlas layout of issue #2806). Two more tables exist in `by_hash.rs` and were **not listed before**;
both are off by default in vodka itself, so neither is a parity target:

| vodka table | what | picture | ours | status |
|---|---|---|---|---|
| `WATER_TAPS` (`LARP_WATER_TAPS=1`, code len 78528, FNV `50dd1599dd208467`: `CS_TemporalResolve2_Water`) | "Private A/B" from PoolBoyVI #1285: makes the 3x3 temporal search use all four projected taps (two code words at 0x114, 0x1d8) | y (water reflections history), but a deliberate divergence from the console | none; ours runs the title's own code | c (vodka opt-in experiment) |
| `SUN_TILE_PACK` (`LARP_SUN_TILE_PACK`; code words 0x1330, 0x1354 of `deferred_tiled:CS_DepthProcessingHBO`, ours f3e2d16a1c231d45) | masks the tile flags to 4 bits before packing two of them in a byte (@frizzynero, Whiskey v0.1.1) | nothing to fix: s20 is an OR of terms that are at most 15 (0xa60-0xb98) and s8 is `s21 & 15` or 2, so `(s20 << 4) \| s8` fits the byte and equals their sum (read from the disassembly, 2026-12-26) | none | c (no-op) |

### 3. Replacement shaders (`shaders/replace`, 204 files = 110 programs + sidecars)

Spec only (policy: no HLSL). Families already compared are in the sections above ("Tiled-lighting
chain", "indirect_diffuse_lighting / indirect_light_probes", "Misc families", "Shadows family",
"Lowering audit"). The programs **not covered by any earlier row** are below. Each header says what the
rewrite is; none states a departure from the console code except where marked.

| program (theirs) | what the replacement is | picture | ours | status |
|---|---|---|---|---|
| `7c649c42` `PS_Composite` (final post pass) | speed rewrite (50 `v_mul_legacy`, 11 med3 NaN emulations folded). Keeps `log2(x)` for `x <= 0` / non-finite as -126 and replaces a non-finite colour at the 3D-LUT input with 0 (#1418 "purple outline") | y (post) | our translation runs the title's code; `v_min/v_max/v_med3` NaN rules are in (`VICTORY_NAN_MINMAX`, `NMin/NMax`), `SignedZeroInfNanPreserve` on | a by construction; **no CPU proof of the purple-outline case**: it needs a frame where a NaN reaches the LUT (look for `NAN` in `passes.md` before `PS_Composite`) |
| `456f02b5` `PS_CompositeIndirectDrawBlend` + `e732a8b4` `VS_TileGridDefaultPass` (DoF composite, 8x8 tile grid, TOPO 19) | speed: early discard when `\|cocBias\| <= 0.5` (alpha provably 0), zero-GS rectangle expansion | y (DoF) | rect lists: `rect_gs.rs`; the early-out is exact arithmetic, not a semantic change | a |
| `43e24028` `PS_DeferredTextured`, `43fc2af1` `PS_DeferredTexturedStdNC` | speed: drop software `v_cmp_class`, f16 round trips, QuadReadLaneAt -> `ddx_coarse`, native discard | y (G-buffer) | quad reads: `dpp.rs`/swizzle; discard = EXEC clear; f16 round trips are exact in `f16native` | a |
| `c3f65a5e` `PS_FogVolumeProxy` | speed rewrite of the console's two copies of one body; writes image atomic ORs (3-D fog slices, 2-D masks), no colour target | y (fog) | translation of the title's code; image atomics emitted; fog tile bounds rule is `fog_tile_bounds` | a |
| `6539386a` / `64ea0f34` `PS_PropFoliageDeferredTo_GBuffer` | speed: helper-lane skip of the voxel loop, 67 `v_mul_legacy`, `ddx_coarse` | y (foliage) | `finite.rs` legacy product, quad ops | a |
| `2d0cace6` `PS_HairStrandVBuffer` | covered (row above) | y | | a |
| `5bd95fde` / `f841ad74` `MS_VS_PedTransformPreSkinD` | covered (index kill, `mesh_alloc.rs`) | y | | CPU tested |
| disabled `89a62261`, `adc5c689`, `a6a6702e`, `b7a81f5b` (foliage / ground-cover / PBR meshlet mesh shaders) | **withdrawn by vodka since 0.4.9**: vertex explosions (issue #16): a packed-meshlet index bug in its own HLSL | n | none, none needed | c |
| `0aa79340` `CS_FormulaOperation` (animation-graph binary16 evaluator; our hash `2b1c348041e3c771` by name, **not in `docs/vodka-map.md`**: the map predates the file) | keeps the first 4096 workspace words in group memory because **RADV** read stale typed-UAV values between rounds under vkd3d-proton (LarpCity #183, vodka-rdna #51). The half-precision rounding it spells out (`1/y` and the angle reduction rounded to f16) is what the title's own `v_*_f16` code does | y (character / facial rig) | title code translated as is; f16 results via `f16native` (bit-identical to the emulation, fuzzed in `tests_diff*`) | a for semantics; the stale-read is a vkd3d/RADV bug (c). Hash mapping unverified: the BLAKE3 join (`vodka_map` test) was not rerun |
| `02737aba` `CS_ComputeClosestDepth`, `32ed072b` `CS_LaserLightShadowRaytracing`, `caf96a32` `CS_CollisionRaytraced`, `be59cd59` `CS_PPR_Raytrace`, all `CS_ScreenProbes_TraceRays*`, `CS_RaytraceVBuffer*`, `CS_RaytraceShadows*`, `rtdirectionalshadows:*` (25), `TraceShadowRays*` (9) | the console's BVH walk replaced by a host ray query (`sites/table.rs`: 7 site tables) | y with RT on | RT consumers: skipped with `VICTORY_RAYTRACING=off`; no Vulkan RT walk yet (`docs/rt-plan.md`) | c until the RT path lands |
| `34fb51b8` `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`, `c44697c4`..`47c46db3` `CS_DeferredGather_*`, `2dc364df`/`940c2635` `CS_FinalGather_*`, `b1317a69` `CS_VirtualTable_SortJobs`, `0908c3a8` `CS_CloudDensityField`, `6697dff1` `CS_GatherRaymarchedLocalLightsClassified16`, `ecbdc68c`..`d72397c7` water `ClassifyTiles*`/`CombineFacingCount*`, `926c46ba` `TransmissionVolumetricsSubmerged`, `a25ed0e3` `WindNew:CS_ProjectionIteration` | speed rewrites; headers list only dropped redundancies, vectorised loads and `[WaveSize(32)]`. `SortJobs` adds an explicit `group != 0` early return that the original code has as a precondition | y | title code translated; `SortJobs`: ours runs the original, same precondition | a |

### 4. Runtime (`larp-gpu`, `larp-game`, `larp-shader` switches)

vodka's runtime is D3D12 host plumbing for the title's console API: descriptor promotion, copy slabs,
mip streaming (`larp-game/mips.rs` keys one build by BLAKE3 and a `readback_hash`), upscalers, Reflex,
frame pacing, DirectStorage. It passes the title's pipeline state through to D3D12 unchanged. What
reaches the picture:

| vodka | what | picture | ours | status |
|---|---|---|---|---|
| `host_blend` (`pipeline/host.rs`): "the console ignores blending on integer targets" (the world enables blend on an `R8_UINT` target) | blend disabled on `UINT`/`SINT` targets | y/driver (blend on an integer format is undefined in Vulkan; validation error) | **was MISSING; now `VICTORY_INTEGER_BLEND` (default on, `=0` old), `pipeline/dynamic.rs::integer_target`**, unit test `an_integer_target_never_blends`; runtime state, no re-warm | b |
| `OMSetSampleMaskX` quad masks (`set_quad_mask`, `quad_pipeline`) | LOD cross-fade masks | y | `VICTORY_QUAD_MASK=1` (opt-in, CPU-proved) | b (opt-in, see above) |
| dual-source blend: D3D12 rejects a dual-source PSO if an unbound target still blends | target 1..7 blend off | y | `pipeline/dual_source.rs` (targets 1..7 write mask 0) | a |
| rect lists / quads draw as triangles; zero-GS expansion for `e732a8b4` | topology | y | `rect_gs.rs`, `topology.rs` | a |
| `indirect.rs` bounded arguments, `OVER`/`BOUNDED` dispatch split | clamps garbage indirect args, splits > 65535 groups | y | clamp kept at 2^31-1 x 65535 x 65535 (`indirect` row above) | a |
| `formatviews.rs` (`R9G9B9E5` via `R32_UINT`) | placed alias view | y | `hazard::written_alias` | a |
| `halves.rs` (typed buffer 16-bit halves as uint views) | `_d16` packing | y | `typed_format*.rs`, b45 R16_UINT fix | a |
| `primitive.rs` rectangle's fourth corner `v0 + v2 - v1` | geometry | y | `rect_gs.rs` (from VS outputs, as the hardware does) | a |
| `rootsize.rs` (engine's own root-view sizes; a 1 MiB cut once left mesh streams stale) | view bounds | y | our views use the whole import; `VICTORY_VIEW_BOUNDED_LOADS` family | a |
| `planes.rs` (a second display plane for the Series S interface, premultiplied over the 3D plane) | present composition | y on a Series S preset only | `queue.rs` reads the primary plane; we run the Series X preset (one plane, the title lays its UI over itself) | a for Series X; MISSING for Series S (not a target) |
| `LARP_MESH_EDGE_FLAGS` (corner edge flag at bit 9) | vodka takes 10 index bits by default, 9 opt-in | y | `export/mesh.rs` masks `0x1ff` always (the correct reading) | a (ours is the opt-in form) |
| `LARP_NO_LIVE_QUADS` / `KILLS_GO_ON` / `RDNA_DISCARD_PROGRAMS` | AMD drivers lose the device on live-quad kills (larp #353) | AMD only | NVIDIA host keeps live quads (default) | c |
| `LARP_PLAIN_INTS`, `LARP_AMD_FAST_FP`, `LARP_AMD_GLASS_PREPASS`, `nonuniform.rs` (`3e28ebd6`) | AMD compiler crash workarounds | AMD only | none | c |
| `LARP_EARLY_DEPTH_RECOVER`, `LARP_MATERIAL_READS`, `LARP_INPUT_CASTS`, `LARP_HALF_INDEX`, `LARP_EXACT_VIEW_ID`, `LARP_WAVE_FAST_SKIP`, `LARP_PIXEL_WAVE_SKIP` | DXIL optimiser / compile-time switches | n (speed) | n/a (no DXIL) | c |
| `LARP_ARRAY_VIEWS` (2-D descriptor bound to an array declaration -> one-slice array view) | D3D12 shape check | y if the title does it | opt-in in vodka too; ours picks the image dimension per view | open: check `note_shape_mismatch`-style counter if arrays go black |
| `postfx.rs` strips (vignette, dark edges, DoF, heat haze), `LARP_RAIN_FIX`, `LARP_WEATHER_FIX`, `LARP_TEXTURE_DETAIL`, `LARP_TRAFFIC_DENSITY` | user options changing the title's look or game state | y by choice | not ported; defaults keep the console picture | n/a |
| HDR (`hdr.rs`), DLSS/FSR/XeSS, Reflex, frame warp, sharpen | presentation | y by choice | n/a here (native target) | n/a |
| copy slabs, descriptor/CBV/SRV caches, promoted bindings, `PromotedStageCache`, watch/heapfeed/finals, `cullfirst`, `sendprep` | D3D12 CPU and memory overhead | n | n/a | c |

**Result of the sweep.** Nothing else on vodka's side that is specific to the picture was found
missing beyond the integer-target blend (now fixed) and the items already tracked above (quad mask
opt-in, sampler state opt-in, cube/subresource bounds and division/zero-check items owned by another
agent). The uncertain rows are `PS_Composite`'s NaN sanitisation (needs a frame with a NaN at the LUT
input), the `CS_FormulaOperation` hash join, and `LARP_ARRAY_VIEWS`.
||||||| a187d4a1
### Mesh positions that are not numbers (`VICTORY_MESH_CULL`, 2026-12-19, CPU-proved only)

What vodka does with the skinned-mesh wedge inputs (`shaders/replace/ped_mesh_common.hlsli`, the
`MS_VS_PedTransformPreSkinD` replacement): **nothing beyond the title's own rule.** It reads the
pre-skinned position first and treats `w.x & w.y & w.z == 0xFFFFFFFF` (fmt 12-byte; one word for
10-10-10, two for 24-24-16) as killed, exporting `(0, 0, -1, 1)` for that vertex and returning. That is
the console program's own branch, which our translation already runs. Vodka has **no** rule that culls a
finite-but-huge or NaN vertex of a ped mesh, no per-hash entry for `b9adf173...`, and no census of
wedges: its Z-fight note (unfused `v_mad`, `precise` `SV_Position`) is about EQUAL-depth passes, not
wedges. The only NaN position it documents is `tiled_light_rect.hlsli`: a culled tile exports NaN
`position.xy` "matching the console shader's hardware primitive cull (`v_mov_b32 v10, -1`)". So the
console primitive assembler **does** discard a primitive with a NaN vertex, and the title depends on it.

Vulkan leaves a NaN/Inf clip position undefined, so `emitter/mesh_cull.rs` makes it explicit: a mesh
program's position export (`Position(0)`, not the compute fallback) becomes NaN in all four components
when any component is not finite (`|c| < +inf` is false for NaN too). **Default on; `VICTORY_MESH_CULL=0`
= old; `=w` also culls `|w| < 1e-5`** (the `(0,0,0,0)` of an unwritten slot, a vertex on the eye plane;
not the console's rule, its clipper cuts that triangle at the near plane, so opt-in). Keyed in both lists
(`emitter.rs` `KEYED`, `fast_cache.rs` `PROBE_VARS`): every mesh SPIR-V module changes, so **a mesh warm
is needed** (graphics libraries of the mesh programs; compute translations do not change). Cost per
exported vertex: 4 `FAbs`, 4 compares, 3 ands, 4 selects. The `wcull*` probe modes are unchanged and
imply their own, larger test.

Proof: `tests_mesh_probe.rs` (interpreter + `spirv-val`): NaN, +-Inf and `0xffffffff` in each component
of the position are exported as NaN by default; `w = 0`, huge finite values, the title's own `(0, 0, -1, 1)`
kill vertex and far vertices are kept; `=0` keeps an Inf; `=w` culls `w = 0` and `|w| = 1e-7` but keeps
`w = -1` and `x = 100`; the module validates with and without a parameter block.

**What it can and cannot change.** It helps only where NVIDIA does *not* already drop the primitive. The
wedge inputs measured so far are *finite* and huge (`-5.9e36`, `0xd2760076`, `0xd482d489`): the console
rasterises them too, with the same clip result, so this switch is not expected to remove the wedges by
itself. `wcull:far` (b45) removed them because it also drops anything beyond 64 |w| in x or y, which is
not a console rule (a legitimate large floor triangle goes the same way) and stays a probe. The real
cause is in the input: the draw's selector at record +84 names an allocation (`0x24a720`) that, at draw
time, holds *other* allocations' headers (`0x24eea0`, `0x25b190`, `0x25c640`, 28-byte records), i.e. the
ring was reused (or the producer not finished) when the mesh program read it; at frame end the header is
gone and the positions are fine (`ARCHDIFF_KEPT=after`). That is an ordering/coherence question for the
GPU runner, see the commands in the commit message of this change.
||||||| a187d4a1
## Exposure texture, narrowed (2026-12-19, CPU-proved only; needs a warm and one GPU run)

`VICTORY_UAV_TEX_BUFFER` now has three values, in both the emitter (`emitter/texbuf.rs`, keyed in `victory-shaders`
`emitter.rs`; it was only in the fast-cache probe list before) and the stamp (`victory-gpu` `list/texbuf.rs`):

| value | emitter | stamp |
|---|---|---|
| unset / `exposure` (default) | typed **stores** of `PS_ResetExposure` 11fb74ca366b6960, `PS_CalculateExposure` 60024d156277265a, `PS_SetExposurePrevious` a3b2751267226505 only (`EXPOSURE_FAMILY`, by `victory_shader::emit::program()`) | tags a committed texture UAV with address 0 that is 2D, one row, <= 64 texels wide, one mip |
| `1` | every `buffer_{load,store}_format_*` of compute and pixel programs (the old wide form) | any plain 2D texture of a served format |
| `0` | none | none |

**Why the first default-on run broke ped clothing (`w55` `at-92`, `pass-6`): not compute.** The census
(`archdiff::tests_texbuf_archive::texbuf_census`, whole archive) finds **651 pixel programs with a typed store**
(`buffer_store_format_*`; 2,239 with a typed load), almost all `PS_PedAlphaPrepass_*` / `PS_AlphaPrepass_*` /
`PS_BreakableGlass*AlphaPrepass*` / `PS_ShadowRender*_CSM_ST_SOFT*`, and only three that are exposure. Compute: 1,060
with a typed store, 1,702 with a typed load (the ped skinning kernels read `buffer_load_format_x`). `=1` branched
every one of them (`PS_PedAlphaPrepass_70522ddb` +3 % SPIR-V, two image writes and two reads; the skinning
kernels +8..15 %, 64 image reads each), so a ped alpha-prepass store or load through a descriptor the stamp tagged
(a placed texture UAV over memory the title aliases as a buffer) went to a `VkImage` instead of memory. The stamp
also tagged placed views with a device address (`dev_addr != 0`) and left `+12` at the texture's byte length 0:
guarded since `914eaf67` (`apply_leaves_placed_dev_addr_and_nonzero_mip_untagged`). Proved on the CPU
(`tests_texbuf::a_tagged_view_of_aliased_memory_reads_the_image_not_the_memory...`): a tagged view of aliased memory
reads the image, an untagged one the memory. Not proved live; no run named the program that read the tagged slot.

**Proof of what changes** (`texbuf_family_modes`, wave 32, SPIR-V bytes `=0` -> default -> `=1`): `PS_ResetExposure` 30,668 ->
34,508 (4 image writes, `=1` the same), `PS_CalculateExposure` 34,556 -> 38,504, `PS_SetExposurePrevious` 31,724 ->
35,564; byte-identical to `=0` under the default: `PS_CompositeNMB`, `PS_CompositeNMBNoise`, `PS_PedAlphaPrepass_70522ddb`,
`PS_AlphaPrepass_eb34a03f`, `PS_ShadowRender_CSM_ST_SOFT8`, `CS_PedStandardSkinning_9/_11`, `CS_PosOnlyLodSkinning`
(`=1`: +1..3 % pixel, +8..15 % skinning). The exposure stores land in texel `(0,0)` (no index) and `(i, 0)` (`idxen`),
the texel `PS_CompositeNMB*` reads with `image_load` (`tests_texbuf`, simulator).

**What a GPU run must show.** The `1x1 R32G32B32A32_SFLOAT` rows of `PS_ResetExposure` / `PS_CalculateExposure` in
`passes.md` (luma 0.129..0.157 in `w55`) are the programs' *render-target* exports, which `w55` and `w56` showed identical
with the tag on and off: they cannot move. The typed store goes to a different 5x1 texture and only
`PS_CompositeNMB*`'s output and everything after it can change. Counters (`counters-*.json`): `uav.tex_tagged` > 0
means the 5x1 texture was tagged and the branch can fire; `uav.tex_placed_small` > 0 with `uav.tex_tagged` 0 means the
exposure texture is a placed texture with a device address, which the guard keeps untagged: then the default does
nothing and the next step is a stamp that writes the width for such a view without touching `+12` (a new word).
Each kind logs one `info` line (`texture UAV tagged as a buffer-form view (first)` / `placed texture UAV with a
device address stays untagged (first)`) with the key and shape.
||||||| a187d4a1
## Translation-semantics items that were "open" (2026-12-19)

Source: Vodka `6a4f304`. Each item's vodka code, the console semantics, what ours did, and what was
done. Proof is CPU only (simulator vs `victory-isa-ref`, unit tests); nothing here ran on the GPU.

| item | vodka | ours | status |
|---|---|---|---|
| Cube / subresource bounds saturation | `0baee1c`: D3D12 host code (`descriptor/host.rs` `in_texture_desc`, `resource.rs` `Layouts::state`). A barrier's `[first, first + count)` subresource range is computed with `saturating_add` (MAX counts reach the edge at a non-zero start), and an SRV cube / cube-array view is accepted only for `depth >= 6`, `first < depth`, and `NumCubes <= (depth - first) / 6`. | No such code path: we do not replay the title's subresource barriers (the recorder places its own), and a title view reaches a Vulkan range only through `view_shape::resolve` (`first.saturating_add(layers) <= image layers`, cube = 6 layers, cube array `saturating_mul(6)`) and `view_from_rel`/`for_shape`/`cast_plan` (`rel >= mips` -> no view). Both agree with vodka's table on every D3D12-valid row. Gaps found: `ImageView::depth_from_mip` / `stencil_from_mip` computed `mips - base_mip` unchecked (every caller had checked first). | **same** (a). Test `view_shape::tests::cube_requests_are_served_like_vodkas_validation` replays vodka's table; the two view fns now return `Err` for a first mip past the chain (defence in depth, no behaviour change for existing callers). Rows with a "to the end" `u32::MAX` count are vodka's own convention, not a D3D12 view: not ported. |
| Precision through divisions (#1141) | `larp-shader/src/emit/bitcode.rs` (`strict_fp_insts`, `strict_fp_cone`, `may_be_non_finite`): their DXIL optimizer adds `fast`/`nnan`/`ninf` flags and contracts `fmul + fadd` into `FMad`; #1141 keeps the cone of position/depth outputs and of every `isSpecialFloat` / `fcmp ord` check strict, and keeps expected infinities (`1.0 / 0.0`, `log2(0.0)`). | There is no such optimizer to hold back. `v_rcp_f32` is one `OpFDiv` and `x / y` stays `x * rcp(y)` (console structure); `fadd`/`fsub`/`fmul` are `NoContraction` (`builder/arith.rs`), `VICTORY_MAD_UNFUSED` keeps `v_mad_*` as two roundings; modules declare `SignedZeroInfNanPreserve` on devices that offer it (`float_controls.rs`, `VICTORY_INFNAN_PRESERVE`); the SPIR-V optimizer never reassociates floats; `VICTORY_RCP_ROUND` already ports the 1 ulp correction (#3251). | **same** (a). New cases in `tests_diff11_vodka.rs`: `v_rcp/rsq/sqrt/log/exp` on zero, +-inf, NaN, huge and tiny values equal the reference (finite results within 1-4 ulp), a `v_cmp_class_f32` non-finite check of the result sees what the reference's result is, and all 256 `x * rcp(y)` pairs match bit for bit. Not provable on the CPU: that the *driver* honours the preserve mode (NVIDIA offers it; the pipeline log prints the float-controls bits). |
| Zero-check skipping (#1065) | `bitcode/opt.rs` `fold_scaled_integer_guards`: `select(x == 0.0, 0.0, x * k)` with `x` an `uitofp`/`sitofp` and `k` a positive normal constant becomes `x * k`. | Our unpack idiom is `v_cvt_f32_ubyte{0..3}` / `v_cvt_f32_u32` then `v_mul_legacy_f32` by the scale; the legacy DX9 zero rule is the "guard". `finite.rs` (`VICTORY_LIFT_LEGACY_MUL`, default on) proves an integer conversion is finite, so the exact expansion (two compares, an or, a select) never exists in the module. What remained was the repair `fmul + fadd +0.0` (finite times finite, which `-0.0` needs). New fact `POSZ` (not NaN, sign bit clear: unsigned conversions, positive constants) and `VICTORY_LIFT_LEGACY_POS` (default on, keyed): two finite `POSZ` factors multiply plain, since their product is never `-0.0`. A negative or `-0` scale, or an unknown factor, keeps the add or the expansion. A literal `v_cmp_eq_f32 0; v_cndmask` guard is left as the console wrote it (a compare and a select per channel, which ptxas can fold). | **fixed** (b): vodka's outcome (`cvt * k` is one `OpFMul`) now holds for every positive factor pair, not one pattern; default on, keyed (a translator change: needs the usual warm). New cases: `ubyte0..3 x {1/255, 1/65535, 1, 2, 0.5}` over all 256 byte values: the multiply is emitted plain (`local_counts`) and equals the reference and vodka's guarded form; a negative / zero scale equals the reference; `positive_factors_lift_to_a_plain_product` fixes `lift_of` per fact pair and `positive_pairs_match_the_reference_bit_for_bit` runs `cvt_u32 x {7 scales}` against the reference (a zero channel is `+0.0`). The literal-guard peephole is **not ported** (perf only, no measured cost). |
| T# fields read as numbers (`CS_MinTimestepReduce`) | Not in vodka's translator as a rule: its replacement path covers only the V# count (`by_hash/counted_views.rs`, ported as `VICTORY_COUNTED_VIEWS`). | **Already done here** (the "Open" bullet below was stale): `emitter/tsharp.rs` + `tsharp_reads.rs` (`334e3220`, `f81b7a61`, `VICTORY_TSHARP_FIELDS`, default on, keyed). A program that reads words 1..=5 of an 8-dword `s_load` as numbers gets width / height / base level / last level / type / depth rewritten from an `OpImageQuerySizeLod` + `OpImageQueryLevels` of the image the slot names. `the_census_reads_the_fields_of_min_timestep_reduce` covers f85a2c1918c69d74. | **fixed** (b), earlier; doc corrected. |
| Mesh records as one dimension (`CS_CalcChunkOffsets`) | `by_hash/code.rs` patch `0x89a2_528d_b866_59d0` (mov v5, v6 = 1) | The patch is ported (`630ae2b3`). New: the general rule the old note asked for, in the indirect clamp pass: `VICTORY_MESH_ONE_DIM=1` (runtime, no warm, **opt-in**). The push block was full, so mesh limits carry the marker `lim_y == lim_z == 0` (no real limit is 0); the shader then rewrites every mesh record to `(x, 1, 1)` and checks `x` alone against the x limit, the total and the sign bit. Dispatch limits never carry the marker. | **fixed, opt-in** (b). The compiled shader (simulator, rebuilt from the changed GLSL; `spirv-val` and the "embedded module is the glsl" test pass) equals the Rust rule on the edge records and 400 random ones for marked and unmarked limits (`indirect_clamp/tests_one_dim.rs`). Default off: it changes every indirect mesh draw and has not seen a GPU. |

GPU commands for the runner. `VICTORY_LIFT_LEGACY_POS` (default on) and the translator edit change the translator hash, so the next load needs the usual warm (batch it with the other emitter merges; `=0` restores the old lift and is keyed, so an A/B of it needs `--ab-live ... --ab-warm-only` first). `VICTORY_MESH_ONE_DIM` is a runtime switch (clamp pass), no warm:

```sh
# Mesh one-dimension rule. Expect an identical picture to plain (the CalcChunkOffsets patch and
# the rule agree); in the clamp log the absurd/zeroed mesh counts must not rise.
HEAVY_EXCLUSIVE=1 scripts/gpu ./target/release/victory-soak --window --ab-live \
  'plain,mesh1=VICTORY_MESH_ONE_DIM=1' --ab-skip-warm --ab-passes --max-rss 20480 \
  --out target/loop/v1 -- ./target/release/victory run <title.exe> --execute
```

The rule would let the per-program patch be dropped (`code_patch.rs`) after one load with the patch
removed and the switch on shows the same tessellated draws. Expected gain of the whole set: none
measured; `LIFT_LEGACY_POS` removes one `FADD` per unpacked channel where a positive-zero repair was emitted
(not counted over the archive; expect a fraction of a millisecond a frame at most).

## Colour trace of w103 `at-80`: teal skin, purple background, "RED-ONLY" exposure (2026-12-19, CPU-only read of the dump)

Run `target/loop/w103-ab/0-plain/at-80`. Numbers are from `magick -alpha off`, sRGB -> linear, class = G-buffer RT0 alpha.

- **`#90 PS_ResetExposure` RED-ONLY is a display artefact, not a defect.** The console program (`victory shader-info --disasm`
  `11fb74ca366b6960`) ends `v_cvt_pkrtz v2,v10,v0; v_cvt_pkrtz v3,v0,v1; exp mrt0 v2,v2,v3,v3 compr`:
  R = `v10 = exp2(v0)`, G = B = `v0` = log2 of that (clamped exposure), A = the loaded luminance alpha. The dump has R = 0.3536
  = 2^-1.5, so G = B = -1.5; the PNG clips negatives to 0 and `passes.md` says `NaN / Inf / neg = 0 / 0 / 1` (the one pixel).
  `cells.txt` prints the *max* per channel (0), which is why it reads as red-only. Flag `RED-ONLY` on a signed target is a false
  positive: check the `neg` column first.
- **Background haze is a missing-geometry symptom.** RT0 (#8) alpha is 0 on all background pixels (ground, buildings, most
  trees: only the cars, palm, bin and the two characters are drawn; 44 % of the frame has alpha != 0 including skin 20 %,
  white cloth 12 %, hair 4 %). Alpha 0 = sky, so the lit target shows sky + `#64 PSSpotLightAtmosphericVolumetric`
  (480x270, 100 % covered, R:G:B = 0.71:0.17:1, the same chroma as the lit background 0.71:0.16:1) with nothing in front.
  A flat purple background is that fog integrated to far depth over absent terrain. It is not tonemap/exposure.
- **Skin/cloth teal is in the lit target, not introduced later.** Albedo (#8) is warm (skin 0.34/0.17/0.10 linear). Dividing
  lit (#58) by albedo gives the illumination colour per class: skin (0.024, 0.109, 0.154), white top (0.031, 0.127, 0.175),
  dark vest (0.017, 0.113, 0.170): the same cyan-blue chroma for every material, so it is the light, not a material/SSS
  evaluation. Other places show other illumination: police car door (0.26, 0.14, 0.06, warm lamp), palm trunk (0.03, 0.02, 0.075,
  purple), so light colours are decoded correctly (an R<->G swap would turn the orange lamp yellow-green). Teal key + magenta
  fill is the title's cinematic night grade; it is probably the title's own look, but the fill that makes skin read warm
  (ambient/probe GI, SSS red scatter, the missing world bounce) is partly absent.
- **#77 -> #106** (DOF/lit copy -> final): linear gain R x1.47, G x1.51, B x1.17 on skin; B drops 22 % of its mean. The tonemap
  is `PS_CompositeNMBNoise`; it reads texels 2, 3 and 4 of the 5x1 `R32G32B32A32_FLOAT` post-parameter image with
  `image_load` (`v6 = 2`, `3`, `v14 = 4`), and the 3D grade LUT with `image_sample` (3D, at 0xb50). Texels 0/1 are what the three
  exposure pixel programs store (`buffer_store_format_xyzw`, offset 0 and `idxen` index 1), so nothing on the GPU path found here
  writes texels 2..4: they are title CPU data. Their values and the baked grade LUT (`CS_LUT3D*`, `CS_BakeACESWithGamutCompressLUT`)
  were not dumped. w103 predates the narrowed `VICTORY_UAV_TEX_BUFFER` default (no `uav.tex_tagged` counter, 82,632
  `uav.tex_addr0`).
- **Decided by a GPU run (one load, `--frame-dump --dump-at 80`):** the 5x1 image bytes (texels 0..4) and the grade 3D LUT
  at the composite draw: `VICTORY_DUMP_VIEWS=2b01576397e1cc14,11fb74ca366b6960,c3079a6b081e8e9c` (composite, reset-exposure, SSSResolve views),
  plus `VICTORY_DUMP_IMAGES` for the `CS_LUT3DBlend4WithTonalAdjustments` target and the `#64`/SSS targets. A neutral-gradient
  LUT (identity) at the grade output would say the grade is off; texel 2..4 > 0 would show the title wrote them.
- **w108 (main 8bb595e3, plain + `--frame-dump`, end-of-run dump at frame 4621, 2026-12-19):** the window frame
  (`target/loop/w108-pic/window.png`) is a coherent night cutscene with the title's DOF; the lit HDR target (#79,
  `TL_PS_*`) at 2560x1440 shows natural skin (not teal), coherent hair strands with no tile fringe, and background
  geometry (lit building windows, street lights, a palm) with no purple haze. So the w103 at-80 teal/haze reading was
  that capture's moment (geometry still streaming), not a standing defect. #98 (`VS_TiledHairBlur` scratch) holds stale
  tiles outside the hair tiles by design; nothing of it reaches the shown frame. The composite (`PS_CompositeNMBNoise`)
  here reads the 1x1 `R32G32B32A32_FLOAT` exposure target `0x200056a6000` written by `PS_CalculateExposure` (pass #109,
  R 0.129), not a 5x1 image. The run stopped at 73 s on the 20 GiB PSS ceiling (PSS 15.2 GiB at 20 s), before `--dump-at 80`.
- **Correction to "background haze is a missing-geometry symptom" (w108):** RT0 alpha (the material id) is not a sky
  test. In w108's G-buffer RT0 (#5, `pass-5-20037bd7000.png`, 53.6 % alpha != 0 vs w103's 44.3 %) the palm fronds, the
  building outline and lit windows write small or zero alpha, and the lit target #79 shows that geometry lit. w103 at-80
  was 11 s after a late world (69 s); w108 reached it at 32 s. Use scene depth (`CS_GenerateMaterialMasks`' depth SRV), not
  RT0 alpha, before calling geometry missing.
- **w111/w112 picture runs (main 0788d2c3, 2026-12-19):** street wide shot at 62 s is coherent
  (`docs/status/w112-street-2026-12-19.jpg`: palms, buildings, car, both characters, clean faces). **Open defect:** in the
  shocked-expression close-up (w111 at-65) the woman's face has hard-edged dark triangular facets already in G-buffer RT0
  albedo (`docs/status/w111-face-facets-2026-12-19.png`: RT0 | lit | post); calm-expression shots of the same face are clean.
  Per-vertex data (blend shapes / wrinkle weights / skinning stream) is suspected, not lighting.

## w118 face facets: the hex-tiled layer is not the miscompile (CPU, 2026-12-19)

- **The face is `PS_DeferredPedTexturedNC` `4768db2bb62abfb1` + `MS_VS_PedTransformPreSkinD` `df82680aff070967`** (draw #326 at
  `w118-face/at-67`), not `a08d5dedcc10d0b7` (the same code, her arms and body). The two programs differ by 2 KB of
  `image_sample` counts only.
- **What the code does** (`victory shader-info --disasm`, 6.8k lines, wave64, starts `s_wqm_b64`): a loop over detail layers
  (`0xdc0..0x16c8`, count = dword 0 of the CB at table `+0x180`, 128-byte records at table `+0x40`; a layer is skipped when its
  three texture indices are zero). Per layer: a Mikkelsen-style triangle grid in UV (`v_fract`, `v_cmpx_gt_f32` picks the rhombus
  half, 3 grid vertices), a per-vertex random rotation/offset from `fract(sin(dot) * 43758.5)` and a noise `image_sample`, then
  `image_sample_d` of the detail maps at the offset UV. The **gradients are built by hand**: `ds_swizzle_b32` quad broadcasts
  (`0x8000` = lane 0, `0x8055` lane 1, `0x80aa` lane 2) of the unrotated UV, differenced and scaled by `s39`, passed as
  `[dsdh, dtdh, dsdv, dtdv, s, t]`. The layer weight is `image_sample_lz` of a mask map (`v48`); the accumulation
  (`v_fmac` into `v19/21/22/46/47/67..75`) runs under `v_cmpx_lt_f32 exec, 1e-4, v48`, i.e. **only where the mask weight is above
  1e-4**: an expression (wrinkle) mask, which fits "shocked face only", not distance.
- **Whole-wave CPU proof** (`archdiff/tests_ped_hex.rs`; `ARCHDIFF_PS_AS_CS=1 ARCHDIFF_STAGE=ps ARCHDIFF_WG=4768db2bb62abfb1
  ARCHDIFF_PS_THREADS=64 ARCHDIFF_MAX_BYTES=40000 ARCHDIFF_NO_UB=1`, host wave 32): the four gradient registers after both
  `image_sample_d` are exact on all 64 lanes for 16 seeds, and our SPIR-V builds the same `Grad` pair (checked by hand in
  `ps4768.spvasm`: `dPdx = (s39*du/dx, s39*dv/dx)`, `dPdy = (s39*du/dy, s39*dv/dy)`). The grid weights and the sample
  coordinates match on 6 of 8 seeds and differ in the 3rd decimal on the others: `fract(sin(x) * 43758.5)` magnifies the
  last bits of `v_sin_f32`, so the random cell offset differs, not the shape. With 2 layers forced through the CB
  (`ARCHDIFF_CB='9:180:0:0x2;9:40:0:<records>'`) and a constant texel the whole program matches on seed 7.
  `ARCHDIFF_TEXEL_ALT` is not usable here: the reference applies it to gathers differently from the translation.
- **Not a swizzle-from-inactive-lane problem either:** the swizzles sit at top level under the WQM exec (no divergence above
  them in the SPIR-V: all `OpSelectionMerge`s before `%7645` have merged), so `shuffle_from_exec` sees every quad lane.
- **Next lead:** the data, not the code. The calm expression is clean with the same programs, the accumulation is gated on the
  mask weight, and the weights come from per-vertex wrinkle/blend data. Compare the layer CB and the mask texel for draw #326
  in a clean and a facet frame, and the MS's interpolants 2 (`attr2.xyzw` -> `v59/v60/v55/v56`) and 9..11. GPU check below.

## Rechecked at `da4549a` (v0.8.1, 2026-12-19) on 2026-12-22

| change since `6a4f304` | ours |
|---|---|
| `599d6c4` rounded point samples: `CS_MinMaxGenerateMipMaps` point-samples at `u = n/w` with `TRUNC_COORD` clear; nudged by 1/512 texel | **ported, generalised** (`VICTORY_POINT_SNAP`, on, `=0` old; `emitter/point_snap.rs`): every explicit-level 2D sample with a literal XY-point S# snaps to the texel centre on the 1/256 grid. The host sampler's filter no longer matters; `VICTORY_SHARP_ALU` makes this program's `s_brev_b32` S# a literal. Implicit-derivative and non-literal samples: open |
| `599d6c4` cube arrays (layer = face + 8 * slice) | **same** (`image_ext::cube_layer`) |
| `599d6c4` `SUN_TILE_PACK` is now on by default (`LARP_SUN_TILE_PACK=0` off) | not needed: both flag fields are at most 4 bits already (see its row above), code words `0x1330`, `0x1354` |
| `599d6c4` shadow-mask sampling body wave-local at wave 32 | speed; ours is `VICTORY_LANE_EXACT_LOOPS` |
| `599d6c4` submerged volumetric columns | underwater only, not looked at |
| `9eaebdc`, `e4cf540`, `7fc1ea0`, `678d3ed` | D3D12 limits, their mip bias, their lighting split, overlay: **c** |
| `65c272d`, `8df4d24`, `136d72f` streamed textures and caches | runtime of their layer, not compared |

The ray-tracing replacement shaders belong to the ray-tracing areas.

## Read Maps and stand-in formats (2026-12-26)

| vodka | ours |
|---|---|
| `larp-gpu/src/copyback.rs` `mapped`, `lock_mode`: a read lock of a texture the card writes is answered with a readback buffer filled behind each writing submission; no wait | **ported** (`list/map_readback.rs`, `map_readback/lock.rs`; `VICTORY_MAP_READBACK`, on, `=0` old). Differences: title memory stays the answer until the card has written the texture, and again after a write lock; row pitch is the console's |
| `apps/larp/src/copyback.rs`: replaced title functions for the water's CPU views and readback items | **open**: these do not come through `Map` |
| `larp-gpu/src/resource.rs` `target_format`: 86 -> 28, 115 -> 28, 67 -> 10 where the host refuses render target or typed UAV | **ported, off** (`target/stand_in.rs`, `VICTORY_FORMAT_STAND_IN=1`): textures with the unordered-access flag only. The title asks for a UAV of a full-screen format-86 target in every run |

## Killed pixels run on for their quad (2026-12-26)

| vodka (`6a4f304`) | ours |
|---|---|
| `larp-shader/src/structure.rs` `live_quad_sources`, `Atom::QuadLive`; `emit/lower.rs` `quad_live`, `quad_blocks`: past an alpha test a lane leaves only when no real pixel of its quad is live; where the quad's lanes may be apart, none leaves | **ported, off** (`VICTORY_QUAD_KILL=1`; `structure/quad_live.rs`, `emitter/quad_kill.rs`). Differences: a program takes the rule only if every store, atomic and valid-mask export past the kill is proved to run under an EXEC made from the live mask, otherwise it stays per lane; `=all` never leaves early (vodka's form on AMD hosts) |
| `helper_reads_own`: in a pixel program a helper takes its own value for `v_readfirstlane` | not ported, not checked |
