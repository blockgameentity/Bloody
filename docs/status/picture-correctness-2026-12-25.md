# Picture correctness & vodka parity (2026-12-25)

CPU-only audit and fixes against vodka (`6a4f304` / v0.7.7) and newest captures under `target/loop/w2*/`.
No game load, no GPU run, no `nvidia-smi`.

## Concrete defects seen in captured frames

`w254-wave30-quiet` is the newest run with PNG captures (`w255`–`w258` have no `at-*/` PNGs).

- **Stretched skin slabs / triangular shards (intermittent):** cause found, see `lost-dispatch-2026-12-25.md`.
  - `w240-wave17a-18bde-vis-gpu/at-90/shown.png` (left behind trucker cap): cop's head/torso replaced by huge dark-teal/black stretched slabs.
  - `w251-wave28-untimed-fps/at-90/pass-7-200250e2800.png` (`+1750+250`, 450x400) & `shown.png` (`+2650+400`): diagonal skin slabs from cop's left eye/cheek toward nose/beard.
  - `w241-wave19-full-vis-gpu/at-90/pass-7-20068343000.png` (`+650+150`, 500x500) & `shown.png` (`+1000+250`): jagged triangular skin shards over/under cop's left eye. Clean in `w254/at-100/pass-7` and `w246/at-90/pass-7`.
- **Black/speckled fence privacy-mesh panels:** `w254-wave30-quiet/at-100/pass-7-200187f4000.png` (`+1000+500`, 600x400) and `at-90/pass-7`: `#000000` rectangles with sparse white/blue/green dots (needs real-game/vodka reference).
- **Cop nameplate & right chest pocket:** solid `#000000` nameplate and dark rectangular patch under pocket button consistently in `w254/at-100`, `w251/at-90`, `w246/at-90`.
- **Window vertical stripes (unverified art vs UV):** `w254/at-90/pass-7` (`+1000+150`, 600x320), vertical streaks beside horizontal blinds (likely drapes).
- **Woman's hair (`w254/at-90/pass-56`):** 1:1 crop shows fine 1-px dithered strands, no 8x8 yellow blobs; teal sheen aligns with cyan police light.
- **`w254` runtime counters:** `dual_source.rewritten=35` (0 refused/fallback), `quad_mask.rewritten=609` (`611/611` twins, 0 refused), `interlock.device=1` (0 unsupported), `hazard.stale_image_read=0`, `srv_swizzle.shapes=0`, `uav.tex_tagged=13063`, `uav.tex_addr0=612160`.

## Vodka vs ours rule comparison (7 families)

| Family | Rule | Vodka | Ours | Status / impact |
|---|---|---|---|---|
| Translator | `R11G11B10_FLOAT` subnormal encode rounding | (N/A) | `fadd 0.5; ConvertFToU` (half-up) vs doc's RTNE | **Fixed** (`VICTORY_UF_SUBNORM_RTNE=1`, opt-in, keyed, **warm required**; 32 ties for R/G, 16 for B) |
| Translator | `pack2` 16-bit VS/MS outputs & PS `row2 == row` | `half_outputs` / `half_input_partners` | `VICTORY_PACK2_CHANNELS` (default on) | Ours more general (9,527 containers changed, 1,169 PS high-half reads fixed) |
| Translator | `round16` (`MODE` bits 3:2) | `round16_after` / `round16` | `emitter/round16.rs` (`VICTORY_MODE_ROUND`, on) | Ported (390 PS write mode 3) |
| Translator | `swizzle_exec` (inactive lane 0) | per-hash (`CS_AlphTransmissionPrefilterMip`) | `emitter/lds.rs` (`swizzle_exec`) | Ported |
| Translator | `v_cmp_class_f32`, `v_cvt_rpi_i32_f32`, `v_rcp_f32` round | `lower.rs` | `compare.rs`, `trans.rs`, `rcp_round.rs` | Ported & diff-tested |
| Translator | `SUN_TILE_PACK` (`0x7c6d_ae8c_1b0c_607b`) | 2-word code patch (`0x1330`, `0x1354`) | none | Title-code edit, not an ISA translation bug |
| Descriptor | `LARP_ARRAY_VIEWS` (2D desc -> 2DArray view) | opt-in `draw.rs:309` | none | Open; check if any draw binds 2D to 2DArray |
| Descriptor | `raw_window` (unaligned structured -> raw + shift) | `descriptor/host.rs:3402` | none | Open |
| Format | `R32_UINT` <-> `R9G9B9E5` cast | `formatviews.rs` `(42, 67)` | `MUTABLE_FORMAT | EXTENDED_USAGE` + `alias_inherit` | Ported (`target/placed.rs`) |
| Format | `target_format` stand-ins (86->28, 115->28, 67->10) | `resource.rs:284` | `target/stand_in.rs`, `VICTORY_FORMAT_STAND_IN=1` (off, 2026-12-26) | Ported, not run. 86 is asked for as a UAV in every run and refused; 67 and 115 were not seen as RT or UAV |
| Format | `family()` range `(60, 64)` vs `(60, 65)` | `(60, 65)` includes `A8_UNORM` | `(60, 64)` (0 callers) | **Vodka wrong**: DXGI `A8_UNORM` (65) is not in `R8_TYPELESS` (60) family |
| Blend | `integer_target`, `dual_source`, `CB_BLEND0..7_CONTROL` | `pipeline/host.rs:167` | `VICTORY_INTEGER_BLEND` (on), `dual_source.rs`, `translate.rs` | Ported (`gfx10_blend` matches GFX10 fields) |
| Depth | `DB_DEPTH_CONTROL` / `STENCIL_CONTROL` / `REFMASK` | `pipeline/host.rs:219` | `depth_stencil.rs` (bit 3 `DEPTH_BOUNDS_ENABLE` ignored) | `depth_bounds` unhooked (`list/state.rs:619`); 0 warnings in `w254` |
| Raster | `cull_mode`, `front_face`, `depth_bias`, `depth_clip` | `pipeline/host.rs` passes full desc | GPL `pipeline_library.rs:391` hardcodes `NONE`, `CLOCKWISE`, `FILL`, bias/clamp off | Culling landed in `e01461dd`; depth bias still open |
| Tiling | Thick 3D `Tail::offset` | 3D-swizzled (`larp-formats/src/texture.rs:633`) | un-swizzled 2D `offset` | **Fixed** in `victory-formats/src/texture.rs` (no warm, zero GPU cost) |
| Tiling/Resolve | `dim`, `padded_dim`, `pattern`, `slice_size`, depth twin | `larp-formats/src/texture.rs`, `resource.rs:411` | `victory-formats/src/texture.rs`, `target/depth_twin.rs` | Match |

## Fixes landed (branch `t3/picture-correctness-vodka-parity`)

1. **`crates/victory-formats/src/texture.rs`**: compute thick 3D `Tail::offset` from the 3D swizzle pattern (`pattern[0][tx] | pattern[1][ty]`) instead of the raw 2D offset, matching `Layout::offset(mip, 0, 0, 0)` and vodka. Zero GPU cost; **no warm needed**.
   - Test: `cargo nextest run -p victory-formats -- texture::tests::thick_3d_tail_offset_matches_layout_offset texture::tests::deep_volumes_keep_their_chain_in_each_slabs_tail texture::tests::tiled_tail_only_mips_keep_their_offsets` (3/3 passed).
2. **`VICTORY_UF_SUBNORM_RTNE=1` (opt-in, keyed)**: `typed_format_conv.rs` (`uf_encode`) and `typed_format_branch_conv.rs` (`uf_encode_c`) emit `Glsl::RoundEven` instead of `fadd 0.5` + truncate for `R11G11B10_FLOAT` subnormals. Keyed in `victory-shaders/src/{fast_cache,emitter}.rs`. Zero/negative GPU cost (drops constant `0.5`). **WARM REQUIRED when enabled.**
   - Test: `cargo nextest run -p victory-spirv-emit -- uf_rtne` (2/2 passed); `cargo check -p victory-shaders --tests` passed.

## What one screenshot load should show

- Running with `VICTORY_UF_SUBNORM_RTNE=1` (after warm): no regression on `R11G11B10_FLOAT` typed-UAV outputs (very faint dark/low-energy texels round ties-to-even instead of biasing +1 ULP upward).
- Separately, to investigate the intermittent cop skin-slab defect (`w240`/`w241`/`w251`), capture the cop G-buffer pass (`pass-7`) and skinning dispatch inputs on a failing frame, and check `PA_SU_SC_MODE_CNTL` culling/winding in the PSO cache before enabling `set_cull_mode`.
