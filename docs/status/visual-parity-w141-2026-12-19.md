# Visual parity audit of w141 at-66 (2026-12-19, CPU-only read of dumps and console disassembly)

Run `target/loop/w141-ab/{0-plain,2-plain}/at-66/` (and side 1, `1-bvh_audit_precise-0`, as a second camera), warm, windowed.
`lit-world: gbuffer 74% | lit 91% | post 57% | final 72% | #63 dark on material 6.4%`. All numbers below are from the PNGs
(`magick x.png -alpha off`) and `passes.md`; nothing was run on the GPU. **No code changed; no fix was proved**, see "Why no fix".

## Verdict on the picture

The shown frame is close to a correct frame of this title: a night street, the two characters lit with skin, cloth, cap and
beard resolved, bokeh, vignette and the chromatic edge of `PS_GaussianAberrativePrePassWithVignette`, DoF on the hands (side 1).
Pictures: `0-plain/at-66/shown.png`, `2-plain/at-66/shown.png`, `1-bvh_audit_precise-0/at-66/shown.png` (different shot; the title
cuts between them, so the sides' means differ: 0.0625 / 0.0619 / 0.10 luma, 0.0549 for side 3).

Closed or not reproduced here, so remove them from the open list:

- **"Lit scene ~1000x dimmer than the sky" is gone.** The sky paraboloid `#4` (`ps_sky_paraboloid_reflection`) is max luma 0.016, mean
  1.6/1.9/2.3 /255 at night; `#63` has skin 0.1-0.3, buildings 0.1-0.4 (`pass-63-*.cells.txt`), the street lamp 412 (a real lamp: cell
  x 14, y 3 = the orange light at (948, 222) in `shown.png`). Exposure is consistent: `#94` `PS_CalculateExposure` (1x1) reads
  `(0.536, <negative>, 0, 0)` (RED-ONLY is the PNG clamping a negative `log2 e`; the program exports `e, log2 e, ...` with one
  `exp mrt0 ... compr`, 1 negative texel in the table), so it is not a defect.
- **Skin and hair unlit (class 29 / 6): fixed.** Skin B/R 0.60 -> 0.51 lit (albedo -> lit); hair is lit (below).
- **TAA black / washed-out alternation: not reproducible from these dumps** (one frame per side; the sides agree at 0.062 luma and
  the final pass `#110..#117` chain is non-degenerate). Needs consecutive frames, see the runner command.
- **`#123` `PS_BlitDiffuse` "first empty pass after content"**: RGB 0 %, alpha 11.1 % = the two cinematic letterbox bars (alpha 255,
  black), i.e. the UI layer with no UI. Correct; the `picture checks` line is a false positive for this pass.
- **`#76/#77` `PS_HeatHaze*` RED-ONLY** (max 7/255, 2-4 % coverage): a one-channel haze strength in a UNORM target (the program ends
  `exp mrt0 compr` of four values; the others are 0 where there is no haze). Almost certainly a false positive of the flag; no visible
  effect. `#79`/`#81`/`#83`/`#86` "neg" counts are the signed CoC and motion-vector channels of FP16 targets (by design).
- `#83` (`PS_SingleDrawBlurLow`, hair-blur scratch) is garbage outside the hair tiles by design (`docs/vodka-rules.md`); nothing of
  it reaches `shown.png`.

## Ranked visual defects

| # | defect | where | shader / hash | evidence | owner / state |
|---|---|---|---|---|---|
| 1 | **Hair lighting: blotchy and yellow-olive.** Her brown hair (albedo mean 82/65/50, B/R 0.61) lights to 43/32/15 (B/R 0.34), with yellow blobs of 10-30 px over grey strands; the skin keeps its blue term (B/R 0.60 -> 0.51). `PS_SingleDrawBlurLow` smooths it to flat yellow-green in `shown.png`. His blond hair/beard is plausible; hers is the clear mismatch. | `#63` lit target, hair pixels = RT0 alpha 6 (43k px) | `TL_PS_NoDir_PBR_MATERIAL_HAIR` `ce74af93`, `CS_GenerateShadowMasks_HairOnly` `0c9f3d9e`, `PS_SmhLocalShadow` `5a0f06bd` (+ `VS_HairStrandGeometry` `c429b8f8`), blur `b79db565`/`72c42ad7` | crop of `0-plain/at-66/pass-63-20004790800.png` (780,280)+400x400 next to `pass-5-200294d3000.png`; **not 8x8 tiles**: mean abs luma step across an 8-aligned column boundary is 13.2 against 12.5-12.9 inside (16: 13.3 / 12.4-13.2), rows 12.9 vs 11.9-12.3, i.e. +4 %, noise | `docs/status/hair-{lit,h2,h3,h5,h7}-2026-12-19.md`: open; h8 capture pending. w135: skipping `0c9f3d9e` blackens the hair in 8x8 blocks, skipping `5a0f06bd` keeps it yellow and blackens a face, so the plain look is the local-light hair shadow maps darkening it |
| 2 | **Red pupils** (side 0: two clear red dots; side 2: faint; side 1: none). Albedo irises are grey-green in `#5`. | `#63`, eyes | `TL_PS_*_PBR_MATERIAL_EYE_RETROREFLECTION` family (`2e79e26b`, `26e276da`, ...) | `0-plain/at-66/pass-63-*.png` crop (880,540); `pass-5-*` | Probably intended (the title has a retroreflection eye material: lamp/camera-axis red-eye) and view dependent; **unverified**, vodka has no per-hash rule for it. Low priority |
| 3 | **Dark but G-buffer-covered regions**, 6.4 % of material pixels: distant left palms, the left road, strips of the car windscreen (white in `darkmask`: lit < 1 %). The left half of `#63` is a flat ~0.001 (pure ambient floor) while the right buildings are 0.1-0.4. Plausible for a night shot lit by one lamp, but the flat 0.001 is what a missing local-light / probe contribution also looks like. | `#63` cells x < 6 | tile lighting `TL_PS_PBR_MATERIAL_STANDARD` `70b2acaf`, `PSPointLight` etc. | `pass-63-20004790800.cells.txt`; mask made as `#5 alpha > 0 AND #63 luma < 1 %` | Open, no reference: needs vodka's same frame to call it |
| 4 | `PS_HeatHaze` / `picture checks` flags (#76/#77 RED-ONLY, #123 empty) | | `fd8826c7` `9d5b113b` `68671a41` | above | Report tooling false positives, not picture defects |

Not defects in this frame: `#58` windRipples constant 0.498 (no rain), `#68` volumetric spot light (dark, 87 % covered, max 0.09),
`#87` motion blur 1.3 % (nothing moves fast), `#3` UI atlas 1.7 %.

## Facts added about hair (CPU, from the console disassembly)

- `PS_SmhLocalShadow` `5a0f06bd` (448 B, 58 instructions) per fragment: pixel place `((y & 1) << 1) | (x & 1)`, bit `1 << place`;
  `mask = s_buffer_load_dword(table 1 CBV, s13 * 0x150 + 0x8c) >> 24` (the record array is the SRV at table 0 `+648`, stride 336;
  `s13` is the instance/draw index user SGPR); `v_cmpx_eq_u32 exec, 0, mask & bit` kills the fragments whose bit is clear; the others
  write `mrtz = (noise <= 2*c) ? clamp(c0 * length(interp xyz)) : 1.0` with `noise = fract(fract(0.0669 * (x+50.29) + 0.00584 * (y+50.29)) * 52.98)`
  (an interleaved-gradient noise). Our `Shape::Kill` (`emitter/guard.rs`) turns the `vm` export of a cleared lane into `OpKill`, so the
  kill itself is translated; **what is not known is whether record `+0x8c >> 24` holds the title's mask at our record time**
  (a stamped root-table record; `VICTORY_QUAD_MASK` is a different path: the pipeline's `OMSetSampleMaskX`, default off, never run on a GPU).
- Skin vs hair channel balance (this frame): skin albedo B/R 0.60 -> lit 0.51; hair 0.61 -> 0.34. A hair absorption model
  (`albedo^k`, k ~ 2.5 here) saturates colour by design, so some of the warm tint may be the title's own look; the blobs are not.
- No program of the hair chain has a test that reaches its stores/exports on live-like inputs (`hair_shadow_mask_tiles` is vacuous, see
  `hair-lit`; there is **no** test of `5a0f06bd`).

## Why no fix

Everything that could be proved on the CPU about the top defect was already tried by the hair series (h1-h8: translation of
`ce74af93` matches on seeded inputs, kill path present, G-buffer albedo right). The remaining question is a *live input* question
(the record word `+0x8c`, the shadow maps' texels, the four look-up images `t79-t82`, the hair mask), which the dumps in w141 do not
hold (`at-66` has `.cells.txt` for `#63` but no image dump of the hair program's slots). Inventing a switch that changes the hair
shading without that input would be guessing, so none is added.

## Runner command (one load; runtime switches only, no warm, nothing keyed)

Combines the h8 plan (`docs/status/hair-h7-zero-gbuffer-2026-12-19.md`) with the new input: the `5a0f06bd` record and the shadow-map
side by side with `VICTORY_QUAD_MASK=1`. Warm first with the load's own env if the SPIR-V cache was changed since w141. Machine load < 16,
`free -g` available >= 14.

```sh
# A. hair stage inputs at three times (plain), then B. the same two sides with the local shadow skipped
VICTORY_PASS_TARGETS=1 VICTORY_SNAPSHOT_BUDGET_MIB=1024 \
VICTORY_DUMP_VIEWS=ce74af936e809178,5a0f06bd2a3a5098 \
VICTORY_DUMP_VIEW_BIN=/home/desu/proj/Bloody/target/loop/p1-hair/views \
VICTORY_DUMP_IMAGES='<the h6 spec for ce74af936e809178: the 32 slots it reads + :rt0>' \
HEAVY_EXCLUSIVE=1 scripts/gpu ./target/release/victory-soak --window --for 85 --stall 30 --max-rss 20480 --frame-dump \
  --dump-at 62,66,70 --out target/loop/p1-hair -- ./target/release/victory run <title.exe> --execute
# then read the record: in views/f<frame>, the 5a0f06bd block's table 0 +648 SRV, element = the draw's s13, byte 0x8c, top byte
# = the 2x2 mask (0xf = keep all four pixels). A top byte of 0 or 0x5/0xa/0x3/0xc on every hair shadow draw, or a mask that
# differs from the draw's (x,y) pattern, is the defect; 0xf with a wrong map is the translation / depth range.
```

TAA / exposure flicker, if it still matters: `--frame-dump` on 30 consecutive frames (as `c17-bin` did) and read `post.r0+128`
(see `docs/vodka-rules.md`, "Exposure state is the lux-compression vector").

## Needs a warm?

No: this change is documentation only.
