# One image access per 2D sample (`VICTORY_SAMPLED_ARRAYS`, 2026-12-26)

Off by default, keyed (a load needs a warm), runtime-coupled. **Never compiled or run when written.**

- **Why two today.** A `Texture2D` instruction may meet a plain 2D view or a 2D-array view, and the SPIR-V image type must
  be the view's. `image_ext::with_sample_alias` branches on the descriptor's stamped tag and emits the sample in both arms.
- **`=1`.** Every `TYPE_2D` view gets a one-layer `TYPE_2D_ARRAY` twin (`victory_vulkan::image::array_twin`), and Set 1 holds
  the twin, the stand-in's included. The shader takes one array sample at layer 0; a tag that is neither 2D nor 2D array
  reads slot 0, as before. The stamped tag does not change.
- **Unchanged decisions.** 2D loads and size queries of a view tagged 2D array still read the stand-in; cube, 1D-array and
  2D-array instructions keep two arms (their fallback reads the twin); 3D and 1D are untouched; an unbound shadow lookup
  is still 0. Set 2, attachments and captures keep the plain views. `VICTORY_DESC_HEAP=1` turns the switch off.
- **Expected (from the instruction census, not measured):** `a08d5ded` 141 -> ~72 image operations, `4768db2b` 139 -> ~71,
  `225f7456` (TAA2_Resolve) 76 -> ~38, and no branch per sample. Loads still have a uint and a float arm.
- **Costs.** One more `vkCreateImageView` per 2D view (`vk_create_image_view`), one more operand per sample.
- **Limits.** Not for `--ab-variants` (the host side is one per process). A capture replays only with the value it was made with.
- **Check:** `cargo nextest run -p victory-spirv-emit sampled_array`, `-p victory-vulkan array_twin`, and by hand
  `sampled_arrays_census --run-ignored all`.
