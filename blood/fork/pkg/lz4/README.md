# lz4

Pure-Blood, zero-`unsafe` LZ4 block and LZ4 Frame Format v1.6.4 compression and decompression,
with one-shot and streaming XXH32 checksums (no capabilities required, no FFI).

## API
- **Constants:** `DEFAULT_MAX_OUT` (`64 MiB`), `MAX_BLOCK_INPUT` (`0x7e00_0000`)
- **Blocks:** `compress_bound`, `compress_block`, `compress_block_into`, `compress_block_slice`,
  `compress_block_slice_accel`, `compress_block_with_dict`, `compress_block_with_dict_into`,
  `compress_block_slice_with_dict`, `compress_block_slice_with_dict_accel`, `decompress_block`,
  `decompress_block_into`, `decompress_block_slice`,
  `decompress_block_slice_at`
- **Frames (v1.6.4):** `compress_frame`, `compress_frame_into`, `compress_frame_with_options`,
  `compress_frame_with_scratch_into`, `decompress_frame`, `decompress_frame_into`,
  `decompress_frame_with_scratch_into`, `decompress_frame_slice` (decodes into a caller slice
  without zero-filling; wildcopy scratch bytes past the returned length stay strictly within `dst`).
  All frame decoders also accept legacy `lz4 -l` frames (`0x184c_2102`, including the v1.6.5
  zero-size end marker) and skippable frames.
- **Types & checksums:** `CompressScratch`, `DecompressScratch`, `FrameOptions`, `BlockSize`,
  `Error`, `Xxh32`, `xxh32`
