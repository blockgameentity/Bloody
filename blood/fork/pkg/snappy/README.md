# snappy

Pure-Blood, zero-`unsafe` Snappy raw block and Snappy framing format (`.sz`, 2013-10-25 spec)
compression and decompression with masked Castagnoli CRC-32C checksums, bounded decoding, no
capabilities (`caps: []`), and no FFI.

## Wire Formats

- **Raw Snappy** (`format_description.txt`): little-endian 32-bit varint uncompressed length
  preamble (`0..=2^32 - 1`) followed by literal (`00`), Copy-1 (`01`), Copy-2 (`10`), and
  Copy-4 (`11`) tokens.
- **Snappy Framing Format** (`framing_format.txt`, `.sz`, `application/x-snappy-framed`):
  10-byte stream identifier chunk (`0xff 0x06 0x00 0x00 "sNaPpY"`), compressed (`0x00`) and
  uncompressed (`0x01`) chunks of at most `65,536` uncompressed bytes protected by masked
  CRC-32C (`((crc >> 15) | (crc << 17)) + 0xa282ead8`), padding (`0xfe`), reserved skippable
  (`0x80..=0xfd`), rejection of reserved unskippable (`0x02..=0x7f`), and concatenated streams.

## Public API

- **Constants:** `DEFAULT_MAX_OUT` (`64 MiB`), `MAX_RAW_INPUT` (`2^32 - 1`),
  `MAX_FRAME_CHUNK` (`65,536`), `FRAME_STREAM_IDENTIFIER`
- **Errors & Scratch:** `Error`, `CompressScratch`, `DecompressScratch`
- **Checksums:** `mask_checksum`, `unmask_checksum`, `masked_crc32c` (masked Castagnoli CRC-32C
  via `std.hash.crc32c`)
- **Raw blocks:** `compress_bound`, `uncompressed_length`, `compress`, `compress_into`,
  `compress_slice`, `decompress`, `decompress_into`, `decompress_with_scratch_into`,
  `decompress_slice`
- **Framed streams (one-shot & slice):** `compress_frame`, `compress_frame_into`,
  `compress_frame_with_scratch_into`, `decompress_frame`, `decompress_frame_into`,
  `decompress_frame_with_scratch_into`, `decompress_frame_slice`
- **Framed streams (incremental streaming):** `FrameEncoder` (`new`, `write_into`, `flush_into`,
  `finish_into`), `FrameDecoder` (`new`, `feed_into`, `finish`, `total_written`)

## Bounded Decoding & Safety Guarantees

- Every allocating decoder enforces a hard caller-supplied `max_out` cap (`0` admits only empty
  output; on any error, `*_into` helpers restore `out` to its prior length).
- Allocating raw decoding validates declared uncompressed lengths above `4,096` bytes against
  Snappy's theoretical maximum expansion (`1 + 64 * ((body_len - 2) / 3) + tail`, where `tail` is
  `0`/`1`/`11` for remainder `0`/`1`/`2`) before allocating, rejecting crafted varint bombs even
  when `max_out == std.u64.MAX`. Declarations of `<= 4,096` bytes skip that pre-check and remain
  bounded by `max_out` (cold `DecompressScratch` allocates at least `4,096` bytes); framed
  compressed-chunk header validation applies the same `> 4,096`-byte threshold.
- Framed decoding enforces `<= 65,536` uncompressed bytes per chunk, skips padding and skippable
  chunks without buffering their payloads in streaming mode, and verifies every chunk's masked
  CRC-32C. Streaming `FrameDecoder` enforces the hard wire-length ceiling (`393,225` bytes) and
  uncompressed-chunk `max_out` budget at the 4-byte chunk header, early-validates compressed-chunk
  varint/expansion bounds within the first 9 payload bytes before buffering split chunks, and
  restores both `out.len()` and `total_written()` on error.
- `decompress_slice` and `decompress_frame_slice` never write past the decoded length (and keep
  all SIMD wildcopy slack strictly inside `dst[0..target_len]`).
- Steady-state `compress_slice`, `decompress_slice`, and `decompress_frame_slice` perform zero
  heap allocations (verified via `@budget(max_heap_allocs: 0)`).

## Interoperability

Verified bidirectional byte-exact interoperability across 15 workloads (Google Snappy's 11
`testdata` files plus 4 synthetic workloads) + empty against **Google Snappy 1.3.1** (raw,
including rejection of official `baddata1/2/3.snappy`) and **`golang/snappy` v1.0.0** (framed).
