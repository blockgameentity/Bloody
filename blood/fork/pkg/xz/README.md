# xz

Pure-Blood, zero-`unsafe` XZ stream codec with no capabilities and no FFI.

## Decoder

```blood
let bytes: Vec<u8> = xz.decompress(input, max_out)?
```

- `decompress(input: [u8], max_out: u64) -> Vec<u8> fails { Error }` — one-shot decode; `max_out` is a hard cap on decoded bytes appended (`0` admits only empty output). Default caps: `DEFAULT_MAX_OUT = 64 MiB`, `DEFAULT_MAX_DICT = 64 MiB`, `DEFAULT_MAX_BLOCKS = 65_536`.
- `decompress_with(input, options: Options) -> Vec<u8> fails { Error }` — explicit `max_out`, `max_dict`, `max_blocks`.
- `decompress_into(input, options: Options, mut out: Vec<u8>) -> u64 fails { Error }` — appends to `out` and returns bytes appended; `max_out` bounds only the new bytes, and `out` is restored to its prior length on error.
- `Options.default()` — default limits above.

Decoding is in-memory and bounded: memory is proportional to decoded output plus a fixed LZMA probability model, and no allocation is made from declared sizes. History for LZMA matches lives in the output buffer, so `max_dict` is a policy cap on the filter's declared LZMA2 dictionary size; `xz -9` (64 MiB dictionary) fits the default.

### Supported XZ subset

- Stream header/footer magic, flags, header CRC32, footer CRC32, Backward Size, index CRC32, and footer/header stream-flag agreement.
- Single or concatenated XZ streams with optional four-byte-aligned zero stream padding between/after streams; trailing garbage and misaligned padding fail `TrailingData`.
- Multi-block streams and multi-record indexes: block header CRC32, optional compressed/uncompressed sizes, zero padding, index record validation `unpadded_size = header + compressed + check`, LZMA2 filter `0x21` with property validation (dictionary property 0..40, `lc + lp <= 4`, `pb <= 4`), and block bounds.
- LZMA2 stored chunks (`0x01` dictionary reset, `0x02` continuation) and LZMA compressed chunks (all reset modes 0..3, new/continued state, probabilities, and dictionary history, multiple chunks per block), with distance/dictionary/output bounds and strict range-coder completion.
- Integrity checks: `None` (0), `CRC32` (1), `CRC64` (4, CRC-64/XZ), and `SHA-256` (10).

Refused explicitly with named `Error` variants: unknown check IDs (`UnsupportedCheck`), filter chains with anything other than one LZMA2 filter such as Delta or BCJ (`UnsupportedFilter`), dictionary caps (`DictionaryTooLarge`), output caps (`OutputTooLarge`), block caps (`TooManyBlocks`), declared/actual size mismatches (`SizeMismatch`), index/footer agreement (`IndexMismatch`, `FooterMismatch`), header/block/index/footer CRCs, block/buffer truncation (`Truncated`), malformed framing/VLIs (`Malformed`), corrupt LZMA2 streams (`Corrupt`), integrity mismatches (`ChecksumMismatch`), bad magic (`BadMagic`, `BadFooterMagic`), and trailing bytes/padding (`TrailingData`).

Not supported: streaming decode (input must be in memory), building filter chains (Delta/BCJ), XZ streams larger than the caller's limits, or LZMA1 (`.lzma`) containers.

## Encoder

```blood
let archive: Vec<u8> = xz.compress(input)
let archive_crc32: Vec<u8> = xz.compress_with(input, xz.EncodeOptions { check: xz.Check.Crc32 })
```

`compress` / `compress_with(input, options: EncodeOptions)` emit valid XZ streams with real LZMA2 compression and stored fallback. All four checks are available via `EncodeOptions.check` (default `CRC64`), in a single block with index, footer, and block padding.

Encoder subset and bounds:
- Fixed LZMA properties `lc=3, lp=0, pb=2` (props byte `0x5d`) and XZ block dictionary property `0x0c` (256 KiB), matching the `xz -0` dictionary window.
- Input is split into 128 KiB chunks with dictionary continuity: a compressed first chunk uses reset mode 3, following compressed chunks keep state, probabilities, and dictionary with reset mode 0 (a stored chunk forces the next compressed chunk to reset state/properties with mode 2 while keeping the dictionary). Range coding reuses the decoder's probability model and offsets.
- Symbols are literals (normal and matched), new matches, long rep-distance matches (`rep0`..`rep3`), and short 1-byte `rep0` matches. The bounded match finder uses a 4-byte hash chain (depth 14 over a 131072-slot head table) plus a 32768-slot 3-byte head table for short matches, a 256 KiB dictionary window, 8-byte word match comparison, cost-guided match selection, and one-step lazy parsing for new matches (up to 32 bytes, lookahead chain depth 2).
- Inputs of 1–8 bytes emit stored chunks directly without allocating match-finder tables (a first compressed chunk needs at least 11 bytes). Larger inputs emit a chunk stored whenever its compressed form is not smaller or exceeds LZMA2's 64 KiB compressed-chunk cap, so incompressible data expands only by XZ framing (about 68 bytes for 100 KB), while repeated text and patterned binaries shrink substantially.
- Bounded and deterministic: greedy/lazy parsing only (no optimal parser), fixed window/chunk/chain limits, no allocations from untrusted size claims. Every output stream is standard XZ and is verified with XZ Utils `xz -t` and `xz -dc`.

## Checks and helpers

`crc64`, `crc64_from` (takes a seeded finalized CRC-64/XZ and input bytes, returns the finalized CRC-64/XZ, so `crc64(d) == crc64_from(0, d)`), `crc32`, `Check.{size,id}`, `lzma2_dict_size`, and `lzma2_dict_prop` are exported.

## Tests

`pkg/xz/xz_tests.blood` embeds real XZ Utils 5.8.4 fixtures: empty and stored streams, CRC64/CRC32/None/SHA-256, compressed LZMA2, multi-chunk state continuation over 3 MB output, 3-block indexes, non-default `lc=0, lp=2, pb=1`, malformed/truncated/limit cases, encoder compression/fallback roundtrips across chunk boundaries and checks, dictionary-continuity and rep-distance/reset-after-stored-chunk tests, and a byte truncation plus single-bit-flip sweep. External verification also covered 70 KiB–3 MB raw/compressed/mixed streams, 46-block files, all checks, and `xz -t` / `xz -dc` on encoder output for repeated text, prose, binary runs, patterned/mixed data, chunk-boundary sizes, and random fallback.

```sh
blood check pkg/xz/
blood test pkg/xz/
blood lint pkg/xz/
```
