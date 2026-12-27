# brotli

Pure-Blood RFC 7932 Brotli decoder with no capabilities and no FFI.

## Key exports

- `Error` (`Truncated`, `InvalidStream`, `OutputTooLarge`, `TrailingGarbage`), `DEFAULT_MAX_OUT` (`67_108_864`), and `Bits` (bit-stream reader) live in `brotli.blood`
- `decompress(input: [u8], max_out: u64) -> Vec<u8> fails { Error }` and `decompress_into(input: [u8], max_out: u64, mut out: Vec<u8>) -> u64 fails { Error }` live in `brotli/decode.blood` (alongside `fast`, `huffman`, `state`, and `tables` under `brotli/`)

## Tests

```sh
blood check pkg/brotli/
blood test pkg/brotli/
```
