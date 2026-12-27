# msgpack

Pure-Blood MessagePack encoder, bounded decoder, zero-copy streaming cursor and incremental chunked framer, owned flat-tape DOM (`Doc`), mutable value tree (`Value`), extension codec, and Timestamp (`ext -1`) implementation. `caps: []`, zero dependencies beyond `std`, zero FFI, and zero `unsafe`.

## Example

```blood
// Streaming encode (reusable warm buffer, zero steady-state allocations)
let w: msgpack.Writer = msgpack.Writer.with_capacity(256u64)
w.write_map_len(3u32)
w.write_str("id")?
w.write_uint64(42u64)
w.write_str("ts")?
w.write_timestamp(msgpack.Timestamp.new(1_700_000_000i64, 123_456_789u32)?)
w.write_str("trace")?
w.write_ext(7i8, [1u8, 2u8, 3u8, 4u8])?

// Zero-copy streaming decode
let r: msgpack.Reader = msgpack.Reader.new(w.view_of())?
let fields: u32 = r.read_map_len()?
let k0: [u8] = r.read_str_bytes()?  // UTF-8 validated, 0 allocations
let id: u64 = r.read_uint64()?
let _ = r.read_str_bytes()?
let ts: msgpack.Timestamp = r.read_timestamp()?
let _ = r.read_str_bytes()?
let ext: msgpack.ExtRef = r.read_ext()?
r.expect_end()?

// Compact owned flat-tape DOM
let d: msgpack.Doc = msgpack.Doc.decode(w.view_of())?
let id_node: msgpack.Node = d.get(d.root(), "id")?
assert d.as_uint64(id_node) == .Some(42u64)

// Mutable owned tree round-trip
let v: msgpack.Value = msgpack.decode_value(w.view_of())?
let roundtrip: Vec<u8> = msgpack.encode_value(v)?
```

## API

**Wire coverage:** all MessagePack forms `0x00..=0xff` — positive/negative fixint, `nil`, `bool`, `uint 8/16/32/64`, `int 8/16/32/64`, `float 32/64` (IEEE 754 big-endian; exact bit preservation for signed zero, subnormals, infinities, and NaN), `fixstr`/`str 8/16/32`, `bin 8/16/32`, `fixarray`/`array 16/32`, `fixmap`/`map 16/32` (arbitrary value keys), `fixext 1/2/4/8/16`, `ext 8/16/32`, and reserved `0xc1` rejection.

**Encoding (`Writer`):** always emits the shortest legal wire form for integers, strings, binaries, arrays, maps, extensions, and timestamps. `Writer.clear` reuses a warm buffer; chunked payload streaming uses `write_str_header`, `write_bin_header`, or `write_ext_header` followed by `write_raw_bytes`. `encode_value` and `write_value` encode trees.

**Decoding (`Options`, `Reader`, `validate`):** bounded decoder with defensive defaults: `max_bytes = 64 MiB`, `max_depth = 128`, `max_elements = 1_048_576`, per-type array/map/string/binary/ext limits, and UTF-8 validation enabled by default. Rejects allocation bombs (for example `0xdd 0xffffffff`) against remaining bytes and configured caps before allocating. `Reader` is `Copy` (64 bytes) and provides zero-copy typed reads (`read_map_len`, `read_str_bytes`, `read_uint64`, `read_timestamp`, `read_ext`, `expect_end`), pull events (`next_event`), iterative `skip_value` / `read_raw_value` / `validate` (0 heap allocations up to depth 128), and multi-value stream iteration.

**Framer:** splits arbitrary byte chunks, including 1-byte reads, into complete, validated top-level values. `ValueSpan.Chunk` is zero-copy with 0 allocations when a value fits in one chunk; `ValueSpan.Buffered` uses a bounded reusable carry buffer with incremental UTF-8 and Timestamp validation across chunk seams.

**Owned DOM:** `Doc` (`decode_doc`, `Doc.decode`, `Doc.decode_bytes`, `Doc.decode_into`) is a compact owned flat-tape DOM: 16-byte `Copy` nodes plus an owned wire slab, with `O(1)` subtree skip and `O(1)` drop. It uses 2 heap allocations on small/medium documents (1 when moving `Bytes`, 0 on warm `Doc.decode_into`), is independent of the input slice, and validates UTF-8 and timestamps by default (controlled by `Options`). Accessors include `root`, `get` (returns `Option<Node>`), `at`, `array_iter` / `map_iter` (zero-allocation `Copy` cursors), `as_uint64`, and `to_value`.

`Value` (`decode_value`) is a mutable recursive owned tree canonicalizing integers (`Uint` for `>= 0`, `Int` for `< 0`), preserving `F32`/`F64`, insertion-ordered `Map(Vec<Entry>)`, `Ext`, and `Timestamp`. `Value` provides borrowed access via `get_view`. `decode_value` and `read_value` traverse nested containers recursively up to `Options.max_depth`; `Writer.write_value` encodes recursively and `Writer.write_value_with_depth` accepts an explicit depth limit.

**Timestamp and extensions:** `Timestamp.new(seconds: i64, nanoseconds: u32)` validates `nanoseconds` in `0..=999_999_999`. Type `-1` automatically encodes/decodes timestamp 32 (`fixext 4`), timestamp 64 (`fixext 8`), and timestamp 96 (`ext 8`, 12 bytes, including negative pre-1970 timestamps). Rejects `nanoseconds >= 1_000_000_000` and invalid payload lengths. Extension values use `ExtRef` and `Writer.write_ext`.

## Caps and FFI

`caps: []`, zero FFI, zero `unsafe`, and only `std`.

## Limitations

- `decode_value` / `read_value` / `write_value` recurse up to `Options.max_depth` (default `128`); `Doc.decode`, `skip_value`, `validate`, and `Framer` are fully iterative and stack-safe for arbitrary `max_depth`.
- `Value.Map` and `Doc` store map entries in wire order (supporting arbitrary non-string keys), so `get` / `get_view` performs a linear scan over entries, with `O(1)` subtree skipping in `Doc`.
- No `@derive(msgpack.*)` macro is included yet; typed records encode/decode via `Writer` and `Reader`.

## Testing

```sh
blood test pkg/msgpack/
```
