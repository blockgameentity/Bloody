# arrow

Pure-Blood, zero-`unsafe` Apache Arrow columnar arrays, validity bitmaps, zero-copy slicing,
schemas, record batches, SIMD/SWAR compute kernels, and interoperable Arrow IPC (Streaming and
Random-Access File / Feather v2 formats, with optional `LZ4_FRAME` and `ZSTD` body compression).
No capabilities required, no FFI (`caps: []`).

## Supported Data Types

- **Null & Boolean:** `Null`, `Boolean` (LSB-first bit-packed)
- **Fixed-width primitives:** `Int8`, `Int16`, `Int32`, `Int64`, `UInt8`, `UInt16`, `UInt32`,
  `UInt64`, `Float32`, `Float64`, `Date32`, `Date64`, `Time32` (`Second` / `Millisecond`),
  `Time64` (`Microsecond` / `Nanosecond`), `Timestamp` (`Second` / `Millisecond` / `Microsecond` /
  `Nanosecond`, optional timezone), `Duration`, `Decimal128` (`precision: 1..=38`, `scale`)
- **Variable & fixed binary / text:** `Utf8`, `LargeUtf8`, `Binary`, `LargeBinary`,
  `FixedSizeBinary`
- **Nested & dictionary:** `List`, `LargeList`, `FixedSizeList`, `Struct`, `Dictionary`
  (`Int8..64` / `UInt8..64` keys, ordered or unordered, IPC replacement and delta dictionaries)

## Core API

- **Buffers & Bitmaps:** `Buffer` (O(1) `into_slice`, compact `slice`), `BufferView`,
  `NullBuffer` (zero-allocation when all-valid, bit-offset aware, SIMD `u8x32.popcount`,
  `NullBuffer.and`), `NullView`, `BitmapBuilder`, `NullBuilder` (lazy allocation until first null),
  `count_set_bits`, `copy_bit_slice`
- **Schema & Batches:** `DataType`, `TimeUnit`, `DictKeyType`, `Field`, `MetadataEntry`, `Schema`
  (`index_of`, `project`, `validate`), `RecordBatch` (`new`, `with_row_count`, `new_empty`,
  `column`, `column_by_name`, `project`, zero-copy `into_slice` (O(columns) with column-vector
  allocation across top-level and nested structs, plus O(len) per partially null column
  including nested struct children), compact `slice`), `BatchLayout`
- **Arrays & Builders:** `Array`, `NullArray`, `BooleanArray`, `PrimitiveArray`, `BinaryArray`,
  `FixedSizeBinaryArray`, `ListArray`, `FixedSizeListArray`, `StructArray`, `DictionaryArray`,
  `PrimitiveView`, `BoolView`, `BinaryView`, `FixedSizeBinaryView`, typed builders
  (`Int8Builder`, `Int16Builder`, `Int32Builder`, `Int64Builder`, `UInt8Builder`, `UInt16Builder`,
  `UInt32Builder`, `UInt64Builder`, `Float32Builder`, `Float64Builder`, `BooleanBuilder`,
  `StringBuilder`, `LargeStringBuilder`, `BinaryBuilder`, `FixedSizeBinaryBuilder`) and bulk
  `Array.from_*` constructors
- **Compute Kernels:** `sum_i64`, `sum_i64_view`, `sum_i32`, `sum_i32_view`,
  `sum_i32_wrapping_view`, `sum_f64`, `sum_f64_view`, `min_i64_view`, `max_i64_view`,
  `gt_i64_view`, `ge_i64_view`, `lt_i64_view`, `eq_i64_view`, `gt_f64_view`, `filter_sum_i64_view`, `filter_primitive`, `filter_binary`,
  `filter_boolean`, `filter_array`, `filter_batch`, `count_bytes_eq_view`, `total_bytes_len_view`
- **Interoperable Arrow IPC (v5 FlatBuffers):**
  - **Streaming format:** `StreamWriter`, `StreamReader` (`next_batch` owned and `next_layout`
    zero-copy over `[u8]`), `write_stream`, `write_stream_with`, `read_stream`, `read_stream_with`
  - **File format (Feather v2):** `FileWriter`, `FileReader` (`num_batches`, `read_batch`,
    `read_batch_layout`), `write_file`, `write_file_with`, `read_file`, `read_file_with`
  - **Options:** `IpcWriteOptions` (`alignment: 8 | 64` (other values coerce to `8`),
    `compression: .None | .Lz4Frame | .Zstd`),
    `IpcReadOptions` (`max_message_bytes`, `max_decompressed_bytes`)

## Scope & Limitations

- **Supported endianness:** Little-endian Arrow IPC (`Endianness.Little`) only; big-endian schemas
  fail closed with `Error.UnsupportedType`.
- **Omitted Arrow types:** `Float16`, `Decimal256`, `Interval`, `Map`, `Union` (dense/sparse),
  `RunEndEncoded`, and `Utf8View` / `BinaryView` / `ListView` / `LargeListView` fail closed with
  `Error.UnsupportedType`; `Tensor` and `SparseTensor` IPC messages fail closed with
  `Error.InvalidHeader`.
- **Zero-copy `BatchLayout`:** Applies to uncompressed flat columns; typed view accessors are
  `primitive_view`, `bool_view`, and `binary_view` (there is no `fixed_size_binary_view` or
  `null_view` — `FixedSizeBinary` and `Null` columns are exposed via `column_span`). Compressed or
  nested/dictionary batches use owned `next_batch` / `read_batch`.
- **IPC layout validation:** Non-empty `Buffer` descriptors may not overlap within a record
  or dictionary batch; zero-length descriptors may share offsets. Owned and zero-copy readers
  reject overlapping non-empty ranges with `Error.InvalidBuffer`, even if a larger data limit
  would cover their copies. File footer blocks (records and dictionaries together) must have
  nonzero metadata lengths and nonoverlapping ranges, or open fails with `Error.InvalidHeader`.
- **Owned IPC reads:** `max_decompressed_bytes` (256 MiB by default) limits the bytes
  materialized by each `decode_record_batch_ipc`, `StreamReader.next_batch`, or
  `FileReader.read_batch` call, and cumulatively across all batches returned by `read_stream`,
  `read_stream_with`, `read_file`, or `read_file_with`. Uncompressed, compressed, and raw-fallback
  buffers count at their decoded size; each use of a dictionary value array counts its own
  data and nested metadata. Each record also costs a fixed 16-byte base plus its cloned
  schema and nested field/timezone metadata: 16 bytes per field node and metadata entry,
  plus string bytes for each copy. Explicit all-valid bitmaps count even when discarded,
  as does padding included in `Buffer.length`; alignment gaps do not count.
  `max_message_bytes` (64 MiB by default) independently caps each wire metadata header and
  logical owned metadata. Direct and incremental record reads get one metadata budget per
  batch; the collecting helpers share one across the returned schema, the vector and record
  headers, and every batch's schema and arrays. This includes array/field/type storage and
  every copy of names, custom metadata and timezones, including copies retained by nested
  arrays and dictionary columns. Collectors charge the top-level schema before collecting
  records and move it out of the reader on success. Dictionary decode separately charges
  cached array metadata, a temporary single-field schema copy (with resolved dictionary IDs),
  and decoded, compacted, and any merged array metadata against the same limit. Direct
  dictionary and record decoding also charges its schema dictionary index, including any
  sorting pairs. At reader open the
  index is bounded independently by the message limit; readers then reuse their validated
  schema and update retained metadata and dictionary-byte totals on each installation. Direct
  dictionary validation can use one maximum-depth path's worth of bounded index scratch
  before charging the actual index bytes and admitting any resolved type or array copies.
  If the full index cannot fit, a structural walk still checks the target ID and delta
  eligibility; cross-field dictionary-ID conflicts are diagnosed only when the index fits.
  For dictionary batches, `max_decompressed_bytes` also bounds total retained dictionary
  bytes, decode headroom, and cumulative delta-concatenation work. This dictionary accounting
  includes nested field metadata, timestamp timezones, and each referenced inner dictionary
  copy. The materialized and logical models independently charge overlapping metadata;
  `max_message_bytes` accounts for the full logical storage of records, arrays, fields,
  types and metadata entries, plus the caller-visible collection schema and vector header.
  Collections that previously fit each batch separately may now require a higher
  `max_message_bytes`; raise the corresponding limit for larger valid inputs or read
  incrementally. Budget exhaustion returns `Error.SizeLimit`. These are logical-byte
  limits: input bytes, reader-internal state, unused vector capacity, allocator overhead
  and validation/codec scratch are outside the result budget, as are batches retained
  across independent reads. Zero-copy layouts do not materialize array data or nested
  field trees.
- **Delta dictionaries:** `isDelta: true` concatenation onto an existing dictionary supports
  primitive, boolean, fixed-size binary, and binary/UTF-8 (including large) dictionary values;
  concatenating `Null` or nested (including dictionary-valued) values fails closed with
  `Error.UnsupportedType`.
- **Compute scope:** Provides core scan, reduction, predicate, and filter kernels for flat
  columns. `filter_array` and `filter_batch` support `Null`, `Boolean`, fixed-width primitive, and
  variable-size binary/UTF-8 (`BinaryArray`) columns; `FixedSizeBinary`, nested, and dictionary
  columns fail closed with `Error.UnsupportedType`. Take, hash joins, and sorting are outside this
  package.
