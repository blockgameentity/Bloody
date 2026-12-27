# gguf

Pure-Blood, zero-copy GGUF v2/v3 header, KV metadata, and tensor-table validator and reader (`namespace gguf`, `caps: []`, zero `unsafe`, zero FFI, zero dependencies). `inspect`, tensor lookup/iteration, and all KV readers except `Span.to_str`, `KvEntry.to_str`, and `get_str` allocate zero heap memory (verified with `@budget(max_heap_allocs: 0)` test wrappers in `gguf_tests.blood`).

Every read is bounds-checked and integer-overflow-safe against `u64` wraparound, nested array depth bombs, excessive counts/lengths, invalid booleans, non-power-of-two alignments, and malformed tensor descriptors. Callers pass a `[u8]` slice (full file or leading header prefix) and receive typed values or `None` instead of traps.

## Files

- `gguf.blood` — wire constants and safety limits (`MAGIC_LE`, `DEFAULT_ALIGNMENT`, `MAX_TENSORS`, `MAX_KV`, `MAX_ARRAY_DEPTH`, `MAX_ARRAY_LEN`, `MAX_STR_LEN`, `MAX_DIMS`, `MAX_GGML_TYPE`), core types (`Status`, `ValueType`, `Span`, `BlockLayout`, `Info`, `TensorInfo`), `block_layout`, `inspect`, `inspect_strict`, and zero-allocation tensor iteration/lookup (`TensorIter`, `find_tensor`, `find_tensor_bytes`, `tensor_data_span`).
- `gguf_kv.blood` — zero-allocation KV metadata streaming, lookup, and decoding (`KvEntry` with `as_*` / `to_str` decoders, `ArrayInfo`, `StrRead`, `KvIter`, `find_kv`, `find_kv_bytes`, `get_u8`, `get_i8`, `get_u16`, `get_i16`, `get_u32`, `get_i32`, `get_u64`, `get_i64`, `get_f32`, `get_f64`, `get_bool`, `get_str_span`, `get_str`, `get_array_info`, `read_str_span`, `skip_value`).
- `gguf_tests.blood` — unit, truncation, adversarial-limit, KV-decoding/iteration, tensor-lookup/iteration, zero-allocation budget, and seeded mutated-header tests.

## Notes

- `inspect(buf, file_size)` returns `Status.Ok` when the header, KV metadata, and full tensor table are valid (and fit within `file_size` when non-zero; pass `0` when inspecting a standalone header buffer without a known file size). `Status.NeedMoreBytes` indicates the prefix is valid so far and preserves `version`, `tensor_count`, `kv_count`, `kv_parsed`, `tensor_table_offset` (once all KV entries are parsed), `tensors_checked`, and any already-read `general.*` fields.
- `TensorInfo.dims` stores up to `MAX_DIMS` (4) extents with unused trailing entries (`>= n_dims`) set to `1` (matching `ggml`'s `ne[4]` convention). `TensorIter.new(info)` and `KvIter.new(info)` return empty iterators when `info.status != Status.Ok` and fuse to `None` on exhaustion or truncated/malformed input. `tensor_data_span(info, t)` computes the overflow-checked absolute payload `Span` (`info.data_offset + t.offset`, `t.byte_len`) for slicing via `Span.slice`.
- `KvIter.next` skips the previous entry's value payload lazily on the following call so stopping early on a match (as in `find_kv_bytes`) does not scan a large matched array.
- `Span.to_str`, `KvEntry.to_str`, and `get_str` validate UTF-8 via `std.text.from_utf8_slice` and return an owned `str` (or `None` on invalid UTF-8). All other readers allocate nothing; `get_str_span` / `KvEntry.as_str_span` return a byte `Span` into `buf`.
- `get_u8`, `get_u16`, `get_u32`, and `get_u64` (and matching `KvEntry.as_*`) accept the matching unsigned tag or a non-negative same-width signed tag; `get_i8`, `get_i16`, `get_i32`, and `get_i64` (and matching `KvEntry.as_*`) accept the matching signed tag or a same-width unsigned tag that fits without overflow.
- `get_array_info` validates the array header (`elem_type` and `count <= MAX_ARRAY_LEN`) in O(1) without scanning element payloads; iterate string arrays with `read_str_span` or skip values with `skip_value`.

- `inspect` permits unordered or overlapping tensor data offsets, duplicate tensor names, and nested arrays up to `MAX_ARRAY_DEPTH` (4) while remaining strictly zero-allocation. Duplicate or wrongly typed reserved `general.*` keys (`general.architecture`, `general.name`, `general.alignment`, `general.file_type`) are rejected.
- `inspect_strict(buf, file_size)` enforces the additional `ggml` `gguf.cpp` header/layout rules: rejects empty, NUL-containing, or duplicate KV keys (`Status.BadType`); rejects nested arrays including empty `Array`-of-`Array` headers (`Status.LimitExceeded`); rejects tensor names `> 63` bytes (`STRICT_MAX_TENSOR_NAME_LEN`, i.e. `GGML_MAX_NAME - 1`) or containing a NUL byte (`Status.BadTensor`); rejects duplicate tensor names (`Status.BadTensor`); requires each tensor offset to equal `align_up(prev_end, alignment)` starting from `0` (`Status.BadTensor`); and requires `file_size` (when non-zero) to include the final tensor's alignment padding without `u64` overflow (`Status.TruncatedFile`). Unlike `inspect`, it allocates temporary span `Vec`s (plus `std.slice.sort_by` scratch for large counts) proportional to parsed KV entries and tensor descriptors (nothing when counts are `0`). It does not check UTF-8 validity of non-reserved strings or future `ggml`-specific tensor semantics.

## Tests

```sh
blood check pkg/gguf/
blood test pkg/gguf/gguf_tests.blood --engine native
blood lint pkg/gguf/
```
