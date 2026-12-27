# bitmap

Pure-Blood dense and Roaring (32-bit and 64-bit) bitmaps with SIMD-accelerated set operations and portable Roaring Format Specification wire interoperability. `caps: []`, zero FFI, zero `unsafe`, no dependencies beyond `std`.

## Types

| Type | Domain | Representation | Wire format |
| --- | --- | --- | --- |
| `Dense` | `0..Dense.MAX_BITS` (`2^30`) | Canonical trimmed `Vec<u64>` (no trailing zero words) | Portable little-endian `"BDNS"` v1 |
| `Roaring` | `0..=u32.MAX` | Sorted `keys: Vec<u16>` + inline `Container` (`Array`, `Bitset`, `Run`); bitsets canonical little-endian (`bit i` at `bytes[i >> 3] & (1 << (i & 7))`) | Standard 32-bit Roaring Portable Spec (`12346` / `12347`) |
| `Roaring64` | `0..=u64.MAX` | Sorted `highs: Vec<u32>` + `buckets: Vec<Roaring>` | Standard 64-bit Roaring Portable Spec |

## API

### `Dense`

- Construction: `Dense.new`, `with_capacity`, `from_words`, `from_range`, `from_slice`
- Mutation: `insert`, `remove`, `toggle`, `insert_range`, `remove_range`, `flip_range`, `clear`, `shrink_to_fit`
- Queries: `contains`, `len`, `word_len`, `is_empty`, `words`, `min`, `max`, `next_set`, `rank`, `select`, `range_cardinality`, `contains_range`
- Set ops: `union`, `intersection`, `difference`, `symmetric_difference`, `*_with`, `*_count`, `is_disjoint`, `is_subset`, `is_superset`
- Iteration & codec: `for_each`, `to_vec`, `iter` (`Dense.Iter.next`), `encoded_size`, `encode`, `encode_into`, `decode`, `decode_prefix`
- Traits: `std.Eq`, `std.Hash`, `std.Default`, `std.Show`

### `Roaring`

- Construction: `Roaring.new`, `with_capacity`, `from_sorted`, `from_slice`, `from_range`, `from_dense`, `to_dense`
- Mutation: `insert`, `insert_many`, `remove`, `insert_range`, `remove_range`, `flip_range`, `clear`, `run_optimize`, `remove_run_compression`
- Queries: `contains`, `contains_range`, `len`, `is_empty`, `container_count`, `stats` (`Roaring.Stats`), `min`, `max`, `next_set`, `rank`, `select`, `range_cardinality`
- Set ops: `union`, `intersection`, `difference`, `symmetric_difference`, `*_with`, `union_many`, `intersection_many`, `*_count`, `is_disjoint`, `is_subset`, `is_superset`
- Iteration: `for_each`, `to_vec`, `iter` (`Roaring.Iter.next`)
- Portable wire interop: `portable_size`, `encode_portable`, `encode_portable_into`, `decode_portable`, `decode_portable_prefix`
  - Strict decoding rejects truncated streams, invalid cookies, unsorted/duplicate keys, mismatched offset tables, unsorted/duplicate array elements, overlapping/adjacent/out-of-bounds runs, header/payload cardinality mismatches, and trailing bytes.

### `Roaring64`

- `new`, `from_sorted`, `is_empty`, `len`, `contains`, `insert`, `remove`, `run_optimize`, `min`, `max`, `rank`, `select`, `union`, `intersection`, `difference`, `symmetric_difference`, `for_each`, `to_vec`, `portable_size`, `encode_portable`, `encode_portable_into`, `decode_portable`, `decode_portable_prefix`

### Traits & allocation

- `Roaring` and `Roaring64`: `std.Eq`, `std.Hash` (representation-independent across `Array`/`Bitset`/`Run`), `std.Default`, `std.Show`.
- Zero heap allocation (on `Dense`/`Roaring`, and where supported on `Roaring64`): `contains`, `len`, `min`, `max`, `next_set`, `rank`, `select`, `range_cardinality`, `contains_range`, `intersection_count`, `union_count`, `difference_count`, `symmetric_difference_count`, `is_disjoint`, `is_subset`, `is_superset`.

## Example

```blood
let a = bitmap.Roaring.from_sorted([1u32, 2u32, 3u32, 100000u32])
let b = bitmap.Roaring.from_range(2u64, 50000u64)?
let inter = bitmap.Roaring.intersection(a, b)
let _ = b.run_optimize()
let wire = b.encode_portable()
let decoded = bitmap.Roaring.decode_portable(wire.view_of())?
assert decoded == b && inter.len() == 2u64
```

## Limitations

- `Dense` caps backing storage at `Dense.MAX_WORDS = 16_777_216` (`128 MiB`, matching `std.BitSet`); bits must be `< 2^30` (`>= Dense.MAX_BITS` rejected), bounding memory on untrusted indices.
- `Roaring.decode_portable` recomputes and validates exact popcount for every bitset container, strict monotonicity for every array container, and exact offset table parity on untrusted wire bytes.
- `Roaring64` stores distinct high-32 buckets in a sorted `Vec<u32>`. Lookups and set merges are `O(log B)` / `O(B)`, and `from_sorted` is `O(n)`, but random single-element insertions across very large numbers of distinct high-32 prefixes incur `O(B)` array shifts.
- No frozen/mmap zero-copy views or copy-on-write sharing: bitmaps are single-owner values with explicit `.clone()`; frozen zero-copy deserialization is not implemented.
- Blood's zero-`unsafe` `Vec.filled` zero-initializes newly allocated 8 KiB bitset buffers before SIMD writes overwrite them.
