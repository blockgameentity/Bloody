# sketch

Probabilistic data structures and streaming sketches in pure Blood. `caps: []`, zero FFI, zero `unsafe`.

```blood
let bf = sketch.Bloom.with_fpr(100_000u64, 0.01, 42u64)?
bf.insert_bytes("key")
let hit = bf.contains_bytes("key")
```

All five structures are deterministic with an explicit `seed: u64`, serializable, and use `sketch.Error`:

```blood
pub enum Error {
    InvalidParameter, IncompatibleSketch, FilterFull,
    EmptySketch, InvalidQuantile, InvalidSplitPoints, MalformedEncoding { at: u64 },
    CountOverflow,
}
pub fn hash64_u64(key: u64, seed: u64) -> u64
pub fn hash128_u64(key: u64, seed: u64) -> (u64, u64)
pub fn hash64_bytes(data: [u8], seed: u64) -> u64
pub fn hash128_bytes(data: [u8], seed: u64) -> (u64, u64)
```

## Structures

- **`Bloom`** — approximate set membership. 512-bit cache-line blocked Bloom filter with a branchless 8-lane fast path, general `k`-probe path, and exact Poisson-averaged FPR sizing. `Bloom.with_fpr(n, fpr, seed)` targets an expected FPR of at most `fpr` up to `n` items (empirical FPR may vary slightly around the target). Supports `insert_u64`, `insert_bytes`, `contains_*`, `merge`, `intersect`, and `estimate_count`. Zero false negatives.
- **`Cuckoo`** — membership with deletion. 4-slot buckets, fused dual-bucket branchless SWAR lookup (`Bits8`/`Bits16` in zero-bounds-check `buf<u64>`, `Bits12` packed), `hash64_u64` hashing for `u64` keys, deterministic eviction, and transactional rollback on `Error.FilterFull`. Construct with `Cuckoo.with_fpr(n, fpr, seed)` or `Cuckoo.with_fingerprint(n, bits, seed)`. Supports `insert_*`, `contains_*`, and `remove_*`. Zero false negatives for remaining inserted elements, including after deletions of other elements and failed inserts. FPR upper bounds at up to ~95.5% load: `Bits8` ~3.1%, `Bits12` ~0.20%, `Bits16` ~0.012%.
- **`HyperLogLog`** — cardinality estimation. One-byte dense registers (`p in 4..=18`). Unmerged `estimate()` uses O(1) HIP (~`0.836/sqrt(m)` RSE); after `merge`, it uses Ertl's unbiased tau/sigma estimator (~`1.039/sqrt(m)` RSE across `0..10^15`). `estimate_ertl()` always returns the strictly order-independent register-only estimate. `to_bytes()` selects the smallest lossless encoding: sparse pairs, 4-bit base+delta+exceptions, or raw fallback. Construct with `HyperLogLog.new(p, seed)` or `HyperLogLog.with_error(eps, seed)`.
- **`CountMin`** — point-frequency and inner-product estimation. Single 128-bit hash, iterative double hashing with division-free Lemire range reduction, and saturating `u64` counters. `estimate(x) >= true_count(x)` always within the representable `u64` range (counters saturate on overflow). Standard `add_*` satisfies `estimate(x) - true_count(x) <= eps * N` with probability `>= 1 - delta` (before saturation), and supports linear `merge` and saturating `inner_product`. `add_conservative_*` raises only counters below `min_row + count`, sharply reducing overestimation on skewed streams while preserving non-underestimation. Construct with `CountMin.with_error(eps, delta, seed)` or `CountMin.with_dimensions(w, d, seed)`.
- **`Kll`** — streaming quantile, rank, CDF, and PMF estimation. Contiguous downward-growing level 0, precomputed exact integer `(2/3)^d` capacities (`min_m = 8`), 8-element sorting network, tiered zero-alloc compaction merge, zero-scratch in-place `KllView`, zero-alloc direct `Kll.rank`, branchless binary search, and compact wire codec. Ignores `NaN` on `add`, tracks exact `min`/`max`, is exact while `n <= k`, preserves exact weight conservation across compactions and merges (including cross-`k` merges), and achieves ~`1.65 / k` normalized rank error at 99% confidence (~0.825% at `k = 200`). `Kll.rank` matches `KllView.rank` bit-for-bit. Construct with `Kll.new(k, seed)` or `Kll.with_error(eps, seed)`.

Same inputs + same seed produce bit-identical state, estimates, and `to_bytes()` output across debug and release builds.

## API

```blood
// Bloom
let bf = sketch.Bloom.with_fpr(100_000u64, 0.01, 42u64)?
bf.insert_u64(123u64)
bf.insert_bytes("key")
let hit = bf.contains_bytes("key")
bf.merge(other)?

// Cuckoo
let cf = sketch.Cuckoo.with_fpr(100_000u64, 0.001, 42u64)?
// or: Cuckoo.with_fingerprint(n, .Bits12, seed)
cf.insert_u64(123u64)?
let present = cf.contains_u64(123u64)
let removed = cf.remove_u64(123u64)

// HyperLogLog
let hll = sketch.HyperLogLog.new(12u8, 42u64)?
// or: HyperLogLog.with_error(0.02, 42u64)
hll.add_u64(123u64)
hll.add_bytes("user-42")
let distinct = hll.estimate()
hll.merge(other)?

// CountMin
let cm = sketch.CountMin.with_error(0.001, 0.01, 42u64)?
// or: CountMin.with_dimensions(w, d, seed)
cm.add_u64(7u64, 1u64)                 // linear, mergeable
cm.add_conservative_u64(7u64, 1u64)    // lower overestimation
let freq = cm.estimate_u64(7u64)

// KLL
let kll = sketch.Kll.new(200u16, 42u64)?
// or: Kll.with_error(0.01, 42u64)
kll.add(12.5)?
kll.add_slice([13.5, 14.5])?
kll.merge(other)?
let rank = kll.rank(12.5, .Inclusive)?
let view = kll.sorted_view()
let p99 = view.quantile(0.99)?
```

All five types implement `clear()`, `memory_bytes()`, `to_bytes() -> Vec<u8>`, and `from_bytes([u8]) -> Self fails { Error }`.

## Limitations

- **Non-cryptographic hashing:** `hash64_*` and `hash128_*` (including `Cuckoo`'s `*_u64` methods, which use `hash64_u64`) optimize streaming speed and uniformity, not adversarial collision resistance. Callers facing untrusted input should pre-hash keys with `std.hash.blake3` and use the `*_hash` entry points.
- **`Bloom` memory overhead:** 512-bit cache-line blocking trades ~5.4% extra memory at 1% FPR (up to ~14% at 0.01% FPR) for single-cache-line lookups; at ultra-low FPRs where wire size matters more than lookup latency, a classic scattered Bloom filter or 16-bit Cuckoo filter is more compact.
- **`Cuckoo` deletion:** Deleting an element that was never inserted can erase a colliding fingerprint belonging to another element (standard Cuckoo behavior). Runtime `FingerprintBits` dispatch and `Bits12` byte-slice bounds checks affect the miss path.
- **`HyperLogLog` in-RAM footprint:** `to_bytes()` is compact (~341 B at `n=100`, ~2,099 B dense at `p=12`), but live sketches always hold the dense `2^p`-byte register array (`4,096 B` at `p=12`) rather than promoting from a sparse list or packing 4-bit nibbles in RAM. Unmerged HIP estimation depends slightly on insertion order; use `estimate_ertl()` for strict order-independence.
- **`CountMin` conservative updates:** `add_conservative_*` is non-linear; merging two conservatively updated sketches still never underestimates, but loses exact linearity relative to a single stream.
- **`Kll` scope:** Specializes on `f64`. Persists `seed` + `rng_state`, so an empty sketch serializes to 24 bytes to preserve deterministic compaction across round-trips. `add`, `add_slice`, and `merge` fail `Error.CountOverflow` without modifying the sketch when the 64-bit observation count would exceed `u64.MAX` (`add` still ignores `NaN`).

## Verification

```sh
blood check pkg/sketch/
blood test pkg/sketch/
blood lint pkg/sketch/
```
