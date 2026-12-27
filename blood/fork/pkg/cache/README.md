# cache

Pure-Blood, zero-`unsafe`, zero-FFI bounded generic caches (`Lru`, `Cache`, `ShardedLru`, `ShardedCache`, and `Loading`) with no ambient capabilities (`caps: []`).

## Types

- **`cache.Lru<K, V>`** — Exact `O(1)` bounded Least-Recently-Used cache over a dense flat entry arena (`buf<LruSlot<K, V>>`, 32 bytes/slot for `<u64, u64>`) and a direct-tagged open-addressed hash table (`table: buf<u64>`, `(mixed32 << 32) | (slot + 1)`) with Knuth Algorithm R backward-shift deletion. Zero per-entry heap allocations, zero `Option` wrapper overhead, zero `K: Clone` or `V: Default` bounds, zero tombstones, and zero re-hashing on steady-state eviction.
- **`cache.Cache<K, V>`** — Full-featured bounded cache configured by `cache.Config`:
  - **Eviction policies (`cache.Policy`)**:
    - `Policy.Lru`: Exact `O(1)` LRU (lowest per-op latency, fastest adaptation after abrupt working-set shifts).
    - `Policy.TinyLfu`: Window-TinyLFU (1% admission Window LRU + 20% Probation / 80% Protected segmented LRU + cache-line-blocked 4-bit Count-Min Sketch with periodic halving). Strongly scan-resistant and higher hit rate on skewed Zipfian workloads.
  - **Capacity bounds**: Entry-count cap (`max_entries`), weighted cap (`max_weight` via `put_weighted` / `put_weighted_at`, overflow-safe up to `std.u64.MAX`), or both simultaneously. Entries with `weight > max_weight` are rejected (`stats.rejected_oversized`) without evicting unrelated live entries.
  - **Expiration**: Uniform write-based TTL (`ttl_ns`, `O(1)` FIFO write-order queue), uniform idle-based TTI (`tti_ns`, `O(1)` global access-order drain even across `Policy.TinyLfu` segment demotions), and per-entry custom TTL overrides (`put_with_ttl` / `put_weighted_with_ttl`, lazily allocated indexed binary min-heap). All time-aware methods take an explicit monotonic `now_ns: u64`, stay deterministic with `caps: []`, and handle backwards clock jumps and `u64.MAX` without underflow or wrap.
  - **Pay-for-what-you-use storage**: Auxiliary columns (`weights`, `written_at`/`write_links`, `accessed_at`/`access_links`, custom-TTL min-heap, TinyLFU sketch) stay unallocated when unused.
- **`cache.ShardedLru<K, V>` & `cache.ShardedCache<K, V>`** — Concurrent sharded caches striped across power-of-two (`1..=MAX_SHARDS`) 128-byte cache-line-padded mutexes (`std.sync.CachePadded<std.sync.Mutex<...>>`) stored inline in one contiguous `Vec`. `Lru<K, V>` packs to 112 B so each `ShardedLru` shard fits in a single 128-byte cache line with no split lock/owner line. Shard routing uses full 64-bit avalanche (`(h ^ (h >> 32)) * MIX_MULT >> 56`) so shifted/composite keys distribute evenly. `Shareable + Portable` whenever `K: Portable` and `V: Portable` (borrow directly across `scope { fork { ... } }`, consume via `.close()`). Access any shard method via `std.sync.Mutex.with(c.shard_for(k), |mut s| ...)` (or `shard_for_str`). Eviction is exact LRU / W-TinyLFU *per shard* rather than strictly global across shards.
- **`cache.Loading<K, V, E>`** — Concurrent, reference-counted loading cache over `Cache` and a linear-safe `Vec` slot arena, configured by `cache.Loading.Config` (at least one of `max_entries` or `max_weight` non-zero, `max_entries <= MAX_ENTRIES`, `policy`, `ttl_ns`, `stale_ns`, `retry_ns`, `refresh_queue`) and inspected via `Loading.stats` (`cache.Loading.Stats`). Provides single-flight miss coalescing, opt-in stale-while-revalidate (`stale_ns`), and negative-cache failure backoff (`retry_ns`) with explicit caller-supplied timestamps (`now_ns` or `now: () -> u64`). `get` and `get_weighted` return `std.Result<std.sync.Shared<V>, E>` with `fails { std.tasks.Cancelled }` (no `V: Clone` bound; release every returned `Ok(Shared<V>)`). Optional background workers run `run_refresher` / `run_refresher_weighted` and exit on `close` or enclosing task-scope cancellation (stale hits refresh inline when no refresher is running, after `close`, or when `refresh_queue == 0`); `invalidate` removes a key and detaches any in-flight load. Structurally linear: clone handles with `Loading.share` and consume every handle with `Loading.release`.

## Files

- `types.blood` — `Config`, `Policy`, `Stats`, `Error`, `MAX_ENTRIES`, `MAX_SHARDS`, and direct-tagged hash table helpers
- `lru.blood` - `Lru<K, V>` exact `O(1)` bounded LRU cache (plus borrowed-key `get_str` / `put_str` helpers; `get_str` clones `V` on hits without allocating the key, and `put_str` allocates an owned key only on misses)
- `sketch.blood` — cache-line-blocked 4-bit Count-Min Sketch with periodic halving
- `cache.blood` — `Cache<K, V>` (LRU & W-TinyLFU, weighted eviction, TTL/TTI/per-entry expiration)
- `sharded.blood` — `ShardedLru<K, V>` and `ShardedCache<K, V>` concurrent 128-byte-padded sharded caches
- `loading.blood` — `Loading<K, V, E>`, `Loading.Config`, and `Loading.Stats` (single-flight loading cache with SWR and negative-cache backoff)
- `lru_tests.blood` — unit, edge-case, collision-stress, `O(N)` reference-model differential, and `Shared<Mutex<Lru>>` concurrency tests
- `cache_tests.blood` — unit, weighted, TTL/TTI/custom-TTL, backwards-clock/`u64.MAX`, W-TinyLFU quality, `O(N)` reference-model differential, and `Shared<Mutex<Cache>>` concurrency tests
- `sharded_tests.blood` — shard-bound validation and multi-threaded `ShardedLru` / `ShardedCache` concurrency tests
- `loading_tests.blood` — config validation, single-flight coalescing, cancellation, SWR/background refresher, negative-cache backoff, eviction, and concurrency tests
- `weight_overflow_tests.blood` - weight-accounting tests near `std.u64.MAX` under `Policy.Lru` and `Policy.TinyLfu`

## Choosing a Type & Policy

- Use **`Lru<K, V>`** for single-owner count-bounded LRU with minimal latency and deterministic eviction order.
- Use **`Cache<K, V>` with `Policy.Lru`** for weighted eviction, TTL/TTI, or per-entry custom TTL with predictable recency-based eviction.
- Use **`Cache<K, V>` with `Policy.TinyLfu`** when workloads are skewed (Zipfian) or exposed to one-hit sequential scans; accept slightly higher per-op latency and slower recovery right after an abrupt phase shift.
- Use **`ShardedLru<K, V>` / `ShardedCache<K, V>`** under multi-threaded access when per-shard eviction semantics are acceptable.
- Use **`Loading<K, V, E>`** for concurrent read-through caching with single-flight miss coalescing, stale-while-revalidate, or negative-cache backoff.

## Security & Limitations

- **Not HashDoS-resistant**: Like `std.Map`, `pkg/cache` uses unseeded `std.Hash` + multiplicative mixing (`mix_hash`). Do not expose untrusted internet-controlled keys without an outer seeded hash or rate/key-domain boundary.
- **Per-shard eviction**: `ShardedLru` and `ShardedCache` partition capacity evenly across shards; eviction decisions are per-shard rather than globally coordinated.
- **Lock contention**: Each shard has its own `std.sync.Mutex`. Operations on the same shard serialize, even when they access different keys.
- **Fixed W-TinyLFU window**: The admission window uses `cap / 100` (integer division, minimum 1) for capacities of at least 4. Smaller caches use the entire capacity as the window. The split does not adapt to the workload.
- **Linear values (`?Discard`)**: Eviction drops displaced values, so `V` must be discardable (not `linear`).

## Verification

```sh
blood check pkg/cache/
blood lint pkg/cache/
blood test pkg/cache/
BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 blood test --release pkg/cache/
```