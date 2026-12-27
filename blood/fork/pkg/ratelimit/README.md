# ratelimit

Pure-Blood, zero-`unsafe` token-bucket / GCRA rate limiting (`caps: []`; `test_caps: [.Scheduler]` for threaded tests). Supports exact rational replenishment rates, explicit monotonic timestamps, burst and weighted requests, pacing reservations with cancellation, keyed limiting with idle pruning and optional key caps, lock-free single-key concurrency, and cache-line-padded sharded concurrent keyed limiting.

## Types

| Type | Concurrency | Allocation | Highlights |
|---|---|---|---|
| `Limiter` | Value-owned (`Portable`) | Zero heap allocs | Exact 128-bit rational rates (`tokens / period_ns`, including `> 1 token/ns`), `allow`/`check`/`reserve`/`cancel`, live `set_rate`/`set_burst`, arbitrary `u64` timestamps |
| `AtomicLimiter` | Lock-free (`Portable + Shareable`) | Zero heap allocs | Single `CachePadded<Atomic<u64>>` GCRA TAT; lock-free `allow`, `allow_n`, `check`, `check_n`, `reserve`, `reserve_n` |
| `KeyedLimiter<K>` | Value-owned (`Portable`) | Zero allocs on hits | `std.Map<K, BucketState>` SwissTable, in-place updates, `retain_recent(now_ns)` idle pruning, optional `max_keys` with lazy eviction |
| `ShardedKeyedLimiter<K>` | Sharded lock-free hits (`Portable + Shareable`, structurally linear) | Zero allocs on hits | 32-stripe thread-indexed `Atomic<u32>` reader gate + flattened `Vec<Atomic<u64>>` fast table for `u64` and inline `str` (`<= 55` B, covering IPv4/IPv6/UUIDs/tenant IDs) hits, per-shard `CachePadded<Mutex<Shard<K>>>` fallback + Knuth Algorithm R deletion (zero tombstones) |

## Example

```blood
let cfg: ratelimit.Config = ratelimit.Config.per_second(100, 10)
let lim: ratelimit.Limiter = ratelimit.Limiter.new(cfg)

if lim.allow(now_ns) {
    // admitted immediately
}

match lim.check_n(now_ns, 4) {
    .Allowed => { /* consumed 4 tokens */ },
    .Denied { retry_after_ns } => { /* retry at now_ns + retry_after_ns */ },
    .ExceedsBurst => { /* weight > burst or depleted zero-rate bucket */ },
}

match lim.reserve_n(now_ns, 2, 50 * ratelimit.NS_PER_MS) {
    .Reserved(res) => {
        // wait `res.wait_ns` (until `res.ready_at_ns`), or abort via `lim.cancel(now_ns, res)`
    },
    .Denied { retry_after_ns } => { /* wait would exceed max_wait_ns */ },
    .ExceedsBurst => {},
}
```

## Semantics, Precision & Limitations

- **Explicit timestamps (`u64` nanoseconds):** No hidden ambient clock or OS syscalls. Backwards timestamps (`now_ns < last_ns`) never trap, underflow, or refund tokens.
- **Overflow safety:** `Limiter` and `KeyedLimiter` use exact 128-bit rational nanosecond arithmetic (`RatTime`) with zero floats across the full `u64` range of `tokens`, `period_ns`, `burst`, `weight`, `now_ns`, and `max_wait_ns`.
- **`AtomicLimiter` precision & horizon:**
  - Exact for `Rate.unlimited()`, `Rate.zero()`, every `1 / tau_ns` rate, and reduced rational rates with numerator `<= 1024` whose `burst * period_ns` fits in `u64`.
  - Larger coprime numerators (`> 1024`) fall back to conservative ceiling nanoseconds per token (`ceil(den / num)`) so admitted throughput never exceeds the configured rate.
  - Lock-free single-word TAT covers `u64.MAX / scale` nanoseconds from `origin_ns` (~584 years at `scale == 1`); timestamps past that horizon fail closed with `Decision.ExceedsBurst` without trapping or over-admitting.
  - Lock-free `AtomicLimiter` does not expose `cancel` or live `set_rate`/`set_burst`; wrap `Limiter` in `std.sync.Shared<std.sync.Mutex<Limiter>>` when multi-threaded `cancel` or live reconfiguration is needed.
- **HashDoS note for keyed limiters:** `KeyedLimiter<K>` and `ShardedKeyedLimiter<K>` back their buckets with `std.Map` (unseeded `std.Hash`), matching `pkg/pool/KeyedPool`, to stay `caps: []` and support arbitrary `K: Eq + Hash`. When keying on untrusted internet strings, enforce a `max_keys` cap or pre-hash keys with `std.crypto.SipKey` at the boundary.
- **Sharded concurrency & fast-table sizing:** Direct methods are provided for `u64` (`allow_u64`, `check_u64_n`, `reserve_u64_n`, `cancel_u64`, `retain_recent_u64`, `remove_u64`, `available_tokens_u64`) and `str` (`*_str`). Existing-key hits for `u64` (`!= u64.MAX`) and inline `str` (`<= 55` bytes) run lock-free on the thread's local reader stripe; strings `> 55` bytes, `u64.MAX`, pacing reservations/cancels, extreme timestamps, and keys spilling past the fast table's 75% load ceiling route cleanly to the per-shard `Mutex<Shard<K>>` overflow map. Use `with_capacity(config, expected_keys)` when tracking more than ~3,000 `u64` keys (or ~1,500 `str` keys) so hot keys stay in the lock-free fast table. Any other concrete `K: Eq + Hash + Clone + Portable` uses `std.sync.Mutex.with(lim.shard_for(k), |mut sh| ...)`. Dispose `ShardedKeyedLimiter` with `.release()`.

## Files

- `types.blood` — `Rate`, `Config`, `KeyedConfig`, `Error`, `Decision`, `Reservation`, `ReserveDecision`
- `math.blood` — exact 128-bit rational nanosecond arithmetic, `RateParams`, `BucketState`
- `limiter.blood` — `Limiter`
- `atomic.blood` — lock-free `AtomicLimiter`
- `keyed.blood` — `KeyedLimiter<K>`
- `sharded.blood` — `Shard<K>` and `ShardedKeyedLimiter<K>`
- `limiter_tests.blood`, `atomic_tests.blood`, `keyed_tests.blood`, `model_tests.blood` — unit, overflow, zero-alloc `@budget`, threaded contention, and `pkg/verify` exhaustive model, differential property, and Wing–Gong linearizability tests

## Verification

```sh
blood check pkg/ratelimit/
blood lint pkg/ratelimit/
blood test pkg/ratelimit/
blood test --engine release pkg/ratelimit/
```