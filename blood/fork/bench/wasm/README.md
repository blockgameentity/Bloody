# wasm

Six real workloads, one ABI, both halves compiled for freestanding `wasm32-unknown-unknown`, run in
both JS engines on this machine (Bun 1.4.4 / JSC and Node 26.14.0 / V8). Blood runs with zero
`unsafe`, zero host imports, and compiler overflow traps enabled by default (except inside explicit `@overflow(wrap)` helpers); Rust runs as a production user
builds it (`-C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort -C strip=symbols
-C target-feature=+simd128`).

Speed numbers are left out until they are measured again.

## Reproduce

```sh
# Build both halves first: the duel refuses to print a table unless both modules pass every gate.
mkdir -p bench/wasm/out

# Blood half (needs the compiler + clang-23 + wasm-ld):
#   the package must be a workspace member so `check`/`build` can see std:
#   workspace.blood: members: [... "bench/wasm/blood"]
blood check bench/wasm/blood/
blood build bench.wasm.root -o bench/wasm/out/blood_bench.wasm \
    --cdylib --target wasm32-unknown-unknown

# Rust half (Cargo.toml + Cargo.lock committed; `.cargo/config.toml` carries the flags):
(cd bench/wasm/rust && cargo build --release --target wasm32-unknown-unknown)
cp bench/wasm/rust/target/wasm32-unknown-unknown/release/bench_wasm_rust.wasm bench/wasm/out/rust_bench.wasm

# fixtures + pinned checksums are regenerated deterministically; --freeze re-pins them
# the duel:
bun  bench/wasm/run.mjs          # JSC
node bench/wasm/run.mjs          # V8
node bench/wasm/run.mjs --blood bench/wasm/out/blood_bench.wasm --rust bench/wasm/out/rust_bench.wasm
```

`run.mjs` writes `out/report-<runtime>.md` and `out/wasm-duel-<runtime>.json` (chart-ready).

## Resolver stack regression

`resolver-probe/run.mjs` builds and executes the real parse→resolve path for numeric and
non-numeric literals. It is a regression probe for the old 64 KiB default wasm stack, whose
roughly 71 KiB resolver call chain trapped in `num_suffix_code`; current builds use an explicit
1 MiB stack. Set `BLOOD` to select the compiler binary:

```sh
BLOOD=/path/to/blood node bench/wasm/resolver-probe/run.mjs
```

The probe requires all seven cases to return one resolved expression and rejects host imports.
Each run uses an isolated store under `bench/wasm/out/` with `BLOOD_OBJ_CACHE=0`.

## Layout

```
bench/wasm/
  blood/package.blood     caps: [], deps [csv, regex], ffi symbols ["b_bench_*"]
  blood/bench.blood       six @export kernels + the root(0x424c4431) keep-alive anchor
  rust/Cargo.toml         cdylib, [profile.release] opt-level 3 / lto fat / 1 CGU / abort / strip
  rust/Cargo.lock         pinned dependency graph
  rust/.cargo/config.toml +simd128, --stack-first, -zstack-size=1048576
  rust/src/lib.rs         the six twins over the real crates (aho-corasick, serde_json, blake3, sha2)
  run.mjs                 fixtures, gates, ABBA timing, size ledger, Markdown + JSON
  expected.tsv            pinned payload checksum + fixture bytes per workload
  fixtures/SHA256SUMS     pinned fixture digests (raw blobs are gitignored, regenerated on demand)
  out/                    built modules and reports (gitignored)
```

## ABI (identical on both sides)

```
export memory
<b>_bench_<workload>(ptr: i32, len: i32, seed: i32, iters: i32) -> i64
```

A Blood `[u8]` parameter crosses the wasm C ABI as `(ptr, len)`, so the JS call is
`kernel(ptr, len, seed, iters)` for both modules. Both modules return a `u64`, which JS receives as a
**signed** BigInt: `run.mjs` normalises with `BigInt.asUintN(64, …)`.

Allocation is the one ABI difference, and it is outside the timed region: Blood exports the
freestanding runtime's `blood_alloc(len, align)` / `blood_free(ptr, len)`; Rust exports
`bench_alloc(len)` / `bench_free(ptr, len)`. `run.mjs` picks whichever the module has.

## The six workloads

| # | workload | fixture | Blood (`0 unsafe`) | Rust |
|---|---|---|---|---|
| 1 | `csv_parse` | `csv_18k.csv` — 881,124 B, 18,001 records, 90,005 fields, quoted commas, doubled quotes, CRLF | `csv.fold_all(data, Options.rfc4180(), SpanFold{})` | hand-written RFC 4180 span walk (the crate-free primary; `csv`/`csv-core` copy fields, so they are not span twins) |
| 2 | `csv_count` | same | one `csv.scan_all(…, NoopSink{})` pass (SIMD 64-byte masks) | the same span walk's counter, one pass, no spans |
| 3 | `regex_teddy` | `regex_corpus.txt` — 4,670,098 B, 50,609 lines, 16 needles on every 37th line | `regex.Teddy.from_strs(16 needles)` + `find_longest_at` loop | `aho-corasick` `LeftmostLongest` `find_iter` |
| 4 | `json_ndjson` | `ndjson_64k.ndjson` — 6,143,230 B, 64,000 records | `std.json.Framer` + `std.json.decode_bytes<Rec>` (`@derive(std.Json)`) | `serde_json::from_slice::<Rec>` with borrowed `&str` fields |
| 5 | `blake3_4mb` | `rand_4mb.bin` — 4,194,304 B, xorshift64* `0x9E3779B97F4A7C15` | `std.hash.blake3(data)` | `blake3` crate (`wasm32_simd` under `+simd128`) |
| 6 | `sha256_4mb` | same | `std.crypto.sha256(data)` | `sha2` crate (scalar on wasm32) |

`csv_18k.csv` and `rand_4mb.bin` are byte-identical to the pinned fixtures
(`e4eb5f08…`, `aec939e1…`); the other two are generated from the recipe in `run.mjs` and pinned by
`fixtures/SHA256SUMS`.

## The fold (identical in `blood/bench.blood` and `rust/src/lib.rs`)

```
P = 0x100000001b3                 (FNV-1a 64 prime)      wrapping u64 everywhere
FNV0 = 0xcbf29ce484222325
mix(h, v)        = (h ^ v) * P
fold_str(h, s)   = every byte:  h = (h ^ s[i]) * P
fold_digest(d)   = h = FNV0; every digest byte i: h = (h ^ d[i]) * mix(P, i)
call checksum    = each workload's own fold (spans, rows/fields, match offsets, record sums, digest)
outer            = h = 0; for i in 0..iters: h = h * P ^ (call_checksum ^ seed ^ i)
```

`iters = 1, seed = 0` therefore returns the bare payload checksum, which is what
`expected.tsv` pins; every timed sample is checked against the fold recomputed in JS. The per-iteration
`seed`/`i` is in the returned value, so a hoisted or cached kernel cannot answer a later sample.

## Anti-cheat gates (all hard failures — a failed gate prints no table)

1. Every fixture matches its pinned SHA-256 (and its pinned byte length) before it is copied in.
2. `WebAssembly.Module.imports(mod).length === 0` on both modules.
3. `WebAssembly.Module.customSections(mod, "name").length === 0` — both stripped.
4. Both modules export `memory` and all six kernels; the fixture is copied in **once**, outside the loop.
5. The two modules are different binaries: identical SHA-256 refuses the run, so one file can never be
   compared with itself.
6. Blood's and Rust's payload checksum must be equal **and** equal to `expected.tsv`.
7. Every warmup and timed sample must match the fold recomputed from the pinned payload.
8. ABBA interleaving (`blood, rust, rust, blood`) over 21 samples of ≥ 25 ms, after 5 warmups.
9. Liveness: `T(10 × iters) / T(iters) ∈ [8.5, 11.5]` for **each** module on its own, so neither one
   can hide a short-circuited kernel behind the other's timing.
10. The duel reports sizes for the exact bytes that ran, with one pinned `gzip -9 -n` for both and
    no `wasm-opt` on either side. The separate [size table](#size) labels its `wasm-opt` row.
11. No benchmark-only compiler path: the Blood kernels call the shipping `pkg/csv`, `pkg/regex`,
    `std/json`, `std/hash.blood`, `std/crypto`; no `unsafe`, no unchecked bounds.

## Size

Measured 2026-12-22 with Blood 0.0.18 and Rust 1.100.1: the same six workloads, SIMD on, no host
imports. Every module returned the pinned answer for all six before its size was recorded.

| build | Blood raw | Rust raw | Blood gzip | Rust gzip |
|---|---:|---:|---:|---:|
| for speed (default, `opt-level=3`) | **228,558** | 255,238 | **70,195** | 95,585 |
| for size (`--opt z`, `opt-level="z"`) | **154,361** | 200,803 | **56,040** | 74,777 |
| for size, then `wasm-opt -Oz` | **140,377** | 175,300 | **52,093** | 71,464 |

Sizes are in bytes. Compressed, Blood is 25% to 27% smaller. Rust uses its stock standard library
with `lto="fat"`, `codegen-units=1`, `panic="abort"` and stripped symbols. Rebuilding that library
for size could shrink it further. This compares these six workloads, not every program.

To rebuild the size rows, add `--opt z` to `blood build` and set
`CARGO_PROFILE_RELEASE_OPT_LEVEL=z`. The last row runs Binaryen 132 on both modules:

```sh
wasm-opt -Oz --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    --enable-sign-ext --enable-mutable-globals --enable-multivalue --enable-reference-types \
    in.wasm -o out.wasm
gzip -9 -n -c out.wasm | wc -c     # Apple gzip 487.0.1
```

## What this measures, and what it does not

- **`regex_teddy` is asymmetric, not a matched-algorithm row**: `aho-corasick` has no wasm SIMD
  prefilter, so it runs a scalar automaton, while `pkg/regex` Teddy is a `v128` nybble-swizzle
  prefilter. The row measures ecosystem reality only: `run.mjs` reports it in its own
  section and marks it `excluded_from_wins: true` in the JSON, and it must be reported separately, never counted as a Blood win or folded into an
  aggregate. A hand-written `v128` Rust Teddy twin (or a Blood Aho-Corasick) would be the
  algorithm-parity row and is not part of this harness.
- **`blake3_4mb` is an equal-SIMD row:** the Rust twin builds `blake3` with
  `features = ["wasm32_simd"]`, so both halves run their fastest Wasm SIMD128 compressor under
  `+simd128`; neither side is left on a scalar or portable path.
- **LTO shape:** Rust gets cross-crate `lto=fat`; Blood emits per-shard `-flto=thin` and links
  with `wasm-ld --lto-O3`.
- **Stack:** both halves link `--stack-first -zstack-size=1048576`.
- **Rust `unsafe`:** 3 blocks, all outside the kernels — `std::alloc` in `bench_alloc`/`bench_free`
  and the `from_raw_parts` that turns the host's `(ptr, len)` into a slice. Every kernel is safe
  Rust. Blood has 0 `unsafe` anywhere in this package.
- **Overflow checking:** Blood compiles with default overflow traps enabled. `@overflow(wrap)` is
  used on harness and FNV-1a checksum fold functions in `bench/wasm/blood/bench.blood` (matching
  Rust's `wrapping_mul`/`wrapping_add`), as well as across the five source groups these kernels
  call (`std/json*`, `pkg/regex`, `pkg/csv`, `std/hash.blood`, `std/crypto/sha256.blood`).
- **No `wasm-opt` in the duel, no `wasm-bindgen`, no threads, no `HashMap`, no clocks:** both modules
  instantiate with `new WebAssembly.Instance(mod, {})`.
