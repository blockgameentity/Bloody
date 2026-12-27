# Blood trial

A test of [Blood](https://blood-lang.org) 0.0.19 (early pre-alpha; the kernels build with 0.0.25 since 2026-12-27) on three questions: a real kernel (texture detiling,
`victory_formats::texture::Layout::detile`, one thread), calls in the title's Windows convention, and compile time at 50,000 lines.

- `kernels/detile.blood`: the Rust walk ported as it is.
- `kernels/tuned.blood`: fixed-size copies in the XOR modes too. `crates/victory-blood/src/tuned.rs` is the same kernel in Rust.
- `kernels/win64.c`, `kernels/win64.blood`: functions the title could call, and a call back into the title.
- `kernels/raw.blood`: one bounds check a row, then raw copies.
- `hot/`: maps, vectors and names, the shapes of our record hooks, in both languages.
- `scale/`: generates the same program in both languages and times it.
- `crates/victory-blood`: builds the Blood library (`build.rs`), calls it through the C ABI, checks it and times it.

```sh
blood toolchain install 0.0.25      # beside the installed one, in ~/.blood; the first time: install.sh of the Blood repository
blood toolchain default 0.0.25      # `package.blood` pins the same version: move both together
scripts/shell cargo nextest run -p victory-blood
scripts/shell cargo bench -p victory-blood
```

`build.rs` needs Blood, so `cargo build --workspace` on this branch does too. `blood test` needs a Clang that finds libc:
on NixOS set `BLOOD_CC` to a wrapped one.

## Measured 2026-12-23 (i7-14700K, one core, the desktop busy at load 20-25)

Output: 2,490 subresources byte-equal to Rust (every mode, mip, array slice, 3D); a slice too short is refused, not read past.

`Rust now` is from before the tuned copies went into `victory-formats` (main); it now equals `Rust tuned` in the XOR modes.
GiB/s, fastest of 400 turns, the four taking turns, Rust built for x86-64-v3 as Blood is (round 1):

| texture | Rust now | Blood, same algorithm | Rust tuned | Blood tuned |
|---|---|---|---|---|
| bc7_2048_64kb_d | 16.3 | 12.6 | 16.1 | 16.6 |
| bc1_1024_64kb_s | 25.5 | 9.1 | 28.0 | 18.4 |
| rgba8_1024_4kb_s | 13.3 | 9.2 | 13.5 | 13.2 |
| rgba8_128_64kb_d | 18.5 | 7.9 | 20.7 | 14.4 |
| bc7_2048_64kb_d_x | 12.2 | 13.0 | 21.5 | 20.0 |
| bc7_2048_64kb_s_x | 6.0 | 8.1 | 20.2 | 14.1 |
| bc7_2048_64kb_r_x | 11.9 | 12.5 | 19.8 | 19.1 |
| bc1_2048_4kb_s_x | 6.1 | 9.0 | 20.7 | 16.1 |
| rgba8_1024_64kb_r_x | 6.1 | 9.0 | 18.6 | 15.3 |
| rgba16f_512_64kb_s_x | 5.8 | 8.5 | 19.4 | 14.9 |

- `Rust now` has a fixed-size path for the plain modes only; `Blood, same algorithm` has none, so the first four rows of those
  two columns are not a language comparison. The last two columns are.
- Tuned against tuned, Rust is level to 1.5x faster. The exception is `bc7_2048_64kb_d`, where Blood leads by 1-13 % in three
  of four rounds (most against Rust built for any x86-64). Why Blood trails was not profiled (its indices stay bounds-checked).
- The tuned walk is 1.6-3.4x `Rust now` in the XOR modes, in Rust.

Compile time of the tuned kernel after a one-line edit (Blood's package also holds the untuned one and its runtime):

| | check | release build |
|---|---|---|
| Blood | 50-86 ms | 360-530 ms |
| Rust (`rustc` alone) | 28-44 ms | 70-94 ms |

## Calls in the title's convention (Linux)

Blood has one C convention per target, so on Linux it cannot declare `extern "win64"`. `kernels/win64.c` is a Clang shim for each
signature, in both directions. It works (`crates/victory-blood/tests/win64.rs`): nine mixed arguments, Blood calling the title
calling Blood, the registers the title keeps (rbx, rdi, rsi, r12-r14, xmm6-xmm15), 16 threads with 64 KiB stacks and a GS base
of their own, and `UuidFromStringA`/`W` equal to Rust on 200,000 strings. Fastest of 300 turns, the same in three rounds:

| | Rust | Blood |
|---|---|---|
| empty call | 0.73 ns | 2.37 ns |
| one call back into the title | 0.73 ns | 1.50 ns |
| `UuidFromStringA` | 38 ns | 62 ns |

**A trap makes an export return 0, and 0 is success to the title (`S_OK`).** Two ways to meet it:
- An index out of range, an overflow: `or_trap` in `win64.c` asks `blood_last_trap_code()` and answers an error instead.
- NULL for a plain `std.ffi.Ptr` parameter traps before the function's first line, so its own `is_null()` check never runs
  (0.0.19, although the docs give `is_null()` for this). `Option<std.ffi.Ptr<T>>` takes NULL.

## Compile time at 50,000 lines (480 modules, one package / one crate)

`scale/gen.py 480 DIR`; both programs print the same number. Milliseconds, machine at load 30-50, so differences under
about 30 % mean nothing. Edits change one constant in one module; three edits.

| | cold | after an edit |
|---|---|---|
| Blood check | 2,310 | 140-310 |
| Rust check | 4,060 | 650-1,000 |
| Blood dev build | 5,400 | 780-1,190 |
| Rust dev build | 10,140 | 920-990 |
| Blood release build | 8,940 | 820-1,040 |
| Rust release build, incremental | not timed | 940-1,030 |
| Rust release build, Cargo's default (this project's setting) | 10,300 | 11,260-16,820 |

The last row's edits were `+ 1 - 1`, which does not matter there: that build compiles the whole crate each time.
The program runs in 42 ms (Blood), 66 ms (Rust) and 56 ms (Rust with FxHash and mimalloc, as this project has:
`gen.py 480 DIR fast`). The next section takes that apart.

Generated code is regular: no macros, no dependencies, few generics.

## Code shaped like our record hooks (`hot/`), Rust with FxHash and mimalloc, both x86-64-v3

Milliseconds, fastest of 15-40 runs, two rounds, same answers from both:

| | Blood | Rust | |
|---|---|---|---|
| find a record by address, compare, update (4,000 records) | 10.7-10.9 | 6.8-7.0 | Rust 1.6x |
| the same, 200,000 records | 24.1-31.6 | 14.8-15.2 | Rust 1.6-2.1x |
| find only, 4,000 | 3.4 | 2.2-2.3 | Rust 1.5x |
| find only, 200,000 | 12.7-18.4 | 7.6-10.4 | Rust 1.7-1.8x |
| many short vectors | 9.7-10.8 | 12.4-13.1 | Blood 1.2x |
| names built and looked up | 2.8-3.0 | 9.3-9.5 | Blood 3.2x (6.2 for Rust with inline names) |
| a number put in a string | 4.9 | 10.7-10.9 | Blood 2.2x (4.9 for Rust without `format!`) |

Our hooks are the first four rows, not the last two. The default maps of both languages were used above (`std.Map` in Blood is an insertion-ordered IndexMap with five separate heap buffers and out-of-line lookup/insert).

Replacing `std.Map` with a 100%-safe 16-way SIMD `SwissMap` (`ctrl: buf<u8>` + `buckets: buf<FlatBucket>`, `std.simd.u8x16` + `boolx16.bitmask()`, single-`imul` FxHash, upfront capacity guard so LLVM drops all bounds checks in the probe loop) closes the map gap and beats `FxHashMap` on 2-probe updates and 200k reads (`blood/hot/run.sh`, same core, µs, same checksums):

| | Blood `std.Map` | Blood `SwissMap` | Rust `FxHashMap` | |
|---|---|---|---|---|
| `books_4k` (2-probe) | 25,592 | **12,948** | 14,852 | Blood 1.15x |
| `books_200k` (2-probe) | 172,296 | **48,406** | 65,719 | Blood 1.36x |
| `books_1p_4k` (1-probe) | — | **9,844** | 9,865 | level |
| `books_1p_200k` (1-probe) | — | **42,507** | 42,680 | level |
| `hits_4k` | 7,706 | 4,559 | **4,308** | Rust 1.06x |
| `hits_200k` | 62,200 | **28,618** | 36,851 | Blood 1.29x |

## Why the texture kernel trailed (and how `raw.blood` closes it)

In `tuned.blood`, Blood does four bounds checks a copy (two for the load, two for the store), Rust two.
In `raw.blood`, checking bounds once per row removes slice checks, but Blood 0.0.19 still emits a runtime null-pointer trap check on every `Ptr.from_raw().read()` and `MutPtr.from_raw().write()`, which prevented LLVM from unrolling the 4B/8B copy loops, and passing inline struct literals >16B to `MutPtr.write` spilled to the stack.

Manually unrolling the row kernels (`@inline(never)` + `@overflow(wrap)` + batched 32B stores for 4B/8B chunks, direct stores for 16B/32B/64B) in `kernels/raw.blood` beats checked Rust on all 10 textures and matches or beats `Rust raw` on 8/10 (`cargo bench -p victory-blood --bench detile`, GiB/s fastest / p25 of 300 turns, all 2,490 parity subresources passing):

| texture | Rust tuned | Rust raw | Blood raw |
|---|---|---|---|
| `bc7_2048_64kb_d` | 19.1 / 18.2 | 18.7 / 17.9 | **22.0 / 21.0** |
| `bc1_1024_64kb_s` | 34.9 / 34.0 | **48.1 / 46.4** | 44.6 / 43.4 |
| `rgba8_1024_4kb_s` | 15.4 / 15.0 | 16.2 / 15.8 | 16.0 / 15.5 |
| `rgba8_128_64kb_d` | 28.0 / 26.4 | **37.0 / 35.7** | 33.8 / 32.5 |
| `bc7_2048_64kb_d_x` | 23.2 / 22.8 | 23.3 / 22.7 | 23.0 / 22.5 |
| `bc7_2048_64kb_s_x` | 20.9 / 20.7 | 22.4 / 22.2 | 22.2 / 21.9 |
| `bc7_2048_64kb_r_x` | 21.4 / 21.0 | 21.6 / 21.1 | 21.4 / 20.9 |
| `bc1_2048_4kb_s_x` | 21.7 / 21.1 | 23.3 / 22.8 | 22.9 / 22.4 |
| `rgba8_1024_64kb_r_x` | 19.7 / 19.2 | 21.5 / 21.1 | 21.3 / 20.8 |
| `rgba16f_512_64kb_s_x` | 21.5 / 21.1 | 23.2 / 22.7 | 22.9 / 22.4 |

Reading `Ptr<simd<u8, 16>>` compiles to an aligned load and faults on an odd row pitch, which the docs do not say: use `[u8; N]`.

Not tried: a Windows exception crossing Blood frames, inline assembly (Blood has none), Vulkan.

## Live per-frame CPU hot path (`kernels/view_memo.blood`, `VICTORY_BLOOD_VIEW_MEMO=1`)

The #1 single Victory CPU hotspot on the Subrender job threads (`guest-23/24/25`) in live GTA6 is descriptor view memo resolution (`victory_gpu::descriptor::batch_memo::resolve_records` + `victory_gpu::taint::walk::extra_compute_uavs_params`, ~285M–312M lookups per 120s run).

`blood/kernels/view_memo.blood` implements a 100%-safe 16-way AVX2 SIMD SwissTable (`vpbroadcastb` + `vpcmpeqb` + `vpmovmskb` + `tzcnt` + `blsr`) backed by 64-byte single-cache-line `ViewBucket`s, dynamic growth (`2048 -> 16384`), immutable `PLACED` shape caching, batched per-thread hit/miss counters, and a fused single-call `victory_blood_extra_uavs_walk` that scans slots `16..max_slots` directly in Blood without copying non-UAV slots. Exporting the four hot kernels via `@c_fn(..., signal_safe: true)` (rooted by `@export("victory_blood_view_memo_anchor")`) bypasses Blood's per-call `setjmp`/TLS `@export` trap firewall completely, eliminating ~50 ns/call of FFI entry overhead.

Paired 120s live GTA6 runs on the same `--release` binary (`scripts/load`, quiet machine, warm cache):

| metric | Rust default (`log2=10`) | Rust matched cap (`log2=14`) | Blood SIMD (`VICTORY_BLOOD_VIEW_MEMO=1`) |
|---|---|---|---|
| steady FPS / crit frame ms | 13.0 fps / 76.8 ms | 10.5 fps / 85.8 ms | **13.6 fps / 73.4 ms** |
| job hooks crit (`ms/frame`) | 27.6 | 38.8 | **25.3** (-8.3%) |
| `list_record.execute_indirect` | 5.44 ms (4.59 us/call) | 7.65 ms (6.70 us/call) | **4.43 ms (3.84 us/call)** (-16.3%/call) |
| `list_record.dispatch.hooks` | 1.79 ms (3.95 us/call) | 2.23 ms (5.31 us/call) | **1.29 ms (2.82 us/call)** (-28.6%/call) |
| `t.ei.compute_hooks` | 1.552 us/call | 1.960 us/call | **0.971 us/call** (-37.4% vs default, -50.5% vs `log2=14`) |
| `view_memo.miss` / hit rate | 11,553,188 (96.10%) | 9,787 (99.9965%) | **9,258 (99.9970%)** (-99.92% misses) |
| `extra_compute_uavs` job CPU share | 1.80% | 2.28% | **0.88%** (-51%) |
| `taint::` job CPU share | 2.16% | 1.63% | **1.13%** (-48%) |
| `resolve_records` / Blood memo share | 0.49% | 0.52% | **0.09%** (-82%) |

## Patched Blood v0.0.25 (`v0.0.25-bloody`) upgrade & new ports (2026-12-27, `--lto thin`)

Upgraded `blood/kernels` to Blood `0.0.25` with `--lto thin` and our local patched compiler (`~/.blood/toolchains/v0.0.25-bloody/blood`, branch `perf/bloody-patches` in `/home/desu/proj/blood`):
1. 64-bit integer SIMD (`std.simd.{u64x2, u64x4, i64x2, i64x4}`)
2. Zero-overhead trusted FFI (`@c_fn(..., trusted_abi: true)` — `noalias nocapture noundef nonnull [readonly] align N`, `range(i64 0, 2^48/elem_sz)` on 64-bit slice lengths, zero entry traps on slices/pointers/POD structs, call-site `alwaysinline` eliminating wrapper thunks and `mut [T]` stack spills, and `attributes #7` `"frame-pointer"="none"` recovering `%rbp`)
3. Branchless `std.core.select_{u64,i64,u32,i32}` (`cmov`) and `std.core.prefetch_read_{u64,u32,u8}` (`prefetcht0`)
4. Loop-invariant SIMD span checks (`len < need || at > len - need`) eliminating SIMD `load_slice`/`store_slice` loop traps
5. Direct x86 `vptest` (`@llvm.x86.avx.ptestz.256`) for `ZeroTest` (`w == 16 || w == 32`) and direct `vmovmskpd`/`vmovmskps` for `w == 4`
6. Sound bounded-`f32` `cvttps2dq` overflow/NaN repair elision + `DemandedBits`-friendly `xor (uno ? 0x80000000 : 0)` + `range(i32 lo, hi+1)` return attribute (`places.blood`)
7. 1- and 2-source `from_array` `shufflevector` folding (`maybe_push_vec_shuffle_array`, cutting 4×4 `f64` transposes 22 → 8 instructions)
8. Clang 23.1.7 + lld 23.1.7 auto-selection in `crates/victory-blood/build.rs` (matching `rustc`'s LLVM 23) and optional cross-language ThinLTO bitcode archive emission (`BLOOD_STATICLIB_BITCODE=1`)

The full patched Blood v0.0.25 compiler fork lives in-tree at **`blood/fork/`** (see [`blood/fork/BLOODY_PATCHES.md`](fork/BLOODY_PATCHES.md)) and can be rebuilt and installed into `~/.blood/toolchains/v0.0.25-bloody/` via:

```sh
blood/build-toolchain.sh
```

Every port below was kept **only** after proving a repeatable `--release` speedup over Rust, with zero inner-loop bounds traps verified via `objdump -d`.

### Shipped wins

| Kernel / path | Change | Measured `--release` gain | Escape hatch |
|---|---|---|---|
| `kernels/heap_scan.blood` (`list/heap_{roots,scan,stamp}.rs`) | 100%-safe AVX2 descriptor-heap dirty/tag scan | **1.60–1.81x** vs live Rust; **1.88–2.20x** vs matched 4x Rust | `VICTORY_BLOOD_HEAP_SCAN=0` |
| `kernels/bitmap_scan.blood` (`victory-devmem/src/bitmap.rs::decode`) | Zero-trap 32-word `u32x8` zero-skip + adaptive SIMD popcount | **4.23–36.03x** vs live Rust (`HashMap`/`HashSet`); **1.45–4.01x** vs matched sparse Rust; **1.04–1.30x** vs explicit AVX2 Rust at 5–100% density | `VICTORY_BLOOD_BITMAP_SCAN=0` |
| `kernels/dirty_fold.blood` (`victory-devmem/src/{dirty,exec/alias}.rs`) | Flat bitmap fold + `u64x4` `vptest` granule coalesce (`%rbp` recovered via `#7`) | `fold`: **2.55–9.10x** vs live `BTreeSet` (256–32768p), **0.99–1.02x** vs flat safe Rust (`<=16p` fallback); `merge`: **1.15–1.76x** faster than matched flat safe Rust in kernel | `VICTORY_BLOOD_DIRTY_FOLD=0` |
| `kernels/span_flips.blood` (`victory-devmem/src/vram_tiles_light.rs`) | Zero-trap branchless span flip probe & tracker | **2.38–21.42x** vs live MIXED; **10.37–103.86x** vs live NO-OP; **1.10–1.91x** vs matched branchless safe Rust | `VICTORY_BLOOD_SPAN_FLIPS=0` |
| `kernels/view_memo.blood` | Eliminated 12–15 inner-loop bounds traps | `extra_uavs_walk`: **1.94x** sparse, **1.20x** dense | `VICTORY_BLOOD_VIEW_MEMO=0` |
| `kernels/walk_memo.blood`, `stamp_memo.blood`, `taint_tail.blood`, `heap_scan.blood` | Zero-trap audit: 0 traps / 0 `ud2` / 0 calls on hot paths | `-9–12%` walk, `-7–17%` stamp_memo, `-11–31%` taint_tail, `-13–30%` heap_scan | — |
| `kernels/root_scan.blood` (`resource/root_last.rs`, the 16 kept ranges of root arguments) | All 16 ranges at once by the signs of `u64` differences (`i64x4`), a flush in one call; entries in force worked out once a generation | Lookup: **5.3–18.3x** vs live Rust at 4–16 ranges (1.4–1.7x at one); **1.02–1.13x** vs best safe Rust, **1.02–1.16x** at batch 8–32 with `-C target-cpu=native`. Whole `resolve_roots_into`: **1.6–5.8x** at 4–14 ranges | `VICTORY_BLOOD_ROOT_SCAN=0` |
| `kernels/content_hash.blood` (`victory-gpu/src/target/content_hash.rs`) | 100%-safe 8-acc AVX2 `u64x4` streaming hash + `>= 2 MiB` `prefetcht0` | **+8–27%** over live `unsafe` Rust `hash_avx2_full` (0 traps/calls/spills) | `VICTORY_BLOOD_CONTENT_HASH=0` |
| `kernels/rgba_scan.blood` (`victory-gpu/src/target/shown.rs`) | 100%-safe AVX2 `u8x32` + non-FMA `f32x8` Rec.709 luma RGBA8 summary | **7.7–12.5x** vs live Rust; **6.4–9.1x** vs matched safe Rust (ties explicit `unsafe` AVX2 Rust) | `VICTORY_BLOOD_RGBA_SCAN=0` |
| `kernels/mapped_diff.blood` (`victory-gpu/src/target/mapped.rs::changed_span`) | Single-pass 128 B `u8x32` `vptest` forward/backward diff | **17.5–19.0x** vs live Rust at 4 KiB (`915->52 ns`), **2.2–2.9x** at 64 KiB, **1.5–2x** at 1 MiB+; ties matched safe AVX2 Rust `>= 128 B` | `VICTORY_BLOOD_MAPPED_DIFF=0` |
| `kernels/core_fast.blood` (`victory-core/src/hash.rs`, XXH3-128) | 100%-safe AVX2 `u64x4` late-swap long-input XXH3-128 (`15`-insn inner loop) | **1.17–1.30x** E-core (~**2x** P-core) vs live SSE2; **1.15–1.18x** vs `rust avx2`; **0.99–1.11x** vs matched late-swap AVX2 Rust | `VICTORY_BLOOD_CORE_HASH=0` |
| `kernels/bcpack.blood` (`dstorage/portable_codec.rs`, BCPack textures) | The 12–16 rANS lanes of a stream step together (2 x `i32x8`), up to 8 input bytes given out a round by `swizzle`; the blocks behind them stay Rust | Whole decode: **2.0–2.8x** vs live Rust (geomean 2.39x), **1.04–1.06x** vs the same design in safe Rust; lanes alone 2.7–4.4x and 1.04–1.07x (P-core, streams made from the shipped models) | `VICTORY_BLOOD_BCPACK=0` |
| `kernels/xma_imdct.blood` (`victory-hle/src/modules/audio.rs`, XMA2 audio) | AVX2 `f64x4` IMDCT (2-vec `shufflevector` 4×4 transpose, 0 `vblendpd`), `f32x8` windowing, zero-repair `vcvttps2dq` PCM | **4.3–15x** vs live Rust; **0.98–1.15x** vs matched AVX2 Rust across IMDCT, window, PCM, and whole frames (0 `ud2`/traps) | `VICTORY_BLOOD_XMA=0` |
| `kernels/bcn_decode.blood`, `bc6h_decode.blood`, `bc7_decode.blood` (`victory-blood`) | 100%-safe AVX2/F16C batch block decoders for BC1–BC5, BC6H (UF16/SF16), and BC7 (all 8 modes) | BC1–BC5: **1.92–3.79x** vs live, **1.01–1.13x** vs matched AVX2; BC6H: **5.66–7.76x** vs live, **1.03–1.24x** vs matched `x86-64-v3`; BC7: **12.94–39.72x** vs live, **1.01–1.62x** vs matched AVX2 | — |
| `kernels/pixel_conv.blood` (`victory-blood`) | 7 bit-exact AVX2/F16C batch pixel format converters (`rgba8`, `srgb8`, `f16<->f32`, `r11g11b10f`, `r10g10b10a2`, `r9g9b9e5`) | **1.06–150.0x** vs live Rust; **1.00–1.83x** vs matched AVX2 Rust (0 traps/`ud2`/calls across all 7) | — |
| `kernels/gfx10_decode.blood` (`victory-shader/src/gfx10/`) | Flat 16-byte RDNA2/GFX10 instruction stream pre-scanner | **12.96–53.55x** vs live CFG (**3.9–9.0x** vs live linear); ties flat safe Rust (`0.98–1.01x`, 0 `ud2`/traps/calls) | `VICTORY_BLOOD_GFX10_DECODE=0` |
| `kernels/spirv_scan.blood` (`victory-spirv/src/parse.rs`) | Single-pass zero-copy SPIR-V `Instruction` scanner (`15`/`19`-insn loops, no `push`/`pop`) | **1.84–2.69x** vs live `parse`; **6.4–12.8% faster** than matched preallocated Rust on large GTA6 modules | `VICTORY_BLOOD_SPIRV_SCAN=0` |
| `kernels/spirv_cost.blood` (`victory-shaders/src/{spirv_cost,packfile}.rs`) | Single-pass SPIR-V cost scanner + 4-way batch-16 packfile lookup | `spirv_cost`: **3.95–6.27x** vs live; `packfile` batch-16: **4.12–6.16x** vs live, **2.35–3.43x** vs hoisted safe Rust | `VICTORY_BLOOD_SPIRV_COST=0` |
| `kernels/vk_sanitize.blood` (`victory-vulkan/src/sanitize.rs`) | AVX2 `u64x4` `contains`, `dir_write`, `hot2`, and single-pass `encode_words` | **2.50–25.54x** vs live Rust; **1.02–2.46x** vs matched safe Rust across all 4 kernels | `VICTORY_BLOOD_VK_SANITIZE=0` |
| `kernels/taint_scan.blood` (`taint/index.rs`, `taint/book.rs`) | Zero-trap AVX2 `u64x4` 1-span & 2-span SoA overlap scan (`4w`/`8w`) + lazy `EytzRanges` negative filter | **1.06–4.59x** vs live AoS (`N >= 16` / `N >= 4`); **111.8–172.3x** on `N=4096` MISS via `EytzRanges`; **1.00–1.22x** vs hand-written `unsafe` Rust AVX2 on 23/24 rows | `VICTORY_BLOOD_TAINT_SCAN=0` |
| `kernels/range_scan.blood` (`uav_memory.rs`, `eytz_build`, adaptive `prefetch_read_u64`) | Lock-free `ArcSwap<EytzRanges>` for `uav_memory::covers`, iterative 8-wide AVX2 `victory_blood_eytz_build`, adaptive `n >= 32768` `prefetch_read_u64` | `uav_memory::covers`: **1.77–2.24x** (1T) / **12.47–13.01x** (4T) vs `Mutex<BTreeMap>`; `eytz_build`: **2.73–5.99x** vs recursive Rust (`0.98–1.04x` vs iterative Rust); `prefetch`: **7–11.9%** faster than Rust dependent lookups at `N >= 32768` (-19% vs unprefetched Blood at 64k) | `VICTORY_BLOOD_UAV_MEM=0` |
| `kernels/range_scan.blood` (Eytzinger + `range_bsearch_batch`) | Replaced `while d < levels` with `while k <= n` (5-inst branchless loop, 0 traps) + 4-way branchless pow2 `range_bsearch_batch` | Eytzinger: **-8–10%** (`8.94 -> 8.08 ns`, **2.20–2.82x** vs Rust `partition_point`, **5.67x** vs `BTreeMap`); `bsearch_batch`: **4.41x** vs baseline Blood (`45.37 -> 10.29 ns`, **1.62x** vs Rust `bs`, **1.05x** vs matched 4-way Rust) | — |
| `kernels/raw.blood` (`detile_fast`) | Fixed XOR bounds bug, inlined `safe_row*`, eliminated tail traps (`7 -> 2` `vzeroupper`) | **+7.7% to +25.8%** vs `Rust raw` on BC7/BC3/XOR modes (`bc7_2048_64kb_r_x` **1.258x**) | — |
| `kernels/probe_reduce.blood` (`victory-remap/src/pattern.rs`, signature scan; used by `cargo xtask keys`, by no frame) | Two rarest bytes of the signature (sampled from the image) at 128 starts at once, `u8x32`; then the first 32 bytes under a mask | One thread, the title's 115 MiB image, five signatures: **1.2–25x** vs live `coolfindpattern`; level with the same walk in safe Rust (**0.84–1.36x** by medians, both ways within noise, load 80–97). `Signature::find` on all cores: median of four signatures 35 -> 13–20 ms in the quiet pairs, CPU time **2.5–3.6x** less | `VICTORY_BLOOD_PROBE_REDUCE=0` |
| `kernels/spirv_dce.blood` (`victory-spirv-emit`, `guard_coalesce::pure_dce`) | One walk with an opcode class table, uses and definition of an id in one word, `u64x4` scan for unused candidates, worklist; runs copied whole. No allocation an instruction | Whole `pure_dce`: **4.5–7.9x** vs live Rust at 9k–150k words (145k-word module 2.1 -> 0.38 ms at load 90). Against the same walk in safe Rust: kernel **1.05–1.15x** on real modules (0.93–1.12x on a synthetic 10k one), whole function **0.92–1.12x**, about a tie | `VICTORY_BLOOD_SPIRV_DCE=0` |

`probe_reduce` too is a gain of the algorithm. On a buffer of one repeated value (`remap`'s older benches) it gains nothing: the old search never stops there.
The old search also misses a signature over 16 bytes with a wildcard at byte 16; the kernel finds it (test in `pattern.rs`).
`root_scan` is a gain of the algorithm, not of the language: safe Rust with the same signs and `_mm256_movemask_pd` is within a few percent.
So is `bcpack`: nearly all of its gain is stepping the lanes at once, and the matched Rust (`benches/bcpack/matched.rs`) is 4–6 % behind. No real packed stream was timed: the bench makes its own.
So is `spirv_dce`: `cargo bench -p victory-blood --bench spirv_dce -- <a spirv-* cache folder>` prints both, and with `check` before the folder compares every module of it.
Beware of `portable_simd`'s `to_bitmask` as the Rust side of a comparison: it costs two shuffles a vector and made Blood look 1.6–1.9x faster.
`cargo bench -p victory-blood --bench root_scan` prints all four; `bench_flush` (`root_last_tests.rs`, ignored) times the whole flush.
Never loaded: the 5.58 % of the CPU `resolve_roots_with` had in w438b holds more than this lookup.

### Evaluated & skipped (did not beat matched safe Rust)

- `list/table_shared.rs` (`note_texture_batch`, `validate`): even with patched Blood (`u8x16`, `trusted_abi`), SwissSet loses to live `TexBloom` below ~64 textures (live tables average ~11 slots); a flat key table beats live Rust by **1.25–1.37x** at 12–32 textures but ties safe Rust (**0.91–1.01x**). 4x unrolled `validate` ties safe Rust (`7.85 ns` at 16 textures).
- `stamp_cbv/low.rs::walk`: Blood SIMD is **1–4% slower** than live Rust on game-shaped mixed tables (~144 of 218 ns is atomic CAS writes + counters; decode is only ~10–23 ns).
- `shape_cache` (removed): lost to Rust.

## Linear rows into tiled memory (`kernels/tile_fast.blood`, `victory_blood::tile_fast`, 2026-12-27)

The reverse of `detile_fast`, for `XGTextureComputer`'s copies (`victory-hle/src/modules/xg/copy.rs`, `VICTORY_BLOOD_XG_TILE=0` = Rust).
The bytes of `Layout::tile` in all 2,490 subresources of `tests/tile_parity.rs`; it does 1,960 itself and refuses 530 (rows whose runs differ in size),
which go to `Layout::tile`. No `ud2` in the machine code. `cargo bench -p victory-blood --bench tile_fast`, one P core, load 50-60, GiB/s
fastest of 400 turns, two rounds:

| texture | Rust `Layout::tile` | Blood | |
|---|---|---|---|
| `bc7_2048_64kb_d` | 14.2, 12.8 | 15.4, 14.6 | 1.09-1.14x |
| `bc1_1024_64kb_s` | 17.8, 16.4 | 22.2, 20.9 | 1.25-1.27x |
| `rgba8_1024_4kb_s` | 8.7, 8.8 | 9.0, 8.9 | level |
| `rgba8_128_64kb_d` | 13.8, 15.0 | 17.3, 18.0 | 1.20-1.25x |
| `bc7_2048_64kb_d_x` | 9.1, 8.9 | 13.1, 13.0 | 1.44-1.47x |
| `bc7_2048_64kb_s_x` | 5.7, 6.7 | 11.7, 14.9 | 2.04-2.22x |
| `bc7_2048_64kb_r_x` | 9.2, 11.1 | 13.0, 14.4 | 1.30-1.41x |
| `bc1_2048_4kb_s_x` | 6.3, 7.3 | 14.2, 18.0 | 2.26-2.47x |
| `rgba8_1024_64kb_r_x` | 5.6, 7.4 | 10.3, 14.4 | 1.84-1.93x |
| `rgba16f_512_64kb_s_x` | 5.9, 7.3 | 14.0, 18.2 | 2.37-2.50x |

On an E core the XOR modes and `bc7_2048_64kb_d` keep a lead (1.1-1.9x); the other three pattern textures are level (0.9-1.05x).
`Layout::tile` has no fixed-size copies in the XOR modes (`Layout::detile` has): part of the lead there is that, not the language.
Copies *out*: `Layout::detile` splits 256 KiB and more over rayon. Against it `detile_fast` (one thread) is ahead at the median up to 2 MiB
(1.5-3.5x on the P cores) and mostly behind at 4 MiB (0.5-1.1x), so `xg/copy.rs` uses it up to 2 MiB only (`BENCH_DETILE=1`). That is on a busy
machine: by the fastest turns, with idle cores to split over, Rust leads from 2 MiB on (0.6x).
