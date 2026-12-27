# Bloody Fork of Blood v0.0.25

This directory contains Bloody's in-tree fork of the [Blood](https://blood-lang.org) compiler and standard library, branched from upstream `dev` commit `219f79e` (`v0.0.25`) with five performance-focused compiler/stdlib patches (`perf/bloody-patches` @ `41e00b4`).

Build and install into `~/.blood/toolchains/v0.0.25-bloody/` with:

```sh
blood/build-toolchain.sh
```

## Patches on top of upstream `219f79e`

1. **`4c108d0` — SIMD 64-bit lanes, `@c_fn(..., trusted_abi: true)`, branchless select & prefetch, loop-invariant SIMD span checks, `BLOOD_STATICLIB_BITCODE=1`**
   - Added `u64x2`, `u64x4`, `i64x2`, `i64x4` portable SIMD namespaces in `std/simd.blood`.
   - Added `@c_fn(..., trusted_abi: true)` for zero-check Rust→Blood C ABI entrypoints with `noalias nonnull` slice marshaling.
   - Added branchless `select_*` and `prefetch_read_*` intrinsics (`std/core.blood`) and loop-invariant SIMD span check hoisting.
   - Added `BLOOD_STATICLIB_BITCODE=1` to emit LLVM bitcode archives for cross-language ThinLTO.

2. **`77f7020` — `alwaysinline` `trusted_abi` export bodies and zero-trap `StructPtr`** (`compiler/llvm/unit/export.blood`)
   - Attached call-site `alwaysinline` to `trusted_abi` `@c_fn` wrappers, eliminating wrapper thunks, stack-arg double copies, `mut [T]` `{ ptr, i64 }` allocas, and prologue `vzeroupper`s.
   - Zero-trap `noalias nonnull` `StructPtr` marshaling under `trusted_abi`.

3. **`388f23b` — `noundef`/`nocapture`/`range` on `trusted_abi` slices & direct x86 `vptest` `ZeroTest`** (`compiler/llvm/unit/export.blood`, `compiler/llvm/simd/movemask.blood`)
   - Emits `noundef`, `nocapture`, and `i64 noundef range(i64 0, 2^48 / elem_sz)` on 64-bit `trusted_abi` slice lengths so LLVM proves index arithmetic non-wrapping (eliminating loop wrap checks and `ud2`s).
   - Emits `@llvm.x86.avx.ptestz.256` / `sse41.ptestz` (`vptest`) directly for `MovemaskPredMode.ZeroTest` (`w == 16 || w == 32`).

4. **`26bef8d` — Sound bounded-`f32` `cvttps2dq` overflow/NaN repair elision** (`compiler/llvm/body/places.blood`)
   - Tracks same-block finite `F32VecBounds` across `select`/clamp/add chains feeding `f32 -> i32`/`u32` vector casts.
   - Elides provably-dead `vcmpleps`/`vxorps`/`vcmpordps`/`vandps` masks around `vcvttps2dq` and uses `DemandedBits`-friendly `xor (uno ? 0x80000000 : 0)` when `x < 2^31` is proven (collapsing clamped audio PCM / pixel conversions to a single `vcvttps2dq`).

5. **`41e00b4` — `trusted_abi` `"frame-pointer"="none"` (`#7`), x86 `vmovmskpd`/`vmovmskps`, `cvtt` `range` attr, 2-vector `shufflevector` fold**
   - Emits `attributes #7` with `"frame-pointer"="none"` on `trusted_abi` exports (recovering `%rbp`, all 15 x86-64 GPRs, while keeping `"frame-pointer"="non-leaf"` on normal Blood functions).
   - Lowers 4-lane x86 AVX2 masks directly to `@llvm.x86.avx.movmsk.pd.256` (`vmovmskpd`) or `@llvm.x86.sse.movmsk.ps` (`vmovmskps`), replacing 12-instruction pack/shuffle sequences.
   - Attaches LLVM 23 `range(i32 lo, hi+1)` to bounded `cvttps2dq` calls, enabling `vpackusdw`/`vpackuswb` narrowing.
   - Folds 1- or 2-source `from_array` lane permutations into LLVM `shufflevector` (`maybe_push_vec_shuffle_array`), cutting 4×4 `f64` transposes from 22 to 8 instructions.
