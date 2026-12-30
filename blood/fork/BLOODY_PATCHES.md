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

6. **Hoisted `f32` splat bounds, `FloatMul`/`Fma` bound propagation, AVX2 pack narrowing, `movmsk` `range(i32 0, 16)`** (`compiler/llvm/body/places.blood`, `compiler/llvm/simd/movemask.blood`)
   - Added `f32_const_scalar_in` and `f32_slot_unique_const_splat` (whole-function unique whole-slot `StorePlace` check rejecting partial writes, `TakeSlot`, `LendPlace`, and `SwapPlaces`) and wired it into `f32_splat_const` so hoisted loop-invariant splats (`let zero = f32x8.splat(0.0)`, `maxv`, `half`) preserve `F32VecBounds` across loops.
   - Extended `x86_f32_reg_bounds` to propagate bounds through `LaneBinary.FloatMul` (non-negative constant splat factor) and `LaneOp.Fma` (non-negative constant splat factor + finite constant splat addend), evaluated in `f64` and capped to `[-2^31, 2147483520]`.
   - Added `x86_i32_vec_in_range`, `x86_has_avx2` (gating strictly on AVX2, failing closed on AVX1-only/generic targets), and `maybe_push_vec_narrow_array` (in `push_place_op` `.MakeTuple`, between `maybe_push_vec_cast_array` and `maybe_push_vec_shuffle_array`): folds proven in-range `[u8; 32]`, `[i8; 32]`, `[u16; 16]`, `[i16; 16]` built from `i32x8`/`u32x8` `IntTrunc` lanes into `@llvm.x86.avx2.pack{u,s}sdw` + `pack{u,s}swb` + `vpermd` (`[0,4,1,5,2,6,3,7]`) or `vpermq` (`[0,2,1,3]`), replacing LLVM 23's 13-instruction `vpshufb` + 3× `vpermd` + 3× `vpblendd` lowering with 4 instructions.
   - Attached LLVM 23 `range(i32 0, 16)` to `@llvm.x86.sse.movmsk.ps` and `@llvm.x86.avx.movmsk.pd.256` call sites in `emit_lane_movemask`.

7. **Native atomics (`lock cmpxchg16b`), unaligned loads/stores, address prefetch, AVX2 `vmovmskps` (`w == 8`)** (`std/core.blood`, `compiler/bir/symbol_id.blood`, `compiler/llvm/{calls,llvm_body,simd/movemask}.blood`)
   - Added 11 intrinsics (`prefetch_read_addr`, `atomic_load_{slice_u32,u32,u64}_acq`, `atomic_cas_{u64,u128}_acqrel`, `atomic_fetch_or_u64_seqcst`, `unaligned_{load,store}_{u32,u64}`), lowering `atomic_cas_u128_acqrel` directly to LLVM `cmpxchg ptr, i128, i128 acq_rel acquire, align 16`.
   - Added direct AVX2 `llvm.x86.avx.movmsk.ps.256` lowering for `w == 8`.

8. **Cold sentinel early-return branch weights** (`compiler/llvm/metadata.blood`, `compiler/llvm/body/function.blood`)
   - Adds `cold_sentinel_return_prof(blocks, i)` reusing reserved `!0` / `!1` (`cold_branch_prof`) on unweighed `Branch` terminators where exactly one target is a side-effect-free constant-sentinel return (`0` / `u32::MAX` / `u64::MAX`) and the other continues execution (non-`Return`).
   - Prevents LLVM `LoopVectorize` and block placement from bloating zero-trap early-return bounds guards in hot loops; turned `cfg_dom_intervals` on `1309k.spv` from 0.86× to 1.08× vs matched safe Rust and lifted `live_gate_init` from 1.12× to 1.13–1.29× vs matched safe Rust (14.7–17.5× vs live Rust).

9. **Entry-guard slice-length `@llvm.assume` preservation** (`compiler/llvm/body/function.blood`)
   - Adds `plan_entry_guard_slice_assumes` + `collect_entry_or_facts` to emit `@llvm.assume(icmp uge %arg_i_len, C)` at the post-guard block of linear early-return slice-length guard chains (including `BitOr`-combined guards).
   - Preserves length invariants across LLVM 23's `SimplifyCFG` folding of guard chains into `select i1`, eliminating bounds traps across `bcpack_blocks.blood` (BC1/BC4/BC5 traps `4/4/7 -> 0/0/0`).

10. **True branchless `!unpredictable` metadata on `std.core.select_*`** (`compiler/llvm/calls.blood`)
    - Attaches inline `, !unpredictable !{}` to `select i1` emitted for `std.core.select_{u64,i64,u32,i32}`, preventing LLVM 23's `x86-cmov-conversion` from silently lowering explicitly branchless selects back into conditional branches (`ja`/`jb`) inside loops.
    - Matches `std.core.select_*`'s documented contract (`cmov`/`csel` with zero control-flow branches). Lifted `victory_blood_spans_union` from `1.09×` to `1.28×` vs matched safe Rust and turned `victory_blood_gap_in_spans`'s binary-search loop into pure `cmovbe`/`cmova` (`1.37–1.59×` vs matched safe Rust on unpredicted random queries).

11. **Dynamic `SliceLen` entry-guard `@llvm.assume` & acyclic block walk fix** (`compiler/llvm/body/function.blood`)
    - Extends `plan_entry_guard_slice_assumes` with `EntryDynLenFact { len_reg, rhs_reg, strict_gt }` to emit `@llvm.assume(icmp uge/ugt i64 %len_ssa, %rhs_ssa)` for single-def dynamic `SliceLen` entry guards (`Lt`/`Le`, including `mut [T]` slices and `BitOr` chains).
    - Fixes a pre-existing bug where the linear walk required `next_b > b`, which stopped after guard #1 on Blood's AST-to-BIR block order `[bb_0, bb_1 (merge), bb_2 (then), bb_3 (else)]` (where `else_bb (3) -> merge (1)` has `1 < 3`). Replaced with acyclic `!visited[next_b]`.
    - Verified via `llvm-dis` emitting `%eg_dyn_5/6/7` assumptions on `stamp_v3_scan_fast` (`ctrl.len() >= mask + 17`, `hot.len() > mask`, `cold.len() > mask`). Built & sealed into isolated `$PWD/target/blood-dev/` (installed `~/.blood/toolchains/v0.0.25-bloody/` untouched).

12. **Direct x86 AVX2 `pmovmskb` intrinsics (`w == 16`/`32`) with `range` attrs, eliminating `asm ""` barriers** (`compiler/llvm/simd/movemask.blood`)
    - Lowers `w == 16` and `w == 32` non-`ZeroTest` `Movemask` ops on x86-64 AVX2 / AVX-512BW directly to `@llvm.x86.sse2.pmovmskb.128(<16 x i8>)` (with `range(i32 0, 65536)`) and `@llvm.x86.avx2.pmovmskb(<32 x i8>)`, and attaches `range(i32 0, 256)` to `w == 8` `@llvm.x86.avx.movmsk.ps.256`.
    - Eliminates `bitcast <W x i1>` (immune to LLVM 18–23 `combineBITREVERSE` #250985) and removes the `call i32 asm "", "=r,0"` optimization barrier on every SwissMap `boolx16.bitmask` / `boolx32.bitmask` probe loop across Bloody.
    - Built & sealed strictly into isolated `$PWD/target/blood-dev/` (installed `~/.blood/toolchains/v0.0.25-bloody/` untouched).

13. **Byte-vector `movemask` on `std.simd.{u8,i8}x{16,32,64}` (`pmovmskb` / `vpmovmskb`)** (`std/simd.blood`, `compiler/ir/intrinsics.blood`, `compiler/check/{sig/node/{ty,export},vals/call}.blood`, `compiler/prove/bir/op_types.blood`, `compiler/eval/interp_simd.blood`, `compiler/asm/native/intrinsics.blood`, `compiler/llvm/simd/{lane_ops,movemask}.blood`)
    - Added `Want.SimdMaskOrBytes` on `ROW_SIMD_MOVEMASK` (leaving `Want.SimdMask` strict for `Select`/`Compress` and leaving `ROWS.len()` and `IntrinsicId` / `LaneOpKind` wire ordinals unchanged).
    - Exposed `std.simd.{u8,i8}x{16,32}.movemask(v) -> u32` and `std.simd.{u8,i8}x64.movemask(v) -> u64` extracting bit 7 (MSB / sign bit) of every byte lane (`@inline(always)` wrappers over `boolx*.bitmask(v >= 0x80u8)` / `boolx*.bitmask(v < 0i8)` so single-stage bootstrap from `v0.0.25-bloody` succeeds cleanly; compiler also accepts `@intrinsic("simd_movemask")` directly on `simd<u8|i8, N>`).
    - On x86-64 emits `@llvm.x86.sse2.pmovmskb.128` (`range(i32 0, 65536)`) for `w == 16` (and split `w == 32` without AVX2) and `@llvm.x86.avx2.pmovmskb` for `w == 32` (and split `w == 64` on AVX2) with zero `trunc`, zero `sext`, and zero `asm ""` barriers; direct `@llvm.wasm.bitmask.v16i8` on Wasm SIMD128; `icmp slt ..., zeroinitializer` on ARM64 NEON and generic fallback; MSB-shifted `NativeCode.movemask` on native backend; exact bit-7 extraction in BIR VM.

14. **Dynamic byte-table shuffle (`vpshufb`) on `std.simd.{u8,i8}x{16,32}` and 32-bit lane `movemask` (`movmskps`/`vmovmskps`) on `std.simd.{u32,i32}x{4,8}`** (`std/simd.blood`, `compiler/llvm/simd/lane_ops.blood`, `compiler/llvm/llvm_simd_movemask_tests.blood`)
    - Exposed `std.simd.{u8,i8}x{16,32}.shuffle_bytes(table, idx)` with exact `vpshufb`/`pshufb` semantics (bit 7 set zeroes the lane; bits `4..=6` ignored; 128-bit lane-local on `x32`), implemented as `@inline(always)` single-stage bootstrap-compatible wrappers over `swizzle(table, idx & splat(0x8fu8))`.
    - Added `swizzle_x86_idx_mode` in `compiler/llvm/simd/lane_ops.blood`: on x86 SSSE3/AVX2/AVX-512BW, elides the `llvm.uadd.sat(..., 112)` saturation bias whenever `idx` is masked by a constant `u8` splat with `(m & 0x70) == 0` (including hoisted unique-store slots), and bypasses the `BitAnd` itself when `m == 0x8f`, emitting direct single-instruction `@llvm.x86.ssse3.pshuf.b.128` / `@llvm.x86.avx2.pshuf.b` / `@llvm.x86.avx512.pshuf.b.512` (leaving `NEON`/`Wasm`/generic masked and `swizzle` `>= 16` zeroing untouched).
    - Exposed `std.simd.{u32,i32}x{4,8}.movemask(v) -> u32` as `@inline(always)` single-stage bootstrap-compatible wrappers over `boolx{4,8}.bitmask(v >= 0x8000_0000u32)` / `boolx{4,8}.bitmask(v < 0i32)`, lowering directly to `vmovmskps` (`@llvm.x86.sse.movmsk.ps` / `@llvm.x86.avx.movmsk.ps.256`) on x86-64 AVX2+.
    - Built & sealed strictly into isolated `$PWD/target/blood-dev/` (installed `~/.blood/toolchains/v0.0.25-bloody/` untouched).

15. **AVX2 saturating pack (`vpackuswb`/`vpackusdw`) and byte/dword lane blend (`vpblendvb`/`vblendvps`)** (`std/simd.blood`, `compiler/llvm/simd/lane_ops.blood`, `compiler/llvm/body/places.blood`, `compiler/llvm/llvm_simd_movemask_tests.blood`)
    - Exposed single-stage bootstrap-compatible `@inline(always)` zero-trap methods in `std/simd.blood`:
      - `std.simd.i16x8.pack_us_u8(a, b) -> simd<u8, 16>` (`packuswb`, `[a[0..8], b[0..8]]`),
      - `std.simd.i16x16.pack_us_u8(a, b) -> simd<u8, 32>` (AVX2 `vpackuswb` 128-bit lane-local `[a[0..8], b[0..8], a[8..16], b[8..16]]`),
      - `std.simd.i32x8.pack_us_u16(a, b) -> simd<u16, 16>` (AVX2 `vpackusdw` 128-bit lane-local `[a[0..4], b[0..4], a[4..8], b[4..8]]`),
      - `std.simd.u8x16.blendv(a, b, mask) -> simd<u8, 16>` (`pblendvb` / `vpblendvb`),
      - `std.simd.u8x32.blendv(a, b, mask) -> simd<u8, 32>` (`vpblendvb`),
      - `std.simd.f32x8.blendv(a, b, mask: simd<u32, 8>) -> simd<f32, 8>` (`vblendvps`, exact bitwise select preserving `-0.0` and NaN payloads).
    - Generalized `x86_has_avx2` to `x86_has_tier(c, X86Tier.{Sse2,Sse41,Avx,Avx2})` in `compiler/llvm/body/places.blood` and `swizzle_u8_const_before` / `swizzle_u8_splat_const_in` to width-typed `lane_int_const_before` / `lane_int_splat_const_in` in `compiler/llvm/simd/lane_ops.blood`.
    - Added `emit_x86_blendv` / `blendv_x86_mask_reg` in `compiler/llvm/simd/lane_ops.blood` emitting `@llvm.x86.sse41.pblendvb`, `@llvm.x86.avx2.pblendvb`, and `@llvm.x86.avx.blendv.ps.256` directly (eliminating `icmp` + `trunc` + `select`), and `maybe_push_vec_packus_array` in `compiler/llvm/body/places.blood` emitting `@llvm.x86.sse2.packuswb.128`, `@llvm.x86.avx2.packuswb`, and `@llvm.x86.avx2.packusdw` directly from the raw unclamped sources (allowing the `min`/`max` clamps to DCE completely).
    - Built & sealed strictly into isolated `$PWD/target/blood-dev/` (installed `~/.blood/toolchains/v0.0.25-bloody/` untouched).

16. **AVX2 multiply-add (`vpmaddubsw`/`vpmaddwd`), horizontal SAD (`vpsadbw`), and unsigned rounding byte average (`vpavgb`)** (`std/simd.blood`, `compiler/llvm/simd/lane_ops.blood`, `compiler/llvm/body/places.blood`, `compiler/llvm/llvm_body.blood`, `compiler/llvm/llvm_simd_movemask_tests.blood`)
    - Exposed single-stage bootstrap-compatible `@inline(always)` zero-trap methods in `std/simd.blood` (both 256-bit and 128-bit twins):
      - `std.simd.u8x32.maddubs_i16(a: simd<u8, 32>, b: simd<i8, 32>) -> simd<i16, 16>` (`vpmaddubsw`) & `std.simd.u8x16.maddubs_i16(a: simd<u8, 16>, b: simd<i8, 16>) -> simd<i16, 8>` (`pmaddubsw`/`vpmaddubsw`),
      - `std.simd.i16x16.madd_i32(a: simd<i16, 16>, b: simd<i16, 16>) -> simd<i32, 8>` (`vpmaddwd`, `@inline(always)` alias of `i16x16.madd`) & `std.simd.i16x8.madd_i32(a: simd<i16, 8>, b: simd<i16, 8>) -> simd<i32, 4>` (`pmaddwd`/`vpmaddwd`, alias of `i16x8.madd`),
      - `std.simd.u8x32.sad_u64(a: simd<u8, 32>, b: simd<u8, 32>) -> simd<u64, 4>` (`vpsadbw`) & `std.simd.u8x16.sad_u64(a: simd<u8, 16>, b: simd<u8, 16>) -> simd<u64, 2>` (`psadbw`/`vpsadbw`),
      - `std.simd.u8x32.avg_u8(a: simd<u8, 32>, b: simd<u8, 32>) -> simd<u8, 32>` (`vpavgb`) & `std.simd.u8x16.avg_u8(a: simd<u8, 16>, b: simd<u8, 16>) -> simd<u8, 16>` (`pavgb`/`vpavgb`).
    - Added `X86Tier.Ssse3` and shared helpers `unwrap_simd_copy` / `lane_elem_src` in `compiler/llvm/body/places.blood`:
      - `maybe_emit_x86_pmaddubsw` in `compiler/llvm/simd/lane_ops.blood` (called from `emit_lane_sat`) lowers `sat_add(even, odd)` of `widen_u8(a) * widen_i8(b)` directly to `@llvm.x86.ssse3.pmadd.ub.sw.128` / `@llvm.x86.avx2.pmadd.ub.sw`,
      - `maybe_push_vec_sad_array` in `compiler/llvm/body/places.blood` lowers 8-byte `u64` sum `MakeTuple` over `sat_sub(a, b) | sat_sub(b, a)` directly to `@llvm.x86.sse2.psad.bw` / `@llvm.x86.avx2.psad.bw`,
      - `maybe_emit_x86_pavgb` in `compiler/llvm/simd/lane_ops.blood` (called from `push_call_op` in `compiler/llvm/llvm_body.blood`) lowers `(a | b) - ((a ^ b) >> 1)` directly to `@llvm.x86.sse2.pavg.b` / `@llvm.x86.avx2.pavg.b`.
    - Verified end-to-end single-instruction emission with `bad=0` (zero `ud2`/`__blood_trap`/`__blood_panic`) on `x86-64-v3 --release --staticlib` (14 insns for each 256-bit op, 13 insns for each 128-bit op, with memory operand folding) and runtime parity including `255 * -128` / `255 * 127` signed saturation and `-32768 * -32768` wrap edge cases.
    - Built & sealed strictly into isolated `$PWD/target/blood-dev/` (installed `~/.blood/toolchains/v0.0.25-bloody/` untouched).

17. **AVX2/SSE2 signed saturating packs (`vpackssdw`/`vpacksswb`), rounded-high multiply (`vpmulhrsw`), and unsigned rounding word average (`vpavgw`)** (`std/simd.blood`, `compiler/llvm/simd/lane_ops.blood`, `compiler/llvm/body/places.blood`, `compiler/llvm/llvm_body.blood`, `compiler/llvm/llvm_simd_movemask_tests.blood`)
    - Exposed single-stage bootstrap-compatible `@inline(always) @overflow(wrap)` zero-trap methods in `std/simd.blood` (both 256-bit and 128-bit twins; also added the `std.simd.u16x8` namespace matching `u16x16`):
      - `std.simd.i32x8.pack_ss_i16(a: simd<i32, 8>, b: simd<i32, 8>) -> simd<i16, 16>` (`vpackssdw`) & `std.simd.i32x4.pack_ss_i16(a: simd<i32, 4>, b: simd<i32, 4>) -> simd<i16, 8>` (`packssdw`/`vpackssdw`),
      - `std.simd.i16x16.pack_ss_i8(a: simd<i16, 16>, b: simd<i16, 16>) -> simd<i8, 32>` (`vpacksswb`) & `std.simd.i16x8.pack_ss_i8(a: simd<i16, 8>, b: simd<i16, 8>) -> simd<i8, 16>` (`packsswb`/`vpacksswb`),
      - `std.simd.i16x16.mulhrs_i16(a: simd<i16, 16>, b: simd<i16, 16>) -> simd<i16, 16>` (`vpmulhrsw`, exact `((a*b + 0x4000) >> 15).to_i16()`, including `(-32768)*(-32768) -> -32768`) & `std.simd.i16x8.mulhrs_i16(a: simd<i16, 8>, b: simd<i16, 8>) -> simd<i16, 8>` (`pmulhrsw`/`vpmulhrsw`),
      - `std.simd.u16x16.avg_u16(a: simd<u16, 16>, b: simd<u16, 16>) -> simd<u16, 16>` (`vpavgw`, exact `(a + b + 1) >> 1`) & `std.simd.u16x8.avg_u16(a: simd<u16, 8>, b: simd<u16, 8>) -> simd<u16, 8>` (`pavgw`/`vpavgw`).
    - Extended `lane_int_const_before` in `compiler/llvm/simd/lane_ops.blood` to unwrap up to 4 `Copy` / integer negation (`IntNegWrap`/`IntNegNoWrap`/`IntNegChecked`) hops (two's-complement via `((v ^ mask) + 1) & mask`) so negative clamp bounds (`-128i16`, `-32768i32`) match whether constant-folded or negated.
    - Generalized `maybe_push_vec_packus_array` / `unwrap_packus_clamp` in `compiler/llvm/body/places.blood` to accept `min_val` and lower `packsswb.128`, `packsswb`, `packssdw.128`, and `packssdw` directly from raw unclamped inputs (allowing `min`/`max` clamps to DCE completely).
    - Added `mulhrs_match_lane` / `maybe_push_vec_mulhrs_array` in `compiler/llvm/body/places.blood` (wired in `push_place_op` `.MakeTuple`) lowering `(((a[k].to_i32() * b[k].to_i32()) + 16384i32) >> 15i32).to_i16()` directly to `@llvm.x86.ssse3.pmul.hr.sw.128` / `@llvm.x86.avx2.pmul.hr.sw`.
    - Generalized `maybe_emit_x86_pavgb` to `maybe_emit_x86_pavg` in `compiler/llvm/simd/lane_ops.blood` (called from `push_call_op` in `compiler/llvm/llvm_body.blood`) lowering `(a | b) - ((a ^ b) >> 1)` on `u16x8`/`u16x16` directly to `@llvm.x86.sse2.pavg.w` / `@llvm.x86.avx2.pavg.w`.
    - Verified end-to-end single-instruction emission with `bad=0` (zero `ud2`/`__blood_trap`/`__blood_panic`) on `x86-64-v3 --release --emit staticlib` (14 insns for each 256-bit op, 13 insns for each 128-bit op, with memory operand folding) and bit-exact runtime parity across extremes (`i32::MIN`/`i32::MAX`, `i16::MIN`/`i16::MAX`, `-32768 * -32768 -> -32768`, `65535 + 65535 -> 65535`) plus 1024 random trials.
    - Built & sealed strictly into isolated `$PWD/target/blood-dev/` (installed `~/.blood/toolchains/v0.0.25-bloody/` untouched).
