# 9. Wave width: the wave64 audit of `ds_swizzle`, DPP, `v_readlane` and EXEC

Console shaders are wave32 or wave64; an NVIDIA host subgroup is 32 lanes. A
wave64 program therefore runs as two host subgroups unless the pipeline asks
for `SubgroupSize 64`, and every cross-lane instruction has to keep working in
both cases. This is the record of PLAN §24 R7's wave-size bullet: each site the
bullet names, what it does now, and what is left.

## What was fixed

| site | was | now |
|---|---|---|
| `crates/victory-spirv-emit/src/emitter/vector.rs:495` | `v_readlane_b32` shared the `v_readfirstlane_b32` arm, so it emitted `OpGroupNonUniformBroadcastFirst` and read the **first active** lane's word where the program named a lane in an SGPR — lane 33 of a wave64 program came back as lane 0's | its own arm, `Emitter::read_lane` |
| `crates/victory-spirv-emit/src/emitter/operands.rs:57` | — | `read_lane`: `OpGroupNonUniformShuffle` to `s[src1] & 63` (wave64) or `& 31` (wave32), so the index is a lane of *this* wave and a wave32 program cannot name a lane it does not have |
| `crates/victory-spirv-emit/src/emitter/dpp.rs:31` | `dpp::known` had no `0x142`/`0x143`, so a DPP with `row_bcast15` or `row_bcast31` was silently **dropped**: `src_bits` returned the lane's own value, no permutation, no refusal | both known and lowered |
| `crates/victory-spirv-emit/src/emitter/dpp.rs:110` | `row_bcast15`/`row_bcast31` missing from `dpp_index` | `row_bcast15` = `row_base \| 15` (lanes 15, 31, 47, 63 of a 64-lane wave's four rows); `row_bcast31` = lane 31 of the wave, which in a wave64 wave is the last lane of the low half |
| `crates/victory-spirv-emit/src/emitter/dpp.rs:78` | `row_shl` emitted `row_base + lane + step`, counting the row twice, so every lane above row 0 read from the next row — and the `bound_ctrl` test the arm computed was discarded (`let _ = past;`) | `lane + step`, with a lane whose source would leave its row reading itself when `bound_ctrl` is clear |

The reference interpreter gained the same instructions so the two sides can be
compared: `crates/victory-isa-ref/src/lane.rs` (the permutations, from the
manual) and the `v_readlane_b32`/`v_readfirstlane_b32` arms in
`alu/scalar.rs`. `tests_lane.rs` in `victory-isa-ref` checks all of it at 64
lanes.

## What is left, and why

1. **No `SubgroupSize` execution mode.** `Module::finish`
   (`crates/victory-spirv-emit/src/module.rs:430`) declares `LocalSize` and
   never `SubgroupSize`, so a wave64 program runs as two 32-lane host
   subgroups. The emitter's arithmetic is now right per lane — a shuffle index
   is a lane of the wave, and a wave64 wave's 64 lanes are the console's 64
   lanes — but `OpGroupNonUniform*` still covers one host subgroup, so a
   `ds_swizzle`, a DPP and a `v_readfirstlane` see 32 lanes where the console
   saw 64. The fix is the mode plus the `SubgroupSizeControl` capability and a
   refusal when the device's `maxSubgroupSize` is 32; there is no path for it
   yet and the test that asserts it
   (`crates/victory-spirv-emit/src/emitter/tests.rs:548`) is `#[ignore]`d.
   It cannot be proved without a device, so it is not claimed here.
2. **Ballot width as data.** Nothing in `victory-spirv-emit` emits
   `OpGroupNonUniformBallot` yet; a compare writes its per-lane 0/1 to a
   register and `v_mbcnt_lo/hi_u32_b32` reads the lane index from
   `SubgroupLocalInvocationId` instead of counting a mask. A wave64 program
   that needs a 64-bit mask as a *value* therefore has no lowering, which is a
   refusal waiting to happen rather than a silent 32. The mask itself is right:
   `emitter/masks.rs` carries both dwords of EXEC and VCC
   (`crates/victory-spirv-emit/src/emitter/masks.rs:1`), and
   `structure/masks.rs:68` sizes a constant lane set by `wave64`.
3. **`bound_ctrl` — done, with one piece left.** Both halves of the flag are
   now lowered, on both sides. The reference takes it as an argument —
   `lane::dpp16(ctrl, lane, bound_ctrl)` — and answers `None` for a
   `row_shl`/`row_shr` lane whose source leaves the row when it is clear, and
   the row's clamped edge (lane 15 of the row for a shift left, lane 0 of it
   for a shift right, per the manual's DPP16 table) when it is set. The
   emitter reads the same flag: `dpp_index` clamps such a lane's source index
   into its row instead of letting it cross into the row below, and
   `Emitter::dpp_write` — called from `vector.rs` on the way to the store —
   applies the row/bank masks *and* `bound_ctrl`: with the flag clear the
   bounded lanes keep the destination's old word, and with it set they read
   zero. `row_shr` no longer emits `lane - step`; it selects the row's first
   lane for the lanes that leave the row, exactly as `row_shl` does. The
   `OpSelect` count is what `tests_lane.rs` in `victory-spirv-emit` asserts,
   since a shuffle's operands are not observable from the module alone.
   What remains is the `bound_ctrl` of **`v_permlane16_b32`/`v_permlanex16_b32`**
   (`emitter/vector.rs`), whose "out of range reads zero" rule is the
   permlane row rather than a DPP row, and is not needed by any title shader
   translated so far.
4. **`ds_swizzle_b32`'s group of 32** (`emitter/lds.rs:88-136`) and
   **`ds_bpermute_b32`'s** (`emitter/lds.rs:135`) are correct as written: both
   permutations are defined inside a group of 32 on the console, so a wave64
   program's two halves permute independently, and keeping the group base is
   what a 32-lane host subgroup does too. `ds_bpermute`'s comment says "RDNA
   permutes within each half of 32 lanes", which is the same rule.
5. **`v_mbcnt_lo/hi_u32_b32`** (`emitter/vector.rs:979`) lowers to
   `SubgroupLocalInvocationId`, not to a popcount of the mask. That is exact
   for the *lane index* the pair is used to compute, and wrong if a program
   reads the mask as data; see (2).
6. **`VICTORY_HOST_WAVE`** (`apps/victory/src/main.rs:492` →
   `victory_shader::emit::set_host_max_wave`, `crates/victory-shader/src/emit.rs:332`)
   is stored and **never read by anything**. It is set from
   `WaveLaneCountMax` too (`crates/victory-gpu/src/host.rs:1080`). The design
   it was for — translate a wave64 program as two 32-lane waves when its
   cross-lane code stays inside the halves — does not exist. Nothing in the
   emitter consults it, so it changes no module and is not a wave-width fix.
