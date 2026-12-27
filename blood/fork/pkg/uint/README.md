# uint

Pure-Blood, allocation-free fixed-width unsigned integers: `U128`, `U256`, and `U512`.
`caps: []`, zero dependencies beyond `std`, zero FFI, zero `unsafe`, with zero heap allocations
verified across all widths via `@budget(max_heap_allocs: 0)` wrappers in `uint_tests.blood`.

Blood provides native unsigned scalars up to `u64` (plus the 2-word `std.u64.Wide` product/dividend
pair). `pkg/uint` builds the wider fixed-width unsigned integers cleanly on top of `std`'s
carrying/borrowing and wide-multiply intrinsics without duplicating any builtin scalar.

## Layout & Types

| Type | File | Limbs (`u64`, LE order) | Size (bytes) | Traits |
| --- | --- | --- | --- | --- |
| `U128` | `u128.blood` | `limbs: [u64; 2]` | 16 | `Copy`, `Eq`, `Ord`, `Hash`, `Default`, `Show` |
| `U256` | `u256.blood` | `limbs: [u64; 4]` | 32 | `Copy`, `Eq`, `Ord`, `Hash`, `Default`, `Show` |
| `U512` | `u512.blood` | `limbs: [u64; 8]` | 64 | `Copy`, `Eq`, `Ord`, `Hash`, `Default`, `Show` |

Every type is `@repr(C)` with little-endian limb ordering (`limbs[0]` holds bits `0..64`).
`std.Ord` compares most-significant limb first, matching numeric order.

## Conventions

- **Constants:** `BITS`, `BYTES`, `LIMBS`, `ZERO`, `ONE`, `MIN`, `MAX` on each companion.
- **Explicit overflow modes:**
  - `wrapping_add`, `wrapping_sub`, `wrapping_neg`, `wrapping_mul`, `wrapping_pow`, `wrapping_shl`, `wrapping_shr`: exact arithmetic modulo `2^BITS` (shifts modulo `BITS`).
  - `overflowing_*`: returns `(wrapped_value, overflowed: bool)`.
  - `carrying_add` / `borrowing_sub`: multi-word carry/borrow chaining, matching `std.u64.{carrying_add,borrowing_sub}`.
  - `checked_*`: fails `std.Overflow` when the exact result does not fit.
  - `saturating_add`, `saturating_sub`, `saturating_mul`: clamps to `MIN`/`MAX`.
- **Wide products & wide division:**
  - `U128.mul_wide(a, b) -> U256`, `U128.mul_add_wide(a, b, add) -> U256`, `U128.mul_hi(a, b) -> U128`, and exact inverse `U256.div_rem_u128(a, d) -> (U128, U128) fails { std.DivByZero, std.Overflow }`.
  - `U256.mul_wide(a, b) -> U512`, `U256.mul_add_wide(a, b, add) -> U512`, `U256.mul_hi(a, b) -> U256`, and exact inverse `U512.div_rem_u256(a, d) -> (U256, U256) fails { std.DivByZero, std.Overflow }`.
  - `U512.mul_hi(a, b) -> U512` computes the upper 512 bits of the exact 1024-bit product in stack scratch.
  - All three widths provide `carrying_mul_u64(a, b, carry) -> (Self, u64)` and `wrapping_mul_u64(a, b) -> Self`.
- **Division & square root:**
  - `div_rem`, `div`, `rem`, `div_rem_u64`, `div_ceil`: fail `std.DivByZero` on a zero divisor. Single-limb divisors use Granlund-Möller 2-by-1 normalized division; multi-limb divisors use stack-only Knuth Algorithm D.
  - `isqrt`: exact floor integer square root (`floor(sqrt(n))`).
- **Shifts & rotations:**
  - `shl` / `shr`: logical shifts; counts `>= BITS` yield `ZERO` without trapping.
  - `wrapping_shl` / `wrapping_shr`: mask count by `BITS - 1`.
  - `checked_shl` / `checked_shr`: fail `std.Overflow` when `shift >= BITS`.
  - `rotate_left` / `rotate_right`: rotate modulo `BITS`.
- **Byte & text codecs (allocation-free):**
  - Fixed-width arrays: `from_be_bytes`, `from_le_bytes`, `to_be_bytes`, `to_le_bytes`.
  - Slices: `from_be_slice` / `from_le_slice` (0..=BYTES, zero-extended, fails `std.Overflow` if longer), `from_be_slice_exact` / `from_le_slice_exact` (exact length, fails `std.Malformed { at: min(bytes.len(), BYTES) }`), `write_be_into` / `write_le_into` (fails `std.Overflow` if buffer is too small).
  - Text parsing: `parse` (optional `0x`/`0X`, `0b`/`0B`, or `0o`/`0O` prefix, else decimal), `parse_dec`, `parse_hex` (optional `0x`/`0X`), `parse_radix` (`2..=36`), `parse_bytes_radix`. Syntax errors always fail `std.Malformed { at }`; valid out-of-range values fail `std.Overflow`.
  - Formatting into caller buffers: `format_dec_into`, `format_hex_lower_into`, `format_hex_upper_into`, `to_hex_bytes_lower`, `to_hex_bytes_upper`. `std.Show` formats canonical decimal without intermediate heap allocation.

## Example

```blood
let a = uint.U256.from_halves(uint.U128.MAX, uint.U128.ONE)
let b = uint.U256.parse("0x10000000000000000")?
let wide = a.mul_wide(b)              // exact U512 product
let (q, r) = wide.div_rem_u256(b)?    // q == a, r == uint.U256.ZERO
let buf: [u8; 78] = [0u8; 78]
let len = q.format_dec_into(mut buf)? // zero heap allocations
```