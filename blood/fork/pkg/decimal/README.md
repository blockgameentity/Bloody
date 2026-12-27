# decimal

Exact base-10 money-grade 96-bit `Decimal` arithmetic with explicit scale, rounding modes, overflow policies, and buffer-backed zero-allocation text, binary, and JSON codecs (`to_str` and `encode_json_number` return owned `str`). `caps: []`; no FFI, no `unsafe`.

```sh
blood test pkg/decimal/
```

## Representation

`Decimal` represents `(-1)^neg * mantissa * 10^(-scale)`, where `0 <= mantissa < 2^96` and `0 <= scale <= 28` (`MAX_SCALE`). In memory it is `@repr(C)`, `Copy`, 16 bytes: `lo: u64`, `hi: u32`, `flags: u32`; `flags` bits `0..7` store scale, bit `31` stores sign, and bits `8..30` are always `0`. The [binary wire format](#api) puts the scale in different bits. Traits: `Copy`, `Eq`, `Ord`, `Hash`, `Default`, `Show`, `std.Json`.

- Zero preserves scale (`0.00` has `scale() == 2`) but sign is canonicalized non-negative.
- `std.Eq`/`std.Ord` compare mathematical value (`1.2 == 1.20`, `0 == 0.00`); `std.Hash` normalizes so equal values hash equally. `Decimal.exact_eq(a, b)` compares mantissa, sign, and scale verbatim.

## API

Constants: `ZERO`, `ONE`, `TWO`, `TEN`, `ONE_HUNDRED`, `ONE_THOUSAND`, `NEG_ONE`, `MIN`, `MAX`, `MAX_SCALE` (28), `MAX_STR_LEN` (31), `BYTES` (16).

Errors are flat `fails`: `std.Overflow`, `std.DivByZero`, `std.Malformed`, `decimal.Inexact`, `decimal.InvalidScale { scale }`.

Rounding (`decimal.Rounding`): `HalfEven` (banker's), `HalfAwayFromZero`, `HalfTowardZero`, `TowardZero`, `AwayFromZero`, `Ceiling`, `Floor`.

Constructors/conversions: `from_i64`, `from_u64`, `from_i64_scale`, `from_u64_scale`, `from_parts`, `from_parts_u32`, `from_u128_scale`, `from_f64`, `to_parts`, `to_i64_trunc`, `to_u64_trunc`, `to_f64`.

Arithmetic:
- `checked_add`, `checked_sub`, `checked_mul`, `checked_div`, `checked_rem`: checked ops; intermediate scale/precision reduction uses `HalfEven`; `checked_rem` is exact at `max(a.scale(), b.scale())` and never overflows.
- `add_with`, `sub_with`, `mul_with`, `div_with`: explicit `Rounding`.
- `mul_rounded(a, b, scale, rounding)` and `div_rounded(a, b, scale, rounding)`: single-rounding exact 192-/283-bit product or quotient directly to `scale`, eliminating double rounding.
- `div_exact`: fails `Inexact` if the exact quotient does not terminate within 96 bits and `scale <= 28`.
- `saturating_add`, `saturating_sub`, `saturating_mul`: clamp to `Decimal.MIN`/`Decimal.MAX`.
- `neg`, `abs`: infallible sign-magnitude ops.

Scale/rounding: `round`, `round_dp`, `round_dp_with`, `trunc`, `trunc_dp`, `floor`, `ceil`, `fract`, `rescale`, `rescale_exact` (fails `Inexact` if any non-zero digit would be lost), `quantize`, `normalize`, `is_integer`.

Money helpers: `Decimal.sum(xs: [Decimal])` (fast homogeneous-scale accumulator); `Decimal.allocate(amount, weights, scale)` (largest-remainder penny-exact allocation whose shares sum exactly to `amount`).

Codecs:
- Text: `parse`, `parse_bytes`, `parse_with`, `parse_bytes_with`, `parse_exact`, `parse_bytes_exact` accept plain decimal and scientific `e`/`E` notation. `format_into`, `format_fixed_into`, `format_scientific_into`, `to_str` (inline SSO for lengths `<= 23`).
- 16-byte binary wire: `to_le_bytes`, `from_le_bytes`, `write_le_into`, `from_le_slice_exact`; big-endian `to_be_bytes`, `from_be_bytes`, `write_be_into`, `from_be_slice_exact`. Strict reserved-bit and `scale <= 28` validation. Little-endian layout is `[flags_le(4), lo_le(8), hi_le(4)]`, where `flags = (neg << 31) | (scale << 16)` holds the scale in bits `16..23` (matching `rust_decimal::Decimal::serialize()`; note `.NET Decimal.GetBits` orders `[lo, mid, hi, flags]`, so reorder words when interchanging with .NET).
- JSON (`impl std.Json for Decimal`): encodes as a quoted decimal string (`"123.45"`) to preserve precision and scale; decodes quoted strings and unquoted RFC 8259 numbers from raw bytes without `f64` loss; `absent()` fails `std.json.Bad { found: .Missing }`. `to_json_number` / `encode_json_number` emit unquoted JSON numbers.

## Example

```blood
let price = decimal.Decimal.parse("19.99")?
let qty = decimal.Decimal.parse("3.500")?
let line_total = price.mul_rounded(qty, 2u8, .HalfEven)? // 69.96
let shares = decimal.Decimal.allocate(decimal.Decimal.parse("100.00")?, [1u64, 1u64, 1u64], 2u8)?
// shares == [33.34, 33.33, 33.33], sum == 100.00
```

## Tests

Hermetic unit, boundary, zero-allocation, and BigInt differential tests. Zero heap allocations across arithmetic, rounding, binary wire, and buffer-backed text codecs.

## Limitations

- Fixed 96-bit mantissa and `0..=28` scale; no arbitrary-precision `BigDecimal`.
- Zero is canonicalized non-negative (`-0.00` becomes `0.00`); IEEE-754 signed-zero semantics require tracking sign separately.
- No transcendental functions (`sqrt`, `powf`, `ln`, `exp`, trigonometric ops).
- `to_f64`/`from_f64` are bounded by IEEE-754 53-bit binary significand precision; `to_f64` rounds to nearest, ties to even, without allocating on the heap.
- JSON encodes as a quoted string by default; use the explicit number helpers when unquoted output is required.
