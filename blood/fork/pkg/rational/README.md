# rational

Pure-Blood, zero-FFI exact normalized signed fractions (`Rational`) with an inline 64-bit fast path
and arbitrary-precision `std.bigint.BigInt` spill. `caps: []`, zero dependencies beyond `std`, zero
`unsafe`.

## Representation & Invariants

`Rational` represents every rational number `q = num / den` in one unique canonical form:

- `den >= 1` (strictly positive; sign lives on `num`).
- `gcd(|num|, den) == 1`.
- `0` is always `0 / 1`.
- **Inline 64-bit fast path:** whenever `num` fits in `i64` and `den` fits in `u64`, `Rational`
  stores `(num: i64, den: u64)` inline with zero heap allocations. Intermediate `Small` operations
  use register-only 128-bit `U128` arithmetic (`std.u64.mul_wide`, `div_rem_wide`, `carrying_add`,
  `borrowing_sub`; 2-limb `u128_rem` uses 56 B of fixed stack arrays, still zero heap allocations)
  and Stein's binary GCD before spilling to `std.bigint.BigInt`.
- **Canonical demotion:** whenever an arbitrary-precision `Big` operation reduces to a fraction
  fitting in `(i64, u64)`, it demotes back to `Small`, keeping `Eq`, `Ord`, and `Hash` canonical.
- **Multi-limb GCD:** `BigInt` reduction uses register `gcd_u64` (`<= 64` bits), register
  `gcd_u128` (`<= 128` bits), and an in-place mutable 63-bit Lehmer 2×2 cofactor matrix GCD
  over stack `[u64; 65]` buffers (`> 128` bits, zero loop allocations up to 4,096 bits, `Vec<u64>`
  fallback above 4,096 bits) with in-place Knuth D Euclidean fallback on large quotients, plus
  Knuth's two-GCD formula for general addition/subtraction (power-of-two denominators skip GCD
  via shifts, falling back when a required left shift exceeds `std.bigint.MAX_LIMBS`, and equal
  `Big` denominators skip the denominator GCD) and cross-cancellation for multiplication/division.

## API Summary

- **Constructors:** `zero`, `one`, `from_i64`, `from_u64`, `from_ratio(i64, i64)`,
  `from_signed_u64(bool, u64, u64)`, `from_bigint`, `from_bigint_ratio`, `from_f64(f64) -> Option<Rational>`.
- **Predicates & accessors:** `is_zero`, `is_one`, `is_pos`, `is_neg`, `is_int`, `signum`, `num`,
  `den`, `to_ratio_i64() -> (i64, u64) fails { std.Overflow }`.
- **Traits & comparisons:** `std.Eq`, `std.Ord`, `std.Hash`, `std.Default`, `std.Show`, plus
  `cmp`, `lt`, `le`, `gt`, `ge`, `min`, `max`, `clamp`.
- **Arithmetic:** `neg`, `abs`, `recip`, `add`, `sub`, `mul`, `div`, `rem`, `div_rem`,
  `div_euclid`, `pow(i32)`, and scalar `add_i64`, `sub_i64`, `mul_i64`, `div_i64`.
- **Rounding:** `trunc`, `floor`, `ceil`, `round` (ties away from zero), `round_even` (ties to
  even), `fract`, and `*_bigint` variants returning `std.bigint.BigInt`.
- **IEEE-754 binary64:** `from_f64` (exact dyadic conversion for every finite `f64`, including
  subnormals; `.None` for NaN/±Inf) and `to_f64` / `to_f64_exact() -> (f64, bool)` (exact
  round-to-nearest-even matching Go `(*big.Rat).Float64()`).
- **Text codecs:**
  - `parse(str)` / `parse_bytes([u8])` (`fails { std.Malformed, std.DivByZero }`): integers
    (`[+-]?digits`), fractions (`[+-]?digits/digits`, unsigned denominator), decimals (`0.25`, `.5`,
    `5.`), and scientific notation (`1.25e-3`). Whitespace is rejected; both the written
    exponent and, for non-zero decimals, the shifted effective exponent `|exp - eff_frac_len|` (after
    trimming trailing fractional zeros) are capped at `MAX_PARSE_EXP` (`1_000_000`) to prevent
    unbounded allocation.
  - `to_str` (canonical `"num"` or `"num/den"`), `to_ratio_str` (always `"num/den"`),
    `to_decimal_str(scale)` (fixed-point rounded half-away-from-zero), `to_exact_decimal_str`
    (`.Some(str)` iff reduced `den = 2^a * 5^b`), `format_into`, `format_ratio_into`.

## Example

```blood
let a = rational.Rational.from_ratio(1, 3)?
let b = rational.Rational.parse("0.25")?
let sum = a.add(b)                 // 7/12 (inline 64-bit, zero heap allocations)
assert sum.to_str() == "7/12"
assert sum.to_decimal_str(4u64) == "0.5833"
let (f, exact) = sum.to_f64_exact() // exact == false
```

## Limitations

- `parse` / `parse_bytes` accepts base-10 integers, unsigned-denominator fractions, decimals, and
  base-10 scientific notation (`e`/`E`); non-decimal prefixes (`0x`/`0b`/`0o`) and hex floats (`p`)
  are not parsed (unlike Go `(*big.Rat).SetString`).
- `pow` fails `std.Overflow` when the exact numerator or denominator would exceed
  `std.bigint.MAX_LIMBS` (`8_388_608` limbs).
- Because `std.bigint.BigInt` keeps its limb storage private, multi-limb (`> 128`-bit) GCD
  unpacks operands once via SWAR hex decoding into mutable stack/scratch `[u64]` buffers and
  repacks results `> 128` bits back via hex; operations outside GCD (`BigInt.mul`, `div`, `add`)
  still allocate fresh `BigInt` buffers per call.
