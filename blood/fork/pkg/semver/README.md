# semver

Strict SemVer 2.0.0 parsing, ordering, formatting, and Cargo-dialect version requirements. Pure Blood: `caps: []`, no FFI, no `unsafe`, no dependencies beyond `std`.

## Example

```blood
let req = semver.VersionReq.parse(">=1.2.3, <1.8.0")?
let pre = semver.Version.parse("1.2.3-alpha.1")?
let rel = semver.Version.parse("1.3.0+sha.5114f85")?
assert !req.matches(pre)
assert req.matches(rel)
assert pre.cmp_precedence(rel) == .Less
```

## API

- `Version` (`major`, `minor`, `patch`, `pre`, `build`): `Eq`, `Ord`, `Hash`, `Default`, `Show`.
- `Prerelease` (no leading `-`) and `BuildMetadata` (no leading `+`): `Eq`, `Ord`, `Hash`, `Default`, `Show`.
- `Op`: `Exact`, `Greater`, `GreaterEq`, `Less`, `LessEq`, `Tilde`, `Caret`, `Wildcard`; `Copy`, `Eq`, `Hash`, `Show`.
- `Comparator`: single partial comparator; `Eq`, `Hash`, `Show`.
- `VersionReq`: AND of `0..=32` comparators; `Eq`, `Hash`, `Default`, `Show`.
- `Error` (`kind: ErrorKind`, `position: Position`, `at: u64`): `Copy`, `Eq`, `Hash`, `Show`.

- **Parse:** `.parse`/`.parse_bytes` on `Version`, `Prerelease`, `BuildMetadata`, `Comparator`, `VersionReq`.
- **Order:** `Version.cmp_precedence(a, b)` / `Version.eq_precedence(a, b)` use SemVer 2.0.0 §11 precedence, ignoring `build`; numeric pre-release identifiers compare numerically at arbitrary length without `u64` overflow. `std.Eq`/`Ord`/`Hash` include `build`, keeping `Map`, `Set`, sorted slices consistent.
- **Format:** `Version.to_str`, `push_to`, `formatted_len`, `format_into` (caller buffer); `Comparator.to_str`/`push_to`; `VersionReq.to_str`/`push_to`; `std.Show` for all public types.
- **Match:** `VersionReq.matches(ver)`, `Comparator.matches(ver)`.

## SemVer 2.0.0

`Version.parse` requires unsigned decimal `MAJOR.MINOR.PATCH` in `0..=u64.MAX`, no leading zeros except `0`, no signs/`v`/`V` prefix/surrounding whitespace. `-PRERELEASE` is dot-separated `[0-9A-Za-z-]+`; numeric identifiers have no leading zeros and compare numerically at arbitrary length. `+BUILD` is dot-separated `[0-9A-Za-z-]+`; leading zeros allowed.

## Requirement Dialect

- `*`/`x`/`X` → `VersionReq.STAR`: matches any non-prerelease version; must be the sole comparator.
- `=`/`>`/`>=`/`<`/`<=` + `M[.m[.p[-pre]]]` → `Op.Exact`/`Greater`/`GreaterEq`/`Less`/`LessEq`: exact on listed components (and pre if `p` present); `>`/`<` strict to partial (`>1` means `major > 1`, `<2` means `major < 2`); `>=`/`<=` include equality.
- `~M`, `~M.m`, `~M.m.p[-pre]` → `Op.Tilde`: `~1.2.3` = `>=1.2.3, <1.3.0`; `~1.2` = `>=1.2.0, <1.3.0`; `~1` = `>=1.0.0, <2.0.0`.
- `^M`, `^M.m`, `^M.m.p[-pre]`, bare `M.m.p` → `Op.Caret` (default): left-most non-zero SemVer-compatible updates (`^1.2.3` → `<2.0.0`; `^0.2.3` → `<0.3.0`; `^0.0.3` → `=0.0.3`; `^0.2` → `0.2.x`; `^0` → `0.x.y`).
- `M.*`, `M.m.*`, `M.*.*` (`*`/`x`/`X`) → `Op.Wildcard`: wildcard on omitted minor/patch when no explicit operator (`=1.*` keeps `Op.Exact` with `minor = None`).

**Rules:** conjunction only, comma-separated `1..=32` comparators (`MAX_COMPARATORS`); a 33rd fails with `ErrorKind.ExcessiveComparators`. Only ASCII space around operators, commas, and requirement ends; tabs/newlines rejected. Pre-release opt-in: non-empty `pre` matches only if every comparator matches and one specifies the same `major.minor.patch` with non-empty `pre`. Comparator build metadata is allowed only with `patch`, validated, and ignored for matching/formatting. Not supported: `||`, hyphen ranges (`1.0.0 - 2.0.0`), `v`, `!=`/`==`, comma-less comparator lists.

## Allocation & Limitations

Empty `Prerelease`/`BuildMetadata` tags have no runtime construction/drop; non-empty tags up to 23 bytes stay inline in SSO `str`; `VersionReq` stores 0/1/2 compact comparators inline, spilling to `Vec` at `3..=32` and caching `has_pre: bool` for O(1) pre-release rejection. Zero heap allocation is tested for plain/SSO `Version.parse`, `Version.cmp_precedence`, `Version.format_into`, short `Version.to_str`, 0/1/2-comparator `VersionReq.parse`, and `VersionReq.matches`.

- `major`/`minor`/`patch` are `u64`; overflow fails with `ErrorKind.Overflow`; numeric pre-release identifiers are unbounded.
- Only the Cargo dialect is supported (no npm `||`/hyphen ranges or PEP 440).
- `Version` is 72 bytes (`3 * u64` + two 24-byte `Option<str>`), trading wider cache stride on dense numeric comparison/sort arrays for zero-allocation 8–23 byte pre-release/build tags and zero `unsafe`.
