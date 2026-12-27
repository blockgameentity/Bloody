# regex

A pure Blood regular expression engine. It needs no capabilities or FFI. A splitter is
compiled once into a `Scanner` (a pattern it can't compile fails `regex.Refused`) and then
scanned without allocating:

```blood
fn word_scanner() -> regex.Scanner fails { regex.Refused } {
    let word = regex.pattern("\\s+|\\p{L}+|[\\s\\S]", regex.ascii())?
    regex.scanner(word)
}
```

## Engines

- `pattern(text, unicode)` / `pattern_unicode(text) -> Compiled` builds a **splitter**.
  `end(scanner, bytes, start)` returns the exclusive end of the chosen piece at `start`.
  A split pattern must cover every byte, so it ends with a catch-all. `end_open` reports
  `Cut.Pending` until a byte decides the piece or completes a partial UTF-8 scalar.
- `Matcher.compile(pattern, options)`, `Matcher.compile_with_unicode(pattern, tables, options)`, and
  `Matcher.from_parsed(parsed, options) -> Matcher` (configured via `CompileOptions`, or trailing
  labeled args such as `word: true`, `ucp: true`, `unicode: false`, `budget: .Runtime`,
  `longest: true`, `dialect: .PosixEre`) support **whole-input** `matches`, **presence** `is_match` / `is_match_bytes`,
  **spans** `find`, `find_at`, `find_bytes`, `find_all`, `find_all_bytes`, and **captures**
  `captures`, `captures_at`, `captures_all`, `capture_names`, `capture_index`. Pass
  `CompileOptions {}` for defaults (builtin UCD 16.0.0, ASCII POSIX classes, const-bounded DFA).
- `pike(text, unicode)` / `pike_unicode(text)` / `pike_from_parsed(parsed) -> Pike` runs
  **ordered** search with reusable `PikeWork`, submatch `Captures` and replacement templates
  (`expand_template`, `expand_template_into`, `template_needs_captures`, `validate_template`).
- `compile_pcre(pattern)` / `compile_pcre_with(pattern, opts) -> PcreMatcher` (`pcre.blood`, with `PcreOptions` and reusable `PcreScratch`) runs the separate backtracking PCRE engine for patterns that need backreferences, lookaround, or possessive quantifiers. All `PcreMatcher` searches enforce the same per-attempt and search-wide budgets: `is_match`, `find`, and `captures_at` return `false` / `.None` on exhaustion (setting `PcreScratch.budget_exceeded` on `*_scratch` calls), while the fallible `try_*` variants surface `MatchLimitExceeded`.

Spans are half-open byte offsets. DFA searches prefer the longest match at the earliest start:
`find` on `a|ab` in `ab` returns `0..2`. Pike searches and captures prefer the first successful
alternative (`0..1`). Lazy, multiline-anchor, mixed-anchor, wide literal alternation and runtime
Pike fallback searches also use first priority. `matches` asks whether the entire input belongs
to the language, regardless of which prefix would win a search. Iterators suppress an empty
match at the end of the previous match and advance after an empty by one scalar, or one byte in
byte mode and the `_raw` iterators. Ill-formed UTF-8 breaks a scalar match; later valid text is
still searchable. Raw byte atoms can match invalid bytes. Likewise, in strict Unicode mode a
non-empty negative lookahead `(?!X)` intentionally evaluates over scalars and rejects an
ill-formed UTF-8 byte (e.g. `a(?!b)` returns `false` on `b"a\xff"`); byte mode
(`unicode: false` / `(?-u)`), raw-byte/lossy patterns, and the separate byte-oriented
`compile_pcre` engine inspect raw bytes and return `true`.

## How a search runs

`parse_unicode` / `parse_runtime` produce a `Parsed` tree. `Parsed.info()` exposes its
`PatternInfo`, including `has_lookaround` for callers that reject lookaround. In the default engine
(`Matcher`), whole-input, presence, and span searches never backtrack; capture extraction may use
a bounded, memoized `O(m * n)` bit-state DFS with capture-slot undo before falling back to the
Pike VM.

- For positive runs such as `a{1000}`, `[a-z]{200}` or `(ab){100}`, `engine/run.blood` can
  store one counted transition instead of a state per copy. A nonmember at the last required
  byte rules out a window of starts. Unicode runs count decoded scalars; periodic literal
  runs compare bytes one period apart. Greedy sequences over a single byte class can reserve
  their mandatory suffix and compute capture positions from the surplus. Assertions, ambiguous
  units, and unsupported capture shapes use the general engines.
- `prefilter.blood` derives required bytes and fixed-gap pairs from the tree. These
  filters can reject a region but a candidate still needs verification. `teddy.blood`
  handles 2–8 literals with SlimTeddy and 9–64 with FatTeddy; a complete literal set can
  answer directly. Wider literal alternatives can use Aho–Corasick.
- General patterns use eager forward and unanchored DFAs. `has_flat_dfa()` includes counted
  transitions. If only the forward table fits, the scanner can try a candidate and then
  carry the earliest live start per state. Otherwise runtime compilation can fall back to
  the ordered Pike VM. Once an earlier start has reached the entry instruction at this
  byte, a lower-priority fresh start adds no new paths. Pike keeps one winning thread per
  instruction per input position, with additional work for capture slots. The built-in
  runtime dialect can also lower more than 63 scalar classes to UTF-8 byte instructions
  while retaining scalar search boundaries.

## Language and limits

Literals, `.`, `\n \r \t \f \v \0`, hex escapes, `\p{Lu}` / `\P{...}` / `\p{^...}` properties,
POSIX classes, `\d`, `\w`, `\s` and their complements, class ranges, negation and set operations,
`^` / `$`, `\A` / `\z`, `\b` / `\B`, numbered and named groups (`(?P<name>...)`, `(?<name>...)`),
`(?:...)`, `|`, greedy and lazy `? * + {m} {m,} {m,n}`, and `(?!X)` over one class or scalar.
Use `${name}` for Unicode names and names containing `.`, `[` or `]` in templates.

Inline flags `i`, `m`, `R`, `s`, `u`, `x`, `U` are scoped `(?flags:...)` or group-wide
`(?flags)` with `-` negation. `R` excludes CR and LF from dot unless `s` is set, and `mR`
never splits a CRLF pair. Runtime `x` ignores whitespace and `#` comments inside classes too;
const-bounded patterns keep those class characters literal. A trailing `+` can make a single
symbol's quantifier possessive in const-bounded patterns; runtime syntax permits stacked repeats.

Setting `CompileOptions.dialect` to `Dialect.PosixBre` or `Dialect.PosixEre` switches
`Matcher.compile` and `Matcher.compile_with_unicode` to the linear-time subset of POSIX.1-2017
BRE (§9.3) or ERE (§9.4): `\` is literal and leading `]` is literal inside `[...]`, bracket set
operators and nesting are disabled, stacked quantifiers are rejected in both dialects (`PosixEre`
also rejects inline `(?...)` groups and lazy/possessive suffixes, whereas in `PosixBre` unescaped
`(`, `)`, `?`, `+`, `{`, `}`, and `|` match literally), Perl escapes (`\d`, `\w`, `\s`, `\b`, `\x`,
`\u`) match literally rather than as classes, and GNU BRE extensions (`\+`, `\?`, `\|`) stay literal
in `PosixBre`. In `PosixEre`, an unmatched `)` and bare `}` outside a bound match literally per
POSIX.1-2017 §9.4.3. Backreferences (`\1`–`\9`), collating symbols (`[[.ch.]]`), equivalence classes
(`[[=a=]]`), and negated `[:^...:]` classes are refused. Pair with `longest: true` for POSIX
leftmost-longest spans on PikeVM paths, and pair `unicode: false` with `budget: BudgetMode.Runtime`
for raw-byte `.` / negated-class matching (matching `Dialect.Default`); `.` excludes newline and
`^`/`$` match start/end of input.

`Refused { from, to, why }` reports unsupported syntax (including backreferences, lookbehind
and positive lookahead) and budget failures. The separate PCRE engine (`compile_pcre_with`) shares the runtime parser's 1,048,576-byte length and 16,384 distinct-atom caps while keeping its own limits (16,384 AST nodes, 32,768 bytecode instructions, 249 nested groups/lookarounds, and 256-scalar lookbehind width).
Const-bounded parsing allows 4,096 pattern bytes, 64 captures, 512 distinct atoms and 16,384
estimated nodes. Runtime parsing allows 1,048,576 bytes, 16,384 captures, 16,384 distinct atoms
and 2,097,152 estimated nodes; the runtime Pike program also has a 2,097,152 instruction cap.
The parser bounds group and class depth (32 frames) and repeat depth (250 per path).
Determinization has independent work and table budgets; a compact run still obeys parse limits.
A pattern that parses can still be refused by those `Matcher` DFA limits under the default
`ConstBounded` budget; pass `CompileOptions { budget: .Runtime }` to fall back to PikeVM.

Builtin pinned **UCD 16.0.0** tables live in `ucd/ucd.blood` and `ucd/scripts.blood` (used by `Matcher.compile`,
`*_unicode`, and `analyze`). Scripts, binary properties and `\p{Age=}`/`\p{scx=}` live only
there, so they resolve even when a caller pins `regex.ascii()`: `\p{Greek}`, `\p{Han}` and
`\p{Alphabetic}` compile against any `Unicode` value. `ucd/scripts.blood` also pins `ScriptExtensions-16.0.0.txt`, so
`lookup_script_ext_chars` answers PCRE2's bare-script sets while `lookup_script_chars` stays the
plain `Script` property. `regex.Unicode { general, properties, folding }` lets callers supply
custom UCD rows; `regex.ascii()` pins the ASCII subset.
