# Changelog

## Unreleased

- **`@sh`:** a NUL byte inside a quoted word is spelled `\0`, jq 1.8.2's own escape, so no
  shell word is silently truncated at it; a `'` still closes, escapes and reopens the
  quotation, and every other control byte (0x01..0x1f) stays as written inside the quotes.
- **Filters:** `builtins` now lists the 226 jq 1.8.2 signatures in reference order.
  This includes `paths`, `getpath`, `setpath`, `with_entries`, `any`, `all`,
  `flatten`, `pick`, `add(f)` and `toboolean`. Filters can import modules, read
  `input` or `inputs`, and use `--stream`, `--stream-errors` and `--seq`.
- **Updates:** assignments preserve the input to nested pipes. Array writes check
  large and invalid indices before growing the array. In-place folds check the
  resulting depth, including keys and values supplied by the filter.
- **Numbers and text:** parsing distinguishes signed literals from negation and
  preserves decimal spellings until arithmetic needs a number. String indices
  count Unicode code points. Global regex matches keep UTF-8 character boundaries.
- **Files and pipes:** POSIX file and module paths retain their bytes. Non-UTF-8
  filters and variable values are refused. A failed output write reports its cause
  and stops evaluation. A file named `<stdout>` is handled as a normal input.
- **`-s` pipelines (`group_by(..) | length`, `sort_by(..) | length`):** a slurped array is now
  evaluated in place instead of walking it through the streaming evaluator, which cloned the
  array and every element. 1,000,000 NDJSON records peak at 0.58 GB for
  `group_by(.status) | length` and 0.53 GB for `sort_by(.ms) | length` (was 2.34 GB / 2.37 GB;
  jq 1.7 peaks at 0.70 GB), and 2,000,000 records finish under a 4 GiB `ulimit -v` with no
  `arena_out_of_memory`. The streaming walker still serves chains that can make several values
  (`.[], (1/0)`), so values written before a fault are kept exactly as before.
- **Folds:** a `reduce`/`foreach` that appends to the accumulator it owns (`reduce range(n) as $i
  ([]; . + [$i])`, `.[$k] = $i`, `.[$k] += 1`, `. + {k: $v}`) is amortized O(1) per step instead
  of copying the whole accumulator: 80,000 steps went from 99 s / 172 s / 51 s to 0.03 s / 0.05 s
  / 0.05 s, and `reduce .[] as $e ({}; .[$e.actor.login] += 1)` over 200,000 events is now 0.66 s
  against jq 1.7's 1.03 s.
- **`|=` on a path that never existed** leaves the document alone (`{} | .a.b |= empty` is `{}`,
  `null | .a.b |= empty` is `null`, `[1,2] | .[5] |= empty` stays `[1,2]`), as jq does.
- **Depth:** the JSON reader counts jq 1.8.2's 10,000 parser slots, including a
  pending key in each object. This accepts a scalar inside 10,000 arrays or
  5,000 objects. The next opening delimiter reports its line and column.
  Stream paths and values built by filters have a separate 65,536-level limit.
- **Command line:** `--tab` and `--indent N` (jq's range: `-1` for a tab, `0` for one line).
- **Diagnostics:** failures name what was wrong — `bjq: unknown flag '--foo'; try --help`,
  `flag '--indent' needs a value`, `--indent takes a number between -1 and 7`, `parse error:
  invalid JSON at line 2, column 4`, `compile error: unknown function 'with_entries/1'`, and the
  OS's own sentence (`No such file or directory`, `Is a directory`) instead of `not_found`.
Adversarial jq 1.7.1 parity: 5,300+ differential cases found no crashes and no gaps in
`group_by`/`sort_by`/`|=`/optional iteration, but these twelve surfaces differed.

- **Streams:** a runtime error in one input document is reported on stderr and the next document
  still runs; the last document's outcome decides the exit status (5 after a final failure, 0
  when a later document succeeds), with or without `-e`. `-R` recovers the same way per line.
- **`def`:** functions resolve by `(name, arity)` like jq, so `def f: 1; def f(x): x + 10;
  [f, f(5)]` is `[1,15]` instead of a compile error.
- **`error(v)` / `catch`:** the typed payload survives, so `try error({"a":42}) catch .a` is
  `42`; a fault the evaluator raises itself still hands `catch` its message string.
- **Assignment:** `=` and `op=` read their right side before naming a path, so
  `5 | .a = empty` makes no output instead of a type error (`|=` still reads the path first).
- **Input:** one leading UTF-8 BOM is skipped exactly like jq (only at the very start of each
  input file, with a malformed prefix a parse error); `-R` keeps it, as jq does.
- **`@base64d`:** jq's decoder, so unpadded Base64 (JWT bodies) decodes, a single trailing digit
  is an error, and everything after the first `=` is ignored.
- **Recursion:** the cap is computed from the stack the process really has instead of 192:
  `main` asks the kernel for a 256 MiB stack (Linux grows it at run time), giving 4096 evaluator
  frames — about 2048 calls of a bare-parameter `def f(n)` or 4096 of `def f($n)` — and a
  smaller limit (macOS's fixed 8 MiB, or `ulimit -Hs 8192` on Linux) keeps the measured-safe
  ~179 it holds. Either way the limit is a typed fault, never a crash.
- **Builtins:** `range(from; upto; by)` walks negative and fractional steps (a zero step makes
  nothing), `sub`/`gsub` take a flags argument (`g` makes `sub` global), and a `null` flags
  argument means no flags for every regex builtin.
- **Syntax:** the redundant dot before a bracket chains like jq (`.a.[0]`, `.[0].[1]`).
- **Command line:** `--raw-output0` keeps its NUL terminator under `-j` and `-r`.

## 0.1.0 — 2026-12-10

First public release: a streaming JSON query tool in Blood, with jq's output bytes.

- **Query language:** `.`, fields and quoted fields, indexes, slices, `.[]`, `..`, pipes,
  commas, array and object constructors (computed and shorthand), `if`/`elif`/`else`,
  `try`/`catch`, `?`, `//`, `and`/`or`, comparisons, `+ - * / %`, unary minus, string
  interpolation, and the full `@text @json @html @uri @csv @tsv @sh @base64 @base64d` formats.
- **Variables and folds:** `EXP as $x | BODY` with array and object destructuring,
  `reduce`/`foreach`, path assignment (`=`, `|=`, `+=`, `-=`, `*=`, `/=`, `%=`, `//=`), and
  `del(path)`.
- **User functions:** `def name: body;`, `def name(a; $b): body;` with filter and value
  parameters, recursion (guarded by a typed fault), lexical closures, local definitions, and
  definitions inside pipes.
- **Regex:** `test`, `match`, `capture`, `scan`, `splits`, `sub`, `gsub` on the pure-Blood
  `pkg/regex` engine, with jq's output shapes (codepoint offsets, named captures, `g`/`i`/`m`/`s`/
  `x`/`n` flags).
- **Everyday builtins:** `walk`, `transpose`, `combinations`, `bsearch`, `indices`, `index`,
  `rindex`, `ltrimstr`, `rtrimstr`, `fromdate`, `todate` (and their `iso8601` spellings), `nth`,
  `limit`, `first`, `isempty`, `until`, `while`, `repeat`, `range` (one and two bounds), `error`,
  plus `abs`, `floor`, `ceil`, `round`, `explode`, `implode`, `trim`, `ltrim`, `rtrim`.
  `limit`/`first`/`nth`/`isempty` ask one dedicated limited walk (`eval_limited`) for
  exactly the values their own sink still wants, so the plain evaluator carries no cap and no
  abort flag at all: an inner buffer (`[...]`, `{...}`, `reduce`, `walk`, `sort_by`, `last`, `=`)
  is always complete (`first([1,2,3])` is `[1,2,3]`, `first(reduce (1,2,3) as $x (0; .+$x))` is
  `6`), a generator streams through any depth of selective stage
  (`[limit(1; 10 | range(.) | select(. > 5))]` is `[6]`, `[first(def g: 1,2; g | select(. > 1))]` is
  `[2]`), and a caught fault spends no budget (`first([1/0]?, 2, (1/0))` is `2`);
  `combinations` is depth-bounded, so a huge `n` is a typed fault rather than a stack overflow.
- **Command line:** `-c -r -j -S -s -n -e -R -f -M --raw-output0 --unbuffered`, `--arg`,
  `--argjson`, `--slurpfile`, `--rawfile`, `--args`, `--jsonargs`, `$ARGS`, `--`, `-h`, `-V`,
  and `--self-update` (SHA-256 verified release download on the shared strict command line:
  `--check`, `--self-update=X.Y.Z`,
  `--version X.Y.Z`, `--allow-downgrade`, a duplicate or mixed flag exits 2, and a two-word
  binding's value is never the flag, so `--arg x --self-update .` binds `$x`).
- **Tests:** 105 tests on a poisoned allocator, and a 159-case
  differential oracle against `jq 1.7` that also proves the fast planner and the general
  evaluator agree. A caught fault from a `def` call no longer leaks call depth, so 300 caught
  failures in a row stay 300 caught failures.