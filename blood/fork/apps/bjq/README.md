# bjq

`bjq` runs jq filters over JSON files or standard input. It prints each result as JSON.
Use `-c` for one result per line or `-r` to print strings without quotes.

```sh
bjq -r '.user.name' access.ndjson
bjq -c 'select(.status >= 400) | {id, path, ms}' logs/*.ndjson
bjq -c 'with_entries(.key |= ascii_downcase)' settings.json
bjq -n 'builtins | length'
```

The source targets jq 1.8.2. `bjq -n builtins` lists the same 226 names and arities,
in the same order. The [differences below](#differences-from-jq) matter for scripts
that depend on error messages, raw argument bytes, or exact numerical results.

## Running a filter

```text
bjq [options] [--] FILTER [FILE...]
```

A file operand of `-` reads standard input. JSON values can span lines or share one line.
`-s` collects all the inputs into one array. `-n` runs the filter once on `null`, which
lets `input` and `inputs` decide when to pull the next value.

- **Flags:** `-c`/`--compact-output`, `-r`/`--raw-output`, `--raw-output0`, `-j`/`--join-output`,
  `-a`/`--ascii-output`, `-C`/`--color-output` (plus `NO_COLOR`),
  `-M`/`--monochrome-output`, `-S`/`--sort-keys`, `-s`/`--slurp`, `-R`/`--raw-input`,
  `-n`/`--null-input`, `-e`/`--exit-status` (`0` truthy, `1` false/null, `4` no output),
  `-b`/`--binary` (no-op; `bjq` always writes raw bytes without CRLF translation), `--seq`, `--stream`, `--stream-errors`, `--unbuffered`, `--tab`,
  `--indent N` (`-1..7`), `-f`/`--from-file FILE`, `-L DIR` (module search path),
  `--arg NAME VALUE`, `--argjson NAME JSON`, `--slurpfile NAME FILE`, `--rawfile NAME FILE`,
  `--args`, `--jsonargs`, `--build-configuration`, `--`, `-h`/`--help`, `-V`/`--version`.
- **Query language:** `.`, `.field`, `."key"`, `.a.[0]`, optional `?`, `.[i]`, `.[-i]`,
  `.[a:b]` (static and dynamic slice bounds, fractional floor/ceil rounding), `.[]`, `..`,
  pipes, commas, `[...]`, `{k: e, shorthand, (expr): e}`, string interpolation and
  `@text @json @html @uri @csv @tsv @sh @base64 @base64d` formats, `as` destructuring with
  `?//` alternative patterns, `reduce`, `foreach`, `label $out` / `break $out`,
  `try`/`catch`, `if`/`elif`/`else`, lexical `def name(a; $b): ...;`, `module` / `import` /
  `include` (`.jq` code and `.json` data modules with search paths and metadata), `$ENV`,
  `$ARGS`, and `$__loc__`.

Try `bjq -nr 'builtins[]'` for the complete list of filters. The number after the slash
is the argument count: `any/2` takes a generator and a test. For example,
`bjq 'any(.items[]; .price < 10)' cart.json` stops at the first match.

## Streams and limits

The reader takes input in 64 KiB chunks (or reads regular files up to a 16 MiB `stat_fd` hint in one buffer when running an eligible direct plan without `--unbuffered`). Simple field selections, projections and some
folds can read bytes directly. Other filters build the current JSON value. `--slurp`,
sorting and a growing accumulator can keep much more than one record in memory.

- Ordinary JSON parsing checks the same 10,000 stack slots as jq 1.8.2 at each opening
  bracket or brace. An array uses one slot. An object with a pending field name uses
  two. A scalar fits inside 10,000 arrays or 5,000 objects. A further `[]` there is a
  parse error. The same check applies to `fromjson`.
- `--stream` and `--stream-errors` use an explicit stack of path components. Streamed
  paths and trees built by filters have a separate 65,536-level limit. Calls to user
  functions also respect the process stack budget.
- Writing an array index above 536,870,911 fails before padding the array. An index
  below this ceiling can still need substantial memory. A read beyond the end returns
  `null`.

## Exit status

`-e` reports the last result: 0 for a truthy value, 1 for `false` or `null`, and 4
when the filter produced nothing. Command-line and I/O errors return 2, compilation
errors 3, and parse errors 5. A runtime error can be followed by a successful result
on the next input. `halt` and `halt_error` set their own status.

An input that cannot be opened is reported on stderr. A failed write to stdout stops
evaluation. The default POSIX `SIGPIPE` can terminate the process; if the caller
ignores that signal, a broken pipe returns 2 with a diagnostic. Help output is best
effort.

## Differences from jq

- On POSIX, file operands and file options accept raw path bytes. Filters, variable
  names and `--arg` values must be valid UTF-8. jq can replace malformed argument
  bytes with U+FFFD. `-L` also accepts raw directory names in `bjq`.
- Global zero-width regex matches always return valid UTF-8 slices. For example, on
  `"éé"` jq 1.8.2 can report a backwards offset and a replacement character for
  `match("(?<=é)"; "g")`. `bjq` keeps offsets in order and preserves both letters
  when replacing such matches.
- The special math functions are implemented in Blood. Rounding and very large
  Bessel arguments can differ from the system math library. `cbrt` uses
  `std.f64.cbrt`, so exact cubes such as `27 | cbrt` return `3` rather than a
  system math library rounded value. `localtime` and `strflocaltime` read TZif
  data from `TZ` or `/etc/localtime`, falling back to UTC. `strptime` uses a
  portable POSIX C locale parser across platforms: `%V` accepts `1..=53`, `%Y`
  overrides an earlier `%C`, `%j` and `%U`/`%W` derive missing month and day
  (even when a weekday is also parsed) and normalize out-of-year rollovers into
  the adjacent year, `%s` interprets seconds in UTC, and embedded NUL bytes do
  not truncate the input or format.
- Some long options also accept an attached value, such as `--indent=2`. Use
  `--indent 2` in scripts shared with jq.
- `bjq` flushes earlier results before reporting a runtime error. If a pipe
  combines stdout and stderr, this can produce a different order from a
  block-buffered jq. Use `jq --unbuffered` for the same ordering.
- Destructuring patterns inside `path(...)` bind variables without adding keys to
  the tracked path, matching upstream `jqlang/jq#3602` (which fixes `jqlang/jq#3128`;
  in jq 1.8.2, destructuring inside `path(...)` can reject non-`null` inputs with
  `Invalid path expression`, e.g. `path(. as {("a","b"):$x} | .)`).
- When `HOME` is set to the empty string, `bjq` skips `~/.jq` and `~/` search entries
  instead of resolving them against the current directory.
- Version, help, build information and some diagnostics identify `bjq`. Diagnostic
  wording can differ from the installed jq build.

## Verification

From the repository root, build a local binary and pass the reference executable
explicitly. Check `--version` on both first, especially when a shell alias wraps jq.

```sh
blood check apps/bjq
blood lint apps/bjq
blood test apps/bjq
blood build bjq.main -o /tmp/bjq
/tmp/bjq --version
"$JQ" --version
tools/bconform/check --diff --tool /tmp/bjq --counterpart "$JQ" bjq
```

## Benchmark against jq

Run the interleaved benchmark against `jq` (and `jaq` if installed) with:

```sh
blood-dev bench-cli-suite --tool bjq --runs 6
```

## Layout

Run `blood map apps/bjq` for the module layout and `blood show <symbol>` for signatures.
