# blood-sd

Find-and-replace CLI (`sd` ergonomics) over `std.bytes.find` SIMD search, `pkg/regex`, and atomic
temp-file rename (`std.sys.Fs.write`).

## Build & run

```sh
blood build blood_sd.main -o blood-sd
blood-sd [OPTION]... FIND REPLACE [FILE]...
```

With no `FILE`, or for `-` before `--`, standard input is read (use `-- -` for a literal `-`).

## Options

| Flag | Description |
|---|---|
| `-F`, `--fixed-strings` | Treat `FIND` and `REPLACE` as literal strings (no escape or `$` expansion) |
| `-p`, `--preview` | Print a unified diff preview to stdout without modifying files |
| `-n`, `--max-replacements N` | Cap replacements per file (`0` = unlimited) |
| `-f`, `--flags FLAGS` | Regex flags: `c`, `e`, `i`, `m` (default), `s`, `w` |
| `--stdin` | Read from standard input and write to standard output |
| `--json` | Print JSON summary (`files_scanned`, `files_changed`, `replacements`, optional `preview`) |
| `--completions SHELL` | Print shell completion script (`bash`, `zsh`, or `fish`) |
| `-h`, `--help` / `-V`, `--version` | Show help or version |

In regex mode, `\n`, `\r`, `\t`, and `\\` produce a newline, carriage return, tab, and backslash.
Use `\\n` for a literal backslash followed by `n`. The other escapes are `\b` (backspace),
`\f` (form feed), `\'`, `\"`, `\xHH` (hex), `\uHHHH` (Unicode), and two octal digits
(three if the first is 0–3 and a third octal digit follows). Numeric escapes emit Unicode scalars
encoded as UTF-8. As in `sd` 1.0, an invalid escape leaves all backslashes in
the replacement unchanged.

Dollar expansion runs after escape handling: `$$` emits a literal `$`, `$0`/`${0}` expands the
full match, and `$1`/`${1}` and `$name`/`${name}` expand numbered and named capture groups.
Capture errors report byte offsets in the replacement after escape handling.

## Exit codes

- `0`: success (including `EPIPE`)
- `2`: usage, regex, capture, or I/O error
