# bgrep

bgrep searches files for lines that match a pattern. It walks directories, skips files your
`.gitignore` excludes, and uses ripgrep's (`rg`) flags and output, including `--json`, so it
can stand in for `rg` on the command line and in tools that call it. It is written in Blood.

```sh
bgrep TODO                     # search the current directory
bgrep 'fn [a-z_]+\(' src       # patterns are regular expressions
bgrep -F 'main()' src          # search for a literal string
bgrep -i -w error logs/        # ignore case, match whole words
bgrep -l TODO                  # list the files that match
```

In a terminal, bgrep groups matches under each file name and shows line numbers. When the
output goes to a pipe or a file, it prints each matching line once, after its path:

```text
$ bgrep TODO | cat
src/app.py:    return 1  # TODO
src/main.rs:    // TODO: parse args
notes.md:TODO later
```

## Install

- Homebrew: `brew install anomalyco/tap/bgrep`
- Arch Linux: `yay -S bgrep-bin`
- An archive from [Anomaly Releases](https://anoma.ly/release/bgrep/cli/stable.json)

Builds exist for `linux-x64`, `linux-x64-baseline`, `linux-arm64`, `macos-arm64` and
`windows-x64`. The `linux-x64` build needs a CPU with AVX2 (x86-64-v3). Use
`linux-x64-baseline` on older x86-64 machines.

## It takes rg's flags, not grep's

bgrep reads its command line the way `rg` does. Some letters mean something else in GNU
`grep`, and calling bgrep through a `grep` symlink or alias changes nothing:

| grep spelling | what bgrep does with it | write instead |
|---|---|---|
| `grep -E '^al' f` | `-E` is `--encoding`, so this fails with `bgrep: error parsing flag -E: unknown encoding '^al'` and exits 2 | `bgrep '^al' f` (patterns are already regular expressions) |
| `grep -rlE PAT DIR` | `-r` is `--replace` and takes `lE` as its replacement, so matching lines print with `lE` in place of each match | `bgrep -l PAT DIR` (directories are always searched recursively) |
| `grep -G PAT f` | `-G` is `--glob-not` (as in ripgrep 16), so `PAT` becomes a glob of files to skip | `bgrep PAT f` |

## Common tasks

**Choose which files to search.** bgrep skips hidden files, binary files and anything your
ignore files exclude. These flags change that:

```sh
bgrep -t rust -T lock unsafe           # only Rust files, never lock files
bgrep -g '*.md' -g '!docs/**' install  # include and exclude by glob
bgrep --hidden TODO                    # include hidden files
bgrep -uu TODO                         # skip ignore rules and include hidden files
bgrep --files -t py                    # list the files that would be searched
bgrep --type-list                      # show every file type name
```

**Show more or less around each match.**

```sh
bgrep -C 2 -m 3 pattern src/      # 2 lines of context, at most 3 matching lines per file
bgrep -o 'h\w+' src/main.rs       # print only the matching text
bgrep -c TODO                     # count matching lines per file
bgrep --vimgrep foo src           # path:line:column:text, one row per match
```

**Rewrite matches in the output.** `-r` changes what is printed. It never edits files.

```sh
bgrep -r '[$1]' 'f(oo)' src/      # "let foo" prints as "let [oo]"
```

**Match across lines, or use lookaround.** `-U` lets a match span lines. `-P` switches to
PCRE2 syntax, which adds lookbehind, backreferences and similar features.

```sh
bgrep -U 'struct \w+ \{\n\s+id' src
bgrep -P '(?<=helper_)\w+' src
```

**Search compressed files.** `bgrep -z TODO logs` reads `.gz` and `.zst` files itself. For
bzip2, xz, lz4 and `.Z` files it runs the system `bzip2`, `xz`, `lz4` or `uncompress`
command, and reports an error if that command is missing.

**Feed another program.** `--json` prints one JSON object per line, with `begin`, `match`,
`context`, `end` and `summary` records in ripgrep's format. Text that is not valid UTF-8
appears as base64 under `bytes`.

```sh
bgrep --json foo src/main.rs
```

**Set default flags.** Point `BGREP_CONFIG_PATH` (or, if that is unset or empty,
`RIPGREP_CONFIG_PATH`) at a file with one argument per line. Blank lines and lines starting
with `#` are skipped. These arguments go before the command line, so a flag you type still
wins. `--no-config` skips the file. If the file can't be read, bgrep prints a warning and
carries on.

```text
# ~/.config/bgrep
--smart-case
--glob=!.git/**
```

**Speed up repeated searches of one directory.** On Linux and macOS, `bgrep --cache TODO src` keeps a small index
so later unsorted searches can skip files that can't match. Set `BGREP_CACHE=1` to turn it on for a
shell, use `--no-cache` to skip it for one run, or set `BGREP_NO_CACHE=1` to turn it off even
when `--cache` is given. Without these, bgrep reads and writes no cache. The index lives in
`$BGREP_CACHE_DIR` if that is an absolute path, otherwise `$XDG_CACHE_HOME/bgrep` or
`~/.cache/bgrep`. It holds file names, file metadata and hashed summaries of file contents.
You can delete it at any time. bgrep checks each file's identity, size and timestamps before
skipping it, and falls back to a normal scan when the index is missing, damaged or can't help.

## Limits

- Some `rg` flags are not implemented and exit 2 as unrecognized. They include `--pre`,
  `--pre-glob`, `--generate`, `--debug`, `--trace`, `--max-bytes` and `--no-binary`.
- `-E` accepts only the encodings in the [search flags](#search-flags) table and their common
  aliases. Others, such as `Shift_JIS`, `EUC-JP`, `GBK` or `Big5`, exit 2.
- The default regex engine rejects lookbehind, backreferences, positive lookahead, negative
  lookahead longer than one symbol and `\Z`. Use `-P` for those.
- Neither engine accepts `(*SKIP)` and `(*PRUNE)` verbs, `(?1)` subroutines, `\g<…>`
  subroutine calls, `\y` or `\Y`. These exit 2.
- On Windows, `-z` can't run `bzip2`, `xz`, `lz4` or `uncompress` for files found by walking a
  directory, and reports `this compressed input needs a file path`. Name the file or pipe it in.
- With `-U` or `--null-data`, `-z` stops with `decompressed output exceeds the size cap` once a
  file decompresses to more than 128 MiB. On Windows, bzip2, xz, lz4 and `.Z` files always have
  this limit.
- With no path, bgrep reads stdin when stdin is a pipe, a regular file or a socket. Otherwise it
  searches `.`, so `bgrep pat </dev/null` searches the current directory.
- Error messages use bgrep's own wording and a `bgrep:` prefix. `--json` output contains
  timings, so it differs from run to run.
- A NUL byte after the first 64 KiB of a file does not always produce the same output as `rg`.
  See [known deviations](#known-deviations).
- The search cache is not used on Windows.

## Reference

### Output defaults

| Setting | Output is a terminal | Output is a pipe or file |
|---|---|---|
| Line numbers | on, except when searching only stdin | off unless `-n`, `--column`, `--vimgrep`, `--json` or `-p` |
| File name headings | on when file names are shown | off unless `--heading` |
| Colour | on if `NO_COLOR` is unset, `CLICOLOR` is not `0`, and `TERM` is set and not `dumb` (an unset `TERM` is fine on Windows) | off unless `--color=always` or `--color=ansi`, even with `CLICOLOR_FORCE` |
| Flushing | after each chunk of output | when the output buffer fills |

`--column` turns on line numbers unless `-N` is given. When you search a single named file or
stdin, the file name is left off unless you pass `-H`, so `-c` prints `N` instead of
`path:N`.

### Search flags

| Flag | Meaning |
|---|---|
| `-e`, `--regexp PATTERN` | Pattern to search for (repeatable) |
| `-f`, `--file FILE` | Read patterns from FILE, one per line |
| `-F`, `--fixed-strings` | Treat patterns as literal strings |
| `-U`, `--multiline`, `--no-multiline` | Let matches span lines, or don't |
| `--multiline-dotall`, `--no-multiline-dotall` | Let `.` match newlines under `-U`, or don't |
| `-P`, `--pcre2`, `--no-pcre2` | Use PCRE2 syntax (lookaround, backreferences), or don't |
| `--auto-hybrid-regex` | Use PCRE2 only when the pattern needs it |
| `--engine ENGINE` | `default`, `pcre2` or `auto` |
| `--no-unicode`, `--no-pcre2-unicode` | ASCII `\w`, `\d`, `\s`, `\b` and case folding |
| `--unicode`, `--pcre2-unicode` | Unicode `\w`, `\d`, `\s`, `\b` and case folding (default) |
| `-i`, `--ignore-case` | Case-insensitive (Unicode simple case folding) |
| `-s`, `--case-sensitive` | Case-sensitive (default) |
| `-S`, `--smart-case` | Case-insensitive unless the pattern has an uppercase letter |
| `-v`, `--invert-match` | Select lines that don't match |
| `-w`, `--word-regexp` | Whole words only (Unicode word boundaries) |
| `-x`, `--line-regexp` | Whole lines only |
| `-a`, `--text` | Search binary files as text |
| `--binary` | Search binary files, but print a notice instead of raw bytes |
| `-z`, `--search-zip`, `--no-search-zip` | Search compressed files, or don't |
| `-E`, `--encoding ENC` | `auto` (default), `none`, `utf-8`, `utf-16`, `utf-16le`, `utf-16be`, `latin1`, `iso-8859-1`, `windows-1252`, `cp1252` |
| `--no-encoding` | Reset the encoding to `auto` |
| `--crlf`, `--no-crlf` | Treat `\r\n` as the line ending for `$` and in output |
| `--null-data` | Use NUL as the line ending |
| `-m`, `--max-count NUM` | At most NUM matching lines per file |
| `-j`, `--threads NUM` | Worker threads (`0` = automatic) |
| `--sort MODE`, `--sortr MODE` | Sort ascending or descending by `none` (default), `path`, `modified`, `accessed` or `created` |
| `--sort-files`, `--no-sort-files` | Same as `--sort path`, `--sort none` |
| `--cache`, `--no-cache` | Turn the search cache on or off |
| `--mmap`, `--no-mmap` | Handle a NUL byte past the first 64 KiB as `rg` does with or without memory mapping; no effect on macOS (see [known deviations](#known-deviations)) |
| `--no-config` | Don't read a config file |

With `-E auto`, bgrep strips a UTF-8 byte-order mark, and converts a file that starts with a
UTF-16 byte-order mark to UTF-8 before matching. A UTF-16 file without one needs `-E utf-16le`
or `-E utf-16be`. `-E none` turns all of this off. On Linux, `--sort created` sorts by change
time (`ctime`).

### Filter flags

| Flag | Meaning |
|---|---|
| `-g`, `--glob GLOB` | Include paths matching GLOB; `!GLOB` excludes (repeatable) |
| `-G`, `--glob-not GLOB` | Exclude paths matching GLOB, same as `-g '!GLOB'`; `-G '!GLOB'` includes (repeatable) |
| `--iglob GLOB` | Case-insensitive `--glob` (repeatable) |
| `--glob-case-insensitive`, `--no-glob-case-insensitive` | Make every glob case-insensitive, or restore the default |
| `-t`, `--type TYPE` | Only search files of TYPE (repeatable) |
| `-T`, `--type-not TYPE` | Skip files of TYPE (repeatable); the later of `-t` and `-T` wins |
| `--type-add NAME:GLOB` | Add a glob to a file type |
| `--type-clear TYPE` | Remove every glob from a file type |
| `--type-list` | Print the file types and exit 0 |
| `-.`, `--hidden`, `--no-hidden` | Search hidden files and directories, or don't |
| `-d`, `--max-depth NUM`, `--maxdepth NUM` | Limit directory depth |
| `-L`, `--follow`, `--no-follow` | Follow symbolic links, with loop detection |
| `--max-filesize SIZE` | Skip walked files larger than SIZE (`K`, `M` or `G` suffix, 1024-based) |
| `--one-file-system` | Stay on the starting directory's file system |
| `--no-ignore` | Don't read `.gitignore`, `.ignore`, `.rgignore`, `.git/info/exclude` or the global gitignore (`--ignore-file` still applies) |
| `--no-ignore-vcs` | Don't read `.gitignore`, `.git/info/exclude` or the global gitignore (`.ignore` and `.rgignore` still apply) |
| `--no-ignore-parent` | Don't read ignore files in parent directories |
| `--no-ignore-dot` | Don't read `.ignore` or `.rgignore` files |
| `--no-ignore-exclude` | Don't read `.git/info/exclude` |
| `--no-ignore-global` | Don't read the global gitignore |
| `--no-ignore-files` | Don't read any `--ignore-file` |
| `--ignore-file PATH` | Read more gitignore-style rules from PATH (repeatable) |
| `--ignore-file-case-insensitive` | Match ignore-file globs case-insensitively |
| `--require-git`, `--no-require-git` | Only use `.gitignore` inside a git repository (default), or use it everywhere |
| `-u`, `--unrestricted` | `-u` = `--no-ignore`, `-uu` adds `--hidden`, `-uuu` adds `--binary` |

A file with a NUL byte in its first 64 KiB is treated as binary. While walking a directory,
bgrep searches at most the lines before that NUL, and may skip the file. If you name the file on
the command line, a match prints a `binary file matches` notice instead of the line. `-a`
turns this check off.

### Output flags

| Flag | Meaning |
|---|---|
| `-c`, `--count` | Count matching lines per file |
| `--count-matches` | Count matches per file |
| `--include-zero`, `--no-include-zero` | Also print files with a count of 0, or don't |
| `-l`, `--files-with-matches` | Print paths with at least one match |
| `--files-without-match` | Print paths with no match |
| `--files` | Print each file that would be searched |
| `--json` | Print ripgrep-style JSON Lines |
| `--vimgrep` | Print `path:line:column:text` once per match |
| `--stats` | Print search statistics at the end |
| `--passthru` | Print matching and non-matching lines |
| `-o`, `--only-matching` | Print each match on its own line |
| `-r`, `--replace TEXT` | Print matches replaced by TEXT; `$0`, `${0}`, `$1`, `$name`, `${name}` insert groups, `$$` is a literal `$` |
| `-q`, `--quiet` | Suppress match and path output; exit 0 on the first match (with `--stats` or `--json`, scans every file and prints the trailing summary unless skipped early by `-m 0` or zero total patterns from `-f` without `-v`; `--files --stats` still scans and prints no summary) |
| `-p`, `--pretty` | Same as `--color always --heading --line-number` |
| `--heading`, `--no-heading` | File name above its matches, or on every line |
| `-H`, `--with-filename` | Print the file name on each line |
| `-I`, `--no-filename` | Don't print file names |
| `-n`, `--line-number` / `-N`, `--no-line-number` | Show or hide 1-based line numbers |
| `--column`, `--no-column` | Show or hide 1-based column numbers |
| `-b`, `--byte-offset`, `--no-byte-offset` | Show the 0-based byte offset of each line or match |
| `-0`, `--null` | Follow file paths with a NUL byte |
| `--path-separator SEP` | Print SEP instead of the path separator in printed paths (one ASCII character; `''` restores the default; `--json` paths are unchanged) |
| `-M`, `--max-columns NUM` | Omit lines longer than NUM bytes (`0` turns this off) |
| `--max-columns-preview`, `--no-max-columns-preview` | Print a preview of lines longer than `--max-columns`, or don't |
| `-A`, `--after-context NUM` | NUM lines after each match |
| `-B`, `--before-context NUM` | NUM lines before each match |
| `-C`, `--context NUM` | NUM lines before and after each match |
| `--trim` | Strip leading ASCII whitespace from printed lines |
| `--context-separator SEP`, `--no-context-separator` | Set or drop the line between context groups |
| `--field-match-separator SEP` | Separator between the path, line number and text on match lines |
| `--field-context-separator SEP` | The same separator on context lines |
| `--color WHEN` | `never`, `always`, `auto` or `ansi` |
| `--colors SPEC` | Set colours for `path`, `line`, `column`, `match` and `highlight` (the rest of a matching line), in ripgrep's format (repeatable) |
| `--hyperlink-format FMT` | `none`, or `default`, `file`, `grep+`, `kitty`, `vscode`, `vscode-insiders` or `file://…`. When colour is on, every value except `none` makes each path a clickable `file://` link in terminals that support links |
| `--line-buffered`, `--block-buffered` | Flush after each chunk of output, or only when the output buffer fills |
| `--no-messages` | Hide file error messages |
| `-h`, `--help` | Print help and exit 0 |
| `-V`, `--version` | Print the version and exit 0 |

### Regex syntax

| Engine | Syntax |
|---|---|
| Default | Unicode 16.0 classes such as `\pL` and `\p{Script=…}` (170 scripts), `\A`, `\z`, `\b`, `\B`, `\b{start}`, `\b{end}`, lazy quantifiers `*?`, `+?`, `??`, inline flags `(?i)`, `(?-u)`, `(?m)`, `(?U)`, numbered and named groups for `-r` |
| `-P` adds | Lookaround, backreferences, possessive quantifiers, `\K`, `(?>…)`, `(?\|…)` branch reset |
| Neither | `(*SKIP)` and `(*PRUNE)` verbs, `(?1)` subroutines, `\g<…>` subroutine calls, `\y`, `\Y` |

Under `-P`, a bare script name such as `\p{Greek}` uses Unicode `Script_Extensions`, as
PCRE2 does. `\p{Script=Greek}` keeps the plain `Script` set. Patterns with unsupported
syntax, or patterns too large for the regex budget, exit 2 and point at the problem.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | At least one match and no error. With `-q`, any match gives `0`, even after an error. |
| `1` | No match and no error |
| `2` | An error, even if something matched: a usage, regex or I/O error, an unknown flag (`bgrep: unrecognized flag '<flag>'`) or file type (`bgrep: unrecognized file type: <type>`), or no files searched because filters excluded every file under `.` |

On Linux and macOS, bgrep stops quietly on `SIGPIPE` when the reader closes the pipe. If
`SIGPIPE` is ignored, it reports the write error and exits 2.

### Known deviations

- When a named file's first NUL byte comes after its first 64 KiB, bgrep copies `rg`'s output.
  That output depends on whether `rg` would memory-map the file, which means reading it as one
  block instead of 64 KiB pieces. Outside macOS, `rg` maps a file when it is given at most ten
  paths and all are regular files, or when you pass `--mmap`. `rg` never maps on macOS. In a
  mapped file, output stops at the first printed line that holds a NUL. In a file read in
  pieces, output stops at the piece that holds the NUL.
- Output after such a NUL can still differ from `rg`, for example in UTF-16 or `-E` decoded
  files, and with `-A`, `-B`, `-C`, `--passthru`, `--json` or `-U`.
- `.gitignore` lines that are not UTF-8 are matched byte by byte. File names that are not UTF-8
  print unchanged in normal, `--heading` and `-U` output, and as base64 `bytes` in `--json`.

## More

- [Changelog](CHANGELOG.md)
- [ripgrep's guide](https://github.com/BurntSushi/ripgrep/blob/master/GUIDE.md) explains the flags bgrep shares with `rg`.
