# bsed

A POSIX and GNU `sed` in pure Blood: one program joined from every `-e`/`-f` source, line
addresses and ranges, the hold space, branches and labels, and in-place editing through a temporary
target that is committed only on success. Ten whole-buffer fast plans run ahead of the
instruction VM (`0` `unsafe`, no C files).

`bsed` targets GNU `sed 4.9` output for the options, commands and addresses listed below, in the
C locale: regexes match bytes with ASCII classes and ASCII case folding, as `LC_ALL=C sed` does.
Other GNU options, including `--debug`, `--follow-symlinks`, `--sandbox` and `-b`/`--binary`,
are rejected as unrecognized.

## Install

`bsed` has no release archives yet. Build it from a checkout of this repository:

```sh
blood build bsed.main -o bsed
./bsed --version
```

## Run

```sh
bsed 's/foo/bar/' file.txt
bsed -n '/ERROR/,$p' app.log
bsed -e 's/a/b/' -e 's/c/d/' file.txt
bsed -i.bak -E 's/([a-z]+)@/\1 at /g' notes.txt
printf 'a\nb\n' | bsed -n '2p'
```

With no `-e` or `-f`, the first operand is the script. With no `FILE`, or when `FILE` is `-`,
standard input is read.

## Options

| Flag | Description |
|---|---|
| `-n`, `--quiet`, `--silent` | Suppress automatic printing of the pattern space |
| `-e SCRIPT`, `--expression=SCRIPT` | Add `SCRIPT` to the program (repeatable) |
| `-f FILE`, `--file=FILE` | Add the script read from `FILE` (repeatable) |
| `-E`, `-r`, `--regexp-extended` | Use extended regular expressions |
| `-i[SUFFIX]`, `--in-place[=SUFFIX]` | Edit files in place, backing up with `SUFFIX` |
| `-s`, `--separate` | Treat each `FILE` as a separate stream |
| `-z`, `--null-data` | Separate lines with NUL bytes |
| `-u`, `--unbuffered` | Flush output after every line |
| `-l N`, `--line-length=N` | Wrap the `l` command at `N` characters (default 70) |
| `--posix` | Disable GNU extensions (including `0,/RE/` addresses and `l <width>` arguments) |
| `--help` / `--version` | Help and version |

`POSIXLY_CORRECT` in the environment turns on `--posix` behaviour (alongside an explicit `--posix`)
and also stops option scanning after the first operand (including `""` and `-`; explicit `--posix`
alone does not).

## Commands

`s`, `y`, `a`, `i`, `c`, `r`, `R`, `w`, `W`, `b`, `t`, `T`, `:`, `l`, `q`, `Q`, `d`, `D`,
`p`, `P`, `n`, `N`, `h`, `H`, `g`, `G`, `x`, `=`, `F`, `z`, `{` … `}`, `#`, and `!` negation.

Addresses: `N`, `$`, `/RE/`, `\cREc`, `FIRST~STEP`, `ADDR1,ADDR2`, `ADDR,+N`, `ADDR,~N` and
`0,/RE/`; the GNU forms `FIRST~STEP`, `ADDR,+N`, `ADDR,~N`, and `0,/RE/` are rejected under
`--posix` / `POSIXLY_CORRECT`. Outside POSIX mode, address regexes also take GNU's capital `I`
(case fold) and `M` (multiline) flags (not parsed as regex flags under `--posix` / `POSIXLY_CORRECT`).

## How it runs

- **One program, every source.** `-e` expressions and `-f` files are joined in command-line order,
  each expression ending on its own line, so a `#n` on line 2 stays on line 2.
- **Fast plans first.** The parsed program is matched against ten whole-buffer shapes: chained
  global literal substitutions, one `y` transliteration, `/re/d` and `-n /re/p` line filters,
  line-number slices, one unaddressed global `s///g` (or one of three non-global plain-literal
  replacement shapes: non-empty `lit` in `s/lit/repl/` where `repl` may be empty, a bare
  non-multiline `^`/`$` anchor, or an anchored bracket-class trim deletion with an empty
  replacement), one regex-addressed
  `/re/s/.../` or `/re/!s/.../` substitution, a linear pipeline of two to sixteen single-line
  commands (unnegated `s///`, `y///`, or `/re/d` when not running under `-n`), `N;s/\n/repl/` pair
  joins, identity passthrough or duplication (`''`, `-n p`, `p`), and literal `/START/,/END/`
  line-range filters (non-empty, separator-free literal endpoints). Programs that do not match a
  fast plan run the instruction VM, so a fast plan is an optimisation and never a second behaviour.
- **In-place edits never truncate early.** Each file is written to a temporary target beside the
  input, synced to storage and closed, and renamed over the original only after the run succeeds,
  followed by syncing the parent directory; a failure before rename aborts the temporary and leaves
  the original untouched.

Exit status: `0` success (or an explicit `q N` / `Q N` status); `2` invalid command-line usage,
invalid script or regex, or an unreadable input file; `4` fatal I/O failure (`-f` script read,
mid-stream input read, output/`w` write or close, `-i` temp/sync/rename) or an undefined branch
label.
