# bbat

A `cat` clone with wings, written in Blood: syntax highlighting for 24 languages, git change marks in
the gutter, line ranges and a pager, behind `bat 0.26.1`'s command line (`0` `unsafe`,
no C files; declares `setenv` and `unsetenv` via FFI in `package.blood` for tests).

## Install

`bbat` has no release archives yet. Build it from a checkout of this repository:

```sh
blood build bbat.main -o bbat
./bbat --version
```

## Run

```sh
bbat main.blood             # highlight one file
bbat -n -r 40:80 big.log    # lines 40 through 80, numbered
bbat -d --diff-context 3 src/main.blood  # only the lines git changed, with three lines of context
git diff | bbat -l diff     # highlight a diff from standard input
bbat --list-languages
```

With no `FILE`, standard input is read. `-` is standard input until `--`, so `-- -` reads a
literal file named `-`.

## Options

| Flag | Description |
|---|---|
| `-n`, `--number` | Line numbers only, no other decoration |
| `-p`, `--plain` | Plain style; twice also disables paging |
| `--style LIST` | `auto`, `default`, `full`, `plain`, `numbers`, `changes`, `grid`, `header`, `header-filename`, `header-filesize`, `rule`, `snip`; `+name` adds one, `-name` removes one |
| `-A`, `--show-all` | Show non-printable characters |
| `--nonprintable-notation MODE` | `unicode` (default) or `caret` |
| `--color WHEN`, `--decorations WHEN`, `--strip-ansi WHEN` | `auto` (default), `always` or `never` |
| `--tabs N` | Tab width (default 0: pass through, 4 with `-A`) |
| `--wrap MODE` / `-S` | `auto` (default), `character` or `never`; `-S` is `--wrap=never` |
| `--terminal-width N` | Output width; `+N` or `-N` is relative to the terminal |
| `--file-name NAME` | Name shown in the header (repeatable) |
| `-l`, `--language LANG` | Force a grammar |
| `--theme NAME`, `--list-themes` | Colour theme, or the list of themes |
| `-H`, `--highlight-line SPEC` | `N`, `N:M` or `N:+K` lines to highlight (repeatable) |
| `-r`, `--line-range SPEC` | `N`, `N:M`, `:M`, `N:` or `N:+K` lines to print (repeatable) |
| `--paging WHEN`, `--pager CMD` | Paging policy and the pager command |
| `-d`, `--diff` | Only show the lines git changed |
| `--diff-context N` | Lines of context around each change (default 2) |
| `-s`, `--squeeze-blank` | Collapse repeated empty lines |
| `--squeeze-limit N` | Empty lines kept in a squeezed run (default 1) |
| `-L`, `--list-languages` | List known languages and exit |
| `-h`, `--help` / `-V`, `--version` | Help and version |

With `--strip-ansi=auto`, a raw pipe copies the input before language detection. When a range,
decoration or other option requires rendering, non-plain-text grammars strip ANSI sequences
even with `--color=never`. Use `--strip-ansi=always` to strip them in a pipe too.

The environment supplies defaults when a flag is absent: `BAT_THEME`, `BAT_STYLE`,
`BAT_TABS` and `BAT_LANGUAGE` for the theme, style, tab width and language, `BAT_PAGER` then
`PAGER` for the pager, and `NO_COLOR`, `CLICOLOR` and `CLICOLOR_FORCE` for colour.

## Highlighting

The grammars cover C, C++, Rust, Zig, Go, Java, Blood, JavaScript, TypeScript, Python, shell, SQL,
JSON, YAML, TOML, INI, Markdown, HTML, XML, CSS, Dockerfile, Makefile, diff and plain text, chosen
by file name, extension, shebang or `-l`. Each language family has one hand-written lexer over the
same byte tables, so a line is classified by table lookup and a short stack walk, never by a regex
engine on the highlighting path.

## Changes and ranges

`-d` / `--diff` reads `git diff` for each file input (not stdin, and skipped for non-UTF-8 paths)
and narrows the output to changed regions plus `--diff-context` lines (default `2`), marking
added, modified and removed lines in the gutter when decorations and the `changes` style component
are active (hidden by `--decorations=never`, non-TTY stdout under `auto`, or a style via
`--style`/`-n`/`-p`/`BAT_STYLE` that omits `changes`).
`-r` and `-H` take `N`, `N:M`, `:M`, `N:` and `N:+K` specs, repeatably.

Exit codes: `0` a file was printed, `1` an input could not be read or a fault, `2` a bad command line.
