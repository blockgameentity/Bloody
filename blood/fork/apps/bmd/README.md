# bmd

Markdown renderer written in Blood over `pkg/md`. Reads a file or standard input and writes ANSI
for a terminal (default) or semantic HTML5.

## Build & run

```sh
blood build bmd.main -o bmd
bmd [OPTION]... [FILE]
```

Reads standard input when `FILE` is omitted or `-` (use `-- -` for a literal `-`).

## Options

| Flag | Description |
|---|---|
| `--commonmark` | CommonMark 0.31.2 (HTML unless `--ansi`) |
| `--gfm` | GitHub Flavored Markdown (HTML unless `--ansi`) |
| `--html` | Write semantic HTML5 |
| `--ansi` | Write ANSI for a terminal (default) |
| `--unsafe-html` | Trust raw HTML, and all URL schemes with `--commonmark` or `--gfm` |
| `--width N` | Wrap ANSI output at `N` columns (default `80`) |
| `-V`, `--version` | Print version |
