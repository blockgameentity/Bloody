# blood-loc

Code line counter written in Blood (in the style of `tokei`/`scc`) built over `pkg/walk` with `allow_ffi: true` (which declares Darwin's optional `getattrlistbulk` metadata path), with quiet
`EPIPE` exit `0`.

## Build & run

```sh
blood build blood_loc.main -o blood-loc
blood-loc [OPTION]... [PATH]...
```

Counts the current directory (`.`) when no `PATH` is given.

## Options

| Flag | Description |
|---|---|
| `-j N`, `--threads N` | Worker count (`0` = auto, `1` = serial, max `32`) |
| `-H`, `--hidden` | Include hidden files and directories |
| `--no-ignore` | Do not read `.gitignore`, `.ignore`, `.rgignore`, or global ignore files |
| `-e GLOB`, `--exclude GLOB` | Skip entries matching `GLOB` (repeatable) |
| `-t LANG`, `--type LANG` | Count only matching languages or extensions (repeatable, comma-separated) |
| `--sort KEY` | Sort by `files`, `lines`, `code` (default), `comments`, `blanks`, `bytes`, or `name` |
| `--files` | Show per-file breakdown under each language |
| `--json` | Emit compact deterministic JSON |
| `--compact` | Tight table without divider rules |
