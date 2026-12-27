# bdiff

A diff and unified-patch tool written in Blood over `pkg/diff`. Outputs normal diffs by default;
`-u` writes a unified patch, and `--apply` applies a unified patch to a base file.

## Build & run

```sh
blood build bdiff.main -o bdiff
bdiff [OPTION]... FILE1 FILE2
bdiff --apply [OPTION]... PATCH BASE
```

Use `-` for standard input. Run `bdiff --help` for the full flag list.

## Common options

| Flag | Description |
|---|---|
| `-u`, `-U N`, `--unified[=N]` | Unified diff (default 3 lines of context) |
| `-c`, `-C N`, `--context[=N]` | Context diff (default 3 lines of context) |
| `-e`, `-f`, `-n` | Ed, forward ed, or RCS diff output |
| `-y`, `-W N` | Side-by-side output (default 130 columns) |
| `-q`, `-s` | Report only whether files differ (`-q`) or are identical (`-s`) |
| `-r`, `-N` | Recurse into directories (`-r`); treat missing files as empty (`-N`) |
| `-i`, `-w`, `-b`, `-Z`, `-B` | Ignore case, whitespace, or blank-line changes |
| `--stat` | Count visible additions, deletions, and unchanged lines |
| `--color[=WHEN]` | Colorized output (`auto` when given bare) |
| `--apply`, `--check`, `-o FILE` | Apply a unified patch, verify it fits, or write output to `FILE` |

## Exit codes

- `0`: inputs are identical (or patch applied/checked cleanly)
- `1`: differences found (or patch did not apply under `--check`)
- `2`: usage or I/O error
