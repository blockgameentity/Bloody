# bfzf

A non-interactive stdin-to-stdout fuzzy filter over `pkg/fuzzy`. Reads candidate lines, keeps the
ones every query term matches, and prints them best first (score descending, shorter line, then
input order).

## Build & run

```sh
blood build bfzf.main -o bfzf
bfzf [OPTION]... [QUERY] [FILE]
```

## Options

| Flag | Description |
|---|---|
| `-f Q`, `--query Q`, `--filter Q` | Query string (default: first positional argument) |
| `--limit N` | Print at most `N` matches |
| `-j N`, `--threads N` | Maximum scoring workers for large inputs |
| `-i`, `--ignore-case` | Case-insensitive matching |
| `--case-sensitive` | Case-sensitive matching (also `+i`) |
| `--exact` | Treat plain terms as substrings rather than fuzzy (`'` flips one back) |
| `--no-sort` | Preserve input order instead of sorting best first |
| `--score` | Prefix each output line with its score and a tab |
| `--highlight`, `--color WHEN` | Highlight matched bytes (`always` or `never`, default `never`) |
| `--read0`, `--print0` | NUL-separated input and/or output |
| `--completions <SHELL>` | Print shell completion script (`bash`, `zsh`, or `fish`) |

## Exit codes

- `0`: at least one candidate matched
- `1`: no candidate matched
- `2`: usage, input, or file error
