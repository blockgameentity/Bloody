# bfd

`bfd` is a fast, `fd`-compatible file finder written in Blood.

## Build

```sh
blood build bfd.main -o bfd
```

## Usage

```sh
bfd                       # every path under .
bfd 'fn main' compiler    # literal pattern, one root
bfd -e blood -t f         # files with a .blood extension
bfd -p 'std/sys/' -d 3    # path pattern, three levels down
bfd -H -I -t f | sort     # hidden files, no ignore files
bfd -S +1m -t f           # files of at least 1 MB
bfd --changed-within 2h -e rs
bfd -e rs -x rustfmt {}   # run a command per result
bfd -e rs -X rustfmt {}   # run one command for all results
```

## Flags

- `[PATTERN] [PATH...]`: smart case (insensitive unless the pattern has uppercase ASCII); default pattern matches all, default path `.`.
- `-e, --extension EXT` (repeatable), `-t, --type TYPE` (`f`, `d`, `l`, `x`, `e`, `s`, `p`, `b`, `c`, repeatable), `-d, --max-depth N`, `--min-depth N`, `--exact-depth N`.
- `-H, --hidden`, `-I, --no-ignore`, `--no-ignore-vcs` / `--ignore-vcs`, `--no-ignore-parent` / `--ignore-parent`, `--no-require-git` / `--require-git`, `--ignore-file FILE` (repeatable), `--ignore-contain NAME` (repeatable), `-u, --unrestricted`.
- `-E, --exclude GLOB`, `--and PATTERN` (repeatable), `-C, --base-directory DIR`, `--search-path DIR`, `--tracked`, `--show-errors`.
- `-S, --size SPEC` (`[+|-]N[b|k|m|g|t|ki|mi|gi|ti]`, repeatable), `--changed-within WHEN` (aliases `--change-newer-than`, `--newer`, `--changed-after`), `--changed-before WHEN` (aliases `--change-older-than`, `--older`).
- `-o, --owner USER:GROUP` (POSIX only; leading `!` excludes).
- `-x, --exec CMD...`, `-X, --exec-batch CMD...`, `--batch-size N`, `-l, --list-details`, `-1`, `--max-results N`, `-j, --threads N`, `--prune`, `--one-file-system`, `-L, --follow` / `--no-follow`.
- `-F, --fixed-strings` (alias `--literal`), `-g, --glob`, `--exact`, `--regex`, `-p, --full-path`, `-i, --ignore-case` / `-s, --case-sensitive`.
- `-0, --print0`, `-a, --absolute-path` / `--relative-path`, `--path-separator SEP`, `--format TEMPLATE` (placeholders `{}`, `{/}`, `{//}`, `{.}`, `{/.}`), `--strip-cwd-prefix[=auto|always|never]`, `-c, --color never|always|auto`, `--hyperlink[=auto|always|never]`.
- `-q, --quiet`, `--has-results`, `-h, --help`, `-V, --version`.

## Traversal and performance

Traversal runs on `pkg/walk` with work-stealing workers (auto: `min(cpus, 32)`, `min(cpus, 8)` on macOS; `-j 1` is serial depth-first). Each directory is listed once, taking entry kinds from the kernel when `d_type` is populated and `-L` is off; ignore files come from that same listing. Results stream into 64 KiB per-worker buffers, taking one writer lock only on flush. A literal pattern stays a SWAR substring pass and `-g` uses a linear glob matcher; only regex patterns reach `pkg/regex`. Cheap filters run before metadata probes (`-S`, `-o`, `-t x`, `-t e`, `--changed-*`). `--tracked` reads `.git/index` via [pkg/git](../../pkg/git) (`git.index`) instead of walking the tree.

## Caps and FFI

`package.blood` declares dependencies on `regex`, `walk` with `allow_ffi: true`, and `git`. FFI symbols are `mkfifo` and `mknod`, declared for tests that create special-file kinds only. No C sources are compiled and the app uses no `unsafe`.

## Differences and limits

- `--color` highlights the matched span; `fd` colours the path via `LS_COLORS`.
- `--format` prints the template only.
- Matching is byte-oriented; `-i` folds full Unicode case for literal patterns, ASCII-only for `-g` and regex.
- `-x`/`-X` run after the walk, capture child output byte-for-byte, and forward results in order; refusal pairs match `fd` (`-q`, `--max-results`, `-1`).
- Paths deeper than `walk.MAX_DEPTH` (4096) are not listed.
- Exit codes: `0` after a search that ran; `1` for `-q`/`--has-results` with no match, a leaf-only pattern containing `/`, no searchable root, `--tracked` outside a repository, or a failed `-x`/`-X` child; `2` on a bad command line.

Conformance check: `tools/bconform/check --suite all bfd`.
