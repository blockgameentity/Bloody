# Apps

Command-line tools and workspace utilities written in Blood.

Build any app from the repository root with `blood build <entry> -o <name>` (see each app's
`package.blood` for its entry point, or its `README.md` for usage).

| App | What it is |
|---|---|
| [`bawk2`](bawk2/) | POSIX awk interpreter with typed register bytecode and `pkg/regex` ERE matching |
| [`bbat`](bbat/) | Syntax-highlighting `cat` clone with git change marks |
| [`bbench`](bbench/) | CLI and systems benchmarking tool |
| [`bcsv`](bcsv/) | RFC 4180 CSV/TSV counter, filter, selector, stats, and converter |
| [`bdev`](bdev/) | Repository developer utility (self-hosting verification and checks) |
| [`bdiff`](bdiff/) | Diff and unified-patch tool (normal, unified, context, side-by-side, `--apply`) |
| [`bdu`](bdu/) | Interactive and scriptable disk usage analyzer |
| [`bfd`](bfd/) | File finder with `fd`-compatible CLI |
| [`bfzf`](bfzf/) | Non-interactive stdin-to-stdout fuzzy filter |
| [`bgrep`](bgrep/) | Recursive line-oriented searcher with `ripgrep`-compatible output |
| [`bhash`](bhash/) | Streaming BLAKE3 and SHA-256 checksum printer and verifier |
| [`bjq`](bjq/) | `jq`-style JSON filter processor |
| [`blood-loc`](blood-loc/) | Code line counter with language breakdown and JSON output |
| [`blood-sd`](blood-sd/) | Find-and-replace CLI over stdin or files (atomic in-place rename) |
| [`blood-tools`](blood-tools/) | Adoption switcher for the Blood CLI suite |
| [`bmd`](bmd/) | Markdown renderer for terminal ANSI or semantic HTML5 |
| [`bpm`](bpm/) | Process list viewer |
| [`bproto`](bproto/) | Protobuf v3 schema binding generator (`.pb.blood`) |
| [`bsed`](bsed/) | POSIX and GNU `sed` stream editor |
| [`bsort`](bsort/) | C-locale text and binary record sorter |
| [`bsqlite`](bsqlite/) | SQL script runner for SQLite `.db` files (with `-wal`) |
| [`bterm`](bterm/) | Standalone interactive terminal application built on `pkg/ui/terminal` |
| [`btoml`](btoml/) | Comment-preserving TOML 1.1/1.0 query, edit, and formatter |
| [`bwc`](bwc/) | Streaming `wc` (lines, words, bytes, UTF-8 chars, max line length) |
