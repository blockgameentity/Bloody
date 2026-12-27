# btoml

Read, query, edit (comment-preserving), and canonically format TOML 1.1 (or strict TOML 1.0 with
`--toml 1.0`) from files or stdin. Build with `blood build btoml.main -o btoml`.

```sh
# Validate & query
btoml --check Cargo.toml pyproject.toml
btoml --get package.name Cargo.toml
btoml --get 'bin[-1].name' Cargo.toml
printf 'deps."example.org" = [1, 2]\n' | btoml --get 'deps."example.org"[1]'
# 2

# Comment-preserving surgical edits (repeatable in a single pass, atomic -i)
btoml --set 'package.version="0.2.0"' --del package.publish -i Cargo.toml
btoml --set-str package.version=0.2.0 -i Cargo.toml
btoml set --string package.version 0.2.0 -i Cargo.toml
btoml del package.publish --if-exists -i Cargo.toml

# Comment-preserving canonical formatter
btoml fmt Cargo.toml
btoml fmt --check Cargo.toml pyproject.toml
btoml fmt -i --indent 2 --sort-keys Cargo.toml

# Tagged JSON (toml-test)
printf 'enabled = true\n' | btoml --tagged
# {"enabled":{"type":"bool","value":"true"}}
```

## Usage

- `btoml [--toml 1.0|1.1] --check [FILE ...]`
- `btoml [--toml 1.0|1.1] [--get PATH] [--tagged] [FILE]`
- `btoml [--toml 1.0|1.1] [--set PATH=VALUE ...] [--set-str PATH=TEXT ...] [--del PATH ...] [--string|--raw] [--if-exists] [-i|--in-place | -o PATH] [FILE]`
- `btoml set [--toml 1.0|1.1] [--string|--raw] [-i|--in-place | -o PATH] PATH=VALUE [FILE]` (or `PATH VALUE [FILE]`)
- `btoml del [--toml 1.0|1.1] [--if-exists] [-i|--in-place | -o PATH] PATH [FILE]`
- `btoml fmt [--toml 1.0|1.1] [--check | -i|--in-place | -o PATH] [--indent N] [--sort-keys] [FILE ...]`

## Details

- `--toml 1.0|1.1` selects the TOML specification version (defaults to `1.1`).
- Omit `FILE` or use `-` for stdin. `-- -` reads a file named `-`.
- **Paths** are unified across `--get`, `--set`, and `--del`: dotted keys (`server.host`),
  TOML-quoted keys (`pkg."foo.bar"`, `""`), and array indices (`arr.0`, `arr[0].name`, `items[-1]`).
- **`--set` / `--del`** operate on lossless source spans so untouched lines, indentation, line
  endings (`\n` vs `\r\n`), and inline `# comments` stay byte-for-byte identical. Repeatable
  `--set`, `--set-str`, and `--del` flags execute in exact command-line order, and every result
  is re-validated against the TOML spec before writing.
- **`-i` / `--in-place`** validates the opened regular file descriptor before reading, follows
  UTF-8 symbolic links to their target regular file (revalidating link kind, resolved path, parent
  directory, and file identity before publication), and performs a durable, atomic replacement
  preserving ordinary `0777` permission bits on POSIX (sibling temp file beside the resolved target,
  `fsync`, atomic rename) with zero temp leftovers on failure and never touches a file or symlink on
  parse, conflict, missing-key, or no-op runs (multi-file `fmt -i` processes files in order and
  stops at the first error; files already rewritten stay updated). Final-component symbolic link
  operands with non-UTF-8 paths or resolution-chain targets fail closed without modifying files. By
  contrast, **`-o` / `--output`** writes directly to special device targets (including symlinks to
  them) and otherwise replaces the destination path via `Fs.write_os` (preserving an existing
  regular file's ordinary `0777` POSIX bits, and requesting POSIX mode `0600` subject to umask when
  creating a new file or replacing a symlink entry directly rather than following it).
- **`btoml fmt`** normalizes spacing, headers, indentation, blank lines, and trailing newlines
  while preserving every comment and exact scalar value. `--check` exits `0` when already
  formatted and `1` when changes are needed without modifying files.
- `--help`, `--version`, `--completions bash|zsh|fish`.

## Exit codes

Exit **0** on success or a closed output pipe, **1** for a missing key (`--get`, `--del` without
`--if-exists`), `fmt --check` mismatch, or invalid TOML in `--tagged` decoder mode (matching the
`toml-test` decoder contract; `--tagged --get` keeps missing keys (**1**) distinct from malformed
input (**2**), while `--tagged --check` keeps `--check`'s exit **2**), **2** for other malformed
input, type conflicts, bad arguments, or I/O failure. Errors go to stderr.
In `config.toml:2:7: expected a value (byte 18)`, line and column are one-based;
the byte offset is zero-based and includes the original line endings.
