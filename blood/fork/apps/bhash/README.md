# bhash

> [!WARNING]
> **`bhash` is early pre-alpha and relies on unaudited pure-Blood `std.hash` / `std.crypto` implementations. Do not use it in security-critical production workflows.** CLI flags and behavior may change before 1.0.

Streaming BLAKE3 and SHA-256 checksums in GNU `sha256sum`'s shape, written in Blood. Files and
standard input stream through a fixed buffer; `-c` verifies checksum lists line by line with exact
raw OS filename bytes.

## Build & run

```sh
blood build bhash.main -o bhash
bhash [OPTION]... [FILE]...
```

With no `FILE`, or when `FILE` is `-`, standard input is read (use `-- -` for a literal `-`).

## Options

| Flag | Description |
|---|---|
| `-a`, `--algorithm NAME` | `blake3` (default) or `sha256` |
| `--blake3` / `--sha256` | Shorthand for `-a blake3` / `-a sha256` |
| `-c`, `--check` | Verify checksums listed in `FILE` (or stdin when omitted) |
| `--tag` | BSD-style output (`ALG (FILE) = HEX`) |
| `-q`, `--quiet` | Print only failed checks when verifying |
| `-h`, `--help` / `-V`, `--version` | Show help or version |
