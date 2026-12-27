# Blood packages

Blood's own packages. With a released compiler, `blood pkg add csv` fetches the matching version, and `blood map 'csv.*' --docs` then lists what it offers. Most have a README. Packages marked *early* have had the least testing and use, so expect more bugs and changes there.

> **Warning:** Blood's cryptography and TLS are early pre-alpha and unaudited: `std.crypto`, BLAKE3 in `std.hash`, `bls`, `kzg`, `merkle`, `secp256k1`, `tls`, and anything built on them, such as `jwt`. Don't use them in production.

## Data formats

- `arrow` (early): Apache Arrow arrays, record batches, compute kernels and IPC files
- `cbor` (early): CBOR encoding and decoding
- `config`: settings from `.env` (dotenv) and TOML, secrets kept out of errors
- `csv`: CSV and TSV reading and writing
- `gguf` (early): GGUF model headers, metadata and tensor tables
- `html` (early): entities and escaping
- `md`: Markdown and GFM to HTML or terminal text
- `mermaid`: Mermaid diagrams, laid out and exported as SVG
- `msgpack` (early): MessagePack encoding and decoding
- `parquet` (early): reads Apache Parquet files
- `pdf`: reads, splits and merges PDFs, and extracts raw text
- `proto`, `proto.gen`: Protobuf encoding, decoding and code generation
- `semver` (early): semantic versions and version requirements
- `toml`: parses, edits and formats TOML, keeping comments
- `xml`: scans XML 1.0 a chunk at a time
- `yaml` (early): parses and writes YAML 1.2.2

## Compression and archives

- `brotli`: decodes Brotli
- `lz4` (early): LZ4 blocks and frames
- `snappy` (early): Snappy blocks and frames
- `tar`: tar archives (USTAR, PAX and GNU)
- `xz` (early): XZ and LZMA2
- `zip`: ZIP archives

Gzip, Deflate and Zstandard are in `std.compress`.

## Databases

- `bsqlite`, `bsqlite.cabi`: reads and writes SQLite 3 files, also from C and WebAssembly
- `kv`: an embedded key-value store
- `pg`: a PostgreSQL client
- `redis` (early): a Redis client
- `sql`, `sql.sqlite`, `sql.pg`: one interface for SQL databases, on `bsqlite` or `pg`

## Networking

- `grpc`: gRPC clients and servers
- `http`: HTTP/1.1 and HTTP/2 clients/servers, routing, OpenAPI, SSE and WebSockets
- `http.h3` (early): HTTP/3 over `quic`
- `http.tls`: HTTPS for `http` clients
- `jsonrpc` (early): JSON-RPC 2.0 messages, clients and servers
- `jwt` (early): signs and verifies JSON Web Tokens
- `mcp`, `mcp.stdio` (early): MCP server and stdio
- `quic` (early): QUIC through ngtcp2 and OpenSSL
- `tls`, `tls.io`: TLS 1.3 and certificate checks; only `tls.io` uses sockets

## Text and search

- `ansi`: finds terminal control sequences in text
- `diff`: diffs, patches and three-way merges
- `fuzzy`: scored fuzzy matching for pickers
- `grammar`: constrains model output to a JSON Schema, regex or EBNF grammar
- `regex`: regular expressions
- `syntax`: a fast lexer for highlighting ten languages
- `tree_sitter`: runs Tree-sitter grammars, with incremental edits

## Collections and numbers

- `bitmap` (early): dense and Roaring bitmaps
- `blas`, `blas.cblas` (early): vector and matrix routines, in Blood or on Accelerate and OpenBLAS
- `cache` (early): bounded LRU/TinyLFU caches with TTL/TTI and single-flight loading
- `decimal` (early): exact decimal arithmetic for money
- `graph` (early): graphs, traversals and shortest paths
- `kmeans`: k-means clustering
- `math`: 2D and 3D vectors, matrices and quaternions
- `math.tex`: parses and lays out LaTeX math
- `pool`: bounded pools for connections and other resources
- `ratelimit` (early): token-bucket and GCRA rate limits
- `rational` (early): exact fractions
- `schedule`: retry/repeat schedules: backoff, jitter and 5-field cron
- `sketch` (early): Bloom and cuckoo filters, HyperLogLog, Count-Min and KLL
- `trie` (early): radix tries and IP routing tables
- `uint` (early): 128, 256 and 512-bit unsigned integers

## Cryptography

- `bls` (early): BLS12-381 signatures, through the native `blst` library
- `kzg` (early): KZG polynomial commitments, through `blst`
- `merkle` (early): Merkle trees and inclusion proofs
- `secp256k1` (early): ECDSA verification and key recovery, through `libsecp256k1`

## Interfaces

- `ui`: native windows on macOS, Linux and Windows, plus iOS, Android and the web
- `ui.app`: runs a desktop `ui` app
- `ui.desktop`: file dialogs, links, dock badges and notifications on macOS; dialogs and links on Windows
- `ui.terminal`: a terminal pane for `ui`
- `ui.android`, `ui.web`: the Android and browser hosts
- `tui`: full-screen and inline terminal apps
- `terminal`: terminal screens, input decoding and drawing, under `tui`
- `vt`: a terminal emulator without a window
- `pty`: starts programs in a pseudo-terminal
- `ui.authority`, `ui.doc`, `ui.handoff`, `ui.render_plan`, `ui.tokens`: the parts `ui` and `tui` are built from

## Graphics, audio and time

- `audio`, `audio.sfx`: sound synthesis, scores and ready-made effects
- `color`: color spaces, corrections and `.cube` LUTs
- `ffv1` (early): reads and writes FFV1 lossless video frames
- `flac` (early): reads and writes FLAC audio
- `gpu`: building blocks for GPU hosts, with a simulator for tests
- `image`, `image.cabi`: decodes, resizes and encodes images, also from C and WebAssembly
- `materials`: twenty OpenPBR materials and procedural surfaces
- `motion`: springs, easing curves and sequences
- `noise`: seeded procedural noise
- `shader`: WGSL fragment shaders that also run on the CPU
- `svg`: parses SVG and draws it on the CPU
- `time`: time zones
- `timeline`: frame and shutter timing for video

## Systems and testing

- `abi`: C, Metal, WGSL and HLSL headers from Blood structs
- `binfmt`: ELF, Mach-O, PE, archives and DWARF line tables
- `blood_core`: shared types for assets, snapshots and caches
- `git` (early): reads a local Git repository: index, objects, refs, history, diffs and status
- `git.config` (early): lexes Git config bytes
- `jni` (early): Java Native Interface bindings
- `log`: where `std.Log` output goes: stderr, files or memory
- `lua` (early): sandboxed Lua 5.1 interpreter
- `metrics` (early): Prometheus counters, gauges and histograms
- `objc`: Objective-C interop
- `otel` (early): OpenTelemetry tracing and codecs
- `otel.http` (early): OTLP/HTTP export and `std.Log` sink
- `verify`: property tests, model checking and simulation
- `walk`: walks directories, following `.gitignore`
- `watch`, `watch.cabi`: watches a directory tree for changes, also from C
