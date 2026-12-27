# compress

One pure-Blood program measures the codecs in `std/compress` and `pkg/brotli` on fixed corpora and fails when a
change slows them down, grows their output, or changes a byte. It exists because a single BVR row
is not a codec: ratio and speed on one 4 MiB frame say nothing about ordinary text, incompressible
bytes, or a decoder's real cost.

## Run

From the repository root (the corpora paths are relative to it):

```sh
blood build bench.compress.run.main -o /tmp/compress-bench --dev
/tmp/compress-bench                 # measure and print; writes nothing
COMPRESS_BENCH_LABEL=linux-x86_64 /tmp/compress-bench --update-baseline
                                    # rewrite bench/compress/results/<label>.tsv
/tmp/compress-bench --check         # gate against that baseline (3% / 1% / CRC); never writes
/tmp/compress-bench --tolerance 15  # implies --check; widens only the wall-time fallback
```

Only an explicit `--update-baseline` writes the baseline, and it cannot be combined with
`--check` or `--tolerance` (exit 2), so a failed check never becomes the next baseline. `--check` (and a plain run) read it and
leave it untouched, so a regression can never hide by overwriting the rows being compared.
`--check` fails when:

- retired user-space instructions for a row grow past **3%** (the stable signal; falls back to
  median wall time within `--tolerance` percent when the PMU is unavailable),
- a row's coded size grows past **1%**,
- a row's CRC changes (the CRC is of the bytes that row produced, a codec bug, never a speed
  result).

Round-trip parity and system-decoder interop are hard gates before any timing: gzip members for
stored, fixed and dynamic blocks must pass `gzip -t` and decode byte-for-byte back to their
corpus (`std.bytes.eq`, never a length or CRC comparison); the zstd encoder's output must
round-trip through Blood's decoder and pass `zstd -t` and `zstd -dc` byte-for-byte; the committed
BVR frame must decode to its pinned plaintext length and CRC-32 (from an independent decoder, since
the corpus itself is that frame decoded by Blood); and the committed brotli fixture and its CRC
must be present and agree. For the library rows, every warmup and timed pass must also reproduce
its row's expected output length and CRC-32 (a decode that fails mid-timing yields empty bytes and
is rejected, never timed as a fast no-op); the CLI rows are checked only for exit status. Parity
failures, missing fixtures, wrong timed output and interop failures exit non-zero before anything
is printed or written to a baseline; each run writes its interop artifacts to a fresh scratch
directory. Under `--check`, a missing or regressed baseline prints the report and exits 1.

## Corpora

| corpus | bytes | why |
|---|---:|---|
| BVR frame | 1,214,333 → 4,194,304 | the apples-to-apples zstd fixture (real Huffman + FSE), from `bench/bvr/fixtures` |
| text | varies (531,279 B for the reference rows) | `README.md`, `AGENTS.md`, `docs/style.md`, three `std/` sources, and `pkg/brotli/brotli.blood`, concatenated (see `corpora.blood`) |
| binary | 1 MiB | structured fixed-width records: counters, ids, short names — index/log shaped, not prose |
| random | 1 MiB | a 32-bit LCG with no matches, for the stored-block fallback |
| brotli fixture | 58,194 → 188,392 | `corpora/brotli_text.br`, a committed snapshot of an earlier text corpus compressed by `brotli -q 5`; `brotli_text.crc` pins the plaintext CRC-32 |

`corpora.blood` regenerates the synthetic corpora deterministically; nothing is downloaded. The
brotli fixture is committed because no system `brotli` binary is assumed at run time.

## Method

Nine timed passes after three warmups; the reported number is the median, the instructions are
counted across all twelve passes in one `std.perf.InstCounter` window. Each row is one whole
operation (one decode/encode of the corpus), so allocator and validation cost are included.
Process peak RSS is read once at the end (`std.perf.peak_rss_bytes`) and is process-wide, not
per row.

System baselines (`zstd` 1.5.5, `gzip` 1.12 on the reference host) run as whole child processes
with stdout to a file, so their numbers include process launch, input file reads and output file
writes. The library rows time warmed, in-memory calls on resident input. These are **different
timing boundaries**: the CLI rows are an end-to-end reference only, never a rival for the library
rows, and no ratio, speedup or win should be formed between the two tables. How much of each CLI
time is launch and file I/O is not measured here. A matched comparison would time libzstd/zlib
in-process on the same resident input (or a Blood executable doing the same file-to-file work),
and is not part of this harness.

## Reference numbers (Linux x86-64, 2026-12-11)

| row | MB/s | ratio | retired instructions |
|---|---:|---:|---:|
| zstd decode, BVR | 627 | 3.45:1 | 8.42e8 |
| zstd encode, BVR | 52 | 2.80:1 | 5.69e9 |
| gzip decode, text | 258 | 3.38:1 | 1.88e8 |
| gzip encode, text | 19 | 3.38:1 | 2.31e9 |
| gzip encode, binary | 28 | 2.48:1 | 5.62e9 |
| gzip encode, random | 25 | 0.99:1 | 3.14e9 |
| brotli decode, text | 142 | 3.67:1 | 3.75e8 |

The `brotli decode, text` row above comes from `results/linux-x86_64.tsv` (3.67:1 truncated to two
decimals; `3.75e8` rounded from 374,579,652) and was measured on an earlier 135,405 → 497,983 B
fixture, before the committed 58,194 → 188,392 B fixture listed in the corpora table. The
`gzip.decode.text`, `gzip.encode.text`, and CLI text reference rows (531,279 B, 2026-12-11)
likewise came from an earlier `TEXT_FILES` snapshot that still included `docs/architecture.md`;
`--check` validates CRC-32 and must be refreshed with `--update-baseline` after corpus changes.

CLI baselines on the same host (whole process including launch and file I/O; a different timing
boundary, not comparable to the table above): `zstd -d` 353 MB/s, `zstd -3` 87 MB/s (3.28:1 on
the text corpus), `gzip -6` 24 MB/s (3.46:1), `gzip -dc` 98 MB/s. Only ratios on the same corpus
compare (`gzip -6` against `gzip.encode.text`; `zstd -3` ran on text while `zstd.encode.bvr` ran
on the BVR corpus); the speeds do not. Peak RSS is 22 MiB.

These rows come from a plain `--dev` build; the numbered reference rows in this file are
regenerated with `--update-baseline`, so a change that redefines a corpus (the text corpus is
made of repo sources) necessarily rewrites its rows.

The gzip encoder is real RFC 1951 DEFLATE (LZ77 + fixed/dynamic Huffman, stored fallback), within
about 2.5% of `gzip -6`'s ratio on this corpus. Its speed against zlib is not measured here: the
only zlib number is the whole-process `gzip -6` reference, a different timing boundary.

The zstd encoder emits canonical Huffman literals (one stream to 1 KiB, four above it) and
per-block FSE sequence tables (custom, or the RFC predefined ones when a small block makes their
zero-byte description cheaper), choosing raw/RLE/Huffman and predefined/custom by encoded size.
That took this BVR row from 2.08:1 to 2.80:1. No `zstd -3` ratio on the BVR corpus is recorded
here, so this harness does not measure the remaining gap to `zstd -3` or its cause.

## Caveats

- Wall times on a shared host move by tens of percent; the instruction gate is the one to trust.
  A run is only comparable to a baseline from the same host class: set `COMPRESS_BENCH_LABEL=linux-x86_64` (or your class) so the file is named by class, never by the machine's private name.
- A corpus is not a codec. Ratio on one text mix does not predict Silesia or enwik8; those are
  fetched by hand for depth work and never committed.
- The brotli row is decode-only, by design (`pkg/brotli/brotli.blood` has no encoder).
