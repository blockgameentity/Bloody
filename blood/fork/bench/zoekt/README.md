# zoekt

This standalone experiment measures the cost of finding **all byte ranges** for
a literal in a set of files. The control is a Blood scan. The independent
reference is [Go Zoekt at 273b279](https://github.com/sourcegraph/zoekt/tree/273b279f1963225e474de2225f1867f2d3d45393).
It covers one literal per field; see [Scope](#scope) for what it does not cover.

## Run the Blood comparison

From the repository root, with Blood 0.0.17 and its packaged standard library:

```sh
(
  set -eu
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  cp bench/zoekt/blood/*.blood "$work/"
  cd "$work"
  unset BLOOD_DB
  blood check
  blood test
  blood lint
  blood build zoekt.main -o zoekt
  ./zoekt corpus queries generate 8192
  ./zoekt corpus queries scan 0 > scan.tsv
  ./zoekt corpus queries index 0 > index.tsv
  cmp scan.tsv index.tsv
  ./zoekt corpus queries scan 7
  ./zoekt corpus queries index 7
)
```

The copy isolates this package from the compiler workspace. The manifest entry
is `planned` because `blood-dev bench-run` has no automated runner for it yet.
`generate` writes both files; use fresh paths. Choose 512 or 8192 documents
for 1 or 16 MiB of content. A fixed xorshift32 seed produces Go-, TypeScript-
and Python-like text, repeated identifiers, decoys and occasional Unicode.
Files range from 512 to 3,584 bytes. This small vocabulary and file size
distribution limit how far the measurements generalize.

## Scope

The experiment asks whether Blood is a reasonable implementation language for an indexed code
search kernel. It does not implement Zoekt's query parser or regex planning, line and chunk
assembly, ranking and scoring, the Go shard format, multi-repository fan-out or ingest. Full
Unicode simple-fold candidate selection is sampled, not proven (see below). A faster kernel alone
cannot justify switching production search engines.

### Upstream coverage

The pinned tree has **608 tests, 48 benchmarks and one fuzz target** in 105
`_test.go` files. These are top-level entry points; `TestMain`, helper functions
and nested table cases are excluded. The package counts below describe the
source tree, including platform-specific tests. `go test -short` selects a
subset. The Go suites run against Go. The Blood port needs its own assertions
and shared fixtures, especially where the Go tests construct private structs.

| Subtree | Test files | Tests | Benchmarks |
| --- | ---: | ---: | ---: |
| `index` | 28 | 239 | 13 |
| `search` | 8 | 57 | 17 |
| `query` | 5 | 17 | 5 |
| `gitindex` | 12 | 78 | 4 |
| root API (also one fuzz target) | 3 | 14 | 5 |
| `cmd` | 24 | 103 | 0 |
| `internal` | 14 | 48 | 1 |
| `grpc` | 6 | 20 | 3 |
| `web`, `languages`, `ignore` | 5 | 32 | 0 |

## Fixture and output formats

Each field is UTF-8 followed by a NUL byte, including the final field.
A corpus record is `path, content`; paths must be nonempty, unique and sorted
by UTF-8 bytes. Empty content is valid. The corpus file must be smaller than
4 GiB. A query is `content|file, exact|fold, literal` with a nonempty literal.
Search one field at a time. Keep the leftmost non-overlapping occurrences,
including adjacent matches. Both offsets and lengths refer to the original
field, before any case conversion.

* Zero rounds emits tab-separated `q, query ordinal, hit count`, followed by
  one `document ordinal, byte offset, byte length` row per hit. All positions
  and ordinals are zero-based. This is the comparison format.
* Positive rounds (up to 10,000) emit `build, nanoseconds`, then one
  `q, query ordinal, total hits, calls, elapsed nanoseconds` row per batch
  after one warm-up pass. Divide elapsed time by calls. The scan's build
  row measures only the timer and mode selection.

## How candidates are checked

The two fields have separate indexes. For each, sort pairs of ASCII-folded
three-byte keys and global byte positions, then store 32-bit positions grouped
by key. Intersect the two shortest posting lists at the offsets required by
the pattern. A single trigram needs one list. Reject candidates that cross a
document boundary and verify the entire literal, including case when requested.
Searches shorter than three bytes use the scan. Folded searches also scan
when the original literal has fewer than three Unicode scalars, even when
one of those scalars occupies three bytes. Only the posting lookup receives
the folded key; scalar verification always sees the original literal.

For folded queries, recheck entire documents containing non-ASCII characters
that change under simple folding. Replace those documents' hits so a match
such as `Kkk` can displace an overlapping `kkk`. The scan and index share
this scalar verifier. The pinned Go searcher provides the independent check.
Its regex path for literals shorter than three Unicode scalars has a prefix
width quirk: folded `ke` skips `Key`, `key` spans five bytes and `+S` matches
`+ſ`. Both `ẞ` and `ß` skip a three-byte `ẞ` and find a two-byte `ß`;
`ẞxy` matches both spellings and reports their original byte lengths.
The verifier excludes the 21 simple folds added between Go 1.27.3's Unicode
17 and Blood 0.0.12's Unicode 18 tables. Recheck this difference on upgrades.
The tests sample literal searches and do not establish equivalence for every
script or regex prefix.

## Measurements

These timings are from `dad0623b2`, before the short folded literal fix.
None of the timed folded queries is shorter than three scalars.

On Apple M4 Pro, a sparse exact search for `ValidateRoute` over 16 MiB
returned 265 ranges in **6.06 µs** with the index and **588.5 µs** by scanning.
Building both fields took **199.3 ms**. At those medians, reusing the index
for about **343** such searches repays construction (build time divided by
time saved per call). Short patterns still scan. For the common literal
`return ` the index must materialize 192,991 ranges, so the ratio drops to
6.42×. The indexed process peaked at 305 MiB, including the
temporary arrays used by the sort. Memory during construction is the next
thing to measure at larger scales.

**Correctness:** each Blood path matched all 285,730 Go ranges across 547
query executions. The breakdown is 68,163 ranges for 520 seeded queries on
197 documents, six ranges for three Unicode probes and 13,243 / 204,318
ranges for the 12 queries at each size. The Go adapter runs
`query.Substring`, extracts line fragments, maps filenames to document
ordinals and sorts by source position. The gate compares every row before
timing; timed calls check counts. No scoring, line ordering, regex or
persistent shard compatibility is implied.

### Warm calls on 16 MiB (µs)

Only the two Blood columns perform the same work. Go Zoekt builds scored
line results and the adapter counts their fragments. Sorting the fragments
for comparison happens outside the timed run. Go timings give context for
the full search API; they cannot establish a language speedup.

| Literal class | Ranges | Blood index | Blood scan | Go Zoekt API |
| --- | ---: | ---: | ---: | ---: |
| Absent | 0 | 0.02 | 594 | 0.397 |
| Unique ID | 1 | 3.28 | 623.5 | 29.3 |
| Near miss | 0 | 5.81 | 767.5 | 14.2 |
| Sparse | 265 | 6.06 | 588.5 | 160.9 |
| Sparse, folded | 265 | 24.4 | 5,622 | 156.4 |
| Kelvin sign, folded | 8 | 19.6 | 3,342 | 7.13 |
| Japanese | 65 | 3.77 | 603.5 | 38.9 |
| Filename | 1 | 1.37 | 184.3 | 4.08 |
| Two bytes | 482 | 577.5 | 531 | 1,440.8 |
| Once per file | 8,192 | 70.1 | 918.5 | 4,523.3 |
| Repeated | 2,048 | 17.8 | 717.5 | 473.6 |
| Common | 192,991 | 1,100 | 7,061 | 54,245.2 |

### Construction and peak process memory

| Content (MiB) | Files | Blood build (ms) | Go build (ms) | Scan RSS (MiB) | Index RSS (MiB) | Go RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 13.2 | 37.6 | 4.27 | 24.5 | 92.2 |
| 16 | 8,192 | 199.3 | 425.7 | 47.3 | 305 | 323.3 |

Blood builds in memory. Go writes a serialized shard to a memory buffer and
opens it with `index.NewSearcher`. Both build timers exclude input parsing.
RSS includes parsing, construction, warm-up and timed calls; it measures
the whole process, including temporary storage.

Blood 0.0.12 (`8a3d03e5`), Go 1.27.3 (`GOMAXPROCS=1`), Darwin arm64.
Six fresh processes per engine and size, rotating the starting engine.
Each process warms each query once and runs seven batches per query, stopping
each batch at 1 ms or 65,536 calls. Search reports the nearest-rank median
of 42 batch means, including clock checks. The fastest misses approach timer
overhead. Build time and peak RSS use the nearest-rank median of six trials.
These are warm throughput measurements, with no per-request tail latency claim.

### Reproduction details

The external Go adapter, Node driver, measured JSON,
and file digests are kept outside this snapshot. The in-tree commands above require only Blood. To reproduce
the allocation check, generate the 16 MiB fixture in the standalone package
and run:

```sh
printf 'content\0exact\0zYxNeverPresent\0' > absent
blood profile zoekt.main --release --alloc --runs 1 --warmup 0 --no-checksum --limit 10 -- "$PWD/corpus" "$PWD/absent" index 80
```

Keep the `view FieldIndex` annotation in `lookup`. On this release the
inferred binding copied all five vectors for every search. A before/after profile comparison went
from 405 buffer copies to zero over 81 passes including warm-up.
