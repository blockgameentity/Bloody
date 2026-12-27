# bcsv

RFC 4180 CSV/TSV counter, selector, filter, slicer, numeric stats, converter, and row-offset indexer written in Blood. Build with `blood build bcsv.main -o bcsv`.

```sh
bcsv count data.csv
bcsv index data.csv                              # builds data.csv.idx (default stride 256)
bcsv slice --start 1000000 --len 50 data.csv     # O(stride + len) seek when data.csv.idx is fresh
bcsv select id,amount data.csv
bcsv filter status == active data.csv
bcsv --jobs 8 stats amount data.csv
```

## Commands

- `count` — data rows and first-row columns, separated by a tab.
- `index [-o PATH] [--stride N] FILE` — build a compact row-offset sidecar index (default `FILE.idx`, `--stride 256`; supports `--jobs N`).
- `stats COL` — count, sum, min, max, mean, and population stddev of finite numbers.
- `headers` — numbered decoded header names.
- `select COLS` — 1-based indices or decoded header names (repeats and reordering kept).
- `filter COL OP VAL` — `==`, `!=`, `contains`, `>`, `<`, `>=`, `<=`.
- `slice [--start N] [--len M]` — zero-based data window, keeping the header.
- `to-tsv`, `to-json`, `dump` — streaming format conversions.

## Sidecar index (`.idx`) freshness

`count`, `slice`, and `--jobs N stats` automatically use a sibling `FILE.idx` when present and fail closed to streaming if the index is stale, corrupt, built for a different dialect, or built with a looser `--max-field-bytes` limit than the query. Freshness is verified against `size`, `mtime`, the file's status-change time (`ctime`) and inode, `max_field_bytes`, dialect flags (`delimiter`, `quote`, `comment`, headers, strict, BOM), and an FNV-1a hash of the first 4 KiB, plus a trailing XXH64 checksum covering the index header and offsets. Restoring `mtime` (`cp -p`, `rsync -t`, `touch -r`) can't hide an edit, because any write or rename moves `ctime` and a copy gets a new inode. An index written in the same clock tick as the file's last change is not trusted, since an edit in that tick could leave every stamp equal. On Windows, `ctime` is the creation time, which an in-place write never moves, so indexes are not reused there yet: `count`, `slice` and `stats` always stream.