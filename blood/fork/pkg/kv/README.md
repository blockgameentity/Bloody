# kv

LSM key/value engine in pure Blood. One `KvDb` owns a directory: a checksummed WAL, memtable, immutable `B2SST01` tables with WiscKey blobs, and atomic `MANIFEST`/`CURRENT`. No C, no FFI, no `unsafe`. Package `caps: [.Fs]`; storage declares `needs { std.sys.Fs }`; tests use `.Env` and `.Fs`.

## Design

- **WAL-first writes.** Writers append `B2W2` frames (XXH64 default, BLAKE3 optional). `Async` skips sync; `Ordered` uses `fdatasync`/`F_BARRIERFSYNC`; `Stable` (default) uses `fsync`/`F_FULLFSYNC`. A full memtable flushes before the next WAL append: a failed flush rejects that write with nothing logged.
- **Tables and reads.** `B2SST01` tables use key-packed blocks, a 512-bit split-block Bloom filter, and a footer with XXH64 checksums and a 32-byte `BLAKE3` seal. Clock cache serves compressed blocks and `Pread` (parsing cached hits in place); uncompressed `Mapped`/`Mem` blocks parse in place. Open `Pread` tables retain their verified `[filter_off .. footer_off)` metadata tail (up to `SST_STREAM_BOUND`, 4 MiB per table, not per handle) plus a compact `idx_prefixes` index, so total retained memory scales with the number of open `Pread` tables; `repair_current` drops tails during verification, and mapped handles briefly hold newly sealed output tails until pre-commit mapping drops them. Per-block XXH64 success is cached and cleared on open: verified-once covers only `Mapped`/`Mem`; `Pread` checks every disk read.
- **Blobs and compaction.** Values ≥ `blob_threshold` (1 KiB default; `0` disables) become `BlobPtr`s in sealed `B2BLOB01` segments; `blob_gc` reclaims dead space. Compaction isolates post-flush `auto_compact` faults.
- **MVCC.** Trailers are `((~seq) << 8) | kind`, newest first. Compaction keeps versions newer than the oldest snapshot, the newest at or below it, and drops unreachable bottom tombstones.
- **Ordered scans.** `scan`/`scan_at`/`scan_prefix` return ascending `Entry`s; `from` inclusive, `to` exclusive, `.None` unbounded (`.Some(b"")` bounds the empty key). `scan_each`/`scan_prefix_each` stream borrowed `(key, value)` views to `([u8], [u8]) -> ()`, returning `ScanStats` (`rows`, `key + value` `bytes`) without `Vec<Entry>`. `scan_each_while`/`scan_prefix_each_while` take `([u8], [u8]) -> bool`, stop immediately on `false`, counting delivered rows including the final `false` row. Opening `MergeIter` seeks the first matching block of every intersecting SST before the first callback; stopping defers later SST cursor advances, blocks and blobs, and `_while` variants defer advancing the winning cursor until the callback returns `true`.
- **Crash safety.** `MANIFEST-<08x>`/`CURRENT` stage to exclusive `.tmp` files, `Stable`-sync, close, swap `CURRENT` with dir fsync; ambiguous `CURRENT` dir-sync fails closed. Flush opens the replacement `WalWriter` before committing `CURRENT` (pre-commit errors keep the old WAL). A failed commit durably removes staged `MANIFEST-<08x>`; failed removal/dir-sync makes it ambiguous and poisons later flush and maintenance. Open sweeps orphan manifests; `next_seq` never rewinds.
- **Torn tails versus damage.** A crash only cuts an append short or loses trailing 512-byte sectors (zeros to EOF), never flips bits or leaves an interior hole before non-zero bytes. WAL v3 marks every sector after the first with `0xa5`; replay cuts after the last whole frame if all sectors touching the written prefix are marked, sequence/length invariants hold, and EOF or trailing zeros cut the frame's final sector or tag. Any non-zero byte after a lost sector, bad checksum-valid header, or flipped bit in a written frame (zero-filled or not) fails `Corrupt` untouched. Cut tails save durably to `wal-<id>.log.torn-<seq>` then truncate in place; `Stats.wal_torn_bytes` reports it.
- **Close and failure.** `close` `Stable`-syncs unsynced `Async`/`Ordered` frames and propagates active WAL close errors after releasing tables, blobs and lock. A failed append truncates back and `Stable`-syncs before failing closed: confirmed rollback returns `Error.Io` (the write cannot reappear); failed rollback truncation/sync returns `Error.CommitUnknown`. A failed WAL append/roll, compaction or `blob_gc` commit sets `Error.Poisoned`; `is_poisoned` reports it and later writes refuse until reopen (`kv.internal.poison` forces it).
- **Repair and first open.** `repair_current(dir)` points a lost/damaged `CURRENT` at the newest `MANIFEST-<id>` whose tables/blobs verify and WAL contents would replay, renaming newer failures `.bad`; unreadable files fail `Io` setting nothing aside, version 0 never decodes, live handles yield `Locked`; `open` never guesses. Bootstrap commits empty `MANIFEST`/`CURRENT` (`wal_id == 0`) before the first `wal-<id>.log`. Without `CURRENT`, open removes only engine temps and at most one bootstrap manifest (`wal_id == 0`); any other engine artifact (WAL-named `MANIFEST-*`, `wal-*.log`, `*.sst`, `*.b2b`, `*.torn-<seq>`) is refused `Corrupt` untouched; user `notes.tmp` survives.

## Ownership and transactions

`KvDb` is linear. `open`/`open_with` take exclusive `LOCK` via `std.sys.Fs`; `open_mapped` maps held descriptors read-only and validates them under `verify_on_open` (`.Fast` checks SST metadata and blob header/trailer; `.Full` hashes the whole mapped file), failing strictly on `Error.Io` or `Error.Corrupt`. Later `flush`, `compact`, and `blob_gc` installs on that handle likewise map and validate new tables and blobs from their held descriptors before commit, keeping `Pread` on `Error.Io` and failing `Error.Corrupt` on mismatched or invalid maps. `remap_tables` strictly maps only held descriptors, clears verified bits and cache. Unconsumed handles fail compile time (`linear_not_consumed`); end paths with `close(move db)` or `close_quiet(move db)`.

The active WAL and `LOCK` must each have exactly one hard link. Mutable opens fail `Io` if `Fs.stat` or `Fs.stat_fd` reports `nlink == 0` (unknown or unlinked) or more than one link. A missing `LOCK` is created exclusively; if another entry appears first, open fails rather than adopting it. Custom `Fs` layers must report reliable link counts for these files and a stable file ID for `LOCK`. Read-only verification and immutable tables, blobs, manifests and `CURRENT` may use hard links; their contents are replaced by installing new files. The database root, its parents and directory entries must be under trusted control while in use. Link counts are checked on admission, not continuously: an attacker must also be unable to create new aliases elsewhere while the database is open. Concurrent hostile linking, renaming and other directory mutation are outside this boundary.

`begin(move db)` returns linear `WriteTx`; `commit(move tx)` returns `TxOutcome` (`Committed`/`RolledBack`/`Failed`) with the handle; `rollback(move tx)` returns `KvDb`. `write_tx(move db, body)` takes `(mut WriteTx) -> Result<(), Error>` and returns `TxOutcome`; `with_tx { tx => ... }` borrows `mut db` and restores it on both paths: a body `.Err` rolls back cleanly without poisoning `db` and propagates the error; `.Ok` commits, pre-append validation and uncommitted-flush errors (such as `Exhausted`, or `Error.Poisoned` if already poisoned) leave a healthy handle unpoisoned, while an ambiguous flush/WAL-roll commit or a failed WAL append (`Io`/`CommitUnknown`) poisons `db`. `WriteTx` uses `WriteBatch` (max `0xffff_ffff` ops, `Exhausted`).

`snapshot(mut db)` returns linear `Snapshot`; `release_snapshot(mut db, move snap)` returns `std.Result<(), Snapshot>` (`.Ok(())`; foreign/closed `.Err(snap)` leaves pins untouched). `get_at`/`get_at_into`/`scan_at` borrow a `Snapshot` and fail `Error.Usage` without consuming it when the snapshot belongs to another (or closed) handle. `Snapshot.release_closed(move snap)` returns `.Ok(())` if its owner closed, else `.Err(snap)`.

## API

| item | meaning |
|---|---|
| `open`/`open_with`/`open_mapped`/`remap_tables`/`close`/`close_quiet` | lifecycle |
| `get`/`get_at`/`contains` | lookup |
| `put`/`delete`/`write_batch`/`write_batch_with`/`write_group` | writes |
| `begin`/`write_tx`/`with_tx`/`snapshot`/`release_snapshot` | transactions |
| `flush`/`compact`/`blob_gc` | maintenance |
| `scan`/`scan_at`/`scan_prefix`/`scan_each`/`scan_prefix_each`/`scan_each_while`/`scan_prefix_each_while` | scans |
| `repair_current`/`is_poisoned` | repair/state |
| `Error` | `Corrupt`, `Io`, `CommitUnknown`, `KeyOutOfOrder`, `KeyTooLarge`, `InvalidOption`, `Locked`, `Poisoned`, `Exhausted`, `NotFound`, `Usage` |

Limits: keys ≤ `MAX_KEY_LEN` (65,535 bytes), values ≤ `MAX_VAL_LEN` (`0xffff_ffff` − 128 KiB; oversized blocks fail `Exhausted`), sequences ≤ `MAX_SEQ` (2^56 − 1), one writer per directory, no range delete, savepoint or cross-handle transaction.

## Tests

```sh
blood test pkg/kv/
```
