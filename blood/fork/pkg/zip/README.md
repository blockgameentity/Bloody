# zip

Pure-Blood bounded ZIP container reader and deterministic writer (`caps: []`). It uses
`std.compress.deflate` for raw DEFLATE (method 8), `std.compress.deflate.deflate` for writing,
and `std.hash.crc32` for integrity. OPC relationships, content types and app editing policy stay
outside this package.

## API

```blood
let opts = zip.Options.default()
let archive = zip.Archive.from_bytes_with(raw, opts)?
let xml = archive.bytes("word/document.xml", opts)?

let out = zip.Archive.new()
out.put("docProps/core.xml", plain, .Deflated)?
out.put("word/media/image1.png", png, .Stored)?
let wire = zip.Archive.to_bytes(out)
```

- `Archive.from_bytes(data)` parses with `Options.default()`.
- `Archive.from_bytes_with(data, opts)` validates every header and bounds eagerly. Entry payloads
  are not inflated or checked until `bytes` / `bytes_at` decodes them, except when resolving an
  ambiguous classic fallback behind a `PK\x06\x07` signature against an earlier empty EOCD, which
  verifies only the covering entry payload(s) within the caller's `opts` budgets.
- `Archive.bytes(archive, path, opts)` and `Archive.bytes_at(archive, index, opts)` return
  verified uncompressed bytes (length and CRC-32 checked). Names are matched exactly; case fold
  and slash normalization are caller policy.
- `Archive.entries(archive)` returns borrowed entry metadata in central-directory order, including
  `version_made_by`, `external_attrs` and `raw_compressed` (the exact stored/deflated payload bytes)
  for lossless rewriting.
- `Archive.into_entries(move archive)` consumes the archive and moves its entries out as an owned
  `Vec<Entry>` in central-directory order without cloning names or compressed payloads; the
  lookup index is dropped.
- `Archive.put(mut archive, path, plain, method)` adds or replaces an entry deterministically;
  `Archive.put_entry(mut archive, move entry)` inserts or replaces caller-supplied precompressed
  data from an owned `Entry` (explicit method, CRC-32, uncompressed size and `raw_compressed`) without
  inflating or copying the payload. The caller guarantees those fields describe the same plain
  bytes; insertion validates only the name (non-empty, NUL-free, at most 65,535 bytes) in
  O(path length) and O(1) shape (stored payload length equals declared size, exact DEFLATE ratio
  bound), never scans the compressed payload, and trusts the caller-supplied metadata. Extraction
  still verifies size and CRC-32.
  `Archive.remove(mut archive, path)` removes by exact name. `Archive.find` looks up an exact name.
- `Archive.to_bytes(archive)` writes a deterministic archive: entry order, fixed UTF-8 flag,
  fixed DOS timestamp, canonical headers, preserved `version_made_by` (leaving it at `0` writes
  the entry's version-needed, `20` or `45` for ZIP64) and `external_attrs`, untouched compressed
  bytes for existing entries, and ZIP64 records when count, central-directory size or offset
  requires them.

## Limits

All five limits are fields of [Options](zip.blood) and can be lowered (or raised deliberately) per
call:

| Field | Default | Bounds |
|---|---|---|
| `max_entries` | 16,384 | central-directory entry count before any entry is read (ambiguous empty-EOCD vs classic fallback resolution still checks the bounded `< 65,535`-entry directory before failing) |
| `max_archive_bytes` | 256 MiB | input archive byte length before scanning for EOCD |
| `max_entry_bytes` | 64 MiB | one entry's declared uncompressed size |
| `max_inflated_bytes` | 128 MiB | sum of declared uncompressed sizes across all entries |
| `max_inflate_bytes` | 64 MiB | actual output cap for one entry decode |

One entry decode is capped at `max_inflate_bytes` (and for DEFLATE, the smaller of the entry's
declared size and `max_inflate_bytes`), so an entry whose output exceeds either is refused with
`InflatedTooLarge`. A declaration impossible for
the compressed byte length (ratio past 1032:1) is refused before inflating. Because every decoded
entry must match its declared size, the aggregate declaration also bounds actual total output.

## Supported and refused forms

Supported: stored (0) and raw DEFLATE (8); single-disk archives; ZIP64 end/locator records and
central/local ZIP64 extra fields; data descriptors (bit 3 must match in both local and central
headers per APPNOTE 4.4.4; the local header's CRC-32 and sizes are zero or repeat the central
directory values, with Zip64 sentinels resolved from the local extra
field); archive comments; unknown extra fields (ignored unless central fields require ZIP64);
UTF-8 entry names without NUL bytes.

Refused explicitly instead of being misparsed:

- Encryption flags (bit 0, strong encryption bit 6, central-directory encryption bit 13):
  `Unsupported { feature: Encrypted }`.
- Enhanced DEFLATE (bit 4), compressed patched data (bit 5) and any unknown flag bit:
  `Unsupported { feature: EnhancedDeflate | PatchedData | UnsupportedFlags { bits } }`.
- Split or multi-disk archives and non-zero disk numbers: `Unsupported { feature: SplitArchive }`.
- Compression methods other than 0 and 8: `Unsupported { feature: CompressionMethod { method } }`.
- Names that are empty, contain a NUL byte, are longer than 65,535 bytes, or not valid UTF-8
  (raw CP437 names are not decoded): `InvalidName`; duplicate names: `DuplicateEntry`.
- Overlapping local-header/payload regions: `Overlap`; inconsistent headers (including a local
  header CRC-32 or size that disagrees with the central directory), a gap between the central
  directory and EOCD, trailing directory bytes, trailing compressed bytes inside a deflated stream,
  or missing EOCD: `Malformed`; buffers too short for the EOCD: `Truncated`.
- Payload length or CRC-32 mismatch on access: `SizeMismatch`, `CrcMismatch`.

Foreign local/central metadata (timestamps, internal attributes, extra fields, comments) is not
preserved by `to_bytes`; entry order, names, methods, CRC-32, declared sizes, `version_made_by`,
`external_attrs` and exact compressed payload bytes are preserved, so rewriting an unchanged archive
read back from `to_bytes` is byte-identical (with `version_made_by == 0` serialized as version-needed
`20` or `45`). Header comments, archive comments and data-descriptor records are removed on
rewrite.

## Verification

`pkg/zip/zip_tests.blood` covers deterministic stored/deflated roundtrips, untouched compressed
bytes, consuming `into_entries` and precompressed `put_entry` insertion/replacement (including
shape refusal and CRC verification on access), a ZIP64 + data-descriptor +
archive-comment fixture, malformed/truncated/local header/overlap cases, unsupported
flags/methods/split archives, every configurable budget, and a real Office-like archive produced
by Info-ZIP 3.0 (`pkg/zip/testdata/office-like.zip`) whose contents, methods, CRCs, raw compressed
bytes and deterministic rewrite are always checked built-in. When `unzip` is found on `PATH` via
`std.sys.which("unzip", BinaryOnly)`, the original and rewritten fixtures, the precompressed
`put_entry` output and the 65,535-entry ZIP64 archive are also checked by `unzip -t`; hosts
without `unzip` skip only that external subprocess, and a present but failing `unzip` fails the
test.
