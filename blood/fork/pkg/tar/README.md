# tar

`tar.Reader` accepts arbitrary chunks of USTAR, GNU or PAX. `tar.Writer` emits those
formats into a caller-owned batch. Neither needs filesystem or process access
(`caps: []`).

## Write an archive

```blood
let out: Vec<u8> = []
let w = tar.Writer.new()
w.write_entry(tar.Header.dir("notes"), b"", mut out)?
w.write_entry(tar.Header.file("notes/today", 5), b"hello", mut out)?
w.write_entry(tar.Header.symlink("notes/latest", "today"), b"", mut out)?
w.finish(mut out)?
```

For a large file, call `begin_entry`, then `write_data` for each chunk and `end_entry`
for alignment. Send and clear `out` as you go. `pass_data` checks and counts a borrowed
slice without appending it: flush the preceding batch and send the returned bytes directly.
`EntryOverrun` and `EntryUnderrun` report the declared and actual counts. `finish`
consumes the writer and appends two zero blocks. Only regular files can carry payloads.

`Writer.for_format(format, opts)` selects a representation:

| Format | Names and links | Numbers and time |
|---|---|---|
| `.Pax` (default) | USTAR plus UTF-8 `path` and `linkpath` records when needed | Decimal overrides, nanosecond precision |
| `.Ustar` | 100-byte name with optional 155-byte prefix; 100-byte link | Octal, nonnegative whole seconds, maximum file size 8 GiB minus 1 |
| `.Gnu` | `K` and `L` LongLink records, no prefix | Octal or base-256, signed whole seconds |

A directory's trailing slash counts toward the limits. The whole-second writers refuse
a nonzero `mtime_nsec`; choose the rounding policy before calling them. `Header.mtime`
is a signed **floor** second. For example, `-0.25` is `mtime: -1, mtime_nsec: 750_000_000`.
A value outside the chosen format fails before the writer appends any part of the entry.

`Writer.with_globals(move globals, opts)` emits one PAX `g` header before the first entry.
Member values that differ get local `x` records. When `opts.validate_paths` is `true` (the
default), a non-empty `Globals.path` is normalized before emitting the `g` header and
compared against members in normalized form; with `validate_paths: false`, it is emitted and
compared verbatim (still subject to `max_path_bytes` and no interior NULs). The reader
resolves `path`, `linkpath`, `size`, `mtime`, `uid`, `gid`, `uname` and `gname` before
checking the effective entry. Local `x` values override global `g` records, which override
fixed header fields; an empty `x` value cancels inheritance of `g` for that key and falls
back to the fixed field. GNU `L`/`K` records override fixed fields when PAX leaves that key
unset (or cleared in `g`), and must agree with any active `x` or `g` value for the same
field: a conflicting PAX (including an empty `x`) and GNU pair is refused as `PaxMalformed`,
because GNU tar and libarchive/bsdtar/Python disagree on which wins. Global path, link and
size defaults are GNU extensions; prefer local records for portable archives.

## Drain every input chunk

```blood
let r = tar.Reader.new()
for chunk in archive_chunks {
    r.push(chunk)
    loop {
        match r.next()? {
            .Entry(h) => begin(h)?,
            .Data { at, len } => consume(r.buffer()[at..at + len])?,
            .EntryEnd => end_member()?,
            .NeedMore | .End => break,
        }
    }
}
r.expect_end()?
```

Here `begin`, `consume` and `end_member` are the caller's callbacks. Every member,
including an empty file, ends with `EntryEnd`. Data offsets are valid until the next
reader mutation. `Reader.fill` lets a source append directly to the carry buffer.
For a seekable plain stream, after `NeedMore`, `skip_data()` returns the unread
payload length and advances the reader by that amount. Seek the source forward by
exactly that many bytes before feeding it again. The reader still consumes alignment.

For explicit directories (type `5`), only the fixed header's `size` field can
describe an allocation limit. The reader validates that field, then ignores it
for payload length and `max_entry_bytes`. A nonzero per-entry (`x`) or global
(`g`) PAX `size` fails with `UnsupportedType`. Accepted directories have zero
payload bytes, so the next block is a header or end marker.

`End` means the reader has seen two complete 512-byte zero blocks. Keep reading the
source through physical EOF. Finalize any outer decoder, drain its remaining output,
then call `expect_end`. Extra zero padding is fine. Nonzero trailing bytes, including
a concatenated archive, fail with `WrongState`. A cut inside an entry or metadata record,
a missing marker, and a single zero block fail with `Truncated`. A failed `next`
poisons the reader. Errors identify the block offset or member size mismatch.

## Choose the namespace checks

The default rejects absolute paths, drive prefixes, NUL, backslashes and every `..`
component in entry and hardlink names. It normalizes repeated separators and `.` and
skips a root directory entry. A symlink can begin with `..` components only up to the
depth of its parent. A `..` after descent is refused. Paths and link text must be UTF-8.

Tracked names fold ASCII case by default (`fold_ascii_case`), as APFS and NTFS do, on
every host. `x/A` and `x/a` are one name, so a symlink `x/A` guards `x/a/...` and
`Foo` after `foo` is a duplicate under `Options.extract()`. Entries keep their stored
spelling. Non-ASCII case and NFC/NFD forms are not unified. Set `fold_ascii_case: false`
only when the destination filesystem is known to be case-sensitive.

- `Options.standard()` tracks names and ancestors across entries. It admits regular
  file updates and forward hardlinks while refusing writes through symlink ancestors.
  It normalizes hardlink targets and refuses hardlinks whose target is a directory.
- `Options.extract()` additionally rejects duplicates, file/directory conflicts and
  hardlinks that do not name a previously admitted file. A child may precede its
  explicit directory. Use descriptor-relative, no-follow filesystem operations too.
- `Members.DirectoryIndex` charges the same path budget but retains only directories
  and symlinks. An extracting caller **must** enforce exclusive leaf creation and
  verify each hardlink source is an existing regular file under a pinned root.
- `Options.raw()` preserves stored paths and root entries for inspection. It skips path
  and link validation. Never use those names directly as extraction paths.

Defaults cap an entry at `2^63 - 1` payload bytes, each extension at 64 KiB, global PAX
bodies at 1 MiB total, each PAX body at 128 records and each path, link or owner field
at 4 KiB. The index admits at most 1,048,576 keys and 64 MiB of key bytes. The caller
controls the size of each input chunk and any aggregate payload budget. The reader
never allocates a payload from a declared size.

The reader also accepts V7 headers and historical signed checksums unless disabled.
It refuses devices, FIFOs, sparse representations and other unsupported types.
Unknown PAX attributes such as extended filesystem attributes are skipped.
