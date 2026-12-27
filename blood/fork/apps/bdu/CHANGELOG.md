# Changelog

All notable changes to `bdu` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.3 — 2026-12-15

- GNU du parity: an unreadable directory operand prints `0\tdir`, `--si` works with `-s`, a negative `-t` is handled, and `-s` with `-d` is refused.

### Fixed

- **Non-UTF-8 names in machine output:** `-o` now writes each name as the exact bytes the
  filesystem holds, like `ncdu 2.9.2` (only JSON syntax escaped; `0x80..0xff` raw, valid UTF-8
  unchanged), so two files named `bad\xff\xfe` and `bad\xef\xbf\xbd\xef\xbf\xbd` no longer export
  as one name. `--json` stays valid RFC 8259 and identifies such an entry with
  `"name_raw_hex"` / `"path_raw_hex"` (and `"root_raw_hex"` for a non-UTF-8 root), so the two
  files stay distinct for `jq` and recoverable byte for byte.
- **Multiple operands:** `bdu dir1 dir2` (and overlapping operands such as `bdu . sub`) now scan
  every path against one shared hardlink, seen-directory and seen-inode set, so no file or folder
  is counted twice (matching GNU `du` in either operand order); a file operand enters its own
  `(dev, ino)` before a later operand is scanned, so `bdu -sc d d/f` counts `d/f` once.
- **Hardlink attribution:** a deduplicated `(dev, ino)` now contributes its bytes to the lowest
  common ancestor of all the directories that name it, not to whichever name the walk saw first.
  Four sibling directories sharing `d/f` each keep their own 4 KiB block instead of one 8 KiB row
  and three empty ones, and the root total is unchanged. The lexicographically smallest root-to-leaf
  directory-entry ordinal path (a recursive preorder where each subdirectory sits at its entry
  ordinal) stays the row that displays the file. Deleting the charged name re-charges the survivors'
  LCA.
- **Exit codes:** a missing/unreadable operand or a failed stdout write (full disk, closed pipe)
  exits **1** like GNU `du`; only a bad command line exits 2.
- **Single-child collapse:** the ranked "Largest directories" view keeps the surviving row's own
  size and item count, so the number printed always describes the path printed.
- **Symlink roots:** a symlink operand no longer prints an empty "Largest files:" section; symlinks
  have their own section.
- **CLI errors:** refused command lines now quote the exact flag or value (from the shared `cli`
  parser, plus `--sort`, `-k`/`-m`, `-b` conflicts) instead of "invalid arguments".
- **`-L` inner symlinks:** inner symlinked directories are now descended, deduplicated by
  `(dev, ino)` unless `-l`, and guarded by an ancestor stack so cycles terminate cleanly (also
  for `DT_UNKNOWN` entries, without `ELOOP`). File symlinks to one `nlink == 1` inode
  (two links to a file, or a file plus a link to it) count once unless `-l`.
- **`-L` cost:** the dereference visited-set grows by load factor instead of doubling on every
  directory (a 50-directory `-L` scan used ~17 GiB), and `-L` sessions now take the same
  single-worker clamp in the TUI as on the CLI, so the per-worker cycle guards stay sound.
- **`-l` overlaps:** `bdu -s -l . sub` now prints both operands, and a flattened walk of a wider
  operand no longer re-emits files an earlier operand already paid for.
- **File operands:** `bdu f f` and hardlinked `bdu a/x b/y` count the inode once unless `-l`,
  and a file operand shares one seen set with directory hardlinks, so `bdu a/x b` (with `b/y`
  hardlinked to `a/x`) counts the inode once and `b`'s file/item totals drop with its bytes.
- **Hardlink delete:** deleting a non-owner name updates item counts, and the displaced first
  occurrence stays in the hand-off chain so deleting the credited owner moves the bytes.
- **ncdu export:** every hardlink entry carries its real size, so `-o` → `-f` never loses bytes
  when a non-owner is written first.
- **`--sort name|count`:** streaming summary mode keeps every file before ranking, so it matches
  the tree view instead of truncating to the size-capped top N first.
- **Multiple operands with a bad root:** `bdu -s dir nope` prints `dir`, names `nope` on stderr
  (`cannot access ...`) and exits 1, as GNU `du` does, instead of aborting with empty stdout.
- **`--json --top 0`:** `"total_entries"` reports the rows the view hid (the streaming summary now
  counts file rows independently of the `--top` cap) rather than 0.
- **`--json --tree`:** lists every entry, since `--tree` is the unlimited view; only an explicit
  `--top N` caps it, and `"truncated"` says so.
- **ncdu `progver`:** `-o` states `VERSION_TRIPLE` (the same string `--version` prints) instead of
  a hardcoded `0.1.0`.

### Changed

- **`-h` is `du`'s `--human-readable`**, not help: `bdu -h dir` prints the ranked view on stdout
  instead of the TUI and `bdu -sh dir` prints `du -h`'s compact sizes (`1.9G`). The help page moved
  to `--help` alone.
- **`--by-ext` on its own prints only the extension table**, so `bdu --by-ext . | head` shows
  extensions instead of the ranked sections; with an explicit `--top`/`--flat`/`-d` the sections
  stay.
- **`--exclude-caches` matches the tag's contract**: the cache directory itself and its
  `CACHEDIR.TAG` are left out of totals and listing, and nothing inside is walked.
- **`--json` reports a cut**: `"total_entries"` names the rows the uncapped `entries` view has and
  `"truncated": true` appears whenever `--top` hid some.
- **Cycle guard without `-L`**: every entry is statted once in its parent (a mount's dirent names
  the covered inode, not the mounted root's), and the root-to-parent `(dev, ino)` chain rides in
  each `DirJob`, so a bind mount of any ancestor is skipped instead of double-counted — including
  by a worker that stole the job and never walked those ancestors.
- **TUI names are escaped**: control bytes paint as `\n`, `\r`, `\x1b` and invalid UTF-8 as U+FFFD,
  so `nl\nfake.txt` and `nlfake.txt` never look identical; the `[read-only]`/`[snapshot]` badge
  keeps its place on the right and the path is shortened around it.
- **Delete confirmation needs a terminal that can paint it**: `d`/`y` are refused below 46x9, and a
  resize that hides the modal between the two keys refuses too.
- **`-f` reads non-UTF-8 ncdu exports**: ncdu 2.9 writes raw name bytes; they are kept as bytes
  for `--paths-only` and escaped/replaced for display and `--json` instead of failing with
  `ncdu parse error: str`. A non-UTF-8 root name is bytes too: `"root"` is always valid UTF-8.
- **`-f` cannot be fed an endless stream**: a leading byte that cannot start an export (a NUL from
  `/dev/zero`) is refused at byte 0, and an import larger than 256 MiB is refused from its size,
  instead of slurping until the allocator traps.
- **`--json` always answers JSON**: a scan root that cannot be opened (permissions, missing) prints
  a complete document carrying `"error"` and the zero counts, and exits `1`, instead of leaving
  stdout empty.

### Performance

- **One huge directory now uses every core**: the chunk just read is split at record boundaries
  across four stat helpers, so a 1M-file flat directory scans in `~0.85 s` instead of `~2.0 s` on
  the box where `du` takes `2.4 s` (`dust` 3.7 s, `dua` 11.2 s), at `8.6 MB` peak RSS.
- **500k files across 500 directories: `0.13 s` at `4 MB` peak RSS** (`du` 0.9-1.1 s, `dust` 0.26 s
  at 74 MB), and `/usr` in `0.04 s` against `du`'s `0.30 s`.

### Added

- GNU `du`-compatible flags: `-s`/`--summarize`, `-c`/`--total`, `-L`/`--dereference`,
  `-l`/`--count-links`, `-b`, `-k`, `-m`, `-t`/`--threshold SIZE`, `-B`/`--block-size SIZE`
  (`1`, `4096`, `K`/`KiB` = 1024, `KB` = 1000, up through `P`, refused when it names no valid
  size), and `--sort size|name|count`.

## 0.1.0 — 2026-12-10

First public release: a fast, pure-Blood interactive and scriptable disk-usage analyzer (`0`
`unsafe`, `0` `.copy()`, no C files in `apps/bdu/`).

### Added

- Interactive streaming TUI that paints before any filesystem call finishes, streams live
  byte/file/directory counters, surfaces paths wedged in the kernel after two seconds, and quits
  within milliseconds on `q`/`Esc` even with a worker blocked in `openat`.
- Safe deletion (`d`, disabled by `-r`/`--read-only`) over `O_NOFOLLOW` directory handles, refusing
  the root and requiring an explicit confirmation.
- Batched kernel scan: `getattrlistbulk(2)` on macOS and `getdents64` + `statx` (each entry
  statted once, in its parent) on Linux, over lock-free per-worker stacks with shallow-half work
  stealing.
- Hardlink deduplication by `(dev, ino)`, `-x`/`--one-file-system`, `--exclude-caches`
  (`CACHEDIR.TAG`), `--exclude-kernfs`, and repeatable `-E`/`--exclude GLOB`.
- Script and `ncdu` interop: `--json`, `--tree`, `--flat`, `--by-ext`, `--paths-only`,
  `-0`/`--print0`, and `ncdu` JSON v1 export (`-o`) and import (`-f`).
- Raw non-UTF-8 path bytes preserved end to end, including a root given on the command line.
- `--self-update` (with `--check`, `--version X.Y.Z` and `--allow-downgrade`): SHA-256-verified
  replacement from the release channel after a `--version` health check, a lock against concurrent
  runs, and a refusal (exit `2`) instead of clobbering a package-manager install.
- `bdu 0.1.0` for `-V`/`--version`, and a `--help` page that lists every flag.

### Notes

- The shared self-update argument pre-scan decides whether argv asks for
  `--self-update` at all (stepping over every option that takes a value, `--top 5`, `-o
  report.json`, `-aj 4`, and honouring `--`), and its strict parser reads the update flags, so
  `-o --self-update` keeps writing a file named `--self-update`. The positional walk reads the
  same value-option tables, so it cannot drift from the flag scan and still keeps raw OS bytes.
- `--self-update` reads its channel from `<TOOL>_RELEASE_URL` and its install directory from
  `<TOOL>_INSTALL_DIR`, where `<TOOL>` is the program name upper-cased with `-` written as `_`
  (`BDU_RELEASE_URL`).
