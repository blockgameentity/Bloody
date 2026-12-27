# bdu

Fast, pure-Blood interactive and scriptable disk usage analyzer (`0` `unsafe`, `0` `.copy()`, `0` C files in `apps/bdu/`).

Its interactive TUI links `pkg/terminal` (zero C sources: POSIX host wait/wake/size and
abnormal-exit cleanup live in `std/rt/term_exit/` (including `host.blood`); Windows calls
`kernel32` directly with `std/rt/term_exit/win_exit.blood`), and directory walking uses `pkg/walk` (zero
C sources; binds Darwin's `getattrlistbulk` syscall on macOS). The scan, reports and exports are
pure Blood.

## Highlights

- **Interactive async streaming TUI:** Paints immediately before any filesystem call finishes, streams live byte/file/dir counters during scanning, surfaces paths wedged in the kernel after 2 seconds, and exits cleanly within 12 ms on `q` / `Esc` even when a worker is blocked in `openat`.
- **Safe deletion:** Interactive delete (`d`, disabled under `-r` / `--read-only`) traverses the parent chain with `O_NOFOLLOW` `DirFd` handles (`open_dir_at_nofollow_bytes` + `remove_tree_at_bytes`), refuses root deletion, and requires explicit `[y]` confirmation.
- **Native batched kernel scan:** Uses batched `getattrlistbulk(2)` on macOS (eliminating per-entry `fstatat` `proc_fdlock` contention across 18+ cores) and `getdents64` + `statx(AT_STATX_DONT_SYNC)` (each entry statted once, in its parent, so a mount's real identity is known before descent) on Linux, over lock-free per-worker LIFO stacks and shallow-half work stealing up to 32 workers. A single huge directory — a million files in one folder — fans its one-stat-per-entry loop out to four stat helpers at record boundaries of the chunk just read, so its wall time falls with the cores instead of staying on one thread (`~2.0 s -> ~0.85 s` for 1M files on the same box as `du`'s `2.4 s`).
- **Hardlink & mount awareness:** Deduplicates hardlinks by `(dev, ino)`, charging each inode once to the lowest common ancestor of its names so totals never depend on scan order; the root-to-parent `(dev, ino)` chain rides in each `DirJob` (so a worker that steals a job still sees ancestors it never walked), a bind mount of the scan root inside itself repeats an ancestor and is skipped rather than counted twice (no `-L` needed), and symlink cycles terminate the same way; supports `-x` / `--one-file-system`, `--exclude-caches` (`CACHEDIR.TAG`: the cache directory itself and the tag are left out, and nothing below is walked), `--exclude-kernfs` (`/proc`, `/sys`, `/dev`), and repeatable `-E` / `--exclude GLOB`.
- **Script & `ncdu` interop:** `--json`, `--tree`, `--flat`, `--by-ext`, `--paths-only`, `-0` / `--print0`, plus `ncdu` JSON v1 export (`-o`) and import (`-f`).

## Run

Install it with `brew install anomalyco/tap/bdu`, `yay -S bdu-bin` on Arch, or an archive from
[Anomaly Releases](https://anoma.ly/release/bdu/cli/stable.json), then:

```sh
bdu [OPTIONS] [PATH...]
```

Every operand is scanned in order; hardlinked inodes and already-walked directories are shared
across operands, so `bdu . sub` and `bdu sub .` count each file once, exactly like GNU `du`.
A file operand names an inode directly, so `bdu f f` and `bdu a/x b/y` print the first name once
(unless `-l` asks for every name).

## Options

| Flag | Description |
|---|---|
| `--top N` | Show top `N` entries (default `20`; unlimited for `--tree` / `--paths-only` / `-0`) |
| `--json` | Emit compact structured JSON summary |
| `--by-ext` | Breakdown by file extension; on its own it prints only that table |
| `--flat` | Single ranked list of directories and files |
| `--tree` | Indented tree with subcell Unicode bars |
| `-d, --max-depth N` | Limit output depth to `N` levels |
| `--min-bytes SIZE` | Only show entries `>= SIZE` (e.g. `10M`, `1.5G`) |
| `-a, --apparent` | Use apparent file sizes instead of disk blocks (dust-style; unlike GNU `du -a/--all`, it does not list every file) |
| `--si` | Format sizes using base-1000 SI units |
| `-s, --summarize` | Print one total line per path (GNU `du` line format) |
| `-c, --total` | Add a grand total line after the per-path lines |
| `-H, --dereference-args` | Follow symlinks listed on the command line only (last of `-H`/`-L`/`-P` wins) |
| `-L, --dereference` | Follow symlinks everywhere, including inner symlinked directories (cycles are skipped; last of `-H`/`-L`/`-P` wins) |
| `-P, --no-dereference` | Do not follow any symlinks (default; last of `-H`/`-L`/`-P` wins) |
| `-S, --separate-dirs` | For directories do not include size of subdirectories (GNU `du` line format) |
| `--inodes` | List inode usage counts instead of block sizes (GNU `du` line format; deduplicated unless `-l`) |
| `--time` | Show newest modification time (`YYYY-MM-DD HH:MM`, local time) per directory or subtree (GNU `du` line format) |
| `-l, --count-links` | Count every hard-linked name instead of once per inode (including duplicate `-L` targets) |
| `-b` | Apparent bytes with block size 1 (like `du -b`) |
| `-k` | Print 1 KiB blocks (GNU `du` default unit) |
| `-m` | Print 1 MiB blocks |
| `-B, --block-size SIZE` | Scale sizes by `SIZE` before printing (GNU `du -B`; `K`/`KiB` = 1024, `KB` = 1000) |
| `-h, --human-readable` | Human sizes (like `du -h`); on its own it prints the ranked view, not the TUI |
| `-t, --threshold SIZE` | Only print entries `>= SIZE` (or `<= \|SIZE\|` if negative, excluding `-0`; `--tree` always keeps the root and `-o` exports unfiltered) |
| `--sort size\|name\|count` | Order ranked rows by size, name, or item count |
| `--paths-only` | Print matching paths only (largest first) |
| `-0, --print0` | NUL-delimited paths (implies `--paths-only`) |
| `-j, --threads N` | Worker threads for parallel scan (`0` = auto) |
| `-E, --exclude GLOB` | Exclude entries matching `GLOB` (repeatable) |
| `--exclude-caches` | Leave out directories containing `CACHEDIR.TAG` (and the tag) entirely |
| `--exclude-kernfs` | Skip virtual kernel filesystems (`/proc`, `/sys`, `/dev`) |
| `-x, --one-file-system` | Do not cross filesystem boundaries |
| `-o, --export-json FILE` | Export `ncdu` JSON v1 (`-` for stdout) |
| `-f, --import-file FILE` | Import `ncdu` JSON v1 (`-` for stdin) |
| `-r, --read-only` | Disable delete in interactive TUI |
| `--no-tui` | Force non-interactive output even on a TTY |

### Sizes, links, and JSON

- A single `(dev, ino)` is counted once. Its bytes go into the totals of the lowest common
  ancestor of the directories that name it, so sibling directories sharing an inode each keep
  only their own blocks; the file row that shows the bytes is the name a serial depth-first walk
  reaches first, and every other name shows `0`. `-l`/`--count-links` counts each name instead.
- `-L` descends inner symlinked directories too. Without `-l` a directory target is counted
  once by `(dev, ino)`, and so is a file reached through a symlink (even when the file's link
  count is 1); with `-l` each name is counted again. A target that would revisit an ancestor is
  always skipped, so symlink cycles terminate cleanly.
- A file operand shares one inode set with the directories scanned after it, so `bdu a/x b` with
  `b/y` hardlinked to `a/x` counts that inode once, exactly like `du`.
- `-a, --apparent` follows `dust` and switches to apparent byte sizes; unlike GNU `du -a`/`--all`,
  it does not list individual files.
- `-H, --dereference-args` follows only symlink operands on the command line (leaving inner
  symlinks unfollowed), and `-P, --no-dereference` is the default; when combined with `-L`, the
  last flag wins.
- `-s`, `-c`, `-k`, `-m`, `-b`, `-B`, `-S`, `--inodes`, and `--time` print GNU `du` line format,
  rounding up to whole blocks; `-b` implies apparent size at block size 1, `-B SIZE` scales
  whatever size the row carries (`-B1` is allocated bytes, `-B1K` kibibytes, `-B1KB` kilobytes),
  `-S` counts each directory's own entry plus direct non-directory files (and limits `--time` to
  those entries) while `-c`'s `total` still covers the full subtree, `--inodes` prints raw inode
  counts (or compact human counts with `-h`/`--si`) with hardlink deduplication unless `-l` is set,
  `--time` inserts a tab-separated `YYYY-MM-DD HH:MM` local modification timestamp, and
  `-t`/`--threshold` drops per-path rows below `SIZE` (or above `|SIZE|` when negative), leaving `-c`'s total unfiltered. `-h` switches those lines to `du -h`'s compact `4.0K` /
  `1.2G` sizes, and `bdu -sh dir` prints one line on stdout.
- `--exclude-caches` is decided in the parent directory: a directory carrying `CACHEDIR.TAG` is
  excluded itself, its tag is never listed, and nothing inside it is walked, so neither adds to
  any total.
- Every `DirJob` carries its whole root-to-parent `(dev, ino)` chain, so a worker that steals a
  directory still checks the ancestors it never walked. A directory whose identity is one of its
  own ancestors — a bind mount of the scan root inside itself — is skipped without `-L`, exactly
  like a symlink cycle.
- `--json` is always valid RFC 8259 UTF-8 and parses with `jq`: a name it cannot carry becomes
  U+FFFD in `"name"` / `"path"`, and that same entry gains `"name_raw_hex"` / `"path_raw_hex"`
  (lowercase hex of the exact bytes) so two files whose lossy names collide stay distinct and
  reversible. A scan root whose bytes are not UTF-8 does the same with `"root_raw_hex"`.
  `--paths-only` and `-0` keep the exact original bytes.
- `-o` writes a name as the exact bytes the filesystem holds, the way `ncdu 2.9.2` writes one:
  only JSON syntax is escaped (`"`, `\`, and control bytes as `\u00XX`), so bytes `0x80..0xff`
  appear raw and a valid UTF-8 name is byte-for-byte unchanged. The export round-trips through
  `bdu -f` and `ncdu -f` with the original names.
- `--json` carries `"total_entries"` (how many rows the uncapped `entries` view has) and
  `"truncated": true` whenever `--top` cut rows away, so a script can tell a complete list from
  its first twenty.
- `--json` always prints one JSON document: a scan root that cannot be opened answers
  `"error"` with zero counts and exits `1`, so stdout still parses.
- The `-f` importer reads an `ncdu` 2.9 export whose names are not UTF-8 (ncdu writes raw
  bytes): names are kept as bytes for `--paths-only` and escaped or replaced for display and
  `--json`, instead of failing the whole import with `ncdu parse error: str`. An import is
  capped at 256 MiB and refused at byte 0 unless it starts with `[`, so an endless stream fails
  instead of exhausting memory.

## Interactive TUI Keys

- `j` / `k` or `Up` / `Down` — move selection
- `Enter` / `l` / `Right` — open directory
- `h` / `Backspace` / `Left` — parent directory (climbs up to `/`)
- `s` / `A` / `n` / `C` — sort by disk size, apparent size, name, or item count
- `a` / `t` — toggle apparent size / directories-first
- `g` — cycle heat bar / percent view
- `/` — live substring filter (`Enter` keep, `Esc` clear)
- `d` — delete selected entry (`y` to confirm; disabled under `-r`, and refused when the
  terminal is too small to paint the confirmation, so `y` never confirms a prompt nobody saw)
- `r` — rescan current tree
- `?` / `q` / `Esc` — toggle help / quit
