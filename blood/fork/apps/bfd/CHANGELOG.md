# Changelog

## 0.1.5 — 2026-12-15

- Ignore files that are FIFOs or unbounded devices such as `/dev/zero` are skipped instead of hanging.

- `-o`/`--owner` resolves a local macOS account that `/etc/passwd` never lists. The flat
  `/etc/passwd` and `/etc/group` tables are still read first (one read, no subprocess, so Linux
  and `root`/`staff` never pay for one), and only on Darwin, only for a name they miss, does
  `bfd` ask Directory Services: one `/usr/bin/dscl . -read` of that user's `UniqueID`, or of
  that group's `PrimaryGroupID`. A name holding `/` or NUL is never handed to `dscl`, so one
  lookup can only ever name one record.
- A bare `-j 0` stops at 8 workers on macOS instead of every core: APFS serializes metadata
  work, and past eight workers a 16-core Mac contends for the filesystem more than it gains. Linux
  keeps `min(cpus, 32)`, and an explicit `-j N` is still honored exactly on both.

## 0.1.3 — 2026-12-11

- The rest of fd 10.5.2's command line: `--search-path` (an alternative root set, refused
  beside a positional PATH), `--path-separator` (printed separators rewritten, matching untouched),
  `--exact`/`--regex`, `--format` (`{}`, `{/}`, `{//}`, `{.}`, `{/.}`, `{{`/`}}`),
  `--ignore-file` (repeatable, lowest precedence, still read under `-I`), `--no-ignore-parent`,
  `--no-require-git`, `--no-hidden`, `--relative-path`, `--batch-size`, `--hyperlink` (OSC 8
  `file://` links), `--ignore-contain` (`CACHEDIR.TAG` and friends), the `--changed-*` aliases
  (`--newer`/`--change-newer-than`/`--changed-after`, `--older`/`--change-older-than`), and
  `-o`/`--owner` (uid/gid, names from `/etc/passwd` and `/etc/group`, `!` exclusion, a clear
  refusal on Windows).
- `-E`/`--exclude` validates its glob: `bfd -E '[' .` now exits 2 with
  `error parsing glob '[': unclosed character class; missing ']'` instead of reading `[` as a
  literal that excludes nothing.
- `--ignore-file` rules anchor at the directory the search runs from, exactly where fd anchors
  them, so `bfd --ignore-file ig sub` reads `/sub/x.txt` against `sub/x.txt`, and `-I` still
  honors a rule file's `!` whitelist (a `!`-re-included dot-entry is found). `--hyperlink` never
  prints a `./` segment in its URL, and a Windows drive path is `file:///C:/...`, not
  `file://C:/...`.
- New `std.sys.stat_gid` (and `gid_at`/`gid_shift` in `StatLayout`) decode `st_gid` at the same
  per-target offsets as `st_uid`; `walk.IgnoreOpts.no_ignore_parent` lets a caller stop above-root
  rules without losing repository detection, and `GitIgnorePolicy.Always` now marks a non-repository
  walk as rule-active so `--no-require-git` truly applies `.gitignore` anywhere.

## 0.1.2 — 2026-12-11

- A duration no civil date can name is refused, not trapped: `--changed-within 999999999999d` and
  `--changed-before 999999999999d` answer `bfd: '999999999999d' is not a valid date or duration`
  with exit `1`. A cutoff an `i64` of nanoseconds cannot hold saturates at that side
  (`--changed-within 400y` matches every file, as `fd` does), and `std.time.add_days_checked`
  answers `.None` for a shift past the representable days while `add_days` keeps its contract.
- Fractional durations are read as `fd` reads them: `1.5h`, `0.25s` and `1.23456789s` resolve, a
  fractional calendar unit (`1.5d`), a fraction past the last term (`1.5h30m`) and a fraction finer
  than a nanosecond (`0.1ns`) are refused, matching `jiff`.
- A lookaround pattern (`(?!a)`) is refused with exit `2`: `regex: lookaround is not supported, as
  fd refuses it too`. Before, the one assertion this dialect parses quietly matched every entry at
  offset 0, so a filter that looked like a filter filtered nothing. A `(?!` inside a class
  (`[(?!]`) or written as an escaped literal (`\(?!a`) is valid text and compiles as `fd` does.
- A batch records a command that cannot start on its own slot and keeps launching the ones behind
  it, on POSIX and Windows alike, so no slot is ever left as a silent `Exit.Unknown` and one
  missing program no longer hides the results beside it. A slot's error names its program through
  `from_utf8_lossy`, so the bytes `os_word` carries never leave `std.sys` inside a public `str`.
- `bfd` prints the one OS message table `std.sys.IoKind.message` owns, so a failed `ELOOP` reads as
  the host's own text (`Too many levels of symbolic links`) instead of the wrong hardcoded errno 40
  on macOS, and `Other` follows the canonical errno rows.
- A name that is not UTF-8 is now searched and printed instead of dropped: literal, glob and
  regex patterns read the entry's own bytes (`regex.find_bytes`, a new byte glob in
  `pkg/walk/glob.blood`), so `bfd .`, `bfd '^'`, `bfd -g '*.txt'` and `bfd -p .` all find a raw
  `0xff` name and print it losslessly.
- `-x`/`-X` hand a child the path's own bytes instead of refusing it: every word is built as
  bytes and run through the new `std.sys.RawCommand` by `std.sys.run_bytes_batch`, so a child can
  open, echo or test the file it names and no `str` ever holds a name that is not UTF-8.
- `-x` runs results across `-j` workers instead of one at a time (64 × `sleep 0.05` costs one sleep
  per wave: 0.42 s at `-j 8`, 3.35 s at `-j 1`), forwards each wave's outputs in result order so
  the bytes match `-j 1` exactly, and never interleaves two children inside a line.
- New `std.sys.run_bytes_batch(cmds: Vec<RawCommand>, width)`: `run_batch`'s window answering each
  child's raw stdout and stderr (`BytesOutput.stderr` is new too) for a command whose words are OS
  bytes (`RawCommand`), with one shared window behind `run_batch`, `run_batch_each` and it, so a
  caller forwarding output pays no UTF-8 decode. A command that cannot start is that slot's own
  answer (`BytesOutput.spawn`) while the wave's running children finish and print; no child is
  killed for a sibling's failed launch.
- A flag left waiting for its value is refused instead of dropped: `-e`, `-E`, `-S` and every
  long flag that takes a value answer `a value is required for '--size <size>' but none was
  supplied` with exit `2`, and a flag word where the value belongs refuses the same way.
- New `fd 10.5.2` flags: `--base-directory`/`-C` (no `chdir`; an explicit `.` keeps its `./`),
  `--and PATTERN`, `--no-ignore-vcs`, `--show-errors` and `-l`/`--list-details` (the batch
  `ls -l -h`, refused beside `-x`/`-X`).
- Walk diagnostics are quiet by default like `fd`: an unreadable subdirectory, a broken ignore file
  and the depth limit are reported only with `--show-errors`; a failed root is always reported.
- `-i` folds full Unicode case for a literal pattern (`CAFÉ` finds `café.txt`, `Ké` finds the
  Kelvin-signed `Ké`, `sé` the long-s one); `-g` and regex keep ASCII folding.
- `-L` detects a symlink loop and never prints the looping symlink as a result, matching `fd`;
  `--show-errors` names it (`File system loop found: ... points to an ancestor`).
- `{.}`/`{/.}` of a name whose stem is the current-directory component (`..dots`) answer `""`, as
  `fd` does, and never `.`.
- The walk's depth cap moves from 256 to `walk.MAX_DEPTH` 4096: a raw walk descends through open
  descriptors, so depth costs it no path length.
- A bad flag value is named in the error line, from the parser's own text and from the decoder's:
  `-d abc` says `invalid value 'abc' for '--max-depth <depth>'`, `-S 10x` says
  `invalid value '10x' for '--size'`, and an unknown flag says `unexpected argument ... found`.
- `-l`/`--list-details` runs the batch `ls -l -h -d`, so a directory is listed as itself: one row
  per matched entry, no duplicated children, no `total N` header, and a `chmod 000` directory
  beside a readable one no longer fails the run (`fd` exits 0 there too).
- Stacked `-x` commands run in command-line order for each result with that result's output
  buffered together, as `fd 10.5.2` documents, instead of one whole pass per command; a command
  that fails stops that result's later commands (exit 1) without touching its siblings; and `-0`
  beside `-x` is accepted and ignored (`fd` accepts it), never NUL-terminating a child's argv.
- **Unicode patterns:** `\w` and `\d` match the Unicode properties (`café`, `αβγ`, `１２３`),
  and `-i` folds whole negated classes: `\D`, `\W` and `\S` agree with `fd 10.5.2`'s regex
  crate instead of falling back to ASCII byte classes.
- **`-t x`:** asks the current user's effective access (`faccessat(AT_EACCESS)`), so a file whose
  only execute bit belongs to a group/other class this owner cannot use is not executable here,
  as `fd` reports; Windows keeps the `PATHEXT` table.
- **Malformed `-g` globs:** an unclosed class, invalid range or unopened alternate group is
  refused up front with `fd`'s reason (`bfd: error parsing glob '[': unclosed character class;
  missing ']'`) and exit 1, instead of silently matching nothing.
## 0.1.1 — 2026-12-10

- Replaced the `-j 1` serial walker with a zero-allocation `openat` / `DirCursor` engine (1.53×–2.10× faster than `fd -j 1`), closing descriptors cleanly on early stop and evicting open ancestors on `EMFILE`.
- Run cheap kind, `-e`, and pattern filters before `fstatat`/`opendir` metadata probes (`-S`, `--changed-*`, `-t e`, `-t x`).
- Per-worker lock-free 64 KiB stdout batching when uncapped (no global mutex per result).
- Full `fd 10.5.2` parity for `-p`/`--full-path` (matches absolute path) and `-t`/`--type` (`file`, `directory`, `symlink`, `empty`, `executable`, `socket`, `pipe`, `block-device`, `char-device`).
- Refuse non-UTF-8 paths in `-x`/`-X` instead of passing lossy `U+FFFD` paths to child commands; raised default worker cap to 32.
- Fixed a Unicode panic in `pkg/walk` when folding non-ASCII ignore rules; migrated `--self-update` onto the shared self-update argument parser.

## 0.1.0 — 2026-12-10

First release. `bfd` is a file finder in 100% Blood, with `fd`'s command line.

- **2.4–2.9× faster and under 0.5× the resident memory of `fd 10.5.2`** across the release
  benchmark trees, with identical result sets verified before timing.
- **Full flag parity with `fd`**: smart case, literal, glob and regex patterns, `-t` types,
  `-d`/`--min-depth`/`--exact-depth`, the `.fdignore`/`.ignore`/`.gitignore` tiers,
  `-E` excludes, `--prune`, `--one-file-system`, `-0`, `-a`, `--strip-cwd-prefix`, colour,
  and quiet/has-results modes.
- `-t` accepts every `fd 10.5.2` spelling (`file`, `directory`, `dir`, `symlink`, `executable`,
  `empty`, `socket`, `pipe`, `block-device`, `char-device`); the four special kinds are read from
  `st_mode`, the one fact no dirent `d_type` carries.
- `-p` matches the absolute path (`$PWD/rel`), exactly as `fd 10.5.2` does, while the record still
  prints its own prefix; the root's absolute prefix is resolved once, never per entry.
- Every cheap filter (kind, `-e`, the pattern) runs before any `fstatat`/`opendir`, so `-S`,
  `-t x`, `-t e` and `--changed-*` probe only entries that could still match.
- An uncapped parallel search takes no lock per result: each worker formats into its own 64 KiB
  buffer, and only the flush takes the writer's mutex (`--max-results` and `-q` keep the shared
  ticket counter).
- `-x`/`-X` refuse a path that is not UTF-8 with a diagnostic and exit `1`, instead of handing the
  child a `U+FFFD` stand-in that could name a different file.
- `-j 0` asks for every CPU up to the walker's own 32-worker cap.
- `-S`/`--size` selects files by length, with `+`/`-` bounds and unit suffixes.
- `--changed-within` and `--changed-before` select by modification time.
- `-x`/`--exec` runs a command per result; `-X`/`--exec-batch` runs it once over the whole set.
- `--self-update` replaces the running binary with the latest release build.
- Native builds for macOS (`aarch64`), Linux (`x86_64`, `x86_64` baseline, `aarch64`) and
  Windows (`x86_64`).
