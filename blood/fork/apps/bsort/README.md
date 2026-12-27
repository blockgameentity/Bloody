# bsort

A Blood sort for C-locale text and binary records (declares `sysctl` via FFI in `package.blood` for memory-budget probing). Sort by fields or byte offsets,
compare numbers and versions, check order, merge sorted inputs, and sort files larger
than memory. `-o` can name an input, including through a hard link or symlink.

## Install

```sh
brew install anomalyco/tap/bsort      # macOS and Linux
yay -S bsort-bin                      # Arch Linux
bsort --version
```

Release archives for macOS arm64, Linux arm64, Linux x86-64 (`linux-x64` needs AVX2,
`linux-x64-baseline` runs anywhere), and Windows x86-64 are listed in
https://anoma.ly/release/bsort/cli/stable.json.

## Run

```sh
bsort names.txt                     # byte order
bsort -n -k2,2 scores.txt           # numeric, by field 2
bsort -t, -k3,3r data.csv           # comma fields, third field descending
bsort -u -f words.txt               # fold case, drop duplicates
bsort -c sorted.txt; echo $?        # 0 sorted, 1 not sorted
sort -m a.txt b.txt | bsort -m -    # merge already sorted input
bsort -S 64M -T /var/tmp big.log    # spill to a directory of your choosing
```

With no `FILE`, or when `FILE` is `-`, standard input is read.

## Options

| Flag | Description |
|---|---|
| `-b`, `--ignore-leading-blanks` | Ignore leading blanks |
| `-d`, `--dictionary-order` | Consider only blanks and alphanumerics |
| `-f`, `--ignore-case` | Fold lower case to upper case |
| `-g`, `--general-numeric-sort` | Compare by general numeric value |
| `-h`, `--human-numeric-sort` | Compare human-readable numbers (`2K`, `1G`) |
| `-i`, `--ignore-nonprinting` | Consider only printable characters |
| `-M`, `--month-sort` | `JAN` … `DEC` order |
| `-n`, `--numeric-sort` | Compare by string numeric value |
| `-R`, `--random-sort` | Shuffle, but group identical keys together |
| `--sort=WORD` | `general-numeric`, `human-numeric`, `month`, `numeric`, `random`, `version` |
| `-r`, `--reverse` | Reverse the result of comparisons |
| `-V`, `--version-sort` | Natural sort of version numbers inside text |
| `-c`, `--check`, `--check=diagnose-first` | Check whether the input is sorted and report the first bad line; do not sort |
| `-C`, `--check=quiet`, `--check=silent` | The same, without reporting the first bad line |
| `-k`, `--key=KEYDEF` | Sort via a key: `F[.C][OPTS][,F[.C][OPTS]]` |
| `-m`, `--merge` | Merge already sorted files; do not sort |
| `-o`, `--output=FILE` | Write the result to `FILE` |
| `-s`, `--stable` | Stabilise by disabling the last-resort comparison |
| `-S`, `--buffer-size=SIZE` | Run buffer size (KiB by default, `b` for bytes, `%` for a share of memory) |
| `-t`, `--field-separator=SEP` | Field separator instead of the blank transition |
| `-T`, `--temporary-directory=DIR` | Directory for temporaries, not `TMPDIR` or `/tmp` |
| `-u`, `--unique` | Output only the first of each equal run |
| `-z`, `--zero-terminated` | NUL line delimiter, not newline |
| `--parallel=N` | Request up to `N` workers (bounded by task pool width, up to 64) |
| `--batch-size=N` | Merge at most `N` inputs at once |
| `--help` / `--version` | Help and version |

A key with no local modifier inherits every global ordering flag; a key with any local modifier
(`b`, `d`, `f`, `g`, `h`, `i`, `M`, `n`, `R`, `r`, `V`) inherits nothing, exactly as GNU
`sort` reads it. Long options resolve by unambiguous prefix.

## How it sorts

- **Index the bytes once.** Each record gets a 16-byte entry: a sortable 64-bit prefix and a
  32-bit offset and length. The offset doubles as the stable input rank. Large regular inputs
  can be mapped read-only. A run never needs a 32-bit offset outside its window.
- **Keep ordered runs intact.** For parallel byte sorts without `-u`, compare neighboring
  entries across and within stripes. Equal prefixes need a full record comparison. An
  ordered run goes straight to the output, including a final delimiter if one is missing.
- **Partition by the first differing bits.** Workers build delimiter-aligned stripes, then
  exchange contiguous ranges of buckets. They sort those ranges independently, alternating
  two index buffers. A shared log or package prefix can be skipped in parallel. The original
  bytes decide collisions. When a large bucket ties exactly on a field, workers reuse the
  same index space for the next field. A shared prefix alone never skips a key.
- **Keep equal keys together.** `-s` and `-u` suppress the last resort. `-u` keeps the first
  occurrence even when equal records arrive through different runs. Workers gather output
  in bounded tiles. One writer drains those tiles in key order.
- **Spill before the index gets too large.** The run budget accounts for data and metadata.
  Both default runs and explicit `-S` charge the two 16-byte index planes (32 bytes per
  line). Without `-S` the working window stays capped at 512 MiB, shrinking to half of
  host-reported available RAM (a quarter when only total RAM is reported) down to 8 MiB on
  low-memory hosts once worst-case charged work exceeds 8 MiB; Linux cgroup limits are not
  yet read. An explicit `-S` is honored up to three quarters of host-reported RAM (with an
  8 MiB cap floor) and at most 4 GiB minus 64 KiB so offsets stay in 32 bits; when host RAM
  is unknown, default uses 512 MiB and `-S` uses the 4 GiB minus 64 KiB ceiling. Buffered
  streaming runs round the RAM cap down to a power of two (at most 2 GiB) so buffer
  doubling stays within it. The setting is a buffer target, not an
  RSS limit: runtime, I/O buffers and unusually long records also need space. A record
  larger than the window can pass through as its own run. With the default budget a
  read-only map can also hold one oversized record and its neighbors: the other data
  and index must fit the window, with at most 32,768 records and 32-bit offsets.
- **Merge with one refill buffer per input.** A tournament caches the primary word of
  each head. It replays only the winner's path after a write. `--batch-size` limits fan-in;
  repeated `-T` options spread temporary files across the directories in turn.
- **Delay truncation.** An ordinary sort finishes reading original inputs before writing
  `-o`. For a merge that reads its own destination, `bsort` stages the result and copies
  it back through the original path, preserving the inode, links and permissions.
- **Check in one pass.** `-c` and `-C` retain the previous record and the unfinished tail
  across reads, stopping at the first disorder. `-cu` requires strictly increasing keys.

## Compatibility

Byte collation and ASCII character classes follow `LC_ALL=C`. `-n` compares arbitrary-length
decimal strings; `-g` targets GNU sort on x86-64 Linux, including extended precision,
hexadecimal floats, infinities and signed NaNs. `-V` compares version numbers, dotfiles,
tildes and suffixes. Raw data can contain any byte, including NUL in newline mode.

The supported options are listed above. Locale-specific collation, obsolete `+POS` key
syntax and GNU's `--debug`, `--compress-program`, `--random-source` and `--files0-from`
are outside this interface. Paths use the UTF-8 filesystem API. `-R` uses a per-run seed.

Exit status: `0` sorted or already in order; `1` a failed order check or an invalid
`--sort=WORD` / `--check=WORD` choice; `2` other usage and I/O failures. On POSIX a closed stdout pipe
raises `SIGPIPE` after temporary cleanup, or exits `2` if the caller ignored the signal.
