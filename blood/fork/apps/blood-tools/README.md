# blood-tools

Adoption switcher for the Blood CLI suite (`bgrep`, `bfd`, `bdu`, `bjq`, `bawk`). Installs safe
`PATH` shims or interactive shell aliases so everyday Unix commands (`rg`, `fd`, `du`, `jq`, `awk`)
route to their Blood replacements with automatic fallback (`0` `unsafe`).

## Why `PATH` shims work for coding agents

Shell aliases only expand inside interactive human shells. Coding agents, editor integrations, CI
jobs, and scripts spawn non-interactive subprocesses (`sh -c`, `execve`) that resolve commands
through `PATH`.

`blood-tools shim` writes tiny POSIX `/bin/sh` wrappers into `~/.blood/shims`. Once that directory
sits first on `PATH`, every agent tool call (`rg`, `fd`, and optionally `du`, `jq`, and `awk`) uses
the Blood drop-in automatically with zero system-prompt instructions.

## Quick start

Install the suite with Homebrew (`brew install anomalyco/tap/blood-tools`, which pulls in every
tool), the AUR (`yay -S blood-tools-bin` plus the tools' `-bin` packages), or an archive from
[Anomaly Releases](https://anoma.ly/release/blood-tools/cli/stable.json), then activate the default drop-in shims (`rg`, `fd`):

```sh
blood-tools shim
export PATH="$HOME/.blood/shims:$PATH"
blood-tools status
```

Add the `export PATH="$HOME/.blood/shims:$PATH"` line to your shell profile (`~/.zshrc`,
`~/.bashrc`, or `~/.profile`) so every terminal and coding agent inherits it.

To include preview tools (`du`, `jq`, and `awk`) as well:

```sh
blood-tools shim --all
```

## Tool registry

| Standard | Blood drop-in | Tier | Default in `shim` / `init` |
|---|---|---|---|
| `rg` | `bgrep` | `ready` | yes |
| `fd` | `bfd` | `ready` | yes |
| `du` | `bdu` | `preview` | `--all` or explicit name |
| `jq` | `bjq` | `preview` | `--all` or explicit name |
| `awk` | `bawk` | `preview` | `--all` or explicit name |

## Commands

### `blood-tools shim [tool...] [--all] [--no-fallback] [--dir DIR]`

Writes executable POSIX `/bin/sh` shims into `DIR` (default: `$BLOOD_SHIM_DIR`, else
`$HOME/.blood/shims`).

- With no tool arguments and no `--all`, installs the `ready` set (`rg`, `fd`).
- Pass tool names (either standard names like `rg jq` or Blood names like `bgrep bjq`) to install a
  specific subset, or `--all` for all five tools.
- Refuses to overwrite any existing file or symlink that is not a `blood-tools` shim. Shim checks
  open the target once with `O_NONBLOCK | O_NOFOLLOW` (`O_NOFOLLOW` applies to the final path
  component) and inspect and read that descriptor directly, accepting files up to 16 KiB (`16384`
  bytes) and reading at most `16 KiB + 1` byte (one probe byte to detect concurrent growth past the
  limit), so a final-component symlink is never followed and writerless FIFOs never block. Each shim
  is staged in a private `0600` sibling, set `0755` via `fchmod` on POSIX, flushed with
  `SyncMode.Stable`, and recorded by descriptor metadata (`file_id`, size, mode, `modified`, and
  `changed`). On POSIX, a read-only `O_NONBLOCK | O_NOFOLLOW` descriptor is opened on the staging
  path and verified against the still-open write descriptor before closing the write descriptor (so
  close errors still block publication and no writable descriptor remains open during publication);
  that read-only pin keeps the file open through verification, publication, and staging cleanup so
  `FileId` remains valid over its open lifetime. On Windows, the descriptor is closed before
  publication and cleanup (a weaker post-close metadata comparison): because Win32 may defer
  updating `modified` and `changed` until all writing handles close, the `lstat` right after close
  verifies stable regular-file `file_id`, size, and mode (without requiring pre-close timestamp
  equality) and refreshes the `modified`/`changed` baseline for all subsequent checks; if `close`
  itself fails, cleanup checks that same stable identity so a close-time timestamp update does not
  leak the staging sibling. Metadata equality (even pinned, including `modified` and `changed`)
  cannot attest unchanged contents in place (for example, a same-size, same-mode overwrite within
  the same timestamp tick or on a layer with zero timestamps). Immediately before
  `link_os`/`rename_os`, the
  staging pathname is re-checked via `lstat` against the recorded metadata; on any mismatch or
  `lstat` error, publication is refused without calling `link_os`/`rename_os` and without removing
  the staging entry or modifying the target. Every other pre-publication failure (staging, pin,
  close, target refusal, or `link_os`/`rename_os` failure) likewise removes the staging sibling only
  when a verified metadata snapshot is available and still matches `lstat`. Fresh installs (absent
  path before publication) publish via hard link (`link_os`), so a foreign entry created
  concurrently at publication is refused rather than overwritten; post-publication cleanup checks
  that the staging entry is still a regular file with the same `file_id` (ignoring `changed`, which
  `link_os` updates) before unlinking it. When replacing an existing shim, the target is re-checked
  before `rename` to preserve a zero-gap swap for `PATH` readers, followed by a parent-directory
  flush; post-publication verification, unlink, or directory-sync failures are reported and exit `1`
  without removing the published shim. **Trusted-directory boundary:** `DIR` (and its parent chain)
  must remain writable only by the invoking user (`O_NOFOLLOW` covers only the final component, and
  neither portable POSIX nor `std.sys.Fs` offers descriptor-bound `link`/`rename` or an atomic
  compare-and-rename across unprivileged Linux and macOS, i.e., no portable `renameatx_np` /
  `linkat(AT_EMPTY_PATH)`). A concurrent writer able to mutate `DIR` sees two separate residual
  intervals: for `rename` replacements, the target lookup precedes descriptor inspection (`fstat`),
  reads (up to `16 KiB + 1` byte), `close`, and the separate staging `lstat` before `rename`, so
  swapping the target spans a multi-syscall interval rather than a single syscall; for the staging
  entry, only the staging `lstat` immediately precedes `link_os`/`rename_os`, leaving a residual
  gap between that `lstat` and `link_os`/`rename_os`.
- Pass `--no-fallback` to disable automatic fallback to the upstream binary.

### `blood-tools unshim [tool...] [--all] [--dir DIR]`

Removes shims written by `blood-tools` from `DIR`, leaving any non-shim files untouched. With no
tool names (or `--all`), removes every `blood-tools` shim in `DIR`.

### `blood-tools status [--json] [--dir DIR] [--log FILE]`

Reports which Blood binaries are installed on `PATH`, which shims are active in `DIR`, and how many
times each shim has fallen back according to `FILE`. Pass `--json` for machine-readable RFC 8259
JSON output.

### `blood-tools init <zsh|bash|fish> [--only rg,fd] [--all]`

Prints an interactive-only shell snippet that aliases installed Blood tools without modifying disk:

```sh
eval "$(blood-tools init zsh)"
```

Use `init` when you only want aliases in interactive terminal sessions; use `shim` when you also
want coding agents and subprocesses to pick them up.

## Fallback & bypass guarantees

- **Missing-binary and pre-I/O fallback:** When a shim runs with fallback enabled (the default), if
  the Blood binary is not installed yet it records `reason=missing` to the fallback log and `exec`s
  the next real upstream binary on `PATH` with the original arguments. If the Blood binary runs and
  exits `2` (for example on an unsupported CLI flag), the shim falls back only when stdout is still
  empty and stdin is known untouched (`/dev/null`, an empty regular file rechecked before fallback,
  or on Linux a regular file whose `/proc/self/fdinfo/0` offset did not advance; mutable files
  appended concurrently are not snapshotted). TTYs are treated as non-seekable alongside
  pipes/FIFOs/sockets, so interactive runs and invocations reading from non-seekable stdin or an
  untrackable non-empty file `exec` the Blood tool directly (preserving `isatty(1)` and never
  replaying consumed input). Mid-run exit `2` errors after stdout output or stdin consumption also
  keep the Blood tool's output, stderr, and exit code without replaying. (As a standalone POSIX `/bin/sh` wrapper, the shim cannot observe
  arbitrary filesystem side effects such as `awk` output redirections.)
- **`jq` also falls back on pre-I/O exit 3:** `bjq` answers a missing builtin or a filter it cannot
  compile with `3`, so the `jq` shim applies the same pre-I/O fallback gate to `3` and logs
  `reason=exit3`. Every other shim keeps `3` as the Blood tool's own answer, exactly like a
  no-match.
- **Streaming stdout probe & no leaked Blood stderr:** With fallback enabled and an eligible stdin,
  the shim probes stdout through a one-byte pipe (`dd bs=1 count=1` followed by `exec cat`), so
  output streams live without buffering to disk while recording whether byte-0 EOF was reached
  (even a single NUL byte blocks replay; note `isatty(1)` is false on that guarded Blood run when
  stdin is `/dev/null` or a tracked file, whereas TTY stdin `exec`s directly; use `init` or
  `--no-fallback` to always preserve a direct TTY). Any stdout probe or `cat` write failure (such as
  `ENOSPC` on `/dev/full`) blocks fallback and exits nonzero when the Blood tool exited `0`.
  Stderr is parked in a private temporary directory
  (removed on every path and signal trap): a run the real tool ends up answering drops Blood's
  diagnostics, and any run that does not fall back replays stderr verbatim. Where the guard
  directory or required helpers (`mktemp`, `dd`, `cat`, `rm`) are unavailable, the shim fails
  closed and `exec`s the Blood tool directly without risking replay, and any fallback log line it
  cannot write stays silent.
- **No-match exit 1 is preserved:** Normal non-zero outcomes such as `rg` no-match (`1`), `fd -q`
  no-match (`1`), `jq -e` false (`1`), or `awk` `exit 1` (`1`) are returned as-is and never retried.
- **Instant bypass (`BLOOD_SHIM_OFF=1`):** Setting `BLOOD_SHIM_OFF=1` in the environment skips every
  Blood tool and `exec`s the upstream command directly.
- **Loop-proof `PATH` search:** Every shim skips its own directory, its own inode (`-ef`), and any
  other file carrying the `# blood-tools-shim` header on line 2, so duplicate shim directories on
  `PATH` can never infinite-loop.

## Environment variables

| Variable | Meaning |
|---|---|
| `BLOOD_SHIM_OFF=1` | Bypass shims and run the upstream tool on `PATH` directly |
| `BLOOD_SHIM_DIR` | Default shim directory when `--dir` is not passed (`~/.blood/shims`) |
| `BLOOD_SHIM_LOG` | Fallback log file (`~/.local/state/blood/shim-fallback.log`) |
