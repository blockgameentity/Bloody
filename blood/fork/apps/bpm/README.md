# bpm

A pulse check for your machine: every process in one list you can sort, filter, move through and
signal. Not a `ps` or `top` clone; it has its own small set of flags.

```sh
blood build bpm.main -o bpm
./bpm                      # interactive on a terminal
./bpm --once --sort mem    # one plain snapshot
./bpm --json --tree | jq   # one JSON snapshot
```

## Install

`bpm` is published through Anomaly Releases as its own app with its own version, separate from
the compiler and the other Blood tools:

```sh
brew install anomalyco/tap/bpm   # macOS arm64, Linux x64
yay -S bpm-bin                   # Arch
curl -fsSL https://anoma.ly/release/bpm/cli/stable/linux-x64 | tar -xz     # or macos-arm64
```

Releases run from `.github/workflows/release-tool.yml` on `main` by manual dispatch (tool `bpm`,
channel `dev` or `stable`). Stable also updates `bpm-bin` on the AUR and `anomalyco/tap/bpm` on
Homebrew. The version is `VERSION_TRIPLE` in `main.blood`; bump it there to release.

## Interactive keys

| Key | Does |
|---|---|
| `↑` `↓` `j` `k`, PgUp/PgDn, Home/End (`g`/`G`), wheel | move |
| `s` / `r` | next sort key (cpu, mem, pid, name, start) / reverse it |
| `t` | tree: processes under their parents |
| `K` | show or hide kernel threads (hidden at start) |
| `/` | filter as you type on name, command, user or pid; Enter keeps it, Esc clears it |
| `↵` or `d` | detail pane: full command, cwd, exe, listening sockets, open files |
| `x`, Delete, F9 | pick a signal (TERM, KILL, INT, HUP, STOP, CONT) in the footer and send it with Enter; the result or the refusal shows there |
| `q`, Esc, Ctrl-C | quit |

The view has no frame and no header: the first line is the column names (the sorted one lit,
with an arrow), rows run edge to edge with cpu and memory figures coloured by intensity and the
selection tinted, and the last line is the key hints, any kept filter, the machine's cpu, memory
and load where they fit, and the position. Home directories show as `~` in the list; the detail
pane keeps full paths. It draws on the terminal's own background, switches to darker inks when
the terminal says it is light, falls back to 256 or 16 colours from `COLORTERM`/`TERM`, and uses
only bold, dim and reverse under `NO_COLOR`.

A signal goes only to the process the picker opened on: if it exited, or its pid now names a
newer process (a different start time, read again just before sending), nothing is sent.

The list refreshes every `--interval` milliseconds (1500 by default) and the cursor stays on the
same process across refreshes and re-sorts.

## Snapshots

When stdout is not a terminal (or with `--once` / `--json`), `bpm` takes two readings 200 ms
apart and prints one snapshot in the interactive view's columns and order. `--sort`,
`--reverse`, `--filter` and `--tree` apply in both modes. Kernel threads (Linux `PF_KTHREAD`, Darwin's
`kernel_task`, Windows PID 0 and PID 4) are hidden by default in both modes; `--kernel` / `--no-kernel`
choose either way in both. Plain text keeps whole command lines;
JSON is an array of objects with `pid`, `ppid`, `user`, `uid` (effective), `ruid`, `state`, `threads`,
`kernel`, `cpu_percent`, `rss_bytes`, `mem_percent`, `start_time`, `elapsed_secs`, `depth`, `name`,
`command` and `args`.

`cpu_percent` is of one core (a process busy on two cores reads 200). `mem_percent` is of physical
memory.

## Names are hostile

A process chooses its own name and arguments. Every output escapes control characters, escape
sequences, C1 controls, line separators and bidirectional overrides (`\e`, `\x07`,
`\u{202e}`, ...), and JSON escapes them as `\uNNNN`, so a name can never drive the terminal that
shows it.

## Platforms

- Linux: `/proc`.
- macOS: `sysctl`, `proc_pidinfo`, `proc_pidfdinfo` and `proc_pidpath`. Processes another user owns
  show without CPU, memory, threads, arguments or descriptor details unless `bpm` runs as root.
- Windows (experimental in 0.x, x86-64): `NtQuerySystemInformation` (`SystemProcessInformation`) for
  process, thread-state, CPU, working-set and start-time data (including protected processes);
  `GlobalMemoryStatusEx`, `GetActiveProcessorCount` and `SystemTimeOfDayInformation` (falling back
  to `GetTickCount64`) for host totals and boot time;
  `NtQueryInformationProcess` (`ProcessCommandLineInformation`) and `QueryFullProcessImageNameW` for
  command lines and executable paths; and `OpenProcessToken`/`GetTokenInformation`/`LookupAccountSidW`
  (loaded from `System32` `advapi32.dll`) for account names, linking only the default `kernel32` and
  CRT libraries. PID 0 (`System Idle Process`) reports 0 CPU so idle time does not inflate machine
  totals. `uid` and `ruid` report `0` for `SYSTEM` (`S-1-5-18`), `4294967295` (`std.u32.MAX`) for
  unreadable tokens, invalid SIDs and non-`SYSTEM` SIDs ending in RID `0`, and otherwise the
  trailing SID sub-authority (RID), which is not unique across authorities or domains. Processes
  whose token cannot be read show `-` as the user. `TERM` and `KILL` terminate via
  `TerminateProcess`; `INT`, `HUP`, `STOP` and `CONT` fail with `ENOTSUP` so they never kill a
  process. Load averages are omitted, and the detail pane reports `exe` only (`cwd`, open files and
  listening sockets are not collected).

The process layer (`procs/*.blood`, namespace `bpm.procs`) is a `Procs` service with no ambient
reads, kept apart so it can move into a standalone package later.
