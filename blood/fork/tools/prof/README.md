# prof

Lightweight Linux `LD_PRELOAD` profiling helpers and a POSIX shell wrapper.

- `cnt_auto.c` (`libcnt.so`): counts `malloc`, `calloc`, `realloc`, `free`, allocated bytes, and `memcpy` / `memmove` / `memset` calls and bytes.
- `prof_auto.c` (`libprof.so`): samples instruction pointers via `SIGPROF` (`ITIMER_PROF`) and resolves text symbols (`[tTwW]`) with `nm -n` (falling back to `dladdr`).
- `build.sh`: compiles both shared objects with `-std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC` (plus `-fno-builtin` for `cnt_auto.c`).
- `prof.sh`: auto-builds the libraries when missing or stale and runs a target command.

Linux only. `prof_auto.c` supports `x86_64` and `aarch64`.

## Build

```sh
tools/prof/build.sh [OUT_DIR]
```

`OUT_DIR` defaults to `<repo-root>/target/prof`. `CC` defaults to `clang-23`, then `clang`, then `cc`.

## Usage

```sh
tools/prof/prof.sh cnt [--out FILE] [--json] -- <cmd...>
tools/prof/prof.sh top [--us N] [--top N] [--obj SUBSTR] [--bin PATH] [--out FILE] -- <cmd...>
tools/prof/prof.sh strace [--out FILE] -- <cmd...>
```

`prof.sh` reads `PROF_DIR` (default `<repo-root>/target/prof`) for built `.so` files and prepends to any existing `LD_PRELOAD`.

## Environment variables

| Variable | Helper | Default | Description |
| --- | --- | --- | --- |
| `CNT_OUT` | `libcnt.so` | `stderr` | Output file path. |
| `CNT_FORMAT` | `libcnt.so` | text | Set to `json` for single-line JSON output. |
| `PROF_US` | `libprof.so` | `100` | `ITIMER_PROF` interval in microseconds (clamped to `10..1000000`). |
| `PROF_TOP` | `libprof.so` | `20` | Maximum symbols printed (clamped to `1..200`). |
| `PROF_OBJ` | `libprof.so` | main executable | Substring match against `dlpi_name` for primary symbol lookup. |
| `PROF_BIN` | `libprof.so` | resolved `/proc/self/exe` | Explicit binary passed to `nm -n` (or matched `PROF_OBJ` path when `PROF_OBJ` is set). |
| `PROF_OUT` | `libprof.so` | `stderr` | Output file path. |
| `PROF_DIR` | `prof.sh` | `<repo-root>/target/prof` | Directory holding `libcnt.so` and `libprof.so`. |
| `CC` | `build.sh` | `clang-23` / `clang` / `cc` | C compiler. |

## Notes

- Build Blood release binaries with `--symbols` when sampling symbols, since release builds strip `.symtab`.
- `libprof.so` stops `ITIMER_PROF`, restores `SIGPROF` to `SIG_DFL`, and unsets `LD_PRELOAD` before spawning `nm` via `pipe()` + `fork()` + `execlp()` without a shell.
- `libprof.so` captures up to 250,000 samples per process; additional hits are counted as `dropped`.
- `prof.sh strace` runs `strace -f -c` and requires `ptrace` permission on the host.
