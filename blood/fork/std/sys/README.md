# System services (`std/sys`)

`std/sys/` holds the standard library's granular capability services (`Fs`, `Net`, `Poll`, `Signals`, `Env`, and others), together with their machine layers, platform PALs, and focused test layers. It is a plain subfolder of `std` with no nested `package.blood`. The `Process` service itself is declared in sibling `../sys.blood`, while `process.blood` provides `SystemProcess` and `Process.Test`. Production (non-test) `.blood` files keep flat `namespace` headers (`std`, `std.sys`, or `std.rt`), though `dns.blood`, `shared_rw_map.blood`, and `uring.blood` switch between them mid-file; `*_tests.blood` files may use dedicated test namespaces. `Host` is not a separate service: it is a composite layer bundle in `host.blood`.

## Subfolders

| Folder | Role |
| --- | --- |
| `fs/` | Host filesystem helpers (`os.blood`, `stat.blood`, `tree.blood`), exposed through the `fs.blood` facade |
| `host/` | Host directory helpers, exposed through the `host.blood` facade |
| `pal/watch/` | Recursive filesystem-watch backends: `darwin.blood`, `linux.blood`, `linux_guard.blood`, `windows.blood`, fronted by the `pal/watch.blood` facade |
| `pal/win/` | Windows PAL modules: `fs/`, `host/`, `net/`, `kernel`, `paths`, `poll`, `signals`, `tls_roots`, with sibling facades `fs.blood`, `host.blood`, and `net.blood` beside `fs/`, `host/`, and `net/` |
| `poll/` | Readiness-queue backend and in-memory test layer (`poll.blood` facade) |
| `process/` | Cross-platform child-process spawn and stream-capture entry points (with `.Windows`/`.Wasm` guards and dispatch) alongside the POSIX spawn path (`capture/`, `process.blood` facade) |
| `signals/` | POSIX signal, SIGPIPE, and Linux TID handling with a test layer (`signals.blood` facade) |
| `win_process/` | Windows process launch, overlapped pipes, batching, and offline helpers (`argv_env.blood`, `batch.blood`, `pipes.blood`, `read_pipe.blood`, `run.blood`, `spawn.blood`) backing root `win_process.blood` |

## Top-level modules

- Filesystem: `fs.blood`
- Networking: `net.blood`, `dns.blood`, `ip.blood`, `socket_addr.blood`, `unix.blood`, `tls_roots.blood`, `darwin_tls_roots.blood`
- Async and shared I/O: `uring.blood`, `advise.blood`, `shared_map.blood`, `shared_rw_map.blood`, `timer_heap.blood`
- Processes and shell: `env.blood`, `sh.blood`, `read_pipe.blood`
- Terminal: `color.blood`
- Threads: `thread.blood` (`Threads`, `Thread<T>`, `ThreadId`; backed by `../rt/thread.blood`, excluded from `Host`)
- Runtime and capabilities: `caps.blood`, `telemetry.blood`, `clotmon.blood`, `width_ctl.blood`
- Other top-level services and facades: `host.blood`, `poll.blood`, `process.blood`, `signals.blood`, `win_process.blood`

Each root facade fronts the folder of the same name:

- `fs.blood` fronts `fs/`
- `host.blood` fronts `host/`
- `poll.blood` fronts `poll/`
- `process.blood` fronts `process/`
- `signals.blood` fronts `signals/`
- `win_process.blood` fronts `win_process/`

## `read_pipe.blood` layering

The three `read_pipe.blood` files are not duplicates (paths relative to `std/sys/`):

- `process/capture/read_pipe.blood` — defines `ReadPipeChild` and the cross-platform public entry points (`spawn_stdout_raw`, `ReadPipeChild.read_some`, `ReadPipeChild.close`, `ReadPipeChild.abort`, and `run_raw_inherit`), guarding `.Wasm`, dispatching `.Windows` to `win_process/read_pipe.blood`, and running POSIX inline
- `read_pipe.blood` — adds `ReadPipeChild.pid`, `ReadPipeChild.read_within`, and POSIX-only `read_fd_within` (`ENOSYS` on Windows and Wasm)
- `win_process/read_pipe.blood` — holds the private `win_*` Windows helpers, including `win_read_pipe_until` backing `read_within` (note `win_run_raw_inherit` runs with `iocp = 0` rather than IOCP)

## Test layers

`poll/test_layer.blood` and `signals/test_layer.blood` provide fake or test layers beside their services. Broader filesystem, environment, and network test and simulation layers live in `std/test/`, `std/sim/fs.blood`, `std/sim/env.blood`, and `std/sim/net.blood`.

## Check

```sh
blood check std/sys/
blood test std/sys/process_tests.blood   # narrow; use --all-reaching std/sys/ for the full folder
```
