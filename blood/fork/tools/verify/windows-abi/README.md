# Native Windows Verification Harness (`tools/verify/windows-abi`)

Standalone, zero-shim empirical verification suite for Blood's native Windows x64 (`x86_64-pc-windows-msvc`) runtime, PAL, concurrency primitives, allocators, SEH crash backtraces, and `CDylib` C ABI.

Kept outside `workspace.blood` so the compiler workspace stays clean while still validating against `std-store`.

## Layout

| Path | Purpose |
|---|---|
| `exe/` (`win_m1_exe`) | Standalone zero-shim native Windows EXE proving `Stdio` binary mode, `Env.var` case-insensitivity + Unicode round-trip, `Clock` `now`/`wall`/`sleep` (<15 ms high-res `WaitableTimer`), `Random` (`BCryptGenRandom`), `PoolTasks`/`Mutex`/linear `Channel`+`Sink`/`WaitFlag`, heavy `Vec`/`str`/`Map`/`Arena`/slab/`@align(32/64)`/`@align(64)` recursive enum `@__blood_cell_alloc` under 10/10 normal + 10/10 `BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1`, and WerFault-free `--trigger-trap` (exit `101`, `RtlCaptureStackBackTrace`, `< 200 ms`). |
| `dll/` (`win_m1_dll`) | Standalone zero-shim `--cdylib` package exporting `_Bool`/`i8`/`i16`/`i32`/`i64`/`f32`/`f64`, 7-arg mixed spill, `@repr(C)` structs `S1..S24` (Win64 GPR 1/2/4/8 B + indirect `ptr`/`sret` 3/5/12/16/24 B), `mut`/`Option` params, `CFn` + `@c_fn` + `@c_symbol` callback vtable, multi-thread heap/Map/Arena work, and `win_m1_trigger_trap`. |
| `c_abi_driver.c` | Real C11 (`-std=c11 -Wall -Wextra -Werror`) caller compiled with `clang.exe -fms-runtime-lib=dll --target=x86_64-pc-windows-msvc` against the generated `win_m1_dll.h` + `win_m1_dll.lib`, exercising dirty upper register bits on negative `i8`/`i16`, all `S1..S24` round-trips, `CFn` callbacks, 4 Win32 `CreateThread` workers (`_DllMainCRTStartup` + `_tls_used`), and `--trigger-ffi-trap` (zero sentinel, thread-local bounds error, then successful recovery). |
| `emit_ir_cross.sh` | Cross-host (macOS/Linux) verification & Win64 IR emission helper (`blood check`, `blood lint`, `blood build --emit-ir --target x86_64-pc-windows-msvc` for EXE and `--cdylib`, `--emit-header`, and host C11 `-Werror` smoke). |
| `run_proof_windows.ps1` | Native Windows x64 proof driver: compiles with `clang.exe -fms-runtime-lib=dll` and links dynamic UCRT (`msvcrt.lib ucrt.lib vcruntime.lib legacy_stdio_definitions.lib kernel32.lib synchronization.lib bcrypt.lib ws2_32.lib`) with zero C shims, verifies PE imports via `llvm-objdump -p`, checks raw stdout/stderr bytes for binary LF mode, runs 10/10 normal + 10/10 `BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1`, verifies SEH trap backtraces in `< 200 ms`, and runs `c_abi_driver.exe`. |

## Quick Run

### 1. Check, lint, and emit Win64 artifacts on macOS/Linux

```sh
BLOOD=/path/to/blood BLOOD_STD_STORE=/path/to/std-store \
    ./tools/verify/windows-abi/emit_ir_cross.sh /tmp/win-m1-out
```

Set `TARBALL_OUT=/tmp/win-m1-out.tar.gz` to also write a portable archive (with `COPYFILE_DISABLE=1` so macOS resource forks are omitted).

### 2. Execute all empirical proofs on native Windows x64

**With native `blood.exe`:**

```powershell
pwsh -File tools/verify/windows-abi/run_proof_windows.ps1 -BloodExe C:\path\to\blood.exe
```

**With cross-emitted `.ll` shards (zero C shims):**

```powershell
pwsh -File tools/verify/windows-abi/run_proof_windows.ps1 `
    -ExeIrDir C:\tmp\win-m1-out\exe-ir `
    -DllIrDir C:\tmp\win-m1-out\dll-ir `
    -HeaderDir C:\tmp\win-m1-out
```