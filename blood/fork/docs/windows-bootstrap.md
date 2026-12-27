# Blood on Windows

Windows x86-64 (`x86_64-pc-windows-msvc`) is experimental in `0.x`. Blood runs there as a native
program: no MinGW, no POSIX layer, no C shims.

| Part | State |
|---|---|
| Compiler, `std` and command line | On 22 December 2026, CI built the compiler on Windows until two stages matched byte for byte, installed the packaged archive, and built, tested and ran a new program. |
| Desktop apps with `pkg/ui`, the full test suites, the C ABI proofs | Passed on an earlier compiler. Not run again since its store was rewritten. |
| Windows on ARM64 | Cross-compiles. On one laptop, 0.0.22 [passed the ABI checks and built Blood](https://github.com/anomalyco/blood/issues/3610). Not run in CI. |

If the [latest release](https://github.com/anomalyco/blood/releases/latest) has a
`blood-<version>-windows-x86_64.zip`, [install it from a release](#install-it). Otherwise, build
Blood yourself.

## What you need

- **64-bit Windows 10 or 11** on x86-64 (set `BLOOD_CPU=x86-64` for builds without AVX2).
- **LLVM:** Clang 16 or newer and `lld-link.exe`, on `PATH` or in the usual LLVM, Visual Studio or
  Scoop directory. To use another `clang.exe`, set `$env:CC` for `bootstrap.ps1` and
  `$env:BLOOD_CC` for `blood` itself. Windows uses `clang.exe`, not in-process `LLVM-C.dll`.
- **Visual Studio Build Tools** with the C++ desktop workload and a Windows 10 or 11 SDK. To link for
  ARM64, add `Microsoft.VisualStudio.Component.VC.Tools.ARM64`.
- **PowerShell 7** (`pwsh`) for the packaging, installing and ABI commands below. The two install scripts
  also run in Windows PowerShell 5.1.
- **A checkout with LF line endings and no symlinks:**

  ```powershell
  git clone -c core.autocrlf=false -c core.eol=lf -c core.symlinks=false https://github.com/anomalyco/blood.git
  ```

## Build it from source

The first compiler comes from a machine that already runs Blood.

1. On macOS, Linux or WSL2, write the compiler's LLVM IR from a checkout. No Clang is needed there;
   `bootstrap.ps1` runs it on Windows:

   ```sh
   blood load --stage-only .
   blood build blood.drive.main --emit-ir --target x86_64-pc-windows-msvc -o ir-win
   ```

2. Copy `ir-win` to Windows. Open Visual Studio's x64 Native Tools prompt (its plain developer prompts
   target 32-bit x86), start `powershell`, and build the first compiler:

   ```powershell
   powershell -File ir-win\bootstrap.ps1
   $seed = (Resolve-Path .\ir-win\blood0.exe).Path
   ```

3. In a Windows checkout, build the real compiler, `bdev`, and its standard library:

   ```powershell
   & $seed load --stage-only .
   & $seed build blood.drive.main -o .\blood.exe
   .\blood.exe build --std-store .\std-store
   $env:BLOOD_STD_STORE = (Resolve-Path .\std-store).Path
   .\blood.exe build bdev.main -o .\bdev.exe
   $env:PATH = (Get-Location).Path + ';' + $env:PATH
   ```

`blood` now works in this window from any directory.

To check that the compiler reproduces itself, run three more stages. The last two must match:

```powershell
.\bdev.exe bootstrap --seed .\blood.exe --out-dir .\target\bootstrap
```

## Install it

For a release, download, inspect and run
`https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1`
(`pwsh -File install.ps1 -Version latest`, or `-Version X.Y.Z`).

From a local build, package it and install the archive:

```powershell
$version = ((& .\blood.exe --version) -split '\s+')[1]
pwsh -File tools/install/package-windows.ps1 -Version $version -BloodExe .\blood.exe `
    -BdevExe .\bdev.exe -StdStoreDir .\std-store -OutDir .\dist
pwsh -File tools/install/install.ps1 -ArchivePath "dist\blood-$version-windows-x86_64.zip" `
    -ChecksumsPath dist\SHA256SUMS.txt
```

The installer checks the archive's SHA-256 first, needs no administrator rights, installs into
`%LOCALAPPDATA%\Programs\Blood`, and adds its `bin` to your user `PATH`. Open a new window to use it.
`-InstallRoot <dir>` picks another directory and `-NoPathUpdate` leaves `PATH` alone. Unset
`BLOOD_STD_STORE` if you set it above, so `blood` uses the library it was installed with.

## Write a program

```powershell
blood new hello
cd hello
blood test
blood build hello.main -o hello.exe
.\hello.exe
```

`blood build` links with `lld-link.exe` against the Windows C runtime (UCRT). It embeds a manifest that
turns on UTF-8 and long paths, plus per-monitor scaling for desktop apps. For a DLL that C can call:

```powershell
blood build my_lib --emit cdylib --emit-header my_lib.h -o my_lib.dll
```

## Check a change

- **ABI:** `std/os/sys_abi_tests.blood` compares the struct layouts and constants in `std` with the
  Windows 11 SDK headers, for x86-64 and ARM64.
- **Runtime and C calls:** `tools/verify/windows-abi/` builds a program and a DLL, then exercises output,
  clocks, threads, allocation, traps and C calls.

  ```powershell
  pwsh -File tools/verify/windows-abi/run_proof_windows.ps1 -BloodExe C:\path\to\blood.exe
  ```

- **The whole bootstrap:** run `.github/workflows/windows.yml` with `cold_bootstrap=true`. Its archive is
  the one a [release](releasing.md#windows) can include.

## Where the code is

| Area | Where |
|---|---|
| Memory, threads and traps | `std/rt/win32.blood` |
| Files, processes, network and console | `std/sys/pal/win/`, `std/sys/win_process/` |
| Finding Clang, linking, the embedded manifest | `compiler/drive_core/toolchain/` |
| Desktop UI: Direct3D 12, DirectWrite, accessibility | `pkg/ui/win/` |
| Installer and packaging | `tools/install/` |
