#Requires -Version 7.0
<#
.SYNOPSIS
    Native Windows x64 empirical proof runner (`tools/verify/windows-abi`).

.DESCRIPTION
    Builds and executes BOTH the standalone zero-shim EXE (`win_m1_exe.exe`) and the standalone
    native CDylib (`win_m1_dll.dll` + `win_m1_dll.lib`) + MSVC/Clang C11 caller (`c_abi_driver.exe`)
    with ZERO C shims, linking dynamic UCRT (`-fms-runtime-lib=dll`) and standard Windows import
    libraries (`msvcrt.lib`, `ucrt.lib`, `vcruntime.lib`, `legacy_stdio_definitions.lib`,
    `kernel32.lib`, `synchronization.lib`, `bcrypt.lib`, `ws2_32.lib`):
      1. PE import hygiene (zero POSIX/shim DLLs via llvm-objdump -p).
      2. Binary stdout/stderr mode (`\n` stays 0x0A, never 0x0D 0x0A; 0x00 and 0x1A intact).
      3. Case-insensitive Env.var ("PATH"/"Path"/"pAtH" + custom) & Unicode env round-trip.
      4. Clock.now monotonicity, Clock.wall real 2026+ UTC epoch ns, sub-15ms high-res Clock.sleep(5ms).
      5. Random.bytes cryptographic draws via BCryptGenRandom.
      6. PoolTasks par_map/fork, Mutex contention, linear Channel/Sink (bounded+unbounded + last-Sink
         atomic close), and WaitFlag.wait_timeout (WaitOnAddress / WakeByAddressAll).
      7. Heavy Vec/str/Map/Arena/Slab (multi-1MiB chunks + slab_release + buf_resize_realloc +
         @align(32/64) + @align(64) recursive enum via @__blood_cell_alloc) across 10/10 normal
         passes AND 10/10 BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 passes.
      8. Trap subprocess (`--trigger-trap`): Blood trap diagnostic + RtlCaptureStackBackTrace
         frames on stderr, exit code 101, < 200 ms (no WerFault.exe).
      9. CDylib ABI: _Bool/i8/i16/i32/i64/f32/f64 (including dirty upper register bits), S1..S24
         (Win64 GPR vs indirect ptr + sret), CFn + @c_fn vtable, 4 Win32 CreateThread workers
         (`_DllMainCRTStartup` + `_tls_used`), 10/10 normal + 10/10 SCRUB+NOCACHE, and FFI trap
         containment and recovery on the calling thread.

.EXAMPLE
    # Mode A: Native blood.exe on Windows:
    pwsh -File tools/verify/windows-abi/run_proof_windows.ps1 -BloodExe C:\path\to\blood.exe

.EXAMPLE
    # Mode B: Cross-emitted Win64 LLVM IR shards (zero C shims):
    pwsh -File tools/verify/windows-abi/run_proof_windows.ps1 -ExeIrDir C:\tmp\win-m1-out\exe-ir -DllIrDir C:\tmp\win-m1-out\dll-ir -HeaderDir C:\tmp\win-m1-out
#>
[CmdletBinding()]
param(
    [string]$BloodExe = "",
    [string]$ExeIrDir = "",
    [string]$DllIrDir = "",
    [string]$HeaderDir = "",
    [string]$OutDir = "",
    [string]$Target = "",
    [int]$StressIters = 10,
    [int]$TrapMaxMs = 200
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$HostIsArm64 = ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64")
$HostTarget = if ($HostIsArm64) { "aarch64-pc-windows-msvc" } else { "x86_64-pc-windows-msvc" }
if ([string]::IsNullOrWhiteSpace($Target)) {
    $Target = $HostTarget
}
$Target = $Target.ToLowerInvariant()
switch ($Target) {
    "x86_64-pc-windows-msvc" {
        $TargetLibArch = "x64"
        $TargetMachineFlag = "/MACHINE:X64"
        $TargetPeMachine = [uint16]0x8664
        $TargetVsReq = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
    }
    "aarch64-pc-windows-msvc" {
        $TargetLibArch = "arm64"
        $TargetMachineFlag = "/MACHINE:ARM64"
        $TargetPeMachine = [uint16]0xAA64
        $TargetVsReq = "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
    }
    default {
        throw "Unsupported -Target '$Target' (expected x86_64-pc-windows-msvc or aarch64-pc-windows-msvc)."
    }
}
$CanRunTarget = ($Target -eq "x86_64-pc-windows-msvc") -or $HostIsArm64

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path ([System.IO.Path]::GetTempPath()) "blood-win-m1-proof"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$WinLinkLibs = @(
    "msvcrt.lib",
    "ucrt.lib",
    "vcruntime.lib",
    "legacy_stdio_definitions.lib",
    "kernel32.lib",
    "synchronization.lib",
    "bcrypt.lib",
    "ws2_32.lib"
)

function Find-MsvcAndSdk {
    param(
        [string]$LibArch = "x64",
        [string]$VsReq = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
    )
    $msvcBaseCandidates = @()
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsInstalls = & $vswhere -latest -prerelease -products * -requires $VsReq -property installationPath 2>$null
        foreach ($inst in $vsInstalls) {
            if (-not [string]::IsNullOrWhiteSpace($inst)) {
                $msvcBaseCandidates += (Join-Path $inst "VC\Tools\MSVC")
            }
        }
    }
    foreach ($ver in @("18", "2026", "2022")) {
        foreach ($ed in @("Enterprise", "Professional", "Community", "Insiders", "BuildTools")) {
            $msvcBaseCandidates += "C:\Program Files\Microsoft Visual Studio\$ver\$ed\VC\Tools\MSVC"
        }
        $msvcBaseCandidates += "C:\Program Files (x86)\Microsoft Visual Studio\$ver\BuildTools\VC\Tools\MSVC"
    }
    $msvcDir = $null
    foreach ($cand in $msvcBaseCandidates) {
        if (Test-Path $cand) {
            $latest = Get-ChildItem $cand -Directory | Sort-Object Name -Descending | Where-Object { Test-Path (Join-Path $_.FullName "lib\$LibArch\msvcrt.lib") } | Select-Object -First 1
            if ($latest) { $msvcDir = $latest.FullName; break }
        }
    }
    $sdkBase = "C:\Program Files (x86)\Windows Kits\10\Lib"
    $sdkVer = $null
    if (Test-Path $sdkBase) {
        $latestSdk = Get-ChildItem $sdkBase -Directory | Sort-Object Name -Descending | Where-Object { Test-Path (Join-Path $_.FullName "um\$LibArch\kernel32.lib") } | Select-Object -First 1
        if ($latestSdk) { $sdkVer = $latestSdk.Name }
    }
    if (-not $msvcDir -or -not $sdkVer) {
        throw "Could not auto-locate MSVC Tools ($LibArch) or Windows 10/11 SDK ($LibArch) under standard paths."
    }
    return [pscustomobject]@{
        MsvcLib = Join-Path $msvcDir "lib\$LibArch"
        MsvcInc = Join-Path $msvcDir "include"
        UcrtLib = Join-Path $sdkBase "$sdkVer\ucrt\$LibArch"
        UmLib   = Join-Path $sdkBase "$sdkVer\um\$LibArch"
        UcrtInc = "C:\Program Files (x86)\Windows Kits\10\Include\$sdkVer\ucrt"
        UmInc   = "C:\Program Files (x86)\Windows Kits\10\Include\$sdkVer\um"
        ShInc   = "C:\Program Files (x86)\Windows Kits\10\Include\$sdkVer\shared"
    }
}

function Invoke-RawProcess {
    param(
        [string]$FilePath,
        [string[]]$Arguments = @(),
        [hashtable]$Env = @{}
    )
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $FilePath
    foreach ($a in $Arguments) { [void]$psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    foreach ($k in $Env.Keys) {
        $psi.Environment[$k] = [string]$Env[$k]
    }

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdoutMs = [System.IO.MemoryStream]::new()
    $stderrMs = [System.IO.MemoryStream]::new()
    $outTask = $proc.StandardOutput.BaseStream.CopyToAsync($stdoutMs)
    $errTask = $proc.StandardError.BaseStream.CopyToAsync($stderrMs)
    $proc.WaitForExit()
    [System.Threading.Tasks.Task]::WaitAll(@($outTask, $errTask))
    $sw.Stop()

    return [pscustomobject]@{
        ExitCode    = $proc.ExitCode
        ElapsedMs   = $sw.Elapsed.TotalMilliseconds
        StdoutBytes = $stdoutMs.ToArray()
        StderrBytes = $stderrMs.ToArray()
        StdoutText  = [System.Text.Encoding]::UTF8.GetString($stdoutMs.ToArray())
        StderrText  = [System.Text.Encoding]::UTF8.GetString($stderrMs.ToArray())
    }
}

function Compile-IrDirToObjs {
    param([string]$IrDir, [string]$ObjDir, [string]$TargetTriple = "x86_64-pc-windows-msvc")
    New-Item -ItemType Directory -Force -Path $ObjDir | Out-Null
    $lls = Get-ChildItem $IrDir -Filter "*.ll" | Where-Object { -not $_.Name.StartsWith("._") } | Sort-Object Name
    if ($lls.Count -eq 0) { throw "No .ll shards found in $IrDir" }
    $objs = @()
    foreach ($ll in $lls) {
        $obj = Join-Path $ObjDir ($ll.BaseName + ".obj")
        & clang.exe -c -O2 -Wno-override-module -fms-runtime-lib=dll "--target=$TargetTriple" $ll.FullName -o $obj
        if ($LASTEXITCODE -ne 0) { throw "clang.exe failed compiling $($ll.Name)" }
        $objs += $obj
    }
    return $objs
}

function Assert-PeMachine {
    param([string]$BinaryPath, [uint16]$ExpectedMachine)
    $bytes = [System.IO.File]::ReadAllBytes($BinaryPath)
    $peOff = [System.BitConverter]::ToInt32($bytes, 0x3C)
    $mach = [System.BitConverter]::ToUInt16($bytes, $peOff + 4)
    if ($mach -ne $ExpectedMachine) {
        throw "PE COFF Machine mismatch for '$BinaryPath': expected 0x$($ExpectedMachine.ToString('X4')), got 0x$($mach.ToString('X4'))"
    }
    Write-Host ("[PASS] pe_machine ({0}): 0x{1:X4}" -f (Split-Path -Leaf $BinaryPath), $mach)
}

function Assert-CleanPeImports {
    param([string]$BinaryPath)
    $dump = & llvm-objdump.exe -p $BinaryPath 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) { throw "llvm-objdump.exe -p failed on $BinaryPath" }
    $dlls = [regex]::Matches($dump, "DLL Name:\s+(\S+)") | ForEach-Object { $_.Groups[1].Value }
    $forbidden = @("cygwin", "msys", "pthread", "win_shim", "libgcc", "libstdc")
    foreach ($d in $dlls) {
        foreach ($bad in $forbidden) {
            if ($d.ToLowerInvariant().Contains($bad)) {
                throw "Forbidden non-native import '$d' in $BinaryPath"
            }
        }
    }
    $sizeKb = [math]::Round((Get-Item $BinaryPath).Length / 1024.0, 1)
    Write-Host "[PASS] pe_imports ($(Split-Path -Leaf $BinaryPath)): ${sizeKb} KiB; DLLs = $($dlls -join ', ')"
}

function Assert-TrapResult {
    param(
        [string]$Label,
        [pscustomobject]$Res,
        [int]$MaxMs
    )
    if ($Res.ExitCode -ne 101) {
        throw "$Label expected trap exit code 101, got $($Res.ExitCode); stderr=$($Res.StderrText)"
    }
    if (-not ($Res.StderrText.Contains("bounds_check") -or $Res.StderrText.Contains("blood trap"))) {
        throw "$Label expected Blood trap message on stderr, got: $($Res.StderrText)"
    }
    $btFrames = [regex]::Matches($Res.StderrText, '(?m)^[ \t]+#\d+[ \t]+(?:0x[0-9a-fA-F]+|\S(?:.*\S)?(?: \+ |\+)0x[0-9a-fA-F]+ \(0x[0-9a-fA-F]+\))\r?$')
    if (-not $Res.StderrText.Contains("backtrace:") -or $btFrames.Count -lt 1) {
        throw "$Label expected RtlCaptureStackBackTrace frames on stderr, got: $($Res.StderrText)"
    }
    if ($Res.ElapsedMs -ge $MaxMs) {
        throw ("$Label trap took {0:N1} ms (>= {1} ms budget — SetErrorMode / WerFault regression?)" -f $Res.ElapsedMs, $MaxMs)
    }
    Write-Host ("[PASS] {0}: exit=101 elapsed={1:N1} ms frames={2}" -f $Label, $Res.ElapsedMs, $btFrames.Count)
}

function Invoke-StressPass {
    param(
        [string]$Label,
        [string]$FilePath,
        [hashtable]$Env,
        [string]$PassMarker,
        [int]$Iters,
        [switch]$ForbidCr
    )
    $times = @()
    $firstStdout = ""
    for ($i = 1; $i -le $Iters; $i++) {
        $res = Invoke-RawProcess -FilePath $FilePath -Env $Env
        if ($i -eq 1) { $firstStdout = $res.StdoutText.TrimEnd() }
        if ($res.ExitCode -ne 0 -or -not $res.StdoutText.Contains($PassMarker)) {
            Write-Host $res.StdoutText
            Write-Host $res.StderrText
            throw "$Label failed on iteration $i/$Iters (exit=$($res.ExitCode))"
        }
        if ($ForbidCr -and ($res.StdoutBytes -contains 0x0D)) {
            throw "$Label stdout contained CR (0x0D) byte on iteration $i/$Iters — binary mode broken!"
        }
        $times += $res.ElapsedMs
    }
    Write-Host $firstStdout
    $sorted = $times | Sort-Object
    $minMs = $sorted[0]
    $medMs = $sorted[[int][math]::Floor($sorted.Count / 2)]
    $maxMs = $sorted[$sorted.Count - 1]
    $crNote = if ($ForbidCr) { " (0 CR bytes)" } else { "" }
    Write-Host ("[PASS] {0}: {1}/{1} exit=0 min={2:N1} ms med={3:N1} ms max={4:N1} ms{5}" -f $Label, $Iters, $minMs, $medMs, $maxMs, $crNote)
}

$sdk = Find-MsvcAndSdk -LibArch $TargetLibArch -VsReq $TargetVsReq

$exePath = Join-Path $OutDir "win_m1_exe.exe"
$dllPath = Join-Path $OutDir "win_m1_dll.dll"
$libPath = Join-Path $OutDir "win_m1_dll.lib"
$hdrPath = Join-Path $OutDir "win_m1_dll.h"
$drvPath = Join-Path $OutDir "c_abi_driver.exe"

# ── Build Phase ───────────────────────────────────────────────────────────────

$HasBloodExe = -not [string]::IsNullOrWhiteSpace($BloodExe)
$HasDllIrDir = -not [string]::IsNullOrWhiteSpace($DllIrDir)
if ($HasDllIrDir -and [string]::IsNullOrWhiteSpace($HeaderDir)) {
    throw "-HeaderDir is required when -DllIrDir is set (must contain win_m1_dll.h)."
}
$ExpectDll = $HasBloodExe -or $HasDllIrDir

if ($HasBloodExe) {
    $stageDir = Join-Path $OutDir "stage"
    if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    Copy-Item -Recurse -Force (Join-Path $ScriptDir "exe") (Join-Path $stageDir "exe")
    Copy-Item -Recurse -Force (Join-Path $ScriptDir "dll") (Join-Path $stageDir "dll")
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue (Join-Path $stageDir "exe\.blood"), (Join-Path $stageDir "dll\.blood")

    Write-Host "==> Building win_m1_exe.exe via native blood.exe (ZERO C shims)"
    Push-Location (Join-Path $stageDir "exe")
    try {
        & $BloodExe load .
        if ($LASTEXITCODE -ne 0) { throw "blood load exe failed" }
        & $BloodExe check src/
        if ($LASTEXITCODE -ne 0) { throw "blood check exe failed" }
        & $BloodExe lint src/
        if ($LASTEXITCODE -ne 0) { throw "blood lint exe failed" }
        # Always name the target: the x64 blood.exe builds for x64 on an ARM64 machine too.
        & $BloodExe build win_m1_exe.main -o $exePath --target $Target
        if ($LASTEXITCODE -ne 0) { throw "blood build win_m1_exe failed" }
    } finally { Pop-Location }

    Write-Host "==> Building win_m1_dll.dll + .lib + .h via native blood.exe ($Target, ZERO C shims)"
    Push-Location (Join-Path $stageDir "dll")
    try {
        & $BloodExe load .
        if ($LASTEXITCODE -ne 0) { throw "blood load dll failed" }
        & $BloodExe check src/
        if ($LASTEXITCODE -ne 0) { throw "blood check dll failed" }
        & $BloodExe lint src/
        if ($LASTEXITCODE -ne 0) { throw "blood lint dll failed" }
        & $BloodExe build win_m1_dll --cdylib --emit-header $hdrPath -o $dllPath --target $Target
        if ($LASTEXITCODE -ne 0) { throw "blood build win_m1_dll failed" }
    } finally { Pop-Location }
} else {
    if ([string]::IsNullOrWhiteSpace($ExeIrDir)) {
        throw "Provide either -BloodExe <path\to\blood.exe> OR -ExeIrDir <path\to\exe-ir>."
    }
    Write-Host "==> Compiling & linking win_m1_exe.exe from $Target IR shards (dynamic UCRT, ZERO C shims)"
    $exeObjs = Compile-IrDirToObjs -IrDir $ExeIrDir -ObjDir (Join-Path $OutDir "exe-obj") -TargetTriple $Target
    & lld-link.exe /NOLOGO /Brepro $TargetMachineFlag /SUBSYSTEM:CONSOLE /STACK:8388608 /NODEFAULTLIB:libcmt `
        "/LIBPATH:$($sdk.MsvcLib)" "/LIBPATH:$($sdk.UcrtLib)" "/LIBPATH:$($sdk.UmLib)" `
        "/OUT:$exePath" @exeObjs @WinLinkLibs
    if ($LASTEXITCODE -ne 0) { throw "lld-link.exe failed for win_m1_exe.exe (missing Win32 runtime symbols?)" }

    if ($HasDllIrDir) {
        Write-Host "==> Compiling & linking win_m1_dll.dll from $Target IR shards (dynamic UCRT, ZERO C shims)"
        $dllObjs = Compile-IrDirToObjs -IrDir $DllIrDir -ObjDir (Join-Path $OutDir "dll-obj") -TargetTriple $Target
        & lld-link.exe /NOLOGO /DLL /Brepro $TargetMachineFlag /NODEFAULTLIB:libcmt `
            "/LIBPATH:$($sdk.MsvcLib)" "/LIBPATH:$($sdk.UcrtLib)" "/LIBPATH:$($sdk.UmLib)" `
            "/IMPLIB:$libPath" "/OUT:$dllPath" @dllObjs @WinLinkLibs
        if ($LASTEXITCODE -ne 0) { throw "lld-link.exe failed for win_m1_dll.dll" }
        Copy-Item (Join-Path $HeaderDir "win_m1_dll.h") $hdrPath -Force
    }
}

# ── Proof 1: EXE Verification ─────────────────────────────────────────────────

Assert-PeMachine -BinaryPath $exePath -ExpectedMachine $TargetPeMachine
Assert-CleanPeImports -BinaryPath $exePath

if (-not $CanRunTarget) {
    Write-Host "[SKIP] Live EXE runtime probes skipped for cross-target '$Target' on '$HostTarget' host."
} else {
Write-Host "==> [EXE 1/4] Binary stdout/stderr probe (LF stays 0x0A, no CRLF translation)"
$binRes = Invoke-RawProcess -FilePath $exePath -Arguments @("--binary-probe")
if ($binRes.ExitCode -ne 0) { throw "binary-probe exit=$($binRes.ExitCode)" }
[byte[]]$wantOut = @(0x42, 0x4C, 0x0A, 0x00, 0x1A, 0x0A, 0xFF)
[byte[]]$wantErr = [System.Text.Encoding]::ASCII.GetBytes("M1_STDERR_LF`n")
$outHex = ($binRes.StdoutBytes | ForEach-Object { $_.ToString("X2") }) -join " "
$errHex = ($binRes.StderrBytes | ForEach-Object { $_.ToString("X2") }) -join " "
if (-not [System.Linq.Enumerable]::SequenceEqual($binRes.StdoutBytes, $wantOut)) {
    throw "Binary stdout mismatch! Got: $outHex (expected 42 4C 0A 00 1A 0A FF)"
}
if (-not [System.Linq.Enumerable]::SequenceEqual($binRes.StderrBytes, $wantErr)) {
    throw "Binary stderr mismatch! Got: $errHex (expected M1_STDERR_LF + 0x0A)"
}
Write-Host "[PASS] exe.binary_stdio: stdout=[$outHex] stderr=[$errHex]"

$proofEnv = @{
    "BLOOD_M1_CASE_VAR" = "HelloWinM1_CaseCheck"
    "BLOOD_M1_UNICODE"  = ([char]0x8840) + "-Blood-" + ([char]0x65E5) + ([char]0x672C) + ([char]0x8A9E) + "-" + [char]::ConvertFromUtf32(0x1F680) + "-" + ([char]0x03A9)
}

Write-Host "==> [EXE 2/4] Full proof suite ($StressIters/$StressIters normal mode)"
Invoke-StressPass -Label "exe.normal" -FilePath $exePath -Env $proofEnv -PassMarker "WIN_M1_EXE_ALL_PASS" -Iters $StressIters -ForbidCr

Write-Host "==> [EXE 3/4] Full proof suite ($StressIters/$StressIters BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1)"
$scrubEnv = $proofEnv.Clone()
$scrubEnv["BLOOD_RT_SCRUB"] = "1"
$scrubEnv["BLOOD_RT_NOCACHE"] = "1"
Invoke-StressPass -Label "exe.scrub_nocache" -FilePath $exePath -Env $scrubEnv -PassMarker "WIN_M1_EXE_ALL_PASS" -Iters $StressIters -ForbidCr

Write-Host "==> [EXE 4/4] Trap subprocess (--trigger-trap -> exit 101, SEH backtrace, < ${TrapMaxMs} ms, no WerFault)"
$trapRes = Invoke-RawProcess -FilePath $exePath -Arguments @("--trigger-trap") -Env @{ BLOOD_BACKTRACE = "1" }
Assert-TrapResult -Label "exe.trap_no_werfault" -Res $trapRes -MaxMs $TrapMaxMs
}

# ── Proof 2: CDylib DLL + MSVC C11 Driver ─────────────────────────────────────

if ((Test-Path $dllPath) -and (Test-Path $libPath) -and (Test-Path $hdrPath)) {
    Assert-PeMachine -BinaryPath $dllPath -ExpectedMachine $TargetPeMachine
    Assert-CleanPeImports -BinaryPath $dllPath

    Write-Host "==> [DLL 1/4] Compiling c_abi_driver.c with clang.exe -fms-runtime-lib=dll --target=$Target"
    $cDriverSrc = Join-Path $ScriptDir "c_abi_driver.c"
    & clang.exe -std=c11 -Wall -Wextra -Werror -O2 -fms-runtime-lib=dll "--target=$Target" `
        -I $OutDir -isystem $sdk.MsvcInc -isystem $sdk.UcrtInc -isystem $sdk.UmInc -isystem $sdk.ShInc `
        "-Wl,/Brepro" "-Wl,$TargetMachineFlag" "-Wl,/NODEFAULTLIB:libcmt" `
        "-Wl,/LIBPATH:$($sdk.MsvcLib)" "-Wl,/LIBPATH:$($sdk.UcrtLib)" "-Wl,/LIBPATH:$($sdk.UmLib)" `
        $cDriverSrc $libPath -o $drvPath
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling c_abi_driver.c against win_m1_dll.lib" }
    Assert-PeMachine -BinaryPath $drvPath -ExpectedMachine $TargetPeMachine

    if (-not $CanRunTarget) {
        Write-Host "[SKIP] Live DLL runtime probes skipped for cross-target '$Target' on '$HostTarget' host."
    } else {
        Write-Host "==> [DLL 2/4] Running c_abi_driver.exe ($StressIters/$StressIters normal mode, 4 CreateThread workers)"
        Invoke-StressPass -Label "dll.normal" -FilePath $drvPath -Env @{} -PassMarker "WIN_M1_DLL_ALL_PASS" -Iters $StressIters

        Write-Host "==> [DLL 3/4] Running c_abi_driver.exe ($StressIters/$StressIters BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1)"
        Invoke-StressPass -Label "dll.scrub_nocache" -FilePath $drvPath -Env @{ "BLOOD_RT_SCRUB" = "1"; "BLOOD_RT_NOCACHE" = "1" } -PassMarker "WIN_M1_DLL_ALL_PASS" -Iters $StressIters

        Write-Host "==> [DLL 4/4] FFI bounds trap and recovery on the same thread"
        $dllTrap = Invoke-RawProcess -FilePath $drvPath -Arguments @("--trigger-ffi-trap")
        if ($dllTrap.ExitCode -ne 0 -or -not $dllTrap.StdoutText.Contains("WIN_M1_FFI_TRAP_PASS")) {
            throw "DLL trap proof failed (exit=$($dllTrap.ExitCode)): $($dllTrap.StdoutText) $($dllTrap.StderrText)"
        }
        Write-Host $dllTrap.StdoutText.TrimEnd()
    }
} elseif ($ExpectDll) {
    $missingDllOutputs = @(@($dllPath, $libPath, $hdrPath) | Where-Object { -not (Test-Path $_) })
    throw "Expected DLL proof outputs are missing: $($missingDllOutputs -join ', ')"
} else {
    Write-Host "[SKIP] DLL proofs skipped (only -ExeIrDir passed; pass -BloodExe or -DllIrDir + -HeaderDir to run DLL proofs)"
}

Write-Host ""
Write-Host "================================================================="
Write-Host "NATIVE WINDOWS PROOF HARNESS ($Target): ALL REQUESTED PROOFS PASSED"
Write-Host "================================================================="
