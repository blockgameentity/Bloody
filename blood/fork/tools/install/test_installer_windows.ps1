#Requires -Version 5.1
<#
.SYNOPSIS
    Empirical Windows self-test suite for tools/install/install.ps1, tools/install/uninstall.ps1,
    tools/install/package-windows.ps1, and the packaged archive layout.

.DESCRIPTION
    Runs strictly inside an isolated temporary directory and an isolated HKCU test
    registry subkey (deleted on exit) so the host's real HKCU\Environment registry
    key is NEVER modified (verified byte-for-byte before & after!).

    Proves empirically on live Windows NTFS (PowerShell 5.1 & pwsh 7+):
      1. PowerShell AST parse validation across all repo tools/install/*.ps1 (0 syntax errors).
      2. Pure unit tests of REG_EXPAND_SZ-preserving PATH add/remove/dedup, exact-match
         SHA256SUMS.txt parsing + conflict rejection, HTTPS enforcement, Zip-Slip +
         duplicate-destination guards, manifest containment, slot naming, and path_updated gating.
      3. Real Unicode-safe PE32+ mock blood.exe (v1 & v2), bdev.exe, orphan legacy.exe, and
         cross-arch ARM64 (0xAA64) mock PE32+ binaries compiled via clang.exe + lld-link.exe,
         packaged with tools/install/package-windows.ps1 (host-arch auto-detection, -Arch alias
         canonicalization, README.md inclusion, K2 sysroot.k2 + k2-std\<key>\std.pack validation, junk/.pdb filtering,
         SHA256SUMS.txt upsert, version split-brain rejection, single-arch + dual-arch
         packaging, and cross-arch 0xAA64 install.ps1 PE verification).
      4. Tampered SHA-256 fails closed (exit != 0) BEFORE extraction.
      5. Clean v1 install into a bracketed/spaced/Unicode root (`install [live] <lambda>`) +
         real NTFS rollback safety when a root file swap faults.
      6. Zero-downtime live upgrade (v1 -> v2) AND same-archive reinstall (v2 -> v2) while
         v1 bin\blood.exe is running AND holding real Win32 CreateFileMappingW/MapViewOfFile
         locks inside BOTH share\blood\std-store-<v1>\k2-std\<key>\test.pack AND legacy
         share\blood\std-store\k2-std\<key>\test.pack (plus v2 slot reuse while v2 pack is mapped).
      7. Mapped-store-resilient uninstall.ps1: preserves .blood-install-manifest.json and
         uninstall.ps1 when DeferredCount > 0 (clean retry after unlock!), preserves non-owned
         user files AND non-owned share\blood\std-store-* dirs, refuses portable-zip fallthrough,
         respects path_updated=false gating, and leaves real HKCU\Environment\Path untouched.
#>
[CmdletBinding()]
param(
    [string]$WorkDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "../.."))
$installScript = Join-Path $PSScriptRoot "install.ps1"
$uninstallScript = Join-Path $PSScriptRoot "uninstall.ps1"
$packageScript = Join-Path $PSScriptRoot "package-windows.ps1"

$passCount = 0
function Assert-True {
    param(
        [bool]$Condition,
        [string]$Message
    )
    if (-not $Condition) {
        throw "ASSERTION FAILED: $Message"
    }
    $script:passCount++
    Write-Host "  [PASS] $Message"
}

function Get-RegistryPathSnapshot {
    param([string]$SubKey = "Environment")
    $k = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($SubKey, $false)
    if ($null -eq $k) {
        return [pscustomobject]@{ Exists = $false; Kind = $null; Value = $null }
    }
    try {
        $val = $k.GetValue("Path", $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        $kind = if ($null -ne $val) { $k.GetValueKind("Path") } else { $null }
        return [pscustomobject]@{ Exists = ($null -ne $val); Kind = $kind; Value = [string]$val }
    } finally {
        $k.Dispose()
    }
}

function Invoke-PwshSubprocess {
    param(
        [string[]]$Arguments
    )
    $pwshExe = (Get-Process -Id $PID).Path
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $pwshExe
    $quoted = foreach ($a in $Arguments) {
        if ($a -match '[\s"\[\]]') { '"' + (($a -replace '(\\+)(?="|$)', '$1$1') -replace '"', '\"') + '"' } else { $a }
    }
    $psi.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass " + ($quoted -join ' ')
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    $p = [System.Diagnostics.Process]::Start($psi)
    try {
        $outTask = $p.StandardOutput.ReadToEndAsync()
        $errTask = $p.StandardError.ReadToEndAsync()
        [void]$p.WaitForExit()
        return [pscustomobject]@{
            ExitCode = $p.ExitCode
            Stdout   = $outTask.GetAwaiter().GetResult()
            Stderr   = $errTask.GetAwaiter().GetResult()
        }
    } finally {
        $p.Dispose()
    }
}

function ConvertTo-NormalizedProcessOutput {
    param([AllowNull()][string]$Text)
    if ($null -eq $Text) { return "" }
    # pwsh 7 formats redirected errors with ANSI color sequences and wraps long
    # lines at console width with '|' gutter markers; normalize so refusal-message
    # assertions match under both Windows PowerShell 5.1 and pwsh 7.
    $plain = $Text -replace '\x1b\[[0-9;?]*[ -/]*[@-~]', ''
    $plain = $plain -replace '\s*\|\s*', ' '
    return ($plain -replace '\s+', ' ')
}

function Find-TestClangExe {
    if (-not [string]::IsNullOrWhiteSpace($env:BLOOD_CC) -and (Test-Path -LiteralPath $env:BLOOD_CC)) {
        return $env:BLOOD_CC
    }
    $cmd = Get-Command "clang.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $isArm64 = ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64")
    $archSub = if ($isArm64) { "ARM64" } else { "x64" }
    $cands = New-Object 'System.Collections.Generic.List[string]'
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $cands.Add((Join-Path $env:USERPROFILE "scoop\apps\llvm\current\bin\clang.exe"))
    }
    $cands.Add("C:\Program Files\LLVM\bin\clang.exe")
    foreach ($ver in @("18", "2026", "2022")) {
        foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise", "Insiders")) {
            $cands.Add("C:\Program Files\Microsoft Visual Studio\$ver\$ed\VC\Tools\Llvm\$archSub\bin\clang.exe")
        }
        $cands.Add("C:\Program Files (x86)\Microsoft Visual Studio\$ver\BuildTools\VC\Tools\Llvm\$archSub\bin\clang.exe")
    }
    $cands.Add("C:\Program Files (x86)\LLVM\bin\clang.exe")
    foreach ($c in $cands) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    throw "clang.exe is required on PATH or in standard LLVM/VS/Scoop directories to compile real PE32+ mock blood.exe binaries."
}

function Get-HostWindowsCanonicalArch {
    if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64") {
        return "aarch64"
    }
    return "x86_64"
}

function Find-TestLldLinkExe {
    param([string]$ClangPath)
    $sibling = Join-Path ([System.IO.Path]::GetDirectoryName($ClangPath)) "lld-link.exe"
    if (Test-Path -LiteralPath $sibling) { return $sibling }
    $cmd = Get-Command "lld-link.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "lld-link.exe is required alongside clang.exe to link cross-arch mock PE32+ binaries."
}

function Compile-CrossArchMockPe {
    param(
        [Parameter(Mandatory = $true)][string]$Arch,
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$OutExe
    )
    $clangPath = Find-TestClangExe
    $lldPath = Find-TestLldLinkExe -ClangPath $clangPath
    $isArm64 = ($Arch -eq "aarch64" -or $Arch -eq "arm64")
    $triple = if ($isArm64) { "aarch64-pc-windows-msvc" } else { "x86_64-pc-windows-msvc" }
    $machine = if ($isArm64) { "ARM64" } else { "X64" }
    $objPath = "$OutExe.obj"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($SourcePath, "int _start(void) { return 0; }`n", $utf8NoBom)
    & $clangPath -c -O1 --target=$triple $SourcePath -o $objPath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to compile cross-arch mock object '$objPath' for $triple (exit $LASTEXITCODE)."
    }
    & $lldPath /NOLOGO /Brepro /SUBSYSTEM:CONSOLE /ENTRY:_start "/MACHINE:$machine" /NODEFAULTLIB "/OUT:$OutExe" $objPath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to link cross-arch mock PE32+ '$OutExe' for $machine (exit $LASTEXITCODE)."
    }
    Remove-Item -LiteralPath $objPath -Force -ErrorAction SilentlyContinue
}

function Compile-MockBloodExe {
    param(
        [string]$VersionBanner,
        [string]$SourcePath,
        [string]$OutExe,
        [string]$Arch = ""
    )
    $clangPath = Find-TestClangExe
    $targetArch = if ([string]::IsNullOrWhiteSpace($Arch)) { Get-HostWindowsCanonicalArch } else { $Arch }
    $targetTriple = if ($targetArch -eq "aarch64" -or $targetArch -eq "arm64") { "aarch64-pc-windows-msvc" } else { "x86_64-pc-windows-msvc" }

    $cSrc = @"
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <wchar.h>

static void write_ready_w(const wchar_t *path) {
    HANDLE hf = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf != INVALID_HANDLE_VALUE) {
        const char msg[] = "ready\n";
        DWORD written = 0;
        WriteFile(hf, msg, (DWORD)(sizeof(msg) - 1), &written, NULL);
        CloseHandle(hf);
    }
}

int main(void) {
    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) {
        return 10;
    }
    if (argc >= 2 && wcscmp(argv[1], L"--version") == 0) {
        printf("$VersionBanner\n");
        fflush(stdout);
        LocalFree(argv);
        return 0;
    }
    if (argc >= 4 && wcscmp(argv[1], L"--hold-lock") == 0) {
        HANDLE files[16];
        HANDLE maps[16];
        void *views[16];
        int count = 0;
        for (int i = 4; i < argc && count < 16; i++) {
            HANDLE hFile = CreateFileW(argv[i], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            if (hFile == INVALID_HANDLE_VALUE) {
                fprintf(stderr, "CreateFileW failed (%lu)\n", (unsigned long)GetLastError());
                LocalFree(argv);
                return 2;
            }
            HANDLE hMap = CreateFileMappingW(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
            if (!hMap) {
                fprintf(stderr, "CreateFileMappingW failed (%lu)\n", (unsigned long)GetLastError());
                CloseHandle(hFile);
                LocalFree(argv);
                return 3;
            }
            void *view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
            if (!view) {
                fprintf(stderr, "MapViewOfFile failed (%lu)\n", (unsigned long)GetLastError());
                CloseHandle(hMap);
                CloseHandle(hFile);
                LocalFree(argv);
                return 4;
            }
            files[count] = hFile;
            maps[count] = hMap;
            views[count] = view;
            count++;
        }
        write_ready_w(argv[2]);
        while (GetFileAttributesW(argv[3]) == INVALID_FILE_ATTRIBUTES) {
            Sleep(20);
        }
        for (int i = 0; i < count; i++) {
            UnmapViewOfFile(views[i]);
            CloseHandle(maps[i]);
            CloseHandle(files[i]);
        }
        LocalFree(argv);
        return 0;
    }
    if (argc >= 5 && wcscmp(argv[1], L"--exclusive-lock") == 0) {
        HANDLE hFile = CreateFileW(argv[4], GENERIC_READ, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hFile == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "exclusive CreateFileW failed (%lu)\n", (unsigned long)GetLastError());
            LocalFree(argv);
            return 5;
        }
        write_ready_w(argv[2]);
        while (GetFileAttributesW(argv[3]) == INVALID_FILE_ATTRIBUTES) {
            Sleep(20);
        }
        CloseHandle(hFile);
        LocalFree(argv);
        return 0;
    }
    printf("$VersionBanner\n");
    LocalFree(argv);
    return 0;
}
"@
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($SourcePath, $cSrc, $utf8NoBom)
    & $clangPath -O1 -fms-runtime-lib=dll "--target=$targetTriple" -fuse-ld=lld "-Wl,/Brepro,/NODEFAULTLIB:libcmt" $SourcePath -lmsvcrt -lucrt -lvcruntime -llegacy_stdio_definitions -lkernel32 -lshell32 -o $OutExe
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to compile mock PE32+ binary '$OutExe' with clang.exe (exit $LASTEXITCODE)."
    }
}

function Add-ExtraEntryToZipAndResign {
    param(
        [Parameter(Mandatory = $true)][string]$ZipPath,
        [Parameter(Mandatory = $true)][string]$ChecksumsPath,
        [Parameter(Mandatory = $true)][string]$SourceFile,
        [Parameter(Mandatory = $true)][string]$EntryName
    )
    $zip = [System.IO.Compression.ZipFile]::Open($ZipPath, [System.IO.Compression.ZipArchiveMode]::Update)
    try {
        $entry = $zip.CreateEntry($EntryName, [System.IO.Compression.CompressionLevel]::Optimal)
        $entry.LastWriteTime = New-Object System.DateTimeOffset(2026, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
        $inStream = [System.IO.File]::OpenRead($SourceFile)
        $outStream = $entry.Open()
        try {
            $inStream.CopyTo($outStream)
        } finally {
            $outStream.Dispose()
            $inStream.Dispose()
        }
    } finally {
        $zip.Dispose()
    }
    $sha = Get-BloodFileSha256 -Path $ZipPath
    $name = [System.IO.Path]::GetFileName($ZipPath)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($ChecksumsPath, "$sha  $name`n", $utf8NoBom)
    return $sha
}

$hkcuBefore = Get-RegistryPathSnapshot -SubKey "Environment"

$createdTemp = $false
if ([string]::IsNullOrWhiteSpace($WorkDir)) {
    $WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("blood-installer-test-" + [guid]::NewGuid().ToString('N'))
    $createdTemp = $true
}
$WorkDir = [System.IO.Path]::GetFullPath($WorkDir)
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

$testRegSubKey = "Software\BloodInstallerTest-" + [guid]::NewGuid().ToString('N')
$lockProc = $null
$v2MapProc = $null
$exclProc = $null

try {
    # Seed isolated HKCU test subkey with a REG_EXPAND_SZ Path containing %VAR% tokens
    $rk = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($testRegSubKey)
    try {
        $rk.SetValue("Path", "%SystemRoot%\system32;%USERPROFILE%\bin", [Microsoft.Win32.RegistryValueKind]::ExpandString)
    } finally {
        $rk.Dispose()
    }

    # -----------------------------------------------------------------------
    # 1. PowerShell AST syntax validation across all tools/install/*.ps1
    # -----------------------------------------------------------------------
    Write-Host "==> [1/7] PowerShell AST syntax validation (tools/install/*.ps1)"
    $psFiles = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter "*.ps1" | Sort-Object Name)
    Assert-True ($psFiles.Count -ge 4) "Found $($psFiles.Count) PowerShell scripts in tools/install/"
    foreach ($pf in $psFiles) {
        $tokens = $null
        $parseErrors = $null
        [void][System.Management.Automation.Language.Parser]::ParseFile($pf.FullName, [ref]$tokens, [ref]$parseErrors)
        Assert-True ($parseErrors.Count -eq 0) "AST parse 0 syntax errors: $($pf.Name)"
    }

    # -----------------------------------------------------------------------
    # 2. Pure unit tests (dot-sourced from install.ps1 & uninstall.ps1)
    # -----------------------------------------------------------------------
    Write-Host "==> [2/7] Pure unit tests (PATH REG_EXPAND_SZ, SHA256SUMS, HTTPS, Zip-Slip, duplicates, slots, gating)"
    . $installScript
    . $uninstallScript

    $expandedDefaultBin = [System.Environment]::ExpandEnvironmentVariables("%LOCALAPPDATA%\Programs\Blood\bin")
    $baseRaw = "%SystemRoot%\system32;%USERPROFILE%\bin"

    $r1 = Add-BloodUserPathEntry -RawPath $baseRaw -EntryToAdd "%LOCALAPPDATA%\Programs\Blood\bin" -ExpandedEntry $expandedDefaultBin
    Assert-True ($r1.Changed -eq $true) "Add-BloodUserPathEntry appends Blood bin to unexpanded REG_EXPAND_SZ PATH"
    Assert-True ($r1.NewValue -eq "%SystemRoot%\system32;%USERPROFILE%\bin;%LOCALAPPDATA%\Programs\Blood\bin") "Add-BloodUserPathEntry preserves existing %VAR% tokens verbatim"

    $r2 = Add-BloodUserPathEntry -RawPath $r1.NewValue -EntryToAdd "%localappdata%\programs\blood\bin\" -ExpandedEntry $expandedDefaultBin
    Assert-True ($r2.Changed -eq $false) "Add-BloodUserPathEntry deduplicates case-insensitively with trailing slash"

    $r3 = Add-BloodUserPathEntry -RawPath ("%SystemRoot%\system32;$expandedDefaultBin\") -EntryToAdd "%LOCALAPPDATA%\Programs\Blood\bin" -ExpandedEntry $expandedDefaultBin
    Assert-True ($r3.Changed -eq $false) "Add-BloodUserPathEntry deduplicates raw %LOCALAPPDATA% form against already-expanded path"

    $u1 = Remove-BloodUserPathEntry -RawPath $r1.NewValue -EntriesToRemove @("%LOCALAPPDATA%\Programs\Blood\bin", $expandedDefaultBin)
    Assert-True ($u1.Changed -eq $true -and $u1.NewValue -eq $baseRaw) "Remove-BloodUserPathEntry removes Blood entry while preserving %SystemRoot% and %USERPROFILE%"

    $u2 = Remove-BloodUserPathEntry -RawPath ("%SystemRoot%\system32;$expandedDefaultBin\;%USERPROFILE%\bin") -EntriesToRemove @("%LOCALAPPDATA%\Programs\Blood\bin")
    Assert-True ($u2.Changed -eq $true -and $u2.NewValue -eq $baseRaw) "Remove-BloodUserPathEntry removes expanded entry when given raw %LOCALAPPDATA% token"

    $u3 = Remove-BloodUserPathEntry -RawPath $baseRaw -EntriesToRemove @("%LOCALAPPDATA%\Programs\Blood\bin")
    Assert-True ($u3.Changed -eq $false -and $u3.NewValue -eq $baseRaw) "Remove-BloodUserPathEntry is idempotent when entry is absent"

    $sampleSums = "# comment`n" + ("a" * 64) + "  blood-0.0.1-windows-x86_64.zip`n" + ("c" * 64) + " *subdir/blood-0.0.2-windows-x86_64.zip`n" + ("B" * 64) + " *blood-0.0.2-windows-x86_64.zip`n" + ("d" * 64) + "  ./blood-0.0.3-windows-x86_64.zip`n"
    Assert-True ((Find-BloodArchiveChecksum -ChecksumsContent $sampleSums -ArchiveFileName "blood-0.0.1-windows-x86_64.zip") -eq ("a" * 64)) "Find-BloodArchiveChecksum parses standard sha256sum entry"
    Assert-True ((Find-BloodArchiveChecksum -ChecksumsContent $sampleSums -ArchiveFileName "BLOOD-0.0.2-WINDOWS-X86_64.ZIP") -eq ("b" * 64)) "Find-BloodArchiveChecksum ignores subdir/ entry and matches exact filename case-insensitively"
    Assert-True ((Find-BloodArchiveChecksum -ChecksumsContent $sampleSums -ArchiveFileName "blood-0.0.3-windows-x86_64.zip") -eq ("d" * 64)) "Find-BloodArchiveChecksum accepts optional ./ prefix"
    $subdirOnlySums = ("e" * 64) + "  evil/blood-0.0.2-windows-x86_64.zip`n"
    Assert-True ($null -eq (Find-BloodArchiveChecksum -ChecksumsContent $subdirOnlySums -ArchiveFileName "blood-0.0.2-windows-x86_64.zip")) "Find-BloodArchiveChecksum rejects subdir-only basename spoofing"
    Assert-True ($null -eq (Find-BloodArchiveChecksum -ChecksumsContent $sampleSums -ArchiveFileName "missing.zip")) "Find-BloodArchiveChecksum returns null for missing archive"

    $conflictThrew = $false
    try {
        $conflictSums = ("a" * 64) + "  blood-0.0.2-windows-x86_64.zip`n" + ("b" * 64) + "  blood-0.0.2-windows-x86_64.zip`n"
        [void](Find-BloodArchiveChecksum -ChecksumsContent $conflictSums -ArchiveFileName "blood-0.0.2-windows-x86_64.zip")
    } catch {
        $conflictThrew = ($_.Exception.Message -match 'conflicting')
    }
    Assert-True $conflictThrew "Find-BloodArchiveChecksum fails closed on conflicting duplicate digests"

    $shaLockPath = Join-Path $WorkDir "archive-hash-lock.bin"
    [System.IO.File]::WriteAllBytes($shaLockPath, [byte[]]@(1, 2, 3, 4, 5))
    $shaLockExpected = Get-BloodFileSha256 -Path $shaLockPath
    $shaLockSums = Join-Path $WorkDir "archive-hash-lock-sums.txt"
    $shaLockRoot = Join-Path $WorkDir "install-archive-hash-lock"
    [System.IO.File]::WriteAllText($shaLockSums, "$shaLockExpected  archive-hash-lock.bin`n")
    $shaWriter = [System.IO.File]::Open($shaLockPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Write, [System.IO.FileShare]::ReadWrite)
    try {
        $shaShareRejected = $false
        try { [void](Get-BloodFileSha256 -Path $shaLockPath) } catch { $shaShareRejected = $true }
        Assert-True $shaShareRejected "Get-BloodFileSha256 rejects concurrent writer during archive verification"
        $copyShareRejected = $false
        try {
            [void](Invoke-BloodInstall -ArchivePath $shaLockPath -ChecksumsPath $shaLockSums -InstallRoot $shaLockRoot -NoPathUpdate -SkipDoctor)
        } catch { $copyShareRejected = ($_.Exception.GetBaseException() -is [System.IO.IOException]) }
        Assert-True $copyShareRejected "Offline archive snapshot rejects an already open writer"
        Assert-True (-not (Test-Path -LiteralPath $shaLockRoot)) "Concurrent writer refusal leaves install root absent"
    } finally { $shaWriter.Dispose() }
    Assert-True ((Get-BloodFileSha256 -Path $shaLockPath) -eq $shaLockExpected) "Get-BloodFileSha256 hashes after writer closes"

    # Mark the oversized fixture sparse through its owned handle; this needs no
    # elevation and avoids allocating a real 512 MiB file for the refusal test.
    if (-not ('BloodInstallerTestSparse' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
public static class BloodInstallerTestSparse {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool DeviceIoControl(SafeFileHandle file, uint code,
        IntPtr input, uint inputSize, IntPtr output, uint outputSize,
        out uint returned, IntPtr overlapped);
}
'@
    }
    $largeArchive = Join-Path $WorkDir "blood-0.0.1-windows-x86_64.zip"
    $largeSums = Join-Path $WorkDir "large-archive-sums.txt"
    $largeRoot = Join-Path $WorkDir "install-large-archive"
    $largeFile = [System.IO.File]::Create($largeArchive)
    try {
        $returned = [uint32]0
        if (-not [BloodInstallerTestSparse]::DeviceIoControl($largeFile.SafeFileHandle, 0x900c4,
                [IntPtr]::Zero, 0, [IntPtr]::Zero, 0, [ref]$returned, [IntPtr]::Zero)) {
            throw [System.ComponentModel.Win32Exception]::new([Runtime.InteropServices.Marshal]::GetLastWin32Error())
        }
        $largeFile.SetLength(512MB + 1)
    } finally { $largeFile.Dispose() }
    [System.IO.File]::WriteAllText($largeSums, ("0" * 64) + "  " + [System.IO.Path]::GetFileName($largeArchive) + "`n")
    $largeRejected = $false
    try {
        [void](Invoke-BloodInstall -ArchivePath $largeArchive -ChecksumsPath $largeSums -InstallRoot $largeRoot -NoPathUpdate -SkipDoctor)
    } catch { $largeRejected = ($_.Exception.Message -match 'Archive exceeds maximum size of 536870912 bytes') }
    Assert-True $largeRejected "Offline archive snapshot rejects a sparse file above 512 MiB before hashing"
    Assert-True (-not (Test-Path -LiteralPath $largeRoot)) "Oversized offline archive leaves install root absent"

    Assert-True ($null -ne (Assert-BloodHttpsUrl -Url "https://github.com/anomalyco/blood/releases/download/v0.0.2/blood-0.0.2-windows-x86_64.zip")) "Assert-BloodHttpsUrl accepts https:// URL"
    $httpRejected = $false
    try {
        [void](Assert-BloodHttpsUrl -Url "http://example.com/blood.zip")
    } catch {
        $httpRejected = ($_.Exception.Message -match 'non-HTTPS')
    }
    Assert-True $httpRejected "Assert-BloodHttpsUrl rejects http:// URL"

    # Reject duplicate normalized ZIP destinations (case-insensitive collision on NTFS)
    $dupZipPath = Join-Path $WorkDir "dup-dest.zip"
    $dupZip = [System.IO.Compression.ZipFile]::Open($dupZipPath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        $e1 = $dupZip.CreateEntry("bin/blood.exe")
        $s1 = $e1.Open(); $s1.WriteByte(65); $s1.Dispose()
        $e2 = $dupZip.CreateEntry("BIN/BLOOD.EXE")
        $s2 = $e2.Open(); $s2.WriteByte(66); $s2.Dispose()
    } finally {
        $dupZip.Dispose()
    }
    $dupRejected = $false
    try {
        Expand-BloodVerifiedArchive -ZipPath $dupZipPath -StageDir (Join-Path $WorkDir "dup-stage")
    } catch {
        $dupRejected = ($_.Exception.Message -match 'duplicate')
    }
    Assert-True $dupRejected "Expand-BloodVerifiedArchive rejects duplicate normalized ZIP destinations"

    # Long-path archive extraction regression: MAX_PATH-exceeding entry must extract on PS 5.1 & pwsh 7
    $longZipPath = Join-Path $WorkDir "long-dest.zip"
    $longEntry = "share/blood/std-store/" + ("x" * 80) + "/" + ("y" * 80) + "/" + ("z" * 80) + "/proof.lock"
    $longZip = [System.IO.Compression.ZipFile]::Open($longZipPath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        $longZipEntry = $longZip.CreateEntry($longEntry)
        $longZipStream = $longZipEntry.Open()
        try { $longZipStream.WriteByte(65) } finally { $longZipStream.Dispose() }
    } finally {
        $longZip.Dispose()
    }
    $longStage = Join-Path $WorkDir "long-stage"
    $longStageExtended = ConvertTo-BloodExtendedPath -Path $longStage
    $longCleanupOk = $false
    try {
        Expand-BloodVerifiedArchive -ZipPath $longZipPath -StageDir $longStage
        $longDest = [System.IO.Path]::GetFullPath((Join-Path $longStage ($longEntry.Replace('/', '\'))))
        Assert-True ($longDest.Length -gt 260) "Long-path regression destination exceeds MAX_PATH ($($longDest.Length) chars)"
        Assert-True ([System.IO.File]::Exists((ConvertTo-BloodExtendedPath -Path $longDest))) "Expand-BloodVerifiedArchive extracts archive entry beyond MAX_PATH"
    } finally {
        try {
            Remove-BloodPathForce -Root $WorkDir -Path $longStage
            $longCleanupOk = -not [System.IO.Directory]::Exists($longStageExtended)
        } catch {}
        if (-not $longCleanupOk -and [System.IO.Directory]::Exists($longStageExtended)) {
            try { [System.IO.Directory]::Delete($longStageExtended, $true) } catch {}
        }
        Remove-Item -LiteralPath $longZipPath -Force -ErrorAction SilentlyContinue
    }
    Assert-True $longCleanupOk "Remove-BloodPathForce removes long-path staged extraction tree"

    Assert-True ((ConvertTo-BloodExtendedPath -Path "C:\tmp\stage\proof.lock") -eq "\\?\C:\tmp\stage\proof.lock") "ConvertTo-BloodExtendedPath prefixes local drive path"
    Assert-True ((ConvertTo-BloodExtendedPath -Path "\\?\C:\tmp\stage\proof.lock") -eq "\\?\C:\tmp\stage\proof.lock") "ConvertTo-BloodExtendedPath leaves extended path unchanged"
    Assert-True ((ConvertTo-BloodExtendedPath -Path "\\server\share\proof.lock") -eq "\\?\UNC\server\share\proof.lock") "ConvertTo-BloodExtendedPath converts UNC path"
    Assert-True ((ConvertTo-BloodExtendedPath -Path "\\.\pipe\blood") -eq "\\.\pipe\blood") "ConvertTo-BloodExtendedPath leaves device paths unchanged"
    Assert-True ((ConvertTo-BloodExtendedPath -Path "/tmp/blood/proof.lock") -eq "/tmp/blood/proof.lock") "ConvertTo-BloodExtendedPath leaves non-Windows paths unchanged"
    Assert-True ((ConvertTo-BloodExtendedPath -Path "relative\proof.lock") -eq "relative\proof.lock") "ConvertTo-BloodExtendedPath leaves relative paths unchanged"
    Assert-True ((ConvertTo-BloodExtendedPath -Path "") -eq "") "ConvertTo-BloodExtendedPath leaves empty path unchanged"

    # Pure drive-root path construction (never touches R:\): extended drive roots keep their
    # rooted separator, containment uses one child separator, and ancestors stay rooted.
    $driveChain = Get-BloodOwnedPathChain -Root "R:\" -Path "R:\temp\blood-dl-12345\stage"
    Assert-True ($driveChain.RootPath -eq "\\?\R:\") "Get-BloodOwnedPathChain keeps extended drive root rooted (\\?\R:\)"
    Assert-True ($driveChain.FullPath -eq "\\?\R:\temp\blood-dl-12345\stage") "Get-BloodOwnedPathChain extends drive-root child with a single separator"
    Assert-True ($driveChain.RelativePath -eq "temp\blood-dl-12345\stage") "Get-BloodOwnedPathChain extracts drive-root relative path without dropping characters"
    Assert-True ($driveChain.Ancestors.Count -eq 3 -and $driveChain.Ancestors[0] -eq "\\?\R:\" -and $driveChain.Ancestors[1] -eq "\\?\R:\temp" -and $driveChain.Ancestors[2] -eq "\\?\R:\temp\blood-dl-12345") "Get-BloodOwnedPathChain constructs rooted drive-root ancestors with single separators"
    $driveExtChain = Get-BloodOwnedPathChain -Root "\\?\R:\" -Path "\\?\R:\temp\stage\"
    Assert-True ($driveExtChain.RootPath -eq "\\?\R:\" -and $driveExtChain.FullPath -eq "\\?\R:\temp\stage" -and $driveExtChain.RelativePath -eq "temp\stage" -and $driveExtChain.Ancestors.Count -eq 2 -and $driveExtChain.Ancestors[1] -eq "\\?\R:\temp") "Get-BloodOwnedPathChain normalizes extended drive root before trimming"
    $trimChain = Get-BloodOwnedPathChain -Root "C:\tmp\blood\" -Path "C:\tmp\blood\share\blood\std-store\"
    Assert-True ($trimChain.RootPath -eq "\\?\C:\tmp\blood" -and $trimChain.FullPath -eq "\\?\C:\tmp\blood\share\blood\std-store" -and $trimChain.RelativePath -eq "share\blood\std-store") "Get-BloodOwnedPathChain trims non-root trailing separators"

    # Regression (#2757): Resolve-BloodFileSystemPath / Resolve-BloodUninstallFileSystemPath
    $instFsAst = (Get-Command Resolve-BloodFileSystemPath).ScriptBlock.Ast.Body
    $uninstFsAst = (Get-Command Resolve-BloodUninstallFileSystemPath).ScriptBlock.Ast.Body
    Assert-True ($instFsAst.ParamBlock.Extent.Text -ceq $uninstFsAst.ParamBlock.Extent.Text) "Resolve-BloodFileSystemPath matches Resolve-BloodUninstallFileSystemPath parameters"
    Assert-True ($instFsAst.EndBlock.Extent.Text -ceq $uninstFsAst.EndBlock.Extent.Text) "Resolve-BloodFileSystemPath matches Resolve-BloodUninstallFileSystemPath body"
    $relUnitDir = Join-Path $WorkDir "rel-path-unit [1]"
    New-Item -ItemType Directory -Force -Path $relUnitDir | Out-Null
    $relSavedLoc = Get-Location
    $relProcCwd = [System.Environment]::CurrentDirectory
    try {
        Set-Location -LiteralPath $relUnitDir
        Assert-True (-not $relProcCwd.Equals($relUnitDir, [System.StringComparison]::OrdinalIgnoreCase)) "Process working directory differs from PowerShell location after Set-Location"
        Assert-True ((Resolve-BloodFileSystemPath -Path "root [a]\sub" -ParameterName "InstallRoot") -eq (Join-Path $relUnitDir "root [a]\sub")) "Resolve-BloodFileSystemPath resolves nonexistent bracketed relative path against PowerShell location"
        Assert-True ((Resolve-BloodUninstallFileSystemPath -Path "dist [b]/blood.zip" -ParameterName "ArchivePath") -eq (Join-Path $relUnitDir "dist [b]\blood.zip")) "Resolve-BloodUninstallFileSystemPath resolves forward-slash relative path against PowerShell location"
        Assert-True ((Resolve-BloodFileSystemPath -Path "..\sibling" -ParameterName "InstallRoot") -eq (Join-Path $WorkDir "sibling")) "Resolve-BloodFileSystemPath collapses parent traversal against PowerShell location"
        $missingDrive = $null
        foreach ($code in 90..68) {
            $dl = [char]$code
            if ($null -eq (Get-PSDrive -Name ([string]$dl) -ErrorAction SilentlyContinue)) { $missingDrive = $dl; break }
        }
        if ($null -ne $missingDrive) {
            $missingDrivePath = "$($missingDrive):\absent\blood"
            Assert-True ((Resolve-BloodFileSystemPath -Path $missingDrivePath -ParameterName "InstallRoot") -eq $missingDrivePath) "Resolve-BloodFileSystemPath preserves rooted missing-drive path"
        }
        $regExplicitThrew = $false
        try { [void](Resolve-BloodFileSystemPath -Path "HKCU:\Software\Blood" -ParameterName "InstallRoot") } catch { $regExplicitThrew = ($_.Exception.Message -match "Registry.*FileSystem") }
        Assert-True $regExplicitThrew "Resolve-BloodFileSystemPath rejects explicit Registry provider path"
        Set-Location -LiteralPath "HKCU:\"
        $regRelThrew = $false
        try { [void](Resolve-BloodFileSystemPath -Path "root" -ParameterName "InstallRoot") } catch { $regRelThrew = ($_.Exception.Message -match "Registry.*FileSystem") }
        Assert-True $regRelThrew "Resolve-BloodFileSystemPath rejects relative path from Registry provider location"
        $uninstRegRelThrew = $false
        try { [void](Resolve-BloodUninstallFileSystemPath -Path "root" -ParameterName "InstallRoot") } catch { $uninstRegRelThrew = ($_.Exception.Message -match "Registry.*FileSystem") }
        Assert-True $uninstRegRelThrew "Resolve-BloodUninstallFileSystemPath rejects relative path from Registry provider location"
        Assert-True ((Resolve-BloodFileSystemPath -Path "C:\abs\blood" -ParameterName "InstallRoot") -eq "C:\abs\blood") "Resolve-BloodFileSystemPath accepts absolute drive path from Registry location"
        Assert-True ((Resolve-BloodFileSystemPath -Path "\\server\share\blood" -ParameterName "InstallRoot") -eq "\\server\share\blood") "Resolve-BloodFileSystemPath accepts UNC path from Registry location"
        Assert-True ((Resolve-BloodFileSystemPath -Path "\\?\C:\abs\blood" -ParameterName "InstallRoot") -eq "\\?\C:\abs\blood") "Resolve-BloodFileSystemPath accepts extended-length path from Registry location"
    } finally {
        Set-Location -LiteralPath $relSavedLoc.Path
    }

    $missingCleanupPath = Join-Path $WorkDir "missing-cleanup-path"
    Remove-BloodPathForce -Root $WorkDir -Path $missingCleanupPath
    Assert-True (-not [System.IO.Directory]::Exists($missingCleanupPath)) "Remove-BloodPathForce treats missing path as a no-op"

    # Read-only clearing: read-only files and directories must be deleted, not deferred.
    $readOnlyRoot = Join-Path $WorkDir "readonly-cleanup-root"
    $readOnlyNested = Join-Path $readOnlyRoot "nested"
    New-Item -ItemType Directory -Force -Path $readOnlyNested | Out-Null
    $readOnlyFile = Join-Path $readOnlyNested "readonly.txt"
    [System.IO.File]::WriteAllText($readOnlyFile, "readonly-content")
    [System.IO.File]::SetAttributes($readOnlyFile, [System.IO.FileAttributes]::ReadOnly)
    [System.IO.File]::SetAttributes($readOnlyNested, [System.IO.FileAttributes]::ReadOnly)
    Assert-True (([System.IO.File]::GetAttributes($readOnlyFile) -band [System.IO.FileAttributes]::ReadOnly) -ne 0) "Read-only cleanup fixture has ReadOnly attribute set"
    Remove-BloodPathForce -Root $WorkDir -Path $readOnlyRoot
    Assert-True (-not (Test-Path -LiteralPath $readOnlyRoot)) "Remove-BloodPathForce clears ReadOnly attributes and removes file/directory tree"

    $junctionTarget = Join-Path $WorkDir "junction-target"
    $junctionTree = Join-Path $WorkDir "junction-tree"
    New-Item -ItemType Directory -Force -Path $junctionTarget, $junctionTree | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $junctionTarget "keep.txt"), "keep")
    $junctionLink = Join-Path $junctionTree "link"
    & $env:ComSpec /c "mklink /J `"$junctionLink`" `"$junctionTarget`"" | Out-Null
    Assert-True (Test-Path -LiteralPath $junctionLink) "Test setup created directory junction"
    Remove-BloodPathForce -Root $WorkDir -Path $junctionTree
    Assert-True (-not (Test-Path -LiteralPath $junctionTree)) "Remove-BloodPathForce removes tree containing junction"
    Assert-True (Test-Path -LiteralPath (Join-Path $junctionTarget "keep.txt")) "Remove-BloodPathForce does not follow junction into target"

    # Long-path installer slot cleanup (inactive old std-store slot under MAX_PATH limit)
    $slotCleanupRoot = Join-Path $WorkDir "slot-cleanup-root"
    $oldSlotFull = Join-Path $slotCleanupRoot "share\blood\std-store-0.0.1-abcdef012345"
    $oldDeepRel = "k2-std\" + ("q" * 80) + "\" + ("r" * 80) + "\" + ("s" * 80) + "\proofs"
    $oldDeepDir = Join-Path $oldSlotFull $oldDeepRel
    $oldDeepFile = Join-Path $oldDeepDir "proof.lock"
    New-BloodDirectoryForce -Path $oldDeepDir
    [System.IO.File]::WriteAllBytes((ConvertTo-BloodExtendedPath -Path $oldDeepFile), [byte[]]@(1))
    Assert-True ($oldDeepFile.Length -gt 260) "Long-path cleanup fixture exceeds MAX_PATH ($($oldDeepFile.Length) chars)"
    Remove-BloodTombstones -Root $slotCleanupRoot -ActiveStdStoreSlot "std-store-0.0.2-abcdef012345" -OwnedFiles @() -OwnedDirs @() -OwnedTombstones @()
    $oldSlotTombs = @(Get-ChildItem -LiteralPath (Join-Path $slotCleanupRoot "share\blood") -Filter ".std-store-*.old-*" -Force -ErrorAction SilentlyContinue)
    Assert-True ($oldSlotTombs.Count -eq 0) "Remove-BloodTombstones removed the old-slot tombstone after rename (not just renamed it)"
    Assert-True (-not [System.IO.Directory]::Exists((ConvertTo-BloodExtendedPath -Path $oldSlotFull))) "Remove-BloodTombstones reaps long-path inactive std-store slot"

    # Intermediate reparse point (junction) must refuse recursive cleanup without changing outside target
    $ancestorRoot = Join-Path $WorkDir "ancestor-reparse-root"
    $ancestorOutside = Join-Path $WorkDir "ancestor-reparse-outside"
    $ancestorShare = Join-Path $ancestorRoot "share"
    New-Item -ItemType Directory -Force -Path $ancestorShare, $ancestorOutside | Out-Null
    $ancestorSlotName = "std-store-0.0.1-abcdef012345"
    $ancestorOutsideSlot = Join-Path $ancestorOutside $ancestorSlotName
    New-Item -ItemType Directory -Force -Path $ancestorOutsideSlot | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $ancestorOutsideSlot "keep.txt"), "keep-outside")
    $ancestorJunction = Join-Path $ancestorShare "blood"
    & $env:ComSpec /c "mklink /J `"$ancestorJunction`" `"$ancestorOutside`"" | Out-Null
    Assert-True (Test-Path -LiteralPath $ancestorJunction) "Test setup created intermediate share\blood junction"
    $ancestorRefused = $false
    try {
        Remove-BloodPathForce -Root $ancestorRoot -Path (Join-Path $ancestorJunction $ancestorSlotName)
    } catch {
        $ancestorRefused = ($_.Exception.Message -match 'reparse point')
    }
    Assert-True $ancestorRefused "Remove-BloodPathForce refuses cleanup through intermediate junction ancestor"
    Assert-True (Test-Path -LiteralPath (Join-Path $ancestorOutsideSlot "keep.txt")) "Remove-BloodPathForce left outside junction target unchanged"
    Remove-BloodTombstones -Root $ancestorRoot -ActiveStdStoreSlot "std-store-0.0.2-abcdef012345" -OwnedFiles @() -OwnedDirs @() -OwnedTombstones @()
    Assert-True (Test-Path -LiteralPath (Join-Path $ancestorOutsideSlot "keep.txt")) "Remove-BloodTombstones refused inactive slot reap through intermediate junction"
    $ancestorTombs = @(Get-ChildItem -LiteralPath $ancestorOutside -Filter ".*.old-*" -Force -ErrorAction SilentlyContinue)
    Assert-True ($ancestorTombs.Count -eq 0) "Remove-BloodTombstones did not rename or tombstone outside junction target"
    [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $ancestorJunction), $false)
    Remove-BloodPathForce -Root $WorkDir -Path $ancestorRoot
    Remove-BloodPathForce -Root $WorkDir -Path $ancestorOutside

    # Long-path uninstall helper preserves locked-file deferral and removes after unlock
    $uninstallSlotRoot = Join-Path $WorkDir "uninstall-long-path-root"
    $uninstallSlotDir = Join-Path $uninstallSlotRoot "share\blood\std-store-0.0.1-abcdef012345"
    $uninstallDeepRel = "k2-std\" + ("u" * 80) + "\" + ("v" * 80) + "\" + ("w" * 80)
    $uninstallDeepDir = Join-Path $uninstallSlotDir $uninstallDeepRel
    $uninstallDeepFile = Join-Path $uninstallDeepDir "proof.lock"
    New-BloodDirectoryForce -Path $uninstallDeepDir
    [System.IO.File]::WriteAllBytes((ConvertTo-BloodExtendedPath -Path $uninstallDeepFile), [byte[]]@(1))
    Assert-True ($uninstallDeepFile.Length -gt 260) "Long-path uninstall fixture exceeds MAX_PATH ($($uninstallDeepFile.Length) chars)"
    $lockStream = [System.IO.File]::Open((ConvertTo-BloodExtendedPath -Path $uninstallDeepFile), [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    try {
        $lockedRemoved = Remove-BloodDirectoryItem -Root $uninstallSlotRoot -DirPath $uninstallSlotDir
        Assert-True (-not $lockedRemoved) "Remove-BloodDirectoryItem defers long-path directory containing locked file"
        Assert-True ([System.IO.Directory]::Exists((ConvertTo-BloodExtendedPath -Path $uninstallSlotDir))) "Locked long-path directory remains after deferred removal"
    } finally {
        $lockStream.Dispose()
    }
    Assert-True (Remove-BloodDirectoryItem -Root $uninstallSlotRoot -DirPath $uninstallSlotDir) "Remove-BloodDirectoryItem removes long-path directory after unlock"
    Assert-True (-not [System.IO.Directory]::Exists((ConvertTo-BloodExtendedPath -Path $uninstallSlotDir))) "Long-path directory is gone after uninstall retry"

    # Uninstaller recursive cleanup must also refuse an intermediate junction ancestor
    $unAncRoot = Join-Path $WorkDir "uninstall-ancestor-root"
    $unAncOutside = Join-Path $WorkDir "uninstall-ancestor-outside"
    $unAncShare = Join-Path $unAncRoot "share"
    New-Item -ItemType Directory -Force -Path $unAncShare, $unAncOutside | Out-Null
    $unAncSlotName = "std-store-0.0.1-abcdef012345"
    $unAncOutsideSlot = Join-Path $unAncOutside $unAncSlotName
    New-Item -ItemType Directory -Force -Path $unAncOutsideSlot | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $unAncOutsideSlot "keep.txt"), "keep-outside")
    $unAncJunction = Join-Path $unAncShare "blood"
    & $env:ComSpec /c "mklink /J `"$unAncJunction`" `"$unAncOutside`"" | Out-Null
    Assert-True (Test-Path -LiteralPath $unAncJunction) "Test setup created uninstall intermediate share\blood junction"
    $unAncRefused = $false
    try {
        [void](Remove-BloodDirectoryItem -Root $unAncRoot -DirPath (Join-Path $unAncJunction $unAncSlotName))
    } catch {
        $unAncRefused = ($_.Exception.Message -match 'reparse point')
    }
    Assert-True $unAncRefused "Remove-BloodDirectoryItem refuses cleanup through intermediate junction ancestor"
    Assert-True (Test-Path -LiteralPath (Join-Path $unAncOutsideSlot "keep.txt")) "Remove-BloodDirectoryItem left outside junction target unchanged"
    [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $unAncJunction), $false)
    Remove-BloodPathForce -Root $WorkDir -Path $unAncRoot
    Remove-BloodPathForce -Root $WorkDir -Path $unAncOutside

    # Linked installation root (junction) must fail closed before install/uninstall mutations,
    # leaving intact files, manifest, and bin files unchanged.
    $linkedTarget = Join-Path $WorkDir "linked-root-target"
    $linkedBin = Join-Path $linkedTarget "bin"
    New-Item -ItemType Directory -Force -Path $linkedBin | Out-Null
    $linkedIntact = Join-Path $linkedTarget "intact.txt"
    $linkedBinExe = Join-Path $linkedBin "blood.exe"
    $linkedManifest = Join-Path $linkedTarget ".blood-install-manifest.json"
    $linkedUninstall = Join-Path $linkedTarget "uninstall.ps1"
    [System.IO.File]::WriteAllText($linkedIntact, "keep-intact")
    [System.IO.File]::WriteAllText($linkedBinExe, "keep-exe")
    [System.IO.File]::WriteAllText($linkedUninstall, "throw 'should-not-run'")
    $linkedManifestObj = [ordered]@{
        schema_version = 1
        product = "blood"
        version = "0.0.1"
        path_updated = $false
        owned_files = @("intact.txt", "bin\blood.exe", "uninstall.ps1")
        owned_dirs = @()
        owned_tombstones = @()
    }
    [System.IO.File]::WriteAllText($linkedManifest, ($linkedManifestObj | ConvertTo-Json -Depth 4))
    $linkedManifestBefore = [System.IO.File]::ReadAllText($linkedManifest)
    $linkedRoot = Join-Path $WorkDir "linked-install-root"
    & $env:ComSpec /c "mklink /J `"$linkedRoot`" `"$linkedTarget`"" | Out-Null
    Assert-True (Test-Path -LiteralPath $linkedRoot) "Test setup created linked installation root junction"
    $linkedInstallRefused = $false
    try {
        [void](Invoke-BloodInstall -ArchivePath (Join-Path $WorkDir "missing-linked.zip") -ChecksumsPath (Join-Path $WorkDir "missing-linked-sums.txt") -InstallRoot $linkedRoot -NoPathUpdate -SkipDoctor)
    } catch {
        $linkedInstallRefused = ($_.Exception.Message -match 'reparse point')
    }
    Assert-True $linkedInstallRefused "Invoke-BloodInstall rejects reparse installation root before archive or mutation"
    $linkedUninstallRefused = $false
    try {
        [void](Invoke-BloodUninstall -InstallRoot $linkedRoot -NoPathUpdate)
    } catch {
        $linkedUninstallRefused = ($_.Exception.Message -match 'reparse point')
    }
    Assert-True $linkedUninstallRefused "Invoke-BloodUninstall rejects reparse installation root before deletion"
    Assert-True (([System.IO.File]::ReadAllText($linkedIntact)) -eq "keep-intact" -and ([System.IO.File]::ReadAllText($linkedBinExe)) -eq "keep-exe") "Linked root refusal left intact and owned bin files unchanged"
    Assert-True (([System.IO.File]::ReadAllText($linkedManifest)) -eq $linkedManifestBefore -and (Test-Path -LiteralPath $linkedUninstall)) "Linked root refusal left manifest and uninstall.ps1 unchanged"
    Assert-True (@(Get-ChildItem -LiteralPath $linkedTarget -Filter ".stage-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "Linked root refusal did not create stage directory"
    [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $linkedRoot), $false)
    Remove-BloodPathForce -Root $WorkDir -Path $linkedTarget

    # Blank manifest owned_files entries must be rejected in preflight before any earlier owned file is deleted.
    $blankRoot = Join-Path $WorkDir "blank-owned-files-root"
    $blankBin = Join-Path $blankRoot "bin"
    New-Item -ItemType Directory -Force -Path $blankBin | Out-Null
    $blankExe = Join-Path $blankBin "blood.exe"
    [System.IO.File]::WriteAllText($blankExe, "keep-owned-exe")
    $blankManifest = Join-Path $blankRoot ".blood-install-manifest.json"
    $blankManifestObj = [ordered]@{
        schema_version = 1
        product = "blood"
        version = "0.0.1"
        path_updated = $false
        owned_files = @("bin\blood.exe", "")
        owned_dirs = @()
        owned_tombstones = @()
    }
    [System.IO.File]::WriteAllText($blankManifest, ($blankManifestObj | ConvertTo-Json -Depth 4))
    $blankUninstallRefused = $false
    try {
        [void](Invoke-BloodUninstall -InstallRoot $blankRoot -NoPathUpdate)
    } catch {
        $blankUninstallRefused = ($_.Exception.Message -match 'owned_files')
    }
    Assert-True $blankUninstallRefused "Invoke-BloodUninstall rejects blank owned_files entry in preflight"
    Assert-True (Test-Path -LiteralPath $blankExe) "blank owned_files uninstall refusal left earlier owned file intact"
    $blankInstallRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", (Join-Path $WorkDir "missing-blank.zip"),
        "-ChecksumsPath", (Join-Path $WorkDir "missing-blank-sums.txt"),
        "-InstallRoot", $blankRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($blankInstallRun.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($blankInstallRun.Stdout + $blankInstallRun.Stderr)) -match 'owned_files') -and (Test-Path -LiteralPath $blankExe)) "install.ps1 rejects blank owned_files entry before archive or mutation"
    Remove-BloodPathForce -Root $WorkDir -Path $blankRoot

    Assert-True (Test-BloodZipEntrySafe -StageRootFull "C:\tmp\stage" -EntryFullName "bin/blood.exe") "Zip-Slip guard accepts bin/blood.exe"
    Assert-True (-not (Test-BloodZipEntrySafe -StageRootFull "C:\tmp\stage" -EntryFullName "../escape.exe")) "Zip-Slip guard rejects ../escape.exe"
    Assert-True (-not (Test-BloodZipEntrySafe -StageRootFull "C:\tmp\stage" -EntryFullName "C:\Windows\evil.exe")) "Zip-Slip guard rejects rooted drive path"
    Assert-True (Test-BloodPathInsideRoot -RootFull "C:\tmp\blood" -RelativePath "share\blood\std-store") "Containment accepts share\blood\std-store"
    Assert-True (-not (Test-BloodPathInsideRoot -RootFull "C:\tmp\blood" -RelativePath "..\other")) "Containment rejects ..\other"

    Assert-True ((Get-BloodStdStoreSlotName -Version "0.0.2" -Sha256 "abcdef0123456789abcdef") -eq "std-store-0.0.2-abcdef012345") "Get-BloodStdStoreSlotName formats std-store-<ver>-<sha12>"
    Assert-True (-not (Get-BloodStdStoreSlotName -Version "../evil" -Sha256 "abcdef0123456789").Contains("..")) "Get-BloodStdStoreSlotName sanitizes traversal sequences"

    # P0 regression unit tests: ownership-strict std-store slot and tombstone classifiers
    Assert-True (Test-BloodOwnedStdStoreDirName -Name "std-store") "Owned slot classifier accepts exact legacy std-store"
    Assert-True (Test-BloodOwnedStdStoreDirName -Name "std-store-0.0.2-abcdef012345") "Owned slot classifier accepts std-store-<ver>-<sha12>"
    Assert-True (-not (Test-BloodOwnedStdStoreDirName -Name "std-store-notes")) "Owned slot classifier rejects unowned std-store-notes"
    Assert-True (-not (Test-BloodOwnedStdStoreDirName -Name "std-store-user-custom")) "Owned slot classifier rejects unowned std-store-user-custom"
    Assert-True (-not (Test-BloodOwnedStdStoreDirName -Name "std-store-0.0.2-nothex123456")) "Owned slot classifier rejects non-hex suffix"
    Assert-True (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share\blood\std-store") "Std-store owned-dir classifier accepts legacy share\blood\std-store"
    Assert-True (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share/blood/std-store-0.0.2-abcdef012345/") "Std-store owned-dir classifier accepts versioned slot with slashes"
    Assert-True (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share\blood\std-store-0.0.2-abcdef012345\k2-std") "Std-store owned-dir classifier accepts nested std-store subdirectory"
    Assert-True (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share\blood\custom-slot" -SlotNames @("custom-slot")) "Std-store owned-dir classifier accepts explicit recorded slot name"
    Assert-True (-not (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share\blood\skill")) "Std-store owned-dir classifier rejects share\blood\skill"
    Assert-True (-not (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share\blood\migrations")) "Std-store owned-dir classifier rejects share\blood\migrations"
    Assert-True (-not (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share\blood\std-store-notes")) "Std-store owned-dir classifier rejects non-owned std-store-notes"
    Assert-True (-not (Test-BloodStdStoreOwnedDirRelPath -RelativePath "share\blood")) "Std-store owned-dir classifier rejects share\blood parent"
    $tombStamp = "20261212T010203456Z-abcdef"
    Assert-True ((Get-BloodOrphanDirTombstonePath -ParentDir "C:\b\extra" -LeafName "old-out" -Stamp $tombStamp -FallbackDirs @("C:\b")) -eq "C:\b\extra\.old-out.old-$tombStamp") "Orphan dir tombstone keeps original leaf when within 247 chars"
    $exact247Leaf = "x" * (247 - 3 - 1 - 5 - $tombStamp.Length)
    $exact247Tomb = Get-BloodOrphanDirTombstonePath -ParentDir "C:\" -LeafName $exact247Leaf -Stamp $tombStamp -FallbackDirs @("C:\")
    Assert-True ($exact247Tomb.Length -eq 247 -and $exact247Tomb -eq "C:\.$exact247Leaf.old-$tombStamp") "Orphan dir tombstone keeps original leaf at exact 247-char boundary on drive root"
    $over247Tomb = Get-BloodOrphanDirTombstonePath -ParentDir "C:\" -LeafName ($exact247Leaf + "x") -Stamp $tombStamp -FallbackDirs @("C:\")
    Assert-True ($over247Tomb -eq "C:\.d.old-$tombStamp") "Orphan dir tombstone shortens leaf in same parent at 248 chars without double backslash"
    $over255LeafTomb = Get-BloodOrphanDirTombstonePath -ParentDir "C:\b" -LeafName ("y" * 230) -Stamp $tombStamp -FallbackDirs @("C:\b")
    Assert-True ($over255LeafTomb -eq "C:\b\.d.old-$tombStamp") "Orphan dir tombstone shortens leaf whose naive tombstone exceeds 255-char NTFS segment limit"
    $deepShareParent = "C:\b\share\blood\" + ("p" * 205)
    Assert-True ((Get-BloodOrphanDirTombstonePath -ParentDir $deepShareParent -LeafName "c" -Stamp $tombStamp -FallbackDirs @("C:\b\share\blood", "C:\b")) -eq "C:\b\share\blood\.d.old-$tombStamp") "Orphan dir tombstone falls back to share\blood when parent is too deep"
    $root197 = "C:\" + ("r" * 194)
    $root197Share = "$root197\share\blood"
    $root197Tomb = Get-BloodOrphanDirTombstonePath -ParentDir "$root197Share\pppppppppppppppp" -LeafName "c" -Stamp $tombStamp -FallbackDirs @($root197Share, $root197)
    Assert-True ($root197Tomb -eq "$root197Share\.d.old-$tombStamp" -and $root197Tomb.Length -le 247) "Orphan dir tombstone fits inside share\blood for 197-char install root"
    $root205 = "C:\" + ("r" * 202)
    $root205Tomb = Get-BloodOrphanDirTombstonePath -ParentDir "$root205\share\blood\sub" -LeafName "c" -Stamp $tombStamp -FallbackDirs @("$root205\share\blood", $root205)
    Assert-True ($root205Tomb -eq "$root205\.d.old-$tombStamp" -and $root205Tomb.Length -le 247) "Orphan dir tombstone falls back to install root when share\blood exceeds 247 chars"
    $uncRoot = "\\server\share\blood"
    $uncDeep = "$uncRoot\" + ("u" * 200)
    Assert-True ((Get-BloodOrphanDirTombstonePath -ParentDir $uncDeep -LeafName "c" -Stamp $tombStamp -FallbackDirs @($uncRoot)) -eq "$uncRoot\.d.old-$tombStamp") "Orphan dir tombstone preserves UNC fallback path cleanly"
    Assert-True (Test-BloodOwnedTombstoneItem -Name ".blood.old-20261212T010203456Z-abcdef.exe" -IsDirectory $false -Scope "bin" -OwnedFiles @("bin\blood.exe")) "Tombstone classifier accepts owned bin\blood.exe tombstone"
    Assert-True (Test-BloodOwnedTombstoneItem -Name ".LICENSE.old-20261212T010203456Z-abcdef" -IsDirectory $false -Scope "root" -OwnedFiles @("LICENSE")) "Tombstone classifier accepts extensionless owned root tombstone"
    Assert-True (-not (Test-BloodOwnedTombstoneItem -Name ".notes.old-draft" -IsDirectory $true -Scope "root" -OwnedFiles @("LICENSE"))) "Tombstone classifier rejects unowned .notes.old-draft dir"
    Assert-True (-not (Test-BloodOwnedTombstoneItem -Name ".notes.old-draft" -IsDirectory $false -Scope "bin" -OwnedFiles @("bin\blood.exe"))) "Tombstone classifier rejects non-timestamp .notes.old-draft file"
    Assert-True (-not (Test-BloodOwnedTombstoneItem -Name ".notes.old-20261212T010203456Z-abcdef.txt" -IsDirectory $false -Scope "root" -OwnedFiles @("LICENSE"))) "Tombstone classifier rejects unowned file even with matching UTC timestamp"
    Assert-True (-not (Test-BloodOwnedTombstoneItem -Name ".blood.old-20261212T010203456Z-abcdef.exe" -IsDirectory $true -Scope "bin" -OwnedFiles @("bin\blood.exe"))) "Tombstone classifier rejects directory in bin scope"
    Assert-True (Test-BloodOwnedTombstoneItem -Name ".std-store-0.0.1-abcdef012345.old-20261212T010203456Z-abcdef" -IsDirectory $true -Scope "share-blood") "Tombstone classifier accepts owned std-store slot dir tombstone"
    Assert-True (-not (Test-BloodOwnedTombstoneItem -Name ".std-store-notes.old-20261212T010203456Z-abcdef" -IsDirectory $true -Scope "share-blood")) "Tombstone classifier rejects unowned std-store-notes dir tombstone"
    Assert-True (-not (Test-BloodUninstallOwnedTombstoneItem -Name ".notes.old-draft" -IsDirectory $true -Scope "root" -OwnedFiles @("LICENSE"))) "Uninstall tombstone classifier rejects unowned .notes.old-draft dir"
    Assert-True (Test-BloodUninstallOwnedTombstoneItem -Name ".blood.old-20261212T010203456Z.exe" -IsDirectory $false -Scope "bin" -OwnedFiles @("bin\blood.exe")) "Uninstall tombstone classifier accepts owned uninstall tombstone"

    # Blood binary and std-store directory classifiers used to defer std-store while blood.exe runs
    Assert-True (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\blood.exe") "Blood binary classifier accepts bin\blood.exe"
    Assert-True (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin/BLOOD.EXE") "Blood binary classifier accepts case-insensitive forward-slash bin/BLOOD.EXE"
    Assert-True (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\blood-0.0.21.exe") "Blood binary classifier accepts versioned bin\blood-0.0.21.exe"
    Assert-True (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\.blood.old-20261212T010203456Z.exe") "Blood binary classifier accepts blood.exe tombstone"
    Assert-True (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\.blood.old-20261212T010203456Z-abcdef.exe") "Blood binary classifier accepts suffixed blood.exe tombstone"
    Assert-True (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\.blood-0.0.21.old-20261212T010203456Z.exe") "Blood binary classifier accepts versioned blood.exe tombstone"
    Assert-True (-not (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\bdev.exe")) "Blood binary classifier rejects bin\bdev.exe"
    Assert-True (-not (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\sub\blood.exe")) "Blood binary classifier rejects nested bin\sub\blood.exe"
    Assert-True (-not (Test-BloodUninstallBloodBinaryRelPath -RelativePath "blood.exe")) "Blood binary classifier rejects root-level blood.exe"
    Assert-True (-not (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\.bdev.old-20261212T010203456Z.exe")) "Blood binary classifier rejects bdev tombstone"
    Assert-True (-not (Test-BloodUninstallBloodBinaryRelPath -RelativePath "bin\.notes.old-draft")) "Blood binary classifier rejects unrelated dotfile"
    Assert-True (-not (Test-BloodUninstallBloodBinaryRelPath -RelativePath "")) "Blood binary classifier rejects empty path"
    Assert-True (Test-BloodUninstallBloodBinaryTombstoneRelPath -RelativePath "bin\.blood.old-20261212T010203456Z.exe") "Blood binary tombstone classifier accepts blood.exe tombstone"
    Assert-True (Test-BloodUninstallBloodBinaryTombstoneRelPath -RelativePath "bin\.blood-0.0.21.old-20261212T010203456Z-abcdef.exe") "Blood binary tombstone classifier accepts suffixed versioned tombstone"
    Assert-True (-not (Test-BloodUninstallBloodBinaryTombstoneRelPath -RelativePath "bin\blood.exe")) "Blood binary tombstone classifier rejects live bin\blood.exe"
    Assert-True (-not (Test-BloodUninstallBloodBinaryTombstoneRelPath -RelativePath "bin\.bdev.old-20261212T010203456Z.exe")) "Blood binary tombstone classifier rejects bdev tombstone"

    Assert-True (Test-BloodUninstallStdStoreDirRelPath -RelativePath "share\blood\std-store") "Std-store dir classifier accepts legacy share\blood\std-store"
    Assert-True (Test-BloodUninstallStdStoreDirRelPath -RelativePath "share\blood\std-store-0.0.21-abcdef012345") "Std-store dir classifier accepts versioned slot"
    Assert-True (Test-BloodUninstallStdStoreDirRelPath -RelativePath "share/blood/std-store-custom/" -ActiveSlotName "std-store-custom") "Std-store dir classifier accepts matching active slot name"
    Assert-True (-not (Test-BloodUninstallStdStoreDirRelPath -RelativePath "share\blood\std-store-user-custom" -ActiveSlotName "std-store-0.0.21-abcdef012345")) "Std-store dir classifier rejects non-matching unowned slot name"
    Assert-True (-not (Test-BloodUninstallStdStoreDirRelPath -RelativePath "share\blood\skill")) "Std-store dir classifier rejects share\blood\skill"
    Assert-True (-not (Test-BloodUninstallStdStoreDirRelPath -RelativePath "share\blood\migrations")) "Std-store dir classifier rejects share\blood\migrations"
    Assert-True (-not (Test-BloodUninstallStdStoreDirRelPath -RelativePath "share\blood\std-store\nested")) "Std-store dir classifier rejects nested std-store subdirectory"

    # Atomic std-store directory removal: a locked child leaves sibling files untouched, then removes cleanly after unlock
    $atomicRoot = Join-Path $WorkDir "uninstall-atomic-slot-root"
    $atomicSlot = Join-Path $atomicRoot "share\blood\std-store-0.0.1-abcdef012345"
    $atomicSibling = Join-Path $atomicSlot "sysroot.k2"
    $atomicDeepDir = Join-Path $atomicSlot ("k2-std\" + ("a" * 80) + "\" + ("b" * 80))
    $atomicLocked = Join-Path $atomicDeepDir "memo.pack"
    New-BloodDirectoryForce -Path $atomicDeepDir
    [System.IO.File]::WriteAllText($atomicSibling, "sysroot")
    [System.IO.File]::WriteAllBytes((ConvertTo-BloodExtendedPath -Path $atomicLocked), [byte[]]@(1, 2, 3))
    $atomicFs = [System.IO.File]::Open((ConvertTo-BloodExtendedPath -Path $atomicLocked), [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    try {
        $atomicRes = Remove-BloodStdStoreDirectoryAtomic -Root $atomicRoot -DirPath $atomicSlot
        Assert-True (-not $atomicRes.Removed) "Remove-BloodStdStoreDirectoryAtomic returns Removed=false when a child is locked"
        Assert-True ($atomicRes.DeferredPath -eq $atomicSlot) "Remove-BloodStdStoreDirectoryAtomic reports the original slot path when rename is rejected"
        Assert-True (Test-Path -LiteralPath $atomicSibling) "Remove-BloodStdStoreDirectoryAtomic preserves sibling unlocked files when rename is rejected"
    } finally {
        $atomicFs.Dispose()
    }
    # Memory-mapped child file also rejects the rename and leaves sibling files intact
    $atomicMapped = Join-Path $atomicSlot "mapped.pack"
    [System.IO.File]::WriteAllBytes($atomicMapped, [byte[]]@(9, 8, 7, 6))
    $atomicMmf = [System.IO.MemoryMappedFiles.MemoryMappedFile]::CreateFromFile($atomicMapped, [System.IO.FileMode]::Open, [NullString]::Value, 0, [System.IO.MemoryMappedFiles.MemoryMappedFileAccess]::Read)
    $atomicView = $null
    $atomicDeferredTomb = $null
    try {
        $atomicView = $atomicMmf.CreateViewAccessor(0, 0, [System.IO.MemoryMappedFiles.MemoryMappedFileAccess]::Read)
        $atomicMapRes = Remove-BloodStdStoreDirectoryAtomic -Root $atomicRoot -DirPath $atomicSlot
        Assert-True ((-not $atomicMapRes.Removed) -and ($atomicMapRes.DeferredPath -eq $atomicSlot)) "Remove-BloodStdStoreDirectoryAtomic defers slot while mapping handle is open"
        Assert-True (Test-Path -LiteralPath $atomicSibling) "Remove-BloodStdStoreDirectoryAtomic preserves sibling sysroot.k2 while mapping handle is open"
        # After closing the MemoryMappedFile handle while keeping the view alive, NTFS either
        # removes the slot cleanly, defers the live slot intact, or defers its renamed tombstone.
        $atomicMmf.Dispose()
        $atomicMmf = $null
        $atomicViewOnlyRes = Remove-BloodStdStoreDirectoryAtomic -Root $atomicRoot -DirPath $atomicSlot
        Assert-True ($atomicView.ReadByte(0) -eq 9) "Mapped view stays readable after disposing MemoryMappedFile handle during slot removal"
        if ($atomicViewOnlyRes.Removed) {
            Assert-True (-not (Test-Path -LiteralPath $atomicSlot)) "Handle-closed mapped view slot removal removed the slot cleanly"
        } elseif ($atomicViewOnlyRes.DeferredPath -eq $atomicSlot) {
            Assert-True (Test-Path -LiteralPath $atomicSibling) "Handle-closed mapped view deferral kept slot and sibling intact"
        } else {
            Assert-True ((-not (Test-Path -LiteralPath $atomicSlot)) -and (Test-Path -LiteralPath $atomicViewOnlyRes.DeferredPath)) "Handle-closed mapped view deferral moved live slot to deferred tombstone"
            $atomicDeferredTomb = $atomicViewOnlyRes.DeferredPath
        }
    } finally {
        if ($null -ne $atomicView) { $atomicView.Dispose() }
        if ($null -ne $atomicMmf) { $atomicMmf.Dispose() }
    }
    if ($null -ne $atomicDeferredTomb) {
        Remove-BloodPathForce -Root $atomicRoot -Path $atomicDeferredTomb
    }
    $atomicDone = Remove-BloodStdStoreDirectoryAtomic -Root $atomicRoot -DirPath $atomicSlot
    Assert-True ($atomicDone.Removed -and -not (Test-Path -LiteralPath $atomicSlot)) "Remove-BloodStdStoreDirectoryAtomic removes the slot after unlock"
    $atomicTombs = @(Get-ChildItem -LiteralPath (Join-Path $atomicRoot "share\blood") -Force -ErrorAction SilentlyContinue)
    Assert-True ($atomicTombs.Count -eq 0) "Remove-BloodStdStoreDirectoryAtomic leaves no lingering tombstone after clean removal"

    # Extended drive roots keep their trailing backslash; non-root paths drop trailing separators
    Assert-True ((Remove-BloodTrailingSeparators -Path "C:\") -eq "C:\") "Remove-BloodTrailingSeparators preserves X:\"
    Assert-True ((Remove-BloodTrailingSeparators -Path "\\?\C:\") -eq "\\?\C:\") "Remove-BloodTrailingSeparators preserves \\?\X:\"
    Assert-True ((Remove-BloodTrailingSeparators -Path "C:\tmp\blood\") -eq "C:\tmp\blood") "Remove-BloodTrailingSeparators trims non-root trailing backslash"

    # Atomic std-store directory removal fails closed through a reparse-point ancestor
    $atomicAncRoot = Join-Path $WorkDir "uninstall-atomic-anc-root"
    $atomicAncOutside = Join-Path $WorkDir "uninstall-atomic-anc-outside"
    $atomicAncSlot = "std-store-0.0.1-abcdef012345"
    New-Item -ItemType Directory -Force -Path (Join-Path $atomicAncRoot "share"), (Join-Path $atomicAncOutside $atomicAncSlot) | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $atomicAncOutside "$atomicAncSlot\keep.txt"), "keep")
    $atomicAncJunc = Join-Path $atomicAncRoot "share\blood"
    & $env:ComSpec /c "mklink /J `"$atomicAncJunc`" `"$atomicAncOutside`"" | Out-Null
    Assert-True (Test-Path -LiteralPath $atomicAncJunc) "Test setup created atomic-slot intermediate share\blood junction"
    $atomicAncThrew = $false
    try {
        [void](Remove-BloodStdStoreDirectoryAtomic -Root $atomicAncRoot -DirPath (Join-Path $atomicAncJunc $atomicAncSlot))
    } catch {
        if ($_.Exception.Message -match 'reparse point') { $atomicAncThrew = $true }
    }
    Assert-True $atomicAncThrew "Remove-BloodStdStoreDirectoryAtomic refuses removal through intermediate share\blood junction"
    Assert-True (Test-Path -LiteralPath (Join-Path $atomicAncOutside "$atomicAncSlot\keep.txt")) "Remove-BloodStdStoreDirectoryAtomic left outside junction target untouched"
    [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $atomicAncJunc), $false)
    Remove-BloodPathForce -Root $WorkDir -Path $atomicAncRoot
    Remove-BloodPathForce -Root $WorkDir -Path $atomicAncOutside

    function Set-TestRegistryDenySetValue {
        param(
            [Parameter(Mandatory = $true)][string]$SubKey,
            [Parameter(Mandatory = $true)][System.Security.AccessControl.RegistryAccessRule]$Rule,
            [Parameter(Mandatory = $true)][bool]$Deny
        )
        $rights = [System.Security.AccessControl.RegistryRights]::ReadPermissions -bor [System.Security.AccessControl.RegistryRights]::ChangePermissions
        $k = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($SubKey, [Microsoft.Win32.RegistryKeyPermissionCheck]::ReadWriteSubTree, $rights)
        if ($null -eq $k) {
            if ($Deny) { throw "Registry subkey not found: $SubKey" }
            return
        }
        try {
            $acl = $k.GetAccessControl()
            if ($Deny) {
                $acl.AddAccessRule($Rule)
            } else {
                $acl.RemoveAccessRuleAll($Rule)
            }
            $k.SetAccessControl($acl)
        } finally {
            $k.Dispose()
        }
    }

    function Set-TestPathDenyRule {
        param(
            [Parameter(Mandatory = $true)][string]$Path,
            [Parameter(Mandatory = $true)][System.Security.AccessControl.FileSystemRights]$Rights,
            [Parameter(Mandatory = $true)][bool]$Deny
        )
        if (-not (Test-Path -LiteralPath $Path)) { return }
        $user = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
        $rule = New-Object System.Security.AccessControl.FileSystemAccessRule($user, $Rights, "Deny")
        $acl = Get-Acl -LiteralPath $Path
        if ($Deny) {
            $acl.AddAccessRule($rule)
        } else {
            $acl.RemoveAccessRuleAll($rule)
        }
        Set-Acl -LiteralPath $Path -AclObject $acl
    }

    # Test-BloodUninstallLockException excludes path-too-long and not-found errors (including wrapped)
    $mkErr = {
        param([System.Exception]$Ex)
        New-Object System.Management.Automation.ErrorRecord($Ex, "TestErr", [System.Management.Automation.ErrorCategory]::NotSpecified, $null)
    }
    Assert-True (Test-BloodUninstallLockException -ErrorRecord (& $mkErr (New-Object System.IO.IOException "sharing violation"))) "Lock classifier accepts IOException"
    Assert-True (Test-BloodUninstallLockException -ErrorRecord (& $mkErr (New-Object System.UnauthorizedAccessException "access denied"))) "Lock classifier accepts UnauthorizedAccessException"
    Assert-True (-not (Test-BloodUninstallLockException -ErrorRecord (& $mkErr (New-Object System.IO.PathTooLongException "too long")))) "Lock classifier excludes PathTooLongException"
    Assert-True (-not (Test-BloodUninstallLockException -ErrorRecord (& $mkErr (New-Object System.IO.FileNotFoundException "missing file")))) "Lock classifier excludes FileNotFoundException"
    Assert-True (-not (Test-BloodUninstallLockException -ErrorRecord (& $mkErr (New-Object System.IO.DirectoryNotFoundException "missing dir")))) "Lock classifier excludes DirectoryNotFoundException"
    Assert-True (-not (Test-BloodUninstallLockException -ErrorRecord (& $mkErr (New-Object System.IO.IOException("outer", (New-Object System.IO.PathTooLongException "inner")))))) "Lock classifier excludes IOException wrapping PathTooLongException"

    # Test-BloodLockException (install.ps1) unwraps MethodInvocationException/ErrorRecord and matches uninstall exclusions
    Assert-True (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.IO.IOException "sharing violation"))) "Install lock classifier accepts IOException"
    Assert-True (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.UnauthorizedAccessException "access denied"))) "Install lock classifier accepts UnauthorizedAccessException"
    Assert-True (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException("wrap", (New-Object System.IO.IOException "sharing violation"))))) "Install lock classifier accepts MethodInvocationException wrapping IOException"
    Assert-True (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException("wrap", (New-Object System.UnauthorizedAccessException "access denied"))))) "Install lock classifier accepts MethodInvocationException wrapping UnauthorizedAccessException"
    $instLockAst = (Get-Command Test-BloodLockException).ScriptBlock.Ast.Body
    $uninstLockAst = (Get-Command Test-BloodUninstallLockException).ScriptBlock.Ast.Body
    Assert-True ($instLockAst.ParamBlock.Extent.Text -ceq $uninstLockAst.ParamBlock.Extent.Text) "Test-BloodLockException matches Test-BloodUninstallLockException parameters"
    Assert-True ($instLockAst.EndBlock.Extent.Text -ceq $uninstLockAst.EndBlock.Extent.Text) "Test-BloodLockException matches Test-BloodUninstallLockException body"
    $wrappedIoEr = & $mkErr (New-Object System.IO.IOException "via error record")
    Assert-True (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.RuntimeException("wrap", $null, $wrappedIoEr)))) "Install lock classifier accepts RuntimeException carrying IOException ErrorRecord"
    $wrappedMissingEr = & $mkErr (New-Object System.IO.FileNotFoundException "missing via error record")
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.RuntimeException("wrap", $null, $wrappedMissingEr))))) "Install lock classifier excludes RuntimeException carrying FileNotFoundException ErrorRecord"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.IO.PathTooLongException "too long")))) "Install lock classifier excludes PathTooLongException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.IO.FileNotFoundException "missing file")))) "Install lock classifier excludes FileNotFoundException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.IO.DirectoryNotFoundException "missing dir")))) "Install lock classifier excludes DirectoryNotFoundException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException("wrap", (New-Object System.IO.PathTooLongException "too long")))))) "Install lock classifier excludes MethodInvocationException wrapping PathTooLongException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException("wrap", (New-Object System.IO.FileNotFoundException "missing file")))))) "Install lock classifier excludes MethodInvocationException wrapping FileNotFoundException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException("wrap", (New-Object System.IO.DirectoryNotFoundException "missing dir")))))) "Install lock classifier excludes MethodInvocationException wrapping DirectoryNotFoundException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.IO.IOException("outer", (New-Object System.IO.PathTooLongException "inner")))))) "Install lock classifier excludes IOException wrapping PathTooLongException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException("wrap", (New-Object System.IO.IOException("outer", (New-Object System.IO.FileNotFoundException "missing")))))))) "Install lock classifier excludes wrapped IOException containing FileNotFoundException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.InvalidOperationException "bad state")))) "Install lock classifier excludes InvalidOperationException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException("wrap", (New-Object System.InvalidOperationException "bad state")))))) "Install lock classifier excludes MethodInvocationException wrapping InvalidOperationException"
    Assert-True (-not (Test-BloodLockException -ErrorRecord (& $mkErr (New-Object System.Management.Automation.MethodInvocationException "no inner")))) "Install lock classifier excludes bare MethodInvocationException without inner exception"

    $lockProbeDir = Join-Path $WorkDir "install-lock-probe"
    New-Item -ItemType Directory -Force -Path $lockProbeDir | Out-Null
    try {
        $lockProbeFile = Join-Path $lockProbeDir "LICENSE"
        [System.IO.File]::WriteAllText($lockProbeFile, "probe")
        $lockProbeMoveErr = $null
        $lockProbeStream = [System.IO.File]::Open($lockProbeFile, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
        try {
            try { [System.IO.File]::Move($lockProbeFile, (Join-Path $lockProbeDir "LICENSE.moved")) } catch { $lockProbeMoveErr = $_ }
        } finally {
            $lockProbeStream.Dispose()
        }
        Assert-True ($null -ne $lockProbeMoveErr) "Real File.Move on FileShare.Read handle throws"
        Assert-True ($lockProbeMoveErr.Exception -is [System.Management.Automation.MethodInvocationException]) "Real File.Move lock wraps in MethodInvocationException"
        Assert-True ($lockProbeMoveErr.Exception.InnerException -is [System.IO.IOException]) "Real File.Move lock inner exception is IOException"
        Assert-True (Test-BloodLockException -ErrorRecord $lockProbeMoveErr) "Install lock classifier accepts real File.Move lock error"

        $lockProbeDirErr = $null
        $lockProbeSub = Join-Path $lockProbeDir "sub"
        New-Item -ItemType Directory -Force -Path $lockProbeSub | Out-Null
        $lockProbeSubFile = Join-Path $lockProbeSub "held.txt"
        [System.IO.File]::WriteAllText($lockProbeSubFile, "held")
        $lockProbeSubStream = [System.IO.File]::Open($lockProbeSubFile, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
        try {
            try { [System.IO.Directory]::Move($lockProbeSub, (Join-Path $lockProbeDir "sub.moved")) } catch { $lockProbeDirErr = $_ }
        } finally {
            $lockProbeSubStream.Dispose()
        }
        Assert-True ($null -ne $lockProbeDirErr) "Real Directory.Move with open child throws"
        Assert-True ($lockProbeDirErr.Exception -is [System.Management.Automation.MethodInvocationException]) "Real Directory.Move lock wraps in MethodInvocationException"
        Assert-True ($lockProbeDirErr.Exception.InnerException -is [System.IO.IOException]) "Real Directory.Move lock inner exception is IOException"
        Assert-True (Test-BloodLockException -ErrorRecord $lockProbeDirErr) "Install lock classifier accepts real Directory.Move lock error"

        $lockProbeRoErr = $null
        [System.IO.File]::SetAttributes($lockProbeFile, [System.IO.FileAttributes]::ReadOnly)
        try {
            try { [System.IO.File]::Delete($lockProbeFile) } catch { $lockProbeRoErr = $_ }
        } finally {
            if ([System.IO.File]::Exists($lockProbeFile)) {
                [System.IO.File]::SetAttributes($lockProbeFile, [System.IO.FileAttributes]::Normal)
            }
        }
        Assert-True ($null -ne $lockProbeRoErr) "Real File.Delete on read-only file throws"
        Assert-True ($lockProbeRoErr.Exception -is [System.Management.Automation.MethodInvocationException]) "Real File.Delete read-only wraps in MethodInvocationException"
        Assert-True ($lockProbeRoErr.Exception.InnerException -is [System.UnauthorizedAccessException]) "Real File.Delete read-only inner exception is UnauthorizedAccessException"
        Assert-True (Test-BloodLockException -ErrorRecord $lockProbeRoErr) "Install lock classifier accepts real File.Delete read-only UnauthorizedAccessException"
    } finally {
        Remove-Item -LiteralPath $lockProbeDir -Recurse -Force -ErrorAction SilentlyContinue
    }

    # Malformed std_store_slot (whitespace, traversal, trailing dots, non-string) fails closed before mutating PATH
    $badSlotRoot = Join-Path $WorkDir "uninstall-bad-slot"
    $badSlotBin = Join-Path $badSlotRoot "bin"
    $badSlotShare = Join-Path $badSlotRoot "share\blood"
    $badSlotRegSubKey = "Software\BloodInstallerBadSlot-" + [guid]::NewGuid().ToString('N')
    New-Item -ItemType Directory -Force -Path $badSlotBin, $badSlotShare | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $badSlotBin "blood.exe"), "exe")
    [System.IO.File]::WriteAllText((Join-Path $badSlotShare "keep.txt"), "keep")
    try {
        $bsk = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($badSlotRegSubKey)
        try {
            $bsk.SetValue("Path", "%SystemRoot%\system32;$badSlotBin", [Microsoft.Win32.RegistryValueKind]::ExpandString)
        } finally {
            $bsk.Dispose()
        }
        $badSlotCases = @(" ..\..\..\x", ".", "..", "...", ". .", "std-store-custom.", " std-store-ok", "std-store-ok ", "   ", "std-store.current")
        foreach ($badSlotVal in $badSlotCases) {
            $badSlotManifest = [ordered]@{
                schema_version = 1
                product = "blood"
                version = "0.0.1"
                std_store_slot = $badSlotVal
                path_updated = $true
                owned_files = @("bin\blood.exe")
                owned_dirs = @()
                owned_tombstones = @()
            }
            [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), ($badSlotManifest | ConvertTo-Json -Depth 4))
            $badSlotThrew = $false
            try {
                [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
            } catch {
                if ($_.Exception.Message -match 'std_store_slot') { $badSlotThrew = $true }
            }
            Assert-True $badSlotThrew "Invoke-BloodUninstall rejects malformed std_store_slot='$badSlotVal' in preflight"
            Assert-True ((Test-Path -LiteralPath (Join-Path $badSlotBin "blood.exe")) -and (Test-Path -LiteralPath (Join-Path $badSlotShare "keep.txt"))) "Malformed std_store_slot='$badSlotVal' left bin\blood.exe and share\blood\keep.txt untouched"
            $bsSnap = Get-RegistryPathSnapshot -SubKey $badSlotRegSubKey
            Assert-True ($bsSnap.Value.IndexOf($badSlotBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Malformed std_store_slot='$badSlotVal' left seeded isolated PATH untouched"
        }

        # Null/non-object manifest and non-string product fail with exact preflight errors before mutating PATH
        foreach ($badJsonCase in @(
            @{ Json = "null"; Pattern = 'is empty or not a JSON object' },
            @{ Json = "[]"; Pattern = 'is empty or not a JSON object' },
            @{ Json = '[{"product":"blood"}]'; Pattern = 'is empty or not a JSON object' },
            @{ Json = "123"; Pattern = 'is empty or not a JSON object' },
            @{ Json = '"blood"'; Pattern = 'is empty or not a JSON object' },
            @{ Json = "true"; Pattern = 'is empty or not a JSON object' },
            @{ Json = '{"product":["blood"]}'; Pattern = 'unexpected manifest product' }
        )) {
            [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), $badJsonCase.Json)
            $badJsonThrew = $false
            try {
                [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
            } catch {
                if ($_.Exception.Message -match $badJsonCase.Pattern) { $badJsonThrew = $true }
            }
            Assert-True $badJsonThrew "Invoke-BloodUninstall rejects malformed manifest JSON '$($badJsonCase.Json)'"
            $bjSnap = Get-RegistryPathSnapshot -SubKey $badSlotRegSubKey
            Assert-True ($bjSnap.Value.IndexOf($badSlotBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Malformed manifest JSON '$($badJsonCase.Json)' left seeded isolated PATH untouched"
        }
        foreach ($nonStrSlotCase in @(
            @{ Label = "array"; Json = '{"product":"blood","path_updated":true,"std_store_slot":["std-store-ok"],"owned_files":["bin\\blood.exe"],"owned_dirs":[],"owned_tombstones":[]}' },
            @{ Label = "null"; Json = '{"product":"blood","path_updated":true,"std_store_slot":null,"owned_files":["bin\\blood.exe"],"owned_dirs":[],"owned_tombstones":[]}' }
        )) {
            [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), $nonStrSlotCase.Json)
            $badSlotNonStrThrew = $false
            try {
                [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
            } catch {
                if ($_.Exception.Message -match 'Refusing unsafe manifest std_store_slot') { $badSlotNonStrThrew = $true }
            }
            Assert-True $badSlotNonStrThrew "Invoke-BloodUninstall rejects non-string ($($nonStrSlotCase.Label)) std_store_slot in preflight"
            Assert-True ((Test-Path -LiteralPath (Join-Path $badSlotBin "blood.exe")) -and (Test-Path -LiteralPath (Join-Path $badSlotShare "keep.txt"))) "Non-string ($($nonStrSlotCase.Label)) std_store_slot left bin\blood.exe and share\blood\keep.txt untouched"
            $bsNonStrSnap = Get-RegistryPathSnapshot -SubKey $badSlotRegSubKey
            Assert-True ($bsNonStrSnap.Value.IndexOf($badSlotBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Non-string ($($nonStrSlotCase.Label)) std_store_slot left seeded isolated PATH untouched"
        }
        $planNullSlotThrew = $false
        try {
            [void](New-BloodUninstallPlan -Root $badSlotRoot -Manifest (ConvertFrom-Json -InputObject '{"product":"blood","std_store_slot":null}'))
        } catch {
            if ($_.Exception.Message -match 'Refusing unsafe manifest std_store_slot') { $planNullSlotThrew = $true }
        }
        Assert-True $planNullSlotThrew "New-BloodUninstallPlan rejects explicit null std_store_slot"

        # Unexpected non-empty directory at an owned_files path fails closed before mutating PATH
        $unexpectedDir = Join-Path $badSlotBin "bdev.exe"
        New-Item -ItemType Directory -Force -Path $unexpectedDir | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $unexpectedDir "user-keep.txt"), "keep-dir")
        $dirFileManifest = [ordered]@{
            schema_version = 1
            product = "blood"
            version = "0.0.1"
            path_updated = $true
            owned_files = @("bin\blood.exe", "bin\bdev.exe")
            owned_dirs = @()
            owned_tombstones = @()
        }
        [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), ($dirFileManifest | ConvertTo-Json -Depth 4))
        $dirFileThrew = $false
        try {
            [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
        } catch {
            if ($_.Exception.Message -match 'expected file') { $dirFileThrew = $true }
        }
        Assert-True $dirFileThrew "Invoke-BloodUninstall rejects unexpected directory at owned_files path before mutating PATH"
        Assert-True ((Test-Path -LiteralPath (Join-Path $unexpectedDir "user-keep.txt")) -and (Test-Path -LiteralPath (Join-Path $badSlotBin "blood.exe"))) "Unexpected directory refusal preserved directory contents and bin\blood.exe"
        $dfSnap = Get-RegistryPathSnapshot -SubKey $badSlotRegSubKey
        Assert-True ($dfSnap.Value.IndexOf($badSlotBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Unexpected directory refusal left isolated PATH untouched"
        Remove-BloodPathForce -Root $WorkDir -Path $unexpectedDir

        # Unexpected directory at a root-level owned_tombstones path also fails closed before mutating PATH
        $unexpectedTombDir = Join-Path $badSlotRoot ".LICENSE.old-20261212T010203456Z"
        New-Item -ItemType Directory -Force -Path $unexpectedTombDir | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $unexpectedTombDir "tomb-keep.txt"), "keep-tomb")
        $dirTombManifest = [ordered]@{
            schema_version = 1; product = "blood"; version = "0.0.1"; path_updated = $true
            owned_files = @("bin\blood.exe"); owned_dirs = @(); owned_tombstones = @(".LICENSE.old-20261212T010203456Z")
        }
        [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), ($dirTombManifest | ConvertTo-Json -Depth 4))
        $dirTombThrew = $false
        try {
            [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
        } catch {
            if ($_.Exception.Message -match 'expected file') { $dirTombThrew = $true }
        }
        Assert-True $dirTombThrew "Invoke-BloodUninstall rejects unexpected directory at root-level owned_tombstones before mutating PATH"
        Assert-True (Test-Path -LiteralPath (Join-Path $unexpectedTombDir "tomb-keep.txt")) "Root-level tombstone directory refusal preserved directory contents"
        $dtSnap = Get-RegistryPathSnapshot -SubKey $badSlotRegSubKey
        Assert-True ($dtSnap.Value.IndexOf($badSlotBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Root-level tombstone directory refusal left isolated PATH untouched"
        Remove-BloodPathForce -Root $WorkDir -Path $unexpectedTombDir

        # owned_dirs=@("bin") is rejected even when no bin\blood*.exe entry is declared
        $binOnlyManifest = [ordered]@{
            schema_version = 1; product = "blood"; version = "0.0.1"; path_updated = $true
            owned_files = @(); owned_dirs = @("bin"); owned_tombstones = @()
        }
        [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), ($binOnlyManifest | ConvertTo-Json -Depth 4))
        $binOnlyThrew = $false
        try {
            [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
        } catch {
            if ($_.Exception.Message -match 'conflicting manifest') { $binOnlyThrew = $true }
        }
        Assert-True $binOnlyThrew "Invoke-BloodUninstall rejects owned_dirs=bin even without a declared bin\blood*.exe"

        # Conflicting ancestor owned_dirs / owned_tombstones (share, share\blood, bin) are rejected before mutating PATH
        $ancSlot = "std-store-0.0.1-abcdef012345"
        New-Item -ItemType Directory -Force -Path (Join-Path $badSlotShare $ancSlot) | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $badSlotShare "$ancSlot\sysroot.k2"), "sysroot")
        [System.IO.File]::WriteAllText((Join-Path $badSlotShare "std-store.current"), "$ancSlot`n")
        foreach ($ancCase in @(
            @{ Dirs = @("share"); Tombs = @(); Label = "owned_dirs=share" },
            @{ Dirs = @("share\blood"); Tombs = @(); Label = "owned_dirs=share\blood" },
            @{ Dirs = @("bin"); Tombs = @(); Label = "owned_dirs=bin" },
            @{ Dirs = @(); Tombs = @("bin"); Label = "owned_tombstones=bin" },
            @{ Dirs = @(); Tombs = @("share\blood"); Label = "owned_tombstones=share\blood" },
            @{ Dirs = @(); Tombs = @("share"); Label = "owned_tombstones=share" },
            @{ Dirs = @("bin\.blood.old-20261212T010203456Z.exe"); Tombs = @(); Label = "owned_dirs=blood-tombstone" },
            @{ Dirs = @("bin\bdev.exe"); Tombs = @("bin\bdev.exe"); Label = "owned_dirs+owned_tombstones=bin\bdev.exe" }
        )) {
            $ancManifest = [ordered]@{
                schema_version = 1
                product = "blood"
                version = "0.0.1"
                std_store_slot = $ancSlot
                path_updated = $true
                owned_files = @("bin\blood.exe", "share\blood\std-store.current")
                owned_dirs = $ancCase.Dirs
                owned_tombstones = $ancCase.Tombs
            }
            [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), ($ancManifest | ConvertTo-Json -Depth 4))
            $ancThrew = $false
            try {
                [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
            } catch {
                if ($_.Exception.Message -match 'conflicting manifest') { $ancThrew = $true }
            }
            Assert-True $ancThrew "Invoke-BloodUninstall rejects ancestor entry ($($ancCase.Label)) in preflight"
            Assert-True (Test-Path -LiteralPath (Join-Path $badSlotShare "$ancSlot\sysroot.k2")) "Ancestor refusal ($($ancCase.Label)) preserved std-store slot"
            $ancSnap = Get-RegistryPathSnapshot -SubKey $badSlotRegSubKey
            Assert-True ($ancSnap.Value.IndexOf($badSlotBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Ancestor refusal ($($ancCase.Label)) left isolated PATH untouched"
        }

        # Trailing spaces/dot-runs before a separator and root-collapsing entries fail cleanly before mutating PATH
        [System.IO.File]::WriteAllText((Join-Path $badSlotRoot "uninstall.ps1"), "# sentinel")
        foreach ($unsafeEntryCase in @(
            @{ Prop = "owned_dirs"; Entry = "share \" },
            @{ Prop = "owned_dirs"; Entry = "share\blood \" },
            @{ Prop = "owned_dirs"; Entry = "share\blood\...\" },
            @{ Prop = "owned_dirs"; Entry = "share..\" },
            @{ Prop = "owned_dirs"; Entry = "bin \" },
            @{ Prop = "owned_dirs"; Entry = "share\blood\$ancSlot \" },
            @{ Prop = "owned_files"; Entry = "share\blood\std-store.current \" },
            @{ Prop = "owned_files"; Entry = "uninstall.ps1 \" },
            @{ Prop = "owned_files"; Entry = "bin\blood.exe \" },
            @{ Prop = "owned_tombstones"; Entry = "bin \" },
            @{ Prop = "owned_files"; Entry = ".\" },
            @{ Prop = "owned_dirs"; Entry = ".\" },
            @{ Prop = "owned_files"; Entry = "bin\..\" },
            @{ Prop = "owned_dirs"; Entry = "bin\..\" }
        )) {
            $ueFiles = @("bin\blood.exe", "share\blood\std-store.current", "uninstall.ps1")
            $ueDirs = @("share\blood\$ancSlot")
            $ueTombs = @()
            if ($unsafeEntryCase.Prop -eq "owned_files") { $ueFiles = @($ueFiles + @($unsafeEntryCase.Entry)) }
            elseif ($unsafeEntryCase.Prop -eq "owned_dirs") { $ueDirs = @($ueDirs + @($unsafeEntryCase.Entry)) }
            else { $ueTombs = @($unsafeEntryCase.Entry) }
            $ueManifest = [ordered]@{
                schema_version = 1; product = "blood"; version = "0.0.1"; std_store_slot = $ancSlot; path_updated = $true
                owned_files = $ueFiles; owned_dirs = $ueDirs; owned_tombstones = $ueTombs
            }
            [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), ($ueManifest | ConvertTo-Json -Depth 4))
            $ueThrew = $false
            try {
                [void](Invoke-BloodUninstall -InstallRoot $badSlotRoot -EnvRegistrySubKey $badSlotRegSubKey)
            } catch {
                if ($_.Exception.Message -match 'Refusing unsafe manifest') { $ueThrew = $true }
            }
            Assert-True $ueThrew "Invoke-BloodUninstall rejects unsafe $($unsafeEntryCase.Prop) entry '$($unsafeEntryCase.Entry)' in preflight"
            Assert-True ((Test-Path -LiteralPath (Join-Path $badSlotBin "blood.exe")) -and (Test-Path -LiteralPath (Join-Path $badSlotShare "$ancSlot\sysroot.k2")) -and (Test-Path -LiteralPath (Join-Path $badSlotShare "std-store.current")) -and (Test-Path -LiteralPath (Join-Path $badSlotRoot "uninstall.ps1"))) "Unsafe entry '$($unsafeEntryCase.Entry)' left installed files and std-store intact"
            $ueSnap = Get-RegistryPathSnapshot -SubKey $badSlotRegSubKey
            Assert-True ($ueSnap.Value.IndexOf($badSlotBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Unsafe entry '$($unsafeEntryCase.Entry)' left seeded isolated PATH untouched"
        }

        # Non-Environment subkey removal omits WM_SETTINGCHANGE from log message
        $quietManifest = [ordered]@{
            schema_version = 1; product = "blood"; version = "0.0.1"; path_updated = $true
            owned_files = @("bin\blood.exe", "uninstall.ps1"); owned_dirs = @(); owned_tombstones = @()
        }
        Copy-Item -LiteralPath $uninstallScript -Destination (Join-Path $badSlotRoot "uninstall.ps1")
        [System.IO.File]::WriteAllText((Join-Path $badSlotRoot ".blood-install-manifest.json"), ($quietManifest | ConvertTo-Json -Depth 4))
        $quietRun = Invoke-PwshSubprocess -Arguments @("-File", (Join-Path $badSlotRoot "uninstall.ps1"), "-InstallRoot", $badSlotRoot, "-EnvRegistrySubKey", $badSlotRegSubKey)
        $quietOut = ConvertTo-NormalizedProcessOutput ($quietRun.Stdout + $quietRun.Stderr)
        Assert-True ($quietRun.ExitCode -eq 0 -and ($quietOut -match 'Removed Blood bin entry from user PATH') -and ($quietOut -notmatch 'WM_SETTINGCHANGE')) "Non-Environment subkey uninstall logs PATH removal without claiming WM_SETTINGCHANGE broadcast"
    } finally {
        try { [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($badSlotRegSubKey, $false) } catch {}
        Remove-BloodPathForce -Root $WorkDir -Path $badSlotRoot
    }

    # Remove-BloodFileNonRecursive rejects real directories and unlinks directory junctions without touching targets
    $fnrRoot = Join-Path $WorkDir "fnr-root"
    $fnrTarget = Join-Path $WorkDir "fnr-target"
    New-Item -ItemType Directory -Force -Path $fnrRoot, $fnrTarget, (Join-Path $fnrRoot "real-dir") | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $fnrRoot "real-dir\stay.txt"), "stay")
    [System.IO.File]::WriteAllText((Join-Path $fnrTarget "stay.txt"), "stay")
    $fnrJunc = Join-Path $fnrRoot "dir-link"
    & $env:ComSpec /c "mklink /J `"$fnrJunc`" `"$fnrTarget`"" | Out-Null
    try {
        $fnrDirThrew = $false
        try {
            [void](Remove-BloodFileNonRecursive -Root $fnrRoot -Path (Join-Path $fnrRoot "real-dir"))
        } catch {
            if ($_.Exception.Message -match 'expected file') { $fnrDirThrew = $true }
        }
        Assert-True $fnrDirThrew "Remove-BloodFileNonRecursive refuses real directory"
        Assert-True (Test-Path -LiteralPath (Join-Path $fnrRoot "real-dir\stay.txt")) "Remove-BloodFileNonRecursive preserved real directory contents"
        Assert-True (Remove-BloodFileNonRecursive -Root $fnrRoot -Path $fnrJunc) "Remove-BloodFileNonRecursive unlinks directory junction"
        Assert-True ((-not (Test-Path -LiteralPath $fnrJunc)) -and (Test-Path -LiteralPath (Join-Path $fnrTarget "stay.txt"))) "Remove-BloodFileNonRecursive removed junction link without touching target"
    } finally {
        if (Test-Path -LiteralPath $fnrJunc) { try { [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $fnrJunc), $false) } catch {} }
        Remove-BloodPathForce -Root $WorkDir -Path $fnrRoot
        Remove-BloodPathForce -Root $WorkDir -Path $fnrTarget
    }

    # Reparse-point manifest and Get-BloodDirectoryEntriesExtended on a junction fail closed
    $rpRoot = Join-Path $WorkDir "rp-manifest-root"
    $rpTarget = Join-Path $WorkDir "rp-manifest-target"
    New-Item -ItemType Directory -Force -Path $rpRoot, $rpTarget | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $rpTarget "secret.txt"), "secret")
    $rpManifest = Join-Path $rpRoot ".blood-install-manifest.json"
    & $env:ComSpec /c "mklink /J `"$rpManifest`" `"$rpTarget`"" | Out-Null
    try {
        $rpEnumThrew = $false
        try {
            [void](Get-BloodDirectoryEntriesExtended -DirPath $rpManifest)
        } catch {
            if ($_.Exception.Message -match 'reparse point') { $rpEnumThrew = $true }
        }
        Assert-True $rpEnumThrew "Get-BloodDirectoryEntriesExtended refuses to enumerate a reparse point"
        $rpManThrew = $false
        try {
            [void](Invoke-BloodUninstall -InstallRoot $rpRoot -NoPathUpdate)
        } catch {
            if ($_.Exception.Message -match 'reparse point') { $rpManThrew = $true }
        }
        Assert-True $rpManThrew "Invoke-BloodUninstall rejects reparse-point manifest before reading"
    } finally {
        if (Test-Path -LiteralPath $rpManifest) { try { [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $rpManifest), $false) } catch {} }
        Remove-BloodPathForce -Root $WorkDir -Path $rpRoot
        Remove-BloodPathForce -Root $WorkDir -Path $rpTarget
    }

    # Case-insensitive tombstone prefilter sweeps uppercase .OLD- tombstones
    $ciRoot = Join-Path $WorkDir "ci-tomb-root"
    $ciBin = Join-Path $ciRoot "bin"
    New-Item -ItemType Directory -Force -Path $ciBin | Out-Null
    $ciTomb = Join-Path $ciBin ".BLOOD.OLD-20261212T010203456Z.EXE"
    [System.IO.File]::WriteAllText($ciTomb, "old")
    Copy-Item -LiteralPath $uninstallScript -Destination (Join-Path $ciRoot "uninstall.ps1")
    [System.IO.File]::WriteAllText((Join-Path $ciRoot ".blood-install-manifest.json"), ([ordered]@{
        schema_version = 1; product = "blood"; version = "0.0.1"; path_updated = $false
        owned_files = @("bin\blood.exe", "uninstall.ps1"); owned_dirs = @(); owned_tombstones = @()
    } | ConvertTo-Json -Depth 4))
    $ciRes = Invoke-BloodUninstall -InstallRoot $ciRoot -NoPathUpdate
    Assert-True ($ciRes.DeferredCount -eq 0 -and -not (Test-Path -LiteralPath $ciRoot)) "Case-insensitive tombstone sweep removes uppercase .BLOOD.OLD-*.EXE"

    # Unreadable bin\ (ListDirectory denied) defers std-store cleanup, then finishes cleanly once restored
    $ubRoot = Join-Path $WorkDir "unreadable-bin-root"
    $ubBin = Join-Path $ubRoot "bin"
    $ubSlot = "std-store-0.0.1-abcdef012345"
    $ubSlotDir = Join-Path $ubRoot "share\blood\$ubSlot"
    $ubPtr = Join-Path $ubRoot "share\blood\std-store.current"
    $ubManifest = Join-Path $ubRoot ".blood-install-manifest.json"
    $ubUninstall = Join-Path $ubRoot "uninstall.ps1"
    New-Item -ItemType Directory -Force -Path $ubBin, $ubSlotDir | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $ubSlotDir "sysroot.k2"), "sysroot")
    [System.IO.File]::WriteAllText($ubPtr, "$ubSlot`n")
    Copy-Item -LiteralPath $uninstallScript -Destination $ubUninstall
    [System.IO.File]::WriteAllText($ubManifest, ([ordered]@{
        schema_version = 1; product = "blood"; version = "0.0.1"; std_store_slot = $ubSlot; path_updated = $false
        owned_files = @("bin\blood.exe", "share\blood\std-store.current", "uninstall.ps1")
        owned_dirs = @("share\blood\$ubSlot"); owned_tombstones = @()
    } | ConvertTo-Json -Depth 4))
    try {
        Set-TestPathDenyRule -Path $ubBin -Rights ([System.Security.AccessControl.FileSystemRights]::ListDirectory) -Deny $true
        $ubRun1 = Invoke-PwshSubprocess -Arguments @("-File", $ubUninstall, "-NoPathUpdate")
        $ubOut1 = ConvertTo-NormalizedProcessOutput ($ubRun1.Stdout + $ubRun1.Stderr)
        Assert-True ($ubRun1.ExitCode -eq 0 -and $ubOut1 -match 'deferring std-store cleanup') "Unreadable bin\ exits 0 and warns that std-store cleanup is deferred"
        Assert-True ((Test-Path -LiteralPath $ubPtr) -and (Test-Path -LiteralPath (Join-Path $ubSlotDir "sysroot.k2"))) "Unreadable bin\ preserves std-store.current and std-store slot"
        Assert-True ((Test-Path -LiteralPath $ubManifest) -and (Test-Path -LiteralPath $ubUninstall)) "Unreadable bin\ preserves manifest and uninstall.ps1"
    } finally {
        Set-TestPathDenyRule -Path $ubBin -Rights ([System.Security.AccessControl.FileSystemRights]::ListDirectory) -Deny $false
    }
    $ubRun2 = Invoke-PwshSubprocess -Arguments @("-File", $ubUninstall, "-NoPathUpdate")
    Assert-True ($ubRun2.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $ubRoot)) "Retry after restoring bin\ ListDirectory removes install root cleanly"

    # Delete-locked uninstall.ps1 restores the renamed manifest cleanly and succeeds on retry
    $luRoot = Join-Path $WorkDir "locked-uninstall-root"
    $luManifest = Join-Path $luRoot ".blood-install-manifest.json"
    $luUninstall = Join-Path $luRoot "uninstall.ps1"
    New-Item -ItemType Directory -Force -Path $luRoot | Out-Null
    Copy-Item -LiteralPath $uninstallScript -Destination $luUninstall
    $luManifestText = ([ordered]@{
        schema_version = 1; product = "blood"; version = "0.0.1"; path_updated = $false
        owned_files = @("uninstall.ps1"); owned_dirs = @(); owned_tombstones = @()
    } | ConvertTo-Json -Depth 4)
    [System.IO.File]::WriteAllText($luManifest, $luManifestText)
    $luStream = [System.IO.File]::Open($luUninstall, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $luRun1 = Invoke-PwshSubprocess -Arguments @("-File", $luUninstall, "-NoPathUpdate")
        $luOut1 = ConvertTo-NormalizedProcessOutput ($luRun1.Stdout + $luRun1.Stderr)
        Assert-True ($luRun1.ExitCode -eq 0) "Delete-locked uninstall.ps1 exits 0 after restoring manifest"
        Assert-True ((Test-Path -LiteralPath $luUninstall) -and (Test-Path -LiteralPath $luManifest) -and ([System.IO.File]::ReadAllText($luManifest) -eq $luManifestText)) "Delete-locked uninstall.ps1 restored exact manifest and kept uninstall.ps1"
        Assert-True (@(Get-ChildItem -LiteralPath $luRoot -Filter "..blood-install-manifest.old-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "Delete-locked uninstall.ps1 left no stray manifest backup file"
        Assert-True ($luOut1 -match 'kept uninstall\.ps1 and \.blood-install-manifest\.json') "Delete-locked uninstall.ps1 reports both files kept"
    } finally {
        $luStream.Dispose()
    }
    $luRun2 = Invoke-PwshSubprocess -Arguments @("-File", $luUninstall, "-NoPathUpdate")
    Assert-True ($luRun2.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $luRoot)) "Retry after unlocking uninstall.ps1 removes both files and install root"

    # Get-BloodAttributesOrNull lock throw on uninstall.ps1 stays inside restore try/catch and restores the manifest
    $raRoot = Join-Path $WorkDir "getattrs-throw-uninstall-root"
    $raManifest = Join-Path $raRoot ".blood-install-manifest.json"
    $raUninstall = Join-Path $raRoot "uninstall.ps1"
    $raDriver = Join-Path $WorkDir "getattrs-throw-driver.ps1"
    New-Item -ItemType Directory -Force -Path $raRoot | Out-Null
    Copy-Item -LiteralPath $uninstallScript -Destination $raUninstall
    [System.IO.File]::WriteAllText($raManifest, $luManifestText)
    $raScript = @"
param([string]`$ScriptPath, [string]`$RootPath)
Set-StrictMode -Version Latest
`$ErrorActionPreference = 'Stop'
. `$ScriptPath
`$script:OrigGetAttrs = (Get-Item function:Get-BloodAttributesOrNull).ScriptBlock
function Get-BloodAttributesOrNull {
    param([string]`$Path)
    if (`$Path.EndsWith('\uninstall.ps1', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw (New-Object System.UnauthorizedAccessException 'simulated ReadAttributes denied')
    }
    return (& `$script:OrigGetAttrs -Path `$Path)
}
[void](Invoke-BloodUninstall -InstallRoot `$RootPath -NoPathUpdate)
"@
    [System.IO.File]::WriteAllText($raDriver, $raScript)
    try {
        $raRunAttr = Invoke-PwshSubprocess -Arguments @("-File", $raDriver, "-ScriptPath", $uninstallScript, "-RootPath", $raRoot)
        Assert-True ($raRunAttr.ExitCode -eq 0) "Get-BloodAttributesOrNull lock throw on uninstall.ps1 exits 0 after restoring manifest"
        Assert-True ((Test-Path -LiteralPath $raManifest) -and ([System.IO.File]::ReadAllText($raManifest) -eq $luManifestText) -and (Test-Path -LiteralPath $raUninstall)) "Get-BloodAttributesOrNull lock throw on uninstall.ps1 stays inside restore try/catch and keeps both files"
        Assert-True (@(Get-ChildItem -LiteralPath $raRoot -Filter "..blood-install-manifest.old-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "Get-BloodAttributesOrNull lock throw left no stray manifest backup file"
    } finally {
        Remove-Item -LiteralPath $raDriver -Force -ErrorAction SilentlyContinue
    }
    $raRun2 = Invoke-PwshSubprocess -Arguments @("-File", $uninstallScript, "-InstallRoot", $raRoot, "-NoPathUpdate")
    Assert-True ($raRun2.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $raRoot)) "Retry after Get-BloodAttributesOrNull lock throw removes install root"

    # Failed manifest restore must exit non-zero with an accurate message (never exit 0)
    $frRoot = Join-Path $WorkDir "failed-restore-root"
    $frManifest = Join-Path $frRoot ".blood-install-manifest.json"
    $frUninstall = Join-Path $frRoot "uninstall.ps1"
    $frDriver = Join-Path $WorkDir "failed-restore-driver.ps1"
    New-Item -ItemType Directory -Force -Path $frRoot | Out-Null
    Copy-Item -LiteralPath $uninstallScript -Destination $frUninstall
    [System.IO.File]::WriteAllText($frManifest, $luManifestText)
    $frScript = @"
param([string]`$ScriptPath, [string]`$RootPath, [string]`$ManifestPath)
Set-StrictMode -Version Latest
`$ErrorActionPreference = 'Stop'
. `$ScriptPath
`$script:BlockManifestPath = `$ManifestPath
`$script:OrigRemove = (Get-Item function:Remove-BloodFileNonRecursive).ScriptBlock
function Remove-BloodFileNonRecursive {
    param([string]`$Root, [string]`$Path, [string]`$DisplayPath = '')
    if (`$Path.EndsWith('\uninstall.ps1', [System.StringComparison]::OrdinalIgnoreCase)) {
        [void](New-Item -ItemType Directory -Force -Path `$script:BlockManifestPath)
        throw (New-Object System.UnauthorizedAccessException 'simulated delete denied')
    }
    return (& `$script:OrigRemove -Root `$Root -Path `$Path -DisplayPath `$DisplayPath)
}
[void](Invoke-BloodUninstall -InstallRoot `$RootPath -NoPathUpdate)
"@
    [System.IO.File]::WriteAllText($frDriver, $frScript)
    try {
        $frRun = Invoke-PwshSubprocess -Arguments @("-File", $frDriver, "-ScriptPath", $uninstallScript, "-RootPath", $frRoot, "-ManifestPath", $frManifest)
        $frOut = ConvertTo-NormalizedProcessOutput ($frRun.Stdout + $frRun.Stderr)
        Assert-True ($frRun.ExitCode -ne 0) "Failed manifest restore exits non-zero"
        Assert-True (($frOut -match 'uninstall\.ps1') -and ($frOut -match 'restore') -and ($frOut -notmatch 'kept uninstall\.ps1 and \.blood-install-manifest\.json')) "Failed manifest restore reports an accurate error without claiming both files were kept"
        Assert-True ((Test-Path -LiteralPath $frUninstall) -and (@(Get-ChildItem -LiteralPath $frRoot -Filter "..blood-install-manifest.old-*" -Force -ErrorAction SilentlyContinue).Count -eq 1)) "Failed manifest restore leaves uninstall.ps1 and manifest backup intact"
    } finally {
        Remove-BloodPathForce -Root $WorkDir -Path $frRoot
        Remove-Item -LiteralPath $frDriver -Force -ErrorAction SilentlyContinue
    }

    # Install root with a space and trailing backslash exercises Invoke-PwshSubprocess quoting
    $spaceRoot = Join-Path $WorkDir "install space root"
    New-Item -ItemType Directory -Force -Path (Join-Path $spaceRoot "bin") | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $spaceRoot "bin\blood.exe"), "exe")
    Copy-Item -LiteralPath $uninstallScript -Destination (Join-Path $spaceRoot "uninstall.ps1")
    [System.IO.File]::WriteAllText((Join-Path $spaceRoot ".blood-install-manifest.json"), ([ordered]@{
        schema_version = 1; product = "blood"; version = "0.0.1"; path_updated = $false
        owned_files = @("bin\blood.exe", "uninstall.ps1"); owned_dirs = @(); owned_tombstones = @()
    } | ConvertTo-Json -Depth 4))
    $spaceRun = Invoke-PwshSubprocess -Arguments @("-File", (Join-Path $spaceRoot "uninstall.ps1"), "-InstallRoot", ($spaceRoot + "\"), "-NoPathUpdate")
    Assert-True ($spaceRun.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $spaceRoot)) "Uninstall succeeds for install root with space and trailing backslash"

    # K2 proof mtimes gate slot reuse exactly (UTC ticks), reject empty/V1/broken slots, work beyond MAX_PATH.
    $k2u = Join-Path $WorkDir "k2-unit"
    $k2uKey = "k2-std\ab12cd34"
    $k2uProof = "$k2uKey\proofs\ef56ab78"
    $k2uDeepDir = "$k2uKey\proofs\0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    $k2uDeepRel = "$k2uDeepDir\behavior-1"
    $k2uOdd = [DateTime]::new(2001, 2, 3, 4, 5, 7, [DateTimeKind]::Utc).AddTicks(1234567)
    $k2uLive = Join-Path $k2u "live\std-store-0.0.2-0123456789ab"
    $k2uStaged = Join-Path $k2u "staged\share\blood\std-store"
    foreach ($k2uDir in @($k2uLive, $k2uStaged)) {
        New-Item -ItemType Directory -Force -Path (Join-Path $k2uDir $k2uKey), (Join-Path $k2uDir $k2uProof), (Join-Path $k2uDir $k2uDeepDir) | Out-Null
        foreach ($k2uRel in @("sysroot.k2", "$k2uKey\std.pack", "$k2uProof\intern.pack", $k2uDeepRel)) {
            [System.IO.File]::WriteAllText((Join-Path $k2uDir $k2uRel), "k2-$k2uRel")
            [System.IO.File]::SetLastWriteTimeUtc((Join-Path $k2uDir $k2uRel), $k2uOdd)
        }
    }
    $k2uLiveProof = Join-Path $k2uLive "$k2uProof\intern.pack"
    Assert-True (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged) "K2 slot reuse accepts sealed std.pack with exact odd/subsecond proof mtimes"
    $k2uLivePack = Join-Path $k2uLive "$k2uKey\std.pack"
    $k2uPackOriginal = [System.IO.File]::ReadAllBytes($k2uLivePack)
    $k2uPackCorrupt = [byte[]]$k2uPackOriginal.Clone()
    $k2uPackCorrupt[0] = [byte]($k2uPackCorrupt[0] -bxor 0xFF)
    [System.IO.File]::WriteAllBytes($k2uLivePack, $k2uPackCorrupt)
    $k2uCorruptHashBefore = Get-BloodFileSha256 -Path $k2uLivePack
    Assert-True ((Get-Item -LiteralPath $k2uLivePack).Length -eq $k2uPackOriginal.Length) "K2 slot equal-length corruption preserves std.pack length"
    Assert-True (-not (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged)) "K2 slot reuse rejects equal-length std.pack byte corruption"
    Assert-True ((Get-BloodFileSha256 -Path $k2uLivePack) -eq $k2uCorruptHashBefore) "K2 slot reuse check does not mutate corrupted live std.pack"
    [System.IO.File]::WriteAllBytes($k2uLivePack, $k2uPackOriginal)
    [System.IO.File]::SetLastWriteTimeUtc($k2uLivePack, $k2uOdd)
    Assert-True (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged) "K2 slot reuse accepts restored equal-length std.pack bytes"
    $k2uLiveDeepProof = Join-Path $k2uLive $k2uDeepRel
    $k2uDeepOriginal = [System.IO.File]::ReadAllBytes($k2uLiveDeepProof)
    Remove-Item -LiteralPath $k2uLiveDeepProof -Force
    Assert-True (-not (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged)) "K2 slot reuse rejects missing deep behavior-1 proof"
    [System.IO.File]::WriteAllBytes($k2uLiveDeepProof, $k2uDeepOriginal)
    [System.IO.File]::SetLastWriteTimeUtc($k2uLiveDeepProof, $k2uOdd)
    Assert-True (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged) "K2 slot reuse accepts restored deep behavior-1 proof"
    [System.IO.File]::SetLastWriteTimeUtc($k2uLiveProof, $k2uOdd.AddTicks(1))
    Assert-True (-not (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged)) "K2 slot reuse rejects 1-tick stale proof mtime"
    Assert-True ([System.IO.File]::GetLastWriteTimeUtc($k2uLiveProof).Ticks -eq $k2uOdd.AddTicks(1).Ticks) "K2 slot reuse check does not mutate live proof mtime"
    [System.IO.File]::SetLastWriteTimeUtc($k2uLiveProof, $k2uOdd)
    [System.IO.File]::WriteAllBytes((Join-Path $k2uStaged "sysroot.k2"), [byte[]]@())
    Assert-True (-not (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged)) "K2 slot reuse rejects empty sysroot.k2"
    [System.IO.File]::WriteAllText((Join-Path $k2uStaged "sysroot.k2"), "k2-sysroot.k2")
    Assert-True (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged) "K2 slot reuse intact before empty pack mutation"
    [System.IO.File]::WriteAllBytes((Join-Path $k2uStaged "$k2uKey\std.pack"), [byte[]]@())
    Assert-True (-not (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged)) "K2 slot reuse rejects empty std.pack"
    [System.IO.File]::WriteAllText((Join-Path $k2uStaged "$k2uKey\std.pack"), "k2-$k2uKey\std.pack")
    $k2uSecond = "k2-std\bb"
    foreach ($k2uDir in @($k2uLive, $k2uStaged)) {
        New-Item -ItemType Directory -Force -Path (Join-Path $k2uDir $k2uSecond) | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $k2uDir "$k2uSecond\std.pack"), "secondary")
    }
    Assert-True (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged) "K2 slot reuse accepts non-empty secondary std.pack"
    foreach ($k2uDir in @($k2uLive, $k2uStaged)) { [System.IO.File]::WriteAllBytes((Join-Path $k2uDir "$k2uSecond\std.pack"), [byte[]]@()) }
    Assert-True (-not (Test-BloodStdStoreK2Valid -StdStoreDir $k2uStaged)) "K2 validation rejects empty secondary std.pack"
    Assert-True (-not (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLive -StagedStdStoreDir $k2uStaged)) "K2 slot reuse rejects empty secondary std.pack"
    $k2uV1 = Join-Path $k2u "v1"; New-Item -ItemType Directory -Force -Path (Join-Path $k2uV1 "heads") | Out-Null; [System.IO.File]::WriteAllText((Join-Path $k2uV1 "heads\main"), "v1")
    Assert-True (-not (Test-BloodStdStoreK2Valid -StdStoreDir $k2uV1)) "K2 std-store validation rejects legacy V1 store"
    $k2uLongRoot = Join-Path $WorkDir ("k2-long-" + ("d" * 80) + "\" + ("e" * 80) + "\" + ("f" * 80))
    $k2uLongLive = Join-Path $k2uLongRoot "live\std-store-0.0.2-0123456789ab"; $k2uLongStaged = Join-Path $k2uLongRoot "staged\share\blood\std-store"
    try {
        foreach ($k2uLongPlain in @($k2uLongLive, $k2uLongStaged)) {
            $k2uExt = "\\?\" + $k2uLongPlain
            [System.IO.Directory]::CreateDirectory("$k2uExt\$k2uKey") | Out-Null; [System.IO.Directory]::CreateDirectory("$k2uExt\$k2uProof") | Out-Null; [System.IO.Directory]::CreateDirectory("$k2uExt\$k2uDeepDir") | Out-Null
            foreach ($k2uRel in @("sysroot.k2", "$k2uKey\std.pack", "$k2uProof\intern.pack", $k2uDeepRel)) {
                [System.IO.File]::WriteAllText("$k2uExt\$k2uRel", "long-$k2uRel")
                [System.IO.File]::SetLastWriteTimeUtc("$k2uExt\$k2uRel", $k2uOdd)
            }
        }
        Assert-True ((Join-Path $k2uLongLive "$k2uProof\intern.pack").Length -gt 260) "Long K2 slot fixture exceeds MAX_PATH"
        $k2uLongDeepProof = "\\?\" + (Join-Path $k2uLongLive $k2uDeepRel)
        Assert-True ($k2uLongDeepProof.Length -gt 260) "Long K2 deep behavior-1 proof fixture exceeds MAX_PATH"
        Assert-True (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLongLive -StagedStdStoreDir $k2uLongStaged) "K2 slot reuse works beyond MAX_PATH on PS 5.1"
        $k2uLongDeepBytes = [System.IO.File]::ReadAllBytes($k2uLongDeepProof)
        [System.IO.File]::Delete($k2uLongDeepProof)
        Assert-True (-not (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLongLive -StagedStdStoreDir $k2uLongStaged)) "K2 slot reuse rejects missing long-path deep behavior-1 proof on PS 5.1"
        [System.IO.File]::WriteAllBytes($k2uLongDeepProof, $k2uLongDeepBytes)
        [System.IO.File]::SetLastWriteTimeUtc($k2uLongDeepProof, $k2uOdd)
        Assert-True (Test-BloodStdStoreSlotIntact -LiveSlotDir $k2uLongLive -StagedStdStoreDir $k2uLongStaged) "K2 slot reuse accepts restored long-path deep behavior-1 proof on PS 5.1"
    } finally { try { [System.IO.Directory]::Delete("\\?\" + $k2uLongRoot, $true) } catch {} }
    # Malformed K2 proof metadata fails closed; legacy/wrapped/dot archives restore proof times and omit metadata.
    $k2uProofEntry = "share/blood/std-store/" + $k2uProof.Replace('\', '/') + "/intern.pack"
    foreach ($k2MetaCase in @(@("odd", [byte[]]@(49, 50, 51)), @("short", [byte[]]@()))) {
        $k2MetaZip = Join-Path $WorkDir "k2-meta-$($k2MetaCase[0]).zip"; $k2MetaArc = [System.IO.Compression.ZipFile]::Open($k2MetaZip, [System.IO.Compression.ZipArchiveMode]::Create)
        try {
            $k2MetaProof = $k2MetaArc.CreateEntry($k2uProofEntry)
            $k2MetaProofStream = $k2MetaProof.Open(); try { $k2MetaProofStream.WriteByte(65) } finally { $k2MetaProofStream.Dispose() }
            $k2MetaEntry = $k2MetaArc.CreateEntry(".blood-proof-mtimes")
            $k2MetaStream = $k2MetaEntry.Open()
            try { $k2MetaStream.Write($k2MetaCase[1], 0, $k2MetaCase[1].Length) } finally { $k2MetaStream.Dispose() }
        } finally { $k2MetaArc.Dispose() }
        $k2MetaRejected = $false; try { Expand-BloodVerifiedArchive -ZipPath $k2MetaZip -StageDir (Join-Path $WorkDir "k2-meta-$($k2MetaCase[0])-stage") } catch { $k2MetaRejected = ($_.Exception.Message -match 'proof time metadata') }
        Assert-True $k2MetaRejected "Expand-BloodVerifiedArchive rejects malformed K2 proof time metadata ($($k2MetaCase[0]))"
    }
    $k2LegacyZip = Join-Path $WorkDir "k2-legacy.zip"; $k2LegacyArc = [System.IO.Compression.ZipFile]::Open($k2LegacyZip, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        $k2LegacyEntry = $k2LegacyArc.CreateEntry($k2uProofEntry)
        $k2LegacyEntry.LastWriteTime = [DateTimeOffset]::new(2002, 1, 2, 3, 4, 6, [TimeSpan]::Zero)
        $k2LegacyStream = $k2LegacyEntry.Open(); try { $k2LegacyStream.WriteByte(65) } finally { $k2LegacyStream.Dispose() }
    } finally { $k2LegacyArc.Dispose() }
    $k2LegacyRead = [System.IO.Compression.ZipFile]::OpenRead($k2LegacyZip)
    try { $k2LegacyTicks = $k2LegacyRead.Entries[0].LastWriteTime.UtcDateTime.Ticks } finally { $k2LegacyRead.Dispose() }
    Expand-BloodVerifiedArchive -ZipPath $k2LegacyZip -StageDir (Join-Path $WorkDir "k2-legacy-stage")
    Assert-True ([System.IO.File]::GetLastWriteTimeUtc((Join-Path $WorkDir "k2-legacy-stage\share\blood\std-store\$k2uProof\intern.pack")).Ticks -eq $k2LegacyTicks) "Legacy archive without proof metadata restores ZIP entry UTC time on proof files"
    $k2uTickBytes = [System.BitConverter]::GetBytes([long]$k2uOdd.Ticks)
    foreach ($k2WrapCase in @(@("wrapped", "release/", "release"), @("dot", "./", ""))) {
        $k2WrapZip = Join-Path $WorkDir "k2-$($k2WrapCase[0]).zip"; $k2WrapArc = [System.IO.Compression.ZipFile]::Open($k2WrapZip, [System.IO.Compression.ZipArchiveMode]::Create)
        try {
            foreach ($k2WrapEntry in @(@("$($k2WrapCase[1])bin/blood.exe", [byte[]]@(77)), @("$($k2WrapCase[1])$k2uProofEntry", [byte[]]@(80)), @("$($k2WrapCase[1]).blood-proof-mtimes", $k2uTickBytes))) {
                $k2WrapE = $k2WrapArc.CreateEntry($k2WrapEntry[0]); $k2WrapS = $k2WrapE.Open()
                try { $k2WrapS.Write($k2WrapEntry[1], 0, $k2WrapEntry[1].Length) } finally { $k2WrapS.Dispose() }
            }
        } finally { $k2WrapArc.Dispose() }
        $k2WrapStage = Join-Path $WorkDir "k2-$($k2WrapCase[0])-stage"
        Expand-BloodVerifiedArchive -ZipPath $k2WrapZip -StageDir $k2WrapStage
        $k2WrapBase = if ($k2WrapCase[2]) { Join-Path $k2WrapStage $k2WrapCase[2] } else { $k2WrapStage }
        Assert-True ([System.IO.File]::GetLastWriteTimeUtc((Join-Path $k2WrapBase $k2uProofEntry.Replace('/', '\'))).Ticks -eq $k2uOdd.Ticks) "K2 proof exact ticks restored for $($k2WrapCase[0]) archive"
        Assert-True (-not (Test-Path -LiteralPath (Join-Path $k2WrapBase ".blood-proof-mtimes"))) "K2 proof metadata skipped extraction for $($k2WrapCase[0]) archive"
    }
    $k2MixZip = Join-Path $WorkDir "k2-mixed.zip"; $k2MixArc = [System.IO.Compression.ZipFile]::Open($k2MixZip, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($k2MixName in @("bin/blood.exe", "release/bin/blood.exe")) {
            $k2MixE = $k2MixArc.CreateEntry($k2MixName); $k2MixS = $k2MixE.Open(); try { $k2MixS.WriteByte(77) } finally { $k2MixS.Dispose() }
        }
    } finally { $k2MixArc.Dispose() }
    $k2MixRejected = $false; try { Expand-BloodVerifiedArchive -ZipPath $k2MixZip -StageDir (Join-Path $WorkDir "k2-mixed-stage") } catch { $k2MixRejected = ($_.Exception.Message -match 'mixed payload roots') }
    Assert-True $k2MixRejected "Expand-BloodVerifiedArchive rejects mixed payload roots"
    # P2 regression unit tests: Select-BloodReleaseTag and empty GitHub release fallback under StrictMode
    Assert-True ($null -eq (Select-BloodReleaseTag -Releases $null)) "Select-BloodReleaseTag handles null under StrictMode"
    Assert-True ($null -eq (Select-BloodReleaseTag -Releases @())) "Select-BloodReleaseTag handles empty array under StrictMode"
    Assert-True ($null -eq (Select-BloodReleaseTag -Releases "")) "Select-BloodReleaseTag handles empty string under StrictMode"
    Assert-True ($null -eq (Select-BloodReleaseTag -Releases ([pscustomobject]@{ message = "not found" }))) "Select-BloodReleaseTag handles object missing draft/tag_name under StrictMode"
    Assert-True ($null -eq (Select-BloodReleaseTag -Releases @([pscustomobject]@{ draft = $true; tag_name = "v0.0.3" }))) "Select-BloodReleaseTag returns null when only draft releases exist"
    Assert-True ((Select-BloodReleaseTag -Releases @([pscustomobject]@{ draft = $true; tag_name = "v0.0.3" }, [pscustomobject]@{ tag_name = "v0.0.2" })) -eq "v0.0.2") "Select-BloodReleaseTag skips draft and accepts non-draft object without draft property"
    $emptyReleaseThrewExpected = $false
    try {
        & {
            function Invoke-RestMethod {
                param($Uri, $Headers, [switch]$UseBasicParsing)
                if ($Uri -like '*/releases/latest') {
                    throw "The remote server returned an error: (404) Not Found."
                }
                return @()
            }
            [void](Resolve-BloodReleaseDownloadUrls -Version "latest" -Repo "anomalyco/blood" -Arch "x86_64" -ArchiveUrl "" -ChecksumsUrl "")
        }
    } catch {
        $emptyReleaseThrewExpected = ($_.Exception.Message -match 'Could not resolve latest release tag')
    }
    Assert-True $emptyReleaseThrewExpected "Resolve-BloodReleaseDownloadUrls emits clean diagnostic (no StrictMode PropertyNotFoundException) on empty GitHub releases"

    Assert-True ($null -eq (Select-BloodReleaseTag -Releases @([pscustomobject]@{ prerelease = $true; tag_name = "v0.0.4" }))) "Select-BloodReleaseTag returns null when only prerelease releases exist"
    Assert-True ((Select-BloodReleaseTag -Releases @([pscustomobject]@{ prerelease = $true; tag_name = "v0.0.4" }, [pscustomobject]@{ tag_name = "v0.0.3" })) -eq "v0.0.3") "Select-BloodReleaseTag skips prerelease and accepts stable release"
    $winCandidates = @(
        [pscustomobject]@{ tag_name = "v0.0.18"; draft = $false; prerelease = $false; assets = @([pscustomobject]@{ name = "blood-0.0.18-linux-x86_64.tar.gz" }) },
        [pscustomobject]@{ tag_name = "v0.0.17"; draft = $false; prerelease = $true;  assets = @([pscustomobject]@{ name = "blood-0.0.17-windows-x86_64.zip" }) },
        [pscustomobject]@{ tag_name = "v0.0.16"; draft = $true;  prerelease = $false; assets = @([pscustomobject]@{ name = "blood-0.0.16-windows-x86_64.zip" }) },
        [pscustomobject]@{ tag_name = "v0.0.15"; draft = $false; prerelease = $false },
        [pscustomobject]@{ tag_name = "v0.0.12"; draft = $false; prerelease = $false; assets = @([pscustomobject]@{ name = "blood-0.0.12-windows-x86_64.zip" }) }
    )
    Assert-True ((Select-BloodReleaseTag -Releases $winCandidates -WindowsArch "x86_64") -eq "v0.0.12") "Select-BloodReleaseTag -WindowsArch skips missing-zip, prerelease, draft, and assetless releases"
    Assert-True ($null -eq (Select-BloodReleaseTag -Releases $winCandidates -WindowsArch "aarch64")) "Select-BloodReleaseTag -WindowsArch returns null when no release matches arch"
    $script:seenFallback = $false
    $script:fallbackUri = $null
    $fallbackResolved = & {
        function Invoke-RestMethod {
            param($Uri, $Headers, [switch]$UseBasicParsing)
            if ($Uri -like '*/releases/latest') {
                return [pscustomobject]@{ tag_name = "v0.0.18"; draft = $false; prerelease = $false; assets = @([pscustomobject]@{ name = "blood-0.0.18-linux-x86_64.tar.gz" }) }
            }
            $script:seenFallback = $true
            $script:fallbackUri = $Uri
            return @(
                [pscustomobject]@{ tag_name = "v0.0.18"; draft = $false; prerelease = $false; assets = @([pscustomobject]@{ name = "blood-0.0.18-linux-x86_64.tar.gz" }) },
                [pscustomobject]@{ tag_name = "v0.0.13"; draft = $false; prerelease = $true;  assets = @([pscustomobject]@{ name = "blood-0.0.13-windows-x86_64.zip" }) },
                [pscustomobject]@{ tag_name = "v0.0.12"; draft = $false; prerelease = $false; assets = @([pscustomobject]@{ name = "blood-0.0.12-windows-x86_64.zip" }) }
            )
        }
        Resolve-BloodReleaseDownloadUrls -Version "latest" -Repo "anomalyco/blood" -Arch "x86_64" -ArchiveUrl "" -ChecksumsUrl ""
    }
    Assert-True ($script:seenFallback -and $script:fallbackUri -eq 'https://api.github.com/repos/anomalyco/blood/releases?per_page=100' -and $fallbackResolved.Version -eq "0.0.12" -and $fallbackResolved.ArchiveName -eq "blood-0.0.12-windows-x86_64.zip") "Resolve-BloodReleaseDownloadUrls falls back past latest without Windows ZIP to latest stable with ZIP"

    # Regression (#3102): version resolution helpers and -ArchiveUrl version extraction
    Assert-True (Test-BloodVersionUnresolved -Version $null) "Test-BloodVersionUnresolved accepts null"
    Assert-True (Test-BloodVersionUnresolved -Version "   ") "Test-BloodVersionUnresolved accepts whitespace"
    Assert-True (Test-BloodVersionUnresolved -Version " LATEST ") "Test-BloodVersionUnresolved accepts LATEST case-insensitively"
    Assert-True (-not (Test-BloodVersionUnresolved -Version "0.0.20")) "Test-BloodVersionUnresolved rejects 0.0.20"
    Assert-True ((Get-BloodVersionFromArchiveName -ArchiveFileName "blood-0.0.20-windows-x86_64.zip") -eq "0.0.20") "Get-BloodVersionFromArchiveName extracts release version"
    Assert-True ((Get-BloodVersionFromArchiveName -ArchiveFileName "blood-0.0.20-rc.1-windows-aarch64.zip") -eq "0.0.20-rc.1") "Get-BloodVersionFromArchiveName extracts prerelease version"
    Assert-True ((Get-BloodVersionFromArchiveName -ArchiveFileName "blood-v0.0.20-windows-x86_64.zip") -eq "0.0.20") "Get-BloodVersionFromArchiveName strips leading v before digit"
    Assert-True ((Get-BloodVersionFromArchiveName -ArchiveFileName "blood-V0.0.20-windows-x86_64.zip") -eq "0.0.20") "Get-BloodVersionFromArchiveName strips leading V before ASCII digit"
    $nonAsciiDigitVer = "v" + [char]0x0661 + ".0.0"
    Assert-True ((Get-BloodVersionFromArchiveName -ArchiveFileName "blood-$nonAsciiDigitVer-windows-x86_64.zip") -ceq $nonAsciiDigitVer) "Get-BloodVersionFromArchiveName keeps leading v before non-ASCII digit"
    Assert-True ((Resolve-BloodInitialArchiveVersion -Version $nonAsciiDigitVer -ArchiveFileName "blood.zip") -ceq $nonAsciiDigitVer) "Resolve-BloodInitialArchiveVersion keeps leading v before non-ASCII digit"
    Assert-True ($null -eq (Get-BloodVersionFromArchiveName -ArchiveFileName "blood.zip")) "Get-BloodVersionFromArchiveName returns null when name has no version"
    Assert-True ($null -eq (Get-BloodVersionFromArchiveName -ArchiveFileName "blood-latest-windows-x86_64.zip")) "Get-BloodVersionFromArchiveName rejects literal latest"
    Assert-True ((Resolve-BloodInitialArchiveVersion -Version "v0.0.9" -ArchiveFileName "blood-0.0.1-windows-x86_64.zip") -eq "0.0.9") "Resolve-BloodInitialArchiveVersion honors explicit -Version and strips leading v"
    Assert-True ((Resolve-BloodInitialArchiveVersion -Version "latest" -ArchiveFileName "blood-0.0.20-windows-x86_64.zip") -eq "0.0.20") "Resolve-BloodInitialArchiveVersion falls back to archive name when version is latest"
    Assert-True ((Resolve-BloodInitialArchiveVersion -Version "latest" -ArchiveFileName "blood.zip") -eq "latest") "Resolve-BloodInitialArchiveVersion leaves latest for post-smoke banner resolution"
    Assert-True ((Get-BloodVersionFromBanner -Banner "blood 0.0.20 (#199df3de, store vintage #c0ae8ad1)") -eq "0.0.20") "Get-BloodVersionFromBanner parses standard blood --version banner"
    Assert-True ((Get-BloodVersionFromBanner -Banner "blood 0.1.0-rc.1+build.42 (abc)`nextra line") -eq "0.1.0-rc.1+build.42") "Get-BloodVersionFromBanner parses first line with prerelease and build metadata"
    Assert-True ((Get-BloodVersionFromBanner -Banner "blood v0.0.20") -eq "0.0.20") "Get-BloodVersionFromBanner accepts optional v prefix with no trailing details"
    Assert-True ($null -eq (Get-BloodVersionFromBanner -Banner "cross-arch-verified (PE32+ ARM64 0xAA64)")) "Get-BloodVersionFromBanner rejects cross-arch placeholder"
    Assert-True ($null -eq (Get-BloodVersionFromBanner -Banner "blood latest (mock)")) "Get-BloodVersionFromBanner rejects literal latest"
    Assert-True ($null -eq (Get-BloodVersionFromBanner -Banner "bdev 0.2.0 (mock)")) "Get-BloodVersionFromBanner rejects non-blood banner"
    Assert-True ($null -eq (Get-BloodVersionFromBanner -Banner "BLOOD 0.0.20 (mock)")) "Get-BloodVersionFromBanner requires lowercase blood prefix"
    Assert-True ($null -eq (Get-BloodVersionFromBanner -Banner "blood 0.0.20..1 (mock)")) "Get-BloodVersionFromBanner rejects malformed double-dot version"
    Assert-True ($null -eq (Get-BloodVersionFromBanner -Banner "blood 0.0.20- (mock)")) "Get-BloodVersionFromBanner rejects trailing hyphen version"
    $urlNamed = Resolve-BloodReleaseDownloadUrls -Version "latest" -Repo "anomalyco/blood" -Arch "x86_64" -ArchiveUrl "https://example.invalid/releases/blood-0.0.20-windows-x86_64.zip?sig=abc" -ChecksumsUrl ""
    Assert-True ($urlNamed.Version -eq "0.0.20" -and $urlNamed.ArchiveName -eq "blood-0.0.20-windows-x86_64.zip") "Resolve-BloodReleaseDownloadUrls extracts version from -ArchiveUrl file name when -Version is latest"
    $urlPlain = Resolve-BloodReleaseDownloadUrls -Version "latest" -Repo "anomalyco/blood" -Arch "x86_64" -ArchiveUrl "https://example.invalid/releases/blood.zip" -ChecksumsUrl ""
    Assert-True ($urlPlain.Version -eq "latest") "Resolve-BloodReleaseDownloadUrls keeps latest for versionless -ArchiveUrl until staged smoke test"
    $urlExplicit = Resolve-BloodReleaseDownloadUrls -Version "v0.0.21" -Repo "anomalyco/blood" -Arch "x86_64" -ArchiveUrl "https://example.invalid/releases/blood.zip" -ChecksumsUrl ""
    Assert-True ($urlExplicit.Version -eq "0.0.21") "Resolve-BloodReleaseDownloadUrls normalizes explicit -Version for -ArchiveUrl"
    Assert-True ($null -eq (Get-BloodVersionFromArchiveName -ArchiveFileName "blood-0.0.20-windows-x86_64.zip`n")) "Get-BloodVersionFromArchiveName rejects trailing newline"
    Assert-True ((Get-BloodVersionFromBanner -Banner "`n  blood 0.0.20 (abc)") -eq "0.0.20") "Get-BloodVersionFromBanner skips leading blank line"
    Assert-True (Test-BloodOwnedStdStoreDirName -Name (Get-BloodStdStoreSlotName -Version "0.1.0-rc.1+build.42" -Sha256 "abcdef0123456789")) "Build-metadata version produces an owned std-store slot name"
    $smartSample = "C:\Users\O'Brien" + [char]0x2019 + "s\Blood\bin"
    $smartEscaped = [System.Management.Automation.Language.CodeGeneration]::EscapeSingleQuotedStringContent($smartSample)
    $smartParsed = [scriptblock]::Create("'$smartEscaped'").Invoke()[0]
    Assert-True ($smartParsed -eq $smartSample) "EscapeSingleQuotedStringContent preserves ASCII and Unicode smart single quotes"
    $unitRegSubKey = "Software\BloodInstallerUnitTest-$([guid]::NewGuid().ToString('N'))"
    try {
        $prevProcPath = $env:Path
        $unitBin = Join-Path $WorkDir "unit-path-bin"
        $u1 = Update-BloodUserPathRegistry -PathToken $unitBin -ExpandedBinDir $unitBin -RegistrySubKey $unitRegSubKey
        $u2 = Update-BloodUserPathRegistry -PathToken $unitBin -ExpandedBinDir $unitBin -RegistrySubKey $unitRegSubKey
        Assert-True ($u1.Changed -eq $true -and $u1.ProcessChanged -eq $false -and $u2.Changed -eq $false -and $u2.ProcessChanged -eq $false -and $env:Path -eq $prevProcPath) "Update-BloodUserPathRegistry reports ProcessChanged=$false on isolated subkey without mutating process PATH"
    } finally {
        [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($unitRegSubKey, $false)
    }

    Assert-True (Test-BloodShouldRemoveUserPath -Manifest ([pscustomobject]@{ path_updated = $true })) "PATH removal enabled when path_updated=true"
    Assert-True (-not (Test-BloodShouldRemoveUserPath -Manifest ([pscustomobject]@{ path_updated = $false }))) "PATH removal skipped when path_updated=false"
    Assert-True (Test-BloodShouldRemoveUserPath -Manifest ([pscustomobject]@{ product = "blood" })) "PATH removal enabled for legacy manifest lacking path_updated"
    Assert-True (-not (Test-BloodShouldRemoveUserPath -Manifest ([pscustomobject]@{ path_updated = $true }) -NoPathUpdate)) "PATH removal skipped when -NoPathUpdate is set"
    $hostCanonArch = Get-HostWindowsCanonicalArch
    Assert-True ((Resolve-BloodCanonicalArch -ArchName "") -eq $hostCanonArch) "Resolve-BloodCanonicalArch auto-detects host arch ($hostCanonArch) when omitted"
    Assert-True ((Resolve-BloodCanonicalArch -ArchName "arm64") -eq "aarch64") "Resolve-BloodCanonicalArch maps arm64 -> aarch64"
    Assert-True ((Resolve-BloodCanonicalArch -ArchName "x64") -eq "x86_64") "Resolve-BloodCanonicalArch maps x64 -> x86_64"

    # Visual Studio 2026 ("18") toolchain discovery regression tests (#144)
    $prevProcArch = $env:PROCESSOR_ARCHITECTURE
    $prevProcArchW64 = $env:PROCESSOR_ARCHITEW6432
    try {
        $env:PROCESSOR_ARCHITECTURE = "AMD64"
        $env:PROCESSOR_ARCHITEW6432 = ""
        $x64LlvmDirs = @(Get-BloodStandardLlvmDirs)
        $vs18X64Bt86 = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\Llvm\x64\bin"
        $vs18X64Comm = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin"
        $vs18X64Ins  = "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Tools\Llvm\x64\bin"
        $vs26X64Bt86 = "C:\Program Files (x86)\Microsoft Visual Studio\2026\BuildTools\VC\Tools\Llvm\x64\bin"
        $vs22X64Bt86 = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\Llvm\x64\bin"
        $idx18 = [Array]::IndexOf($x64LlvmDirs, $vs18X64Bt86)
        $idx26 = [Array]::IndexOf($x64LlvmDirs, $vs26X64Bt86)
        $idx22 = [Array]::IndexOf($x64LlvmDirs, $vs22X64Bt86)
        Assert-True (($x64LlvmDirs -contains $vs18X64Comm) -and ($x64LlvmDirs -contains $vs18X64Ins) -and ($idx18 -ge 0) -and ($idx18 -lt $idx26) -and ($idx26 -lt $idx22)) "Get-BloodStandardLlvmDirs (x64) probes Visual Studio 18 before 2026 and 2022"

        $env:PROCESSOR_ARCHITECTURE = "ARM64"
        $armLlvmDirs = @(Get-BloodStandardLlvmDirs)
        $vs18ArmBt86 = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\Llvm\ARM64\bin"
        Assert-True ($armLlvmDirs -contains $vs18ArmBt86) "Get-BloodStandardLlvmDirs (ARM64) probes Visual Studio 18 BuildTools ARM64 bin"
    } finally {
        $env:PROCESSOR_ARCHITECTURE = $prevProcArch
        $env:PROCESSOR_ARCHITEW6432 = $prevProcArchW64
    }
    $vsMockPf64 = Join-Path $WorkDir "vs-mock-pf64"
    $vsMockPf86 = Join-Path $WorkDir "vs-mock-pf86"
    $vsMock18Bt = Join-Path $vsMockPf86 "Microsoft Visual Studio\18\BuildTools"
    $vsMock22Cm = Join-Path $vsMockPf64 "Microsoft Visual Studio\2022\Community"
    New-Item -ItemType Directory -Force -Path $vsMock18Bt, $vsMock22Cm | Out-Null
    $vsFallback = @(Get-BloodVisualStudioFallbackRoots -ProgramFilesRoots @($vsMockPf64, $vsMockPf86, $vsMockPf86))
    Assert-True ($vsFallback.Count -eq 2 -and $vsFallback[0] -eq $vsMock18Bt -and $vsFallback[1] -eq $vsMock22Cm) "Get-BloodVisualStudioFallbackRoots orders Visual Studio 18 (x86 BuildTools) ahead of 2022 (Program Files) without duplicates"

    # Verify install.ps1 and uninstall.ps1 NEVER call [Environment]::SetEnvironmentVariable via PowerShell AST
    $instTokens = $null; $instErrs = $null
    $instAst = [System.Management.Automation.Language.Parser]::ParseFile($installScript, [ref]$instTokens, [ref]$instErrs)
    $uninstTokens = $null; $uninstErrs = $null
    $uninstAst = [System.Management.Automation.Language.Parser]::ParseFile($uninstallScript, [ref]$uninstTokens, [ref]$uninstErrs)
    $instSetEnvCalls = @($instAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.InvokeMemberExpressionAst] -and $n.Member.Extent.Text -eq 'SetEnvironmentVariable' }, $true))
    $uninstSetEnvCalls = @($uninstAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.InvokeMemberExpressionAst] -and $n.Member.Extent.Text -eq 'SetEnvironmentVariable' }, $true))
    Assert-True ($instSetEnvCalls.Count -eq 0) "install.ps1 AST contains zero SetEnvironmentVariable calls"
    Assert-True ($uninstSetEnvCalls.Count -eq 0) "uninstall.ps1 AST contains zero SetEnvironmentVariable calls"
    $instRaw = [System.IO.File]::ReadAllText($installScript)
    $uninstRaw = [System.IO.File]::ReadAllText($uninstallScript)
    Assert-True ($instRaw -match 'DoNotExpandEnvironmentNames' -and $instRaw -match 'ExpandString' -and $instRaw -match 'SendMessageTimeoutW') "install.ps1 uses DoNotExpandEnvironmentNames + ExpandString + SendMessageTimeoutW"
    Assert-True ($uninstRaw -match 'DoNotExpandEnvironmentNames' -and $uninstRaw -match 'ExpandString' -and $uninstRaw -match 'SendMessageTimeoutW') "uninstall.ps1 uses DoNotExpandEnvironmentNames + ExpandString + SendMessageTimeoutW"

    # -----------------------------------------------------------------------
    # 3. Build real PE32+ mock blood.exe v1 & v2, bdev.exe, legacy.exe + packs
    # -----------------------------------------------------------------------
    Write-Host "==> [3/7] Compiling Unicode-safe PE32+ mock binaries and testing package-windows.ps1 hardening"
    $mockDir = Join-Path $WorkDir "mock"
    New-Item -ItemType Directory -Force -Path $mockDir | Out-Null

    $bloodV1 = Join-Path $mockDir "blood-v1.exe"
    $bloodV2 = Join-Path $mockDir "blood-v2.exe"
    $bdevV1 = Join-Path $mockDir "bdev-v1.exe"
    $legacyExe = Join-Path $mockDir "legacy.exe"
    Compile-MockBloodExe -VersionBanner "blood 0.0.1 (mock-v1)" -SourcePath (Join-Path $mockDir "v1.c") -OutExe $bloodV1
    Compile-MockBloodExe -VersionBanner "blood 0.0.2 (mock-v2)" -SourcePath (Join-Path $mockDir "v2.c") -OutExe $bloodV2
    Compile-MockBloodExe -VersionBanner "bdev 0.2.0 (mock)" -SourcePath (Join-Path $mockDir "bdev.c") -OutExe $bdevV1
    Compile-MockBloodExe -VersionBanner "legacy 0.0.1 (mock)" -SourcePath (Join-Path $mockDir "legacy.c") -OutExe $legacyExe

    $stdV1 = Join-Path $mockDir "std-store-v1"
    $stdV2 = Join-Path $mockDir "std-store-v2"
    $stdNoSeg = Join-Path $mockDir "std-store-noseg"
    # Mock K2 sysroots: sysroot.k2 manifest + k2-std\<key>\std.pack (the layout blood build --std-store seals).
    $k2Rel = 'k2-std\ab12cd34'
    New-Item -ItemType Directory -Force -Path (Join-Path $stdV1 $k2Rel) | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stdV2 $k2Rel) | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stdNoSeg $k2Rel) | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $stdV1 "sysroot.k2"), "v1-marker")
    [System.IO.File]::WriteAllText((Join-Path $stdV1 "$k2Rel\std.pack"), "seg-v1")
    [System.IO.File]::WriteAllText((Join-Path $stdV1 "$k2Rel\std.paths"), "bmt-v1")
    [System.IO.File]::WriteAllText((Join-Path $stdV1 "$k2Rel\test.pack"), ("v1-pack-payload-" * 256))
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "sysroot.k2"), "v2-marker")
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "$k2Rel\std.pack"), "seg-v2")
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "$k2Rel\std.paths"), "bmt-v2")
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "$k2Rel\test.pack"), ("v2-pack-payload-" * 256))
    # K2 proof fixtures with odd/subsecond UTC mtimes; only proof files carry exact ticks through packaging/install.
    $v2ProofRel = "$k2Rel\proofs\ef56ab78"; New-Item -ItemType Directory -Force -Path (Join-Path $stdV2 $v2ProofRel) | Out-Null
    $v2ProofIntern = Join-Path $stdV2 "$v2ProofRel\intern.pack"; $v2ProofFront = Join-Path $stdV2 "$v2ProofRel\std.front"; $v2ProofBehavior = Join-Path $stdV2 "$v2ProofRel\behavior-1"
    [System.IO.File]::WriteAllText($v2ProofIntern, "proof-intern-v2"); [System.IO.File]::WriteAllText($v2ProofFront, "proof-front-v2"); [System.IO.File]::WriteAllText($v2ProofBehavior, "proof-behavior-1-v2")
    $oddBehaviorTime = [System.DateTime]::new(2000, 6, 7, 8, 9, 10, [System.DateTimeKind]::Utc).AddTicks(3456789)
    $oddInternTime = [System.DateTime]::new(2001, 2, 3, 4, 5, 7, [System.DateTimeKind]::Utc).AddTicks(1234567)
    $oddFrontTime = [System.DateTime]::new(1999, 12, 31, 23, 59, 59, [System.DateTimeKind]::Utc).AddTicks(7654321)
    [System.IO.File]::SetLastWriteTimeUtc($v2ProofBehavior, $oddBehaviorTime); [System.IO.File]::SetLastWriteTimeUtc($v2ProofIntern, $oddInternTime); [System.IO.File]::SetLastWriteTimeUtc($v2ProofFront, $oddFrontTime)
    $oddBehaviorTicks = [System.IO.File]::GetLastWriteTimeUtc($v2ProofBehavior).Ticks; $oddInternTicks = [System.IO.File]::GetLastWriteTimeUtc($v2ProofIntern).Ticks; $oddFrontTicks = [System.IO.File]::GetLastWriteTimeUtc($v2ProofFront).Ticks
    $sysrootTicks = [System.DateTime]::new(2003, 5, 6, 7, 8, 9, [System.DateTimeKind]::Utc).AddTicks(4567891).Ticks
    [System.IO.File]::SetLastWriteTimeUtc((Join-Path $stdV2 "sysroot.k2"), $sysrootTicks)
    # Plant junk files in stdV2 to prove package-windows.ps1 filters them out!
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "warm.pdb"), "leak-pdb")
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "warm.exe.1234.5678.pdb"), "leak-pdb-2")
    [System.IO.File]::WriteAllText((Join-Path $stdV2 ".blood-tmp-999"), "temp-leak")
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "$k2Rel\.std.pack.blood-tmp-4242-1-0"), "temp-pack-leak")
    [System.IO.File]::WriteAllText((Join-Path $stdV2 "desktop.ini"), "[.ShellClassInfo]")
    [System.IO.File]::WriteAllText((Join-Path $stdNoSeg "sysroot.k2"), "noseg-marker")

    $distV1 = Join-Path $WorkDir "dist-v1"
    $distV2 = Join-Path $WorkDir "dist-v2"
    New-Item -ItemType Directory -Force -Path $distV2 | Out-Null
    # Pre-seed distV2\SHA256SUMS.txt with a sibling Linux archive entry to prove non-destructive upsert!
    $siblingLine = ("f" * 64) + "  blood-0.0.2-linux-x86_64.tar.gz`n"
    [System.IO.File]::WriteAllText((Join-Path $distV2 "SHA256SUMS.txt"), $siblingLine, (New-Object System.Text.UTF8Encoding($false)))

    $hostArchAlias = if ($hostCanonArch -eq "aarch64") { "arm64" } else { "x64" }
    $crossArch = if ($hostCanonArch -eq "aarch64") { "x86_64" } else { "aarch64" }
    $crossArchAlias = if ($crossArch -eq "aarch64") { "arm64" } else { "x64" }

    $pkg1 = & $packageScript -Version "0.0.1" -BloodExe $bloodV1 -BdevExe $bdevV1 -StdStoreDir $stdV1 -OutDir $distV1
    # Pass arch alias (x64 / arm64) to prove canonicalization -> blood-0.0.2-windows-<canon>.zip!
    $pkg2 = & $packageScript -Version "0.0.2" -Arch $hostArchAlias -BloodExe $bloodV2 -BdevExe $bdevV1 -StdStoreDir $stdV2 -OutDir $distV2
    $pkg2Det = & $packageScript -Version "0.0.2" -Arch $hostArchAlias -BloodExe $bloodV2 -BdevExe $bdevV1 -StdStoreDir $stdV2 -OutDir (Join-Path $WorkDir "dist-det")
    Assert-True ($pkg2Det.Sha256 -eq $pkg2.Sha256) "package-windows.ps1 is deterministic for identical K2 proof inputs (same archive SHA-256)"

    Assert-True ($pkg2.Arch -eq $hostCanonArch -and $pkg2.ArchiveName -eq "blood-0.0.2-windows-$hostCanonArch.zip") "package-windows.ps1 canonicalizes -Arch $hostArchAlias -> $hostCanonArch"
    $distV2Sums = [System.IO.File]::ReadAllText($pkg2.ChecksumsPath)
    Assert-True ($distV2Sums.Contains("blood-0.0.2-linux-x86_64.tar.gz") -and $distV2Sums.Contains("blood-0.0.2-windows-$hostCanonArch.zip")) "package-windows.ps1 upserts SHA256SUMS.txt without overwriting sibling platforms"

    # Inspect v2 zip contents: README.md present, junk/.pdb filtered out, Ordinal sorted
    $v2ZipInspect = [System.IO.Compression.ZipFile]::OpenRead($pkg2.ArchivePath)
    try {
        $entryNames = @($v2ZipInspect.Entries | ForEach-Object { $_.FullName })
        $metaInspect = $v2ZipInspect.GetEntry(".blood-proof-mtimes")
        $metaMem = New-Object System.IO.MemoryStream
        $metaInStream = $metaInspect.Open()
        try { $metaInStream.CopyTo($metaMem) } finally { $metaInStream.Dispose() }
        $metaBytes = $metaMem.ToArray()
        $metaMem.Dispose()
    } finally {
        $v2ZipInspect.Dispose()
    }
    Assert-True ($entryNames -contains "README.md" -and $entryNames -contains "LICENSE" -and $entryNames -contains "uninstall.ps1") "Packaged archive includes README.md alongside LICENSE and uninstall.ps1"
    Assert-True ($entryNames -contains "UNICODE-LICENSE.txt") "Packaged archive includes the Unicode notice"
    Assert-True (-not ($entryNames | Where-Object { $_ -match 'warm.*\.pdb|\.blood-tmp-|desktop\.ini' })) "Packaged archive filters out warm*.pdb, .blood-tmp-*, and desktop.ini"
    $sortedCopy = @($entryNames)
    [Array]::Sort($sortedCopy, [System.StringComparer]::Ordinal)
    Assert-True (($entryNames -join "`n") -eq ($sortedCopy -join "`n")) "Packaged archive entries are sorted with StringComparer.Ordinal"
    Assert-True ($metaBytes.Length -eq 24 -and [System.BitConverter]::ToInt64($metaBytes, 0) -eq $oddBehaviorTicks -and [System.BitConverter]::ToInt64($metaBytes, 8) -eq $oddInternTicks -and [System.BitConverter]::ToInt64($metaBytes, 16) -eq $oddFrontTicks) "K2 proof metadata streams 3 exact UTC ticks in ordinal ZIP order"

    # Reject version split-brain (-Version 0.0.9 against blood 0.0.2)
    $verMismatchRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $packageScript,
        "-Version", "0.0.9",
        "-BloodExe", $bloodV2,
        "-BdevExe", $bdevV1,
        "-StdStoreDir", $stdV2,
        "-OutDir", (Join-Path $WorkDir "dist-badver")
    )
    Assert-True ($verMismatchRun.ExitCode -ne 0 -and ($verMismatchRun.Stdout + $verMismatchRun.Stderr) -match 'Version mismatch') "package-windows.ps1 rejects version split-brain loudly"

    # Reject mismatched PE COFF Machine (e.g. host binary passed to cross -Arch)
    $wrongMachRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $packageScript,
        "-Version", "0.0.2",
        "-Arch", $crossArchAlias,
        "-BloodExe", $bloodV2,
        "-BdevExe", $bdevV1,
        "-StdStoreDir", $stdV2,
        "-OutDir", (Join-Path $WorkDir "dist-wrongmach")
    )
    Assert-True ($wrongMachRun.ExitCode -ne 0 -and ($wrongMachRun.Stdout + $wrongMachRun.Stderr) -match 'wrong PE COFF Machine') "package-windows.ps1 rejects PE COFF machine mismatch for -Arch $crossArchAlias"

    # Cross-arch ARM64 (0xAA64) PE32+ mock binaries: package a standalone archive, then
    # cross-stage it through install.ps1 with the PE header check below.
    $bloodArm64 = if ($hostCanonArch -eq "aarch64") { $bloodV2 } else {
        $p = Join-Path $mockDir "blood-arm64.exe"
        Compile-CrossArchMockPe -Arch "aarch64" -SourcePath (Join-Path $mockDir "arm64_blood.c") -OutExe $p
        $p
    }
    $bdevArm64 = if ($hostCanonArch -eq "aarch64") { $bdevV1 } else {
        $p = Join-Path $mockDir "bdev-arm64.exe"
        Compile-CrossArchMockPe -Arch "aarch64" -SourcePath (Join-Path $mockDir "arm64_bdev.c") -OutExe $p
        $p
    }
    Assert-True ((Get-BloodPeMachine -Path $bloodArm64) -eq [uint16]0xAA64) "Cross-arch mock blood.exe has PE COFF Machine 0xAA64"

    $distArmOnly = Join-Path $WorkDir "dist-arm64-only"
    $pkgArmOnly = & $packageScript -Version "0.0.2" -Arch "arm64" -BloodExe $bloodArm64 -BdevExe $bdevArm64 -StdStoreDir $stdV2 -OutDir $distArmOnly
    Assert-True ($pkgArmOnly.Arch -eq "aarch64" -and $pkgArmOnly.ArchiveName -eq "blood-0.0.2-windows-aarch64.zip") "package-windows.ps1 packages ARM64 (0xAA64) archive"

    # Now package the cross-arch archive into shared $distV2 to prove both arch checksums land.
    $crossBlood = if ($crossArch -eq "aarch64") { $bloodArm64 } else {
        $x64Tmp = Join-Path $mockDir "blood-x64-cross.exe"
        Compile-CrossArchMockPe -Arch "x86_64" -SourcePath (Join-Path $mockDir "x64_blood.c") -OutExe $x64Tmp
        $x64Tmp
    }
    $crossBdev = if ($crossArch -eq "aarch64") { $bdevArm64 } else {
        $x64Bdev = Join-Path $mockDir "bdev-x64-cross.exe"
        Compile-CrossArchMockPe -Arch "x86_64" -SourcePath (Join-Path $mockDir "x64_bdev.c") -OutExe $x64Bdev
        $x64Bdev
    }
    $pkg2Cross = & $packageScript -Version "0.0.2" -Arch $crossArchAlias -BloodExe $crossBlood -BdevExe $crossBdev -StdStoreDir $stdV2 -OutDir $distV2
    Assert-True ($pkg2Cross.Arch -eq $crossArch -and $pkg2Cross.ArchiveName -eq "blood-0.0.2-windows-$crossArch.zip") "package-windows.ps1 packages the cross arch ($crossArch) archive"

    # Cross-stage ARM64 (0xAA64) archive via install.ps1 on x64 host: must verify 0xAA64 PE header cleanly without executing!
    $crossInstallRoot = Join-Path $WorkDir "install-arm64-cross"
    $armInstallRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkgArmOnly.ArchivePath,
        "-ChecksumsPath", $pkgArmOnly.ChecksumsPath,
        "-InstallRoot", $crossInstallRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    if ($armInstallRun.ExitCode -ne 0) { Write-Host "ARM64 INSTALL STDOUT: $($armInstallRun.Stdout)"; Write-Host "ARM64 INSTALL STDERR: $($armInstallRun.Stderr)" }
    Assert-True ($armInstallRun.ExitCode -eq 0 -and (Test-Path -LiteralPath (Join-Path $crossInstallRoot "bin\blood.exe"))) "install.ps1 stages ARM64 (0xAA64) archive cleanly with PE32+ verification"
    Assert-True ((Get-BloodPeMachine -Path (Join-Path $crossInstallRoot "bin\blood.exe")) -eq [uint16]0xAA64) "Installed cross-arch bin\blood.exe preserves PE COFF Machine 0xAA64"

    # Reject a K2 std-store with no sealed k2-std\<key>\std.pack
    $noSegRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $packageScript,
        "-Version", "0.0.2",
        "-BloodExe", $bloodV2,
        "-BdevExe", $bdevV1,
        "-StdStoreDir", $stdNoSeg,
        "-OutDir", (Join-Path $WorkDir "dist-noseg")
    )
    Assert-True ($noSegRun.ExitCode -ne 0 -and ($noSegRun.Stdout + $noSegRun.Stderr) -match 'k2-std\\<key>\\std\.pack') "package-windows.ps1 rejects std-store missing k2-std\<key>\std.pack"
    $stdEmptySecond = Join-Path $mockDir "std-empty-second"
    New-Item -ItemType Directory -Force -Path (Join-Path $stdEmptySecond $k2Rel), (Join-Path $stdEmptySecond "k2-std\bb") | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $stdEmptySecond "sysroot.k2"), "marker")
    [System.IO.File]::WriteAllText((Join-Path $stdEmptySecond "$k2Rel\std.pack"), "seg")
    [System.IO.File]::WriteAllBytes((Join-Path $stdEmptySecond "k2-std\bb\std.pack"), [byte[]]@())
    $emptySecondRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $packageScript,
        "-Version", "0.0.2",
        "-BloodExe", $bloodV2,
        "-BdevExe", $bdevV1,
        "-StdStoreDir", $stdEmptySecond,
        "-OutDir", (Join-Path $WorkDir "dist-empty-second")
    )
    Assert-True ($emptySecondRun.ExitCode -ne 0 -and ($emptySecondRun.Stdout + $emptySecondRun.Stderr) -match 'std\.pack') "package-windows.ps1 rejects empty secondary k2-std pack"

    # Inject bin/legacy.exe into v1 archive (absent in v2) to prove orphan retirement on upgrade
    $pkg1Sha = Add-ExtraEntryToZipAndResign -ZipPath $pkg1.ArchivePath -ChecksumsPath $pkg1.ChecksumsPath -SourceFile $legacyExe -EntryName "bin/legacy.exe"
    $v1Slot = "std-store-0.0.1-$($pkg1Sha.Substring(0, 12))"
    $v2Slot = "std-store-0.0.2-$($pkg2.Sha256.Substring(0, 12))"

    Assert-True (Test-Path -LiteralPath $pkg1.ArchivePath) "Packaged v1 archive: $($pkg1.ArchiveName)"
    Assert-True (Test-Path -LiteralPath $pkg2.ArchivePath) "Packaged v2 archive: $($pkg2.ArchiveName)"

    # -----------------------------------------------------------------------
    # 4. Fail-closed tampered SHA-256 test
    # -----------------------------------------------------------------------
    Write-Host "==> [4/7] Tampered SHA-256 fail-closed check"
    $tamperedDir = Join-Path $WorkDir "tampered"
    New-Item -ItemType Directory -Force -Path $tamperedDir | Out-Null
    $tamperedZip = Join-Path $tamperedDir $pkg1.ArchiveName
    $bytes = [System.IO.File]::ReadAllBytes($pkg1.ArchivePath)
    $bytes[$bytes.Length - 1] = $bytes[$bytes.Length - 1] -bxor 0xFF
    [System.IO.File]::WriteAllBytes($tamperedZip, $bytes)

    $tamperInstallRoot = Join-Path $WorkDir "install-tampered"
    $tamperRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $tamperedZip,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $tamperInstallRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($tamperRun.ExitCode -ne 0) "Tampered archive fails closed with non-zero exit ($($tamperRun.ExitCode))"
    Assert-True (($tamperRun.Stderr + $tamperRun.Stdout) -match 'SHA-256 mismatch') "Tampered archive reports SHA-256 mismatch"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $tamperInstallRoot "bin\blood.exe"))) "Tampered archive aborted BEFORE extraction"

    # Matching -ExpectedSha256 (uppercase) succeeds against a matching archive + SHA256SUMS.txt
    $expectedOkRoot = Join-Path $WorkDir "install-expected-sha-ok"
    $expectedOkRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $expectedOkRoot,
        "-ExpectedSha256", $pkg1Sha.ToUpperInvariant(),
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    if ($expectedOkRun.ExitCode -ne 0) { Write-Host "EXPECTED SHA OK STDOUT: $($expectedOkRun.Stdout)"; Write-Host "EXPECTED SHA OK STDERR: $($expectedOkRun.Stderr)" }
    Assert-True ($expectedOkRun.ExitCode -eq 0) "Matching -ExpectedSha256 (uppercase) succeeds"
    Assert-True (Test-Path -LiteralPath (Join-Path $expectedOkRoot "bin\blood.exe")) "Matching -ExpectedSha256 extracted bin\blood.exe"

    # Replace the caller's archive after hashing but before extraction.
    $swapDir = Join-Path $WorkDir "archive-swap"
    $swapTemp = Join-Path $swapDir "temp"
    $swapTempTarget = Join-Path $swapDir "temp-target"
    New-Item -ItemType Directory -Force -Path $swapTempTarget | Out-Null
    New-Item -ItemType Junction -Path $swapTemp -Target $swapTempTarget | Out-Null
    $swapAcl = Get-Acl -LiteralPath $swapTempTarget
    $everyone = [System.Security.Principal.SecurityIdentifier]::new([System.Security.Principal.WellKnownSidType]::WorldSid, $null)
    $swapAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
        $everyone, 'Modify', 'ContainerInherit, ObjectInherit', 'InheritOnly', 'Allow'))
    $swapAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
        $everyone, 'ReadAndExecute, CreateFiles, CreateDirectories', 'None', 'None', 'Allow'))
    Set-Acl -LiteralPath $swapTempTarget -AclObject $swapAcl
    $swapSource = Join-Path $swapDir $pkg1.ArchiveName
    [System.IO.File]::Copy($pkg1.ArchivePath, $swapSource)
    $swapRoot = Join-Path $WorkDir "install-archive-swap"
    $swapState = @{ Source = $swapSource; Replacement = $pkg2.ArchivePath; Temp = $swapTemp; Swapped = $false; Private = $false }
    $swapAction = {
        [System.IO.File]::Copy($swapState.Replacement, $swapState.Source, $true)
        $swapState.Swapped = $true
        $files = @(Get-ChildItem -LiteralPath $swapState.Temp -File -Force)
        if ($files.Count -eq 1) {
            $probe = $null
            try {
                $probe = [System.IO.File]::Open($files[0].FullName, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite,
                    ([System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete))
            } catch {
                $swapState.Private = ($_.Exception.GetBaseException() -is [System.IO.IOException])
            } finally {
                if ($null -ne $probe) { $probe.Dispose() }
            }
        }
    }.GetNewClosure()
    $swapBreakpoint = Set-PSBreakpoint -Command Expand-BloodVerifiedArchive -Action $swapAction
    $savedTemp = $env:TEMP
    $savedTmp = $env:TMP
    try {
        $env:TEMP = $swapTemp
        $env:TMP = $swapTemp
        & $installScript -ArchivePath $swapSource -ChecksumsPath $pkg1.ChecksumsPath -ExpectedSha256 $pkg1Sha -InstallRoot $swapRoot -NoPathUpdate -SkipDoctor
    } finally {
        $env:TEMP = $savedTemp
        $env:TMP = $savedTmp
        Remove-PSBreakpoint -Breakpoint $swapBreakpoint
    }
    Assert-True ($swapState.Swapped -and (Get-BloodFileSha256 -Path $swapSource) -eq $pkg2.Sha256) "Caller archive was replaced between verification and extraction"
    Assert-True $swapState.Private "Snapshot excludes other opens even under permissive temporary-directory ACLs"
    $swapManifest = [System.IO.File]::ReadAllText((Join-Path $swapRoot ".blood-install-manifest.json")) | ConvertFrom-Json
    Assert-True ($swapManifest.archive -eq $pkg1.ArchiveName -and $swapManifest.sha256 -eq $pkg1Sha) "Manifest records original archive name and trusted digest"
    Assert-True ($swapManifest.version_banner -eq "blood 0.0.1 (mock-v1)" -and (& (Join-Path $swapRoot "bin\blood.exe") --version) -eq "blood 0.0.1 (mock-v1)") "Installer smoke-ran and installed the verified payload"
    Assert-True (@(Get-ChildItem -LiteralPath $swapTemp -Force).Count -eq 0) "Archive swap left no temporary files"

    # Exercise the real download entry point, with only the HTTP transport mocked.
    & {
        $mock = @{ ArchiveUrl = "https://fixture.invalid/$($pkg1.ArchiveName)"; SumsUrl = "https://fixture.invalid/SHA256SUMS.txt" }
        $pathLikeName = "escaped-windows-$hostCanonArch.zip"
        $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
        try { $mock.User = $identity.User } finally { $identity.Dispose() }
        function Invoke-WebRequest {
            param($Uri, $OutFile, $Headers, [switch]$UseBasicParsing)
            if ($Uri -eq $mock.SumsUrl) {
                $mock.Sums = $OutFile
                $acl = Get-Acl -LiteralPath ([System.IO.Path]::GetDirectoryName($OutFile))
                $rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
                $mock.Private = ($acl.AreAccessRulesProtected -and $rules.Count -eq 1 -and
                    $rules[0].IdentityReference.Equals($mock.User) -and $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Equals($mock.User))
                if ($mock.Mode -eq 'pathlike-name') {
                    [System.IO.File]::WriteAllText($OutFile, "$pkg1Sha  $pathLikeName`n", [System.Text.UTF8Encoding]::new($false))
                } else {
                    [System.IO.File]::WriteAllBytes($OutFile, [System.IO.File]::ReadAllBytes($pkg1.ChecksumsPath))
                }
            } elseif ($Uri -eq $mock.ArchiveUrl) {
                $mock.ArchiveRequests++
                $mock.Archive = $OutFile
                if ([System.IO.Path]::GetDirectoryName([System.IO.Path]::GetFullPath($OutFile)) -ne [System.IO.Path]::GetDirectoryName($mock.Sums)) {
                    throw "Archive download escaped private staging: $OutFile"
                }
                $acl = Get-Acl -LiteralPath $mock.Sums
                $rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
                $mock.SumsPrivate = ($rules.Count -eq 1 -and $rules[0].IdentityReference.Equals($mock.User))
                if ($mock.Mode -eq 'rewrite-sums') {
                    # Even the installer identity replacing staged sums cannot change
                    # the digest already obtained before the archive request.
                    [System.IO.File]::WriteAllText($mock.Sums, "$($pkg2.Sha256)  $($pkg1.ArchiveName)`n", [System.Text.UTF8Encoding]::new($false))
                    [System.IO.File]::WriteAllBytes($OutFile, [System.IO.File]::ReadAllBytes($pkg2.ArchivePath))
                } else {
                    [System.IO.File]::WriteAllBytes($OutFile, [System.IO.File]::ReadAllBytes($pkg1.ArchivePath))
                }
            } else { throw "Unexpected mock download: $Uri" }
        }
        $savedTemp = $env:TEMP
        $savedTmp = $env:TMP
        try {
            $env:TEMP = $swapTemp
            $env:TMP = $swapTemp
            foreach ($mode in @('post-hash', 'rewrite-sums', 'pin-mismatch', 'pathlike-name')) {
                $mock.Mode = $mode
                $mock.ArchiveRequests = 0
                $mock.Private = $false
                $mock.SumsPrivate = $false
                $mock.Blocked = $false
                $mock.Replacement = $pkg2.ArchivePath
                $downloadRoot = Join-Path $WorkDir "install-download-$mode"
                $downloadArgs = @{ Version = "0.0.1"; ArchiveUrl = $mock.ArchiveUrl; ChecksumsUrl = $mock.SumsUrl
                    InstallRoot = $downloadRoot; NoPathUpdate = $true; SkipDoctor = $true }
                $breakpoint = $null
                if ($mode -eq 'post-hash') {
                    $action = {
                        try { [System.IO.File]::Copy($mock.Replacement, $mock.Archive, $true) } catch {
                            $mock.Blocked = (($_.Exception.GetBaseException().HResult -band 0xffff) -eq 32)
                        }
                    }.GetNewClosure()
                    $breakpoint = Set-PSBreakpoint -Command Expand-BloodVerifiedArchive -Action $action
                } elseif ($mode -eq 'pin-mismatch') {
                    $downloadArgs.ExpectedSha256 = "0" * 64
                } elseif ($mode -eq 'pathlike-name') {
                    $downloadArgs.Remove('ArchiveUrl')
                    $downloadArgs.Version = 'test/../../escaped'
                    $downloadArgs.Repo = 'example-org/blood'
                    $mock.ArchiveUrl = "https://github.com/example-org/blood/releases/download/vtest/../../escaped/blood-test/../../$pathLikeName"
                }
                $failure = ""
                try {
                    & $installScript @downloadArgs
                } catch {
                    $failure = $_.Exception.Message
                } finally {
                    if ($null -ne $breakpoint) { Remove-PSBreakpoint -Breakpoint $breakpoint }
                }
                Assert-True $mock.Private "Download staging is owner-only before writing sums ($mode)"
                if ($mode -eq 'pin-mismatch') {
                    Assert-True ($mock.ArchiveRequests -eq 0 -and $failure -match 'Aborting before download' -and -not (Test-Path -LiteralPath $downloadRoot)) "Mismatched pinned download digest aborts before requesting archive"
                } else {
                    Assert-True ($mock.SumsPrivate -and $mock.ArchiveRequests -eq 1) "Downloaded sums exclude other principals before archive request ($mode)"
                    if ($mode -eq 'post-hash') {
                        Assert-True ($failure -eq "" -and $mock.Blocked) "Downloaded archive rejects actual post-hash replacement with a sharing violation"
                        $manifest = [System.IO.File]::ReadAllText((Join-Path $downloadRoot ".blood-install-manifest.json")) | ConvertFrom-Json
                        Assert-True ($manifest.archive -eq $pkg1.ArchiveName -and $manifest.sha256 -eq $pkg1Sha -and $manifest.version_banner -eq "blood 0.0.1 (mock-v1)") "Downloaded archive retains trusted name, digest and smoke-run payload"
                    } elseif ($mode -eq 'pathlike-name') {
                        Assert-True ($failure -eq "") "Path-like release tag keeps the archive inside private staging"
                        $manifest = [System.IO.File]::ReadAllText((Join-Path $downloadRoot ".blood-install-manifest.json")) | ConvertFrom-Json
                        Assert-True ($manifest.archive -eq $pathLikeName -and $manifest.sha256 -eq $pkg1Sha) "Path-like release tag retains the published checksum basename"
                    } else {
                        Assert-True ($failure -match 'SHA-256 mismatch' -and $failure.Contains($pkg1Sha) -and -not (Test-Path -LiteralPath $downloadRoot)) "Changing staged sums and archive without a pin still rejects the replacement"
                    }
                }
                Assert-True (@(Get-ChildItem -LiteralPath $swapTemp -Force).Count -eq 0) "Download temp junction is clean after $mode"
            }
        } finally {
            $env:TEMP = $savedTemp
            $env:TMP = $savedTmp
        }
    }

    # Regression (#2757): install.ps1 and uninstall.ps1 resolve relative paths against PowerShell's
    # current location (not [Environment]::CurrentDirectory) after Set-Location, including brackets.
    $relWork = Join-Path $WorkDir "rel-e2e [loc]"
    $relDist = Join-Path $relWork "dist [pkg]"
    $relSumsDir = Join-Path $relWork "sums [chk]"
    New-Item -ItemType Directory -Force -Path $relDist, $relSumsDir | Out-Null
    Copy-Item -LiteralPath $pkg1.ArchivePath -Destination (Join-Path $relDist $pkg1.ArchiveName)
    Copy-Item -LiteralPath $pkg1.ChecksumsPath -Destination (Join-Path $relSumsDir "custom.sha256")
    $relSavedE2e = Get-Location
    $relSavedProcCwd = [System.Environment]::CurrentDirectory
    try {
        Set-Location -LiteralPath $relWork
        $relExpectedRoot = Join-Path $relWork "root [1]"
        & $installScript -ArchivePath "dist [pkg]\$($pkg1.ArchiveName)" -ChecksumsPath "sums [chk]\custom.sha256" -InstallRoot "root [1]" -NoPathUpdate -SkipDoctor | Out-Null
        Assert-True (Test-Path -LiteralPath (Join-Path $relExpectedRoot "bin\blood.exe")) "install.ps1 installs into relative bracketed -InstallRoot after Set-Location"
        Assert-True (-not (Test-Path -LiteralPath (Join-Path $relSavedProcCwd "root [1]"))) "install.ps1 did not create relative -InstallRoot under process working directory"
        & $uninstallScript -InstallRoot "root [1]" -NoPathUpdate | Out-Null
        Assert-True (-not (Test-Path -LiteralPath $relExpectedRoot)) "uninstall.ps1 removes relative bracketed -InstallRoot after Set-Location"
        # Also test inferred sibling SHA256SUMS.txt with relative -ArchivePath
        Copy-Item -LiteralPath $pkg1.ChecksumsPath -Destination (Join-Path $relDist "SHA256SUMS.txt")
        $relExpectedRoot2 = Join-Path $relWork "root [2]"
        & $installScript -ArchivePath "dist [pkg]\$($pkg1.ArchiveName)" -InstallRoot "root [2]" -NoPathUpdate -SkipDoctor | Out-Null
        Assert-True (Test-Path -LiteralPath (Join-Path $relExpectedRoot2 "bin\blood.exe")) "install.ps1 resolves sibling SHA256SUMS.txt from relative -ArchivePath after Set-Location"
        & $uninstallScript -InstallRoot "root [2]" -NoPathUpdate | Out-Null
        Assert-True (-not (Test-Path -LiteralPath $relExpectedRoot2)) "uninstall.ps1 removes second relative bracketed -InstallRoot after Set-Location"
        Set-Location -LiteralPath "HKCU:\"
        $relHkcuThrew = $false
        try {
            & $installScript -ArchivePath "dist [pkg]\$($pkg1.ArchiveName)" -InstallRoot "root [hkcu]" -NoPathUpdate -SkipDoctor | Out-Null
        } catch {
            $relHkcuThrew = ($_.Exception.Message -match "Registry.*FileSystem")
        }
        Assert-True $relHkcuThrew "install.ps1 rejects relative paths when invoked from Registry provider location"
        $relUninstHkcuThrew = $false
        try {
            & $uninstallScript -InstallRoot "root [hkcu]" -NoPathUpdate | Out-Null
        } catch {
            $relUninstHkcuThrew = ($_.Exception.Message -match "Registry.*FileSystem")
        }
        Assert-True $relUninstHkcuThrew "uninstall.ps1 rejects relative paths when invoked from Registry provider location"
        # Explicit absolute -InstallRoot succeeds from HKCU:\ even when LOCALAPPDATA is relative
        $savedLocalAppData = $env:LOCALAPPDATA
        try {
            $env:LOCALAPPDATA = "relative-localappdata"
            $relAbsRoot = Join-Path $relWork "root [abs]"
            & $installScript -ArchivePath (Join-Path $relDist $pkg1.ArchiveName) -InstallRoot $relAbsRoot -NoPathUpdate -SkipDoctor | Out-Null
            Assert-True (Test-Path -LiteralPath (Join-Path $relAbsRoot ".blood-install-manifest.json")) "install.ps1 with explicit absolute -InstallRoot succeeds from HKCU:\ even when LOCALAPPDATA is relative"
            & $uninstallScript -InstallRoot $relAbsRoot -NoPathUpdate | Out-Null
            Assert-True (-not (Test-Path -LiteralPath $relAbsRoot)) "uninstall.ps1 with explicit absolute -InstallRoot succeeds from HKCU:\ even when LOCALAPPDATA is relative"
        } finally {
            $env:LOCALAPPDATA = $savedLocalAppData
        }
    } finally {
        Set-Location -LiteralPath $relSavedE2e.Path
        if (Test-Path -LiteralPath $relWork) {
            Remove-Item -LiteralPath $relWork -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    # Regression (#3102): -ArchivePath and -ArchiveUrl never record literal 'latest'; they
    # infer version from the archive name or staged 'blood.exe --version', else fail asking for -Version.
    $utf8NoBom3102 = New-Object System.Text.UTF8Encoding($false)
    $verlessDir = Join-Path $WorkDir "versionless-archives"
    New-Item -ItemType Directory -Force -Path $verlessDir | Out-Null
    foreach ($aliasName in @("blood.zip", "blood-latest-windows-$hostCanonArch.zip")) {
        $aliasSub = Join-Path $verlessDir ("case-" + $aliasName.Length)
        New-Item -ItemType Directory -Force -Path $aliasSub | Out-Null
        $aliasZip = Join-Path $aliasSub $aliasName
        $aliasSums = Join-Path $aliasSub "SHA256SUMS.txt"
        Copy-Item -LiteralPath $pkg1.ArchivePath -Destination $aliasZip
        $aliasSha = Get-BloodFileSha256 -Path $aliasZip
        [System.IO.File]::WriteAllText($aliasSums, "$aliasSha  $aliasName`n", $utf8NoBom3102)
        $aliasRoot = Join-Path $aliasSub "root"
        $aliasRun = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $aliasZip,
            "-ChecksumsPath", $aliasSums,
            "-InstallRoot", $aliasRoot,
            "-NoPathUpdate",
            "-SkipDoctor"
        )
        if ($aliasRun.ExitCode -ne 0) { Write-Host "ALIAS $aliasName STDOUT: $($aliasRun.Stdout)"; Write-Host "ALIAS $aliasName STDERR: $($aliasRun.Stderr)" }
        Assert-True ($aliasRun.ExitCode -eq 0) "install.ps1 succeeds for versionless archive '$aliasName'"
        $aliasManifest = [System.IO.File]::ReadAllText((Join-Path $aliasRoot ".blood-install-manifest.json")) | ConvertFrom-Json
        $wantSlot = "std-store-0.0.1-" + $aliasSha.Substring(0, 12)
        Assert-True ($aliasManifest.version -eq "0.0.1") "Manifest records 0.0.1 (not latest) for '$aliasName'"
        Assert-True ($aliasManifest.std_store_slot -eq $wantSlot) "Std-store slot uses 0.0.1 (not latest) for '$aliasName'"
        Assert-True ($aliasRun.Stdout -match 'Blood 0\.0\.1 installed to:') "Summary prints Blood 0.0.1 for '$aliasName'"
    }

    # Unparseable banner ('blood latest (mock)') on a versionless archive fails closed without mutating existing install
    $badBannerExe = Join-Path $verlessDir "blood-badbanner.exe"
    Compile-MockBloodExe -VersionBanner "blood latest (mock)" -SourcePath (Join-Path $verlessDir "badbanner.c") -OutExe $badBannerExe
    $badBannerZip = Join-Path $verlessDir "blood-badbanner.zip"
    $badBannerSums = Join-Path $verlessDir "SHA256SUMS.txt"
    Copy-Item -LiteralPath $pkg1.ArchivePath -Destination $badBannerZip
    $badZipArc = [System.IO.Compression.ZipFile]::Open($badBannerZip, [System.IO.Compression.ZipArchiveMode]::Update)
    try {
        foreach ($oldEntry in @($badZipArc.Entries | Where-Object { $_.FullName.Replace('\', '/') -ieq "bin/blood.exe" })) {
            $oldEntry.Delete()
        }
    } finally {
        $badZipArc.Dispose()
    }
    [void](Add-ExtraEntryToZipAndResign -ZipPath $badBannerZip -ChecksumsPath $badBannerSums -SourceFile $badBannerExe -EntryName "bin/blood.exe")
    $badBannerRoot = Join-Path $verlessDir "badbanner-root"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg1.ArchivePath, "-ChecksumsPath", $pkg1.ChecksumsPath, "-InstallRoot", $badBannerRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Base install before bad-banner test exits 0"
    $badBannerBefore = [System.IO.File]::ReadAllText((Join-Path $badBannerRoot ".blood-install-manifest.json"))
    $badBannerExeBefore = Get-BloodFileSha256 -Path (Join-Path $badBannerRoot "bin\blood.exe")
    $badBannerRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $badBannerZip,
        "-ChecksumsPath", $badBannerSums,
        "-InstallRoot", $badBannerRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($badBannerRun.ExitCode -ne 0) "Versionless archive with unparseable banner fails non-zero without -Version"
    Assert-True ((ConvertTo-NormalizedProcessOutput ($badBannerRun.Stdout + " " + $badBannerRun.Stderr)) -match 'Pass -Version') "Unparseable banner error asks caller to pass -Version"
    Assert-True ([System.IO.File]::ReadAllText((Join-Path $badBannerRoot ".blood-install-manifest.json")) -eq $badBannerBefore) "Failed version resolution left existing manifest untouched"
    Assert-True ((Get-BloodFileSha256 -Path (Join-Path $badBannerRoot "bin\blood.exe")) -eq $badBannerExeBefore) "Failed version resolution left existing bin\blood.exe untouched"

    # Cross-arch ARM64 versionless archive on x64 fails without -Version and succeeds with -Version
    if ($hostCanonArch -ne "aarch64") {
        $armVerlessDir = Join-Path $verlessDir "arm64-plain"
        New-Item -ItemType Directory -Force -Path $armVerlessDir | Out-Null
        $armPlainZip = Join-Path $armVerlessDir "blood-arm64.zip"
        $armPlainSums = Join-Path $armVerlessDir "SHA256SUMS.txt"
        Copy-Item -LiteralPath $pkgArmOnly.ArchivePath -Destination $armPlainZip
        $armPlainSha = Get-BloodFileSha256 -Path $armPlainZip
        [System.IO.File]::WriteAllText($armPlainSums, "$armPlainSha  blood-arm64.zip`n", $utf8NoBom3102)
        $armPlainRoot = Join-Path $armVerlessDir "root"
        $armPlainFail = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $armPlainZip,
            "-ChecksumsPath", $armPlainSums,
            "-InstallRoot", $armPlainRoot,
            "-NoPathUpdate",
            "-SkipDoctor"
        )
        Assert-True ($armPlainFail.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($armPlainFail.Stdout + " " + $armPlainFail.Stderr)) -match 'Pass -Version')) "Cross-arch versionless ARM64 archive fails asking for -Version"
        Assert-True (-not (Test-Path -LiteralPath (Join-Path $armPlainRoot ".blood-install-manifest.json")) -and -not (Test-Path -LiteralPath (Join-Path $armPlainRoot "bin\blood.exe")) -and @(Get-ChildItem -LiteralPath $armPlainRoot -Filter ".stage-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "Failed cross-arch versionless install wrote no manifest, binary, or staging dir"
        $armPlainOk = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $armPlainZip,
            "-ChecksumsPath", $armPlainSums,
            "-Version", "v0.0.2",
            "-InstallRoot", $armPlainRoot,
            "-NoPathUpdate",
            "-SkipDoctor"
        )
        if ($armPlainOk.ExitCode -ne 0) { Write-Host "ARM PLAIN OK STDOUT: $($armPlainOk.Stdout)"; Write-Host "ARM PLAIN OK STDERR: $($armPlainOk.Stderr)" }
        Assert-True ($armPlainOk.ExitCode -eq 0) "Cross-arch versionless ARM64 archive succeeds with explicit -Version"
        $armPlainM = [System.IO.File]::ReadAllText((Join-Path $armPlainRoot ".blood-install-manifest.json")) | ConvertFrom-Json
        Assert-True ($armPlainM.version -eq "0.0.2") "Cross-arch explicit -Version v0.0.2 records normalized 0.0.2"
    }

    # -ArchiveUrl without -Version (versionless and versioned URLs) via mocked Invoke-WebRequest
    & {
        $urlMock = @{ SumsUrl = "https://fixture.invalid/SHA256SUMS.txt"; Name = ""; Url = "" }
        function Invoke-WebRequest {
            param($Uri, $OutFile, $Headers, [switch]$UseBasicParsing)
            if ($Uri -eq $urlMock.SumsUrl) {
                [System.IO.File]::WriteAllText($OutFile, "$pkg1Sha  $($urlMock.Name)`n", (New-Object System.Text.UTF8Encoding($false)))
            } elseif ($Uri -eq $urlMock.Url) {
                [System.IO.File]::WriteAllBytes($OutFile, [System.IO.File]::ReadAllBytes($pkg1.ArchivePath))
            } else {
                throw "Unexpected mock URL: $Uri"
            }
        }
        foreach ($uCase in @("blood.zip", $pkg1.ArchiveName)) {
            $urlMock.Name = $uCase
            $urlMock.Url = "https://fixture.invalid/$uCase"
            $uRoot = Join-Path $verlessDir ("url-" + $uCase.Length)
            & $installScript -ArchiveUrl $urlMock.Url -ChecksumsUrl $urlMock.SumsUrl -InstallRoot $uRoot -NoPathUpdate -SkipDoctor | Out-Null
            $uM = [System.IO.File]::ReadAllText((Join-Path $uRoot ".blood-install-manifest.json")) | ConvertFrom-Json
            Assert-True ($uM.version -eq "0.0.1" -and $uM.std_store_slot -eq ("std-store-0.0.1-" + $pkg1Sha.Substring(0, 12))) "-ArchiveUrl '$uCase' without -Version records 0.0.1 and versioned std-store slot"
        }
    }

    # Mismatched -ExpectedSha256 fails closed BEFORE extraction and leaves InstallRoot absent
    $expectedMismatchSha = "0000000000000000000000000000000000000000000000000000000000000001"
    $expectedMismatchRoot = Join-Path $WorkDir "install-expected-sha-mismatch"
    $expectedMismatchRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $expectedMismatchRoot,
        "-ExpectedSha256", $expectedMismatchSha,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($expectedMismatchRun.ExitCode -ne 0) "Mismatched -ExpectedSha256 fails closed with non-zero exit ($($expectedMismatchRun.ExitCode))"
    Assert-True ((ConvertTo-NormalizedProcessOutput ($expectedMismatchRun.Stderr + $expectedMismatchRun.Stdout)) -match 'expected manifest digest') "Mismatched -ExpectedSha256 reports expected manifest digest"
    Assert-True (-not (Test-Path -LiteralPath $expectedMismatchRoot)) "Mismatched -ExpectedSha256 left InstallRoot absent"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $expectedMismatchRoot "bin\blood.exe"))) "Mismatched -ExpectedSha256 aborted BEFORE extraction"

    # Malformed -ExpectedSha256 is rejected BEFORE extraction and leaves InstallRoot absent
    $expectedBadFormatRoot = Join-Path $WorkDir "install-expected-sha-malformed"
    $expectedBadFormatRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $expectedBadFormatRoot,
        "-ExpectedSha256", "abc123",
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($expectedBadFormatRun.ExitCode -ne 0) "Malformed -ExpectedSha256 fails closed with non-zero exit ($($expectedBadFormatRun.ExitCode))"
    Assert-True ((ConvertTo-NormalizedProcessOutput ($expectedBadFormatRun.Stderr + $expectedBadFormatRun.Stdout)) -match 'Invalid -ExpectedSha256') "Malformed -ExpectedSha256 reports Invalid -ExpectedSha256"
    Assert-True (-not (Test-Path -LiteralPath $expectedBadFormatRoot)) "Malformed -ExpectedSha256 left InstallRoot absent"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $expectedBadFormatRoot "bin\blood.exe"))) "Malformed -ExpectedSha256 aborted BEFORE extraction"

    # Blank and whitespace-padded -ExpectedSha256 are rejected BEFORE extraction
    $expectedBlankRoot = Join-Path $WorkDir "install-expected-sha-blank"
    $expectedBlankRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $expectedBlankRoot,
        "-ExpectedSha256", "   ",
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($expectedBlankRun.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($expectedBlankRun.Stderr + $expectedBlankRun.Stdout)) -match 'Invalid -ExpectedSha256') -and -not (Test-Path -LiteralPath $expectedBlankRoot)) "Blank -ExpectedSha256 reports Invalid -ExpectedSha256 before extraction"

    $expectedPaddedRoot = Join-Path $WorkDir "install-expected-sha-padded"
    $expectedPaddedRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $expectedPaddedRoot,
        "-ExpectedSha256", " $pkg1Sha ",
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($expectedPaddedRun.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($expectedPaddedRun.Stderr + $expectedPaddedRun.Stdout)) -match 'Invalid -ExpectedSha256') -and -not (Test-Path -LiteralPath $expectedPaddedRoot)) "Padded -ExpectedSha256 reports Invalid -ExpectedSha256 before extraction"

    # -----------------------------------------------------------------------
    # 5. Clean v1 install in bracketed/spaced/Unicode root + NTFS rollback safety
    # -----------------------------------------------------------------------
    Write-Host "==> [5/7] Clean v1 install in bracketed/spaced/Unicode root & NTFS rollback safety"
    $installRoot = Join-Path $WorkDir ("install [live] " + [char]0x03BB)
    $v1Run = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($v1Run.ExitCode -ne 0) { Write-Host "V1 STDOUT: $($v1Run.Stdout)"; Write-Host "V1 STDERR: $($v1Run.Stderr)" }
    Assert-True ($v1Run.ExitCode -eq 0) "Clean v1 install into bracketed/spaced/Unicode root exits 0"
    $v1NormOut = ConvertTo-NormalizedProcessOutput $v1Run.Stdout
    $v1HasRefresh = ($v1NormOut -match '\$env:Path = ''[^'']*install \[live\] [^'']*\\bin;'' \+ \$env:Path')
    if (-not $v1HasRefresh) { Write-Host "V1 STDOUT: $($v1Run.Stdout)" }
    Assert-True $v1HasRefresh "Clean v1 install prints current-session PATH refresh command"
    $liveBlood = Join-Path $installRoot "bin\blood.exe"
    $liveLegacy = Join-Path $installRoot "bin\legacy.exe"
    $currentPtr = Join-Path $installRoot "share\blood\std-store.current"
    $v1SlotDir = Join-Path $installRoot "share\blood\$v1Slot"
    $v2SlotDir = Join-Path $installRoot "share\blood\$v2Slot"
    Assert-True ((& $liveBlood --version).Trim() -eq "blood 0.0.1 (mock-v1)") "Installed v1 blood.exe --version matches"
    Assert-True (Test-Path -LiteralPath (Join-Path $installRoot "README.md")) "Installed root contains README.md"
    Assert-True (Test-Path -LiteralPath (Join-Path $installRoot "UNICODE-LICENSE.txt")) "Installed root contains the Unicode notice"
    Assert-True (Test-Path -LiteralPath $liveLegacy) "Installed v1 includes orphan candidate bin\legacy.exe"
    Assert-True ([System.IO.File]::ReadAllText($currentPtr).Trim() -eq $v1Slot) "std-store.current points to v1 slot ($v1Slot)"
    Assert-True ([System.IO.File]::ReadAllText((Join-Path $v1SlotDir "sysroot.k2")) -eq "v1-marker") "v1 slot sysroot.k2 matches"
    $manifestFile = Join-Path $installRoot ".blood-install-manifest.json"
    Assert-True (Test-Path -LiteralPath $manifestFile) "Ownership manifest written"
    $manifestParsed = [System.IO.File]::ReadAllText($manifestFile) | ConvertFrom-Json
    Assert-True ($manifestParsed.path_updated -eq $true) "Ownership manifest records path_updated=true after adding to isolated test PATH"
    $regAfterV1 = Get-RegistryPathSnapshot -SubKey $testRegSubKey
    Assert-True ($regAfterV1.Kind -eq [Microsoft.Win32.RegistryValueKind]::ExpandString -and $regAfterV1.Value.Contains("%SystemRoot%\system32") -and $regAfterV1.Value.Contains((Join-Path $installRoot "bin"))) "Isolated test registry Path updated as REG_EXPAND_SZ preserving %SystemRoot%"
    Assert-True (@(Get-ChildItem -LiteralPath $installRoot -Filter ".stage-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "Zero leftover .stage-* directories"

    # Plant non-owned user files/dirs (including std-store-notes and .notes.old-draft\) BEFORE
    # upgrade, reinstall, and uninstall to prove neither install.ps1 nor uninstall.ps1 deletes them!
    $userFile = Join-Path $installRoot "user-custom-note.txt"
    [System.IO.File]::WriteAllText($userFile, "keep-me")
    $userCustomStore = Join-Path $installRoot "share\blood\std-store-user-custom"
    New-Item -ItemType Directory -Force -Path $userCustomStore | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $userCustomStore "keep.txt"), "do-not-delete")
    $userNotesStore = Join-Path $installRoot "share\blood\std-store-notes"
    New-Item -ItemType Directory -Force -Path $userNotesStore | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $userNotesStore "notes.txt"), "my-notes")
    $userOldDraftRoot = Join-Path $installRoot ".notes.old-draft"
    $userOldDraftBin = Join-Path $installRoot "bin\.notes.old-draft"
    $userOldDraftShare = Join-Path $installRoot "share\blood\.notes.old-draft"
    New-Item -ItemType Directory -Force -Path $userOldDraftRoot, $userOldDraftBin, $userOldDraftShare | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $userOldDraftRoot "draft.txt"), "keep-root-draft")
    [System.IO.File]::WriteAllText((Join-Path $userOldDraftBin "draft.txt"), "keep-bin-draft")
    [System.IO.File]::WriteAllText((Join-Path $userOldDraftShare "draft.txt"), "keep-share-draft")

    # Trigger a REAL NTFS fault during v2 root swap (holding LICENSE with FILE_SHARE_NONE)
    $exclReady = Join-Path $WorkDir "excl.ready"
    $exclStop = Join-Path $WorkDir "excl.stop"
    $licenseFile = Join-Path $installRoot "LICENSE"
    $exclPsi = New-Object System.Diagnostics.ProcessStartInfo
    $exclPsi.FileName = $bdevV1
    $exclPsi.Arguments = "--exclusive-lock `"$exclReady`" `"$exclStop`" `"$licenseFile`""
    $exclPsi.WorkingDirectory = $WorkDir
    $exclPsi.UseShellExecute = $false
    $exclPsi.CreateNoWindow = $true
    $exclProc = [System.Diagnostics.Process]::Start($exclPsi)
    for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $exclReady); $w++) { Start-Sleep -Milliseconds 25 }
    Assert-True (Test-Path -LiteralPath $exclReady) "Fault-injection helper holds exclusive NTFS lock on LICENSE"

    $rbRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    $expectedLockHint = "Close running processes locking install files and retry the upgrade."
    $expectedLockPattern = 'Installation failed and was rolled back cleanly: .*' + [regex]::Escape($expectedLockHint)
    $rbNormErr = ConvertTo-NormalizedProcessOutput ($rbRun.Stdout + " " + $rbRun.Stderr)
    if (($rbRun.ExitCode -ne 1) -or ($rbNormErr -cnotmatch $expectedLockPattern)) {
        Write-Host "RB STDOUT: $($rbRun.Stdout)"
        Write-Host "RB STDERR: $($rbRun.Stderr)"
    }
    Assert-True ($rbRun.ExitCode -eq 1) "Swap with exclusive lock on root file exits 1 ($($rbRun.ExitCode))"
    Assert-True ($rbNormErr -cmatch $expectedLockPattern) "Swap rollback on exclusive-locked root file prints locked-file hint"
    Assert-True ((& $liveBlood --version).Trim() -eq "blood 0.0.1 (mock-v1)") "Rollback restored bin\blood.exe cleanly back to v1"
    Assert-True ([System.IO.File]::ReadAllText($currentPtr).Trim() -eq $v1Slot) "Rollback restored std-store.current back to v1 slot"
    Assert-True (-not (Test-Path -LiteralPath $v2SlotDir)) "Rollback removed newly placed v2 slot directory"
    Assert-True (@(Get-ChildItem -LiteralPath $installRoot -Filter ".stage-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "Rollback cleaned up .stage-* directory"

    [System.IO.File]::WriteAllText($exclStop, "stop")
    [void]$exclProc.WaitForExit(5000)
    $exclProc.Dispose()
    $exclProc = $null

    # Trigger a FileShare.Read lock (no FILE_SHARE_DELETE) on LICENSE during v2 root swap
    $readLockStream = [System.IO.File]::Open($licenseFile, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $rbReadRun = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg2.ArchivePath,
            "-ChecksumsPath", $pkg2.ChecksumsPath,
            "-InstallRoot", $installRoot,
            "-NoPathUpdate",
            "-SkipDoctor"
        )
    } finally {
        $readLockStream.Dispose()
    }
    $rbReadNormErr = ConvertTo-NormalizedProcessOutput ($rbReadRun.Stdout + " " + $rbReadRun.Stderr)
    if (($rbReadRun.ExitCode -ne 1) -or ($rbReadNormErr -cnotmatch $expectedLockPattern)) {
        Write-Host "RB-READ STDOUT: $($rbReadRun.Stdout)"
        Write-Host "RB-READ STDERR: $($rbReadRun.Stderr)"
    }
    Assert-True ($rbReadRun.ExitCode -eq 1) "Swap with FileShare.Read lock on root file exits 1 ($($rbReadRun.ExitCode))"
    Assert-True ($rbReadNormErr -cmatch $expectedLockPattern) "Swap rollback on FileShare.Read-locked root file prints locked-file hint"
    Assert-True ((& $liveBlood --version).Trim() -eq "blood 0.0.1 (mock-v1)") "FileShare.Read rollback restored bin\blood.exe cleanly back to v1"
    Assert-True ([System.IO.File]::ReadAllText($currentPtr).Trim() -eq $v1Slot) "FileShare.Read rollback restored std-store.current back to v1 slot"
    Assert-True (-not (Test-Path -LiteralPath $v2SlotDir)) "FileShare.Read rollback removed newly placed v2 slot directory"
    Assert-True (@(Get-ChildItem -LiteralPath $installRoot -Filter ".stage-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "FileShare.Read rollback cleaned up .stage-* directory"

    # End-to-end intermediate junction refusal: an existing v1 install whose share\blood
    # (then bin) is an intermediate junction to an outside target must be rejected before
    # any installer or uninstaller mutation, leaving previous install and outside files untouched.
    $juncRoot = Join-Path $WorkDir "intermediate-junction-root"
    $juncV1Run = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $juncRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($juncV1Run.ExitCode -eq 0) "End-to-end junction fixture installed v1 cleanly"
    $juncLicense = Join-Path $juncRoot "LICENSE"
    $juncUninstall = Join-Path $juncRoot "uninstall.ps1"
    $juncManifest = Join-Path $juncRoot ".blood-install-manifest.json"
    $juncShareBlood = Join-Path $juncRoot "share\blood"
    $juncOutside = Join-Path $WorkDir "intermediate-junction-share-outside"
    [System.IO.Directory]::Move($juncShareBlood, $juncOutside)
    [System.IO.File]::WriteAllText((Join-Path $juncOutside "outside-keep.txt"), "keep-share-outside")
    $juncSlotFile = Get-ChildItem -LiteralPath $juncOutside -Recurse -File -Force | Where-Object { $_.Name -eq "sysroot.k2" } | Select-Object -First 1
    Assert-True ($null -ne $juncSlotFile) "End-to-end junction fixture captured outside K2 sysroot"
    $juncLicenseHash = Get-BloodFileSha256 -Path $juncLicense
    $juncManifestText = [System.IO.File]::ReadAllText($juncManifest)
    $juncUninstallHash = Get-BloodFileSha256 -Path $juncUninstall
    $juncOutsideCurrent = [System.IO.File]::ReadAllText((Join-Path $juncOutside "std-store.current"))
    $juncSlotHash = Get-BloodFileSha256 -Path $juncSlotFile.FullName
    & $env:ComSpec /c "mklink /J `"$juncShareBlood`" `"$juncOutside`"" | Out-Null
    Assert-True (Test-Path -LiteralPath $juncShareBlood) "Test setup created intermediate share\blood junction inside installed root"
    $juncInstallRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $juncRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($juncInstallRun.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($juncInstallRun.Stdout + $juncInstallRun.Stderr)) -match 'reparse point')) "install.ps1 refuses upgrade through intermediate share\blood junction before mutation"
    $juncUninstallRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $juncUninstall,
        "-InstallRoot", $juncRoot,
        "-NoPathUpdate"
    )
    Assert-True ($juncUninstallRun.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($juncUninstallRun.Stdout + $juncUninstallRun.Stderr)) -match 'reparse point')) "uninstall.ps1 refuses cleanup through intermediate share\blood junction before mutation"
    Assert-True ((Get-BloodFileSha256 -Path $juncLicense) -eq $juncLicenseHash -and (Get-BloodFileSha256 -Path $juncUninstall) -eq $juncUninstallHash -and ([System.IO.File]::ReadAllText($juncManifest) -eq $juncManifestText)) "share\blood junction refusal left previous root install files and manifest untouched"
    Assert-True ((Get-BloodFileSha256 -Path $juncSlotFile.FullName) -eq $juncSlotHash -and ([System.IO.File]::ReadAllText((Join-Path $juncOutside "std-store.current")) -eq $juncOutsideCurrent) -and (Test-Path -LiteralPath (Join-Path $juncOutside "outside-keep.txt"))) "share\blood junction refusal left outside junction target files untouched"
    Assert-True (@(Get-ChildItem -LiteralPath $juncRoot -Filter ".stage-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "share\blood junction refusal created no stage directory"
    [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $juncShareBlood), $false)
    [System.IO.Directory]::Move($juncOutside, $juncShareBlood)

    $juncBin = Join-Path $juncRoot "bin"
    $juncBinOutside = Join-Path $WorkDir "intermediate-junction-bin-outside"
    [System.IO.Directory]::Move($juncBin, $juncBinOutside)
    [System.IO.File]::WriteAllText((Join-Path $juncBinOutside "bin-keep.txt"), "keep-bin-outside")
    $juncBinBloodHash = Get-BloodFileSha256 -Path (Join-Path $juncBinOutside "blood.exe")
    $juncBinBdevHash = Get-BloodFileSha256 -Path (Join-Path $juncBinOutside "bdev.exe")
    $juncLicenseHash = Get-BloodFileSha256 -Path $juncLicense
    $juncManifestText = [System.IO.File]::ReadAllText($juncManifest)
    $juncUninstallHash = Get-BloodFileSha256 -Path $juncUninstall
    & $env:ComSpec /c "mklink /J `"$juncBin`" `"$juncBinOutside`"" | Out-Null
    Assert-True (Test-Path -LiteralPath $juncBin) "Test setup created intermediate bin junction inside installed root"
    $juncBinInstallRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $juncRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($juncBinInstallRun.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($juncBinInstallRun.Stdout + $juncBinInstallRun.Stderr)) -match 'reparse point')) "install.ps1 refuses upgrade through intermediate bin junction before mutation"
    $juncBinUninstallRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $juncUninstall,
        "-InstallRoot", $juncRoot,
        "-NoPathUpdate"
    )
    Assert-True ($juncBinUninstallRun.ExitCode -ne 0 -and ((ConvertTo-NormalizedProcessOutput ($juncBinUninstallRun.Stdout + $juncBinUninstallRun.Stderr)) -match 'reparse point')) "uninstall.ps1 refuses cleanup through intermediate bin junction before mutation"
    Assert-True ((Get-BloodFileSha256 -Path (Join-Path $juncBinOutside "blood.exe")) -eq $juncBinBloodHash -and (Get-BloodFileSha256 -Path (Join-Path $juncBinOutside "bdev.exe")) -eq $juncBinBdevHash -and (Test-Path -LiteralPath (Join-Path $juncBinOutside "bin-keep.txt"))) "bin junction refusal left outside junction target files untouched"
    Assert-True ((Get-BloodFileSha256 -Path $juncLicense) -eq $juncLicenseHash -and (Get-BloodFileSha256 -Path $juncUninstall) -eq $juncUninstallHash -and ([System.IO.File]::ReadAllText($juncManifest) -eq $juncManifestText)) "bin junction refusal left previous root install files and manifest untouched"
    Assert-True (@(Get-ChildItem -LiteralPath $juncRoot -Filter ".stage-*" -Force -ErrorAction SilentlyContinue).Count -eq 0) "bin junction refusal created no stage directory"
    [System.IO.Directory]::Delete((ConvertTo-BloodExtendedPath -Path $juncBin), $false)
    [System.IO.Directory]::Move($juncBinOutside, $juncBin)
    Remove-BloodPathForce -Root $WorkDir -Path $juncRoot

    # -----------------------------------------------------------------------
    # 6. Zero-downtime live upgrade (v1 -> v2) + reinstall (v2 -> v2) while
    #    v1 blood.exe is RUNNING and memory-mapping BOTH v1 slot & legacy std-store!
    # -----------------------------------------------------------------------
    Write-Host "==> [6/7] Zero-downtime live upgrade & reinstall under active mapped std-store locks"

    $legacyStoreDir = Join-Path $installRoot "share\blood\std-store"
    New-Item -ItemType Directory -Force -Path (Join-Path $legacyStoreDir $k2Rel) | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $legacyStoreDir "sysroot.k2"), "legacy-marker")
    $legacyPack = Join-Path $legacyStoreDir "$k2Rel\test.pack"
    [System.IO.File]::WriteAllText($legacyPack, ("legacy-pack-payload-" * 256))
    $v1Pack = Join-Path $v1SlotDir "$k2Rel\test.pack"

    $lockReady = Join-Path $WorkDir "lock.ready"
    $lockStop = Join-Path $WorkDir "lock.stop"
    $lockPsi = New-Object System.Diagnostics.ProcessStartInfo
    $lockPsi.FileName = $liveBlood
    $lockPsi.Arguments = "--hold-lock `"$lockReady`" `"$lockStop`" `"$v1Pack`" `"$legacyPack`""
    $lockPsi.WorkingDirectory = $WorkDir
    $lockPsi.UseShellExecute = $false
    $lockPsi.CreateNoWindow = $true
    $lockProc = [System.Diagnostics.Process]::Start($lockPsi)
    for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $lockReady); $w++) { Start-Sleep -Milliseconds 25 }
    Assert-True ((Test-Path -LiteralPath $lockReady) -and (-not $lockProc.HasExited)) "v1 bin\blood.exe is running & memory-mapping BOTH std-store-<v1> and legacy std-store (PID $($lockProc.Id))"

    $upRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($upRun.ExitCode -ne 0) { Write-Host "UPGRADE STDOUT: $($upRun.Stdout)"; Write-Host "UPGRADE STDERR: $($upRun.Stderr)" }
    Assert-True ($upRun.ExitCode -eq 0) "Zero-downtime v1 -> v2 upgrade exits 0 while v1 exe + both std-store packs are mapped"
    Assert-True (-not $lockProc.HasExited) "Running v1 blood.exe stayed alive with mapped packs during upgrade"
    Assert-True ((& $liveBlood --version).Trim() -eq "blood 0.0.2 (mock-v2)") "Live bin\blood.exe immediately serves v2"
    Assert-True ([System.IO.File]::ReadAllText($currentPtr).Trim() -eq $v2Slot) "std-store.current atomically switched to v2 slot ($v2Slot)"
    Assert-True ([System.IO.File]::ReadAllText((Join-Path $v2SlotDir "sysroot.k2")) -eq "v2-marker") "v2 slot sysroot.k2 serves v2-marker"
    $v2ProofInstalled = Join-Path $v2SlotDir $v2ProofRel
    Assert-True ([System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "intern.pack")).Ticks -eq $oddInternTicks -and [System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "std.front")).Ticks -eq $oddFrontTicks -and [System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "behavior-1")).Ticks -eq $oddBehaviorTicks) "Installed K2 proof files preserve exact odd/subsecond UTC mtimes"
    Assert-True ([System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2SlotDir "sysroot.k2")).Ticks -ne $sysrootTicks) "Non-proof sysroot.k2 does not carry incidental build mtime"
    Assert-True (-not (Test-Path -LiteralPath $liveLegacy)) "Orphan bin\legacy.exe from v1 manifest was retired on upgrade"
    $manifestV2 = [System.IO.File]::ReadAllText($manifestFile) | ConvertFrom-Json
    Assert-True ($manifestV2.path_updated -eq $true) "path_updated=true survived v1 -> v2 upgrade"
    $tombstones = @(Get-ChildItem -LiteralPath (Join-Path $installRoot "bin") -Filter ".blood.old-*.exe" -Force)
    Assert-True ($tombstones.Count -ge 1) "Locked v1 binary moved aside to tombstone ($($tombstones[0].Name))"

    # Same-archive v2 -> v2 reinstall while v2's own pack is ALSO memory-mapped -> proves in-place slot reuse!
    $v2Pack = Join-Path $v2SlotDir "$k2Rel\test.pack"
    $v2MapReady = Join-Path $WorkDir "v2map.ready"
    $v2MapStop = Join-Path $WorkDir "v2map.stop"
    $v2MapPsi = New-Object System.Diagnostics.ProcessStartInfo
    $v2MapPsi.FileName = $bdevV1
    $v2MapPsi.Arguments = "--hold-lock `"$v2MapReady`" `"$v2MapStop`" `"$v2Pack`""
    $v2MapPsi.WorkingDirectory = $WorkDir
    $v2MapPsi.UseShellExecute = $false
    $v2MapPsi.CreateNoWindow = $true
    $v2MapProc = [System.Diagnostics.Process]::Start($v2MapPsi)
    for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $v2MapReady); $w++) { Start-Sleep -Milliseconds 25 }
    Assert-True ((Test-Path -LiteralPath $v2MapReady) -and (-not $v2MapProc.HasExited)) "v2 slot pack is memory-mapped before same-archive reinstall"
    $v2PackTimeBeforeReuse = [System.IO.File]::GetLastWriteTimeUtc($v2Pack).Ticks
    $v2PackHashBeforeReuse = Get-BloodFileSha256 -Path $v2Pack
    $v2SlotCreationBeforeReuse = (Get-Item -LiteralPath $v2SlotDir -Force).CreationTimeUtc.Ticks

    $reinstallRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($reinstallRun.ExitCode -ne 0) { Write-Host "REINSTALL STDOUT: $($reinstallRun.Stdout)"; Write-Host "REINSTALL STDERR: $($reinstallRun.Stderr)" }
    Assert-True ($reinstallRun.ExitCode -eq 0) "Same-archive v2 -> v2 reinstall exits 0 via in-place slot reuse even while v2 pack is mapped"
    Assert-True ([System.IO.File]::GetLastWriteTimeUtc($v2Pack).Ticks -eq $v2PackTimeBeforeReuse -and [System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "std.front")).Ticks -eq $oddFrontTicks) "Valid K2 slot reused in place under lock preserves exact proof times"
    Assert-True ((Get-BloodFileSha256 -Path $v2Pack) -eq $v2PackHashBeforeReuse -and (Get-Item -LiteralPath $v2SlotDir -Force).CreationTimeUtc.Ticks -eq $v2SlotCreationBeforeReuse) "Intact K2 slot reuse leaves live slot identity and pack bytes unchanged"
    Assert-True ([System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "behavior-1")).Ticks -eq $oddBehaviorTicks -and [System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "intern.pack")).Ticks -eq $oddInternTicks) "Intact K2 slot reuse preserves deep behavior-1 and intern proof ticks"
    $manifestV2Again = [System.IO.File]::ReadAllText($manifestFile) | ConvertFrom-Json
    Assert-True ($manifestV2Again.path_updated -eq $true) "path_updated=true survived same-archive v2 -> v2 reinstall"

    # Let v1 exit (releasing v1 exe + v1 pack + legacy pack), then re-run v2 install -> verify reaping!
    [System.IO.File]::WriteAllText($lockStop, "stop")
    [void]$lockProc.WaitForExit(5000)
    $lockProc.Dispose()
    $lockProc = $null

    $reapRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    Assert-True ($reapRun.ExitCode -eq 0) "Post-unlock reinstall exits 0"
    $tombstonesAfter = @(Get-ChildItem -LiteralPath (Join-Path $installRoot "bin") -Filter ".blood.old-*.exe" -Force -ErrorAction SilentlyContinue)
    Assert-True ($tombstonesAfter.Count -eq 0) "Unlocked bin\ tombstone reaped automatically"
    Assert-True (-not (Test-Path -LiteralPath $v1SlotDir)) "Stale std-store-<v1> directory reaped automatically after unlock"
    Assert-True (-not (Test-Path -LiteralPath $legacyStoreDir)) "Inactive legacy share\blood\std-store reaped automatically after unlock"
    Assert-True (Test-Path -LiteralPath (Join-Path $userCustomStore "keep.txt")) "install.ps1 preserved unowned share\blood\std-store-user-custom across upgrade/reinstall"
    Assert-True (Test-Path -LiteralPath (Join-Path $userNotesStore "notes.txt")) "install.ps1 preserved unowned share\blood\std-store-notes across upgrade/reinstall"
    Assert-True (Test-Path -LiteralPath (Join-Path $userOldDraftRoot "draft.txt")) "install.ps1 preserved unowned .notes.old-draft\ in root"
    Assert-True (Test-Path -LiteralPath (Join-Path $userOldDraftBin "draft.txt")) "install.ps1 preserved unowned bin\.notes.old-draft\"
    Assert-True (Test-Path -LiteralPath (Join-Path $userOldDraftShare "draft.txt")) "install.ps1 preserved unowned share\blood\.notes.old-draft\"

    # P1 regression test: damaged std-store slot (missing/zeroed k2-std\<key>\std.pack while sysroot.k2
    # still matches) MUST NOT be reused on reinstall; install.ps1 must restore the pack segment!
    [System.IO.File]::WriteAllText($v2MapStop, "stop")
    [void]$v2MapProc.WaitForExit(5000)
    $v2MapProc.Dispose()
    $v2MapProc = $null

    [System.IO.File]::SetLastWriteTimeUtc((Join-Path $v2ProofInstalled "intern.pack"), $oddInternTime.AddTicks(1))
    $staleRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    Assert-True ($staleRun.ExitCode -eq 0 -and [System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "intern.pack")).Ticks -eq $oddInternTicks) "Stale proof mtime reinstall replaces slot and restores exact UTC ticks"

    # Equal-length byte corruption in sealed std.pack MUST NOT be reused; reinstall replaces and restores it.
    $v2SegPack = Join-Path $v2SlotDir "$k2Rel\std.pack"
    $v2PackOriginalBytes = [System.IO.File]::ReadAllBytes($v2SegPack)
    $v2PackOriginalHash = Get-BloodFileSha256 -Path $v2SegPack
    $v2PackCorruptBytes = [byte[]]$v2PackOriginalBytes.Clone()
    $v2PackCorruptBytes[0] = [byte]($v2PackCorruptBytes[0] -bxor 0xFF)
    [System.IO.File]::WriteAllBytes($v2SegPack, $v2PackCorruptBytes)
    Assert-True ((Get-Item -LiteralPath $v2SegPack).Length -eq $v2PackOriginalBytes.Length -and (Get-BloodFileSha256 -Path $v2SegPack) -ne $v2PackOriginalHash) "Simulated equal-length std.pack byte corruption alters content only"
    $equalLenRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($equalLenRun.ExitCode -ne 0) { Write-Host "EQUAL-LENGTH STDOUT: $($equalLenRun.Stdout)"; Write-Host "EQUAL-LENGTH STDERR: $($equalLenRun.Stderr)" }
    Assert-True ($equalLenRun.ExitCode -eq 0) "Reinstall over equal-length std.pack byte corruption exits 0"
    Assert-True ((Get-BloodFileSha256 -Path $v2SegPack) -eq $v2PackOriginalHash -and [System.IO.File]::ReadAllBytes($v2SegPack).Length -eq $v2PackOriginalBytes.Length) "Reinstall restored equal-length corrupted k2-std\<key>\std.pack"
    Assert-True ([System.IO.File]::GetLastWriteTimeUtc((Join-Path $v2ProofInstalled "behavior-1")).Ticks -eq $oddBehaviorTicks) "Corrupted-slot replacement restored exact proof ticks"

    # Missing deep behavior-1 proof MUST NOT be reused; reinstall replaces the slot and restores it.
    $v2InstalledBehavior = Join-Path $v2ProofInstalled "behavior-1"
    $v2BehaviorOriginalBytes = [System.IO.File]::ReadAllBytes($v2InstalledBehavior)
    Remove-Item -LiteralPath $v2InstalledBehavior -Force
    Assert-True (-not (Test-Path -LiteralPath $v2InstalledBehavior)) "Simulated missing deep behavior-1 proof in installed v2 std-store"
    $missingProofRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($missingProofRun.ExitCode -ne 0) { Write-Host "MISSING-PROOF STDOUT: $($missingProofRun.Stdout)"; Write-Host "MISSING-PROOF STDERR: $($missingProofRun.Stderr)" }
    Assert-True ($missingProofRun.ExitCode -eq 0) "Reinstall over missing deep behavior-1 proof exits 0"
    Assert-True ((Test-Path -LiteralPath $v2InstalledBehavior) -and ([System.IO.File]::ReadAllBytes($v2InstalledBehavior).Length -eq $v2BehaviorOriginalBytes.Length) -and ([System.IO.File]::GetLastWriteTimeUtc($v2InstalledBehavior).Ticks -eq $oddBehaviorTicks)) "Reinstall restored missing deep behavior-1 proof with exact content and mtime"

    Remove-Item -LiteralPath $v2SegPack -Force
    Assert-True (-not (Test-Path -LiteralPath $v2SegPack)) "Simulated damaged v2 std-store by deleting k2-std\<key>\std.pack (sysroot.k2 intact)"
    $repairRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($repairRun.ExitCode -ne 0) { Write-Host "REPAIR STDOUT: $($repairRun.Stdout)"; Write-Host "REPAIR STDERR: $($repairRun.Stderr)" }
    Assert-True ($repairRun.ExitCode -eq 0) "Reinstall over damaged std-store (missing pack) exits 0"
    Assert-True ((Test-Path -LiteralPath $v2SegPack) -and ([System.IO.File]::ReadAllText($v2SegPack) -eq "seg-v2")) "Reinstall restored missing k2-std\<key>\std.pack instead of reusing broken slot"

    # Also verify a zero-byte truncated pack segment is rejected and repaired on reinstall
    [System.IO.File]::WriteAllBytes($v2SegPack, [byte[]]@())
    $repairTruncRun = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $installRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    Assert-True ($repairTruncRun.ExitCode -eq 0 -and ([System.IO.File]::ReadAllText($v2SegPack) -eq "seg-v2")) "Reinstall restored 0-byte truncated k2-std\<key>\std.pack"

    # Re-map v2 pack before testing locked uninstall in step 7
    Remove-Item -LiteralPath $v2MapReady, $v2MapStop -Force -ErrorAction SilentlyContinue
    $v2MapProc = [System.Diagnostics.Process]::Start($v2MapPsi)
    for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $v2MapReady); $w++) { Start-Sleep -Milliseconds 25 }
    Assert-True ((Test-Path -LiteralPath $v2MapReady) -and (-not $v2MapProc.HasExited)) "v2 slot pack re-mapped for locked uninstall check"

    # -----------------------------------------------------------------------
    # 7. Mapped-store-resilient uninstall + retry + non-owned preservation + portable refusal + PATH gating
    # -----------------------------------------------------------------------
    Write-Host "==> [7/7] Locked uninstall manifest preservation + retry, non-owned preservation, portable refusal & PATH gating"

    # v2MapProc is STILL mapping share\blood\$v2Slot\k2-std\<key>\test.pack!
    Assert-True (-not $v2MapProc.HasExited) "v2 std-store pack is actively memory-mapped during uninstall"
    $unRun = Invoke-PwshSubprocess -Arguments @(
        "-File", (Join-Path $installRoot "uninstall.ps1"),
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($unRun.ExitCode -ne 0) { Write-Host "UNINSTALL STDOUT: $($unRun.Stdout)"; Write-Host "UNINSTALL STDERR: $($unRun.Stderr)" }
    $unAllOut = $unRun.Stdout + $unRun.Stderr
    Assert-True ($unRun.ExitCode -eq 0) "uninstall.ps1 with a memory-mapped std-store exits 0"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $installRoot "bin\blood.exe"))) "uninstall.ps1 removed bin\blood.exe"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $installRoot "bin\bdev.exe"))) "uninstall.ps1 removed bin\bdev.exe"
    Assert-True (-not (Test-Path -LiteralPath $currentPtr)) "uninstall.ps1 removed share\blood\std-store.current"
    Assert-True (Test-Path -LiteralPath (Join-Path $v2SlotDir "sysroot.k2")) "uninstall.ps1 preserved sibling sysroot.k2 inside locked v2Slot (all-or-nothing rename)"
    Assert-True (Test-Path -LiteralPath $manifestFile) "uninstall.ps1 KEPT .blood-install-manifest.json while DeferredCount > 0"
    Assert-True (Test-Path -LiteralPath (Join-Path $installRoot "uninstall.ps1")) "uninstall.ps1 KEPT itself while DeferredCount > 0 so retry works"
    Assert-True ($unAllOut -match 'locked item\(s\) deferred' -and $unAllOut -notmatch 'preserved non-owned user files') "uninstall.ps1 reports deferred state accurately (no misleading 'preserved non-owned user files' text)"
    Assert-True (Test-Path -LiteralPath $userFile) "uninstall.ps1 preserved non-owned user file (user-custom-note.txt)"
    Assert-True (Test-Path -LiteralPath (Join-Path $userCustomStore "keep.txt")) "uninstall.ps1 preserved non-owned share\blood\std-store-user-custom"

    $regAfterUn = Get-RegistryPathSnapshot -SubKey $testRegSubKey
    Assert-True ($regAfterUn.Kind -eq [Microsoft.Win32.RegistryValueKind]::ExpandString -and $regAfterUn.Value -eq "%SystemRoot%\system32;%USERPROFILE%\bin") "uninstall.ps1 cleaned Blood bin from isolated test PATH while preserving REG_EXPAND_SZ %VAR% tokens"

    # Release v2MapProc and retry uninstall.ps1 -> finishes cleanly, deletes v2Slot + manifest + uninstall.ps1!
    [System.IO.File]::WriteAllText($v2MapStop, "stop")
    [void]$v2MapProc.WaitForExit(5000)
    $v2MapProc.Dispose()
    $v2MapProc = $null

    $unRetry = Invoke-PwshSubprocess -Arguments @(
        "-File", (Join-Path $installRoot "uninstall.ps1"),
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($unRetry.ExitCode -ne 0) { Write-Host "UNINSTALL RETRY STDOUT: $($unRetry.Stdout)"; Write-Host "UNINSTALL RETRY STDERR: $($unRetry.Stderr)" }
    Assert-True ($unRetry.ExitCode -eq 0) "Retry uninstall.ps1 after unlock exits 0"
    Assert-True (-not (Test-Path -LiteralPath $v2SlotDir)) "Retry uninstall.ps1 removed previously locked v2Slot"
    Assert-True (-not (Test-Path -LiteralPath $manifestFile)) "Retry uninstall.ps1 removed .blood-install-manifest.json once DeferredCount == 0"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $installRoot "uninstall.ps1"))) "Retry uninstall.ps1 removed itself once DeferredCount == 0"
    Assert-True (Test-Path -LiteralPath $userFile) "Retry uninstall.ps1 still preserved user-custom-note.txt"
    Assert-True (Test-Path -LiteralPath (Join-Path $userCustomStore "keep.txt")) "Retry uninstall.ps1 still preserved non-owned share\blood\std-store-user-custom"
    Assert-True (Test-Path -LiteralPath (Join-Path $userNotesStore "notes.txt")) "Retry uninstall.ps1 still preserved non-owned share\blood\std-store-notes"
    Assert-True (Test-Path -LiteralPath (Join-Path $userOldDraftRoot "draft.txt")) "Retry uninstall.ps1 still preserved non-owned .notes.old-draft\ in root"
    Assert-True (Test-Path -LiteralPath (Join-Path $userOldDraftBin "draft.txt")) "Retry uninstall.ps1 still preserved non-owned bin\.notes.old-draft\"
    Assert-True (Test-Path -LiteralPath (Join-Path $userOldDraftShare "draft.txt")) "Retry uninstall.ps1 still preserved non-owned share\blood\.notes.old-draft\"

    # Locked tombstone regression: manifest owned_tombstones and scanned .*.old-* entries must
    # defer when locked, warn, avoid double-counting overlap, and preserve manifest + uninstall.ps1.
    $tombManifestRoot = Join-Path $WorkDir "uninstall-locked-manifest-tombstone"
    $tmBin = Join-Path $tombManifestRoot "bin"
    New-Item -ItemType Directory -Force -Path $tmBin | Out-Null
    $tmExe = Join-Path $tmBin "blood.exe"
    $tmLegacy = Join-Path $tmBin ".legacy.tombstone"
    $tmOverlap = Join-Path $tmBin ".blood.old-20261212T010203456Z.exe"
    $tmManifest = Join-Path $tombManifestRoot ".blood-install-manifest.json"
    $tmUninstall = Join-Path $tombManifestRoot "uninstall.ps1"
    [System.IO.File]::WriteAllText($tmExe, "exe")
    [System.IO.File]::WriteAllText($tmLegacy, "legacy-tombstone")
    [System.IO.File]::WriteAllText($tmOverlap, "overlap-tombstone")
    Copy-Item -LiteralPath $uninstallScript -Destination $tmUninstall
    $tmManifestObj = [ordered]@{
        schema_version = 1
        product = "blood"
        version = "0.0.1"
        path_updated = $false
        owned_files = @("bin\blood.exe", "uninstall.ps1")
        owned_dirs = @()
        owned_tombstones = @("bin\.legacy.tombstone", "bin\.blood.old-20261212T010203456Z.exe")
    }
    [System.IO.File]::WriteAllText($tmManifest, ($tmManifestObj | ConvertTo-Json -Depth 4))
    $tmLock1 = [System.IO.File]::Open($tmLegacy, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    $tmLock2 = $null
    try {
        $tmLock2 = [System.IO.File]::Open($tmOverlap, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
        $tmRun = Invoke-PwshSubprocess -Arguments @(
            "-File", $tmUninstall,
            "-NoPathUpdate"
        )
        if ($tmRun.ExitCode -ne 0) { Write-Host "LOCKED-MANIFEST-TOMB STDOUT: $($tmRun.Stdout)"; Write-Host "LOCKED-MANIFEST-TOMB STDERR: $($tmRun.Stderr)" }
        $tmNormOut = ConvertTo-NormalizedProcessOutput ($tmRun.Stdout + $tmRun.Stderr)
        Assert-True ($tmRun.ExitCode -eq 0) "uninstall.ps1 with locked manifest tombstones exits 0"
        Assert-True (-not (Test-Path -LiteralPath $tmExe)) "uninstall.ps1 removed unlocked bin\blood.exe while tombstones remained locked"
        Assert-True ((Test-Path -LiteralPath $tmLegacy) -and (Test-Path -LiteralPath $tmOverlap)) "Locked manifest tombstones remained on disk until unlocked"
        Assert-True ((Test-Path -LiteralPath $tmManifest) -and (Test-Path -LiteralPath $tmUninstall)) "uninstall.ps1 preserved manifest and itself while manifest tombstones were locked"
        Assert-True ($tmNormOut -match '2 locked item\(s\) deferred' -and $tmNormOut -match 'Could not remove') "uninstall.ps1 warned and counted overlapping locked manifest tombstone once"
    } finally {
        if ($null -ne $tmLock2) { $tmLock2.Dispose() }
        $tmLock1.Dispose()
    }
    $tmRetry = Invoke-PwshSubprocess -Arguments @(
        "-File", $tmUninstall,
        "-NoPathUpdate"
    )
    if ($tmRetry.ExitCode -ne 0) { Write-Host "LOCKED-MANIFEST-TOMB RETRY STDOUT: $($tmRetry.Stdout)"; Write-Host "LOCKED-MANIFEST-TOMB RETRY STDERR: $($tmRetry.Stderr)" }
    Assert-True ($tmRetry.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $tombManifestRoot)) "Retry uninstall.ps1 removed unlocked manifest tombstones, manifest, uninstall.ps1, and root"

    $tombScanRoot = Join-Path $WorkDir "uninstall-locked-scanned-tombstone"
    $tsBin = Join-Path $tombScanRoot "bin"
    New-Item -ItemType Directory -Force -Path $tsBin | Out-Null
    $tsExe = Join-Path $tsBin "blood.exe"
    $tsTomb = Join-Path $tsBin ".blood.old-20261212T010203456Z.exe"
    $tsManifest = Join-Path $tombScanRoot ".blood-install-manifest.json"
    $tsUninstall = Join-Path $tombScanRoot "uninstall.ps1"
    [System.IO.File]::WriteAllText($tsExe, "exe")
    [System.IO.File]::WriteAllText($tsTomb, "scanned-tombstone")
    Copy-Item -LiteralPath $uninstallScript -Destination $tsUninstall
    $tsManifestObj = [ordered]@{
        schema_version = 1
        product = "blood"
        version = "0.0.1"
        path_updated = $false
        owned_files = @("bin\blood.exe", "uninstall.ps1")
        owned_dirs = @()
        owned_tombstones = @()
    }
    [System.IO.File]::WriteAllText($tsManifest, ($tsManifestObj | ConvertTo-Json -Depth 4))
    $tsLock = [System.IO.File]::Open($tsTomb, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    try {
        $tsRun = Invoke-PwshSubprocess -Arguments @(
            "-File", $tsUninstall,
            "-NoPathUpdate"
        )
        if ($tsRun.ExitCode -ne 0) { Write-Host "LOCKED-SCANNED-TOMB STDOUT: $($tsRun.Stdout)"; Write-Host "LOCKED-SCANNED-TOMB STDERR: $($tsRun.Stderr)" }
        $tsNormOut = ConvertTo-NormalizedProcessOutput ($tsRun.Stdout + $tsRun.Stderr)
        Assert-True ($tsRun.ExitCode -eq 0) "uninstall.ps1 with locked scanned tombstone exits 0"
        Assert-True (-not (Test-Path -LiteralPath $tsExe)) "uninstall.ps1 removed unlocked bin\blood.exe while scanned tombstone remained locked"
        Assert-True ((Test-Path -LiteralPath $tsTomb) -and (Test-Path -LiteralPath $tsManifest) -and (Test-Path -LiteralPath $tsUninstall)) "uninstall.ps1 preserved scanned tombstone, manifest, and itself while locked"
        Assert-True ($tsNormOut -match '1 locked item\(s\) deferred' -and $tsNormOut -match 'Could not remove') "uninstall.ps1 warned and deferred locked scanned tombstone"
    } finally {
        $tsLock.Dispose()
    }
    $tsRetry = Invoke-PwshSubprocess -Arguments @(
        "-File", $tsUninstall,
        "-NoPathUpdate"
    )
    if ($tsRetry.ExitCode -ne 0) { Write-Host "LOCKED-SCANNED-TOMB RETRY STDOUT: $($tsRetry.Stdout)"; Write-Host "LOCKED-SCANNED-TOMB RETRY STDERR: $($tsRetry.Stderr)" }
    Assert-True ($tsRetry.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $tombScanRoot)) "Retry uninstall.ps1 removed unlocked scanned tombstone, manifest, uninstall.ps1, and root"

    # Portable-zip non-fallthrough test: unpacked zip has bin\blood.exe + uninstall.ps1, NO manifest -> MUST refuse!
    $portableDir = Join-Path $WorkDir "portable-zip"
    Expand-BloodVerifiedArchive -ZipPath $pkg2.ArchivePath -StageDir $portableDir
    $portRun = Invoke-PwshSubprocess -Arguments @(
        "-File", (Join-Path $portableDir "uninstall.ps1"),
        "-NoPathUpdate"
    )
    Assert-True ($portRun.ExitCode -ne 0 -and (ConvertTo-NormalizedProcessOutput ($portRun.Stdout + $portRun.Stderr)) -match 'portable archive') "uninstall.ps1 refuses portable-zip non-fallthrough instead of targeting LOCALAPPDATA"
    Assert-True (Test-Path -LiteralPath (Join-Path $portableDir "bin\blood.exe")) "Portable-zip refusal left portable bin\blood.exe untouched"

    # Prove path_updated=false gating: pre-existing PATH entry is NOT removed on uninstall
    $miniRoot = Join-Path $WorkDir "install-preexisting-path"
    $miniBin = Join-Path $miniRoot "bin"
    $rk2 = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($testRegSubKey, $true)
    try {
        $rk2.SetValue("Path", "%SystemRoot%\system32;$miniBin", [Microsoft.Win32.RegistryValueKind]::ExpandString)
    } finally {
        $rk2.Dispose()
    }
    $miniInst = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg2.ArchivePath,
        "-ChecksumsPath", $pkg2.ChecksumsPath,
        "-InstallRoot", $miniRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    Assert-True ($miniInst.ExitCode -eq 0) "Install with pre-existing PATH entry exits 0"
    $miniManifest = [System.IO.File]::ReadAllText((Join-Path $miniRoot ".blood-install-manifest.json")) | ConvertFrom-Json
    Assert-True ($miniManifest.path_updated -eq $false) "Install records path_updated=false when PATH already contained bin"
    $miniUn = Invoke-PwshSubprocess -Arguments @(
        "-File", (Join-Path $miniRoot "uninstall.ps1"),
        "-EnvRegistrySubKey", $testRegSubKey
    )
    Assert-True ($miniUn.ExitCode -eq 0) "Uninstall with path_updated=false exits 0"
    $regAfterMini = Get-RegistryPathSnapshot -SubKey $testRegSubKey
    Assert-True ($regAfterMini.Value -eq "%SystemRoot%\system32;$miniBin") "Uninstall preserved pre-existing PATH entry when path_updated=false"
    Assert-True (-not (Test-Path -LiteralPath $miniRoot)) "Clean uninstall with zero user files removed install root directory"

    # Optional share\blood\{skill,migrations} payload swap: install, clean upgrade replacement, uninstall.
    $extrasDist1 = Join-Path $WorkDir "dist-extras1"
    $extrasDist2 = Join-Path $WorkDir "dist-extras2"
    $extrasSrc = Join-Path $WorkDir "extras-src"
    New-Item -ItemType Directory -Force -Path $extrasDist1, $extrasDist2, $extrasSrc | Out-Null
    $extrasZip1 = Join-Path $extrasDist1 $pkg1.ArchiveName
    $extrasSums1 = Join-Path $extrasDist1 "SHA256SUMS.txt"
    $extrasZip2 = Join-Path $extrasDist2 $pkg2.ArchiveName
    $extrasSums2 = Join-Path $extrasDist2 "SHA256SUMS.txt"
    Copy-Item -LiteralPath $pkg1.ArchivePath -Destination $extrasZip1
    Copy-Item -LiteralPath $pkg2.ArchivePath -Destination $extrasZip2
    $skillV1 = Join-Path $extrasSrc "SKILL-v1.md"
    $skillRefV1 = Join-Path $extrasSrc "std-v1.md"
    $migrationsV1 = Join-Path $extrasSrc "UPGRADE-v1.md"
    $skillV2 = Join-Path $extrasSrc "SKILL-v2.md"
    $migrationsV2 = Join-Path $extrasSrc "UPGRADE-v2.md"
    $apiDiffV2 = Join-Path $extrasSrc "api-diff-v2.txt"
    [System.IO.File]::WriteAllText($skillV1, "skill-v1`n")
    [System.IO.File]::WriteAllText($skillRefV1, "std-ref-v1`n")
    [System.IO.File]::WriteAllText($migrationsV1, "migrations-v1`n")
    [System.IO.File]::WriteAllText($skillV2, "skill-v2`n")
    [System.IO.File]::WriteAllText($migrationsV2, "migrations-v2`n")
    [System.IO.File]::WriteAllText($apiDiffV2, "api-diff-v2`n")
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasZip1 -ChecksumsPath $extrasSums1 -SourceFile $skillV1 -EntryName "share/blood/skill/SKILL.md")
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasZip1 -ChecksumsPath $extrasSums1 -SourceFile $skillRefV1 -EntryName "share/blood/skill/references/std.md")
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasZip1 -ChecksumsPath $extrasSums1 -SourceFile $migrationsV1 -EntryName "share/blood/migrations/UPGRADE.md")
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasZip2 -ChecksumsPath $extrasSums2 -SourceFile $skillV2 -EntryName "share/blood/skill/SKILL.md")
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasZip2 -ChecksumsPath $extrasSums2 -SourceFile $migrationsV2 -EntryName "share/blood/migrations/UPGRADE.md")
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasZip2 -ChecksumsPath $extrasSums2 -SourceFile $apiDiffV2 -EntryName "share/blood/migrations/api-diff.txt")

    $extrasRoot = Join-Path $WorkDir "install-share-blood-extras"
    $extrasInst1 = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $extrasZip1,
        "-ChecksumsPath", $extrasSums1,
        "-InstallRoot", $extrasRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey,
        "-NoPathUpdate"
    )
    if ($extrasInst1.ExitCode -ne 0) { Write-Host "EXTRAS INSTALL 1 STDOUT: $($extrasInst1.Stdout)"; Write-Host "EXTRAS INSTALL 1 STDERR: $($extrasInst1.Stderr)" }
    Assert-True ($extrasInst1.ExitCode -eq 0) "Install with optional share\blood\{skill,migrations} exits 0"
    $extrasSkillFile = Join-Path $extrasRoot "share\blood\skill\SKILL.md"
    $extrasRefFile = Join-Path $extrasRoot "share\blood\skill\references\std.md"
    $extrasMigFile = Join-Path $extrasRoot "share\blood\migrations\UPGRADE.md"
    Assert-True ((Test-Path -LiteralPath $extrasSkillFile) -and ([System.IO.File]::ReadAllText($extrasSkillFile) -eq "skill-v1`n")) "Install places share\blood\skill\SKILL.md with v1 content"
    Assert-True ((Test-Path -LiteralPath $extrasRefFile) -and ([System.IO.File]::ReadAllText($extrasRefFile) -eq "std-ref-v1`n")) "Install places nested share\blood\skill\references\std.md with v1 content"
    Assert-True ((Test-Path -LiteralPath $extrasMigFile) -and ([System.IO.File]::ReadAllText($extrasMigFile) -eq "migrations-v1`n")) "Install places share\blood\migrations\UPGRADE.md with v1 content"
    Assert-True ($extrasInst1.Stdout -match 'Upgrade guide:.*share\\blood\\migrations\\UPGRADE\.md') "Install prints bundled Upgrade guide path"
    Assert-True ($extrasInst1.Stdout -match 'Agent skill:.*share\\blood\\skill\\SKILL\.md') "Install prints bundled Agent skill path"
    Assert-True ($extrasInst1.Stdout -notmatch 'API diff:') "Install omits absent API diff path"
    $extrasManifest1 = [System.IO.File]::ReadAllText((Join-Path $extrasRoot ".blood-install-manifest.json")) | ConvertFrom-Json
    $extrasOwnedDirs1 = @($extrasManifest1.owned_dirs)
    Assert-True (($extrasOwnedDirs1 -contains "share\blood\skill") -and ($extrasOwnedDirs1 -contains "share\blood\migrations")) "Manifest owned_dirs contains share\blood\skill and share\blood\migrations"

    $extrasInst2 = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $extrasZip2,
        "-ChecksumsPath", $extrasSums2,
        "-InstallRoot", $extrasRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey,
        "-NoPathUpdate"
    )
    if ($extrasInst2.ExitCode -ne 0) { Write-Host "EXTRAS INSTALL 2 STDOUT: $($extrasInst2.Stdout)"; Write-Host "EXTRAS INSTALL 2 STDERR: $($extrasInst2.Stderr)" }
    Assert-True ($extrasInst2.ExitCode -eq 0) "Upgrade install over share\blood\{skill,migrations} exits 0"
    Assert-True (([System.IO.File]::ReadAllText($extrasSkillFile) -eq "skill-v2`n") -and ([System.IO.File]::ReadAllText($extrasMigFile) -eq "migrations-v2`n")) "Upgrade replaces share\blood\{skill,migrations} files with v2 content"
    Assert-True ($extrasInst2.Stdout -match 'API diff:.*share\\blood\\migrations\\api-diff\.txt') "Upgrade prints bundled API diff path"
    Assert-True (-not (Test-Path -LiteralPath $extrasRefFile)) "Upgrade cleanly replaces share\blood\skill directory (stale references\std.md removed)"
    $extrasTombstones = @(Get-ChildItem -LiteralPath (Join-Path $extrasRoot "share\blood") -Force | Where-Object { $_.Name -match '^\.(skill|migrations)\.old-' })
    Assert-True ($extrasTombstones.Count -eq 0) "Upgrade leaves no .skill.old-* or .migrations.old-* tombstones"

    $extrasUn = Invoke-PwshSubprocess -Arguments @(
        "-File", (Join-Path $extrasRoot "uninstall.ps1"),
        "-NoPathUpdate",
        "-EnvRegistrySubKey", $testRegSubKey
    )
    if ($extrasUn.ExitCode -ne 0) { Write-Host "EXTRAS UNINSTALL STDOUT: $($extrasUn.Stdout)"; Write-Host "EXTRAS UNINSTALL STDERR: $($extrasUn.Stderr)" }
    Assert-True ($extrasUn.ExitCode -eq 0) "Uninstall after share\blood\{skill,migrations} install exits 0"
    Assert-True (-not (Test-Path -LiteralPath $extrasRoot)) "Uninstall removed share\blood\{skill,migrations} and the install root"

    # Release-doc summary prints only regular, non-reparse-point files (skipping Directory and ReparsePoint leaves).
    $docGuardRoot = Join-Path $WorkDir "install-doc-guard"
    $docGuardMig = Join-Path $docGuardRoot "share\blood\migrations"
    $docGuardSkill = Join-Path $docGuardRoot "share\blood\skill"
    $docGuardOutside = Join-Path $WorkDir "install-doc-guard-outside"
    $docGuardOutsideFile = Join-Path $docGuardOutside "SKILL.md"
    $docGuardApiDir = Join-Path $docGuardMig "api-diff.txt"
    $docGuardSkillLink = Join-Path $docGuardSkill "SKILL.md"
    New-Item -ItemType Directory -Force -Path $docGuardMig, $docGuardSkill, $docGuardOutside, $docGuardApiDir | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $docGuardMig "UPGRADE.md"), "unmanaged-upgrade`n")
    [System.IO.File]::WriteAllText($docGuardOutsideFile, "outside-skill`n")
    $docGuardHasSymlink = $false
    try {
        New-Item -ItemType SymbolicLink -Path $docGuardSkillLink -Target $docGuardOutsideFile -ErrorAction Stop | Out-Null
        $docGuardHasSymlink = $true
    } catch {
        $inCi = ($env:CI -and $env:CI -ne "0" -and $env:CI -ne "false") -or ($env:GITHUB_ACTIONS -eq "true")
        $ex = $_.Exception
        $isPriv = ($ex -is [System.UnauthorizedAccessException]) -or
            ($ex.HResult -eq -2147023582) -or
            (($ex -is [System.ComponentModel.Win32Exception]) -and ($ex.NativeErrorCode -eq 1314))
        if ($inCi -or -not $isPriv) { throw }
        Write-Warning "[SKIP] SKILL.md file-symlink release-doc check skipped (symlink privilege unavailable outside CI): $($ex.Message)"
    }
    try {
        if ($docGuardHasSymlink) {
            $docGuardAttrs = [System.IO.File]::GetAttributes((ConvertTo-BloodExtendedPath -Path $docGuardSkillLink))
            Assert-True ((($docGuardAttrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) -and (($docGuardAttrs -band [System.IO.FileAttributes]::Directory) -eq 0)) "Test setup created SKILL.md file symlink (ReparsePoint without Directory)"
        }
        $docGuardInst = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg1.ArchivePath,
            "-ChecksumsPath", $pkg1.ChecksumsPath,
            "-InstallRoot", $docGuardRoot,
            "-SkipDoctor",
            "-EnvRegistrySubKey", $testRegSubKey,
            "-NoPathUpdate"
        )
        if ($docGuardInst.ExitCode -ne 0) { Write-Host "DOC GUARD STDOUT: $($docGuardInst.Stdout)"; Write-Host "DOC GUARD STDERR: $($docGuardInst.Stderr)" }
        Assert-True ($docGuardInst.ExitCode -eq 0) "Install over unmanaged share\blood doc leaves exits 0"
        Assert-True ($docGuardInst.Stdout -match 'Upgrade guide:.*share\\blood\\migrations\\UPGRADE\.md') "Install prints regular unmanaged UPGRADE.md (positive control)"
        Assert-True ($docGuardInst.Stdout -notmatch 'API diff:') "Install omits directory at share\blood\migrations\api-diff.txt"
        if ($docGuardHasSymlink) {
            Assert-True ($docGuardInst.Stdout -notmatch 'Agent skill:') "Install omits file-symlink reparse point at share\blood\skill\SKILL.md"
        }
    } finally {
        $extLink = ConvertTo-BloodExtendedPath -Path $docGuardSkillLink
        if ($null -ne (Get-BloodAttributesOrNull -Path $extLink)) {
            try { [System.IO.File]::Delete($extLink) } catch {}
        }
    }

    # Regression (#3048): upgrading from an archive with share\blood\{skill,migrations} to one
    # lacking them retires orphaned owned_dirs and drops them from the manifest, while keeping
    # locked trees intact for retry and never deleting unmanaged directories or live ancestors.
    $dropRoot = Join-Path $WorkDir "install-extras-drop"
    $dropInst1 = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $extrasZip1,
        "-ChecksumsPath", $extrasSums1,
        "-InstallRoot", $dropRoot,
        "-NoPathUpdate",
        "-SkipDoctor"
    )
    Assert-True ($dropInst1.ExitCode -eq 0) "Install A (with skill and migrations) exits 0 for orphan-dir test"
    $dropSkillDir = Join-Path $dropRoot "share\blood\skill"
    $dropSkillFile = Join-Path $dropSkillDir "SKILL.md"
    $dropSkillRef = Join-Path $dropSkillDir "references\std.md"
    $dropMigDir = Join-Path $dropRoot "share\blood\migrations"
    $dropUserDotDir = Join-Path $dropRoot "share\blood\.skill.old-draft"
    New-Item -ItemType Directory -Force -Path $dropUserDotDir | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $dropUserDotDir "keep.txt"), "user-dot`n")
    # Also inject a read-only file inside skill and trailing-slash + ancestor entries in prior manifest
    $dropRoFile = Join-Path $dropSkillDir "ro.txt"
    [System.IO.File]::WriteAllText($dropRoFile, "ro`n")
    [System.IO.File]::SetAttributes($dropRoFile, [System.IO.FileAttributes]::ReadOnly)
    $dropManifestPath = Join-Path $dropRoot ".blood-install-manifest.json"
    $dropM1 = [System.IO.File]::ReadAllText($dropManifestPath) | ConvertFrom-Json
    $dropJuncTarget = Join-Path $WorkDir "drop-junc-target"
    New-Item -ItemType Directory -Force -Path $dropJuncTarget | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $dropJuncTarget "outside.txt"), "safe-outside`n")
    $dropJuncPath = Join-Path $dropRoot "share\blood\custom-link"
    & $env:ComSpec /c "mklink /J `"$dropJuncPath`" `"$dropJuncTarget`"" | Out-Null
    try {
        Assert-True (Test-Path -LiteralPath $dropJuncPath) "Created custom-link junction for orphan-dir reparse-point test"
        $dropM1.owned_dirs = @($dropM1.owned_dirs | ForEach-Object { if ($_ -eq "share\blood\migrations") { "share/blood/migrations/" } else { $_ } }) + @("share\blood\skill\references", "share\blood\custom-link", "share", "share\blood", "bin")
        [System.IO.File]::WriteAllText($dropManifestPath, ($dropM1 | ConvertTo-Json -Depth 4), (New-Object System.Text.UTF8Encoding($false)))

        # Lock skill\SKILL.md during upgrade to $pkg2 (which has neither skill nor migrations)
        $dropLock = [System.IO.File]::Open($dropSkillFile, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
        try {
            $dropUpLocked = Invoke-PwshSubprocess -Arguments @(
                "-File", $installScript,
                "-ArchivePath", $pkg2.ArchivePath,
                "-ChecksumsPath", $pkg2.ChecksumsPath,
                "-InstallRoot", $dropRoot,
                "-NoPathUpdate",
                "-SkipDoctor"
            )
        } finally {
            $dropLock.Dispose()
        }
        if ($dropUpLocked.ExitCode -ne 0) { Write-Host "DROP LOCKED STDOUT: $($dropUpLocked.Stdout)"; Write-Host "DROP LOCKED STDERR: $($dropUpLocked.Stderr)" }
        Assert-True ($dropUpLocked.ExitCode -eq 0) "Upgrade without skill/migrations succeeds while skill is locked"
        Assert-True (-not (Test-Path -LiteralPath $dropMigDir)) "Upgrade without skill/migrations removed unlocked share\blood\migrations"
        Assert-True ((Test-Path -LiteralPath $dropSkillFile) -and (Test-Path -LiteralPath $dropSkillRef)) "Locked orphaned share\blood\skill and sibling files stayed intact without partial deletion"
        Assert-True (Test-Path -LiteralPath (Join-Path $dropUserDotDir "keep.txt")) "Upgrade preserved unrelated user .skill.old-draft directory"
        Assert-True (Test-Path -LiteralPath (Join-Path $dropRoot "bin\blood.exe")) "Orphan-dir cleanup never retired live bin ancestor"
        Assert-True ((Test-Path -LiteralPath $dropJuncPath) -and ([System.IO.File]::ReadAllText((Join-Path $dropJuncTarget "outside.txt")) -eq "safe-outside`n")) "Orphan-dir cleanup skipped reparse point and preserved junction and outside target"
        $dropM2 = [System.IO.File]::ReadAllText($dropManifestPath) | ConvertFrom-Json
        $dropDirs2 = @($dropM2.owned_dirs)
        Assert-True ($dropDirs2 -contains "share\blood\skill") "Manifest retains locked share\blood\skill in owned_dirs for later cleanup"
        Assert-True (-not ($dropDirs2 -contains "share\blood\migrations") -and -not ($dropDirs2 -contains "share/blood/migrations/")) "Manifest drops removed share\blood\migrations from owned_dirs"

        # Re-run upgrade after unlock: share\blood\skill (including read-only child) is now retired cleanly
        $dropUpRetry = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg2.ArchivePath,
            "-ChecksumsPath", $pkg2.ChecksumsPath,
            "-InstallRoot", $dropRoot,
            "-NoPathUpdate",
            "-SkipDoctor"
        )
        if ($dropUpRetry.ExitCode -ne 0) { Write-Host "DROP RETRY STDOUT: $($dropUpRetry.Stdout)"; Write-Host "DROP RETRY STDERR: $($dropUpRetry.Stderr)" }
        Assert-True ($dropUpRetry.ExitCode -eq 0) "Retry upgrade after unlocking skill exits 0"
        Assert-True (-not (Test-Path -LiteralPath $dropSkillDir)) "Retry upgrade removed unlocked share\blood\skill"
        $dropTombs = @(Get-ChildItem -LiteralPath (Join-Path $dropRoot "share\blood") -Force | Where-Object { $_.Name -match '^\.(skill|migrations)\.old-\d{8}T' })
        Assert-True ($dropTombs.Count -eq 0) "Retry upgrade left no .skill.old-* or .migrations.old-* tombstones"
        $dropM3 = [System.IO.File]::ReadAllText($dropManifestPath) | ConvertFrom-Json
        Assert-True (-not (@($dropM3.owned_dirs) -contains "share\blood\skill")) "Manifest drops share\blood\skill from owned_dirs after retirement"
    } finally {
        $dropJuncExt = ConvertTo-BloodExtendedPath -Path $dropJuncPath
        $dropJuncAttrs = $null
        try { $dropJuncAttrs = Get-BloodAttributesOrNull -Path $dropJuncExt } catch {}
        if ($null -ne $dropJuncAttrs -and (($dropJuncAttrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            [System.IO.Directory]::Delete($dropJuncExt, $false)
        }
    }

    # Regression (#3048 R2): nested prior owned_dirs inside a newly installed owned directory
    # must survive upgrade (both with and without the parent recorded in prior owned_dirs),
    # while a sibling sharing a non-separator prefix is still retired.
    $utf8NoBom3048 = New-Object System.Text.UTF8Encoding($false)
    $extrasRefDist2 = Join-Path $WorkDir "dist-extras-ref-2"
    New-Item -ItemType Directory -Force -Path $extrasRefDist2 | Out-Null
    $extrasRefZip2 = Join-Path $extrasRefDist2 $pkg2.ArchiveName
    $extrasRefSums2 = Join-Path $extrasRefDist2 "SHA256SUMS.txt"
    $skillRefV2 = Join-Path $extrasSrc "std-v2.md"
    [System.IO.File]::WriteAllText($skillRefV2, "std-ref-v2`n")
    Copy-Item -LiteralPath $pkg2.ArchivePath -Destination $extrasRefZip2
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasRefZip2 -ChecksumsPath $extrasRefSums2 -SourceFile $skillV2 -EntryName "share/blood/skill/SKILL.md")
    [void](Add-ExtraEntryToZipAndResign -ZipPath $extrasRefZip2 -ChecksumsPath $extrasRefSums2 -SourceFile $skillRefV2 -EntryName "share/blood/skill/references/std.md")

    $nestedWithParentRoot = Join-Path $WorkDir "install-nested-owned-with-parent"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $extrasZip1, "-ChecksumsPath", $extrasSums1, "-InstallRoot", $nestedWithParentRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Nested-owned (with parent) base install exits 0"
    $nestedSiblingDir = Join-Path $nestedWithParentRoot "share\blood\skill-old"
    New-Item -ItemType Directory -Force -Path $nestedSiblingDir | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $nestedSiblingDir "stale.txt"), "stale`n")
    $nestedWithParentMp = Join-Path $nestedWithParentRoot ".blood-install-manifest.json"
    $nestedWithParentM = [System.IO.File]::ReadAllText($nestedWithParentMp) | ConvertFrom-Json
    $nestedWithParentM.owned_dirs = @($nestedWithParentM.owned_dirs) + @("share\blood\skill\references", "share\blood\skill-old")
    [System.IO.File]::WriteAllText($nestedWithParentMp, ($nestedWithParentM | ConvertTo-Json -Depth 4), $utf8NoBom3048)
    $nestedWithParentUp = Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $extrasRefZip2, "-ChecksumsPath", $extrasRefSums2, "-InstallRoot", $nestedWithParentRoot, "-NoPathUpdate", "-SkipDoctor")
    if ($nestedWithParentUp.ExitCode -ne 0) { Write-Host "NESTED WITH PARENT STDOUT: $($nestedWithParentUp.Stdout)"; Write-Host "NESTED WITH PARENT STDERR: $($nestedWithParentUp.Stderr)" }
    Assert-True ($nestedWithParentUp.ExitCode -eq 0) "Nested-owned (with parent) upgrade exits 0"
    Assert-True ((Test-Path -LiteralPath (Join-Path $nestedWithParentRoot "share\blood\skill\references\std.md")) -and ([System.IO.File]::ReadAllText((Join-Path $nestedWithParentRoot "share\blood\skill\references\std.md")) -eq "std-ref-v2`n")) "Nested-owned (with parent) upgrade preserves newly installed share\blood\skill\references\std.md"
    Assert-True (-not (Test-Path -LiteralPath $nestedSiblingDir)) "Nested-owned (with parent) upgrade still retires share\blood\skill-old sibling"

    $nestedNoParentRoot = Join-Path $WorkDir "install-nested-owned-no-parent"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg1.ArchivePath, "-ChecksumsPath", $pkg1.ChecksumsPath, "-InstallRoot", $nestedNoParentRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Nested-owned (without parent) base install exits 0"
    $nestedNoParentMp = Join-Path $nestedNoParentRoot ".blood-install-manifest.json"
    $nestedNoParentM = [System.IO.File]::ReadAllText($nestedNoParentMp) | ConvertFrom-Json
    $nestedNoParentM.owned_dirs = @($nestedNoParentM.owned_dirs) + @("SHARE\BLOOD\SKILL\REFERENCES")
    [System.IO.File]::WriteAllText($nestedNoParentMp, ($nestedNoParentM | ConvertTo-Json -Depth 4), $utf8NoBom3048)
    $nestedNoParentUp = Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $extrasRefZip2, "-ChecksumsPath", $extrasRefSums2, "-InstallRoot", $nestedNoParentRoot, "-NoPathUpdate", "-SkipDoctor")
    if ($nestedNoParentUp.ExitCode -ne 0) { Write-Host "NESTED NO PARENT STDOUT: $($nestedNoParentUp.Stdout)"; Write-Host "NESTED NO PARENT STDERR: $($nestedNoParentUp.Stderr)" }
    Assert-True ($nestedNoParentUp.ExitCode -eq 0) "Nested-owned (without parent) upgrade exits 0"
    Assert-True ((Test-Path -LiteralPath (Join-Path $nestedNoParentRoot "share\blood\skill\references\std.md")) -and ([System.IO.File]::ReadAllText((Join-Path $nestedNoParentRoot "share\blood\skill\references\std.md")) -eq "std-ref-v2`n")) "Nested-owned (without parent) upgrade preserves newly installed share\blood\skill\references\std.md"

    # Regression (#3048 R2): invalid or non-Blood prior manifests are ignored before accepting
    # ownership (leaving referenced directories intact), while a valid Blood manifest without
    # schema_version is still accepted.
    $badOwnRoot = Join-Path $WorkDir "install-invalid-prior-manifest"
    $badOwnNotes = Join-Path $badOwnRoot "notes\keep.txt"
    New-Item -ItemType Directory -Force -Path ([System.IO.Path]::GetDirectoryName($badOwnNotes)) | Out-Null
    [System.IO.File]::WriteAllText($badOwnNotes, "keep-notes`n")
    $badOwnMp = Join-Path $badOwnRoot ".blood-install-manifest.json"
    foreach ($badOwnCase in @(
        @{ Label = "wrong-product"; Json = '{"schema_version":1,"product":"other","path_updated":true,"owned_files":["notes\\keep.txt"],"owned_dirs":["notes"]}' },
        @{ Label = "missing-product"; Json = '{"schema_version":1,"owned_dirs":["notes"]}' },
        @{ Label = "array-product"; Json = '{"schema_version":1,"product":["blood"],"owned_dirs":["notes"]}' },
        @{ Label = "array-root"; Json = '[{"schema_version":1,"product":"blood","owned_dirs":["notes"]}]' },
        @{ Label = "null-root"; Json = 'null' },
        @{ Label = "scalar-root"; Json = '123' },
        @{ Label = "malformed-json"; Json = '{"product":"blood","owned_dirs":["notes"' }
    )) {
        [System.IO.File]::WriteAllText($badOwnMp, $badOwnCase.Json, $utf8NoBom3048)
        $badOwnRun = Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg2.ArchivePath, "-ChecksumsPath", $pkg2.ChecksumsPath, "-InstallRoot", $badOwnRoot, "-NoPathUpdate", "-SkipDoctor")
        $badOwnOut = ConvertTo-NormalizedProcessOutput ($badOwnRun.Stdout + " " + $badOwnRun.Stderr)
        if ($badOwnRun.ExitCode -ne 0) { Write-Host "BAD MANIFEST $($badOwnCase.Label) OUT: $badOwnOut" }
        Assert-True ($badOwnRun.ExitCode -eq 0 -and ($badOwnOut -match 'Ignoring (unreadable )?prior manifest')) "Install ignores invalid prior manifest ($($badOwnCase.Label)) with warning"
        Assert-True ((Test-Path -LiteralPath $badOwnNotes) -and ([System.IO.File]::ReadAllText($badOwnNotes) -eq "keep-notes`n")) "Invalid prior manifest ($($badOwnCase.Label)) leaves notes directory intact"
        $badOwnAfter = [System.IO.File]::ReadAllText($badOwnMp) | ConvertFrom-Json
        Assert-True (($badOwnAfter.product -eq "blood") -and (-not (@($badOwnAfter.owned_dirs) -contains "notes")) -and ($badOwnAfter.path_updated -eq $false)) "Invalid prior manifest ($($badOwnCase.Label)) does not transfer ownership or path_updated"
    }
    $legacyDropDir = Join-Path $badOwnRoot "legacy-drop"
    New-Item -ItemType Directory -Force -Path $legacyDropDir | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $legacyDropDir "old.txt"), "old`n")
    [System.IO.File]::WriteAllText($badOwnMp, '{"product":"blood","owned_dirs":["legacy-drop"]}', $utf8NoBom3048)
    $legacyOwnRun = Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg2.ArchivePath, "-ChecksumsPath", $pkg2.ChecksumsPath, "-InstallRoot", $badOwnRoot, "-NoPathUpdate", "-SkipDoctor")
    Assert-True ($legacyOwnRun.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $legacyDropDir)) "Valid prior Blood manifest without schema_version is still accepted for orphan cleanup"

    # Regression (#3048 R2): near-MAX_PATH prior owned_dirs whose naive tombstone exceeds 260 chars
    # retires cleanly without PathTooLongException in Windows PowerShell 5.1 (LongPathsEnabled=0).
    $longOwnRoot = Join-Path $WorkDir "long-own"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg1.ArchivePath, "-ChecksumsPath", $pkg1.ChecksumsPath, "-InstallRoot", $longOwnRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Near-MAX_PATH orphan base install exits 0"
    $longNeed = 238 - $longOwnRoot.Length - 2
    if ($longNeed -gt 20 -and $longNeed -le 220) {
        $seg1Len = [int]($longNeed / 2)
        $seg2Len = $longNeed - $seg1Len
        $longRel = ("a" * $seg1Len) + "\" + ("b" * $seg2Len)
        $longFull = Join-Path $longOwnRoot $longRel
        $longFullExt = ConvertTo-BloodExtendedPath -Path $longFull
        [void][System.IO.Directory]::CreateDirectory($longFullExt)
        [System.IO.File]::WriteAllText(($longFullExt + "\f.txt"), "deep`n")
        $longMp = Join-Path $longOwnRoot ".blood-install-manifest.json"
        $longM = [System.IO.File]::ReadAllText($longMp) | ConvertFrom-Json
        $longM.owned_dirs = @($longM.owned_dirs) + @($longRel)
        [System.IO.File]::WriteAllText($longMp, ($longM | ConvertTo-Json -Depth 4), $utf8NoBom3048)
        $longUp = Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg2.ArchivePath, "-ChecksumsPath", $pkg2.ChecksumsPath, "-InstallRoot", $longOwnRoot, "-NoPathUpdate", "-SkipDoctor")
        if ($longUp.ExitCode -ne 0) { Write-Host "LONG OWN STDOUT: $($longUp.Stdout)"; Write-Host "LONG OWN STDERR: $($longUp.Stderr)" }
        Assert-True ($longUp.ExitCode -eq 0 -and ($null -eq (Get-BloodAttributesOrNull -Path $longFullExt))) "Near-MAX_PATH orphan dir ($($longFull.Length) chars) whose tombstone exceeds 260 chars retires cleanly"
    }

    # Regression (#3048 R2): deferred directory tombstones outside share\blood\ go into
    # owned_dirs (not owned_tombstones) so uninstall.ps1 removes them as directories instead
    # of failing Assert-BloodPathNotUnexpectedDirectory, while share\blood\ stays in owned_tombstones.
    $deferTombRoot = Join-Path $WorkDir "install-defer-dir-tombstone"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg1.ArchivePath, "-ChecksumsPath", $pkg1.ChecksumsPath, "-InstallRoot", $deferTombRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Deferred dir-tombstone base install exits 0"
    foreach ($dtRel in @("extra\old-out", "share\blood-other\old-sib", "share\blood\old-in")) {
        $dtDir = Join-Path $deferTombRoot $dtRel
        New-Item -ItemType Directory -Force -Path $dtDir | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $dtDir "f.txt"), "locked`n")
    }
    $deferTombMp = Join-Path $deferTombRoot ".blood-install-manifest.json"
    $deferTombM = [System.IO.File]::ReadAllText($deferTombMp) | ConvertFrom-Json
    $deferTombM.owned_dirs = @($deferTombM.owned_dirs) + @("extra\old-out", "share\blood-other\old-sib", "share\blood\old-in")
    [System.IO.File]::WriteAllText($deferTombMp, ($deferTombM | ConvertTo-Json -Depth 4), $utf8NoBom3048)
    $deferDriver = Join-Path $WorkDir "defer-dir-tombstone-driver.ps1"
    $deferDriverSrc = @'
param([string]$ScriptPath, [string]$ZipPath, [string]$SumsPath, [string]$TargetRoot)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. $ScriptPath
if ([string]::IsNullOrWhiteSpace($ZipPath) -or [string]::IsNullOrWhiteSpace($SumsPath) -or [string]::IsNullOrWhiteSpace($TargetRoot)) {
    throw "defer-dir-tombstone driver requires non-empty ZipPath, SumsPath, and TargetRoot."
}
$script:OrigRemoveBloodPathForce = (Get-Item function:Remove-BloodPathForce).ScriptBlock
function Remove-BloodPathForce {
    param([Parameter(Mandatory = $true)][string]$Root, [AllowNull()][AllowEmptyString()][string]$Path)
    if ($null -ne $Path -and $Path -match '\\\.(old-out|old-sib|old-in)\.old-') {
        throw (New-Object System.IO.IOException "simulated locked tombstone: $Path")
    }
    & $script:OrigRemoveBloodPathForce -Root $Root -Path $Path
}
[void](Invoke-BloodInstall -ArchivePath $ZipPath -ChecksumsPath $SumsPath -InstallRoot $TargetRoot -NoPathUpdate -SkipDoctor)
'@
    [System.IO.File]::WriteAllText($deferDriver, $deferDriverSrc, $utf8NoBom3048)
    $deferUp = Invoke-PwshSubprocess -Arguments @("-File", $deferDriver, "-ScriptPath", $installScript, "-ZipPath", $pkg2.ArchivePath, "-SumsPath", $pkg2.ChecksumsPath, "-TargetRoot", $deferTombRoot)
    if ($deferUp.ExitCode -ne 0) { Write-Host "DEFER TOMB STDOUT: $($deferUp.Stdout)"; Write-Host "DEFER TOMB STDERR: $($deferUp.Stderr)" }
    Assert-True ($deferUp.ExitCode -eq 0) "Upgrade with deferred directory tombstones exits 0"
    $deferAfterM = [System.IO.File]::ReadAllText($deferTombMp) | ConvertFrom-Json
    $deferAfterDirs = @($deferAfterM.owned_dirs)
    $deferAfterTombs = @($deferAfterM.owned_tombstones)
    Assert-True ((@($deferAfterDirs | Where-Object { $_ -like 'extra\.old-out.old-*' }).Count -eq 1) -and (@($deferAfterTombs | Where-Object { $_ -like 'extra\.old-out.old-*' }).Count -eq 0)) "Deferred dir tombstone under extra\ is recorded in owned_dirs, not owned_tombstones"
    Assert-True ((@($deferAfterDirs | Where-Object { $_ -like 'share\blood-other\.old-sib.old-*' }).Count -eq 1) -and (@($deferAfterTombs | Where-Object { $_ -like 'share\blood-other\.old-sib.old-*' }).Count -eq 0)) "Deferred dir tombstone under share\blood-other\ is recorded in owned_dirs, not owned_tombstones"
    Assert-True ((@($deferAfterTombs | Where-Object { $_ -like 'share\blood\.old-in.old-*' }).Count -eq 1) -and (@($deferAfterDirs | Where-Object { $_ -like 'share\blood\.old-in.old-*' }).Count -eq 0)) "Deferred dir tombstone under share\blood\ stays in owned_tombstones"
    $deferUn = Invoke-PwshSubprocess -Arguments @("-File", (Join-Path $deferTombRoot "uninstall.ps1"), "-InstallRoot", $deferTombRoot, "-NoPathUpdate")
    if ($deferUn.ExitCode -ne 0) { Write-Host "DEFER UNINSTALL STDOUT: $($deferUn.Stdout)"; Write-Host "DEFER UNINSTALL STDERR: $($deferUn.Stderr)" }
    Assert-True ($deferUn.ExitCode -eq 0) "Uninstall succeeds after deferred directory tombstones outside share\blood\"
    Assert-True ((@(Get-ChildItem -LiteralPath (Join-Path $deferTombRoot "extra") -Force -ErrorAction SilentlyContinue).Count -eq 0) -and (@(Get-ChildItem -LiteralPath (Join-Path $deferTombRoot "share\blood-other") -Force -ErrorAction SilentlyContinue).Count -eq 0) -and (-not (Test-Path -LiteralPath (Join-Path $deferTombRoot "share\blood")))) "Uninstall removed all three deferred directory tombstones"

    # Regression (#3048 R3): combine near-MAX_PATH prior owned_dirs (both long-leaf and
    # deep-parent short-leaf, inside and outside share\blood\, plus a 255-char entry that
    # collides on the root fallback parent and >260-char nested files) with a simulated
    # Remove-BloodPathForce failure. Verify upgrade 1 keeps every deferred tombstone readable
    # (<= 247 chars) in the manifest without failing or dropping it in step 7/9, and that both
    # a subsequent uninstall.ps1 and a subsequent upgrade 2 remove all deferred tombstones.
    $longDeferDriver = Join-Path $WorkDir "long-defer-tombstone-driver.ps1"
    $longDeferDriverSrc = @'
param([string]$ScriptPath, [string]$ZipPath, [string]$SumsPath, [string]$TargetRoot)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. $ScriptPath
if ([string]::IsNullOrWhiteSpace($ZipPath) -or [string]::IsNullOrWhiteSpace($SumsPath) -or [string]::IsNullOrWhiteSpace($TargetRoot)) {
    throw "long-defer-tombstone driver requires non-empty ZipPath, SumsPath, and TargetRoot."
}
$script:OrigRemoveBloodPathForce = (Get-Item function:Remove-BloodPathForce).ScriptBlock
function Remove-BloodPathForce {
    param([Parameter(Mandatory = $true)][string]$Root, [AllowNull()][AllowEmptyString()][string]$Path)
    if ($null -ne $Path -and $Path -match '\\\.(d|b+|c|e)\.old-') {
        throw (New-Object System.IO.IOException "simulated locked long tombstone: $Path")
    }
    & $script:OrigRemoveBloodPathForce -Root $Root -Path $Path
}
[void](Invoke-BloodInstall -ArchivePath $ZipPath -ChecksumsPath $SumsPath -InstallRoot $TargetRoot -NoPathUpdate -SkipDoctor)
'@
    [System.IO.File]::WriteAllText($longDeferDriver, $longDeferDriverSrc, $utf8NoBom3048)

    $findOldEntriesExtended = {
        param([string]$ScanRoot)
        $found = New-Object 'System.Collections.Generic.List[string]'
        $scanRootExt = ConvertTo-BloodExtendedPath -Path $ScanRoot
        if ($null -eq (Get-BloodAttributesOrNull -Path $scanRootExt)) { return @() }
        $stack = New-Object 'System.Collections.Generic.Stack[string]'
        $stack.Push($scanRootExt)
        while ($stack.Count -gt 0) {
            $cur = $stack.Pop()
            foreach ($entry in [System.IO.Directory]::GetFileSystemEntries($cur)) {
                $entryExt = if ($entry.StartsWith('\\?\')) { $entry } else { ConvertTo-BloodExtendedPath -Path $entry }
                $name = $entryExt.Substring($entryExt.LastIndexOf('\') + 1)
                if ($name.IndexOf('.old-', [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
                    $found.Add($entryExt)
                }
                $attrs = [System.IO.File]::GetAttributes($entryExt)
                if ((($attrs -band [System.IO.FileAttributes]::Directory) -ne 0) -and (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -eq 0)) {
                    $stack.Push($entryExt)
                }
            }
        }
        return @($found)
    }

    $longDeferProbeRoot = Join-Path $WorkDir "ld-un"
    $longDeferInPrefixLen = $longDeferProbeRoot.Length + 1 + "share\blood\".Length
    $longDeferInRem = 238 - $longDeferInPrefixLen
    $longDeferCanFit = ($longDeferInRem -ge 28 -and $longDeferInRem -le 220)
    Assert-True $longDeferCanFit "Long deferred tombstone regression requires fixture root length 5..197 (got $($longDeferProbeRoot.Length))"
    if ($longDeferCanFit) {
        $longDeferOutPrefixLen = $longDeferProbeRoot.Length + 1 + "extra\".Length
        $longDeferOutRem = 238 - $longDeferOutPrefixLen
        $longDeferOutRem255 = 255 - $longDeferOutPrefixLen

        $inLeafSeg1 = [Math]::Min([int]($longDeferInRem / 2), 213 - $longDeferInPrefixLen)
        $inLeafSeg2 = $longDeferInRem - 1 - $inLeafSeg1
        $inLongLeafParentRel = "share\blood\" + ("a" * $inLeafSeg1)
        $inLongLeafRel = $inLongLeafParentRel + "\" + ("b" * $inLeafSeg2)

        $inDeepSeg1 = [int](($longDeferInRem - 3) / 2)
        $inDeepSeg2 = ($longDeferInRem - 3) - $inDeepSeg1
        $inDeepRel = "share\blood\" + ("p" * $inDeepSeg1) + "\" + ("q" * $inDeepSeg2) + "\c"

        $outLeafSeg1 = [Math]::Min([int]($longDeferOutRem / 2), 213 - $longDeferOutPrefixLen)
        $outLeafSeg2 = $longDeferOutRem - 1 - $outLeafSeg1
        $outLongLeafParentRel = "extra\" + ("a" * $outLeafSeg1)
        $outLongLeafRel = $outLongLeafParentRel + "\" + ("b" * $outLeafSeg2)

        $outDeepSeg1 = [int](($longDeferOutRem - 3) / 2)
        $outDeepSeg2 = ($longDeferOutRem - 3) - $outDeepSeg1
        $outDeepRel = "extra\" + ("p" * $outDeepSeg1) + "\" + ("q" * $outDeepSeg2) + "\c"

        $outDeep2Seg1 = [int](($longDeferOutRem255 - 3) / 2)
        $outDeep2Seg2 = ($longDeferOutRem255 - 3) - $outDeep2Seg1
        $outDeep2Rel = "extra\" + ("r" * $outDeep2Seg1) + "\" + ("s" * $outDeep2Seg2) + "\e"

        $longDeferRels = @($inLongLeafRel, $inDeepRel, $outLongLeafRel, $outDeepRel, $outDeep2Rel)
        $deepNestedName = ("n" * 100) + ".txt"

        foreach ($ldMode in @("un", "up")) {
            $ldRoot = Join-Path $WorkDir "ld-$ldMode"
            try {
                Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg1.ArchivePath, "-ChecksumsPath", $pkg1.ChecksumsPath, "-InstallRoot", $ldRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Long deferred tombstone ($ldMode) base install exits 0"
                foreach ($ldRel in $longDeferRels) {
                    $ldFull = Join-Path $ldRoot $ldRel
                    $ldExt = ConvertTo-BloodExtendedPath -Path $ldFull
                    [void][System.IO.Directory]::CreateDirectory($ldExt)
                    [System.IO.File]::WriteAllText(($ldExt + "\" + $deepNestedName), "deep-locked`n")
                }
                Assert-True (((Join-Path $ldRoot $inLongLeafRel).Length -eq 238) -and ((Join-Path $ldRoot $inDeepRel).Length -eq 238) -and ((Join-Path $ldRoot $outLongLeafRel).Length -eq 238) -and ((Join-Path $ldRoot $outDeepRel).Length -eq 238) -and ((Join-Path $ldRoot $outDeep2Rel).Length -eq 255)) "Long deferred tombstone ($ldMode) fixtures have expected 238/255-char lengths"
                $ldMp = Join-Path $ldRoot ".blood-install-manifest.json"
                $ldM = [System.IO.File]::ReadAllText($ldMp) | ConvertFrom-Json
                $ldM.owned_dirs = @($ldM.owned_dirs) + $longDeferRels
                [System.IO.File]::WriteAllText($ldMp, ($ldM | ConvertTo-Json -Depth 4), $utf8NoBom3048)

                $ldUp1 = Invoke-PwshSubprocess -Arguments @("-File", $longDeferDriver, "-ScriptPath", $installScript, "-ZipPath", $pkg2.ArchivePath, "-SumsPath", $pkg2.ChecksumsPath, "-TargetRoot", $ldRoot)
                if ($ldUp1.ExitCode -ne 0) { Write-Host "LONG DEFER UP1 ($ldMode) STDOUT: $($ldUp1.Stdout)"; Write-Host "LONG DEFER UP1 ($ldMode) STDERR: $($ldUp1.Stderr)" }
                Assert-True ($ldUp1.ExitCode -eq 0) "Long deferred tombstone ($ldMode) upgrade 1 exits 0"

                foreach ($ldRel in $longDeferRels) {
                    $ldExt = ConvertTo-BloodExtendedPath -Path (Join-Path $ldRoot $ldRel)
                    Assert-True ($null -eq (Get-BloodAttributesOrNull -Path $ldExt)) "Long deferred tombstone ($ldMode) moved original dir '$ldRel'"
                }

                $ldAfterM = [System.IO.File]::ReadAllText($ldMp) | ConvertFrom-Json
                $ldAfterDirs = @($ldAfterM.owned_dirs)
                $ldAfterTombs = @($ldAfterM.owned_tombstones)
                $ldInSame = @($ldAfterTombs | Where-Object { $_ -like "$inLongLeafParentRel\.d.old-*" })
                $ldInReloc = @($ldAfterTombs | Where-Object { $_ -match '^share\\blood\\\.d\.old-' })
                $ldOutSame = @($ldAfterDirs | Where-Object { $_ -like "$outLongLeafParentRel\.d.old-*" })
                $ldOutReloc = @($ldAfterDirs | Where-Object { $_ -match '^\.d\.old-' })
                Assert-True ($ldInSame.Count -eq 1) "Long deferred tombstone ($ldMode) records shortened share\blood long-leaf in owned_tombstones"
                Assert-True ($ldInReloc.Count -eq 1) "Long deferred tombstone ($ldMode) records relocated share\blood deep-parent in owned_tombstones"
                Assert-True ($ldOutSame.Count -eq 1) "Long deferred tombstone ($ldMode) records shortened outside long-leaf in owned_dirs"
                Assert-True ($ldOutReloc.Count -eq 2 -and $ldOutReloc[0] -ne $ldOutReloc[1]) "Long deferred tombstone ($ldMode) records two distinct relocated root tombstones in owned_dirs"
                Assert-True (@($ldAfterTombs | Where-Object { $_ -notlike 'share\blood\*' -and $_ -like '*.d.old-*' }).Count -eq 0) "Long deferred tombstone ($ldMode) keeps outside dir tombstones out of owned_tombstones"
                Assert-True (@($ldAfterDirs | Where-Object { $_ -like 'share\blood\*' -and $_ -like '*.d.old-*' }).Count -eq 0) "Long deferred tombstone ($ldMode) keeps share\blood dir tombstones out of owned_dirs"

                $ldRecorded = @($ldInSame + $ldInReloc + $ldOutSame + $ldOutReloc)
                foreach ($recRel in $ldRecorded) {
                    $recFull = [System.IO.Path]::GetFullPath((Join-Path $ldRoot $recRel))
                    $recExt = ConvertTo-BloodExtendedPath -Path $recFull
                    Assert-True ($recFull.Length -le 247) "Long deferred tombstone ($ldMode) '$recRel' stays <= 247 chars (got $($recFull.Length))"
                    Assert-True ((Test-Path -LiteralPath $recFull) -and ($null -ne (Get-BloodAttributesOrNull -Path ($recExt + "\" + $deepNestedName)))) "Long deferred tombstone ($ldMode) '$recRel' is readable via Test-Path and retains nested file"
                }

                if ($ldMode -eq "un") {
                    $ldUn = Invoke-PwshSubprocess -Arguments @("-File", (Join-Path $ldRoot "uninstall.ps1"), "-InstallRoot", $ldRoot, "-NoPathUpdate")
                    if ($ldUn.ExitCode -ne 0) { Write-Host "LONG DEFER UN STDOUT: $($ldUn.Stdout)"; Write-Host "LONG DEFER UN STDERR: $($ldUn.Stderr)" }
                    Assert-True ($ldUn.ExitCode -eq 0) "Long deferred tombstone uninstall exits 0"
                    foreach ($recRel in $ldRecorded) {
                        $recExt = ConvertTo-BloodExtendedPath -Path (Join-Path $ldRoot $recRel)
                        Assert-True ($null -eq (Get-BloodAttributesOrNull -Path $recExt)) "Long deferred tombstone uninstall removed '$recRel'"
                    }
                    Assert-True (-not (Test-Path -LiteralPath $ldMp) -and -not (Test-Path -LiteralPath (Join-Path $ldRoot "uninstall.ps1"))) "Long deferred tombstone uninstall removed manifest and uninstall.ps1"
                    $ldLeftovers = @(& $findOldEntriesExtended $ldRoot)
                    Assert-True ($ldLeftovers.Count -eq 0) "Long deferred tombstone uninstall left zero .old-* entries"
                } else {
                    $ldUp2 = Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg2.ArchivePath, "-ChecksumsPath", $pkg2.ChecksumsPath, "-InstallRoot", $ldRoot, "-NoPathUpdate", "-SkipDoctor")
                    if ($ldUp2.ExitCode -ne 0) { Write-Host "LONG DEFER UP2 STDOUT: $($ldUp2.Stdout)"; Write-Host "LONG DEFER UP2 STDERR: $($ldUp2.Stderr)" }
                    Assert-True ($ldUp2.ExitCode -eq 0) "Long deferred tombstone upgrade 2 exits 0"
                    foreach ($recRel in $ldRecorded) {
                        $recExt = ConvertTo-BloodExtendedPath -Path (Join-Path $ldRoot $recRel)
                        Assert-True ($null -eq (Get-BloodAttributesOrNull -Path $recExt)) "Long deferred tombstone upgrade 2 removed '$recRel'"
                    }
                    $ldUp2M = [System.IO.File]::ReadAllText($ldMp) | ConvertFrom-Json
                    Assert-True ((@($ldUp2M.owned_dirs | Where-Object { $_ -like '*.old-*' }).Count -eq 0) -and (@($ldUp2M.owned_tombstones | Where-Object { $_ -like '*.old-*' }).Count -eq 0)) "Long deferred tombstone upgrade 2 pruned all deferred tombstones from manifest"
                    $ldLeftovers = @(& $findOldEntriesExtended $ldRoot)
                    Assert-True ($ldLeftovers.Count -eq 0) "Long deferred tombstone upgrade 2 left zero .old-* entries"
                }
            } finally {
                if (Test-Path -LiteralPath $ldRoot) {
                    Remove-BloodPathForce -Root $WorkDir -Path $ldRoot
                }
            }
        }
    }

    # Partial drop: archive with skill only drops migrations and keeps updated skill
    $skillOnlyDist = Join-Path $WorkDir "dist-skill-only"
    New-Item -ItemType Directory -Force -Path $skillOnlyDist | Out-Null
    $skillOnlyZip = Join-Path $skillOnlyDist $pkg2.ArchiveName
    $skillOnlySums = Join-Path $skillOnlyDist "SHA256SUMS.txt"
    Copy-Item -LiteralPath $pkg2.ArchivePath -Destination $skillOnlyZip
    [void](Add-ExtraEntryToZipAndResign -ZipPath $skillOnlyZip -ChecksumsPath $skillOnlySums -SourceFile $skillV2 -EntryName "share/blood/skill/SKILL.md")
    $partialDropRoot = Join-Path $WorkDir "install-extras-partial-drop"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $extrasZip1, "-ChecksumsPath", $extrasSums1, "-InstallRoot", $partialDropRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Partial-drop base install exits 0"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $skillOnlyZip, "-ChecksumsPath", $skillOnlySums, "-InstallRoot", $partialDropRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Partial-drop upgrade (skill only) exits 0"
    Assert-True ([System.IO.File]::ReadAllText((Join-Path $partialDropRoot "share\blood\skill\SKILL.md")) -eq "skill-v2`n") "Partial-drop upgrade updates share\blood\skill"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $partialDropRoot "share\blood\migrations"))) "Partial-drop upgrade removes share\blood\migrations"
    $partialDropM = [System.IO.File]::ReadAllText((Join-Path $partialDropRoot ".blood-install-manifest.json")) | ConvertFrom-Json
    Assert-True ((@($partialDropM.owned_dirs) -contains "share\blood\skill") -and -not (@($partialDropM.owned_dirs) -contains "share\blood\migrations")) "Partial-drop manifest keeps skill and drops migrations"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", (Join-Path $partialDropRoot "uninstall.ps1"), "-NoPathUpdate")).ExitCode -eq 0 -and -not (Test-Path -LiteralPath $partialDropRoot)) "Uninstall cleanly removes partial-drop install root"

    # Unmanaged share\blood\skill (not in prior owned_dirs) stays untouched when upgrading without skill
    $unmanagedKeepRoot = Join-Path $WorkDir "install-extras-unmanaged-keep"
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg1.ArchivePath, "-ChecksumsPath", $pkg1.ChecksumsPath, "-InstallRoot", $unmanagedKeepRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Unmanaged-keep base install exits 0"
    $unmanagedKeepFile = Join-Path $unmanagedKeepRoot "share\blood\skill\user.txt"
    New-Item -ItemType Directory -Force -Path ([System.IO.Path]::GetDirectoryName($unmanagedKeepFile)) | Out-Null
    [System.IO.File]::WriteAllText($unmanagedKeepFile, "keep-unmanaged`n")
    Assert-True ((Invoke-PwshSubprocess -Arguments @("-File", $installScript, "-ArchivePath", $pkg2.ArchivePath, "-ChecksumsPath", $pkg2.ChecksumsPath, "-InstallRoot", $unmanagedKeepRoot, "-NoPathUpdate", "-SkipDoctor")).ExitCode -eq 0) "Unmanaged-keep upgrade without skill exits 0"
    Assert-True ((Test-Path -LiteralPath $unmanagedKeepFile) -and ([System.IO.File]::ReadAllText($unmanagedKeepFile) -eq "keep-unmanaged`n")) "Upgrade without skill preserves unmanaged share\blood\skill"

    # Regression: unowned pre-existing share\blood\skill without a prior manifest must not be overwritten.
    $unownedRoot = Join-Path $WorkDir "install-unowned-extras"
    $unownedNoteDir = Join-Path $unownedRoot "share\blood\skill"
    New-Item -ItemType Directory -Force -Path $unownedNoteDir | Out-Null
    $unownedNote = Join-Path $unownedNoteDir "unmanaged-user-note.txt"
    [System.IO.File]::WriteAllText($unownedNote, "keep-me-safe`n")
    $unownedInst = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $extrasZip1,
        "-ChecksumsPath", $extrasSums1,
        "-InstallRoot", $unownedRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey,
        "-NoPathUpdate"
    )
    if ($unownedInst.ExitCode -eq 0) { Write-Host "UNOWNED INSTALL STDOUT: $($unownedInst.Stdout)"; Write-Host "UNOWNED INSTALL STDERR: $($unownedInst.Stderr)" }
    Assert-True ($unownedInst.ExitCode -ne 0) "Install refuses existing unmanaged share\blood\skill with no prior manifest"
    Assert-True ((Test-Path -LiteralPath $unownedNote) -and ([System.IO.File]::ReadAllText($unownedNote) -eq "keep-me-safe`n")) "Refused install preserved unmanaged share\blood\skill\unmanaged-user-note.txt"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $unownedRoot "bin\blood.exe"))) "Refused install did not place bin\blood.exe"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $unownedRoot ".blood-install-manifest.json"))) "Refused install did not write .blood-install-manifest.json"
    $unownedStages = @(Get-ChildItem -LiteralPath $unownedRoot -Force | Where-Object { $_.Name -like ".stage-*" })
    Assert-True ($unownedStages.Count -eq 0) "Refused install left no .stage-* directory in install root"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $unownedRoot "share\blood\migrations"))) "Refused install did not place share\blood\migrations"

    # Regression: prior manifest that does not own share\blood\skill must not be overwritten.
    $unownedPriorRoot = Join-Path $WorkDir "install-unowned-extras-prior"
    $unownedPriorBase = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $pkg1.ArchivePath,
        "-ChecksumsPath", $pkg1.ChecksumsPath,
        "-InstallRoot", $unownedPriorRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey,
        "-NoPathUpdate"
    )
    if ($unownedPriorBase.ExitCode -ne 0) { Write-Host "UNOWNED PRIOR BASE STDOUT: $($unownedPriorBase.Stdout)"; Write-Host "UNOWNED PRIOR BASE STDERR: $($unownedPriorBase.Stderr)" }
    Assert-True ($unownedPriorBase.ExitCode -eq 0) "Base install for unowned-extras prior-manifest test exits 0"
    $unownedPriorBloodExe = Join-Path $unownedPriorRoot "bin\blood.exe"
    $unownedPriorManifestPath = Join-Path $unownedPriorRoot ".blood-install-manifest.json"
    $unownedPriorBloodHash = (Get-FileHash -LiteralPath $unownedPriorBloodExe -Algorithm SHA256).Hash
    $unownedPriorManifestText = [System.IO.File]::ReadAllText($unownedPriorManifestPath)
    $unownedPriorNoteDir = Join-Path $unownedPriorRoot "share\blood\skill"
    New-Item -ItemType Directory -Force -Path $unownedPriorNoteDir | Out-Null
    $unownedPriorNote = Join-Path $unownedPriorNoteDir "unmanaged-user-note.txt"
    [System.IO.File]::WriteAllText($unownedPriorNote, "keep-prior-safe`n")
    $unownedPriorInst = Invoke-PwshSubprocess -Arguments @(
        "-File", $installScript,
        "-ArchivePath", $extrasZip1,
        "-ChecksumsPath", $extrasSums1,
        "-InstallRoot", $unownedPriorRoot,
        "-SkipDoctor",
        "-EnvRegistrySubKey", $testRegSubKey,
        "-NoPathUpdate"
    )
    if ($unownedPriorInst.ExitCode -eq 0) { Write-Host "UNOWNED PRIOR INSTALL STDOUT: $($unownedPriorInst.Stdout)"; Write-Host "UNOWNED PRIOR INSTALL STDERR: $($unownedPriorInst.Stderr)" }
    Assert-True ($unownedPriorInst.ExitCode -ne 0) "Install refuses existing share\blood\skill not owned by prior manifest"
    Assert-True ((Test-Path -LiteralPath $unownedPriorNote) -and ([System.IO.File]::ReadAllText($unownedPriorNote) -eq "keep-prior-safe`n")) "Refused upgrade preserved unmanaged share\blood\skill\unmanaged-user-note.txt"
    Assert-True ((Test-Path -LiteralPath $unownedPriorBloodExe) -and ((Get-FileHash -LiteralPath $unownedPriorBloodExe -Algorithm SHA256).Hash -eq $unownedPriorBloodHash)) "Refused upgrade left prior bin\blood.exe intact"
    Assert-True ((Test-Path -LiteralPath $unownedPriorManifestPath) -and ([System.IO.File]::ReadAllText($unownedPriorManifestPath) -eq $unownedPriorManifestText)) "Refused upgrade left prior .blood-install-manifest.json intact"
    $unownedPriorTombstones = @(Get-ChildItem -LiteralPath (Join-Path $unownedPriorRoot "share\blood") -Force | Where-Object { $_.Name -match '^\.skill\.old-' })
    Assert-True ($unownedPriorTombstones.Count -eq 0) "Refused upgrade created no .skill.old-* tombstone"

    # Regression (#3200 + #3145): deferred running blood.exe keeps std-store.current and slot
    # across repeated reruns, and a denied PATH registry write fails before removing manifest/files.
    $retryRoot = Join-Path $WorkDir "install-retry-defer-and-acl"
    $retryRegSubKey = "Software\BloodInstallerRetryTest-" + [guid]::NewGuid().ToString('N')
    $retryProc = $null
    $retryCurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
    $retryDenyRule = New-Object System.Security.AccessControl.RegistryAccessRule($retryCurrentUser, "SetValue", "Deny")
    try {
        $rrk = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($retryRegSubKey)
        try {
            $rrk.SetValue("Path", "%SystemRoot%\system32", [Microsoft.Win32.RegistryValueKind]::ExpandString)
        } finally {
            $rrk.Dispose()
        }
        $retryInst = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg2.ArchivePath,
            "-ChecksumsPath", $pkg2.ChecksumsPath,
            "-InstallRoot", $retryRoot,
            "-SkipDoctor",
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        if ($retryInst.ExitCode -ne 0) { Write-Host "RETRY INSTALL STDOUT: $($retryInst.Stdout)"; Write-Host "RETRY INSTALL STDERR: $($retryInst.Stderr)" }
        Assert-True ($retryInst.ExitCode -eq 0) "Combined defer+ACL test install exits 0"
        $retryBin = Join-Path $retryRoot "bin"
        $retryBlood = Join-Path $retryBin "blood.exe"
        $retryPtr = Join-Path $retryRoot "share\blood\std-store.current"
        $retrySlotDir = Join-Path $retryRoot "share\blood\$v2Slot"
        $retryManifest = Join-Path $retryRoot ".blood-install-manifest.json"
        $retryUninstall = Join-Path $retryRoot "uninstall.ps1"
        $retrySlotExt = ConvertTo-BloodExtendedPath -Path $retrySlotDir
        $retrySlotCountBefore = [System.IO.Directory]::GetFiles($retrySlotExt, "*", [System.IO.SearchOption]::AllDirectories).Length
        $retryPtrBefore = [System.IO.File]::ReadAllText($retryPtr)
        Assert-True ($retrySlotCountBefore -ge 2) "Combined defer+ACL test slot has multiple files before uninstall"

        # Start blood.exe with no open/mapped handles inside share\blood (models idle blood lsp).
        $retryReady = Join-Path $WorkDir "retry-blood.ready"
        $retryStop = Join-Path $WorkDir "retry-blood.stop"
        $retryPsi = New-Object System.Diagnostics.ProcessStartInfo
        $retryPsi.FileName = $retryBlood
        $retryPsi.Arguments = "--hold-lock `"$retryReady`" `"$retryStop`""
        $retryPsi.WorkingDirectory = $WorkDir
        $retryPsi.UseShellExecute = $false
        $retryPsi.CreateNoWindow = $true
        $retryProc = [System.Diagnostics.Process]::Start($retryPsi)
        for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $retryReady); $w++) { Start-Sleep -Milliseconds 25 }
        Assert-True ((Test-Path -LiteralPath $retryReady) -and (-not $retryProc.HasExited)) "Mock blood.exe is running with no share\blood file handles"

        # First uninstall with -NoPathUpdate while blood.exe runs: preserves std-store.current and full slot.
        $retryUn1 = Invoke-PwshSubprocess -Arguments @(
            "-File", $retryUninstall,
            "-InstallRoot", $retryRoot,
            "-EnvRegistrySubKey", $retryRegSubKey,
            "-NoPathUpdate"
        )
        $retryUn1Out = ConvertTo-NormalizedProcessOutput ($retryUn1.Stdout + $retryUn1.Stderr)
        Assert-True ($retryUn1.ExitCode -eq 0) "First uninstall while blood.exe is running exits 0"
        Assert-True (-not (Test-Path -LiteralPath $retryBlood)) "First uninstall moved running bin\blood.exe aside"
        $retryTombs = @(Get-ChildItem -LiteralPath $retryBin -Filter ".blood.old-*.exe" -Force)
        Assert-True ($retryTombs.Count -eq 1) "First uninstall left renamed blood.exe tombstone"
        Assert-True ((Test-Path -LiteralPath $retryPtr) -and ([System.IO.File]::ReadAllText($retryPtr) -eq $retryPtrBefore)) "First uninstall preserved share\blood\std-store.current while blood.exe ran"
        Assert-True ([System.IO.Directory]::GetFiles($retrySlotExt, "*", [System.IO.SearchOption]::AllDirectories).Length -eq $retrySlotCountBefore) "First uninstall preserved every file in the active std-store slot while blood.exe ran"
        Assert-True ((Test-Path -LiteralPath $retryManifest) -and (Test-Path -LiteralPath $retryUninstall)) "First uninstall preserved manifest and uninstall.ps1"
        Assert-True ($retryUn1Out -match '3 locked item\(s\) deferred' -and $retryUn1Out -match 'Blood executable is still in use') "First uninstall reported 3 deferred items and Blood executable warning"

        # Second uninstall while the renamed blood.exe tombstone is STILL running must still preserve std-store.
        $retryUn1b = Invoke-PwshSubprocess -Arguments @(
            "-File", $retryUninstall,
            "-InstallRoot", $retryRoot,
            "-EnvRegistrySubKey", $retryRegSubKey,
            "-NoPathUpdate"
        )
        Assert-True ($retryUn1b.ExitCode -eq 0) "Repeat uninstall while renamed blood.exe tombstone still runs exits 0"
        Assert-True ((Test-Path -LiteralPath $retryPtr) -and ([System.IO.Directory]::GetFiles($retrySlotExt, "*", [System.IO.SearchOption]::AllDirectories).Length -eq $retrySlotCountBefore)) "Repeat uninstall kept std-store.current and full slot while blood.exe tombstone still ran"
        Assert-True ((Test-Path -LiteralPath $retryManifest) -and (Test-Path -LiteralPath $retryUninstall)) "Repeat uninstall kept manifest and uninstall.ps1"

        # Stop blood.exe, then deny SetValue on the isolated registry subkey.
        [System.IO.File]::WriteAllText($retryStop, "stop")
        $retryExited = $retryProc.WaitForExit(5000)
        if (-not $retryExited) {
            try { $retryProc.Kill() } catch {}
        }
        $retryProc.Dispose()
        $retryProc = $null
        Assert-True $retryExited "Mock blood.exe exited cleanly after stop signal"

        Set-TestRegistryDenySetValue -SubKey $retryRegSubKey -Rule $retryDenyRule -Deny $true

        # Uninstall without -NoPathUpdate must fail before deleting manifest, uninstall.ps1, or remaining files.
        $retryUn2 = Invoke-PwshSubprocess -Arguments @(
            "-File", $retryUninstall,
            "-InstallRoot", $retryRoot,
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        $retryUn2Out = ConvertTo-NormalizedProcessOutput ($retryUn2.Stdout + $retryUn2.Stderr)
        Assert-True ($retryUn2.ExitCode -ne 0) "Uninstall with denied registry SetValue exits non-zero"
        Assert-True ($retryUn2Out -notmatch 'ownership manifest not found') "Uninstall with denied registry SetValue reports registry error instead of missing manifest"
        Assert-True ((Test-Path -LiteralPath $retryManifest) -and (Test-Path -LiteralPath $retryUninstall)) "Denied registry write preserved manifest and uninstall.ps1"
        Assert-True ((Test-Path -LiteralPath $retryTombs[0].FullName) -and (Test-Path -LiteralPath $retryPtr) -and (Test-Path -LiteralPath $retrySlotDir)) "Denied registry write preserved deferred tombstone, std-store.current, and slot"
        $regWhileDenied = Get-RegistryPathSnapshot -SubKey $retryRegSubKey
        Assert-True ($regWhileDenied.Value.IndexOf($retryBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Isolated PATH still contains Blood bin after denied registry write"

        # Restore write access and rerun with trailing backslash on -InstallRoot -> finishes cleanly.
        Set-TestRegistryDenySetValue -SubKey $retryRegSubKey -Rule $retryDenyRule -Deny $false

        $retryUn3 = Invoke-PwshSubprocess -Arguments @(
            "-File", $retryUninstall,
            "-InstallRoot", ($retryRoot + "\"),
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        if ($retryUn3.ExitCode -ne 0) { Write-Host "RETRY UN3 STDOUT: $($retryUn3.Stdout)"; Write-Host "RETRY UN3 STDERR: $($retryUn3.Stderr)" }
        Assert-True ($retryUn3.ExitCode -eq 0) "Final retry uninstall after restoring registry write exits 0"
        Assert-True (-not (Test-Path -LiteralPath $retryRoot)) "Final retry uninstall removed the entire install root"
        $regAfterRetry = Get-RegistryPathSnapshot -SubKey $retryRegSubKey
        Assert-True ($regAfterRetry.Kind -eq [Microsoft.Win32.RegistryValueKind]::ExpandString -and $regAfterRetry.Value -eq "%SystemRoot%\system32") "Final retry uninstall removed Blood bin and preserved REG_EXPAND_SZ"

        # Fresh uninstall against a key with denied SetValue when PATH is already clean still succeeds.
        $roRoot = Join-Path $WorkDir "install-readonly-clean-path"
        $roInst = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg2.ArchivePath,
            "-ChecksumsPath", $pkg2.ChecksumsPath,
            "-InstallRoot", $roRoot,
            "-SkipDoctor",
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        Assert-True ($roInst.ExitCode -eq 0) "Clean-PATH read-only key test install exits 0"
        $rrkClean = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($retryRegSubKey, $true)
        try {
            $rrkClean.SetValue("Path", "%SystemRoot%\system32", [Microsoft.Win32.RegistryValueKind]::ExpandString)
        } finally {
            $rrkClean.Dispose()
        }
        Set-TestRegistryDenySetValue -SubKey $retryRegSubKey -Rule $retryDenyRule -Deny $true
        $roUn = Invoke-PwshSubprocess -Arguments @(
            "-File", (Join-Path $roRoot "uninstall.ps1"),
            "-InstallRoot", $roRoot,
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        Assert-True ($roUn.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $roRoot)) "Uninstall succeeds when SetValue is denied and PATH no longer contains Blood bin"

        # Standalone #3145: fresh install with denied SetValue keeps bin\blood.exe and manifest across retries.
        Set-TestRegistryDenySetValue -SubKey $retryRegSubKey -Rule $retryDenyRule -Deny $false
        $aclOnlyRoot = Join-Path $WorkDir "install-acl-only"
        $aclOnlyInst = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg2.ArchivePath,
            "-ChecksumsPath", $pkg2.ChecksumsPath,
            "-InstallRoot", $aclOnlyRoot,
            "-SkipDoctor",
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        Assert-True ($aclOnlyInst.ExitCode -eq 0) "Standalone ACL test install exits 0"
        Set-TestRegistryDenySetValue -SubKey $retryRegSubKey -Rule $retryDenyRule -Deny $true
        $aclOnlyUn1 = Invoke-PwshSubprocess -Arguments @(
            "-File", (Join-Path $aclOnlyRoot "uninstall.ps1"),
            "-InstallRoot", $aclOnlyRoot,
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        Assert-True ($aclOnlyUn1.ExitCode -ne 0 -and (Test-Path -LiteralPath (Join-Path $aclOnlyRoot "bin\blood.exe")) -and (Test-Path -LiteralPath (Join-Path $aclOnlyRoot ".blood-install-manifest.json"))) "Fresh uninstall with denied SetValue preserves bin\blood.exe and manifest"
        $aclOnlyUn2 = Invoke-PwshSubprocess -Arguments @(
            "-File", (Join-Path $aclOnlyRoot "uninstall.ps1"),
            "-InstallRoot", $aclOnlyRoot,
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        Assert-True ($aclOnlyUn2.ExitCode -ne 0 -and (ConvertTo-NormalizedProcessOutput ($aclOnlyUn2.Stdout + $aclOnlyUn2.Stderr)) -notmatch 'ownership manifest not found') "Repeat uninstall with denied SetValue still reports registry error instead of missing manifest"
        Set-TestRegistryDenySetValue -SubKey $retryRegSubKey -Rule $retryDenyRule -Deny $false
        $aclOnlyUn3 = Invoke-PwshSubprocess -Arguments @(
            "-File", (Join-Path $aclOnlyRoot "uninstall.ps1"),
            "-InstallRoot", $aclOnlyRoot,
            "-EnvRegistrySubKey", $retryRegSubKey
        )
        Assert-True ($aclOnlyUn3.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $aclOnlyRoot)) "Standalone ACL retry after restoring write access removes install root"
        $regAfterAclOnly = Get-RegistryPathSnapshot -SubKey $retryRegSubKey
        Assert-True ($regAfterAclOnly.Kind -eq [Microsoft.Win32.RegistryValueKind]::ExpandString -and $regAfterAclOnly.Value -eq "%SystemRoot%\system32") "Standalone ACL retry removed Blood bin and preserved REG_EXPAND_SZ"

        # Locked manifest held open with FileShare.Read preserves uninstall.ps1 so retry completes cleanly.
        $lmRoot = Join-Path $WorkDir "install-locked-manifest"
        New-Item -ItemType Directory -Force -Path (Join-Path $lmRoot "bin") | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $lmRoot "bin\blood.exe"), "exe")
        Copy-Item -LiteralPath $uninstallScript -Destination (Join-Path $lmRoot "uninstall.ps1")
        $lmManifest = Join-Path $lmRoot ".blood-install-manifest.json"
        [System.IO.File]::WriteAllText($lmManifest, ([ordered]@{
            schema_version = 1; product = "blood"; version = "0.0.1"; path_updated = $false
            owned_files = @("bin\blood.exe", "uninstall.ps1"); owned_dirs = @(); owned_tombstones = @()
        } | ConvertTo-Json -Depth 4))
        $lmStream = [System.IO.File]::Open($lmManifest, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
        try {
            $lmUn1 = Invoke-PwshSubprocess -Arguments @("-File", (Join-Path $lmRoot "uninstall.ps1"), "-NoPathUpdate")
            Assert-True ($lmUn1.ExitCode -eq 0) "Uninstall with delete-locked manifest exits 0 (deferred)"
            Assert-True ((Test-Path -LiteralPath $lmManifest) -and (Test-Path -LiteralPath (Join-Path $lmRoot "uninstall.ps1"))) "Delete-locked manifest preserves both manifest and uninstall.ps1"
        } finally {
            $lmStream.Dispose()
        }
        $lmUn2 = Invoke-PwshSubprocess -Arguments @("-File", (Join-Path $lmRoot "uninstall.ps1"), "-NoPathUpdate")
        Assert-True ($lmUn2.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $lmRoot)) "Retry uninstall after unlocking manifest removes both and install root"

        # Overlapping owned_files, owned_dirs, and owned_tombstones (plus ancestor rejection) against a running blood.exe
        $ovRoot = Join-Path $WorkDir "install-overlap-running"
        $ovInst = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg2.ArchivePath,
            "-ChecksumsPath", $pkg2.ChecksumsPath,
            "-InstallRoot", $ovRoot,
            "-SkipDoctor",
            "-NoPathUpdate"
        )
        Assert-True ($ovInst.ExitCode -eq 0) "Overlap running-exe test install exits 0"
        $ovBlood = Join-Path $ovRoot "bin\blood.exe"
        $ovPtr = Join-Path $ovRoot "share\blood\std-store.current"
        $ovSlotDir = Join-Path $ovRoot "share\blood\$v2Slot"
        $ovManifestPath = Join-Path $ovRoot ".blood-install-manifest.json"
        $ovUninstall = Join-Path $ovRoot "uninstall.ps1"
        $ovSlotRel = "share\blood\$v2Slot"
        $ovSysroot = Join-Path $ovSlotDir "sysroot.k2"
        $ovSysrootBefore = [System.IO.File]::ReadAllText($ovSysroot)
        $ovNestedSentinel = Join-Path $ovSlotDir "k2-std\overlap-sentinel.txt"
        New-Item -ItemType Directory -Force -Path (Join-Path $ovSlotDir "k2-std") | Out-Null
        [System.IO.File]::WriteAllText($ovNestedSentinel, "sentinel")
        $ovOrigManifest = [System.IO.File]::ReadAllText($ovManifestPath) | ConvertFrom-Json
        $ovOrigManifest.owned_files = @(@($ovOrigManifest.owned_files) + @("$ovSlotRel\sysroot.k2"))
        $ovOrigManifest.owned_dirs = @(@($ovOrigManifest.owned_dirs) + @("$ovSlotRel\k2-std"))
        $ovOrigManifest.owned_tombstones = @($ovSlotRel, "$ovSlotRel\sysroot.k2", "share\blood\std-store.current")
        $ovManifestJson = ($ovOrigManifest | ConvertTo-Json -Depth 4)
        [System.IO.File]::WriteAllText($ovManifestPath, $ovManifestJson)
        $ovReady = Join-Path $WorkDir "ov-blood.ready"
        $ovStop = Join-Path $WorkDir "ov-blood.stop"
        $ovPsi = New-Object System.Diagnostics.ProcessStartInfo
        $ovPsi.FileName = $ovBlood
        $ovPsi.Arguments = "--hold-lock `"$ovReady`" `"$ovStop`""
        $ovPsi.WorkingDirectory = $WorkDir
        $ovPsi.UseShellExecute = $false
        $ovPsi.CreateNoWindow = $true
        $retryProc = [System.Diagnostics.Process]::Start($ovPsi)
        for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $ovReady); $w++) { Start-Sleep -Milliseconds 25 }
        Assert-True ((Test-Path -LiteralPath $ovReady) -and (-not $retryProc.HasExited)) "Overlap mock blood.exe is running"

        $ovUn1 = Invoke-PwshSubprocess -Arguments @("-File", $ovUninstall, "-InstallRoot", $ovRoot, "-NoPathUpdate")
        Assert-True ($ovUn1.ExitCode -eq 0) "Uninstall with overlapping owned_files/owned_dirs/owned_tombstones exits 0 while blood.exe runs"
        Assert-True ((Test-Path -LiteralPath $ovPtr) -and (Test-Path -LiteralPath $ovSysroot) -and ([System.IO.File]::ReadAllText($ovSysroot) -eq $ovSysrootBefore) -and (Test-Path -LiteralPath $ovNestedSentinel)) "Overlapping manifest collections preserve std-store.current, slot, and nested k2-std while blood.exe runs"
        Assert-True ((Test-Path -LiteralPath $ovManifestPath) -and (Test-Path -LiteralPath $ovUninstall)) "Overlapping manifest collections preserve manifest and uninstall.ps1 while blood.exe runs"

        # Ancestor owned_dirs entry while blood.exe tombstone is running is refused before touching std-store
        $ovAncObj = [ordered]@{
            schema_version = 1; product = "blood"; version = "0.0.2"; std_store_slot = $v2Slot; path_updated = $false
            owned_files = @("bin\blood.exe", "share\blood\std-store.current", "uninstall.ps1")
            owned_dirs = @("share\blood", $ovSlotRel); owned_tombstones = @("share")
        }
        [System.IO.File]::WriteAllText($ovManifestPath, ($ovAncObj | ConvertTo-Json -Depth 4))
        $ovAncRun = Invoke-PwshSubprocess -Arguments @("-File", $ovUninstall, "-InstallRoot", $ovRoot, "-NoPathUpdate")
        Assert-True ($ovAncRun.ExitCode -ne 0 -and (Test-Path -LiteralPath $ovSysroot) -and (Test-Path -LiteralPath $ovPtr)) "Ancestor owned_dirs/owned_tombstones refused while blood.exe runs without deleting std-store"

        [System.IO.File]::WriteAllText($ovManifestPath, $ovManifestJson)
        [System.IO.File]::WriteAllText($ovStop, "stop")
        $ovExited = $retryProc.WaitForExit(5000)
        if (-not $ovExited) { try { $retryProc.Kill() } catch {} }
        $retryProc.Dispose()
        $retryProc = $null
        Assert-True $ovExited "Overlap mock blood.exe exited cleanly"

        $ovUn2 = Invoke-PwshSubprocess -Arguments @("-File", $ovUninstall, "-InstallRoot", $ovRoot, "-NoPathUpdate")
        Assert-True ($ovUn2.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $ovRoot)) "Retry uninstall with overlapping manifest removes root after blood.exe exits"

        # Running-executable regressions: conflicting bin\blood.exe dir/tombstone roles and executable tombstone in owned_files
        $rcRoot = Join-Path $WorkDir "install-bin-role-conflict"
        $rcRegSubKey = "Software\BloodInstallerRoleConflict-" + [guid]::NewGuid().ToString('N')
        $rcInst = Invoke-PwshSubprocess -Arguments @(
            "-File", $installScript,
            "-ArchivePath", $pkg2.ArchivePath,
            "-ChecksumsPath", $pkg2.ChecksumsPath,
            "-InstallRoot", $rcRoot,
            "-SkipDoctor",
            "-NoPathUpdate"
        )
        Assert-True ($rcInst.ExitCode -eq 0) "Binary role conflict test install exits 0"
        $rcBin = Join-Path $rcRoot "bin"
        $rcBlood = Join-Path $rcBin "blood.exe"
        $rcPtr = Join-Path $rcRoot "share\blood\std-store.current"
        $rcSysroot = Join-Path $rcRoot "share\blood\$v2Slot\sysroot.k2"
        $rcManifestPath = Join-Path $rcRoot ".blood-install-manifest.json"
        $rcUninstall = Join-Path $rcRoot "uninstall.ps1"
        $rcOrigManifest = ConvertFrom-Json -InputObject ([System.IO.File]::ReadAllText($rcManifestPath))
        try {
            $rck = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($rcRegSubKey)
            try {
                $rck.SetValue("Path", "%SystemRoot%\system32;$rcBin", [Microsoft.Win32.RegistryValueKind]::ExpandString)
            } finally {
                $rck.Dispose()
            }
            $rcReady1 = Join-Path $WorkDir "rc-blood1.ready"
            $rcStop1 = Join-Path $WorkDir "rc-blood1.stop"
            $rcPsi1 = New-Object System.Diagnostics.ProcessStartInfo
            $rcPsi1.FileName = $rcBlood
            $rcPsi1.Arguments = "--hold-lock `"$rcReady1`" `"$rcStop1`""
            $rcPsi1.WorkingDirectory = $WorkDir
            $rcPsi1.UseShellExecute = $false
            $rcPsi1.CreateNoWindow = $true
            $retryProc = [System.Diagnostics.Process]::Start($rcPsi1)
            for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $rcReady1); $w++) { Start-Sleep -Milliseconds 25 }
            Assert-True ((Test-Path -LiteralPath $rcReady1) -and (-not $retryProc.HasExited)) "Role conflict mock blood.exe is running"

            foreach ($rcTombs in @(@("bin\blood.exe"), @())) {
                $rcManifestObj = [ordered]@{
                    schema_version = 1; product = "blood"; version = "0.0.2"; std_store_slot = $v2Slot; path_updated = $true
                    owned_files = @("share\blood\std-store.current", "uninstall.ps1")
                    owned_dirs = @("bin\blood.exe", $ovSlotRel)
                    owned_tombstones = $rcTombs
                }
                [System.IO.File]::WriteAllText($rcManifestPath, ($rcManifestObj | ConvertTo-Json -Depth 4))
                $rcRun = Invoke-PwshSubprocess -Arguments @("-File", $rcUninstall, "-InstallRoot", $rcRoot, "-EnvRegistrySubKey", $rcRegSubKey)
                $rcOut = ConvertTo-NormalizedProcessOutput ($rcRun.Stdout + $rcRun.Stderr)
                Assert-True ($rcRun.ExitCode -ne 0 -and ($rcOut -match 'conflicting manifest')) "Conflicting owned_dirs=bin\blood.exe (tombs=$($rcTombs.Count)) is refused while blood.exe runs"
                Assert-True ((Test-Path -LiteralPath $rcBlood) -and (Test-Path -LiteralPath $rcPtr) -and (Test-Path -LiteralPath $rcSysroot) -and (Test-Path -LiteralPath $rcManifestPath) -and (Test-Path -LiteralPath $rcUninstall)) "Conflicting owned_dirs=bin\blood.exe (tombs=$($rcTombs.Count)) preserved running binary, std-store, manifest, and uninstall.ps1"
                $rcSnap = Get-RegistryPathSnapshot -SubKey $rcRegSubKey
                Assert-True ($rcSnap.Value.IndexOf($rcBin, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) "Conflicting owned_dirs=bin\blood.exe (tombs=$($rcTombs.Count)) left seeded isolated PATH untouched"
            }

            [System.IO.File]::WriteAllText($rcStop1, "stop")
            $rcExited1 = $retryProc.WaitForExit(5000)
            if (-not $rcExited1) { try { $retryProc.Kill() } catch {} }
            $retryProc.Dispose()
            $retryProc = $null
            Assert-True $rcExited1 "Role conflict mock blood.exe exited cleanly"

            # Recognized executable tombstone listed in owned_files must not be renamed a second time
            $rcTombName = ".blood.old-20261212T010203456Z.exe"
            $rcTombRel = "bin\$rcTombName"
            $rcTombPath = Join-Path $rcBin $rcTombName
            [System.IO.File]::Move($rcBlood, $rcTombPath)
            $rcBaseFiles = @($rcOrigManifest.owned_files | Where-Object { $_ -ne "bin\blood.exe" })
            $rcBaseDirs = @($rcOrigManifest.owned_dirs)
            $rcTombManifest = [ordered]@{
                schema_version = 1; product = "blood"; version = "0.0.2"; std_store_slot = $v2Slot; path_updated = $true
                owned_files = @(@($rcTombRel) + $rcBaseFiles)
                owned_dirs = $rcBaseDirs
                owned_tombstones = @()
            }
            [System.IO.File]::WriteAllText($rcManifestPath, ($rcTombManifest | ConvertTo-Json -Depth 4))
            $rcReady2 = Join-Path $WorkDir "rc-blood2.ready"
            $rcStop2 = Join-Path $WorkDir "rc-blood2.stop"
            $rcPsi2 = New-Object System.Diagnostics.ProcessStartInfo
            $rcPsi2.FileName = $rcTombPath
            $rcPsi2.Arguments = "--hold-lock `"$rcReady2`" `"$rcStop2`""
            $rcPsi2.WorkingDirectory = $WorkDir
            $rcPsi2.UseShellExecute = $false
            $rcPsi2.CreateNoWindow = $true
            $retryProc = [System.Diagnostics.Process]::Start($rcPsi2)
            for ($w = 0; $w -lt 100 -and -not (Test-Path -LiteralPath $rcReady2); $w++) { Start-Sleep -Milliseconds 25 }
            Assert-True ((Test-Path -LiteralPath $rcReady2) -and (-not $retryProc.HasExited)) "Running executable tombstone mock is running"

            $rcTombUn1 = Invoke-PwshSubprocess -Arguments @("-File", $rcUninstall, "-InstallRoot", $rcRoot, "-EnvRegistrySubKey", $rcRegSubKey)
            Assert-True ($rcTombUn1.ExitCode -eq 0) "Uninstall with running executable tombstone in owned_files exits 0"
            $rcDouble1 = @(Get-ChildItem -LiteralPath $rcBin -Filter "..blood*" -Force -ErrorAction SilentlyContinue)
            Assert-True ((Test-Path -LiteralPath $rcTombPath) -and ($rcDouble1.Count -eq 0)) "Running executable tombstone in owned_files stays at its original name (no double rename)"
            Assert-True ((Test-Path -LiteralPath $rcPtr) -and (Test-Path -LiteralPath $rcSysroot) -and (Test-Path -LiteralPath $rcManifestPath) -and (Test-Path -LiteralPath $rcUninstall)) "Running executable tombstone in owned_files preserves std-store, manifest, and uninstall.ps1 on run 1"

            $rcTombUn2 = Invoke-PwshSubprocess -Arguments @("-File", $rcUninstall, "-InstallRoot", $rcRoot, "-NoPathUpdate")
            Assert-True ($rcTombUn2.ExitCode -eq 0) "Retry uninstall with running executable tombstone in owned_files exits 0"
            $rcDouble2 = @(Get-ChildItem -LiteralPath $rcBin -Filter "..blood*" -Force -ErrorAction SilentlyContinue)
            Assert-True ((Test-Path -LiteralPath $rcTombPath) -and ($rcDouble2.Count -eq 0)) "Retry keeps running executable tombstone at its original name"
            Assert-True ((Test-Path -LiteralPath $rcPtr) -and (Test-Path -LiteralPath $rcSysroot) -and (Test-Path -LiteralPath $rcManifestPath) -and (Test-Path -LiteralPath $rcUninstall)) "Retry preserves std-store, manifest, and uninstall.ps1 while executable tombstone still runs"

            [System.IO.File]::WriteAllText($rcStop2, "stop")
            $rcExited2 = $retryProc.WaitForExit(5000)
            if (-not $rcExited2) { try { $retryProc.Kill() } catch {} }
            $retryProc.Dispose()
            $retryProc = $null
            Assert-True $rcExited2 "Running executable tombstone mock exited cleanly"

            $rcTombUn3 = Invoke-PwshSubprocess -Arguments @("-File", $rcUninstall, "-InstallRoot", $rcRoot, "-NoPathUpdate")
            Assert-True ($rcTombUn3.ExitCode -eq 0 -and -not (Test-Path -LiteralPath $rcRoot)) "Uninstall removes executable tombstone and install root after process exits"
        } finally {
            try { [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($rcRegSubKey, $false) } catch {}
        }
    } finally {
        if ($null -ne $retryProc) {
            if (-not $retryProc.HasExited) { try { $retryProc.Kill() } catch {} }
            $retryProc.Dispose()
        }
        try {
            Set-TestRegistryDenySetValue -SubKey $retryRegSubKey -Rule $retryDenyRule -Deny $false
            [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($retryRegSubKey, $false)
        } catch {}
    }

    $hkcuAfter = Get-RegistryPathSnapshot -SubKey "Environment"
    Assert-True ($hkcuBefore.Exists -eq $hkcuAfter.Exists -and $hkcuBefore.Kind -eq $hkcuAfter.Kind -and $hkcuBefore.Value -eq $hkcuAfter.Value) "Real HKCU\Environment\Path is byte-for-byte untouched"

    Write-Host ""
    Write-Host "ALL $passCount INSTALLER SELF-TESTS PASSED!"
} finally {
    if ($lockProc -and -not $lockProc.HasExited) { try { $lockProc.Kill() } catch {}; $lockProc.Dispose() }
    if ($v2MapProc -and -not $v2MapProc.HasExited) { try { $v2MapProc.Kill() } catch {}; $v2MapProc.Dispose() }
    if ($exclProc -and -not $exclProc.HasExited) { try { $exclProc.Kill() } catch {}; $exclProc.Dispose() }
    try { [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($testRegSubKey, $false) } catch {}
    if ($createdTemp -and (Test-Path -LiteralPath $WorkDir)) {
        try { Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}
    }
}
