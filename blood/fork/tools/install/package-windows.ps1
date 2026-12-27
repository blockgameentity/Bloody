#Requires -Version 5.1
<#
.SYNOPSIS
    Packages built Windows Blood binaries and sealed std-store into a portable release archive.

.DESCRIPTION
    Builds the unified blood-<ver>-windows-<arch>.zip archive and upserts SHA256SUMS.txt:
      LICENSE
      UNICODE-LICENSE.txt
      THIRD-PARTY-NOTICES.md
      README.md
      bin/bdev.exe
      bin/blood.exe
      share/blood/std-store/...
      share/blood/skill/...
      share/blood/migrations/...
      uninstall.ps1

    Matches compiler/drive/cli/resolve.blood's `..\share\blood\std-store` probe so `blood.exe`
    works immediately outside a repository checkout without setting BLOOD_STD_STORE.

.EXAMPLE
    pwsh -File tools/install/package-windows.ps1 `
        -Version 0.0.3 `
        -BloodExe .\blood.exe `
        -BdevExe .\bdev.exe `
        -StdStoreDir .\std-store `
        -OutDir .\dist
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Version,
    [Parameter(Mandatory = $true)]
    [string]$BloodExe,
    [Parameter(Mandatory = $true)]
    [string]$BdevExe,
    [Parameter(Mandatory = $true)]
    [string]$StdStoreDir,
    [string]$OutDir = "dist",
    [string]$LicensePath = "",
    [string]$ReadmePath = "",
    [string]$UninstallScriptPath = "",
    [string]$Arch = "",
    [string]$ShareDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Resolve-CanonicalWindowsArch {
    param([Parameter(Mandatory = $true)][string]$ArchName)
    switch ($ArchName.Trim().ToLowerInvariant()) {
        "x86_64"  { return [pscustomobject]@{ Name = "x86_64";  Machine = [uint16]0x8664 } }
        "amd64"   { return [pscustomobject]@{ Name = "x86_64";  Machine = [uint16]0x8664 } }
        "x64"     { return [pscustomobject]@{ Name = "x86_64";  Machine = [uint16]0x8664 } }
        "arm64"   { return [pscustomobject]@{ Name = "aarch64"; Machine = [uint16]0xAA64 } }
        "aarch64" { return [pscustomobject]@{ Name = "aarch64"; Machine = [uint16]0xAA64 } }
        default   { throw "Unsupported Windows packaging architecture '$ArchName' (expected x64/amd64/x86_64 or arm64/aarch64)." }
    }
}

function Get-HostWindowsCanonicalArch {
    if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64") {
        return "aarch64"
    }
    return "x86_64"
}

function Assert-BloodPe64Executable {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][uint16]$ExpectedMachine,
        [Parameter(Mandatory = $true)][string]$CanonArch
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Missing ${Label}: '$Path'"
    }
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -lt 128) {
        throw "${Label} '$Path' is too small to be a valid PE32+ executable ($($bytes.Length) bytes)."
    }
    if ($bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) {
        throw "${Label} '$Path' missing MZ DOS header."
    }
    $peOff = [System.BitConverter]::ToInt32($bytes, 0x3C)
    if ($peOff -lt 64 -or ($peOff + 26) -gt $bytes.Length) {
        throw "${Label} '$Path' has invalid PE header offset ($peOff)."
    }
    if ($bytes[$peOff] -ne 0x50 -or $bytes[$peOff + 1] -ne 0x45 -or $bytes[$peOff + 2] -ne 0x00 -or $bytes[$peOff + 3] -ne 0x00) {
        throw "${Label} '$Path' missing PE\0\0 signature."
    }
    $machine = [System.BitConverter]::ToUInt16($bytes, $peOff + 4)
    if ($machine -ne $ExpectedMachine) {
        throw "${Label} '$Path' has wrong PE COFF Machine for -Arch '$CanonArch' (expected 0x$($ExpectedMachine.ToString('X4')), got 0x$($machine.ToString('X4')))."
    }
    $optMagic = [System.BitConverter]::ToUInt16($bytes, $peOff + 24)
    if ($optMagic -ne 0x020B) {
        throw "${Label} '$Path' is not PE32+ (expected optional header magic 0x020B, got 0x$($optMagic.ToString('X4')))."
    }
}

function Assert-BloodExeVersionMatches {
    param(
        [Parameter(Mandatory = $true)][string]$BloodExePath,
        [Parameter(Mandatory = $true)][string]$ExpectedVersion,
        [Parameter(Mandatory = $true)][string]$CanonArch
    )

    $hostArch = Get-HostWindowsCanonicalArch
    if ($CanonArch -ne $hostArch) {
        Write-Warning "Skipping live '--version' probe for cross-arch '$CanonArch' binary on '$hostArch' host."
        return
    }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $BloodExePath
    $psi.Arguments = "--version"
    $psi.WorkingDirectory = [System.IO.Path]::GetTempPath()
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    try {
        $outTask = $proc.StandardOutput.ReadToEndAsync()
        $errTask = $proc.StandardError.ReadToEndAsync()
        if (-not $proc.WaitForExit(15000)) {
            try { $proc.Kill() } catch {}
            throw "Version probe '$BloodExePath --version' timed out after 15s."
        }
        [void]$proc.WaitForExit()
        $stdout = $outTask.GetAwaiter().GetResult().Trim()
        $stderr = $errTask.GetAwaiter().GetResult().Trim()
        if ($proc.ExitCode -ne 0) {
            throw "Version probe '$BloodExePath --version' failed (exit $($proc.ExitCode)): $stderr"
        }
        $pattern = "(?:^|\s)" + [regex]::Escape($ExpectedVersion) + "(?:\s|$)"
        if ($stdout -notmatch $pattern) {
            throw "Version mismatch: '$BloodExePath --version' printed '$stdout', which does not contain requested -Version '$ExpectedVersion'."
        }
    } finally {
        $proc.Dispose()
    }
}

function Get-PackageSha256 {
    param([Parameter(Mandatory = $true)][string]$Path)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $fs = [System.IO.File]::OpenRead($Path)
    try {
        $hash = $sha.ComputeHash($fs)
        return ([System.BitConverter]::ToString($hash)).Replace('-', '').ToLowerInvariant()
    } finally {
        $fs.Dispose()
        $sha.Dispose()
    }
}

function Test-StdStoreExcludedPath {
    param([Parameter(Mandatory = $true)][string]$RelPath)
    $parts = $RelPath.Replace('\', '/') -split '/'
    foreach ($seg in $parts) {
        if ($seg.StartsWith('._') -or $seg.Contains('.blood-tmp-')) {
            return $true
        }
    }
    $leaf = $parts[$parts.Length - 1]
    if ($leaf.Equals('.DS_Store', [System.StringComparison]::OrdinalIgnoreCase) -or
        $leaf.Equals('Thumbs.db', [System.StringComparison]::OrdinalIgnoreCase) -or
        $leaf.Equals('desktop.ini', [System.StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }
    if ($leaf -match '^warm(\.exe(\.[^/\\]+)?)?\.pdb$') {
        return $true
    }
    return $false
}

function Add-ZipFileEntry {
    param(
        [Parameter(Mandatory = $true)][System.IO.Compression.ZipArchive]$Archive,
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$EntryName
    )

    $normalizedName = $EntryName.Replace('\', '/').TrimStart('/')
    $entry = $Archive.CreateEntry($normalizedName, [System.IO.Compression.CompressionLevel]::Optimal)
    # Fixed UTC timestamp keeps archive bytes reproducible across builds; K2 proof ticks travel in .blood-proof-mtimes.
    $entry.LastWriteTime = New-Object System.DateTimeOffset(2026, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
    $inStream = [System.IO.File]::OpenRead($SourcePath)
    $outStream = $entry.Open()
    try {
        $inStream.CopyTo($outStream)
    } finally {
        $outStream.Dispose()
        $inStream.Dispose()
    }
}

function Update-ChecksumsFileUpsert {
    param(
        [Parameter(Mandatory = $true)][string]$ChecksumsPath,
        [Parameter(Mandatory = $true)][string]$ArchiveName,
        [Parameter(Mandatory = $true)][string]$Sha256
    )

    $entries = New-Object 'System.Collections.Generic.Dictionary[string,string]'([System.StringComparer]::OrdinalIgnoreCase)
    $canonicalNames = New-Object 'System.Collections.Generic.Dictionary[string,string]'([System.StringComparer]::OrdinalIgnoreCase)

    if (Test-Path -LiteralPath $ChecksumsPath) {
        $existing = [System.IO.File]::ReadAllText($ChecksumsPath)
        foreach ($rawLine in ($existing -split "`r?`n")) {
            $line = $rawLine.Trim()
            if ($line.Length -eq 0 -or $line.StartsWith('#')) { continue }
            if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
                $d = $Matches[1].ToLowerInvariant()
                $name = $Matches[2].Trim()
                $entries[$name] = $d
                $canonicalNames[$name] = $name
            }
        }
    }

    $entries[$ArchiveName] = $Sha256.ToLowerInvariant()
    $canonicalNames[$ArchiveName] = $ArchiveName

    $names = New-Object 'System.Collections.Generic.List[string]'
    foreach ($k in $canonicalNames.Values) {
        $names.Add($k)
    }
    $names.Sort([System.StringComparer]::Ordinal)

    $lines = New-Object 'System.Collections.Generic.List[string]'
    foreach ($n in $names) {
        $lines.Add("$($entries[$n])  $n")
    }
    $body = ($lines -join "`n") + "`n"

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $tmp = "$ChecksumsPath.tmp-$([guid]::NewGuid().ToString('N'))"
    [System.IO.File]::WriteAllText($tmp, $body, $utf8NoBom)
    try {
        if (Test-Path -LiteralPath $ChecksumsPath) {
            $bak = "$ChecksumsPath.bak-$([guid]::NewGuid().ToString('N'))"
            [System.IO.File]::Replace($tmp, $ChecksumsPath, $bak, $true)
            if (Test-Path -LiteralPath $bak) {
                Remove-Item -LiteralPath $bak -Force -ErrorAction SilentlyContinue
            }
        } else {
            [System.IO.File]::Move($tmp, $ChecksumsPath)
        }
    } catch {
        if (Test-Path -LiteralPath $tmp) {
            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
        }
        throw
    }
}

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "../.."))
if ([string]::IsNullOrWhiteSpace($LicensePath)) {
    $LicensePath = Join-Path $repoRoot "LICENSE"
}
if ([string]::IsNullOrWhiteSpace($ReadmePath)) {
    $ReadmePath = Join-Path $repoRoot "README.md"
}
if ([string]::IsNullOrWhiteSpace($UninstallScriptPath)) {
    $UninstallScriptPath = Join-Path $PSScriptRoot "uninstall.ps1"
}

$cleanVersion = $Version.Trim().TrimStart('v')
if ([string]::IsNullOrWhiteSpace($cleanVersion)) {
    throw "Version must not be empty."
}

$effectiveArch = if ([string]::IsNullOrWhiteSpace($Arch)) { Get-HostWindowsCanonicalArch } else { $Arch }
$archSpec = Resolve-CanonicalWindowsArch -ArchName $effectiveArch
$canonArch = $archSpec.Name
$expectedMachine = $archSpec.Machine

$bloodFull = [System.IO.Path]::GetFullPath($BloodExe)
$bdevFull = [System.IO.Path]::GetFullPath($BdevExe)
$stdStoreFull = [System.IO.Path]::GetFullPath($StdStoreDir)
$licenseFull = [System.IO.Path]::GetFullPath($LicensePath)
$thirdPartyFull = Join-Path $repoRoot "THIRD-PARTY-NOTICES.md"
$readmeFull = [System.IO.Path]::GetFullPath($ReadmePath)
$uninstallFull = [System.IO.Path]::GetFullPath($UninstallScriptPath)
$outDirFull = [System.IO.Path]::GetFullPath($OutDir)

Assert-BloodPe64Executable -Path $bloodFull -Label "blood.exe" -ExpectedMachine $expectedMachine -CanonArch $canonArch
Assert-BloodPe64Executable -Path $bdevFull -Label "bdev.exe" -ExpectedMachine $expectedMachine -CanonArch $canonArch
Assert-BloodExeVersionMatches -BloodExePath $bloodFull -ExpectedVersion $cleanVersion -CanonArch $canonArch

# A K2 sysroot (`blood build --std-store`): the `sysroot.k2` manifest, written last, names the
# sealed `k2-std\<key>\std.pack` bundle the compiler mounts. Both must be present and non-empty.
$k2Manifest = Join-Path $stdStoreFull "sysroot.k2"
if (-not (Test-Path -LiteralPath $k2Manifest -PathType Leaf) -or (Get-Item -LiteralPath $k2Manifest -Force).Length -eq 0) {
    throw "Invalid std-store directory '$stdStoreFull': missing K2 sysroot manifest sysroot.k2."
}
$k2StdDir = Join-Path $stdStoreFull "k2-std"
$k2Packs = @(if (Test-Path -LiteralPath $k2StdDir -PathType Container) {
    Get-ChildItem -LiteralPath $k2StdDir -Directory -Force | Where-Object { $_.Name -match '^[0-9a-fA-F]+$' } | ForEach-Object {
        Get-Item -LiteralPath (Join-Path $_.FullName "std.pack") -Force -ErrorAction SilentlyContinue
    } | Where-Object { $null -ne $_ -and -not $_.PSIsContainer }
})
if (@($k2Packs | Where-Object { $_.Length -le 0 }).Count -gt 0) {
    throw "Invalid std-store directory '$stdStoreFull': empty sealed k2-std\<key>\std.pack."
}
if ($k2Packs.Count -eq 0) {
    throw "Invalid std-store directory '$stdStoreFull': missing sealed k2-std\<key>\std.pack."
}
if (-not (Test-Path -LiteralPath $licenseFull)) {
    throw "Missing LICENSE file: '$licenseFull'"
}
if (-not (Test-Path -LiteralPath $thirdPartyFull -PathType Leaf) -or ((Get-Item -LiteralPath $thirdPartyFull -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
    throw "Missing or invalid THIRD-PARTY-NOTICES.md file: '$thirdPartyFull'"
}
if (-not (Test-Path -LiteralPath $readmeFull)) {
    throw "Missing README.md file: '$readmeFull'"
}
if (-not (Test-Path -LiteralPath $uninstallFull)) {
    throw "Missing uninstall.ps1 script: '$uninstallFull'"
}

New-Item -ItemType Directory -Force -Path $outDirFull | Out-Null

$archiveName = "blood-$cleanVersion-windows-$canonArch.zip"
$archivePath = Join-Path $outDirFull $archiveName
$tempArchive = "$archivePath.tmp-$([guid]::NewGuid().ToString('N'))"

# Collect all archive entries (filtering OS metadata, temp files, and warm .pdb leaks)
# and sort strictly with StringComparer.Ordinal so archive bytes are deterministic across locales.
$stdPrefixLen = $stdStoreFull.TrimEnd('\').Length + 1
$entryMap = New-Object 'System.Collections.Generic.Dictionary[string,string]'([System.StringComparer]::Ordinal)
$entryMap["LICENSE"] = $licenseFull
$entryMap["UNICODE-LICENSE.txt"] = Join-Path $repoRoot "UNICODE-LICENSE.txt"
$entryMap["THIRD-PARTY-NOTICES.md"] = $thirdPartyFull
$entryMap["README.md"] = $readmeFull
$entryMap["bin/bdev.exe"] = $bdevFull
$entryMap["bin/blood.exe"] = $bloodFull
$entryMap["uninstall.ps1"] = $uninstallFull

$stdFileCount = 0
foreach ($sf in @(Get-ChildItem -LiteralPath $stdStoreFull -Recurse -File -Force)) {
    $rel = $sf.FullName.Substring($stdPrefixLen).Replace('\', '/')
    if (Test-StdStoreExcludedPath -RelPath $rel) { continue }
    $entryMap["share/blood/std-store/$rel"] = $sf.FullName
    $stdFileCount++
}

if ($stdFileCount -eq 0) {
    throw "std-store directory '$stdStoreFull' contains no packageable files."
}

if (-not [string]::IsNullOrWhiteSpace($ShareDir)) {
    $shareFull = [System.IO.Path]::GetFullPath($ShareDir)
    if (-not (Test-Path -LiteralPath $shareFull -PathType Container)) {
        throw "Missing share directory: '$shareFull'"
    }
    $shareRoot = [System.IO.Path]::GetPathRoot($shareFull)
    $shareRootTrim = $shareRoot.TrimEnd('\', '/')
    $anc = [System.IO.Path]::GetDirectoryName($shareFull.TrimEnd('\', '/'))
    while (-not [string]::IsNullOrEmpty($anc)) {
        $ancTrim = $anc.TrimEnd('\', '/')
        if ([string]::IsNullOrEmpty($ancTrim) -or $ancTrim.Equals($shareRootTrim, [System.StringComparison]::OrdinalIgnoreCase)) { break }
        if ((Get-Item -LiteralPath $ancTrim -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
            throw "Refusing reparse point in ShareDir path: '$ancTrim'"
        }
        $anc = [System.IO.Path]::GetDirectoryName($ancTrim)
    }
    $shareRootItem = Get-Item -LiteralPath $shareFull -Force
    if (($shareRootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Share directory '$shareFull' must not be a reparse point."
    }
    $sharePrefixLen = $shareFull.TrimEnd('\', '/').Length + 1
    $shareQueue = New-Object 'System.Collections.Generic.Queue[string]'
    $shareQueue.Enqueue($shareFull)
    while ($shareQueue.Count -gt 0) {
        $curDir = $shareQueue.Dequeue()
        foreach ($item in @(Get-ChildItem -LiteralPath $curDir -Force | Sort-Object Name)) {
            if ([bool]($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) {
                throw "Refusing reparse point inside ShareDir: '$($item.FullName)'"
            }
            if ($item.PSIsContainer) {
                $shareQueue.Enqueue($item.FullName)
                continue
            }
            $rel = $item.FullName.Substring($sharePrefixLen).Replace('\', '/')
            if ($rel.Equals("std-store", [System.StringComparison]::OrdinalIgnoreCase) -or $rel.StartsWith("std-store/", [System.StringComparison]::OrdinalIgnoreCase)) {
                continue
            }
            if (Test-StdStoreExcludedPath -RelPath $rel) { continue }
            $entryKey = "share/blood/$rel"
            if ($entryMap.ContainsKey($entryKey)) {
                throw "Duplicate archive entry '$entryKey' from ShareDir '$shareFull'."
            }
            $entryMap[$entryKey] = $item.FullName
        }
    }
}

$proofMetaName = ".blood-proof-mtimes"
$sortedEntryNames = New-Object 'System.Collections.Generic.List[string]'
foreach ($k in $entryMap.Keys) {
    $sortedEntryNames.Add($k)
}
$sortedEntryNames.Add($proofMetaName)
$sortedEntryNames.Sort([System.StringComparer]::Ordinal)

# Stream exact UTC 100ns ticks for K2 proof files only, in ordinal ZIP order.
$proofTickStream = New-Object System.IO.MemoryStream
$proofTickWriter = New-Object System.IO.BinaryWriter($proofTickStream)
foreach ($entryName in $sortedEntryNames) {
    if ($entryName -eq $proofMetaName -or $entryName -notmatch '^share/blood/std-store/k2-std/[0-9a-fA-F]+/proofs/') { continue }
    $proofTickWriter.Write([long][System.IO.File]::GetLastWriteTimeUtc($entryMap[$entryName]).Ticks)
}
$proofTickWriter.Flush()
$proofMetaBytes = $proofTickStream.ToArray()
$proofTickWriter.Dispose()

$fsZip = [System.IO.File]::Open($tempArchive, [System.IO.FileMode]::Create, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
try {
    $zip = New-Object System.IO.Compression.ZipArchive($fsZip, [System.IO.Compression.ZipArchiveMode]::Create, $true)
    try {
        foreach ($entryName in $sortedEntryNames) {
            if ($entryName -eq $proofMetaName) {
                $metaEntry = $zip.CreateEntry($proofMetaName, [System.IO.Compression.CompressionLevel]::Optimal)
                $metaEntry.LastWriteTime = New-Object System.DateTimeOffset(2026, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
                $metaOut = $metaEntry.Open()
                try { $metaOut.Write($proofMetaBytes, 0, $proofMetaBytes.Length) } finally { $metaOut.Dispose() }
            } else {
                Add-ZipFileEntry -Archive $zip -SourcePath $entryMap[$entryName] -EntryName $entryName
            }
        }
    } finally {
        $zip.Dispose()
    }
    $fsZip.Flush($true)
} catch {
    $fsZip.Dispose()
    if (Test-Path -LiteralPath $tempArchive) {
        Remove-Item -LiteralPath $tempArchive -Force -ErrorAction SilentlyContinue
    }
    throw
} finally {
    $fsZip.Dispose()
}

if (Test-Path -LiteralPath $archivePath) {
    Remove-Item -LiteralPath $archivePath -Force
}
[System.IO.File]::Move($tempArchive, $archivePath)

$sha256 = Get-PackageSha256 -Path $archivePath
$checksumsPath = Join-Path $outDirFull "SHA256SUMS.txt"
Update-ChecksumsFileUpsert -ChecksumsPath $checksumsPath -ArchiveName $archiveName -Sha256 $sha256

$sizeBytes = (Get-Item -LiteralPath $archivePath).Length
Write-Host "Packaged: $archivePath ($sizeBytes bytes, $($entryMap.Count) files)"
Write-Host "SHA-256:  $sha256"
Write-Host "Checksums: $checksumsPath"

return [pscustomobject]@{
    Version       = $cleanVersion
    Arch          = $canonArch
    ArchivePath   = $archivePath
    ArchiveName   = $archiveName
    SizeBytes     = $sizeBytes
    Sha256        = $sha256
    ChecksumsPath = $checksumsPath
}
