#Requires -Version 5.1
<#
.SYNOPSIS
    Per-user, zero-UAC Windows uninstaller for Blood.

.DESCRIPTION
    Removes only files and directories recorded in .blood-install-manifest.json
    (plus stale tombstones and empty owned parent directories) and removes the
    Blood bin entry from HKCU\Environment\Path while preserving REG_EXPAND_SZ
    and broadcasting WM_SETTINGCHANGE("Environment").

    Preserves %LOCALAPPDATA%\blood (caches, toolchain probes, keys) unless
    -PurgeCache is explicitly passed.

.EXAMPLE
    pwsh -File "%LOCALAPPDATA%\Programs\Blood\uninstall.ps1"

.EXAMPLE
    pwsh -File tools/install/uninstall.ps1 -InstallRoot C:\tmp\blood-test -NoPathUpdate
#>
[CmdletBinding()]
param(
    [string]$InstallRoot = "",
    [switch]$NoPathUpdate,
    [switch]$PurgeCache,
    [string]$EnvRegistrySubKey = "Environment"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Pure helpers (safe to unit-test by dot-sourcing tools/install/uninstall.ps1)
# ---------------------------------------------------------------------------

function Remove-BloodTrailingSeparators {
    <#
    .SYNOPSIS
        Trims trailing backslashes from a normalized Windows path while keeping the
        rooted separator on both X:\ and \\?\X:\ drive roots.
    #>
    param([AllowNull()][AllowEmptyString()][string]$Path)

    if ([string]::IsNullOrEmpty($Path) -or -not $Path.EndsWith('\')) { return $Path }
    $trimmed = $Path.TrimEnd('\')
    if ($trimmed -match '^(?:\\\\\?\\)?[A-Za-z]:$') { return $trimmed + '\' }
    if ([string]::IsNullOrEmpty($trimmed)) { return $Path }
    return $trimmed
}

function Normalize-BloodUninstallPathSegment {
    param([string]$Segment)
    if ($null -eq $Segment) { return "" }
    $s = $Segment.Trim()
    if ($s.Length -ge 2 -and $s.StartsWith('"') -and $s.EndsWith('"')) {
        $s = $s.Substring(1, $s.Length - 2).Trim()
    }
    if ($s.Length -eq 0) { return "" }
    $s = $s.Replace('/', '\')
    return Remove-BloodTrailingSeparators -Path $s
}

function Remove-BloodUserPathEntry {
    <#
    .SYNOPSIS
        Pure user PATH entry removal matching raw or expanded forms case-insensitively
        while preserving every remaining %VAR% entry verbatim.
    #>
    param(
        [AllowEmptyString()]
        [string]$RawPath,
        [Parameter(Mandatory = $true)]
        [string[]]$EntriesToRemove
    )

    $targets = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($e in $EntriesToRemove) {
        if ([string]::IsNullOrWhiteSpace($e)) { continue }
        $nr = Normalize-BloodUninstallPathSegment $e
        if ($nr.Length -gt 0) { [void]$targets.Add($nr) }
        $ne = Normalize-BloodUninstallPathSegment ([System.Environment]::ExpandEnvironmentVariables($nr))
        if ($ne.Length -gt 0) { [void]$targets.Add($ne) }
    }

    $kept = New-Object System.Collections.Generic.List[string]
    $removed = $false

    if (-not [string]::IsNullOrEmpty($RawPath)) {
        foreach ($piece in ($RawPath -split ';')) {
            $trimmed = $piece.Trim()
            if ($trimmed.Length -eq 0) { continue }
            $normRaw = Normalize-BloodUninstallPathSegment $trimmed
            $normExp = Normalize-BloodUninstallPathSegment ([System.Environment]::ExpandEnvironmentVariables($trimmed))
            if ($targets.Contains($normRaw) -or $targets.Contains($normExp)) {
                $removed = $true
                continue
            }
            $kept.Add($trimmed)
        }
    }

    return [pscustomobject]@{
        Changed  = $removed
        NewValue = ($kept -join ';')
    }
}

function Test-BloodPathInsideRoot {
    param(
        [Parameter(Mandatory = $true)][string]$RootFull,
        [Parameter(Mandatory = $true)][string]$RelativePath
    )

    if ([string]::IsNullOrWhiteSpace($RelativePath)) { return $false }
    $rel = $RelativePath.Replace('/', '\')
    if ($rel.StartsWith('\') -or $rel.Contains(':')) { return $false }
    $rootWithSep = $RootFull.TrimEnd('\') + '\'
    $candidate = [System.IO.Path]::GetFullPath((Join-Path $RootFull $rel))
    return $candidate.StartsWith($rootWithSep, [System.StringComparison]::OrdinalIgnoreCase)
}

function ConvertTo-BloodExtendedPath {
    <#
    .SYNOPSIS
        Returns the Win32 extended-length form (\\?\ or \\?\UNC\) of an absolute
        Windows drive or UNC path so .NET Framework / Windows PowerShell 5.1 APIs can
        access paths deeper than MAX_PATH without requiring LongPathsEnabled.
        Leaves extended, device, relative, missing, and non-Windows paths unchanged.
    #>
    param([AllowNull()][AllowEmptyString()][string]$Path)

    if ([string]::IsNullOrEmpty($Path)) { return $Path }
    if ($Path.StartsWith('\\?\')) { return $Path }
    if ($Path.StartsWith('\\.\')) { return $Path }
    if ($Path.StartsWith('\\')) { return '\\?\UNC\' + $Path.Substring(2) }
    if ($Path.Length -ge 3 -and [char]::IsLetter($Path[0]) -and $Path[1] -eq ':' -and $Path[2] -eq '\') {
        return '\\?\' + $Path
    }
    return $Path
}

function Get-BloodNormalizedExtendedPath {
    <#
    .SYNOPSIS
        Normalizes an absolute path to extended-length form and trims trailing
        separators except on a drive root (\\?\X:\), which keeps its rooted
        separator for attribute checks. Pure path normalization; no filesystem access.
    #>
    param([AllowNull()][AllowEmptyString()][string]$Path)

    if ([string]::IsNullOrEmpty($Path)) { return $Path }
    $ext = if ($Path.StartsWith('\\?\') -or $Path.StartsWith('\\.\')) {
        $Path
    } else {
        ConvertTo-BloodExtendedPath -Path ([System.IO.Path]::GetFullPath($Path))
    }
    return Remove-BloodTrailingSeparators -Path $ext
}

function Resolve-BloodUninstallFileSystemPath {
    <#
    .SYNOPSIS
        Resolves a filesystem path against PowerShell's current location rather
        than the process working directory, allowing paths that
        do not exist yet and rejecting non-FileSystem PowerShell providers.
        Matches Resolve-BloodFileSystemPath in install.ps1 because
        uninstall.ps1 is distributed standalone.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [string]$ParameterName = "Path"
    )

    if ($Path.StartsWith('\\?\', [System.StringComparison]::Ordinal) -or $Path.StartsWith('\\.\', [System.StringComparison]::Ordinal)) {
        return $Path
    }
    if ($Path.StartsWith('\\', [System.StringComparison]::Ordinal) -or $Path.StartsWith('//', [System.StringComparison]::Ordinal)) {
        try {
            return [System.IO.Path]::GetFullPath($Path)
        } catch {
            throw "Invalid -$ParameterName '$Path': $($_.Exception.Message)"
        }
    }
    $provider = $null
    $drive = $null
    try {
        $resolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path, [ref]$provider, [ref]$drive)
    } catch {
        $ex = $_.Exception
        $isDriveMissing = $false
        while ($null -ne $ex) {
            if ($ex -is [System.Management.Automation.DriveNotFoundException]) {
                $isDriveMissing = $true
                break
            }
            $ex = $ex.InnerException
        }
        if ($isDriveMissing -and $Path -match '\A[A-Za-z]:[\\/]') {
            try {
                return [System.IO.Path]::GetFullPath($Path)
            } catch {
                throw "Invalid -$ParameterName '$Path': $($_.Exception.Message)"
            }
        }
        throw "Invalid -$ParameterName '$Path': $($_.Exception.Message)"
    }
    if ($null -eq $provider -or $provider.Name -ne "FileSystem") {
        $providerName = if ($null -ne $provider) { $provider.Name } else { "unknown" }
        throw "Invalid -$ParameterName '$Path': resolves to PowerShell provider '$providerName', expected 'FileSystem'."
    }
    if ([string]::IsNullOrWhiteSpace($resolved)) {
        throw "Invalid -$ParameterName '$Path': resolved to an empty filesystem path."
    }
    if ($resolved.StartsWith('\\?\', [System.StringComparison]::Ordinal) -or $resolved.StartsWith('\\.\', [System.StringComparison]::Ordinal)) {
        return $resolved
    }
    try {
        return [System.IO.Path]::GetFullPath($resolved)
    } catch {
        throw "Invalid -$ParameterName '$Path': $($_.Exception.Message)"
    }
}

function Get-BloodAttributesOrNull {
    <#
    .SYNOPSIS
        Returns GetAttributes for a rooted path, or $null when the path does not exist.
        Re-throws every other filesystem error (for example access denied) unchanged.
    #>
    param([Parameter(Mandatory = $true)][string]$Path)

    try {
        return [System.IO.File]::GetAttributes($Path)
    } catch {
        $ex = $_.Exception
        while ($null -ne $ex) {
            if ($ex -is [System.IO.FileNotFoundException] -or $ex -is [System.IO.DirectoryNotFoundException]) {
                return $null
            }
            $ex = $ex.InnerException
        }
        throw
    }
}

function Get-BloodOwnedPathChain {
    <#
    .SYNOPSIS
        Pure path construction for owned-root cleanup: normalizes Root and Path to
        extended form (keeping drive roots rooted), verifies Path is strictly inside
        Root, and returns rooted ancestors with single-separator child joins.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Path
    )

    $rootExt = Get-BloodNormalizedExtendedPath -Path $Root
    $pathExt = Get-BloodNormalizedExtendedPath -Path $Path
    if ([string]::IsNullOrEmpty($rootExt)) {
        throw "Refusing recursive cleanup: invalid owned root '$Root'."
    }
    $rootPrefix = if ($rootExt.EndsWith('\')) { $rootExt } else { $rootExt + '\' }
    if (-not $pathExt.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing recursive cleanup outside owned root '$Root': '$Path'."
    }
    $rel = $pathExt.Substring($rootPrefix.Length)
    if ([string]::IsNullOrEmpty($rel)) {
        throw "Refusing recursive cleanup of the owned root itself: '$Root'."
    }
    $segments = $rel.Split('\')
    $ancestors = New-Object System.Collections.Generic.List[string]
    $ancestors.Add($rootExt)
    $current = $rootExt
    for ($i = 0; $i -lt $segments.Length - 1; $i++) {
        $seg = $segments[$i]
        if ([string]::IsNullOrEmpty($seg) -or $seg -eq '.' -or $seg -eq '..') {
            throw "Refusing recursive cleanup with invalid path component in '$Path'."
        }
        $current = if ($current.EndsWith('\')) { $current + $seg } else { $current + '\' + $seg }
        $ancestors.Add($current)
    }
    return [pscustomobject]@{
        RootPath     = $rootExt
        FullPath     = $pathExt
        RelativePath = $rel
        Ancestors    = @($ancestors)
    }
}

function Assert-BloodOwnedPathChainSafe {
    <#
    .SYNOPSIS
        Validates that Path is strictly inside Root and that Root and every
        intermediate directory before Path is not a reparse point. Uses the
        rooted extended-length chain from Get-BloodOwnedPathChain so drive roots
        and paths beyond MAX_PATH are inspected correctly under PS 5.1.
        Throws (fails closed) before any destructive operation.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Path
    )

    $chain = Get-BloodOwnedPathChain -Root $Root -Path $Path
    foreach ($ancestor in $chain.Ancestors) {
        $attrs = Get-BloodAttributesOrNull -Path $ancestor
        if ($null -eq $attrs) { return }
        if (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Refusing recursive cleanup through reparse point '$ancestor'."
        }
    }
}

function Assert-BloodSupportedInstallRoot {
    <#
    .SYNOPSIS
        Rejects an existing installation root that is itself a reparse point
        (junction, symlink, mount point) before any install or uninstall mutation.
        A missing root is allowed; reparse points at/below the root are rejected
        separately by Assert-BloodOwnedPathChainSafe before recursive cleanup.
    #>
    param([Parameter(Mandatory = $true)][string]$Root)

    $rootExt = Get-BloodNormalizedExtendedPath -Path $Root
    if ([string]::IsNullOrEmpty($rootExt)) { return }
    $attrs = Get-BloodAttributesOrNull -Path $rootExt
    if ($null -eq $attrs) { return }
    if (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to use installation root '$Root': it is a reparse point (junction or symlink), which is not supported."
    }
}

function Assert-BloodDestinationPathChainSafe {
    <#
    .SYNOPSIS
        Rejects a destination path when Root, any intermediate ancestor, or (with
        -IncludePath) the destination itself is a reparse point. Fails closed before
        install/uninstall mutation. Missing paths are allowed.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$IncludePath
    )

    $chain = Get-BloodOwnedPathChain -Root $Root -Path $Path
    $candidates = New-Object System.Collections.Generic.List[string]
    foreach ($ancestor in $chain.Ancestors) { $candidates.Add($ancestor) }
    if ($IncludePath) { $candidates.Add($chain.FullPath) }
    foreach ($candidate in $candidates) {
        $attrs = Get-BloodAttributesOrNull -Path $candidate
        if ($null -eq $attrs) { return }
        if (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Refusing to use destination '$Path': '$candidate' is a reparse point (junction or symlink), which is not supported."
        }
    }
}

function ConvertTo-BloodManifestEntries {
    <#
    .SYNOPSIS
        Validates, normalizes, and deduplicates a single manifest path list
        (owned_files, owned_dirs, or owned_tombstones) strictly inside Root.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)]$Manifest,
        [Parameter(Mandatory = $true)][string]$PropertyName
    )

    $rootNorm = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath($Root))
    $rootPrefix = if ($rootNorm.EndsWith('\')) { $rootNorm } else { $rootNorm + '\' }
    $items = New-Object System.Collections.Generic.List[object]
    $seen = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    $prop = $Manifest.PSObject.Properties[$PropertyName]
    if ($null -eq $prop) { return @() }
    foreach ($entry in @($prop.Value)) {
        if ($null -eq $entry -or $entry -isnot [string]) {
            throw "Refusing unsafe manifest $PropertyName entry: '$entry'"
        }
        $relStr = $entry.Replace('/', '\')
        if ([string]::IsNullOrWhiteSpace($relStr) -or -not (Test-BloodPathInsideRoot -RootFull $rootNorm -RelativePath $relStr)) {
            throw "Refusing unsafe manifest $PropertyName entry: '$entry'"
        }
        foreach ($seg in $relStr.Split('\')) {
            if ($seg.Length -gt 0 -and (
                $seg.EndsWith('.', [System.StringComparison]::Ordinal) -or
                $seg.EndsWith(' ', [System.StringComparison]::Ordinal))) {
                throw "Refusing unsafe manifest $PropertyName entry: '$entry'"
            }
        }
        $full = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath((Join-Path $rootNorm $relStr)))
        if (-not $full.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or $full.Length -le $rootPrefix.Length) {
            throw "Refusing unsafe manifest $PropertyName entry: '$entry'"
        }
        $fullAgain = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath($full))
        if (-not $fullAgain.Equals($full, [System.StringComparison]::Ordinal)) {
            throw "Refusing unsafe manifest $PropertyName entry: '$entry'"
        }
        $relNorm = $full.Substring($rootPrefix.Length)
        if ($seen.Add($relNorm)) {
            $items.Add([pscustomobject]@{
                Raw     = $relStr
                Full    = $full
                RelNorm = $relNorm
                Ext     = ConvertTo-BloodExtendedPath -Path $full
            })
        }
    }
    return $items.ToArray()
}

function Assert-BloodManifestDestinationsSafe {
    <#
    .SYNOPSIS
        Preflights bin, share\blood, manifest-owned destinations and the recorded
        std-store slot before any install or uninstall mutation. Rejects missing-safe
        containment, unsafe manifest entries, and reparse points on destination paths
        or their ancestors.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [AllowNull()]$Manifest,
        [switch]$ReturnEntries
    )

    $rootNorm = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath($Root))
    foreach ($relDir in @("bin", "share", "share\blood")) {
        $fullDir = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath((Join-Path $rootNorm $relDir)))
        Assert-BloodDestinationPathChainSafe -Root $rootNorm -Path $fullDir -IncludePath
    }
    $normalizedEntries = @{
        owned_files      = @()
        owned_dirs       = @()
        owned_tombstones = @()
    }
    if ($null -eq $Manifest) {
        if ($ReturnEntries) { return $normalizedEntries }
        return
    }
    foreach ($propName in @("owned_files", "owned_dirs", "owned_tombstones")) {
        $entries = @(ConvertTo-BloodManifestEntries -Root $rootNorm -Manifest $Manifest -PropertyName $propName)
        foreach ($entry in $entries) {
            Assert-BloodDestinationPathChainSafe -Root $rootNorm -Path $entry.Full
        }
        $normalizedEntries[$propName] = $entries
    }
    $slotProp = $Manifest.PSObject.Properties['std_store_slot']
    if ($null -ne $slotProp) {
        if ($null -eq $slotProp.Value -or $slotProp.Value -isnot [string]) {
            throw "Refusing unsafe manifest std_store_slot entry: '$($slotProp.Value)'"
        }
        $slotRaw = $slotProp.Value
        if ($slotRaw.Length -eq 0) {
            if ($ReturnEntries) { return $normalizedEntries }
            return
        }
        $invalidChars = [System.IO.Path]::GetInvalidFileNameChars()
        if (-not $slotRaw.Equals($slotRaw.Trim(), [System.StringComparison]::Ordinal) -or
            $slotRaw -eq "." -or
            $slotRaw -eq ".." -or
            $slotRaw.EndsWith('.', [System.StringComparison]::Ordinal) -or
            $slotRaw.Equals("std-store.current", [System.StringComparison]::OrdinalIgnoreCase) -or
            $slotRaw.Contains('\') -or
            $slotRaw.Contains('/') -or
            $slotRaw.Contains(':') -or
            $slotRaw.IndexOfAny($invalidChars) -ge 0) {
            throw "Refusing unsafe manifest std_store_slot entry: '$slotRaw'"
        }
        $slotRel = "share\blood\$slotRaw"
        if (-not (Test-BloodPathInsideRoot -RootFull $rootNorm -RelativePath $slotRel)) {
            throw "Refusing unsafe manifest std_store_slot entry: '$slotRaw'"
        }
        $shareBloodFull = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath((Join-Path $rootNorm "share\blood")))
        $slotFull = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath((Join-Path $shareBloodFull $slotRaw)))
        $slotParent = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetDirectoryName($slotFull))
        $slotNormLeaf = [System.IO.Path]::GetFileName($slotFull)
        if ([string]::IsNullOrEmpty($slotParent) -or
            [string]::IsNullOrEmpty($slotNormLeaf) -or
            -not $slotParent.Equals($shareBloodFull, [System.StringComparison]::OrdinalIgnoreCase) -or
            -not $slotNormLeaf.Equals($slotRaw, [System.StringComparison]::Ordinal)) {
            throw "Refusing unsafe manifest std_store_slot entry: '$slotRaw'"
        }
        Assert-BloodDestinationPathChainSafe -Root $rootNorm -Path $slotFull
    }
    if ($ReturnEntries) { return $normalizedEntries }
}

function Remove-BloodPathForce {
    <#
    .SYNOPSIS
        Removes an owned file or directory tree, including paths deeper than MAX_PATH
        under Windows PowerShell 5.1. Refuses (fails closed, no changes) when Path is
        outside Root or when Root or any intermediate ancestor before Path is a reparse
        point. Unlinks junctions/reparse points at or below Path instead of traversing
        them, treats missing paths as a no-op, clears ReadOnly attributes, and lets
        locked-file errors propagate so callers keep their defer/reap semantics.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [AllowNull()][AllowEmptyString()][string]$Path
    )

    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    Assert-BloodOwnedPathChainSafe -Root $Root -Path $Path
    $ext = Get-BloodNormalizedExtendedPath -Path $Path
    if ([System.IO.Directory]::Exists($ext)) {
        $attrs = [System.IO.File]::GetAttributes($ext)
        if (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            [System.IO.Directory]::Delete($ext, $false)
            return
        }
        foreach ($child in [System.IO.Directory]::GetFileSystemEntries($ext)) {
            $childExt = if ($child.StartsWith('\\?\')) { $child } else { ConvertTo-BloodExtendedPath -Path $child }
            $childAttrs = [System.IO.File]::GetAttributes($childExt)
            if (($childAttrs -band [System.IO.FileAttributes]::Directory) -ne 0) {
                if (($childAttrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                    [System.IO.Directory]::Delete($childExt, $false)
                } else {
                    Remove-BloodPathForce -Root $Root -Path $childExt
                }
            } else {
                if (($childAttrs -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
                    $childAttrs = $childAttrs -band (-bnot [System.IO.FileAttributes]::ReadOnly)
                    [System.IO.File]::SetAttributes($childExt, $childAttrs)
                }
                [System.IO.File]::Delete($childExt)
            }
        }
        if (($attrs -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
            $attrs = $attrs -band (-bnot [System.IO.FileAttributes]::ReadOnly)
            [System.IO.File]::SetAttributes($ext, $attrs)
        }
        [System.IO.Directory]::Delete($ext, $false)
        return
    }
    if ([System.IO.File]::Exists($ext)) {
        $attrs = [System.IO.File]::GetAttributes($ext)
        if (($attrs -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
            $attrs = $attrs -band (-bnot [System.IO.FileAttributes]::ReadOnly)
            [System.IO.File]::SetAttributes($ext, $attrs)
        }
        [System.IO.File]::Delete($ext)
    }
}

function Assert-BloodPathNotUnexpectedDirectory {
    param(
        [Parameter(Mandatory = $true)][System.IO.FileAttributes]$Attributes,
        [Parameter(Mandatory = $true)][string]$DisplayPath
    )

    $isDir = (($Attributes -band [System.IO.FileAttributes]::Directory) -ne 0)
    $isReparse = (($Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
    if ($isDir -and -not $isReparse) {
        throw "Refusing to uninstall: expected file at '$DisplayPath', found a directory."
    }
}

function Remove-BloodFileNonRecursive {
    <#
    .SYNOPSIS
        Removes a single owned file or unlinks a file/directory reparse point
        without recursing. Fails closed if Path is a non-reparse directory,
        outside Root, or behind a reparse-point ancestor. Returns $true when
        an entry was removed and $false when it was already missing.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [AllowNull()][AllowEmptyString()][string]$Path,
        [string]$DisplayPath = ""
    )

    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    $label = if ([string]::IsNullOrEmpty($DisplayPath)) { $Path } else { $DisplayPath }
    Assert-BloodOwnedPathChainSafe -Root $Root -Path $Path
    $ext = Get-BloodNormalizedExtendedPath -Path $Path
    $attrs = Get-BloodAttributesOrNull -Path $ext
    if ($null -eq $attrs) { return $false }
    Assert-BloodPathNotUnexpectedDirectory -Attributes $attrs -DisplayPath $label
    $isDir = (($attrs -band [System.IO.FileAttributes]::Directory) -ne 0)
    $isReparse = (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
    if ($isDir) {
        [System.IO.Directory]::Delete($ext, $false)
        return $true
    }
    if ((-not $isReparse) -and (($attrs -band [System.IO.FileAttributes]::ReadOnly) -ne 0)) {
        $attrs = $attrs -band (-bnot [System.IO.FileAttributes]::ReadOnly)
        [System.IO.File]::SetAttributes($ext, $attrs)
    }
    [System.IO.File]::Delete($ext)
    return $true
}

function Send-BloodUninstallSettingChange {
    if (-not ("Blood.Win32Native" -as [type])) {
        $sig = @'
using System;
using System.Runtime.InteropServices;

namespace Blood {
    public static class Win32Native {
        public const uint WM_SETTINGCHANGE = 0x001A;
        public const uint SMTO_ABORTIFHUNG = 0x0002;
        public static readonly IntPtr HWND_BROADCAST = new IntPtr(0xFFFF);

        [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        public static extern IntPtr SendMessageTimeoutW(
            IntPtr hWnd,
            uint Msg,
            UIntPtr wParam,
            string lParam,
            uint fuFlags,
            uint uTimeout,
            out UIntPtr lpdwResult
        );
    }
}
'@
        Add-Type -TypeDefinition $sig -Language CSharp | Out-Null
    }
    $result = [UIntPtr]::Zero
    [void][Blood.Win32Native]::SendMessageTimeoutW(
        [Blood.Win32Native]::HWND_BROADCAST,
        [Blood.Win32Native]::WM_SETTINGCHANGE,
        [UIntPtr]::Zero,
        "Environment",
        [Blood.Win32Native]::SMTO_ABORTIFHUNG,
        2000,
        [ref]$result
    )
}

$script:BloodTombstoneStampPattern = '\d{8}T\d{9}Z(?:-[0-9a-fA-F]{6})?'

function New-BloodTombstoneStamp {
    return [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ") + "-" + ([guid]::NewGuid().ToString('N').Substring(0, 6))
}

function New-BloodTombstonePath {
    param(
        [Parameter(Mandatory = $true)][string]$ExtendedPath,
        [Parameter(Mandatory = $true)][string]$DisplayPath,
        [string]$Stamp = "",
        [switch]$PreserveExtension
    )

    if ([string]::IsNullOrEmpty($Stamp)) { $Stamp = New-BloodTombstoneStamp }
    $parentExt = [System.IO.Path]::GetDirectoryName($ExtendedPath)
    if ($PreserveExtension) {
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($ExtendedPath)
        $ext = [System.IO.Path]::GetExtension($ExtendedPath)
        $tombName = ".$stem.old-$Stamp$ext"
    } else {
        $leaf = [System.IO.Path]::GetFileName($ExtendedPath)
        $tombName = ".$leaf.old-$Stamp"
    }
    if ($tombName.Length -gt 255) {
        throw (New-Object System.IO.PathTooLongException("Cannot create tombstone name longer than 255 characters: '$tombName'"))
    }
    $tombExt = if ($parentExt.EndsWith('\')) { $parentExt + $tombName } else { $parentExt + '\' + $tombName }
    $normDisplay = if ($DisplayPath.StartsWith('\\?\') -or $DisplayPath.StartsWith('\\.\')) {
        Remove-BloodTrailingSeparators -Path $DisplayPath
    } else {
        Remove-BloodTrailingSeparators -Path ($DisplayPath.Replace('/', '\'))
    }
    $parentNormal = [System.IO.Path]::GetDirectoryName($normDisplay)
    $tombDisplay = if ([string]::IsNullOrEmpty($parentNormal)) {
        $tombExt
    } elseif ($parentNormal.EndsWith('\')) {
        $parentNormal + $tombName
    } else {
        $parentNormal + '\' + $tombName
    }
    return [pscustomobject]@{
        ExtendedPath = $tombExt
        DisplayPath  = $tombDisplay
    }
}

function Test-BloodUninstallOwnedStdStoreDirName {
    param([string]$Name)
    if ([string]::IsNullOrWhiteSpace($Name)) { return $false }
    if ($Name.Equals("std-store", [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    return ($Name -match '^std-store-[A-Za-z0-9._-]+-[0-9a-fA-F]{12}$')
}

function Test-BloodUninstallOwnedTombstoneItem {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][bool]$IsDirectory,
        [Parameter(Mandatory = $true)][string]$Scope,
        [string[]]$OwnedFiles = @(),
        [string[]]$OwnedDirs = @()
    )

    if ([string]::IsNullOrWhiteSpace($Name)) { return $false }
    $stampPat = $script:BloodTombstoneStampPattern
    if ($Scope -eq "share-blood") {
        if (-not $IsDirectory) { return $false }
        if ($Name -notmatch ('^\.(.+)\.old-' + $stampPat + '$')) { return $false }
        $slotName = $Matches[1]
        if (Test-BloodUninstallOwnedStdStoreDirName -Name $slotName) { return $true }
        $relDir = "share\blood\$slotName"
        foreach ($od in $OwnedDirs) {
            if (([string]$od).Replace('/', '\').Equals($relDir, [System.StringComparison]::OrdinalIgnoreCase)) {
                return $true
            }
        }
        return $false
    }

    if ($IsDirectory) { return $false }
    if ($Name -notmatch ('^\.(.+)\.old-' + $stampPat + '(\.[^.\\/:*?"<>|]+)?$')) { return $false }
    $origName = $Matches[1] + $(if ($Matches.ContainsKey(2) -and $null -ne $Matches[2]) { $Matches[2] } else { "" })
    $relFile = if ($Scope -eq "bin") { "bin\$origName" } else { $origName }
    foreach ($of in $OwnedFiles) {
        if (([string]$of).Replace('/', '\').Equals($relFile, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

function Test-BloodShouldRemoveUserPath {
    param(
        [Parameter(Mandatory = $true)]$Manifest,
        [switch]$NoPathUpdate
    )

    return (-not $NoPathUpdate) -and (($null -eq $Manifest.PSObject.Properties['path_updated']) -or [bool]$Manifest.path_updated)
}

function Test-BloodUninstallBloodBinaryTombstoneRelPath {
    <#
    .SYNOPSIS
        Returns $true when an install-root-relative path identifies an
        installer/uninstaller tombstone for a Blood compiler executable
        (bin\.blood[...].old-<utc>[-<hex6>].exe).
    #>
    param([AllowNull()][AllowEmptyString()][string]$RelativePath)

    if ([string]::IsNullOrWhiteSpace($RelativePath)) { return $false }
    $rel = Remove-BloodTrailingSeparators -Path ($RelativePath.Replace('/', '\'))
    if (-not $rel.StartsWith("bin\", [System.StringComparison]::OrdinalIgnoreCase)) { return $false }
    $leaf = $rel.Substring(4)
    if ($leaf.Contains('\')) { return $false }
    return ($leaf -imatch ('^\.blood(?:-[^\\/:*?"<>|]+)?\.old-' + $script:BloodTombstoneStampPattern + '\.exe$'))
}

function Test-BloodUninstallBloodBinaryRelPath {
    <#
    .SYNOPSIS
        Returns $true when an install-root-relative path identifies a Blood compiler
        executable (bin\blood.exe or bin\blood-<suffix>.exe) or its installer/uninstaller
        tombstone (bin\.blood[...].old-<utc>[-<hex6>].exe) that may still read std-store.
    #>
    param([AllowNull()][AllowEmptyString()][string]$RelativePath)

    if ([string]::IsNullOrWhiteSpace($RelativePath)) { return $false }
    $rel = Remove-BloodTrailingSeparators -Path ($RelativePath.Replace('/', '\'))
    if (-not $rel.StartsWith("bin\", [System.StringComparison]::OrdinalIgnoreCase)) { return $false }
    $leaf = $rel.Substring(4)
    if ($leaf.Contains('\')) { return $false }
    if ($leaf -imatch '^blood(?:-[^\\/:*?"<>|]+)?\.exe$') { return $true }
    return (Test-BloodUninstallBloodBinaryTombstoneRelPath -RelativePath $rel)
}

function Test-BloodUninstallStdStoreDirRelPath {
    <#
    .SYNOPSIS
        Returns $true when a canonical install-root-relative directory path refers to
        the manifest's active std_store_slot or an installer-owned share\blood\std-store
        directory (legacy std-store or versioned std-store-<ver>-<sha12>).
    #>
    param(
        [AllowNull()][AllowEmptyString()][string]$RelativePath,
        [AllowNull()][AllowEmptyString()][string]$ActiveSlotName = ""
    )

    if ([string]::IsNullOrWhiteSpace($RelativePath)) { return $false }
    $rel = Remove-BloodTrailingSeparators -Path ($RelativePath.Replace('/', '\'))
    if (-not $rel.StartsWith("share\blood\", [System.StringComparison]::OrdinalIgnoreCase)) { return $false }
    $leaf = $rel.Substring(12)
    if ($leaf.Contains('\')) { return $false }
    if (-not [string]::IsNullOrEmpty($ActiveSlotName) -and $leaf.Equals($ActiveSlotName, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }
    return (Test-BloodUninstallOwnedStdStoreDirName -Name $leaf)
}

function Test-BloodRelPathStrictAncestor {
    param(
        [Parameter(Mandatory = $true)][string]$Ancestor,
        [Parameter(Mandatory = $true)][string]$Descendant
    )

    if ($Ancestor.Length -ge $Descendant.Length) { return $false }
    return $Descendant.StartsWith($Ancestor + '\', [System.StringComparison]::OrdinalIgnoreCase)
}

function Test-BloodRelPathInsideAny {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [AllowEmptyCollection()][string[]]$Prefixes
    )

    foreach ($pref in $Prefixes) {
        if ($RelativePath.StartsWith($pref, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

function Test-BloodUninstallLockException {
    param([Parameter(Mandatory = $true)]$ErrorRecord)

    $seen = New-Object System.Collections.Generic.List[object]
    $queue = New-Object System.Collections.Generic.Queue[object]
    if ($null -ne $ErrorRecord.Exception) { $queue.Enqueue($ErrorRecord.Exception) }
    $sawLock = $false
    while ($queue.Count -gt 0) {
        $ex = $queue.Dequeue()
        if ($null -eq $ex) { continue }
        $alreadySeen = $false
        foreach ($s in $seen) {
            if ([object]::ReferenceEquals($s, $ex)) {
                $alreadySeen = $true
                break
            }
        }
        if ($alreadySeen) { continue }
        $seen.Add($ex)
        if ($ex -is [System.IO.PathTooLongException] -or $ex -is [System.IO.FileNotFoundException] -or $ex -is [System.IO.DirectoryNotFoundException]) {
            return $false
        }
        if ($ex -is [System.IO.IOException] -or $ex -is [System.UnauthorizedAccessException]) {
            $sawLock = $true
        }
        if ($null -ne $ex.InnerException) { $queue.Enqueue($ex.InnerException) }
        $erProp = $ex.PSObject.Properties['ErrorRecord']
        if ($null -ne $erProp -and $null -ne $erProp.Value -and $null -ne $erProp.Value.Exception) {
            $queue.Enqueue($erProp.Value.Exception)
        }
    }
    return $sawLock
}

function Test-BloodPathMissingSafe {
    param([Parameter(Mandatory = $true)][string]$ExtendedPath)

    try {
        return ($null -eq (Get-BloodAttributesOrNull -Path $ExtendedPath))
    } catch {
        return $false
    }
}

function Assert-BloodExpectedFileKind {
    param(
        [Parameter(Mandatory = $true)][string]$ExtendedPath,
        [Parameter(Mandatory = $true)][string]$DisplayPath
    )

    try {
        $attrs = Get-BloodAttributesOrNull -Path $ExtendedPath
        if ($null -eq $attrs) { return }
        Assert-BloodPathNotUnexpectedDirectory -Attributes $attrs -DisplayPath $DisplayPath
    } catch {
        if (Test-BloodUninstallLockException -ErrorRecord $_) {
            return
        }
        throw
    }
}

function Get-BloodDirectoryEntriesExtended {
    param([Parameter(Mandatory = $true)][string]$DirPath)

    $ext = Get-BloodNormalizedExtendedPath -Path $DirPath
    $attrs = Get-BloodAttributesOrNull -Path $ext
    if ($null -eq $attrs) { return @() }
    if (($attrs -band [System.IO.FileAttributes]::Directory) -eq 0) { return @() }
    if (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to enumerate reparse point directory '$DirPath'."
    }
    return @([System.IO.Directory]::GetFileSystemEntries($ext))
}

function Remove-BloodDirectoryItem {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$DirPath
    )

    try {
        Remove-BloodPathForce -Root $Root -Path $DirPath
        return $true
    } catch {
        if (Test-BloodUninstallLockException -ErrorRecord $_) {
            return $false
        }
        throw
    }
}

function Remove-BloodPathOrDefer {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$ExtendedPath,
        [Parameter(Mandatory = $true)][string]$DisplayPath,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()]$DeferredSet,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()]$DeferredFiles,
        [switch]$AllowDirectory,
        [switch]$RenameOnLock,
        [string]$TombstoneStamp = "",
        [string]$WarnLabel = ""
    )

    if ($DeferredSet.Contains($ExtendedPath)) {
        return [pscustomobject]@{ Status = "AlreadyDeferred" }
    }
    $label = if ([string]::IsNullOrEmpty($WarnLabel)) { $DisplayPath } else { $WarnLabel }
    $confirmedNonDir = $false
    try {
        $attrs = Get-BloodAttributesOrNull -Path $ExtendedPath
        if ($null -eq $attrs) {
            return [pscustomobject]@{ Status = "Missing" }
        }
        $confirmedNonDir = (($attrs -band [System.IO.FileAttributes]::Directory) -eq 0)
        if ($AllowDirectory) {
            Remove-BloodPathForce -Root $Root -Path $ExtendedPath
            return [pscustomobject]@{ Status = "Removed" }
        }
        if (Remove-BloodFileNonRecursive -Root $Root -Path $ExtendedPath -DisplayPath $label) {
            return [pscustomobject]@{ Status = "Removed" }
        }
        return [pscustomobject]@{ Status = "Missing" }
    } catch {
        $rmErr = $_
        if (Test-BloodPathMissingSafe -ExtendedPath $ExtendedPath) {
            return [pscustomobject]@{ Status = "Missing" }
        }
        if (-not (Test-BloodUninstallLockException -ErrorRecord $rmErr)) {
            throw $rmErr
        }
        if ($RenameOnLock -and $confirmedNonDir) {
            $tomb = New-BloodTombstonePath -ExtendedPath $ExtendedPath -DisplayPath $DisplayPath -Stamp $TombstoneStamp -PreserveExtension
            try {
                [System.IO.File]::Move($ExtendedPath, $tomb.ExtendedPath)
                if ($DeferredSet.Add($tomb.ExtendedPath)) { $DeferredFiles.Add($tomb.DisplayPath) }
                Write-Warning "File '$label' is in use; renamed to '$($tomb.DisplayPath)' for post-exit cleanup."
                return [pscustomobject]@{ Status = "Deferred" }
            } catch {
                $mvErr = $_
                if (Test-BloodPathMissingSafe -ExtendedPath $ExtendedPath) {
                    return [pscustomobject]@{ Status = "Missing" }
                }
                if (-not (Test-BloodUninstallLockException -ErrorRecord $mvErr)) {
                    throw $mvErr
                }
                if ($DeferredSet.Add($ExtendedPath)) { $DeferredFiles.Add($DisplayPath) }
                Write-Warning "Could not remove locked file '$label': $mvErr"
                return [pscustomobject]@{ Status = "Deferred" }
            }
        }
        if ($DeferredSet.Add($ExtendedPath)) { $DeferredFiles.Add($DisplayPath) }
        Write-Warning "Could not remove '$label': $rmErr"
        return [pscustomobject]@{ Status = "Deferred" }
    }
}

function Invoke-BloodTombstoneSweep {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [AllowEmptyCollection()][object[]]$ManifestTombstones = @(),
        [AllowEmptyCollection()][object[]]$ScanScopes = @(),
        [AllowEmptyCollection()][string[]]$OwnedFiles = @(),
        [AllowEmptyCollection()][string[]]$OwnedDirs = @(),
        [Parameter(Mandatory = $true)][AllowEmptyCollection()]$DeferredSet,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()]$DeferredFiles,
        [switch]$DetectBloodBinary
    )

    $bloodDeferred = $false
    foreach ($tb in $ManifestTombstones) {
        $allowDir = (-not $DetectBloodBinary) -and $tb.RelNorm.StartsWith("share\blood\", [System.StringComparison]::OrdinalIgnoreCase)
        $res = Remove-BloodPathOrDefer `
            -Root $Root `
            -ExtendedPath $tb.Ext `
            -DisplayPath $tb.Full `
            -DeferredSet $DeferredSet `
            -DeferredFiles $DeferredFiles `
            -AllowDirectory:$allowDir
        if ($DetectBloodBinary -and
            ($res.Status -eq "Deferred" -or $res.Status -eq "AlreadyDeferred") -and
            (Test-BloodUninstallBloodBinaryRelPath -RelativePath $tb.RelNorm)) {
            $bloodDeferred = $true
        }
    }
    foreach ($scopeSpec in $ScanScopes) {
        try {
            foreach ($entryExt in @(Get-BloodDirectoryEntriesExtended -DirPath $scopeSpec.Dir)) {
                $leaf = [System.IO.Path]::GetFileName($entryExt)
                if (-not ($leaf.Length -ge 7 -and
                    $leaf.StartsWith('.', [System.StringComparison]::Ordinal) -and
                    $leaf.IndexOf('.old-', 1, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)) {
                    continue
                }
                $entryAttrs = Get-BloodAttributesOrNull -Path $entryExt
                if ($null -eq $entryAttrs) { continue }
                $isDir = (($entryAttrs -band [System.IO.FileAttributes]::Directory) -ne 0)
                if (-not (Test-BloodUninstallOwnedTombstoneItem -Name $leaf -IsDirectory $isDir -Scope $scopeSpec.Scope -OwnedFiles $OwnedFiles -OwnedDirs $OwnedDirs)) {
                    continue
                }
                $itemFull = Join-Path $scopeSpec.Dir $leaf
                $itemRelNorm = if ($scopeSpec.Scope -eq "bin") {
                    "bin\$leaf"
                } elseif ($scopeSpec.Scope -eq "share-blood") {
                    "share\blood\$leaf"
                } else {
                    $leaf
                }
                $allowDir = ($scopeSpec.Scope -eq "share-blood")
                $res = Remove-BloodPathOrDefer `
                    -Root $Root `
                    -ExtendedPath $entryExt `
                    -DisplayPath $itemFull `
                    -DeferredSet $DeferredSet `
                    -DeferredFiles $DeferredFiles `
                    -AllowDirectory:$allowDir
                if ($DetectBloodBinary -and
                    ($res.Status -eq "Deferred" -or $res.Status -eq "AlreadyDeferred") -and
                    (Test-BloodUninstallBloodBinaryRelPath -RelativePath $itemRelNorm)) {
                    $bloodDeferred = $true
                }
            }
        } catch {
            $scanErr = $_
            if (-not (Test-BloodUninstallLockException -ErrorRecord $scanErr)) { throw $scanErr }
            $scanExt = Get-BloodNormalizedExtendedPath -Path $scopeSpec.Dir
            if (-not (Test-BloodPathMissingSafe -ExtendedPath $scanExt)) {
                if ($DeferredSet.Add($scanExt)) { $DeferredFiles.Add($scopeSpec.Dir) }
                if ($DetectBloodBinary) {
                    $bloodDeferred = $true
                    Write-Warning "Could not inspect '$($scopeSpec.Dir)' for running Blood tombstones; deferring std-store cleanup: $scanErr"
                } else {
                    Write-Warning "Could not inspect '$($scopeSpec.Dir)' for tombstones: $scanErr"
                }
            }
        }
    }
    return $bloodDeferred
}

function Remove-BloodStdStoreDirectoryAtomic {
    <#
    .SYNOPSIS
        Removes an owned std-store directory all-or-nothing from its live path: renames
        it to a dot-prefixed sibling tombstone first so NTFS rejects the move if any
        descendant file handle is open, then deletes the tombstone. Reparse
        points and non-directories are removed directly without renaming.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$DirPath
    )

    Assert-BloodOwnedPathChainSafe -Root $Root -Path $DirPath
    $ext = Get-BloodNormalizedExtendedPath -Path $DirPath
    $attrs = Get-BloodAttributesOrNull -Path $ext
    if ($null -eq $attrs) {
        return [pscustomobject]@{ Removed = $true; DeferredPath = "" }
    }
    $isDir = (($attrs -band [System.IO.FileAttributes]::Directory) -ne 0)
    $isReparse = (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
    if (-not $isDir -or $isReparse) {
        if (Remove-BloodDirectoryItem -Root $Root -DirPath $DirPath) {
            return [pscustomobject]@{ Removed = $true; DeferredPath = "" }
        }
        if (Test-BloodPathMissingSafe -ExtendedPath $ext) {
            return [pscustomobject]@{ Removed = $true; DeferredPath = "" }
        }
        return [pscustomobject]@{ Removed = $false; DeferredPath = $DirPath }
    }

    $tomb = New-BloodTombstonePath -ExtendedPath $ext -DisplayPath $DirPath

    try {
        [System.IO.Directory]::Move($ext, $tomb.ExtendedPath)
    } catch {
        $mvErr = $_
        if (Test-BloodPathMissingSafe -ExtendedPath $ext) {
            return [pscustomobject]@{ Removed = $true; DeferredPath = "" }
        }
        if (Test-BloodUninstallLockException -ErrorRecord $mvErr) {
            return [pscustomobject]@{ Removed = $false; DeferredPath = $DirPath }
        }
        throw $mvErr
    }

    try {
        Remove-BloodPathForce -Root $Root -Path $tomb.ExtendedPath
        return [pscustomobject]@{ Removed = $true; DeferredPath = "" }
    } catch {
        $rmErr = $_
        if (Test-BloodPathMissingSafe -ExtendedPath $tomb.ExtendedPath) {
            return [pscustomobject]@{ Removed = $true; DeferredPath = "" }
        }
        if (Test-BloodUninstallLockException -ErrorRecord $rmErr) {
            return [pscustomobject]@{ Removed = $false; DeferredPath = $tomb.DisplayPath }
        }
        throw $rmErr
    }
}

function New-BloodUninstallPlan {
    <#
    .SYNOPSIS
        Builds a single validated removal plan with explicit file, dir, slot,
        tombstone, current-pointer, and self roles before any mutation occurs.
        Consolidates entries strictly inside (or equal to, for slot tombstones)
        an owned std-store slot, rejects conflicting overlaps and ancestors that
        would bypass std-store or binary deferral, and refuses unexpected
        directories at expected file paths.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)]$Manifest,
        [AllowNull()][hashtable]$NormalizedEntries = $null
    )

    $rootNorm = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath($Root))
    $currentPtrRel = "share\blood\std-store.current"
    $manifestRel = ".blood-install-manifest.json"
    $selfRel = "uninstall.ps1"

    $activeSlotName = ""
    $slotProp = $Manifest.PSObject.Properties['std_store_slot']
    if ($null -ne $slotProp) {
        if ($null -eq $slotProp.Value -or $slotProp.Value -isnot [string]) {
            throw "Refusing unsafe manifest std_store_slot entry: '$($slotProp.Value)'"
        }
        $activeSlotName = $slotProp.Value
    }
    $hasStdStoreSlot = ($activeSlotName.Length -gt 0)

    if ($null -ne $NormalizedEntries) {
        $rawFiles = if ($null -ne $NormalizedEntries['owned_files']) { @($NormalizedEntries['owned_files']) } else { @() }
        $rawDirs = if ($null -ne $NormalizedEntries['owned_dirs']) { @($NormalizedEntries['owned_dirs']) } else { @() }
        $rawTombs = if ($null -ne $NormalizedEntries['owned_tombstones']) { @($NormalizedEntries['owned_tombstones']) } else { @() }
    } else {
        $rawFiles = @(ConvertTo-BloodManifestEntries -Root $rootNorm -Manifest $Manifest -PropertyName "owned_files")
        $rawDirs = @(ConvertTo-BloodManifestEntries -Root $rootNorm -Manifest $Manifest -PropertyName "owned_dirs")
        $rawTombs = @(ConvertTo-BloodManifestEntries -Root $rootNorm -Manifest $Manifest -PropertyName "owned_tombstones")
    }

    $slots = New-Object System.Collections.Generic.List[object]
    $slotRelSet = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    $allDirRelSet = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    $allOwnedFileRels = New-Object System.Collections.Generic.List[string]
    $allOwnedDirRels = New-Object System.Collections.Generic.List[string]

    $addSlot = {
        param([string]$Raw, [string]$RelNorm, [string]$Full, [string]$Ext)
        if ($slotRelSet.Add($RelNorm)) {
            $slots.Add([pscustomobject]@{ Role = "Slot"; Raw = $Raw; Full = $Full; RelNorm = $RelNorm; Ext = $Ext })
        }
        if ($allDirRelSet.Add($RelNorm)) { $allOwnedDirRels.Add($RelNorm) }
    }

    if ($hasStdStoreSlot) {
        $slotRel = "share\blood\$activeSlotName"
        $slotFull = Remove-BloodTrailingSeparators -Path ([System.IO.Path]::GetFullPath((Join-Path $rootNorm $slotRel)))
        & $addSlot $slotRel $slotRel $slotFull (ConvertTo-BloodExtendedPath -Path $slotFull)
    }
    foreach ($d in $rawDirs) {
        if ($d.RelNorm.Equals($currentPtrRel, [System.StringComparison]::OrdinalIgnoreCase) -or
            $d.RelNorm.Equals($manifestRel, [System.StringComparison]::OrdinalIgnoreCase) -or
            $d.RelNorm.Equals($selfRel, [System.StringComparison]::OrdinalIgnoreCase) -or
            (Test-BloodUninstallBloodBinaryRelPath -RelativePath $d.RelNorm)) {
            throw "Refusing conflicting manifest owned_dirs entry '$($d.Raw)': reserved file path."
        }
        if (Test-BloodUninstallStdStoreDirRelPath -RelativePath $d.RelNorm -ActiveSlotName $activeSlotName) {
            & $addSlot $d.Raw $d.RelNorm $d.Full $d.Ext
        } else {
            if ($allDirRelSet.Add($d.RelNorm)) { $allOwnedDirRels.Add($d.RelNorm) }
        }
    }
    foreach ($t in $rawTombs) {
        if (Test-BloodUninstallStdStoreDirRelPath -RelativePath $t.RelNorm -ActiveSlotName $activeSlotName) {
            & $addSlot $t.Raw $t.RelNorm $t.Full $t.Ext
        }
    }

    $slotPrefixes = New-Object System.Collections.Generic.List[string]
    foreach ($s in $slots) { $slotPrefixes.Add($s.RelNorm + '\') }
    $slotPrefixArr = @($slotPrefixes)

    $ownedCurrentPtr = $false
    $ownedUninstall = $null
    $fileRelSet = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($f in $rawFiles) {
        $allOwnedFileRels.Add($f.RelNorm)
        if ($f.RelNorm.Equals($currentPtrRel, [System.StringComparison]::OrdinalIgnoreCase)) {
            $ownedCurrentPtr = $true
        } elseif ($f.RelNorm.Equals($selfRel, [System.StringComparison]::OrdinalIgnoreCase)) {
            $ownedUninstall = [pscustomobject]@{ Role = "Self"; Raw = $f.Raw; Full = $f.Full; RelNorm = $f.RelNorm; Ext = $f.Ext }
        } elseif (-not $f.RelNorm.Equals($manifestRel, [System.StringComparison]::OrdinalIgnoreCase)) {
            [void]$fileRelSet.Add($f.RelNorm)
        }
    }
    foreach ($t in $rawTombs) {
        if ($t.RelNorm.Equals($currentPtrRel, [System.StringComparison]::OrdinalIgnoreCase)) {
            $ownedCurrentPtr = $true
        }
    }

    $manageCurrentPtr = ($ownedCurrentPtr -or $hasStdStoreSlot)
    $protectedTargets = New-Object System.Collections.Generic.List[string]
    foreach ($s in $slots) { $protectedTargets.Add($s.RelNorm) }
    $protectedTargets.Add($currentPtrRel)
    $protectedTargets.Add("bin\blood.exe")
    $protectedTargets.Add($manifestRel)
    if ($null -ne $ownedUninstall) { $protectedTargets.Add($selfRel) }
    foreach ($f in $rawFiles) {
        if (Test-BloodUninstallBloodBinaryRelPath -RelativePath $f.RelNorm) { $protectedTargets.Add($f.RelNorm) }
    }
    foreach ($t in $rawTombs) {
        if (Test-BloodUninstallBloodBinaryRelPath -RelativePath $t.RelNorm) { $protectedTargets.Add($t.RelNorm) }
    }

    $allNonTombRels = New-Object System.Collections.Generic.List[string]
    foreach ($r in $allDirRelSet) { $allNonTombRels.Add($r) }
    foreach ($r in $allOwnedFileRels) { $allNonTombRels.Add($r) }
    $allRels = New-Object System.Collections.Generic.List[string]
    foreach ($r in $allNonTombRels) { $allRels.Add($r) }
    foreach ($t in $rawTombs) { $allRels.Add($t.RelNorm) }

    $dirs = New-Object System.Collections.Generic.List[object]
    foreach ($d in $rawDirs) {
        if ($slotRelSet.Contains($d.RelNorm)) { continue }
        if (Test-BloodRelPathInsideAny -RelativePath $d.RelNorm -Prefixes $slotPrefixArr) { continue }
        foreach ($target in $protectedTargets) {
            if (Test-BloodRelPathStrictAncestor -Ancestor $d.RelNorm -Descendant $target) {
                throw "Refusing conflicting manifest owned_dirs entry '$($d.Raw)': it is an ancestor of protected path '$target'."
            }
        }
        $dirs.Add([pscustomobject]@{ Role = "Dir"; Raw = $d.Raw; Full = $d.Full; RelNorm = $d.RelNorm; Ext = $d.Ext })
    }

    $files = New-Object System.Collections.Generic.List[object]
    foreach ($f in $rawFiles) {
        if ($allDirRelSet.Contains($f.RelNorm)) {
            throw "Refusing conflicting manifest owned_files entry '$($f.Raw)': also declared as a directory."
        }
        foreach ($other in $allRels) {
            if (Test-BloodRelPathStrictAncestor -Ancestor $f.RelNorm -Descendant $other) {
                throw "Refusing conflicting manifest owned_files entry '$($f.Raw)': overlaps nested path '$other'."
            }
        }
        if ($f.RelNorm.Equals($manifestRel, [System.StringComparison]::OrdinalIgnoreCase) -or
            $f.RelNorm.Equals($selfRel, [System.StringComparison]::OrdinalIgnoreCase) -or
            $f.RelNorm.Equals($currentPtrRel, [System.StringComparison]::OrdinalIgnoreCase)) {
            continue
        }
        if (Test-BloodRelPathInsideAny -RelativePath $f.RelNorm -Prefixes $slotPrefixArr) { continue }
        $files.Add([pscustomobject]@{ Role = "File"; Raw = $f.Raw; Full = $f.Full; RelNorm = $f.RelNorm; Ext = $f.Ext })
    }

    $binTombstones = New-Object System.Collections.Generic.List[object]
    $otherTombstones = New-Object System.Collections.Generic.List[object]
    foreach ($t in $rawTombs) {
        if ($t.RelNorm.Equals($selfRel, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing conflicting manifest owned_tombstones entry '$($t.Raw)': reserved file path."
        }
        if ($t.RelNorm.Equals($manifestRel, [System.StringComparison]::OrdinalIgnoreCase) -or
            $t.RelNorm.Equals($currentPtrRel, [System.StringComparison]::OrdinalIgnoreCase) -or
            $slotRelSet.Contains($t.RelNorm)) {
            continue
        }
        if (Test-BloodRelPathInsideAny -RelativePath $t.RelNorm -Prefixes $slotPrefixArr) { continue }
        foreach ($target in $protectedTargets) {
            if (Test-BloodRelPathStrictAncestor -Ancestor $t.RelNorm -Descendant $target) {
                throw "Refusing conflicting manifest owned_tombstones entry '$($t.Raw)': it is an ancestor of protected path '$target'."
            }
        }
        foreach ($live in $allNonTombRels) {
            if (Test-BloodRelPathStrictAncestor -Ancestor $t.RelNorm -Descendant $live) {
                throw "Refusing conflicting manifest owned_tombstones entry '$($t.Raw)': it is an ancestor of owned path '$live'."
            }
        }
        if ($allDirRelSet.Contains($t.RelNorm)) {
            if (-not $t.RelNorm.StartsWith("share\blood\", [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing conflicting manifest owned_tombstones entry '$($t.Raw)': also declared as a directory."
            }
            continue
        }
        if ($fileRelSet.Contains($t.RelNorm)) { continue }
        $tObj = [pscustomobject]@{ Role = "Tombstone"; Raw = $t.Raw; Full = $t.Full; RelNorm = $t.RelNorm; Ext = $t.Ext }
        if ($t.RelNorm.StartsWith("bin\", [System.StringComparison]::OrdinalIgnoreCase)) {
            $binTombstones.Add($tObj)
        } else {
            $otherTombstones.Add($tObj)
        }
    }

    # Verify expected file-role entries are not non-reparse directories before mutating PATH.
    foreach ($f in $files) {
        Assert-BloodExpectedFileKind -ExtendedPath $f.Ext -DisplayPath $f.Raw
    }
    if ($null -ne $ownedUninstall) {
        Assert-BloodExpectedFileKind -ExtendedPath $ownedUninstall.Ext -DisplayPath $ownedUninstall.Raw
    }
    if ($manageCurrentPtr) {
        $ptrFull = Join-Path $rootNorm $currentPtrRel
        Assert-BloodExpectedFileKind -ExtendedPath (Get-BloodNormalizedExtendedPath -Path $ptrFull) -DisplayPath $currentPtrRel
    }
    foreach ($bt in $binTombstones) {
        Assert-BloodExpectedFileKind -ExtendedPath $bt.Ext -DisplayPath $bt.Raw
    }
    foreach ($ot in $otherTombstones) {
        if (-not $ot.RelNorm.StartsWith("share\blood\", [System.StringComparison]::OrdinalIgnoreCase)) {
            Assert-BloodExpectedFileKind -ExtendedPath $ot.Ext -DisplayPath $ot.Raw
        }
    }

    return [pscustomobject]@{
        ManageCurrentPtr = $manageCurrentPtr
        OwnedUninstall   = $ownedUninstall
        Files            = $files.ToArray()
        Slots            = $slots.ToArray()
        Dirs             = $dirs.ToArray()
        BinTombstones    = $binTombstones.ToArray()
        OtherTombstones  = $otherTombstones.ToArray()
        OwnedFileRels    = $allOwnedFileRels.ToArray()
        OwnedDirRels     = $allOwnedDirRels.ToArray()
    }
}

function Remove-BloodUserPathRegistry {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$EntriesToRemove,
        [string]$RegistrySubKey = "Environment"
    )

    $subKey = if ([string]::IsNullOrWhiteSpace($RegistrySubKey)) { "Environment" } else { $RegistrySubKey }
    $readRights = [System.Security.AccessControl.RegistryRights]::QueryValues
    $writeRights = [System.Security.AccessControl.RegistryRights]::QueryValues -bor [System.Security.AccessControl.RegistryRights]::SetValue
    $readKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($subKey, [Microsoft.Win32.RegistryKeyPermissionCheck]::Default, $readRights)
    if ($null -eq $readKey) {
        return [pscustomobject]@{ Changed = $false; NewValue = "" }
    }
    $res = $null
    try {
        $peekRaw = [string]$readKey.GetValue(
            "Path",
            "",
            [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        )
        $peekRes = Remove-BloodUserPathEntry -RawPath $peekRaw -EntriesToRemove $EntriesToRemove
        if (-not $peekRes.Changed) {
            $res = $peekRes
        }
    } finally {
        $readKey.Dispose()
    }

    if ($null -eq $res) {
        $envKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($subKey, [Microsoft.Win32.RegistryKeyPermissionCheck]::ReadWriteSubTree, $writeRights)
        if ($null -eq $envKey) {
            return [pscustomobject]@{ Changed = $false; NewValue = "" }
        }
        try {
            $rawPath = [string]$envKey.GetValue(
                "Path",
                "",
                [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
            )
            $res = Remove-BloodUserPathEntry -RawPath $rawPath -EntriesToRemove $EntriesToRemove
            if ($res.Changed) {
                $envKey.SetValue("Path", $res.NewValue, [Microsoft.Win32.RegistryValueKind]::ExpandString)
                if ($subKey.Equals("Environment", [System.StringComparison]::OrdinalIgnoreCase)) {
                    Send-BloodUninstallSettingChange
                }
            }
        } finally {
            $envKey.Dispose()
        }
    }

    if ($subKey.Equals("Environment", [System.StringComparison]::OrdinalIgnoreCase)) {
        $procRes = Remove-BloodUserPathEntry -RawPath $env:Path -EntriesToRemove $EntriesToRemove
        if ($procRes.Changed) {
            $env:Path = $procRes.NewValue
        }
    }

    return $res
}

function Remove-BloodDirIfEmpty {
    param([Parameter(Mandatory = $true)][string]$DirPath)
    if (-not (Test-Path -LiteralPath $DirPath)) { return $false }
    $remaining = @(Get-ChildItem -LiteralPath $DirPath -Force -ErrorAction SilentlyContinue)
    if ($remaining.Count -eq 0) {
        try {
            Remove-Item -LiteralPath $DirPath -Force -ErrorAction Stop
            return $true
        } catch {
            # May be current working directory of caller; non-fatal.
            return $false
        }
    }
    return $false
}

function Invoke-BloodUninstall {
    param(
        [string]$InstallRoot = "",
        [switch]$NoPathUpdate,
        [switch]$PurgeCache,
        [string]$EnvRegistrySubKey = "Environment"
    )

    $defaultRoot = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        Join-Path $env:LOCALAPPDATA "Programs\Blood"
    } else {
        Join-Path ([System.Environment]::GetFolderPath("LocalApplicationData")) "Programs\Blood"
    }

    $defaultRootFull = $null
    $resolvedRoot = ""
    if (-not [string]::IsNullOrWhiteSpace($InstallRoot)) {
        $resolvedRoot = Resolve-BloodUninstallFileSystemPath -Path $InstallRoot -ParameterName "InstallRoot"
    } elseif ($PSScriptRoot -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot ".blood-install-manifest.json"))) {
        $resolvedRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
    } elseif ($PSScriptRoot -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot "bin\blood.exe"))) {
        throw "Refusing to uninstall: '$PSScriptRoot' looks like an unpacked portable archive (contains bin\blood.exe without .blood-install-manifest.json). Delete the portable folder manually, or pass -InstallRoot explicitly to target an installed Blood root."
    } else {
        $resolvedRoot = Resolve-BloodUninstallFileSystemPath -Path $defaultRoot -ParameterName "InstallRoot"
        $defaultRootFull = Remove-BloodTrailingSeparators -Path $resolvedRoot
    }
    if ($null -eq $defaultRootFull) {
        try {
            $defaultRootFull = Remove-BloodTrailingSeparators -Path (Resolve-BloodUninstallFileSystemPath -Path $defaultRoot -ParameterName "InstallRoot")
        } catch {
            $defaultRootFull = $null
        }
    }
    $resolvedRoot = Remove-BloodTrailingSeparators -Path $resolvedRoot
    Assert-BloodSupportedInstallRoot -Root $resolvedRoot

    $manifestPath = Join-Path $resolvedRoot ".blood-install-manifest.json"
    $manifestExt = Get-BloodNormalizedExtendedPath -Path $manifestPath
    $manifestAttrs = Get-BloodAttributesOrNull -Path $manifestExt
    if ($null -eq $manifestAttrs) {
        throw "Refusing to uninstall: ownership manifest not found at '$manifestPath'."
    }
    if (($manifestAttrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to uninstall: ownership manifest '$manifestPath' is a reparse point (junction or symlink), which is not supported."
    }
    if (($manifestAttrs -band [System.IO.FileAttributes]::Directory) -ne 0) {
        throw "Refusing to uninstall: ownership manifest '$manifestPath' is a directory, not a file."
    }

    $manifestRaw = [System.IO.File]::ReadAllText($manifestExt)
    $manifest = $null
    if ($PSVersionTable.PSVersion.Major -ge 7) {
        $manifest = ConvertFrom-Json -InputObject $manifestRaw -NoEnumerate
    } else {
        $manifest = ConvertFrom-Json -InputObject $manifestRaw
    }
    if ($null -eq $manifest -or $manifest -isnot [System.Management.Automation.PSCustomObject]) {
        throw "Refusing to uninstall: ownership manifest at '$manifestPath' is empty or not a JSON object."
    }
    $productProp = $manifest.PSObject.Properties['product']
    $productVal = $null
    if ($null -ne $productProp) { $productVal = $productProp.Value }
    if ($productVal -isnot [string] -or $productVal -ne "blood") {
        throw "Refusing to uninstall: unexpected manifest product '$productVal'."
    }

    # Preflight bin, share\blood, every manifest-owned destination ancestor, and build the
    # full validated removal plan BEFORE mutating user PATH or deleting any file or directory.
    $normalizedEntries = Assert-BloodManifestDestinationsSafe -Root $resolvedRoot -Manifest $manifest -ReturnEntries
    $plan = New-BloodUninstallPlan -Root $resolvedRoot -Manifest $manifest -NormalizedEntries $normalizedEntries

    $binDir = Join-Path $resolvedRoot "bin"
    $shareBloodDir = Join-Path $resolvedRoot "share\blood"
    $currentPtrRel = "share\blood\std-store.current"
    $currentPtrPath = Join-Path $resolvedRoot $currentPtrRel
    $currentPtrExt = Get-BloodNormalizedExtendedPath -Path $currentPtrPath

    # 1. Remove HKCU\Environment\Path entry (preserving REG_EXPAND_SZ) BEFORE deleting any
    #    installed files, uninstall.ps1, or the ownership manifest so a failed registry write
    #    leaves the install intact and cleanly retryable once permissions are restored.
    $pathCandidates = New-Object System.Collections.Generic.List[string]
    if ($null -ne $manifest.PSObject.Properties['path_entry'] -and $manifest.path_entry) {
        $pathCandidates.Add([string]$manifest.path_entry)
    }
    $pathCandidates.Add($binDir)
    if ($null -ne $defaultRootFull -and $resolvedRoot.Equals($defaultRootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        $pathCandidates.Add("%LOCALAPPDATA%\Programs\Blood\bin")
    }

    $pathChanged = $false
    if (Test-BloodShouldRemoveUserPath -Manifest $manifest -NoPathUpdate:$NoPathUpdate) {
        $pRes = Remove-BloodUserPathRegistry -EntriesToRemove @($pathCandidates) -RegistrySubKey $EnvRegistrySubKey
        $pathChanged = [bool]$pRes.Changed
        if ($pathChanged) {
            $isEnvSubKey = ([string]::IsNullOrWhiteSpace($EnvRegistrySubKey) -or $EnvRegistrySubKey.Equals("Environment", [System.StringComparison]::OrdinalIgnoreCase))
            if ($isEnvSubKey) {
                Write-Host "Removed Blood bin entry from user PATH (REG_EXPAND_SZ preserved) and broadcast WM_SETTINGCHANGE."
            } else {
                Write-Host "Removed Blood bin entry from user PATH (REG_EXPAND_SZ preserved)."
            }
        }
    } elseif ($NoPathUpdate) {
        Write-Host "Skipped user PATH update (-NoPathUpdate)."
    } else {
        Write-Host "Skipped user PATH removal (manifest records path_updated=false; pre-existing PATH entry preserved)."
    }

    $removedFiles = New-Object System.Collections.Generic.List[string]
    $deferredFiles = New-Object System.Collections.Generic.List[string]
    $deferredSet = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    $bloodBinaryDeferred = $false
    $ts = New-BloodTombstoneStamp

    # 2. Remove manifest-owned files non-recursively (uninstall.ps1, std-store.current, and
    #    files inside owned std-store slots are separated into their own plan roles).
    foreach ($pf in @($plan.Files)) {
        $renameOnLock = -not (Test-BloodUninstallBloodBinaryTombstoneRelPath -RelativePath $pf.RelNorm)
        $res = Remove-BloodPathOrDefer `
            -Root $resolvedRoot `
            -ExtendedPath $pf.Ext `
            -DisplayPath $pf.Full `
            -DeferredSet $deferredSet `
            -DeferredFiles $deferredFiles `
            -RenameOnLock:$renameOnLock `
            -TombstoneStamp $ts `
            -WarnLabel $pf.Raw
        if ($res.Status -eq "Removed") {
            $removedFiles.Add($pf.Raw)
        } elseif (($res.Status -eq "Deferred" -or $res.Status -eq "AlreadyDeferred") -and
            (Test-BloodUninstallBloodBinaryRelPath -RelativePath $pf.RelNorm)) {
            $bloodBinaryDeferred = $true
        }
    }

    # 3. Clean up unlocked installer-owned bin\ tombstones BEFORE touching std-store.current
    #    or std-store slots, so a rerun while a previously renamed bin\.blood.old-*.exe is
    #    still running preserves the active std-store until that process exits.
    if (Invoke-BloodTombstoneSweep `
        -Root $resolvedRoot `
        -ManifestTombstones @($plan.BinTombstones) `
        -ScanScopes @(@{ Dir = $binDir; Scope = "bin" }) `
        -OwnedFiles @($plan.OwnedFileRels) `
        -OwnedDirs @($plan.OwnedDirRels) `
        -DeferredSet $deferredSet `
        -DeferredFiles $deferredFiles `
        -DetectBloodBinary) {
        $bloodBinaryDeferred = $true
    }

    # Remove or defer share\blood\std-store.current once Blood executable status is known.
    if ($plan.ManageCurrentPtr) {
        if ($bloodBinaryDeferred) {
            try {
                $ptrAttrs = Get-BloodAttributesOrNull -Path $currentPtrExt
                if ($null -ne $ptrAttrs) {
                    if ($deferredSet.Add($currentPtrExt)) { $deferredFiles.Add($currentPtrPath) }
                    Write-Warning "Deferred removal of '$currentPtrRel' because a Blood executable is still in use. Close running blood processes and re-run uninstall.ps1 to finish cleanup."
                }
            } catch {
                $ptrErr = $_
                if (-not (Test-BloodUninstallLockException -ErrorRecord $ptrErr)) { throw $ptrErr }
                if ($deferredSet.Add($currentPtrExt)) { $deferredFiles.Add($currentPtrPath) }
                Write-Warning "Could not inspect '$currentPtrPath': $ptrErr"
            }
        } else {
            $ptrRes = Remove-BloodPathOrDefer `
                -Root $resolvedRoot `
                -ExtendedPath $currentPtrExt `
                -DisplayPath $currentPtrPath `
                -DeferredSet $deferredSet `
                -DeferredFiles $deferredFiles
            if ($ptrRes.Status -eq "Removed") {
                $removedFiles.Add($currentPtrRel)
            }
        }
    }

    # 4. Remove ONLY manifest-owned directories (never blindly sweeping unrelated share\blood\std-store*
    #    directories absent from the manifest). Defer owned std-store slots while a Blood executable is
    #    still deferred, and remove unlocked std-store slots all-or-nothing from their live path via
    #    rename-to-tombstone so an open descendant file or mapping handle blocks the rename instead of
    #    leaving the slot partially deleted; once handles are closed, the live path is still removed
    #    all-or-nothing via the tombstone rename.
    foreach ($pd in (@($plan.Slots) + @($plan.Dirs))) {
        $isSlot = ($pd.Role -eq "Slot")
        try {
            $dirAttrs = Get-BloodAttributesOrNull -Path $pd.Ext
        } catch {
            $dirErr = $_
            if (-not (Test-BloodUninstallLockException -ErrorRecord $dirErr)) { throw $dirErr }
            if ($deferredSet.Add($pd.Ext)) { $deferredFiles.Add($pd.Full) }
            Write-Warning "Could not inspect directory '$($pd.Raw)': $dirErr"
            continue
        }
        if ($null -eq $dirAttrs) { continue }
        if ($isSlot -and $bloodBinaryDeferred) {
            if ($deferredSet.Add($pd.Ext)) { $deferredFiles.Add($pd.Full) }
            Write-Warning "Deferred removal of directory '$($pd.Raw)' because a Blood executable is still in use. Close running blood processes and re-run uninstall.ps1 to finish cleanup."
            continue
        }
        if ($isSlot) {
            $rmRes = Remove-BloodStdStoreDirectoryAtomic -Root $resolvedRoot -DirPath $pd.Full
            if ($rmRes.Removed) {
                $removedFiles.Add($pd.Raw)
            } else {
                $defPath = $rmRes.DeferredPath
                $defKey = ConvertTo-BloodExtendedPath -Path $defPath
                if ($deferredSet.Add($defKey)) { $deferredFiles.Add($defPath) }
                $defSuffix = if (-not $defPath.Equals($pd.Full, [System.StringComparison]::OrdinalIgnoreCase)) { " (moved to '$defPath')" } else { "" }
                Write-Warning "Directory '$($pd.Raw)'$defSuffix is locked by a running process (e.g. mapped std-store pack). Close running blood processes and re-run uninstall.ps1 to finish cleanup."
            }
        } elseif (Remove-BloodDirectoryItem -Root $resolvedRoot -DirPath $pd.Full) {
            $removedFiles.Add($pd.Raw)
        } elseif (-not (Test-BloodPathMissingSafe -ExtendedPath $pd.Ext)) {
            if ($deferredSet.Add($pd.Ext)) { $deferredFiles.Add($pd.Full) }
            Write-Warning "Directory '$($pd.Raw)' is locked by a running process (e.g. mapped std-store pack). Close running blood processes and re-run uninstall.ps1 to finish cleanup."
        }
    }

    # 5. Clean up remaining unlocked installer-owned tombstones outside bin\ (never arbitrary
    #    user files/dirs such as '.notes.old-draft\'); remove the manifest and uninstall.ps1
    #    ONLY when no items were deferred. Rename the manifest aside before removing uninstall.ps1
    #    so a locked manifest preserves uninstall.ps1 and a failed uninstall.ps1 removal can move
    #    the manifest back without delete-pending collisions.
    [void](Invoke-BloodTombstoneSweep `
        -Root $resolvedRoot `
        -ManifestTombstones @($plan.OtherTombstones) `
        -ScanScopes @(
            @{ Dir = $shareBloodDir; Scope = "share-blood" },
            @{ Dir = $resolvedRoot; Scope = "root" }
        ) `
        -OwnedFiles @($plan.OwnedFileRels) `
        -OwnedDirs @($plan.OwnedDirRels) `
        -DeferredSet $deferredSet `
        -DeferredFiles $deferredFiles)

    $manifestBackup = $null
    $manifestBackupLeft = $false
    if ($deferredFiles.Count -eq 0) {
        if ($null -eq $plan.OwnedUninstall) {
            [void](Remove-BloodPathOrDefer `
                -Root $resolvedRoot `
                -ExtendedPath $manifestExt `
                -DisplayPath $manifestPath `
                -DeferredSet $deferredSet `
                -DeferredFiles $deferredFiles)
        } else {
            $manifestMoved = $false
            $manifestBackup = New-BloodTombstonePath -ExtendedPath $manifestExt -DisplayPath $manifestPath -Stamp $ts -PreserveExtension
            try {
                Assert-BloodOwnedPathChainSafe -Root $resolvedRoot -Path $manifestExt
                $curManifestAttrs = Get-BloodAttributesOrNull -Path $manifestExt
                if ($null -ne $curManifestAttrs) {
                    if (($curManifestAttrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                        throw "Refusing to uninstall: ownership manifest '$manifestPath' is a reparse point (junction or symlink), which is not supported."
                    }
                    Assert-BloodPathNotUnexpectedDirectory -Attributes $curManifestAttrs -DisplayPath $manifestPath
                    [System.IO.File]::Move($manifestExt, $manifestBackup.ExtendedPath)
                    $manifestMoved = $true
                }
            } catch {
                $mErr = $_
                if (Test-BloodPathMissingSafe -ExtendedPath $manifestExt) {
                    $manifestMoved = $false
                } elseif (Test-BloodUninstallLockException -ErrorRecord $mErr) {
                    if ($deferredSet.Add($manifestExt)) { $deferredFiles.Add($manifestPath) }
                    Write-Warning "Could not remove '$manifestPath': $mErr"
                } else {
                    throw $mErr
                }
            }

            if ($deferredFiles.Count -eq 0) {
                $un = $plan.OwnedUninstall
                try {
                    if (Remove-BloodFileNonRecursive -Root $resolvedRoot -Path $un.Ext -DisplayPath $un.Raw) {
                        $removedFiles.Add($un.Raw)
                    }
                } catch {
                    $unErr = $_
                    if (-not (Test-BloodPathMissingSafe -ExtendedPath $un.Ext)) {
                        $restoreErr = $null
                        if ($manifestMoved) {
                            try {
                                [System.IO.File]::Move($manifestBackup.ExtendedPath, $manifestExt)
                                $manifestMoved = $false
                            } catch {
                                $restoreErr = $_
                            }
                        }
                        if ($null -ne $restoreErr) {
                            throw "Could not remove '$($un.Raw)' ($($unErr.Exception.Message)) and failed to restore ownership manifest '$manifestPath' ($($restoreErr.Exception.Message)). Manifest backup may remain at '$($manifestBackup.DisplayPath)'."
                        }
                        if (-not (Test-BloodUninstallLockException -ErrorRecord $unErr)) {
                            throw $unErr
                        }
                        if ($deferredSet.Add($un.Ext)) { $deferredFiles.Add($un.Full) }
                        Write-Warning "Could not remove '$($un.Raw)': $unErr"
                    }
                }
            }

            if ($deferredFiles.Count -eq 0 -and $manifestMoved) {
                try {
                    [void](Remove-BloodFileNonRecursive -Root $resolvedRoot -Path $manifestBackup.ExtendedPath -DisplayPath $manifestBackup.DisplayPath)
                    $manifestMoved = $false
                } catch {
                    $mbErr = $_
                    if (Test-BloodPathMissingSafe -ExtendedPath $manifestBackup.ExtendedPath) {
                        $manifestMoved = $false
                    } elseif (Test-BloodUninstallLockException -ErrorRecord $mbErr) {
                        $manifestBackupLeft = $true
                        if ($deferredSet.Add($manifestBackup.ExtendedPath)) { $deferredFiles.Add($manifestBackup.DisplayPath) }
                        Write-Warning "Removed '$($plan.OwnedUninstall.Raw)', but could not remove manifest backup '$($manifestBackup.DisplayPath)': $mbErr"
                    } else {
                        throw $mbErr
                    }
                }
            }
        }
    }

    # 6. Prune empty owned parent directories (never delete user-added files!)
    [void](Remove-BloodDirIfEmpty $binDir)
    [void](Remove-BloodDirIfEmpty $shareBloodDir)
    [void](Remove-BloodDirIfEmpty (Join-Path $resolvedRoot "share"))
    $rootRemoved = Remove-BloodDirIfEmpty $resolvedRoot

    # 7. User cache/data preservation (%LOCALAPPDATA%\blood kept unless -PurgeCache)
    $cacheDir = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        Join-Path $env:LOCALAPPDATA "blood"
    } else {
        Join-Path ([System.Environment]::GetFolderPath("LocalApplicationData")) "blood"
    }
    $cachePurged = $false
    if ($PurgeCache) {
        if (Test-Path -LiteralPath $cacheDir) {
            Remove-Item -LiteralPath $cacheDir -Recurse -Force
            $cachePurged = $true
            Write-Host "Purged Blood cache/data directory: $cacheDir"
        } else {
            Write-Host "No Blood cache/data directory found at: $cacheDir"
        }
    } else {
        Write-Host "Preserved user caches/keys in '$cacheDir' (pass -PurgeCache to remove)."
    }

    if ($rootRemoved) {
        Write-Host "Blood uninstalled cleanly from: $resolvedRoot"
    } elseif ($manifestBackupLeft) {
        Write-Host "Partially uninstalled Blood from: $resolvedRoot (removed uninstall.ps1, but could not remove manifest backup '$($manifestBackup.DisplayPath)'; remove it manually once unlocked)."
    } elseif ($deferredFiles.Count -gt 0) {
        Write-Host "Partially uninstalled Blood from: $resolvedRoot ($($deferredFiles.Count) locked item(s) deferred; kept uninstall.ps1 and .blood-install-manifest.json; close running blood processes and re-run uninstall.ps1 to finish cleanup)."
    } else {
        $remainingEntries = @(Get-ChildItem -LiteralPath $resolvedRoot -Force -ErrorAction SilentlyContinue)
        if ($remainingEntries.Count -gt 0) {
            Write-Host "Removed Blood-owned files from: $resolvedRoot (preserved non-owned user files)."
        } else {
            Write-Host "Removed Blood-owned files from: $resolvedRoot (directory could not be removed; it may be in use as a working directory)."
        }
    }

    return [pscustomobject]@{
        InstallRoot   = $resolvedRoot
        RemovedCount  = $removedFiles.Count
        DeferredCount = $deferredFiles.Count
        RootRemoved   = $rootRemoved
        PathChanged   = $pathChanged
        CachePurged   = $cachePurged
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    [void](Invoke-BloodUninstall `
        -InstallRoot $InstallRoot `
        -NoPathUpdate:$NoPathUpdate `
        -PurgeCache:$PurgeCache `
        -EnvRegistrySubKey $EnvRegistrySubKey)
}
