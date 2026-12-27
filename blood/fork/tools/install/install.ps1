#Requires -Version 5.1

<#
.SYNOPSIS
    Per-user, zero-UAC Windows installer and lock-safe atomic upgrader for Blood.

.DESCRIPTION
    Installs or upgrades Blood into %LOCALAPPDATA%\Programs\Blood (or -InstallRoot)
    from a verified blood-<ver>-windows-x86_64.zip archive:
      - Verifies SHA-256 against SHA256SUMS.txt BEFORE extracting any bytes (fail-closed).
      - Optionally verifies the caller-supplied release manifest digest (-ExpectedSha256)
        against SHA256SUMS.txt before download and before extraction, and against the
        archive's actual SHA-256 before extraction (fail-closed).
      - Limits offline archive snapshots to 512 MiB.
      - Extracts into a same-volume .stage-<guid> directory with Zip-Slip path guards.
      - Smoke-runs .stage-<guid>\bin\blood.exe --version before modifying live files.
      - Places versioned share\blood\std-store-<ver>-<sha12> side-by-side FIRST (or reuses
        an existing matching slot in place; never moves legacy share\blood\std-store on the
        critical path), leaf-renames bin\* executables to bin\.*.old-<ts><ext>, atomically
        switches share\blood\std-store.current, swaps root files, and retires orphaned files
        from the prior manifest so upgrades succeed with zero downtime even while blood.exe
        is running with memory-mapped std-store packs open.
      - Rolls back moved backups on any swap fault and reports cleanly if rollback was complete
        or partial.
      - Writes an ownership manifest (.blood-install-manifest.json) BEFORE updating user PATH,
        preserves path_updated across upgrades, and opportunistically reaps unlocked tombstones
        and inactive share\blood\std-store* directories.
      - Updates HKCU\Environment\Path strictly via RegistryValueOptions.DoNotExpandEnvironmentNames
        and RegistryValueKind.ExpandString (preserving REG_EXPAND_SZ) and broadcasts
        WM_SETTINGCHANGE("Environment") via SendMessageTimeoutW(..., SMTO_ABORTIFHUNG, 2000).
      - Runs a non-blocking toolchain doctor check for LLVM-C.dll, clang.exe, lld-link.exe,
        and Windows SDK / MSVC import libraries.
    Downloads require a temp filesystem that supports protected Windows ACLs. The
    temp path and its ancestors must prevent other users from redirecting the path
    or renaming/removing installer-created directories. Inherited temp permissions
    need not be private.

.EXAMPLE
    # Offline / CI install without touching HKCU\Environment:
    pwsh -File tools/install/install.ps1 -ArchivePath dist\blood-0.1.0-windows-x86_64.zip `
        -ChecksumsPath dist\SHA256SUMS.txt -InstallRoot C:\tmp\blood-test -NoPathUpdate

.EXAMPLE
    # Online release install:
    pwsh -File tools/install/install.ps1 -Version 0.1.0
#>
[CmdletBinding()]
param(
    [string]$Version = "latest",
    [string]$Repo = "anomalyco/blood",
    [string]$Arch = "",
    [string]$ArchivePath = "",
    [string]$ChecksumsPath = "",
    [string]$ArchiveUrl = "",
    [string]$ChecksumsUrl = "",
    [string]$ExpectedSha256 = "",
    [string]$InstallRoot = "",
    [switch]$NoPathUpdate,
    [switch]$SkipDoctor,
    [string]$EnvRegistrySubKey = "Environment"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Pure helpers (safe to unit-test by dot-sourcing tools/install/install.ps1)
# ---------------------------------------------------------------------------

function Normalize-BloodPathSegment {
    param([string]$Segment)
    if ($null -eq $Segment) { return "" }
    $s = $Segment.Trim()
    if ($s.Length -ge 2 -and $s.StartsWith('"') -and $s.EndsWith('"')) {
        $s = $s.Substring(1, $s.Length - 2).Trim()
    }
    if ($s.Length -eq 0) { return "" }
    $s = $s.Replace('/', '\')
    while ($s.Length -gt 1 -and $s.EndsWith('\')) {
        # Preserve drive roots like C:\
        if ($s.Length -eq 3 -and [char]::IsLetter($s[0]) -and $s[1] -eq ':' -and $s[2] -eq '\') {
            break
        }
        $s = $s.Substring(0, $s.Length - 1)
    }
    return $s
}

function Expand-BloodEnvVars {
    param([string]$Value)
    if ([string]::IsNullOrEmpty($Value)) { return "" }
    return [System.Environment]::ExpandEnvironmentVariables($Value)
}

function Add-BloodUserPathEntry {
    <#
    .SYNOPSIS
        Pure user PATH append with case-insensitive deduplication against both raw
        and environment-expanded forms while preserving all existing %VAR% tokens verbatim.
    #>
    param(
        [AllowEmptyString()]
        [string]$RawPath,
        [Parameter(Mandatory = $true)]
        [string]$EntryToAdd,
        [string]$ExpandedEntry = ""
    )

    $rawTarget = Normalize-BloodPathSegment $EntryToAdd
    if ([string]::IsNullOrWhiteSpace($rawTarget)) {
        throw "EntryToAdd must not be empty."
    }
    $expTarget = Normalize-BloodPathSegment $(if ([string]::IsNullOrWhiteSpace($ExpandedEntry)) { Expand-BloodEnvVars $rawTarget } else { $ExpandedEntry })

    $parts = New-Object System.Collections.Generic.List[string]
    $alreadyPresent = $false

    if (-not [string]::IsNullOrEmpty($RawPath)) {
        foreach ($piece in ($RawPath -split ';')) {
            $trimmed = $piece.Trim()
            if ($trimmed.Length -eq 0) { continue }
            $parts.Add($trimmed)

            $normRaw = Normalize-BloodPathSegment $trimmed
            $normExp = Normalize-BloodPathSegment (Expand-BloodEnvVars $trimmed)
            if ($normRaw.Equals($rawTarget, [System.StringComparison]::OrdinalIgnoreCase) -or
                $normRaw.Equals($expTarget, [System.StringComparison]::OrdinalIgnoreCase) -or
                $normExp.Equals($rawTarget, [System.StringComparison]::OrdinalIgnoreCase) -or
                $normExp.Equals($expTarget, [System.StringComparison]::OrdinalIgnoreCase)) {
                $alreadyPresent = $true
            }
        }
    }

    if ($alreadyPresent) {
        return [pscustomobject]@{
            Changed  = $false
            NewValue = ($parts -join ';')
            Added    = $null
        }
    }

    $parts.Add($rawTarget)
    return [pscustomobject]@{
        Changed  = $true
        NewValue = ($parts -join ';')
        Added    = $rawTarget
    }
}

function Find-BloodArchiveChecksum {
    <#
    .SYNOPSIS
        Parses SHA256SUMS.txt content and returns the expected 64-hex SHA-256 digest
        for an exact ArchiveFileName match (optional leading ./ or .\ only, case-insensitive
        on Windows), failing closed on conflicting duplicate digests, or $null if absent.
    #>
    param(
        [Parameter(Mandatory = $true)]
        [string]$ChecksumsContent,
        [Parameter(Mandatory = $true)]
        [string]$ArchiveFileName
    )

    $want = $ArchiveFileName.Trim()
    if ([string]::IsNullOrWhiteSpace($want)) { return $null }
    if ($want.Contains('/') -or $want.Contains('\')) {
        $want = [System.IO.Path]::GetFileName($want.Replace('/', '\'))
    }
    if ([string]::IsNullOrWhiteSpace($want)) { return $null }

    $matchedDigest = $null
    foreach ($rawLine in ($ChecksumsContent -split "`r?`n")) {
        $line = $rawLine.Trim()
        if ($line.Length -eq 0 -or $line.StartsWith('#')) { continue }
        if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
            $digest = $Matches[1].ToLowerInvariant()
            $entryName = $Matches[2].Trim()
            if ($entryName.StartsWith('./') -or $entryName.StartsWith('.\')) {
                $entryName = $entryName.Substring(2)
            }
            if ($entryName.Contains('/') -or $entryName.Contains('\')) {
                continue
            }
            if ($entryName.Equals($want, [System.StringComparison]::OrdinalIgnoreCase)) {
                if ($null -ne $matchedDigest -and -not $matchedDigest.Equals($digest, [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "Fail-closed checksum verification: conflicting SHA-256 entries for '$want' in SHA256SUMS.txt."
                }
                $matchedDigest = $digest
            }
        }
    }
    return $matchedDigest
}

function Get-BloodFileSha256 {
    param(
        [Parameter(Mandatory = $true, ParameterSetName = 'Path')][string]$Path,
        [Parameter(Mandatory = $true, ParameterSetName = 'Stream')][System.IO.Stream]$Stream
    )
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        if ($PSCmdlet.ParameterSetName -eq 'Path') { $Stream = [System.IO.File]::OpenRead($Path) }
        $hashBytes = $sha.ComputeHash($Stream)
        return ([System.BitConverter]::ToString($hashBytes)).Replace('-', '').ToLowerInvariant()
    } finally {
        if ($PSCmdlet.ParameterSetName -eq 'Path' -and $null -ne $Stream) { $Stream.Dispose() }
        $sha.Dispose()
    }
}

function Test-BloodZipEntrySafe {
    param(
        [Parameter(Mandatory = $true)]
        [string]$StageRootFull,
        [Parameter(Mandatory = $true)]
        [string]$EntryFullName
    )

    if ([string]::IsNullOrWhiteSpace($EntryFullName)) { return $false }
    $rel = $EntryFullName.Replace('/', '\')
    if ($rel.StartsWith('\') -or $rel.Contains(':')) { return $false }

    $rootWithSep = $StageRootFull.TrimEnd('\') + '\'
    $candidate = [System.IO.Path]::GetFullPath((Join-Path $StageRootFull $rel))
    return $candidate.StartsWith($rootWithSep, [System.StringComparison]::OrdinalIgnoreCase)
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
    if ($ext.Length -gt 1 -and $ext.EndsWith('\')) {
        $trimmed = $ext.TrimEnd('\')
        if ($trimmed.Length -eq 6 -and $trimmed.StartsWith('\\?\') -and [char]::IsLetter($trimmed[4]) -and $trimmed[5] -eq ':') {
            return $trimmed + '\'
        }
        return $trimmed
    }
    return $ext
}

function Resolve-BloodFileSystemPath {
    <#
    .SYNOPSIS
        Resolves a filesystem path against PowerShell's current location rather
        than the process working directory, allowing paths that
        do not exist yet and rejecting non-FileSystem PowerShell providers.
        Matches Resolve-BloodUninstallFileSystemPath in uninstall.ps1 because
        install.ps1 is distributed standalone.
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
        [AllowNull()]$Manifest
    )

    foreach ($relDir in @("bin", "share", "share\blood", "share\blood\skill", "share\blood\migrations")) {
        $fullDir = [System.IO.Path]::GetFullPath((Join-Path $Root $relDir))
        Assert-BloodDestinationPathChainSafe -Root $Root -Path $fullDir -IncludePath
    }
    if ($null -eq $Manifest) { return }
    foreach ($spec in @(
        @{ Prop = "owned_files"; Label = "owned_files" },
        @{ Prop = "owned_dirs"; Label = "owned_dirs" },
        @{ Prop = "owned_tombstones"; Label = "owned_tombstones" }
    )) {
        $prop = $Manifest.PSObject.Properties[$spec.Prop]
        if ($null -eq $prop) { continue }
        foreach ($entry in @($prop.Value)) {
            $relStr = ([string]$entry).Replace('/', '\')
            if ([string]::IsNullOrWhiteSpace($relStr)) {
                throw "Refusing unsafe manifest $($spec.Label) entry: '$entry'"
            }
            if (-not (Test-BloodPathInsideRoot -RootFull $Root -RelativePath $relStr)) {
                throw "Refusing unsafe manifest $($spec.Label) entry: '$entry'"
            }
            $fullPath = [System.IO.Path]::GetFullPath((Join-Path $Root $relStr))
            Assert-BloodDestinationPathChainSafe -Root $Root -Path $fullPath
        }
    }
    $slotProp = $Manifest.PSObject.Properties['std_store_slot']
    if ($null -ne $slotProp -and -not [string]::IsNullOrWhiteSpace([string]$slotProp.Value)) {
        $slotRel = "share\blood\$([string]$slotProp.Value)"
        if (-not (Test-BloodPathInsideRoot -RootFull $Root -RelativePath $slotRel)) {
            throw "Refusing unsafe manifest std_store_slot entry: '$($slotProp.Value)'"
        }
        $slotFull = [System.IO.Path]::GetFullPath((Join-Path $Root $slotRel))
        Assert-BloodDestinationPathChainSafe -Root $Root -Path $slotFull
    }
}

function New-BloodDirectoryForce {
    param([Parameter(Mandatory = $true)][string]$Path)

    $fsPath = if ($Path.Length -ge 240) { ConvertTo-BloodExtendedPath -Path $Path } else { $Path }
    [System.IO.Directory]::CreateDirectory($fsPath) | Out-Null
}

function New-BloodPrivateDownloadDirectory {
    $path = Join-Path ([System.IO.Path]::GetTempPath()) ("blood-dl-" + [guid]::NewGuid().ToString('N'))
    $directory = [System.IO.DirectoryInfo]::new($path)
    if ($directory.Exists) { throw "Download temp directory already exists: $path" }
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
    try {
        $security = [System.Security.AccessControl.DirectorySecurity]::new()
        $security.SetOwner($identity.User)
        $security.SetAccessRuleProtection($true, $false)
        $security.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
            $identity.User, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
        try {
            if ($PSVersionTable.PSEdition -eq 'Core') {
                [System.IO.FileSystemAclExtensions]::Create($directory, $security)
            } else {
                $directory.Create($security)
            }
            $sections = [System.Security.AccessControl.AccessControlSections]::Owner -bor [System.Security.AccessControl.AccessControlSections]::Access
            $actual = Get-Acl -LiteralPath $path
            if ($actual.GetSecurityDescriptorSddlForm($sections) -cne $security.GetSecurityDescriptorSddlForm($sections)) {
                throw "Cannot establish private download temp directory ACL: $path"
            }
        } catch {
            try { $directory.Delete($false) } catch {}
            throw
        }
    } finally { $identity.Dispose() }
    return $path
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

function Get-BloodStdStoreSlotName {
    param(
        [Parameter(Mandatory = $true)][string]$Version,
        [Parameter(Mandatory = $true)][string]$Sha256
    )

    $ver = $Version.Trim()
    if ([string]::IsNullOrWhiteSpace($ver)) { $ver = "unknown" }
    $safeVer = ($ver -replace '[^A-Za-z0-9._-]', '-') -replace '\.\.+', '.'
    $safeVer = $safeVer.Trim('.')
    if ([string]::IsNullOrWhiteSpace($safeVer)) { $safeVer = "unknown" }
    $shaClean = ($Sha256.Trim().ToLowerInvariant() -replace '[^0-9a-f]', '')
    if ($shaClean.Length -gt 12) { $shaClean = $shaClean.Substring(0, 12) }
    if ([string]::IsNullOrWhiteSpace($shaClean)) { $shaClean = "000000000000" }
    $maxVerLen = 128 - ("std-store--".Length + $shaClean.Length)
    if ($safeVer.Length -gt $maxVerLen) {
        $safeVer = $safeVer.Substring(0, $maxVerLen).TrimEnd('.')
    }
    return "std-store-$safeVer-$shaClean"
}

function Test-BloodOwnedStdStoreDirName {
    <#
    .SYNOPSIS
        Returns $true only for installer-owned share\blood std-store directory names:
        the legacy exact 'std-store' directory or a versioned 'std-store-<ver>-<sha12>' slot.
        Never matches arbitrary user directories such as 'std-store-notes' or 'std-store-user-custom'.
    #>
    param([string]$Name)
    if ([string]::IsNullOrWhiteSpace($Name)) { return $false }
    if ($Name.Equals("std-store", [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    return ($Name -match '^std-store-[A-Za-z0-9._-]+-[0-9a-fA-F]{12}$')
}

function Test-BloodStdStoreOwnedDirRelPath {
    <#
    .SYNOPSIS
        Returns $true when a canonical install-root-relative path (no '..' segments)
        refers to an installer-owned
        share\blood std-store directory (legacy 'std-store', versioned
        'std-store-<ver>-<sha12>', or a recorded prior/active slot name) or a
        descendant directory inside it.
    #>
    param(
        [AllowNull()][AllowEmptyString()][string]$RelativePath,
        [string[]]$SlotNames = @()
    )

    if ([string]::IsNullOrWhiteSpace($RelativePath)) { return $false }
    $rel = $RelativePath.Replace('/', '\').TrimEnd('\')
    if (-not $rel.StartsWith("share\blood\", [System.StringComparison]::OrdinalIgnoreCase)) { return $false }
    $rest = $rel.Substring(12)
    $slashIdx = $rest.IndexOf('\')
    $leaf = if ($slashIdx -ge 0) { $rest.Substring(0, $slashIdx) } else { $rest }
    if ([string]::IsNullOrWhiteSpace($leaf)) { return $false }
    if (Test-BloodOwnedStdStoreDirName -Name $leaf) { return $true }
    foreach ($sn in $SlotNames) {
        if (-not [string]::IsNullOrWhiteSpace($sn) -and $leaf.Equals($sn.Trim(), [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

function Get-BloodOrphanDirTombstonePath {
    <#
    .SYNOPSIS
        Chooses a tombstone path for a retired owned directory within the legacy
        247-character Win32 directory-path limit (below MAX_PATH 260 and the
        255-character NTFS component limit) so deferred manifest entries stay
        readable by Path.GetFullPath and Test-Path when LongPathsEnabled is 0.
        Prefers the original leaf in ParentDir, then a short '.d.old-<Stamp>'
        leaf in ParentDir, then the first directory in FallbackDirs that fits
        (or the shortest candidate if every directory already exceeds 247 chars).
    #>
    param(
        [Parameter(Mandatory = $true)][string]$ParentDir,
        [Parameter(Mandatory = $true)][string]$LeafName,
        [Parameter(Mandatory = $true)][string]$Stamp,
        [string[]]$FallbackDirs = @()
    )

    $maxPathLen = 247
    $parentPrefix = $ParentDir.TrimEnd('\') + '\'
    $fullName = ".$LeafName.old-$Stamp"
    if (($parentPrefix.Length + $fullName.Length) -le $maxPathLen) {
        return ($parentPrefix + $fullName)
    }
    $shortName = ".d.old-$Stamp"
    $best = $parentPrefix + $shortName
    if ($best.Length -le $maxPathLen) {
        return $best
    }
    foreach ($fb in $FallbackDirs) {
        if ([string]::IsNullOrWhiteSpace($fb)) { continue }
        $candPath = $fb.TrimEnd('\') + '\' + $shortName
        if ($candPath.Length -le $maxPathLen) {
            return $candPath
        }
        if ($candPath.Length -lt $best.Length) {
            $best = $candPath
        }
    }
    return $best
}

function Test-BloodOwnedTombstoneItem {
    <#
    .SYNOPSIS
        Returns $true only when an item is an installer-owned tombstone matching both the exact
        UTC tombstone naming format and installer ownership (manifest owned_files / owned_dirs
        or owned std-store slot format). Never matches unrelated user files or directories such
        as '.notes.old-draft\'.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][bool]$IsDirectory,
        [Parameter(Mandatory = $true)][string]$Scope,
        [string[]]$OwnedFiles = @(),
        [string[]]$OwnedDirs = @()
    )

    if ([string]::IsNullOrWhiteSpace($Name)) { return $false }
    if ($Scope -eq "share-blood") {
        if (-not $IsDirectory) { return $false }
        if ($Name -notmatch '^\.(.+)\.old-\d{8}T\d{9}Z(?:-[0-9a-fA-F]{6})?$') { return $false }
        $slotName = $Matches[1]
        if (Test-BloodOwnedStdStoreDirName -Name $slotName) { return $true }
        $relDir = "share\blood\$slotName"
        foreach ($od in $OwnedDirs) {
            if (([string]$od).Replace('/', '\').Equals($relDir, [System.StringComparison]::OrdinalIgnoreCase)) {
                return $true
            }
        }
        return $false
    }

    if ($IsDirectory) { return $false }
    if ($Name -notmatch '^\.(.+)\.old-\d{8}T\d{9}Z(?:-[0-9a-fA-F]{6})?(\.[^.\\/:*?"<>|]+)?$') { return $false }
    $origName = $Matches[1] + $(if ($Matches.ContainsKey(2) -and $null -ne $Matches[2]) { $Matches[2] } else { "" })
    $relFile = if ($Scope -eq "bin") { "bin\$origName" } else { $origName }
    foreach ($of in $OwnedFiles) {
        if (([string]$of).Replace('/', '\').Equals($relFile, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

function Test-BloodStdStoreK2Valid {
    <#
    .SYNOPSIS
        Validates a K2 std-store: non-empty sysroot.k2 plus a sealed non-empty
        k2-std\<hex-key>\std.pack. Legacy V1 stores never pass.
    #>
    param([Parameter(Mandatory = $true)][string]$StdStoreDir)

    try {
        if ([string]::IsNullOrWhiteSpace($StdStoreDir)) { return $false }
        $raw = if ([System.IO.Path]::IsPathRooted($StdStoreDir)) { $StdStoreDir } else { [System.IO.Path]::GetFullPath($StdStoreDir) }
        $root = $raw.TrimEnd('\')
        if (-not ($root.StartsWith('\\?\') -or $root.StartsWith('\\.\'))) {
            $root = if ($root.StartsWith('\\')) { '\\?\UNC\' + $root.Substring(2) } else { '\\?\' + $root }
        }
        $manifest = $root + '\sysroot.k2'
        if (-not [System.IO.File]::Exists($manifest) -or ([System.IO.FileInfo]::new($manifest)).Length -le 0) { return $false }
        $k2Dir = $root + '\k2-std'
        if (-not [System.IO.Directory]::Exists($k2Dir)) { return $false }
        $foundPack = $false
        foreach ($keyDir in [System.IO.Directory]::GetDirectories($k2Dir)) {
            $keyName = $keyDir.Substring($keyDir.LastIndexOf('\') + 1)
            if ($keyName -notmatch '^[0-9a-fA-F]+$') { continue }
            $pack = $keyDir.TrimEnd('\') + '\std.pack'
            if (-not [System.IO.File]::Exists($pack)) { continue }
            if (([System.IO.FileInfo]::new($pack)).Length -le 0) { return $false }
            $foundPack = $true
        }
        return $foundPack
    } catch {
        return $false
    }
}

function Test-BloodStdStoreSlotIntact {
    <#
    .SYNOPSIS
        Validates that an existing live K2 std-store slot matches the staged store before
        reusing it in place: non-empty sysroot.k2 matches byte-for-byte, a sealed non-empty
        k2-std\<hex-key>\std.pack exists, every staged file exists with matching length and
        streamed SHA-256 content equality, and K2 proof file UTC mtimes match exactly. Any
        mismatch returns $false so install replaces the slot transactionally without editing
        live files. Uses .NET extended paths beyond MAX_PATH.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$LiveSlotDir,
        [Parameter(Mandatory = $true)][string]$StagedStdStoreDir
    )

    try {
        if (-not (Test-BloodStdStoreK2Valid -StdStoreDir $StagedStdStoreDir) -or
            -not (Test-BloodStdStoreK2Valid -StdStoreDir $LiveSlotDir)) {
            return $false
        }
        $liveRoot = $LiveSlotDir.TrimEnd('\')
        if (-not ($liveRoot.StartsWith('\\?\') -or $liveRoot.StartsWith('\\.\'))) {
            $liveRoot = if ($liveRoot.StartsWith('\\')) { '\\?\UNC\' + $liveRoot.Substring(2) } else { '\\?\' + $liveRoot }
        }
        $stagedRoot = $StagedStdStoreDir.TrimEnd('\')
        if (-not ($stagedRoot.StartsWith('\\?\') -or $stagedRoot.StartsWith('\\.\'))) {
            $stagedRoot = if ($stagedRoot.StartsWith('\\')) { '\\?\UNC\' + $stagedRoot.Substring(2) } else { '\\?\' + $stagedRoot }
        }
        if (-not (Test-BloodFileBytesEqual -PathA ($liveRoot + '\sysroot.k2') -PathB ($stagedRoot + '\sysroot.k2'))) {
            return $false
        }
        $stagedK2 = $stagedRoot + '\k2-std'
        $liveK2 = $liveRoot + '\k2-std'
        if (-not [System.IO.Directory]::Exists($stagedK2) -or -not [System.IO.Directory]::Exists($liveK2)) { return $false }
        $stagedFiles = @([System.IO.Directory]::GetFiles($stagedK2, '*', [System.IO.SearchOption]::AllDirectories))
        if ($stagedFiles.Count -eq 0) { return $false }
        foreach ($sf in $stagedFiles) {
            $rel = $sf.Substring($stagedK2.Length + 1)
            $liveFile = $liveK2 + '\' + $rel
            if (-not [System.IO.File]::Exists($liveFile)) { return $false }
            $sfInfo = [System.IO.FileInfo]::new($sf)
            $liveInfo = [System.IO.FileInfo]::new($liveFile)
            if ($sfInfo.Length -ne $liveInfo.Length) { return $false }
            if ([System.IO.Path]::GetFileName($sf) -ieq 'std.pack' -and $sfInfo.Length -le 0) { return $false }
            if (-not (Test-BloodFileBytesEqual -PathA $sf -PathB $liveFile)) { return $false }
            if ($rel -match '^[0-9a-fA-F]+\\proofs\\') {
                if ([System.IO.File]::GetLastWriteTimeUtc($sf).Ticks -ne [System.IO.File]::GetLastWriteTimeUtc($liveFile).Ticks) { return $false }
            }
        }
        return $true
    } catch {
        return $false
    }
}

function Select-BloodReleaseTag {
    <#
    .SYNOPSIS
        Extracts the first non-draft, non-prerelease tag_name from a GitHub releases API response
        safely under Set-StrictMode -Version Latest without throwing PropertyNotFoundException
        on empty arrays, $null, or objects lacking draft/prerelease/tag_name/assets properties.
        When -WindowsArch is set, also requires a matching blood-<ver>-windows-<arch>.zip asset.
    #>
    param(
        [AllowNull()]
        $Releases,
        [string]$WindowsArch = ""
    )

    if ($null -eq $Releases) { return $null }
    $items = @($Releases)
    $checkZip = -not [string]::IsNullOrWhiteSpace($WindowsArch)
    foreach ($item in $items) {
        if ($null -eq $item) { continue }
        $draftProp = $item.PSObject.Properties['draft']
        if ($null -ne $draftProp -and [bool]$draftProp.Value) { continue }
        $preProp = $item.PSObject.Properties['prerelease']
        if ($null -ne $preProp -and [bool]$preProp.Value) { continue }
        $tagProp = $item.PSObject.Properties['tag_name']
        if ($null -eq $tagProp) { continue }
        $tagVal = [string]$tagProp.Value
        if ([string]::IsNullOrWhiteSpace($tagVal)) { continue }
        $tag = $tagVal.Trim()
        if ($checkZip) {
            $ver = $tag.TrimStart('v')
            $wantZip = "blood-$ver-windows-$WindowsArch.zip"
            $assetsProp = $item.PSObject.Properties['assets']
            if ($null -eq $assetsProp -or $null -eq $assetsProp.Value) { continue }
            $hasZip = $false
            foreach ($asset in @($assetsProp.Value)) {
                if ($null -eq $asset) { continue }
                $nameProp = $asset.PSObject.Properties['name']
                if ($null -ne $nameProp -and ([string]$nameProp.Value).Equals($wantZip, [System.StringComparison]::Ordinal)) {
                    $hasZip = $true
                    break
                }
            }
            if (-not $hasZip) { continue }
        }
        return $tag
    }
    return $null
}

function Test-BloodFileBytesEqual {
    param(
        [Parameter(Mandatory = $true)][string]$PathA,
        [Parameter(Mandatory = $true)][string]$PathB
    )

    if (-not [System.IO.File]::Exists($PathA) -or -not [System.IO.File]::Exists($PathB)) {
        return $false
    }
    $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
    $fsA = $null
    $fsB = $null
    $shaA = $null
    $shaB = $null
    try {
        $fsA = [System.IO.File]::Open($PathA, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share)
        $fsB = [System.IO.File]::Open($PathB, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share)
        if ($fsA.Length -ne $fsB.Length) { return $false }
        $shaA = [System.Security.Cryptography.SHA256]::Create()
        $shaB = [System.Security.Cryptography.SHA256]::Create()
        $hashA = $shaA.ComputeHash($fsA)
        $hashB = $shaB.ComputeHash($fsB)
        return ([System.BitConverter]::ToString($hashA) -eq [System.BitConverter]::ToString($hashB))
    } finally {
        if ($null -ne $shaA) { $shaA.Dispose() }
        if ($null -ne $shaB) { $shaB.Dispose() }
        if ($null -ne $fsB) { $fsB.Dispose() }
        if ($null -ne $fsA) { $fsA.Dispose() }
    }
}

function Test-BloodLockException {
    <#
    .SYNOPSIS
        Returns $true when ErrorRecord wraps a lock/access I/O exception
        (IOException or UnauthorizedAccessException), excluding path-too-long
        and file/directory-not-found errors. Matches Test-BloodUninstallLockException in
        uninstall.ps1 because install.ps1 is distributed standalone.
    #>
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

function Invoke-BloodWithRetry {
    param(
        [Parameter(Mandatory = $true)]
        [scriptblock]$Action,
        [int]$MaxAttempts = 8,
        [int]$InitialDelayMs = 25,
        [string]$Description = "filesystem operation"
    )

    $delay = $InitialDelayMs
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        try {
            return (& $Action)
        } catch [System.IO.IOException], [System.UnauthorizedAccessException] {
            if ($attempt -ge $MaxAttempts) {
                throw
            }
            [System.Threading.Thread]::Sleep($delay)
            $delay = [Math]::Min($delay * 2, 400)
        }
    }
}

function Send-BloodEnvironmentSettingChange {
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

function Update-BloodUserPathRegistry {
    <#
    .SYNOPSIS
        Appends PathToken to HKCU\Environment\Path using RegistryValueOptions.DoNotExpandEnvironmentNames
        and RegistryValueKind.ExpandString (NEVER [Environment]::SetEnvironmentVariable).
    #>
    param(
        [Parameter(Mandatory = $true)]
        [string]$PathToken,
        [Parameter(Mandatory = $true)]
        [string]$ExpandedBinDir,
        [string]$RegistrySubKey = "Environment"
    )

    $subKey = if ([string]::IsNullOrWhiteSpace($RegistrySubKey)) { "Environment" } else { $RegistrySubKey }
    $envKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($subKey, $true)
    if ($null -eq $envKey) {
        $envKey = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($subKey)
    }
    try {
        $rawPath = [string]$envKey.GetValue(
            "Path",
            "",
            [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        )
        $res = Add-BloodUserPathEntry -RawPath $rawPath -EntryToAdd $PathToken -ExpandedEntry $ExpandedBinDir
        if ($res.Changed) {
            $envKey.SetValue("Path", $res.NewValue, [Microsoft.Win32.RegistryValueKind]::ExpandString)
            if ($subKey.Equals("Environment", [System.StringComparison]::OrdinalIgnoreCase)) {
                Send-BloodEnvironmentSettingChange
            }
        }
    } finally {
        $envKey.Dispose()
    }

    # Update current session PATH immediately (deduplicated) when modifying real Environment.
    $processPathChanged = $false
    if ($subKey.Equals("Environment", [System.StringComparison]::OrdinalIgnoreCase)) {
        $procRes = Add-BloodUserPathEntry -RawPath $env:Path -EntryToAdd $ExpandedBinDir -ExpandedEntry $ExpandedBinDir
        if ($procRes.Changed) {
            $env:Path = $procRes.NewValue
            $processPathChanged = $true
        }
    }

    return [pscustomobject]@{
        Changed        = $res.Changed
        NewValue       = $res.NewValue
        Added          = $res.Added
        ProcessChanged = $processPathChanged
    }
}

function Enable-BloodTls12 {
    try {
        $proto = [Net.ServicePointManager]::SecurityProtocol
        $tls12 = [Net.SecurityProtocolType]::Tls12
        if (($proto -band $tls12) -eq 0) {
            [Net.ServicePointManager]::SecurityProtocol = $proto -bor $tls12
        }
    } catch {
        # .NET 8+ manages TLS negotiation automatically.
    }
}

function Get-BloodHostCanonicalArch {
    if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64") {
        return "aarch64"
    }
    return "x86_64"
}

function Resolve-BloodCanonicalArch {
    param([string]$ArchName)
    if ([string]::IsNullOrWhiteSpace($ArchName)) { return (Get-BloodHostCanonicalArch) }
    switch ($ArchName.Trim().ToLowerInvariant()) {
        "x86_64"  { return "x86_64" }
        "amd64"   { return "x86_64" }
        "x64"     { return "x86_64" }
        "arm64"   { return "aarch64" }
        "aarch64" { return "aarch64" }
        default   { throw "Unsupported Windows architecture '$ArchName' (expected x64/amd64/x86_64 or arm64/aarch64)." }
    }
}

function Assert-BloodHttpsUrl {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [string]$Label = "URL"
    )

    $parsed = $null
    if (-not [Uri]::TryCreate($Url, [UriKind]::Absolute, [ref]$parsed) -or
        -not $parsed.Scheme.Equals("https", [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing non-HTTPS ${Label}: '$Url' (only https:// remote URLs are allowed)."
    }
    return $parsed
}

function Get-BloodGitHubHeaders {
    param([string]$TargetUrl = "")

    $headers = @{
        "User-Agent" = "blood-windows-installer/1.0"
        "Accept"     = "application/vnd.github+json"
    }
    $token = $env:GITHUB_TOKEN
    if ([string]::IsNullOrWhiteSpace($token)) { $token = $env:GH_TOKEN }
    if (-not [string]::IsNullOrWhiteSpace($token)) {
        $allowAuth = [string]::IsNullOrWhiteSpace($TargetUrl)
        if (-not $allowAuth) {
            $u = $null
            if ([Uri]::TryCreate($TargetUrl, [UriKind]::Absolute, [ref]$u)) {
                $h = $u.Host.ToLowerInvariant()
                if ($h -eq "api.github.com" -or $h -eq "github.com") {
                    $allowAuth = $true
                }
            }
        }
        if ($allowAuth) {
            $headers["Authorization"] = "Bearer $($token.Trim())"
        }
    }
    return $headers
}

function Get-BloodHttpStatusCode {
    param($ErrorRecord)
    try {
        if ($null -ne $ErrorRecord -and $null -ne $ErrorRecord.Exception) {
            $respProp = $ErrorRecord.Exception.PSObject.Properties['Response']
            if ($null -ne $respProp -and $null -ne $respProp.Value) {
                $resp = $respProp.Value
                $codeProp = $resp.PSObject.Properties['StatusCode']
                if ($null -ne $codeProp -and $null -ne $codeProp.Value) {
                    return [int]$codeProp.Value
                }
            }
        }
    } catch {}
    return 0
}

function Test-BloodVersionUnresolved {
    <#
    .SYNOPSIS
        Returns $true when a version string is blank or the unresolved 'latest' sentinel.
    #>
    param([AllowNull()][AllowEmptyString()][string]$Version)

    if ([string]::IsNullOrWhiteSpace($Version)) { return $true }
    return $Version.Trim().Equals("latest", [System.StringComparison]::OrdinalIgnoreCase)
}

function Get-BloodVersionFromArchiveName {
    <#
    .SYNOPSIS
        Extracts the version token from a standard blood-<ver>-windows-<arch>.zip
        file name, returning $null when absent or equal to 'latest'.
    #>
    param([AllowNull()][AllowEmptyString()][string]$ArchiveFileName)

    if ([string]::IsNullOrWhiteSpace($ArchiveFileName)) { return $null }
    if ($ArchiveFileName -match '\Ablood-(.+)-windows-[^-]+\.zip\z') {
        $candidate = $Matches[1].Trim()
        if (-not (Test-BloodVersionUnresolved -Version $candidate)) {
            if ($candidate -match '^[vV][0-9]') {
                return $candidate.Substring(1)
            }
            return $candidate
        }
    }
    return $null
}

function Resolve-BloodInitialArchiveVersion {
    <#
    .SYNOPSIS
        Resolves the initial version for an -ArchivePath or -ArchiveUrl install:
        honors an explicit non-'latest' -Version, otherwise extracts the version
        from a standard archive file name, otherwise returns 'latest' so the
        caller resolves it from the staged 'blood.exe --version' banner.
    #>
    param(
        [AllowNull()][AllowEmptyString()][string]$Version,
        [AllowNull()][AllowEmptyString()][string]$ArchiveFileName
    )

    if (-not (Test-BloodVersionUnresolved -Version $Version)) {
        $trimmed = $Version.Trim()
        if ($trimmed -match '^[vV][0-9]') {
            return $trimmed.Substring(1)
        }
        return $trimmed
    }
    $fromName = Get-BloodVersionFromArchiveName -ArchiveFileName $ArchiveFileName
    if (-not [string]::IsNullOrWhiteSpace($fromName)) {
        return $fromName
    }
    return "latest"
}

function Get-BloodVersionFromBanner {
    <#
    .SYNOPSIS
        Extracts the semantic version from the first line of 'blood.exe --version'
        output (for example 'blood 0.0.20 (#199df3de, store vintage #c0ae8ad1)').
        Returns $null when the banner does not carry a Blood version (such as the
        cross-arch PE verification placeholder or an unexpected line).
    #>
    param([AllowNull()][AllowEmptyString()][string]$Banner)

    if ([string]::IsNullOrWhiteSpace($Banner)) { return $null }
    $firstLine = (($Banner.TrimStart() -split '\r?\n')[0]).Trim()
    if ($firstLine -cmatch '\Ablood\s+[vV]?([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?)(?:\s|\z)') {
        return $Matches[1]
    }
    return $null
}

function Resolve-BloodReleaseDownloadUrls {
    param(
        [string]$Version,
        [string]$Repo,
        [string]$Arch,
        [string]$ArchiveUrl,
        [string]$ChecksumsUrl
    )

    $canonArch = Resolve-BloodCanonicalArch -ArchName $Arch

    if (-not [string]::IsNullOrWhiteSpace($ArchiveUrl)) {
        $archUri = Assert-BloodHttpsUrl -Url $ArchiveUrl -Label "ArchiveUrl"
        $chkUrl = $ChecksumsUrl
        if ([string]::IsNullOrWhiteSpace($chkUrl)) {
            $idx = $ArchiveUrl.LastIndexOf('/')
            if ($idx -gt 0) {
                $chkUrl = $ArchiveUrl.Substring(0, $idx + 1) + "SHA256SUMS.txt"
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($chkUrl)) {
            [void](Assert-BloodHttpsUrl -Url $chkUrl -Label "ChecksumsUrl")
        }
        $name = [System.IO.Path]::GetFileName($archUri.AbsolutePath)
        $resolvedArchiveVer = Resolve-BloodInitialArchiveVersion -Version $Version -ArchiveFileName $name
        return [pscustomobject]@{
            Version      = $resolvedArchiveVer
            ArchiveName  = $name
            ArchiveUrl   = $ArchiveUrl
            ChecksumsUrl = $chkUrl
        }
    }

    if ($Repo -notmatch '\A[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\z' -or $Repo.Contains('..')) {
        throw "Invalid -Repo '$Repo': expected a GitHub 'owner/repo' slug."
    }

    Enable-BloodTls12
    $resolvedVer = $Version.Trim()
    if (Test-BloodVersionUnresolved -Version $resolvedVer) {
        $apiUrl = "https://api.github.com/repos/$Repo/releases/latest"
        $headers = Get-BloodGitHubHeaders -TargetUrl $apiUrl
        $prevProgress = $ProgressPreference
        $ProgressPreference = 'SilentlyContinue'
        $resolvedTag = $null
        try {
            $authRetries = 0
            $requestUrl = $apiUrl
            $usingFallback = $false
            while ($true) {
                try {
                    $release = Invoke-RestMethod -Uri $requestUrl -Headers $headers -UseBasicParsing
                    $resolvedTag = Select-BloodReleaseTag -Releases $release -WindowsArch $canonArch
                    if ([string]::IsNullOrWhiteSpace($resolvedTag) -and -not $usingFallback) {
                        $requestUrl = "https://api.github.com/repos/$Repo/releases?per_page=100"
                        $usingFallback = $true
                        continue
                    }
                    break
                } catch {
                    $statusCode = Get-BloodHttpStatusCode -ErrorRecord $_
                    if (($statusCode -eq 401 -or ($statusCode -eq 0 -and $_.Exception.Message -match '\b401\b')) -and $headers.ContainsKey('Authorization') -and $authRetries -eq 0) {
                        $headers.Remove('Authorization')
                        $authRetries++
                        continue
                    }
                    if (-not $usingFallback -and ($statusCode -eq 404 -or ($statusCode -eq 0 -and $_.Exception.Message -match '\b404\b'))) {
                        $requestUrl = "https://api.github.com/repos/$Repo/releases?per_page=100"
                        $usingFallback = $true
                        continue
                    }
                    throw
                }
            }
        } finally {
            $ProgressPreference = $prevProgress
        }
        if ([string]::IsNullOrWhiteSpace($resolvedTag)) {
            throw "Could not resolve latest release tag with a windows-$canonArch ZIP from $apiUrl (or non-draft, non-prerelease fallback releases)."
        }
        $resolvedVer = $resolvedTag.TrimStart('v')
    } else {
        $resolvedVer = $resolvedVer.TrimStart('v')
    }

    $tag = "v$resolvedVer"
    $archiveName = "blood-$resolvedVer-windows-$canonArch.zip"
    $base = "https://github.com/$Repo/releases/download/$tag"
    $finalChkUrl = if ([string]::IsNullOrWhiteSpace($ChecksumsUrl)) { "$base/SHA256SUMS.txt" } else { $ChecksumsUrl }
    [void](Assert-BloodHttpsUrl -Url "$base/$archiveName" -Label "ArchiveUrl")
    [void](Assert-BloodHttpsUrl -Url $finalChkUrl -Label "ChecksumsUrl")
    return [pscustomobject]@{
        Version      = $resolvedVer
        ArchiveName  = $archiveName
        ArchiveUrl   = "$base/$archiveName"
        ChecksumsUrl = $finalChkUrl
    }
}

function Expand-BloodVerifiedArchive {
    param(
        [Parameter(Mandatory = $true, ParameterSetName = 'Path')]
        [string]$ZipPath,
        [Parameter(Mandatory = $true, ParameterSetName = 'Stream')]
        [System.IO.Stream]$Stream,
        [Parameter(Mandatory = $true)]
        [string]$StageDir
    )

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $stageFull = [System.IO.Path]::GetFullPath($StageDir)
    New-BloodDirectoryForce -Path $stageFull

    $stagePrefix = $stageFull.TrimEnd('\') + '\'
    $fileEntries = New-Object System.Collections.Generic.List[object]
    $wrappers = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
    $hasRootPayload = $false
    $seenFiles = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
    $zip = if ($PSCmdlet.ParameterSetName -eq 'Stream') {
        [System.IO.Compression.ZipArchive]::new($Stream, [System.IO.Compression.ZipArchiveMode]::Read, $true)
    } else {
        [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    }
    try {
        foreach ($entry in $zip.Entries) {
            if (-not (Test-BloodZipEntrySafe -StageRootFull $stageFull -EntryFullName $entry.FullName)) {
                throw "Refusing unsafe archive entry path (Zip-Slip guard): '$($entry.FullName)'"
            }
            if ($entry.FullName.EndsWith('/') -or $entry.FullName.EndsWith('\') -or [string]::IsNullOrEmpty($entry.Name)) { continue }
            $rel = $entry.FullName.Replace('/', '\')
            $destPath = [System.IO.Path]::GetFullPath((Join-Path $stageFull $rel))
            $relNorm = $destPath.Substring($stagePrefix.Length)
            $fileEntries.Add([pscustomobject]@{ Entry = $entry; Dest = $destPath; Rel = $relNorm })
            $m = [regex]::Match($relNorm, '^(?:(?<wrap>[^\\]+)\\)?bin\\blood\.exe$', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
            if ($m.Success) {
                if ($m.Groups['wrap'].Success) { [void]$wrappers.Add($m.Groups['wrap'].Value) } else { $hasRootPayload = $true }
            }
        }
        if ($hasRootPayload -and $wrappers.Count -gt 0) { throw "Refusing archive with mixed payload roots." }
        if ($wrappers.Count -gt 1) { throw "Refusing archive with multiple payload roots." }
        $payloadPrefix = ""
        if ($wrappers.Count -eq 1) {
            foreach ($w in $wrappers) { $payloadPrefix = $w + '\' }
            foreach ($fe in $fileEntries) {
                if (-not $fe.Rel.StartsWith($payloadPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "Refusing archive with mixed payload roots."
                }
            }
        }
        $metaEntry = $null
        $proofDestinations = New-Object System.Collections.Generic.List[object]
        foreach ($fe in $fileEntries) {
            $payloadRel = if ($payloadPrefix.Length -gt 0) { $fe.Rel.Substring($payloadPrefix.Length) } else { $fe.Rel }
            if ($payloadRel.Equals('.blood-proof-mtimes', [System.StringComparison]::OrdinalIgnoreCase)) {
                if ($null -ne $metaEntry) {
                    throw "Refusing archive with duplicate normalized destination path: '$($fe.Entry.FullName)'"
                }
                $metaEntry = $fe.Entry
            }
            if ($payloadRel -match '^share\\blood\\std-store\\k2-std\\[0-9a-fA-F]+\\proofs\\') {
                $fsPath = if ($fe.Dest.StartsWith('\\')) { '\\?\UNC\' + $fe.Dest.Substring(2) } else { '\\?\' + $fe.Dest }
                $proofDestinations.Add([pscustomobject]@{ Path = $fe.Dest; FsPath = $fsPath; Entry = $fe.Entry })
            }
        }
        if ($null -ne $metaEntry -and $metaEntry.Length -ne (8L * $proofDestinations.Count)) {
            throw "Refusing archive with K2 proof time metadata count mismatch."
        }

        foreach ($entry in $zip.Entries) {
            $rel = $entry.FullName.Replace('/', '\')
            $destPath = [System.IO.Path]::GetFullPath((Join-Path $stageFull $rel))
            if ($null -ne $metaEntry -and $entry.FullName.Equals($metaEntry.FullName, [System.StringComparison]::Ordinal)) { continue }
            if ($entry.FullName.EndsWith('/') -or $entry.FullName.EndsWith('\') -or [string]::IsNullOrEmpty($entry.Name)) {
                New-BloodDirectoryForce -Path $destPath
            } else {
                if (-not $seenFiles.Add($destPath)) {
                    throw "Refusing archive with duplicate normalized destination path: '$($entry.FullName)'"
                }
                $parent = [System.IO.Path]::GetDirectoryName($destPath)
                if (-not [string]::IsNullOrEmpty($parent)) {
                    New-BloodDirectoryForce -Path $parent
                }
                $openPath = if ($destPath.Length -ge 240) { ConvertTo-BloodExtendedPath -Path $destPath } else { $destPath }
                $inStream = $entry.Open()
                $outStream = [System.IO.File]::Open($openPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
                try {
                    $inStream.CopyTo($outStream)
                    $outStream.Flush($true)
                } finally {
                    $outStream.Dispose()
                    $inStream.Dispose()
                }
            }
        }

        if ($null -ne $metaEntry) {
            $metaStream = $metaEntry.Open()
            $proofReader = New-Object System.IO.BinaryReader($metaStream)
            try {
                foreach ($pd in $proofDestinations) {
                    $ticks = $proofReader.ReadInt64()
                    if ($ticks -le 0 -or $ticks -gt [System.DateTime]::MaxValue.Ticks) {
                        throw "Refusing archive with invalid K2 proof time metadata."
                    }
                    [System.IO.File]::SetLastWriteTimeUtc($pd.FsPath, [System.DateTime]::new([long]$ticks, [System.DateTimeKind]::Utc))
                }
                if ($proofReader.BaseStream.ReadByte() -ne -1) { throw "Refusing archive with K2 proof time metadata count mismatch." }
            } finally {
                $proofReader.Dispose()
            }
        } else {
            foreach ($pd in $proofDestinations) {
                [System.IO.File]::SetLastWriteTimeUtc($pd.FsPath, $pd.Entry.LastWriteTime.UtcDateTime)
            }
        }
    } finally {
        $zip.Dispose()
    }
}

function Resolve-BloodStagedPayloadRoot {
    param([Parameter(Mandatory = $true)][string]$StageDir)

    if (Test-Path -LiteralPath (Join-Path $StageDir "bin\blood.exe")) {
        return $StageDir
    }
    $topDirs = @(Get-ChildItem -LiteralPath $StageDir -Directory -Force)
    $topFiles = @(Get-ChildItem -LiteralPath $StageDir -File -Force)
    if ($topDirs.Count -eq 1 -and $topFiles.Count -eq 0) {
        $inner = $topDirs[0].FullName
        if (Test-Path -LiteralPath (Join-Path $inner "bin\blood.exe")) {
            return $inner
        }
    }
    throw "Invalid Blood archive layout: expected bin\blood.exe at archive root."
}

function Get-BloodPeMachine {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Staged executable not found: '$Path'"
    }
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -lt 128) {
        throw "Staged executable '$Path' is too small to be a valid PE32+ binary ($($bytes.Length) bytes)."
    }
    if ($bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) {
        throw "Staged executable '$Path' is missing MZ DOS header."
    }
    $peOff = [System.BitConverter]::ToInt32($bytes, 0x3C)
    if ($peOff -lt 64 -or ($peOff + 26) -gt $bytes.Length) {
        throw "Staged executable '$Path' has invalid PE header offset ($peOff)."
    }
    if ($bytes[$peOff] -ne 0x50 -or $bytes[$peOff + 1] -ne 0x45 -or $bytes[$peOff + 2] -ne 0x00 -or $bytes[$peOff + 3] -ne 0x00) {
        throw "Staged executable '$Path' is missing PE\0\0 signature."
    }
    $optMagic = [System.BitConverter]::ToUInt16($bytes, $peOff + 24)
    if ($optMagic -ne 0x020B) {
        throw "Staged executable '$Path' is not PE32+ (expected optional header magic 0x020B, got 0x$($optMagic.ToString('X4')))."
    }
    return [uint16]([System.BitConverter]::ToUInt16($bytes, $peOff + 4))
}

function Invoke-BloodStagedSmokeTest {
    param(
        [Parameter(Mandatory = $true)][string]$BloodExePath,
        [string]$ExpectedArch = ""
    )

    $peMachine = Get-BloodPeMachine -Path $BloodExePath
    if ($peMachine -ne [uint16]0x8664 -and $peMachine -ne [uint16]0xAA64) {
        throw "Staged blood.exe has unsupported PE COFF Machine 0x$($peMachine.ToString('X4')) (expected 0x8664 or 0xAA64)."
    }
    if (-not [string]::IsNullOrWhiteSpace($ExpectedArch)) {
        $canonExpected = Resolve-BloodCanonicalArch -ArchName $ExpectedArch
        $wantMachine = if ($canonExpected -eq "aarch64") { [uint16]0xAA64 } else { [uint16]0x8664 }
        if ($peMachine -ne $wantMachine) {
            throw "Staged blood.exe PE COFF Machine 0x$($peMachine.ToString('X4')) does not match expected architecture '$canonExpected' (0x$($wantMachine.ToString('X4')))."
        }
    }

    $hostArch = Get-BloodHostCanonicalArch
    if ($peMachine -eq [uint16]0xAA64 -and $hostArch -ne "aarch64") {
        Write-Warning "Skipping live '--version' execution for cross-staged ARM64 (0xAA64) blood.exe on '$hostArch' host (PE32+ header verified)."
        return "cross-arch-verified (PE32+ ARM64 0xAA64)"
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
            throw "Staged blood.exe --version timed out after 15s."
        }
        [void]$proc.WaitForExit()
        $stdout = $outTask.GetAwaiter().GetResult().Trim()
        $stderr = $errTask.GetAwaiter().GetResult().Trim()
        if ($proc.ExitCode -ne 0) {
            throw "Staged blood.exe --version failed (exit $($proc.ExitCode)): $stderr"
        }
        if ([string]::IsNullOrWhiteSpace($stdout)) {
            throw "Staged blood.exe --version produced empty output."
        }
        return $stdout
    } finally {
        $proc.Dispose()
    }
}

function Remove-BloodTombstones {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [string]$ActiveStdStoreSlot = "",
        [string[]]$OwnedFiles = @(),
        [string[]]$OwnedDirs = @(),
        [string[]]$OwnedTombstones = @()
    )

    $rootFull = [System.IO.Path]::GetFullPath($Root)
    $shareBloodDir = Join-Path $rootFull "share\blood"

    # 1. Reap explicitly manifest-recorded tombstones (always containment-checked).
    foreach ($tRel in $OwnedTombstones) {
        $relStr = ([string]$tRel).Replace('/', '\')
        if ([string]::IsNullOrWhiteSpace($relStr)) { continue }
        if (-not (Test-BloodPathInsideRoot -RootFull $rootFull -RelativePath $relStr)) { continue }
        $tFull = [System.IO.Path]::GetFullPath((Join-Path $rootFull $relStr))
        if (-not (Test-Path -LiteralPath $tFull)) { continue }
        try {
            Remove-BloodPathForce -Root $rootFull -Path $tFull
        } catch {
            # Tombstone is still held open by a running process (e.g. blood mcp); reap later.
        }
    }

    # 2. Reap ONLY verified installer-owned tombstones matching exact UTC tombstone format and
    #    manifest ownership / owned std-store slot format (never arbitrary user files/dirs).
    $targets = @(
        @{ Dir = (Join-Path $rootFull "bin"); Scope = "bin" },
        @{ Dir = $shareBloodDir; Scope = "share-blood" },
        @{ Dir = $rootFull; Scope = "root" }
    )
    foreach ($t in $targets) {
        if (-not (Test-Path -LiteralPath $t.Dir)) { continue }
        $items = @(Get-ChildItem -LiteralPath $t.Dir -Filter ".*.old-*" -Force -ErrorAction SilentlyContinue)
        foreach ($item in $items) {
            if (-not (Test-BloodOwnedTombstoneItem -Name $item.Name -IsDirectory ([bool]$item.PSIsContainer) -Scope $t.Scope -OwnedFiles $OwnedFiles -OwnedDirs $OwnedDirs)) {
                continue
            }
            try {
                Remove-BloodPathForce -Root $rootFull -Path $item.FullName
            } catch {
                # Tombstone is still held open by a running process (e.g. blood watch); reap later.
            }
        }
    }

    # 3. Opportunistically reap ONLY installer-owned inactive share\blood\std-store directories
    #    (legacy exact 'std-store', versioned 'std-store-<ver>-<sha12>' slots, or manifest owned_dirs)
    #    all-or-nothing: rename to a hidden tombstone FIRST so NTFS fails atomically if any pack
    #    inside is still memory-mapped, and only Remove-BloodPathForce after the rename succeeds.
    if (-not [string]::IsNullOrWhiteSpace($ActiveStdStoreSlot) -and (Test-Path -LiteralPath $shareBloodDir)) {
        $ownedDirSet = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($od in $OwnedDirs) {
            $odRel = ([string]$od).Replace('/', '\')
            if (-not [string]::IsNullOrWhiteSpace($odRel)) { [void]$ownedDirSet.Add($odRel) }
        }
        $reapTs = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ") + "-" + ([guid]::NewGuid().ToString('N').Substring(0, 6))
        $storeDirs = @(Get-ChildItem -LiteralPath $shareBloodDir -Directory -Filter "std-store*" -Force -ErrorAction SilentlyContinue)
        foreach ($sd in $storeDirs) {
            if ($sd.Name.Equals($ActiveStdStoreSlot, [System.StringComparison]::OrdinalIgnoreCase)) { continue }
            $sdRel = "share\blood\$($sd.Name)"
            if (-not (Test-BloodOwnedStdStoreDirName -Name $sd.Name) -and -not $ownedDirSet.Contains($sdRel)) {
                continue
            }
            $tombDir = Join-Path $shareBloodDir (".$($sd.Name).old-$reapTs")
            try {
                Assert-BloodOwnedPathChainSafe -Root $rootFull -Path $sd.FullName
                [System.IO.Directory]::Move($sd.FullName, $tombDir)
            } catch {
                # Still memory-mapped by a running older blood process, or unsafe reparse ancestor; leave intact and reap later.
                continue
            }
            try {
                Remove-BloodPathForce -Root $rootFull -Path $tombDir
            } catch {
                # Tombstone will be reaped on a subsequent run.
            }
        }
    }
}

function Write-BloodUtf8FileAtomic {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Content
    )

    $dir = [System.IO.Path]::GetDirectoryName($Path)
    if (-not [string]::IsNullOrEmpty($dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    $tmp = "$Path.tmp-$([guid]::NewGuid().ToString('N'))"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $bytes = $utf8NoBom.GetBytes($Content)
    $fs = [System.IO.File]::Open($tmp, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    try {
        $fs.Write($bytes, 0, $bytes.Length)
        $fs.Flush($true)
    } finally {
        $fs.Dispose()
    }
    $bak = "$Path.bak-$([guid]::NewGuid().ToString('N'))"
    try {
        if (Test-Path -LiteralPath $Path) {
            Invoke-BloodWithRetry -Description "replace $Path" -Action {
                [System.IO.File]::Replace($tmp, $Path, $bak, $true)
            } | Out-Null
            if (Test-Path -LiteralPath $bak) {
                try { Remove-Item -LiteralPath $bak -Force -ErrorAction SilentlyContinue } catch {}
            }
        } else {
            Invoke-BloodWithRetry -Description "move $Path" -Action {
                [System.IO.File]::Move($tmp, $Path)
            } | Out-Null
        }
    } catch {
        if (Test-Path -LiteralPath $tmp) {
            try { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue } catch {}
        }
        throw
    }
}

function Get-BloodStandardLlvmDirs {
    $isArm64 = ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64")
    $archSub = if ($isArm64) { "ARM64" } else { "x64" }
    $dirs = New-Object 'System.Collections.Generic.List[string]'
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $dirs.Add((Join-Path $env:USERPROFILE "scoop\apps\llvm\current\bin"))
    }
    $dirs.Add("C:\Program Files\LLVM\bin")
    foreach ($ver in @("18", "2026", "2022")) {
        foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise", "Insiders")) {
            $dirs.Add("C:\Program Files\Microsoft Visual Studio\$ver\$ed\VC\Tools\Llvm\$archSub\bin")
        }
        $dirs.Add("C:\Program Files (x86)\Microsoft Visual Studio\$ver\BuildTools\VC\Tools\Llvm\$archSub\bin")
    }
    return @($dirs)
}

function Get-BloodVisualStudioFallbackRoots {
    param(
        [string[]]$ProgramFilesRoots = @("C:\Program Files", "C:\Program Files (x86)")
    )
    $roots = New-Object 'System.Collections.Generic.List[string]'
    foreach ($ver in @("18", "2026", "2022")) {
        foreach ($pf in $ProgramFilesRoots) {
            if ([string]::IsNullOrWhiteSpace($pf)) { continue }
            foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise", "Insiders")) {
                $candVs = Join-Path $pf "Microsoft Visual Studio\$ver\$ed"
                if ((Test-Path -LiteralPath $candVs) -and (-not $roots.Contains($candVs))) {
                    $roots.Add($candVs)
                }
            }
        }
    }
    return @($roots)
}

function Find-BloodToolchainExecutable {
    param(
        [Parameter(Mandatory = $true)][string]$ExeName,
        [string]$EnvOverride = ""
    )

    if (-not [string]::IsNullOrWhiteSpace($EnvOverride)) {
        $ov = [System.Environment]::GetEnvironmentVariable($EnvOverride)
        if (-not [string]::IsNullOrWhiteSpace($ov)) {
            if (Test-Path -LiteralPath $ov) { return $ov }
            $ovCmd = Get-Command $ov -ErrorAction SilentlyContinue
            if ($ovCmd) { return $ovCmd.Source }
        }
    }
    $cmd = Get-Command $ExeName -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($dir in (Get-BloodStandardLlvmDirs)) {
        $cand = Join-Path $dir $ExeName
        if (Test-Path -LiteralPath $cand) { return $cand }
    }
    $x86Cand = Join-Path "C:\Program Files (x86)\LLVM\bin" $ExeName
    if (Test-Path -LiteralPath $x86Cand) { return $x86Cand }
    return $null
}

function Sort-BloodVersionDirectoriesDesc {
    param([System.IO.DirectoryInfo[]]$Dirs)
    if ($null -eq $Dirs -or $Dirs.Count -eq 0) { return @() }
    return @($Dirs | Sort-Object -Descending -Property @(
        @{
            Expression = {
                $v = $null
                if ([Version]::TryParse($_.Name, [ref]$v)) { $v } else { [Version]"0.0" }
            }
        },
        @{ Expression = { $_.Name } }
    ))
}

function Invoke-BloodToolchainDoctor {
    param([string]$InstallBinDir)

    Write-Host ""
    Write-Host "Toolchain check (non-blocking):"

    $isArm64 = ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64")
    $libArch = if ($isArm64) { "arm64" } else { "x64" }
    $stdLlvmDirs = Get-BloodStandardLlvmDirs

    # 1. clang.exe & lld-link.exe (PATH + standard LLVM / VS BuildTools / Scoop directories)
    $clangPath = Find-BloodToolchainExecutable -ExeName "clang.exe" -EnvOverride "BLOOD_CC"
    $lldPath = Find-BloodToolchainExecutable -ExeName "lld-link.exe"
    if (-not $lldPath -and $clangPath) {
        $siblingLld = Join-Path ([System.IO.Path]::GetDirectoryName($clangPath)) "lld-link.exe"
        if (Test-Path -LiteralPath $siblingLld) { $lldPath = $siblingLld }
    }

    $llvmCandidates = New-Object 'System.Collections.Generic.List[string]'
    foreach ($envName in @("BLOOD_LLVM_DLL", "BLOOD_LIBLLVM")) {
        $v = [System.Environment]::GetEnvironmentVariable($envName)
        if (-not [string]::IsNullOrWhiteSpace($v)) { $llvmCandidates.Add($v) }
    }
    if ($clangPath) {
        $clangDir = [System.IO.Path]::GetDirectoryName($clangPath)
        if ($clangDir) { $llvmCandidates.Add((Join-Path $clangDir "LLVM-C.dll")) }
    }
    foreach ($dir in $stdLlvmDirs) {
        $llvmCandidates.Add((Join-Path $dir "LLVM-C.dll"))
    }
    if (-not [string]::IsNullOrWhiteSpace($InstallBinDir)) {
        $llvmCandidates.Add((Join-Path $InstallBinDir "LLVM-C.dll"))
    }

    $llvmDll = $null
    foreach ($c in $llvmCandidates) {
        if (-not [string]::IsNullOrWhiteSpace($c) -and (Test-Path -LiteralPath $c)) {
            $llvmDll = $c
            break
        }
    }

    if ($clangPath) { Write-Host "  [ok]   clang.exe     -> $clangPath" }
    else { Write-Host "  [warn] clang.exe     -> not found on PATH or standard LLVM/VS/Scoop directories" }

    if ($lldPath) { Write-Host "  [ok]   lld-link.exe  -> $lldPath" }
    else { Write-Host "  [warn] lld-link.exe  -> not found on PATH or standard LLVM/VS/Scoop directories" }

    if ($llvmDll) { Write-Host "  [ok]   LLVM-C.dll    -> $llvmDll" }
    else { Write-Host "  [warn] LLVM-C.dll    -> not found (in-process codegen falls back to clang.exe)" }

    # 2. Windows SDK libs (kernel32.lib + ucrt.lib) with proper numeric Version sorting
    $sdkLibBase = "C:\Program Files (x86)\Windows Kits\10\Lib"
    $hasWinSdk = $false
    if (Test-Path -LiteralPath $sdkLibBase) {
        $sdkDirs = Sort-BloodVersionDirectoriesDesc -Dirs @(Get-ChildItem -LiteralPath $sdkLibBase -Directory -ErrorAction SilentlyContinue)
        foreach ($sdk in $sdkDirs) {
            if ((Test-Path -LiteralPath (Join-Path $sdk.FullName "um\$libArch\kernel32.lib")) -and
                (Test-Path -LiteralPath (Join-Path $sdk.FullName "ucrt\$libArch\ucrt.lib"))) {
                $hasWinSdk = $true
                Write-Host "  [ok]   Windows SDK   -> $($sdk.Name) ($libArch)"
                break
            }
        }
    }
    if (-not $hasWinSdk) {
        Write-Host "  [warn] Windows SDK   -> kernel32.lib / ucrt.lib ($libArch) not found"
    }

    # 3. MSVC Tools (msvcrt.lib) via vswhere + standard VS roots with proper Version sorting
    $hasMsvc = $false
    $vsRoots = New-Object 'System.Collections.Generic.List[string]'
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere) {
        $vsInst = @(& $vswhere -all -prerelease -products * -property installationPath 2>$null)
        foreach ($p in $vsInst) {
            if (-not [string]::IsNullOrWhiteSpace($p)) { $vsRoots.Add($p.Trim()) }
        }
    }
    foreach ($candVs in (Get-BloodVisualStudioFallbackRoots)) {
        if (-not $vsRoots.Contains($candVs)) {
            $vsRoots.Add($candVs)
        }
    }
    foreach ($vsRoot in $vsRoots) {
        $vcBase = Join-Path $vsRoot "VC\Tools\MSVC"
        if (-not (Test-Path -LiteralPath $vcBase)) { continue }
        $vcDirs = Sort-BloodVersionDirectoriesDesc -Dirs @(Get-ChildItem -LiteralPath $vcBase -Directory -ErrorAction SilentlyContinue)
        foreach ($vc in $vcDirs) {
            if (Test-Path -LiteralPath (Join-Path $vc.FullName "lib\$libArch\msvcrt.lib")) {
                $hasMsvc = $true
                Write-Host "  [ok]   MSVC Tools    -> $($vc.Name) ($libArch)"
                break
            }
        }
        if ($hasMsvc) { break }
    }
    if (-not $hasMsvc) {
        Write-Host "  [warn] MSVC Tools    -> msvcrt.lib ($libArch) not found"
    }

    if (-not $clangPath -or -not $lldPath -or -not $llvmDll) {
        Write-Host "  hint:  Install LLVM 18+ (clang.exe, lld-link.exe, LLVM-C.dll):"
        Write-Host "         winget install LLVM.LLVM"
    }
    if (-not $hasWinSdk -or -not $hasMsvc) {
        Write-Host "  hint:  Install Visual Studio C++ Build Tools + Windows 11 SDK:"
        if ($isArm64) {
            Write-Host '         winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.Tools.ARM64 --includeRecommended"'
        } else {
            Write-Host '         winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
        }
    }
}

function Invoke-BloodInstall {
    param(
        [string]$Version = "latest",
        [string]$Repo = "anomalyco/blood",
        [string]$Arch = "",
        [string]$ArchivePath = "",
        [string]$ChecksumsPath = "",
        [string]$ArchiveUrl = "",
        [string]$ChecksumsUrl = "",
        [string]$ExpectedSha256 = "",
        [string]$InstallRoot = "",
        [switch]$NoPathUpdate,
        [switch]$SkipDoctor,
        [string]$EnvRegistrySubKey = "Environment"
    )

    $normalizedExpectedSha = ""
    if ($PSBoundParameters.ContainsKey('ExpectedSha256') -or -not [string]::IsNullOrEmpty($ExpectedSha256)) {
        if ($null -eq $ExpectedSha256 -or $ExpectedSha256 -notmatch '\A[0-9a-fA-F]{64}\z') {
            throw "Invalid -ExpectedSha256 '$ExpectedSha256': expected a 64-character hexadecimal SHA-256 digest."
        }
        $normalizedExpectedSha = $ExpectedSha256.ToLowerInvariant()
    }

    $defaultRoot = if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        Join-Path $env:LOCALAPPDATA "Programs\Blood"
    } else {
        Join-Path ([System.Environment]::GetFolderPath("LocalApplicationData")) "Programs\Blood"
    }
    $defaultRootFull = $null
    if ([string]::IsNullOrWhiteSpace($InstallRoot)) {
        $defaultRootFull = Resolve-BloodFileSystemPath -Path $defaultRoot -ParameterName "InstallRoot"
        $resolvedRoot = $defaultRootFull
    } else {
        $resolvedRoot = Resolve-BloodFileSystemPath -Path $InstallRoot -ParameterName "InstallRoot"
        try {
            $defaultRootFull = Resolve-BloodFileSystemPath -Path $defaultRoot -ParameterName "InstallRoot"
        } catch {
            $defaultRootFull = $null
        }
    }
    Assert-BloodSupportedInstallRoot -Root $resolvedRoot

    # Read the prior ownership manifest and preflight destination ancestors BEFORE any mutation,
    # including archive extraction/staging and tombstone cleanup.
    $manifestPath = Join-Path $resolvedRoot ".blood-install-manifest.json"
    $priorManifest = $null
    $priorPathUpdated = $false
    $priorOwnedFiles = @()
    $priorOwnedDirs = @()
    $priorOwnedTombstones = @()
    $manifestExt = $null
    $manifestAttrs = $null
    try {
        $manifestExt = Get-BloodNormalizedExtendedPath -Path $manifestPath
        $manifestAttrs = Get-BloodAttributesOrNull -Path $manifestExt
    } catch {
        $manifestAttrs = $null
        Write-Warning "Ignoring unreadable prior manifest at '$manifestPath': $_"
    }
    if ($null -ne $manifestAttrs) {
        if (($manifestAttrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0 -or
            ($manifestAttrs -band [System.IO.FileAttributes]::Directory) -ne 0) {
            Write-Warning "Ignoring prior manifest at '$manifestPath': not a regular file."
        } else {
            try {
                $manifestRaw = [System.IO.File]::ReadAllText($manifestExt)
                $parsedManifest = $null
                if ($PSVersionTable.PSVersion.Major -ge 7) {
                    $parsedManifest = ConvertFrom-Json -InputObject $manifestRaw -NoEnumerate
                } else {
                    $parsedManifest = ConvertFrom-Json -InputObject $manifestRaw
                }
                if ($null -ne $parsedManifest -and $parsedManifest -is [System.Management.Automation.PSCustomObject]) {
                    $productProp = $parsedManifest.PSObject.Properties['product']
                    $productVal = $null
                    if ($null -ne $productProp) { $productVal = $productProp.Value }
                    if ($productVal -is [string] -and $productVal -eq "blood") {
                        $priorManifest = $parsedManifest
                        if ($null -ne $priorManifest.PSObject.Properties['path_updated']) {
                            $priorPathUpdated = [bool]$priorManifest.path_updated
                        }
                        if ($null -ne $priorManifest.PSObject.Properties['owned_files']) {
                            $priorOwnedFiles = @($priorManifest.owned_files)
                        }
                        if ($null -ne $priorManifest.PSObject.Properties['owned_dirs']) {
                            $priorOwnedDirs = @($priorManifest.owned_dirs)
                        }
                        if ($null -ne $priorManifest.PSObject.Properties['owned_tombstones']) {
                            $priorOwnedTombstones = @($priorManifest.owned_tombstones)
                        }
                    } else {
                        Write-Warning "Ignoring prior manifest at '$manifestPath': unexpected manifest product '$productVal'."
                    }
                } else {
                    Write-Warning "Ignoring prior manifest at '$manifestPath': empty or not a JSON object."
                }
            } catch {
                $priorManifest = $null
                $priorPathUpdated = $false
                $priorOwnedFiles = @()
                $priorOwnedDirs = @()
                $priorOwnedTombstones = @()
                Write-Warning "Ignoring unreadable prior manifest at '$manifestPath': $_"
            }
        }
    }
    Assert-BloodManifestDestinationsSafe -Root $resolvedRoot -Manifest $priorManifest

    $downloadTemp = $null
    $snapshotStream = $null
    $stageDir = $null

    try {
        # 1. Locate or download archive AND SHA256SUMS.txt
        $localArchive = ""
        $localChecksums = ""
        $resolvedVersion = $Version

        if (-not [string]::IsNullOrWhiteSpace($ArchivePath)) {
            $localArchive = Resolve-BloodFileSystemPath -Path $ArchivePath -ParameterName "ArchivePath"
            if (-not (Test-Path -LiteralPath $localArchive)) {
                throw "Archive not found: $localArchive"
            }
            if (-not [string]::IsNullOrWhiteSpace($ChecksumsPath)) {
                $localChecksums = Resolve-BloodFileSystemPath -Path $ChecksumsPath -ParameterName "ChecksumsPath"
            } else {
                $localChecksums = Join-Path ([System.IO.Path]::GetDirectoryName($localArchive)) "SHA256SUMS.txt"
            }
            if (-not (Test-Path -LiteralPath $localChecksums)) {
                throw "Fail-closed checksum verification: SHA256SUMS.txt not found at '$localChecksums'. Provide -ChecksumsPath."
            }
            $archiveFileName = [System.IO.Path]::GetFileName($localArchive)
            $resolvedVersion = Resolve-BloodInitialArchiveVersion -Version $Version -ArchiveFileName $archiveFileName
            $checksumsText = [System.IO.File]::ReadAllText($localChecksums)
            $expectedSha = Find-BloodArchiveChecksum -ChecksumsContent $checksumsText -ArchiveFileName $archiveFileName
            if ([string]::IsNullOrWhiteSpace($expectedSha)) {
                throw "Fail-closed checksum verification: no SHA-256 entry found for '$archiveFileName' in '$localChecksums'."
            }
            if ($normalizedExpectedSha -ne "" -and -not $expectedSha.Equals($normalizedExpectedSha, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "SHA-256 mismatch for '$archiveFileName'! SHA256SUMS.txt has $expectedSha, expected manifest digest $normalizedExpectedSha. Aborting before extraction."
            }
        } else {
            $urls = Resolve-BloodReleaseDownloadUrls -Version $Version -Repo $Repo -Arch $Arch -ArchiveUrl $ArchiveUrl -ChecksumsUrl $ChecksumsUrl
            $resolvedVersion = $urls.Version
            if ([string]::IsNullOrWhiteSpace($urls.ChecksumsUrl)) {
                throw "Fail-closed checksum verification: could not determine SHA256SUMS.txt URL."
            }

            $archiveFileName = [System.IO.Path]::GetFileName($urls.ArchiveName)
            $downloadTemp = New-BloodPrivateDownloadDirectory
            # Release tags may contain path components; keep the published name
            # only for checksum lookup and the receipt, never for local staging.
            $localArchive = Join-Path $downloadTemp "archive.zip"
            $localChecksums = Join-Path $downloadTemp "SHA256SUMS.txt"

            Enable-BloodTls12
            $prevProgress = $ProgressPreference
            $ProgressPreference = 'SilentlyContinue'
            try {
                Write-Host "Downloading $($urls.ChecksumsUrl) ..."
                $chkHeaders = Get-BloodGitHubHeaders -TargetUrl $urls.ChecksumsUrl
                Invoke-WebRequest -Uri $urls.ChecksumsUrl -OutFile $localChecksums -Headers $chkHeaders -UseBasicParsing
                $checksumsText = [System.IO.File]::ReadAllText($localChecksums)
                $expectedSha = Find-BloodArchiveChecksum -ChecksumsContent $checksumsText -ArchiveFileName $archiveFileName
                if ([string]::IsNullOrWhiteSpace($expectedSha)) {
                    if ([string]::IsNullOrWhiteSpace($ArchiveUrl) -and $urls.ArchiveName -match '-windows-aarch64\.zip$') {
                        throw "No Windows ARM64 archive is published for v$resolvedVersion; Blood for Windows is currently x86_64-only. Retry with -Arch x64."
                    }
                    if (-not [string]::IsNullOrWhiteSpace($ArchiveUrl)) {
                        throw "Checksums file does not include '$($urls.ArchiveName)'."
                    }
                    throw "Release v$resolvedVersion does not include '$($urls.ArchiveName)' in SHA256SUMS.txt."
                }
                if ($normalizedExpectedSha -ne "" -and -not $expectedSha.Equals($normalizedExpectedSha, [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "SHA-256 mismatch for '$archiveFileName'! Release SHA256SUMS.txt has $expectedSha, expected manifest digest $normalizedExpectedSha. Aborting before download."
                }
                Write-Host "Downloading $($urls.ArchiveUrl) ..."
                $arcHeaders = Get-BloodGitHubHeaders -TargetUrl $urls.ArchiveUrl
                Invoke-WebRequest -Uri $urls.ArchiveUrl -OutFile $localArchive -Headers $arcHeaders -UseBasicParsing
            } finally {
                $ProgressPreference = $prevProgress
            }
        }

        # 2. Fail-closed SHA-256 verification BEFORE extraction
        if ($null -eq $downloadTemp) {
            # OpenRead uses FileShare.Read, refusing concurrent write/delete handles.
            # Bound the copy by this handle's length and the toolchain manager's limit.
            $sourceStream = [System.IO.File]::OpenRead($localArchive)
            try {
                if (-not $sourceStream.CanSeek) { throw "Archive must be a regular file: $localArchive" }
                $sourceLength = $sourceStream.Length
                if ($sourceLength -gt 512MB) { throw "Archive exceeds maximum size of 536870912 bytes: $localArchive" }
                # Keep the snapshot private even under permissive temp-directory ACLs:
                # no other opens, no pathname reuse, and deletion on handle close.
                $snapshotPath = Join-Path ([System.IO.Path]::GetTempPath()) ("blood-archive-" + [guid]::NewGuid().ToString('N'))
                $snapshotStream = [System.IO.FileStream]::new($snapshotPath, [System.IO.FileMode]::CreateNew,
                    [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None, 81920, [System.IO.FileOptions]::DeleteOnClose)
                $buffer = [byte[]]::new(81920)
                $remaining = $sourceLength
                while ($remaining -gt 0) {
                    $want = [int][Math]::Min([long]$buffer.Length, $remaining)
                    $count = $sourceStream.Read($buffer, 0, $want)
                    if ($count -eq 0) { throw "Archive changed size while copying: $localArchive" }
                    $snapshotStream.Write($buffer, 0, $count)
                    $remaining -= $count
                }
                if ($sourceStream.ReadByte() -ne -1 -or $sourceStream.Length -ne $sourceLength) {
                    throw "Archive changed size while copying: $localArchive"
                }
            } finally { $sourceStream.Dispose() }
        } else {
            $snapshotStream = [System.IO.File]::Open($localArchive, [System.IO.FileMode]::Open,
                [System.IO.FileAccess]::Read, [System.IO.FileShare]::None)
        }
        $snapshotStream.Position = 0
        $actualSha = Get-BloodFileSha256 -Stream $snapshotStream
        if (-not $actualSha.Equals($expectedSha, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "SHA-256 mismatch for '$archiveFileName'! Expected $expectedSha, got $actualSha. Aborting before extraction."
        }
        if ($normalizedExpectedSha -ne "" -and -not $actualSha.Equals($normalizedExpectedSha, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "SHA-256 mismatch for '$archiveFileName'! Expected manifest digest $normalizedExpectedSha, got $actualSha. Aborting before extraction."
        }
        Write-Host "Verified SHA-256 ($archiveFileName): $actualSha"

        # 3. Extract into same-volume staging directory .stage-<guid>
        New-Item -ItemType Directory -Force -Path $resolvedRoot | Out-Null
        $stageDir = Join-Path $resolvedRoot (".stage-" + [guid]::NewGuid().ToString('N'))
        $snapshotStream.Position = 0
        Expand-BloodVerifiedArchive -Stream $snapshotStream -StageDir $stageDir
        $snapshotStream.Dispose()
        $snapshotStream = $null

        $payloadRoot = Resolve-BloodStagedPayloadRoot -StageDir $stageDir
        $stagedBloodExe = Join-Path $payloadRoot "bin\blood.exe"
        $stagedStdStore = Join-Path $payloadRoot "share\blood\std-store"
        if (-not (Test-Path -LiteralPath $stagedBloodExe)) {
            throw "Staged archive missing bin\blood.exe."
        }
        if (-not (Test-Path -LiteralPath $stagedStdStore)) {
            throw "Staged archive missing share\blood\std-store."
        }
        if (-not (Test-BloodStdStoreK2Valid -StdStoreDir $stagedStdStore)) {
            throw "Invalid Blood archive: share\blood\std-store is missing a non-empty K2 sysroot.k2 or sealed k2-std\<key>\std.pack."
        }

        # 4. Smoke-run staged blood.exe --version (or verify PE32+ 0xAA64 header when cross-staging on x64)
        $expectedStageArch = $Arch
        if ([string]::IsNullOrWhiteSpace($expectedStageArch) -and $archiveFileName -match '^blood-.+-windows-([^-]+)\.zip$') {
            $expectedStageArch = $Matches[1]
        }
        $versionBanner = Invoke-BloodStagedSmokeTest -BloodExePath $stagedBloodExe -ExpectedArch $expectedStageArch
        Write-Host "Staged smoke check passed: $versionBanner"
        if (Test-BloodVersionUnresolved -Version $resolvedVersion) {
            $bannerVersion = Get-BloodVersionFromBanner -Banner $versionBanner
            if ([string]::IsNullOrWhiteSpace($bannerVersion)) {
                throw "Could not determine Blood version from archive '$archiveFileName' or staged 'blood.exe --version' output ('$versionBanner'). Pass -Version X.Y.Z."
            }
            $resolvedVersion = $bannerVersion
        }

        # 4b. Preflight optional share\blood\{skill,migrations} destinations against prior manifest ownership.
        #     Refuse to overwrite an existing unmanaged path before any mutation.
        $priorOwnedDirSet = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($pod in $priorOwnedDirs) {
            $podRel = ([string]$pod).Replace('/', '\').TrimEnd('\')
            if (-not [string]::IsNullOrWhiteSpace($podRel)) { [void]$priorOwnedDirSet.Add($podRel) }
        }
        foreach ($extraName in @("skill", "migrations")) {
            $stagedExtra = Join-Path $payloadRoot "share\blood\$extraName"
            if (-not (Test-Path -LiteralPath $stagedExtra -PathType Container)) { continue }
            $extraRel = "share\blood\$extraName"
            $liveExtra = Join-Path $resolvedRoot $extraRel
            if ((Test-Path -LiteralPath $liveExtra) -and (-not $priorOwnedDirSet.Contains($extraRel))) {
                throw "Refusing to overwrite existing unmanaged path '$liveExtra' (not recorded in prior install manifest). Move or remove it, or install to a different -InstallRoot."
            }
        }

        # 5. Prior ownership manifest was read and destinations preflighted before mutation; reap old unlocked tombstones.
        Remove-BloodTombstones -Root $resolvedRoot -OwnedFiles $priorOwnedFiles -OwnedDirs $priorOwnedDirs -OwnedTombstones $priorOwnedTombstones

        # 6. Zero-downtime side-by-side atomic commit transaction with full rollback on fault
        $liveBinDir = Join-Path $resolvedRoot "bin"
        $liveShareBloodDir = Join-Path $resolvedRoot "share\blood"
        New-Item -ItemType Directory -Force -Path $liveBinDir | Out-Null
        New-Item -ItemType Directory -Force -Path $liveShareBloodDir | Out-Null

        $slot = Get-BloodStdStoreSlotName -Version $resolvedVersion -Sha256 $actualSha
        $liveSlotDir = Join-Path $liveShareBloodDir $slot
        $currentPtrPath = Join-Path $liveShareBloodDir "std-store.current"

        $ts = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ") + "-" + ([guid]::NewGuid().ToString('N').Substring(0, 6))
        $movedBackups = New-Object System.Collections.Generic.List[object]
        $newlyPlaced = New-Object System.Collections.Generic.List[object]
        $ownedFiles = New-Object System.Collections.Generic.List[string]
        $ownedDirs = New-Object System.Collections.Generic.List[string]
        $createdTombstones = New-Object System.Collections.Generic.List[string]
        $hadPriorCurrent = Test-Path -LiteralPath $currentPtrPath
        $priorCurrentContent = if ($hadPriorCurrent) { [System.IO.File]::ReadAllText($currentPtrPath) } else { $null }
        $currentPtrUpdated = $false
        $swapPhase = "std-store-slot"

        try {
            # 6a. Place versioned share\blood\<slot> side-by-side FIRST (or reuse intact matching slot in place).
            #     NEVER Directory.Move legacy share\blood\std-store on the critical path so running
            #     blood processes with memory-mapped packs never block an upgrade.
            $swapPhase = "std-store-slot"
            $reuseSlot = Test-BloodStdStoreSlotIntact -LiveSlotDir $liveSlotDir -StagedStdStoreDir $stagedStdStore
            if (-not $reuseSlot) {
                if (Test-Path -LiteralPath $liveSlotDir) {
                    $backupSlotDir = Join-Path $liveShareBloodDir (".$slot.old-$ts")
                    Invoke-BloodWithRetry -Description "rename live $slot" -Action {
                        [System.IO.Directory]::Move($liveSlotDir, $backupSlotDir)
                    } | Out-Null
                    $movedBackups.Add([pscustomobject]@{ LivePath = $liveSlotDir; BackupPath = $backupSlotDir; IsDir = $true })
                }
                Invoke-BloodWithRetry -Description "place $slot" -Action {
                    [System.IO.Directory]::Move($stagedStdStore, $liveSlotDir)
                } | Out-Null
                $newlyPlaced.Add([pscustomobject]@{ LivePath = $liveSlotDir; IsDir = $true })
            }
            $ownedDirs.Add("share\blood\$slot")

            # 6b. Swap bin\* leaves (rename running .exe to bin\.<stem>.old-<ts><ext>)
            $swapPhase = "bin"
            $stagedBinFiles = @(Get-ChildItem -LiteralPath (Join-Path $payloadRoot "bin") -File -Force | Sort-Object Name)
            foreach ($bf in $stagedBinFiles) {
                $livePath = Join-Path $liveBinDir $bf.Name
                $stem = [System.IO.Path]::GetFileNameWithoutExtension($bf.Name)
                $ext = [System.IO.Path]::GetExtension($bf.Name)
                $backupPath = Join-Path $liveBinDir (".$stem.old-$ts$ext")

                if (Test-Path -LiteralPath $livePath) {
                    Invoke-BloodWithRetry -Description "rename live $livePath" -Action {
                        [System.IO.File]::Move($livePath, $backupPath)
                    } | Out-Null
                    $movedBackups.Add([pscustomobject]@{ LivePath = $livePath; BackupPath = $backupPath; IsDir = $false })
                }
                Invoke-BloodWithRetry -Description "place $livePath" -Action {
                    [System.IO.File]::Move($bf.FullName, $livePath)
                } | Out-Null
                $newlyPlaced.Add([pscustomobject]@{ LivePath = $livePath; IsDir = $false })
                $ownedFiles.Add("bin\$($bf.Name)")
            }

            # 6c. Atomically publish share\blood\std-store.current pointing to $slot
            $swapPhase = "std-store-current"
            Write-BloodUtf8FileAtomic -Path $currentPtrPath -Content "$slot`n"
            $currentPtrUpdated = $true
            $ownedFiles.Add("share\blood\std-store.current")

            # 6d. Swap root owned files (LICENSE, uninstall.ps1, etc.)
            $swapPhase = "root"
            $stagedRootFiles = @(Get-ChildItem -LiteralPath $payloadRoot -File -Force | Sort-Object Name)
            foreach ($rf in $stagedRootFiles) {
                $livePath = Join-Path $resolvedRoot $rf.Name
                $stem = [System.IO.Path]::GetFileNameWithoutExtension($rf.Name)
                $ext = [System.IO.Path]::GetExtension($rf.Name)
                $backupPath = Join-Path $resolvedRoot (".$stem.old-$ts$ext")

                if (Test-Path -LiteralPath $livePath) {
                    Invoke-BloodWithRetry -Description "rename live $livePath" -Action {
                        [System.IO.File]::Move($livePath, $backupPath)
                    } | Out-Null
                    $movedBackups.Add([pscustomobject]@{ LivePath = $livePath; BackupPath = $backupPath; IsDir = $false })
                }
                Invoke-BloodWithRetry -Description "place $livePath" -Action {
                    [System.IO.File]::Move($rf.FullName, $livePath)
                } | Out-Null
                $newlyPlaced.Add([pscustomobject]@{ LivePath = $livePath; IsDir = $false })
                $ownedFiles.Add($rf.Name)
            }

            # 6e. Swap optional share\blood\{skill,migrations} directories when present in the staged archive
            $swapPhase = "share-blood-extras"
            foreach ($extraName in @("skill", "migrations")) {
                $stagedExtra = Join-Path $payloadRoot "share\blood\$extraName"
                if (-not (Test-Path -LiteralPath $stagedExtra -PathType Container)) { continue }
                $liveExtra = Join-Path $liveShareBloodDir $extraName
                Assert-BloodDestinationPathChainSafe -Root $resolvedRoot -Path $liveExtra -IncludePath
                $backupExtra = Join-Path $liveShareBloodDir (".$extraName.old-$ts")
                if (Test-Path -LiteralPath $liveExtra) {
                    if (-not $priorOwnedDirSet.Contains("share\blood\$extraName")) {
                        throw "Refusing to overwrite existing unmanaged path '$liveExtra' (not recorded in prior install manifest)."
                    }
                    if (Test-Path -LiteralPath $liveExtra -PathType Container) {
                        Invoke-BloodWithRetry -Description "rename live share\blood\$extraName" -Action {
                            [System.IO.Directory]::Move($liveExtra, $backupExtra)
                        } | Out-Null
                        $movedBackups.Add([pscustomobject]@{ LivePath = $liveExtra; BackupPath = $backupExtra; IsDir = $true })
                    } else {
                        Invoke-BloodWithRetry -Description "rename live file share\blood\$extraName" -Action {
                            [System.IO.File]::Move($liveExtra, $backupExtra)
                        } | Out-Null
                        $movedBackups.Add([pscustomobject]@{ LivePath = $liveExtra; BackupPath = $backupExtra; IsDir = $false })
                    }
                }
                Invoke-BloodWithRetry -Description "place share\blood\$extraName" -Action {
                    [System.IO.Directory]::Move($stagedExtra, $liveExtra)
                } | Out-Null
                $newlyPlaced.Add([pscustomobject]@{ LivePath = $liveExtra; IsDir = $true })
                $ownedDirs.Add("share\blood\$extraName")
            }
        } catch {
            $swapError = $_
            $rollbackClean = $true
            Write-Warning "Install swap failed during '$swapPhase' ($($swapError.Exception.Message)); rolling back..."
            # Restore std-store.current first so new blood invocations see the prior slot
            if ($currentPtrUpdated) {
                try {
                    if ($hadPriorCurrent) {
                        Write-BloodUtf8FileAtomic -Path $currentPtrPath -Content $priorCurrentContent
                    } elseif (Test-Path -LiteralPath $currentPtrPath) {
                        Remove-Item -LiteralPath $currentPtrPath -Force -ErrorAction Stop
                    }
                } catch {
                    $rollbackClean = $false
                    Write-Warning "Rollback could not restore '$currentPtrPath': $_"
                }
            }
            # Roll back newly placed items in reverse order
            for ($i = $newlyPlaced.Count - 1; $i -ge 0; $i--) {
                $item = $newlyPlaced[$i]
                if (Test-Path -LiteralPath $item.LivePath) {
                    try {
                        Remove-BloodPathForce -Root $resolvedRoot -Path $item.LivePath
                    } catch {
                        $removeError = $_
                        $relocateSafe = $true
                        try {
                            Assert-BloodOwnedPathChainSafe -Root $resolvedRoot -Path $item.LivePath
                        } catch {
                            $relocateSafe = $false
                        }
                        if (-not $relocateSafe) {
                            $rollbackClean = $false
                            Write-Warning "Rollback refused to relocate unsafe path '$($item.LivePath)': $($removeError.Exception.Message)"
                            continue
                        }
                        # Best effort: move out of the way so backup restore can succeed
                        $aside = "$($item.LivePath).rollback-$ts"
                        try {
                            if ($item.IsDir) { [System.IO.Directory]::Move($item.LivePath, $aside) }
                            else { [System.IO.File]::Move($item.LivePath, $aside) }
                        } catch {
                            $rollbackClean = $false
                            Write-Warning "Rollback could not remove or relocate '$($item.LivePath)': $_"
                        }
                    }
                }
            }
            # Restore backed-up live items in reverse order
            for ($i = $movedBackups.Count - 1; $i -ge 0; $i--) {
                $bk = $movedBackups[$i]
                if (Test-Path -LiteralPath $bk.BackupPath) {
                    try {
                        if ($bk.IsDir) {
                            Invoke-BloodWithRetry -MaxAttempts 4 -Description "rollback dir $($bk.LivePath)" -Action {
                                [System.IO.Directory]::Move($bk.BackupPath, $bk.LivePath)
                            } | Out-Null
                        } else {
                            Invoke-BloodWithRetry -MaxAttempts 4 -Description "rollback file $($bk.LivePath)" -Action {
                                [System.IO.File]::Move($bk.BackupPath, $bk.LivePath)
                            } | Out-Null
                        }
                    } catch {
                        $rollbackClean = $false
                        Write-Warning "Rollback could not restore '$($bk.LivePath)' from '$($bk.BackupPath)': $_"
                    }
                }
            }
            $lockHint = ""
            if (Test-BloodLockException -ErrorRecord $swapError) {
                $lockHint = " Close running processes locking install files and retry the upgrade."
            }
            if ($rollbackClean) {
                throw "Installation failed and was rolled back cleanly: $($swapError.Exception.Message).$lockHint"
            } else {
                throw "Installation failed with partial rollback (some files could not be restored; inspect warnings above): $($swapError.Exception.Message).$lockHint"
            }
        }

        # 6f. Retire orphaned owned_files from the prior manifest absent from the new archive
        if ($priorOwnedFiles.Count -gt 0) {
            $newOwnedSet = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
            foreach ($nf in $ownedFiles) {
                [void]$newOwnedSet.Add(([string]$nf).Replace('/', '\'))
            }
            foreach ($oldRel in $priorOwnedFiles) {
                $oldRelStr = ([string]$oldRel).Replace('/', '\')
                if ([string]::IsNullOrWhiteSpace($oldRelStr)) { continue }
                if ($newOwnedSet.Contains($oldRelStr)) { continue }
                if (-not (Test-BloodPathInsideRoot -RootFull $resolvedRoot -RelativePath $oldRelStr)) {
                    Write-Warning "Skipping unsafe prior manifest owned_files entry during orphan cleanup: '$oldRelStr'"
                    continue
                }
                $orphanFull = [System.IO.Path]::GetFullPath((Join-Path $resolvedRoot $oldRelStr))
                if (-not (Test-Path -LiteralPath $orphanFull)) { continue }
                try {
                    Remove-Item -LiteralPath $orphanFull -Force -ErrorAction Stop
                } catch {
                    # If orphaned binary is currently running, leaf-rename to tombstone so bin\ is clear.
                    $oDir = [System.IO.Path]::GetDirectoryName($orphanFull)
                    $oStem = [System.IO.Path]::GetFileNameWithoutExtension($orphanFull)
                    $oExt = [System.IO.Path]::GetExtension($orphanFull)
                    $oTomb = Join-Path $oDir (".$oStem.old-$ts$oExt")
                    try {
                        [System.IO.File]::Move($orphanFull, $oTomb)
                        $oTombRel = $oTomb.Substring($resolvedRoot.TrimEnd('\').Length + 1)
                        $createdTombstones.Add($oTombRel)
                    } catch {
                        Write-Warning "Could not retire orphaned file '$oldRelStr': $_"
                    }
                }
            }
        }

        # 6g. Retire orphaned non-std-store owned_dirs from the prior manifest absent from the
        #     new archive (for example share\blood\skill or share\blood\migrations). Inactive
        #     std-store slots are left to step 9 so running processes stay undisturbed.
        if (@($priorOwnedDirs).Count -gt 0) {
            $newOwnedFileSet = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
            foreach ($nf in $ownedFiles) {
                $nfRel = ([string]$nf).Replace('/', '\').TrimEnd('\')
                if (-not [string]::IsNullOrWhiteSpace($nfRel)) { [void]$newOwnedFileSet.Add($nfRel) }
            }
            $newOwnedDirSet = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
            foreach ($nd in $ownedDirs) {
                $ndRel = ([string]$nd).Replace('/', '\').TrimEnd('\')
                if (-not [string]::IsNullOrWhiteSpace($ndRel)) { [void]$newOwnedDirSet.Add($ndRel) }
            }
            $slotNames = New-Object 'System.Collections.Generic.List[string]'
            $slotNames.Add($slot)
            if ($null -ne $priorManifest -and $null -ne $priorManifest.PSObject.Properties['std_store_slot']) {
                $priorSlotVal = [string]$priorManifest.std_store_slot
                if (-not [string]::IsNullOrWhiteSpace($priorSlotVal)) { $slotNames.Add($priorSlotVal.Trim()) }
            }
            $rootPrefixTrim = $resolvedRoot.TrimEnd('\')
            $rootPrefixWithSep = $rootPrefixTrim + '\'
            $seenOrphanDirs = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
            $orphanCandidates = New-Object 'System.Collections.Generic.List[object]'
            foreach ($oldDir in $priorOwnedDirs) {
                if ($null -eq $oldDir -or $oldDir -isnot [string]) { continue }
                $oldDirRel = $oldDir.Replace('/', '\').TrimEnd('\')
                if ([string]::IsNullOrWhiteSpace($oldDirRel)) { continue }
                $hasBadSeg = $false
                foreach ($seg in $oldDirRel.Split('\')) {
                    if ($seg.Length -gt 0 -and (
                        $seg.EndsWith('.', [System.StringComparison]::Ordinal) -or
                        $seg.EndsWith(' ', [System.StringComparison]::Ordinal))) {
                        $hasBadSeg = $true
                        break
                    }
                }
                if ($hasBadSeg -or -not (Test-BloodPathInsideRoot -RootFull $resolvedRoot -RelativePath $oldDirRel)) {
                    Write-Warning "Skipping unsafe prior manifest owned_dirs entry during orphan cleanup: '$oldDirRel'"
                    continue
                }
                $orphanDirFull = ([System.IO.Path]::GetFullPath((Join-Path $resolvedRoot $oldDirRel))).TrimEnd('\')
                if (-not $orphanDirFull.StartsWith($rootPrefixWithSep, [System.StringComparison]::OrdinalIgnoreCase) -or $orphanDirFull.Length -le $rootPrefixWithSep.Length) {
                    Write-Warning "Skipping unsafe prior manifest owned_dirs entry during orphan cleanup: '$oldDirRel'"
                    continue
                }
                $canonRel = $orphanDirFull.Substring($rootPrefixWithSep.Length)
                if ($seenOrphanDirs.Add($canonRel)) {
                    $orphanCandidates.Add([pscustomobject]@{ Rel = $canonRel; Full = $orphanDirFull })
                }
            }
            # Sort by canonical relative path length so ancestors always precede descendants
            # (without strictly ordering unrelated branches by segment depth); a locked child
            # then leaves the parent tree intact and a moved parent is not revisited via a child.
            $sortedOrphanDirs = @($orphanCandidates | Sort-Object { $_.Rel.Length }, { $_.Rel })
            $skippedOrphanPrefixes = New-Object 'System.Collections.Generic.List[string]'
            foreach ($cand in $sortedOrphanDirs) {
                $underSkippedParent = $false
                foreach ($skipPrefix in $skippedOrphanPrefixes) {
                    if ($cand.Rel.StartsWith($skipPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                        $underSkippedParent = $true
                        break
                    }
                }
                if ($underSkippedParent) { continue }
                $dirPrefix = $cand.Rel + '\'
                if ($newOwnedDirSet.Contains($cand.Rel)) {
                    $skippedOrphanPrefixes.Add($dirPrefix)
                    continue
                }
                if ($newOwnedFileSet.Contains($cand.Rel)) { continue }
                if (Test-BloodStdStoreOwnedDirRelPath -RelativePath $cand.Rel -SlotNames @($slotNames)) { continue }
                $isAncestor = $false
                $isDescendant = $false
                foreach ($ndRel in $newOwnedDirSet) {
                    if ($cand.Rel.StartsWith($ndRel + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
                        $isDescendant = $true
                        break
                    }
                    if ($ndRel.StartsWith($dirPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                        $isAncestor = $true
                        break
                    }
                }
                if ($isDescendant) {
                    $skippedOrphanPrefixes.Add($dirPrefix)
                    continue
                }
                if (-not $isAncestor) {
                    foreach ($nfRel in $newOwnedFileSet) {
                        if ($nfRel.StartsWith($dirPrefix, [System.StringComparison]::OrdinalIgnoreCase)) { $isAncestor = $true; break }
                    }
                }
                if ($isAncestor) { continue }

                $orphanDirExt = Get-BloodNormalizedExtendedPath -Path $cand.Full
                $orphanAttrs = $null
                try {
                    $orphanAttrs = Get-BloodAttributesOrNull -Path $orphanDirExt
                } catch {
                    $skippedOrphanPrefixes.Add($dirPrefix)
                    Write-Warning "Could not inspect orphaned directory '$($cand.Rel)': $_"
                    continue
                }
                if ($null -eq $orphanAttrs) { continue }
                if (($orphanAttrs -band [System.IO.FileAttributes]::Directory) -eq 0) {
                    $skippedOrphanPrefixes.Add($dirPrefix)
                    Write-Warning "Skipping non-directory prior manifest owned_dirs entry during orphan cleanup: '$($cand.Rel)'"
                    continue
                }
                if (($orphanAttrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                    $skippedOrphanPrefixes.Add($dirPrefix)
                    Write-Warning "Skipping reparse point prior manifest owned_dirs entry during orphan cleanup: '$($cand.Rel)'"
                    continue
                }
                $oParent = [System.IO.Path]::GetDirectoryName($cand.Full)
                $oLeaf = [System.IO.Path]::GetFileName($cand.Full)
                if ([string]::IsNullOrWhiteSpace($oParent) -or [string]::IsNullOrWhiteSpace($oLeaf)) { continue }
                $oTomb = ""
                $oTombExt = ""
                try {
                    Assert-BloodOwnedPathChainSafe -Root $resolvedRoot -Path $cand.Full
                    # Fallback parents are already-verified non-reparse ancestors of $cand.Full.
                    $oFallbackDirs = if ($cand.Rel.StartsWith("share\blood\", [System.StringComparison]::OrdinalIgnoreCase)) {
                        @($liveShareBloodDir, $resolvedRoot)
                    } else {
                        @($resolvedRoot)
                    }
                    $oTomb = Get-BloodOrphanDirTombstonePath -ParentDir $oParent -LeafName $oLeaf -Stamp $ts -FallbackDirs $oFallbackDirs
                    $oTombExt = ConvertTo-BloodExtendedPath -Path $oTomb
                    for ($attempt = 0; $attempt -lt 16; $attempt++) {
                        if ($null -eq (Get-BloodAttributesOrNull -Path $oTombExt)) { break }
                        $altTs = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ") + "-" + ([guid]::NewGuid().ToString('N').Substring(0, 6))
                        $oTomb = Get-BloodOrphanDirTombstonePath -ParentDir $oParent -LeafName $oLeaf -Stamp $altTs -FallbackDirs $oFallbackDirs
                        $oTombExt = ConvertTo-BloodExtendedPath -Path $oTomb
                    }
                    [System.IO.Directory]::Move($orphanDirExt, $oTombExt)
                } catch {
                    # Keep the directory intact (and retained in owned_dirs in step 7) if a file
                    # inside is locked or a path safety check failed; a later install or uninstall retries.
                    $skippedOrphanPrefixes.Add($dirPrefix)
                    Write-Warning "Could not retire orphaned directory '$($cand.Rel)': $_"
                    continue
                }
                $skippedOrphanPrefixes.Add($dirPrefix)
                $oTombRel = $oTomb.Substring($rootPrefixWithSep.Length).Replace('/', '\').TrimEnd('\')
                try {
                    Remove-BloodPathForce -Root $resolvedRoot -Path $oTombExt
                } catch {
                    if ($oTombRel.StartsWith("share\blood\", [System.StringComparison]::OrdinalIgnoreCase)) {
                        $createdTombstones.Add($oTombRel)
                    } else {
                        $ownedDirs.Add($oTombRel)
                    }
                    Write-Warning "Deferred removal of retired directory tombstone '$oTombRel': $_"
                }
            }
        }

        # 7. Write ownership manifest atomically BEFORE updating HKCU\Environment\Path so a
        #    registry failure never leaves live installed files without an ownership manifest.
        #    Preserve prior path_updated across upgrades so uninstall still cleans up PATH.
        $pathToken = if ($null -ne $defaultRootFull -and $resolvedRoot.Equals($defaultRootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
            "%LOCALAPPDATA%\Programs\Blood\bin"
        } else {
            $liveBinDir
        }
        # Retain any still-present prior owned_dirs (e.g. a locked previous std-store slot)
        # so uninstall.ps1 cleans only manifest-recorded directories without wildcard sweeping.
        $ownedDirSet = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($od in $ownedDirs) { [void]$ownedDirSet.Add(([string]$od).Replace('/', '\').TrimEnd('\')) }
        foreach ($pod in $priorOwnedDirs) {
            if ($null -eq $pod -or $pod -isnot [string]) { continue }
            $podRel = $pod.Replace('/', '\').TrimEnd('\')
            if ([string]::IsNullOrWhiteSpace($podRel) -or $ownedDirSet.Contains($podRel)) { continue }
            if (-not (Test-BloodPathInsideRoot -RootFull $resolvedRoot -RelativePath $podRel)) { continue }
            $podFull = [System.IO.Path]::GetFullPath((Join-Path $resolvedRoot $podRel))
            $podPresent = $true
            try {
                $podAttrs = Get-BloodAttributesOrNull -Path (Get-BloodNormalizedExtendedPath -Path $podFull)
                $podPresent = ($null -ne $podAttrs -and (($podAttrs -band [System.IO.FileAttributes]::Directory) -ne 0))
            } catch {
                $podPresent = $true
            }
            if ($podPresent) {
                [void]$ownedDirSet.Add($podRel)
                $ownedDirs.Add($podRel)
            }
        }
        $ownedTombSet = New-Object 'System.Collections.Generic.HashSet[string]'([System.StringComparer]::OrdinalIgnoreCase)
        $ownedTombstones = New-Object 'System.Collections.Generic.List[string]'
        $rootPrefixLen = $resolvedRoot.TrimEnd('\').Length + 1
        foreach ($bk in $movedBackups) {
            if ($bk.BackupPath.StartsWith($resolvedRoot.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
                $bkRel = $bk.BackupPath.Substring($rootPrefixLen)
                if ($ownedTombSet.Add($bkRel)) { $ownedTombstones.Add($bkRel) }
            }
        }
        foreach ($ct in $createdTombstones) {
            $ctRel = ([string]$ct).Replace('/', '\')
            if (-not [string]::IsNullOrWhiteSpace($ctRel) -and $ownedTombSet.Add($ctRel)) { $ownedTombstones.Add($ctRel) }
        }
        foreach ($pt in $priorOwnedTombstones) {
            $ptRel = ([string]$pt).Replace('/', '\')
            if ([string]::IsNullOrWhiteSpace($ptRel) -or $ownedTombSet.Contains($ptRel)) { continue }
            if (-not (Test-BloodPathInsideRoot -RootFull $resolvedRoot -RelativePath $ptRel)) { continue }
            $ptFull = [System.IO.Path]::GetFullPath((Join-Path $resolvedRoot $ptRel))
            if (Test-Path -LiteralPath $ptFull) {
                [void]$ownedTombSet.Add($ptRel)
                $ownedTombstones.Add($ptRel)
            }
        }
        $pathUpdated = $priorPathUpdated
        $manifestObj = [ordered]@{
            schema_version   = 1
            product          = "blood"
            version          = $resolvedVersion
            version_banner   = $versionBanner
            archive          = $archiveFileName
            sha256           = $actualSha
            installed_at_utc = [DateTime]::UtcNow.ToString("o")
            install_root     = $resolvedRoot
            std_store_slot   = $slot
            path_entry       = $pathToken
            path_updated     = $pathUpdated
            owned_files      = @($ownedFiles)
            owned_dirs       = @($ownedDirs)
            owned_tombstones = @($ownedTombstones)
        }
        Write-BloodUtf8FileAtomic -Path $manifestPath -Content (($manifestObj | ConvertTo-Json -Depth 4) + "`n")

        # 8. Update HKCU\Environment\Path (REG_EXPAND_SZ) + WM_SETTINGCHANGE unless -NoPathUpdate
        if (-not $NoPathUpdate) {
            $pathRes = Update-BloodUserPathRegistry -PathToken $pathToken -ExpandedBinDir $liveBinDir -RegistrySubKey $EnvRegistrySubKey
            $newPathUpdated = ($priorPathUpdated -or [bool]$pathRes.Changed)
            if ($newPathUpdated -ne $pathUpdated) {
                $pathUpdated = $newPathUpdated
                $manifestObj.path_updated = $pathUpdated
                Write-BloodUtf8FileAtomic -Path $manifestPath -Content (($manifestObj | ConvertTo-Json -Depth 4) + "`n")
            }
            if ($pathRes.Changed) {
                Write-Host "Added '$pathToken' to user PATH (REG_EXPAND_SZ) and broadcast WM_SETTINGCHANGE."
            } else {
                Write-Host "User PATH already contains Blood bin directory ($pathToken)."
            }
            if ($pathRes.ProcessChanged) {
                Write-Host "Updated this session's PATH (`$env:Path) with '$liveBinDir'."
            }
            if ($pathRes.Changed -or $pathRes.ProcessChanged) {
                $escapedBin = [System.Management.Automation.Language.CodeGeneration]::EscapeSingleQuotedStringContent($liveBinDir)
                Write-Host "If you ran install.ps1 in a separate process (e.g. via -File), open a new terminal or run:"
                Write-Host "  `$env:Path = '$escapedBin;' + `$env:Path"
            }
        } else {
            Write-Host "Skipped user PATH update (-NoPathUpdate)."
        }

        # 9. Opportunistically reap owned tombstones and inactive installer-owned share\blood\std-store
        #    slots (skips any still locked/mapped by a running older blood process), then prune reaped
        #    entries from the ownership manifest.
        $allOwnedFiles = @($priorOwnedFiles) + @($ownedFiles)
        $allOwnedDirs = @($priorOwnedDirs) + @($ownedDirs)
        Remove-BloodTombstones -Root $resolvedRoot -ActiveStdStoreSlot $slot -OwnedFiles $allOwnedFiles -OwnedDirs $allOwnedDirs -OwnedTombstones @($ownedTombstones)
        $liveOwnedDirs = New-Object 'System.Collections.Generic.List[string]'
        foreach ($od in $ownedDirs) {
            $odRel = ([string]$od).Replace('/', '\')
            $odFull = [System.IO.Path]::GetFullPath((Join-Path $resolvedRoot $odRel))
            if ($odRel.Equals("share\blood\$slot", [System.StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $odFull)) {
                $liveOwnedDirs.Add($odRel)
            }
        }
        $liveOwnedTombstones = New-Object 'System.Collections.Generic.List[string]'
        foreach ($ot in $ownedTombstones) {
            $otRel = ([string]$ot).Replace('/', '\')
            $otFull = [System.IO.Path]::GetFullPath((Join-Path $resolvedRoot $otRel))
            if (Test-Path -LiteralPath $otFull) {
                $liveOwnedTombstones.Add($otRel)
            }
        }
        if ($liveOwnedDirs.Count -ne $ownedDirs.Count -or $liveOwnedTombstones.Count -ne $ownedTombstones.Count) {
            $manifestObj.owned_dirs = @($liveOwnedDirs)
            $manifestObj.owned_tombstones = @($liveOwnedTombstones)
            Write-BloodUtf8FileAtomic -Path $manifestPath -Content (($manifestObj | ConvertTo-Json -Depth 4) + "`n")
        }

        Write-Host ""
        Write-Host "Blood $resolvedVersion installed to: $resolvedRoot"
        Write-Host "  blood.exe: $(Join-Path $liveBinDir 'blood.exe')"
        Write-Host "  std-store: $liveSlotDir"
        foreach ($docSpec in @(
            @{ Label = "Upgrade guide"; Rel = "migrations\UPGRADE.md" },
            @{ Label = "API diff";      Rel = "migrations\api-diff.txt" },
            @{ Label = "Agent skill";   Rel = "skill\SKILL.md" }
        )) {
            $docPath = Join-Path $liveShareBloodDir $docSpec.Rel
            try {
                Assert-BloodDestinationPathChainSafe -Root $resolvedRoot -Path $docPath -IncludePath
                $docAttrs = Get-BloodAttributesOrNull -Path (Get-BloodNormalizedExtendedPath -Path $docPath)
                if ($null -ne $docAttrs -and
                    (($docAttrs -band [System.IO.FileAttributes]::Directory) -eq 0) -and
                    (($docAttrs -band [System.IO.FileAttributes]::ReparsePoint) -eq 0)) {
                    Write-Host ("  {0}: {1}" -f $docSpec.Label, $docPath)
                }
            } catch {}
        }

        if (-not $SkipDoctor) {
            Invoke-BloodToolchainDoctor -InstallBinDir $liveBinDir
        }

        return [pscustomobject]@{
            InstallRoot   = $resolvedRoot
            Version       = $resolvedVersion
            VersionBanner = $versionBanner
            Sha256        = $actualSha
            StdStoreSlot  = $slot
            ManifestPath  = $manifestPath
            PathEntry     = $pathToken
            PathUpdated   = $pathUpdated
        }
    } finally {
        if ($null -ne $snapshotStream) { $snapshotStream.Dispose() }
        if ($stageDir) {
            try { Remove-BloodPathForce -Root $resolvedRoot -Path $stageDir } catch {}
        }
        if ($downloadTemp) {
            try {
                # The private directory is the cleanup anchor, including when TEMP
                # itself is a stable junction. Do not recurse through a reparse point.
                $downloadExt = Get-BloodNormalizedExtendedPath -Path $downloadTemp
                foreach ($child in [System.IO.Directory]::GetFileSystemEntries($downloadExt)) {
                    Remove-BloodPathForce -Root $downloadTemp -Path $child
                }
                [System.IO.Directory]::Delete($downloadExt, $false)
            } catch {}
        }
    }
}

# Only execute main install flow when invoked directly (not when dot-sourced for unit tests).
if ($MyInvocation.InvocationName -ne '.') {
    $installArgs = @{
        Version           = $Version
        Repo              = $Repo
        Arch              = $Arch
        ArchivePath       = $ArchivePath
        ChecksumsPath     = $ChecksumsPath
        ArchiveUrl        = $ArchiveUrl
        ChecksumsUrl      = $ChecksumsUrl
        InstallRoot       = $InstallRoot
        NoPathUpdate      = $NoPathUpdate
        SkipDoctor        = $SkipDoctor
        EnvRegistrySubKey = $EnvRegistrySubKey
    }
    if ($PSBoundParameters.ContainsKey('ExpectedSha256')) {
        $installArgs['ExpectedSha256'] = $ExpectedSha256
    }
    [void](Invoke-BloodInstall @installArgs)
}
