#!/bin/sh
# tools/release-readme.sh — print the README.md a Linux or macOS release tarball carries.
#
#   tools/release-readme.sh [--channel <channel>] linux <tool> <version> <archive> <platform note>
#   tools/release-readme.sh [--channel <channel>] macos <tool> <version> <archive>
#
# --channel names the Anomaly Releases channel the tarball is built for: dev or stable (the
# channel choice of .github/workflows/release-tool.yml), default stable. The verify line points at
# that channel's manifest, https://anoma.ly/release/<tool>/cli/<channel>.json.
#
# The one-line description is the public `about` column of tools/win-release-targets.tsv, the row
# the Windows release reads too, so a shipped README never scrapes apps/<tool>/package.blood's
# `///` notes (build host paths, BLOOD_RT_SCRUB, internal directories stay in the checkout). A
# tool with no row falls back to a clean generic line. The closing link is the tool's `homepage`
# in .github/release/tools.json, the registry the release workflow reads, or
# https://blood-lang.org/<tool> when the tool has no row or no homepage there.
#
# Both tarball builders call this, so the verify line names the one place a release's checksums
# are published: the tool's Anomaly Releases manifest. POSIX sh, zero Python.
set -eu
LC_ALL=C
export LC_ALL

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

die() {
    printf 'release-readme: %s\n' "$*" >&2
    exit 2
}

channel=stable
case ${1:-} in
    --channel)
        [ $# -ge 2 ] || die "--channel needs a value: dev or stable"
        channel=$2
        shift 2
        ;;
esac
case $channel in
    dev | stable) ;;
    *) die "the channel must be dev or stable: '$channel'" ;;
esac

case ${1:-} in
    -h | --help)
        usage
        exit 0
        ;;
    linux | macos) platform=$1 ;;
    *)
        usage >&2
        exit 2
        ;;
esac
shift

[ $# -ge 3 ] || {
    usage >&2
    exit 2
}
tool=$1
version=$2
archive=$3
note=${4:-}
case $platform in
    linux) [ $# -eq 4 ] || die "linux needs the platform note as the fourth argument" ;;
    macos) [ $# -eq 3 ] || die "macos takes no platform note" ;;
esac

case $tool in
    '' | *[!a-z0-9-]*) die "the tool name must be lower-case letters, digits and dashes: '$tool'" ;;
    -* | *-) die "the tool name must not begin or end with a dash: '$tool'" ;;
esac
case $version in
    '' | *[!0-9A-Za-z.+~-]*) die "the version must look like 0.1.0: '$version'" ;;
esac
case $archive in
    '' | *[!A-Za-z0-9._+-]*) die "the archive name must be a bare file name: '$archive'" ;;
esac

root=$(CDPATH= cd "$(dirname "$0")/.." && pwd) || die "cannot locate the repository root"
about=
targets=$root/tools/win-release-targets.tsv
if [ -f "$targets" ]; then
    about=$(awk -F '\t' -v tool="$tool" '
        /^[ \t]*#/ { next }
        $1 == tool {
            line = $2
            sub(/\r$/, "", line)
            if (line != "") { print line; exit }
        }
    ' "$targets")
fi
[ -n "$about" ] || about="$tool — a fast native CLI written in Blood."

# The tool's homepage in tools.json. A tiny JSON scanner, not a line match, so it reads the
# `homepage` key of the tool's own top-level object however the file is formatted; jq is not
# assumed on a machine that cuts tarballs.
homepage=
registry=$root/.github/release/tools.json
if [ -f "$registry" ]; then
    homepage=$(awk -v tool="$tool" '
        { text = text $0 "\n" }
        END {
            n = length(text); depth = 0; cur = ""; want = 0; found = 0; out = ""; saw_open = 0
            for (i = 1; i <= n; i++) {
                c = substr(text, i, 1)
                if (c == "\"") {
                    if (saw_open && depth == 0) exit 1
                    s = ""; closed = 0
                    for (i++; i <= n; i++) {
                        c = substr(text, i, 1)
                        if (c == "\n" || c == "\r") exit 1
                        if (c == "\\") {
                            if (i >= n) exit 1
                            i++; e = substr(text, i, 1)
                            if (e == "\n" || e == "\r") exit 1
                            if (e == "/" || e == "\"" || e == "\\") s = s e
                            else s = s c e
                            continue
                        }
                        if (c == "\"") { closed = 1; break }
                        s = s c
                    }
                    if (!closed) exit 1
                    j = i + 1
                    while (j <= n && substr(text, j, 1) ~ /[ \t\r\n]/) j++
                    if (substr(text, j, 1) == ":") {
                        if (want) exit 1
                        if (depth == 1) cur = s
                        want = (depth == 2 && cur == tool && s == "homepage")
                        i = j
                    } else if (want) {
                        if (s == "") exit 1
                        out = s; found = 1; want = 0
                    }
                    continue
                }
                if (c ~ /[ \t\r\n]/) continue
                if (want) exit 1
                if (saw_open && depth == 0) exit 1
                if (c == "{" || c == "[") { depth++; saw_open = 1 }
                else if (c == "}" || c == "]") { depth--; if (depth < 0) exit 1; if (depth == 0) cur = "" }
            }
            if (!saw_open || depth != 0 || want) exit 1
            if (found) print out
        }
    ' "$registry") || die "invalid or unreadable $registry (or non-string/empty homepage for $tool)"
    case $homepage in
        '') ;;
        https://*[!A-Za-z0-9./_~:?#%=\&+-]*) die "$registry has an odd homepage for $tool: '$homepage'" ;;
        https://[A-Za-z0-9]*) ;;
        *) die "$registry has a homepage for $tool that is not an https URL: '$homepage'" ;;
    esac
fi
[ -n "$homepage" ] || homepage=https://blood-lang.org/$tool

printf '# %s\n\n' "$tool"
printf '%s\n\n' "$about"
printf 'Version %s.\n\n' "$version"
case $platform in
    linux)
        printf '%s\n\n' "$note"
        printf 'Install it with:\n\n'
        printf '    tar -xzf %s\n' "$archive"
        printf '    install -m 0755 %s /usr/local/bin/%s\n\n' "$tool" "$tool"
        verify=sha256sum
        ;;
    macos)
        printf 'This is the Apple silicon build (arm64). Unpack it and move the executable onto your PATH:\n\n'
        printf '    tar -xzf %s\n' "$archive"
        printf '    install -m 0755 %s /usr/local/bin/%s\n\n' "$tool" "$tool"
        printf 'The binary is ad-hoc signed. If a browser quarantined the download, clear the\n'
        printf 'quarantine flag once with:\n\n'
        printf '    xattr -d com.apple.quarantine %s\n\n' "$tool"
        verify='shasum -a 256'
        ;;
esac
printf 'Verify the download: the SHA-256 this prints must equal the one for %s in\n' "$archive"
printf 'https://anoma.ly/release/%s/cli/%s.json:\n\n' "$tool" "$channel"
printf '    %s %s\n\n' "$verify" "$archive"
printf 'The tarball holds:\n\n'
printf -- '- `%s`: the executable\n' "$tool"
printf -- '- `LICENSE`: the repository licence\n'
printf -- '- `THIRD-PARTY-NOTICES.md`: third-party component notices\n'
printf -- '- `UNICODE-LICENSE.txt`: the Unicode data licence\n'
printf -- '- `README.md`: this file\n\n'
printf 'Documentation and releases: %s\n' "$homepage"
