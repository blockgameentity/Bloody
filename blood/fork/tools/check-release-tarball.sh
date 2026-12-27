#!/bin/sh
# tools/check-release-tarball.sh — the release-tarball gate. Cut a release only when this exits 0
# for every asset that goes into SHA256SUMS.txt, before anything is uploaded.
#
#   tools/check-release-tarball.sh [--strict] [--name <tool>] [--target <name>] [--max-glibc <version>] [--aarch64-sysroot <dir>] <asset>...
#
# An asset is a `.tar.gz` / `.tgz` / `.tar` (POSIX) or a `.zip` (Windows, `<tool>.exe` inside).
# The target comes from the file name unless --target says otherwise: `bgrep-0.1.4-linux-x86_64.tar.gz`
# is linux-x86_64, `bgrep-0.1.6-windows-x86_64.zip` is windows-x86_64. Targets: macos-arm64,
# macos-x64, linux-x86_64 (x86-64-v3), linux-x86_64-baseline, linux-arm64, windows-x86_64,
# windows-arm64, and each one's usual aliases (`linux-x64`, `linux-amd64`, `darwin-arm64`,
# `win-x64`, `win-arm64`, ...). A name the gate
# cannot read falls back to file(1) on the unpacked executable, and says so.
#
# Every asset must pass all of these:
#
#   manifest  tools ship at the archive root; the POSIX compiler tarball ships both blood and
#             blood-dev at the root, and the compiler zip ships both bin/blood.exe and
#             bin/bdev.exe to match the Windows installer. All archives include LICENSE,
#             README.md, THIRD-PARTY-NOTICES.md and a Unicode notice (NOTICE*,
#             LICENSE-UNICODE*, or UNICODE-LICENSE*);
#             no `._*` AppleDouble, `.DS_Store` or `__MACOSX/` entry; no absolute path, no `..`, no
#             dot-slash-slash (`./` followed by `/`) and no leading-dash (`-`) path components.
#             A compiler archive (`blood-X.Y.Z...`) pins its version in any present README.md,
#             share/skill/SKILL.md, share/blood/skill/SKILL.md, share/skill/.version or
#             share/blood/skill/.version: each must be a unique regular non-NUL file whose trimmed
#             `ver=X.Y.Z` lines or `.version` contents match `X.Y.Z`; absent pin files are skipped
#   owner     POSIX only: every entry owned by 0/0, root/root or root/wheel — a 1000 uid or a
#             developer user name fails. A zip stores no owner, so there is nothing to enforce
#   store     POSIX compiler tarball only: every std-store/ entry is a 0755 directory, a 0644
#             file or a 0755 executable (user-writable, never group- or other-writable), and the
#             unpacked std-store/ is removed by a plain `rm -rf` with no `chmod -R u+w` first
#   relr      POSIX only: `readelf -d` names no DT_RELR (RELR) and `readelf -V` names no
#             GLIBC_ABI_DT_RELR version need: a loader older than glibc 2.36 cannot run either.
#             `readelf` here is GNU readelf, Homebrew's greadelf or llvm-readelf, whichever this
#             host has (a Mac checking a Linux asset usually has only the LLVM one)
#   glibc     POSIX only: the highest GLIBC symbol version in `readelf -V` is <= 2.34 by default, or
#             <= the numeric --max-glibc value (2.27 for the compiler release). A readelf -V
#             failure or an unreadable/empty version set on a dynamically linked ELF fails closed
#   isa       linux-x86_64 declares `x86-64-v3` in `readelf -n`; linux-x86_64-baseline and
#             windows-x86_64 compiler archives (`blood`, covering both `blood.exe` and `bdev.exe`)
#             have zero AVX/AVX-512/VEX, BMI1/BMI2, `lzcnt`, `movbe`, or `popcnt` instructions in
#             `objdump -d` (`tzcnt` is allowed as `rep bsf`). linux-x86_64-baseline also declares no
#             x86-64-v3, and, when qemu-x86_64 (or qemu-x86_64-static) is installed, boots under
#             `-cpu Nehalem` and `-cpu qemu64`; linux-arm64 is `ARM aarch64` with the aarch64
#             interpreter and, when qemu-aarch64 (or qemu-aarch64-static) is installed, runs under
#             `-L /usr/aarch64-linux-gnu` (overridable via --aarch64-sysroot <dir>)
#   macho     macos only: `otool -L` links nothing but /usr/lib/libSystem.B.dylib
#   pe        windows only: `MZ`, a `PE\0\0` signature at e_lfanew, COFF machine 0x8664
#             (windows-x86_64) or 0xAA64 (windows-arm64), optional header magic 0x020B (PE32+), and
#             an import table with zero MinGW/MSYS/POSIX
#             DLLs (libgcc_s_*, libwinpthread*, libstdc++*, libssp*, msys-*, msys2-*, cygwin*).
#             The MSVC runtime (vcruntime140*.dll, ucrtbase.dll) and the api-ms-win-crt-*/
#             api-ms-win-core-* shims it imports are part of Windows, not a POSIX layer, so they
#             pass: a PE built by cl.exe must not be rejected for needing them
#   leak      no private reference inside any text doc or the binary's strings, matched without
#             regard to case: any repository under the project's GitHub org other than the public
#             compiler, Homebrew tap, opencode and opentui, a developer home directory, a tailnet
#             name. The one allowed
#             home path is /home/linuxbrew/.linuxbrew/ (mirrored in apps/bdev/release_check.blood);
#             nested relative segments (e.g. compiler/llvm/home/...) are allowed while unprefixed
#             /home/<user> or /Users/<user> paths (including attached flags, shell defaults like
#             ${HOME:-/home/...} and ${HOME-/home/...}, ./ and ../, file:// URIs, and canonical
#             prefixed OS home roots) fail closed. Public hosts (blood-lang.org), the public tap and
#             the public anomalyco/blood, anomalyco/opencode and anomalyco/opentui repos are fine.
#             The same tag covers a second, dedicated rule over every text doc the archive carries
#             (README.md, CHANGELOG.md, *.md, *.txt, and shipped share/ text assets): no URL into a private source repository, and no
#             `bbench` (not published yet) in a tool that is not bbench. The compiler itself is
#             public, so `blood build`, `blood load`, `blood check`, `blood test` and
#             github.com/anomalyco/blood URLs are allowed in a released tool's docs
#
# --strict turns a skipped check (no otool, no qemu, no strings) into a failure, so CI can insist
# that every asset was inspected by a machine able to inspect it.
#
# Self-test, on an x86_64 Linux host with gcc, clang/lld-link, tar, readelf, objdump and unzip:
#
#   tools/check-release-tarball-test.sh
#
# It builds one throwaway fixture per failure above (bad owner, missing licence, DT_RELR, VEX code
# in a -baseline asset, a name that lies about the arch, an AppleDouble sidecar, a 32-bit PE, a PE
# importing libwinpthread, a private repo path in a README, an unreleased tool name in a README,
# a mismatched compiler version pin, a nested-in-a-folder zip) and asserts the gate rejects each,
# then accepts a clean tarball, a clean .zip and a bdev archive whose own docs name the compiler.
# Both scripts are POSIX sh with zero Python.
set -u
LC_ALL=C
export LC_ALL

tar_is_gnu=0
tar_is_bsd=0
case $(tar --version 2>/dev/null || :) in
    *'GNU tar'*) tar_is_gnu=1 ;;
    *bsdtar* | *libarchive*) tar_is_bsd=1 ;;
esac

tab=$(printf '\t')
if [ -n "${TMPDIR:-}" ]; then
    case $TMPDIR in
        /*) resolved_tmp=$(CDPATH='' cd -P -- "$TMPDIR" && pwd -P) ;;
        *)  resolved_tmp=$(CDPATH='' cd -P -- "./$TMPDIR" && pwd -P) ;;
    esac || exit 2
    [ -n "$resolved_tmp" ] || exit 2
    TMPDIR=$resolved_tmp; export TMPDIR
fi
work=$(mktemp -d) || {
    printf 'check-release-tarball: cannot create a temporary directory\n' >&2
    exit 2
}
[ -n "$work" ] && [ -d "$work" ] || exit 2
cleanup() {
    trap '' HUP INT TERM
    trap - EXIT
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
case $work in
    /*) resolved_work=$(CDPATH='' cd -P -- "$work" && pwd -P) ;;
    *)  resolved_work=$(CDPATH='' cd -P -- "./$work" && pwd -P) ;;
esac || exit 2
[ -n "$resolved_work" ] || exit 2
work=$resolved_work

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

fails=0
skips=0
strict=0
want_name=
want_target=
max_glibc=2.34
aarch64_sysroot=/usr/aarch64-linux-gnu
assets=$work/assets
: > "$assets"

while [ $# -gt 0 ]; do
    case $1 in
        --strict) strict=1 ;;
        --name | --target | --max-glibc | --aarch64-sysroot)
            [ $# -ge 2 ] || { printf 'check-release-tarball: %s needs a value\n' "$1" >&2; exit 2; }
            case $1 in
                --name) want_name=$2 ;;
                --target) want_target=$2 ;;
                --max-glibc) max_glibc=$2 ;;
                --aarch64-sysroot) aarch64_sysroot=$2 ;;
            esac
            shift
            ;;
        --name=*) want_name=${1#--name=} ;;
        --target=*) want_target=${1#--target=} ;;
        --max-glibc=*) max_glibc=${1#--max-glibc=} ;;
        --aarch64-sysroot=*) aarch64_sysroot=${1#--aarch64-sysroot=} ;;
        -h | --help) usage; exit 0 ;;
        -*) printf 'check-release-tarball: unknown option %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
        *) printf '%s\n' "$1" >> "$assets" ;;
    esac
    shift
done

if [ ! -s "$assets" ]; then
    usage >&2
    exit 2
fi
case $max_glibc in
    '' | *[!0-9.]*) printf 'check-release-tarball: --max-glibc must be a dotted numeric version: %s\n' "$max_glibc" >&2; exit 2 ;;
esac
printf '%s\n' "$max_glibc" | grep -Eq '^[0-9]+\.[0-9]+(\.[0-9]+)?$' || {
    printf 'check-release-tarball: --max-glibc must be a dotted numeric version: %s\n' "$max_glibc" >&2
    exit 2
}
_arg_nl='
'
_arg_cr=$(printf '\r')
case $aarch64_sysroot in
    '' | -*)
        printf "check-release-tarball: --aarch64-sysroot must be a non-empty path without leading '-' or newlines: %s\n" "$aarch64_sysroot" >&2
        exit 2
        ;;
    *"$_arg_nl"* | *"$_arg_cr"*)
        printf "check-release-tarball: --aarch64-sysroot must be a non-empty path without leading '-' or newlines: %s\n" "$aarch64_sysroot" >&2
        exit 2
        ;;
esac

ok() { printf 'ok    %s [%s] %s\n' "$tb_base" "$1" "$2"; }
skip() { skips=$((skips + 1)); printf 'skip  %s [%s] %s\n' "$tb_base" "$1" "$2"; }
bad() { fails=$((fails + 1)); printf 'FAIL  %s [%s] %s\n' "$tb_base" "$1" "$2"; }
more() { printf '        %s\n' "$*"; }

strip_suffix() {
    _s=$1
    case $_s in
        *.tar.gz) _s=${_s%.tar.gz} ;;
        *.tgz) _s=${_s%.tgz} ;;
        *.tar.xz) _s=${_s%.tar.xz} ;;
        *.tar.zst) _s=${_s%.tar.zst} ;;
        *.tar) _s=${_s%.tar} ;;
        *.zip) _s=${_s%.zip} ;;
    esac
    printf '%s\n' "$_s"
}

kind_of() {
    case $1 in
        *.zip) printf 'zip\n' ;;
        *) printf 'tar\n' ;;
    esac
}

name_of() {
    awk -v s="$1" 'BEGIN {
        if (s ~ /^blood-(macos|darwin|linux|windows|win|win64|x86_64|x86-64|x64|amd64|arm64|aarch64)(-|$)/) {
            print "blood"
        } else if (match(s, /-v?[0-9]+[.][0-9]/)) {
            print substr(s, 1, RSTART - 1)
        } else if (s ~ /^blood-[a-z0-9]+(-|$)/) {
            sub(/-(macos|darwin|linux|windows|win|win64|x86_64|x86-64|x64|amd64|arm64|aarch64).*$/, "", s)
            print s
        } else {
            sub(/-.*$/, "", s)
            print s
        }
    }' </dev/null
}

target_of() { # stem, release name
    case $1 in
        "$2"-*) _r=${1#"$2"-} ;;
        *) _r=$1 ;;
    esac
    case $_r in
        v[0-9]* | [0-9]*) _r=${_r#*-} ;;
    esac
    printf '%s\n' "$_r"
}

normalize_target() {
    case $1 in
        macos-arm64 | darwin-arm64 | arm64-macos | macos-aarch64 | aarch64-macos) printf 'macos-arm64\n' ;;
        macos-x64 | macos-x86_64 | darwin-x64 | darwin-x86_64 | x86_64-macos | x64-macos) printf 'macos-x64\n' ;;
        linux-x86_64 | linux-x64 | linux-amd64 | linux-x86-64 | x86_64-linux | x64-linux) printf 'linux-x86_64\n' ;;
        linux-x86_64-baseline | linux-x64-baseline | linux-amd64-baseline | linux-x86-64-baseline | x86_64-baseline)
            printf 'linux-x86_64-baseline\n'
            ;;
        linux-arm64 | linux-aarch64 | aarch64-linux | arm64-linux) printf 'linux-arm64\n' ;;
        windows-x86_64 | windows-x64 | windows-amd64 | windows-x86-64 | win-x86_64 | win-x64 | win64)
            printf 'windows-x86_64\n'
            ;;
        windows-arm64 | windows-aarch64 | win-arm64) printf 'windows-arm64\n' ;;
        *) printf '\n' ;;
    esac
}

magic_target() {
    _m=$(file -b "$1" 2>/dev/null) || return 0
    case $_m in
        *Mach-O*arm64* | *Mach-O*ARM64*) printf 'macos-arm64\n' ;;
        *Mach-O*x86_64*) printf 'macos-x64\n' ;;
        *"ARM aarch64"*) printf 'linux-arm64\n' ;;
        *ELF*x86-64*) printf 'linux-x86_64\n' ;;
        *PE32+*x86-64* | *PE32+*x86_64*) printf 'windows-x86_64\n' ;;
        *PE32+*Aarch64* | *PE32+*AArch64* | *PE32+*aarch64* | *PE32+*ARM64*) printf 'windows-arm64\n' ;;
    esac
}

# Normalizes an archive member path as release_member_key does in apps/bdev/release/check.blood:
# every empty and "." segment is dropped, joined by "/". The original spelling is kept for tar and
# zip extraction.
norm_path_awk='
    function norm_path(p,   a, n, i, out) {
        n = split(p, a, "/")
        out = ""
        for (i = 1; i <= n; i++) {
            if (a[i] == "" || a[i] == ".") continue
            if (out != "") out = out "/"
            out = out a[i]
        }
        return out
    }
'

# Validates a ZIP extra-field block and rejects the 0x7075 Unicode Path field, whose presence would
# let extractors disagree with the audited central-directory name.
zip_extra_awk='
    function check_zip_extra(arr, start, len,   ep, endp, eid, esz) {
        ep = start
        endp = start + len
        while (ep < endp) {
            if (ep + 3 >= endp) return 2
            eid = arr[ep] + arr[ep + 1] * 256
            esz = arr[ep + 2] + arr[ep + 3] * 256
            if (ep + 4 + esz > endp) return 2
            if (eid == 28789) return 1
            ep += 4 + esz
        }
        return 0
    }
'

# The stored path of the first entry whose last component is $2. A leading "./" is kept, so the
# name can be handed straight back to tar; it is stripped only where the archive layout is judged.
member_path() {
    awk -v want="$2" "$norm_path_awk"'
        {
            p = $0
            sub(/\/$/, "", p)
            c = norm_path(p)
            n = split(c, a, "/")
            if (a[n] == want) { print p; exit }
        }
    ' "$1"
}

# The mode field of the regular-file entry stored at $2.
member_mode() {
    awk -v path="$2" '
        length($0) >= length(path) && substr($0, length($0) - length(path) + 1) == path && $1 ~ /^-/ {
            print $1
            exit
        }
    ' "$1"
}

# The first permission character of the archive entry named $1 in $tb_work/long, or empty if no
# listing line names it. A regular file is "-"; symlinks, hardlinks and device nodes are other
# letters, which the pin reader rejects without extracting them. A zip from a non-unix host (MS-DOS,
# FAT, NTFS) stores external_attr=0, which `unzip -Zl` lists as `?`; that is a regular file too.
# Field offsets into a long-listing line, and the line with those leading fields stripped.
long_entry_awk='
    function long_entry_from(kind, lister) {
        if (kind == "zip" && lister == "unzip") return 10
        if (kind != "zip" && $2 ~ /^[^\/ ]+\/[^\/ ]+$/) return 6
        return 9
    }
    function long_entry_tail(from,   k, s) {
        s = $0
        for (k = 1; k < from; k++) sub(/^[[:space:]]*[^[:space:]]+[[:space:]]+/, "", s)
        return s
    }
'
member_type() {
    awk -v path="$1" -v kind="$tb_kind" -v lister="${tb_lister:-${_lister:-}}" "$long_entry_awk"'
        {
            from = long_entry_from(kind, lister)
            if (kind == "zip" && lister == "unzip") {
                if (NF < from || $1 !~ /^[-?dlcbps]/) next
            }
            tail = long_entry_tail(from)
            t = substr($1, 1, 1)
            if (tail == path ||
                ((t == "l" || t == "h") &&
                 (substr(tail, 1, length(path) + 4) == path " -> " ||
                  substr(tail, 1, length(path) + 9) == path " link to "))) {
                if (kind == "zip" && lister == "unzip" && t == "?" && $3 != "unx") {
                    if (tail !~ /\/$/) print "-"
                    exit
                }
                print t
                exit
            }
        }
    ' "$tb_work/long"
}

# Parse the long listing of `unzip -Zl` from $1 into $2, keeping only mode lines.
parse_unzip_long() {
    awk 'NF >= 10 && length($1) >= 7 && length($1) <= 10 && $1 ~ /^[-?dlcbps][-rwxstSTashv?]+$/ && $2 ~ /^[0-9]+\.[0-9]+$/' "$1" > "$2"
}

# Reject any archive entry that is not a regular file or directory before anything is extracted, and
# fail closed when the long listing and the name listing disagree on how many entries exist. The
# listing defaults to $tb_work/long; $1 and $2 may name another listing file and its lister.
check_entry_types() {
    _cet_long=${1:-$tb_work/long}
    _cet_lister=${2:-${tb_lister:-${_lister:-}}}
    _names_n=$(wc -l < "$tb_work/names" | tr -d ' ')
    _long_n=$(wc -l < "$_cet_long" | tr -d ' ')
    if [ "$_long_n" -ne "$_names_n" ]; then
        bad manifest "archive listing mismatch ($_long_n long entries vs $_names_n names)"
        return 1
    fi
    awk -v kind="$tb_kind" -v lister="$_cet_lister" "$long_entry_awk"'
        {
            from = long_entry_from(kind, lister)
            if (NF < from) {
                print "<unreadable entry>"
                next
            }
            tail = long_entry_tail(from)
            t = substr($1, 1, 1)
            if (t == "-" || t == "d") next
            if (kind == "zip" && lister == "unzip" && t == "?" && $3 != "unx") next
            if (t == "l") sub(/ -> .*$/, "", tail)
            if (t == "h") sub(/ link to .*$/, "", tail)
            print tail
        }
    ' "$_cet_long" > "$tb_work/types.bad" || {
        bad manifest "cannot scan archive entry types"
        return 1
    }
    if [ -s "$tb_work/types.bad" ]; then
        head -n 10 "$tb_work/types.bad" > "$tb_work/types.bad10"
        while IFS= read -r _bt; do
            [ -n "$_bt" ] || _bt="<unreadable entry>"
            bad manifest "$_bt is not a regular file or directory"
        done < "$tb_work/types.bad10"
        return 1
    fi
    return 0
}

# Compare each ZIP local file header with its central directory entry.
# Reject bad signatures, flags, methods, checksums, sizes, names, bounds, or extra fields.
check_zip_lfh() {
    _cd_count=$1
    _cd_off=$2
    _lfh_bad=0
    _lfh_reported=0
    _lfh_rows=0
    if [ ! -r "$tb_work/cd.lfh" ]; then
        bad manifest "cannot read zip local-header list"
        return 1
    fi
    : > "$tb_work/lfh.bytes"
    : > "$tb_work/lfh_x.bytes"
    _lfh_tab=$(printf '\t')
    while IFS="$_lfh_tab" read -r _loff _lmeth _lcrc _lcsize _lusize _lnlen _lnhex _lname; do
        [ -n "$_loff" ] || continue
        _lfh_rows=$((_lfh_rows + 1))
        if [ "$_loff" -gt "$_cd_off" ] || [ "$((_cd_off - _loff))" -lt "$((30 + _lnlen))" ]; then
            if [ "$_lfh_reported" -lt 10 ]; then
                bad manifest "a zip member's local header ($_lname) is past the central directory"
                _lfh_reported=$((_lfh_reported + 1))
            fi
            _lfh_bad=1
            continue
        fi
        if ! LC_ALL=C od -An -v -tu1 -j "$_loff" -N $((30 + _lnlen)) -- "$tb_asset" > "$tb_work/lfh.bytes" 2>/dev/null; then
            if [ "$_lfh_reported" -lt 10 ]; then
                bad manifest "cannot read the local header of zip member ($_lname)"
                _lfh_reported=$((_lfh_reported + 1))
            fi
            _lfh_bad=1
            continue
        fi
        _lfh_out=$(LC_ALL=C awk -v cd_off="$_cd_off" -v loff="$_loff" -v cmeth="$_lmeth" \
            -v ccrc="$_lcrc" -v ccsize="$_lcsize" -v cusize="$_lusize" \
            -v cnlen="$_lnlen" -v cnhex="$_lnhex" '
            { for (i = 1; i <= NF; i++) b[++n] = $i }
            END {
                if (n != 30 + cnlen + 0) { print "BAD_SIZE"; exit }
                if (b[1] != 80 || b[2] != 75 || b[3] != 3 || b[4] != 4) { print "BAD_SIG"; exit }
                lflags = b[7] + b[8] * 256
                if (int(lflags) % 2 != 0) { print "BAD_ENC"; exit }
                lmeth = b[9] + b[10] * 256
                if (lmeth != cmeth + 0) { print "BAD_METH"; exit }
                lcrc = b[15] + b[16] * 256 + b[17] * 65536 + b[18] * 16777216
                lcsize = b[19] + b[20] * 256 + b[21] * 65536 + b[22] * 16777216
                lusize = b[23] + b[24] * 256 + b[25] * 65536 + b[26] * 16777216
                if (int(lflags / 8) % 2 == 0 &&
                    (lcrc != ccrc + 0 || lcsize != ccsize + 0 || lusize != cusize + 0)) {
                    print "BAD_META"
                    exit
                }
                lnlen = b[27] + b[28] * 256
                lxlen = b[29] + b[30] * 256
                if (lnlen != cnlen + 0) { print "BAD_NAME"; exit }
                lhex = ""
                for (i = 1; i <= cnlen + 0; i++) lhex = lhex sprintf("%02x", b[30 + i])
                if (lhex != cnhex) { print "BAD_NAME"; exit }
                if (loff + 30 + cnlen + lxlen + ccsize > cd_off + 0) { print "BAD_BOUNDS"; exit }
                printf "OK %d\n", lxlen
            }
        ' "$tb_work/lfh.bytes") || _lfh_out=BAD_READ
        case $_lfh_out in
            OK\ *)
                _lxlen=${_lfh_out#OK }
                if [ "$_lxlen" -gt 0 ]; then
                    _lxoff=$((_loff + 30 + _lnlen))
                    if ! LC_ALL=C od -An -v -tu1 -j "$_lxoff" -N "$_lxlen" -- "$tb_asset" > "$tb_work/lfh_x.bytes" 2>/dev/null; then
                        if [ "$_lfh_reported" -lt 10 ]; then
                            bad manifest "cannot read the extra field of zip member ($_lname)"
                            _lfh_reported=$((_lfh_reported + 1))
                        fi
                        _lfh_bad=1
                    else
                        _lfh_extra=$(LC_ALL=C awk -v lxlen="$_lxlen" "$zip_extra_awk"'
                            { for (i = 1; i <= NF; i++) b[++n] = $i }
                            END {
                                if (n != lxlen + 0) { print 2; exit }
                                print check_zip_extra(b, 1, lxlen + 0)
                            }
                        ' "$tb_work/lfh_x.bytes") || _lfh_extra=2
                        case $_lfh_extra in
                            0) ;;
                            1)
                                if [ "$_lfh_reported" -lt 10 ]; then
                                    bad manifest "a zip member's local header ($_lname) uses a disallowed extra field (0x7075 Unicode Path extra field)"
                                    _lfh_reported=$((_lfh_reported + 1))
                                fi
                                _lfh_bad=1
                                ;;
                            *)
                                if [ "$_lfh_reported" -lt 10 ]; then
                                    bad manifest "a zip member's local header ($_lname) uses a malformed extra field"
                                    _lfh_reported=$((_lfh_reported + 1))
                                fi
                                _lfh_bad=1
                                ;;
                        esac
                    fi
                fi
                ;;
            BAD_SIG)
                if [ "$_lfh_reported" -lt 10 ]; then
                    bad manifest "a zip member's local header ($_lname) has a bad signature"
                    _lfh_reported=$((_lfh_reported + 1))
                fi
                _lfh_bad=1
                ;;
            BAD_ENC)
                if [ "$_lfh_reported" -lt 10 ]; then
                    bad manifest "a zip member's local header ($_lname) is encrypted (general-purpose bit 0); a release archive ships plain members"
                    _lfh_reported=$((_lfh_reported + 1))
                fi
                _lfh_bad=1
                ;;
            BAD_METH)
                if [ "$_lfh_reported" -lt 10 ]; then
                    bad manifest "a zip member's local header ($_lname) compression method disagrees with its central directory entry"
                    _lfh_reported=$((_lfh_reported + 1))
                fi
                _lfh_bad=1
                ;;
            BAD_META)
                if [ "$_lfh_reported" -lt 10 ]; then
                    bad manifest "a zip member's local header ($_lname) size or checksum disagrees with its central directory entry"
                    _lfh_reported=$((_lfh_reported + 1))
                fi
                _lfh_bad=1
                ;;
            BAD_NAME)
                if [ "$_lfh_reported" -lt 10 ]; then
                    bad manifest "a zip member's local header ($_lname) name disagrees with its central directory entry"
                    _lfh_reported=$((_lfh_reported + 1))
                fi
                _lfh_bad=1
                ;;
            BAD_BOUNDS)
                if [ "$_lfh_reported" -lt 10 ]; then
                    bad manifest "a zip member's local data ($_lname) overlaps the central directory"
                    _lfh_reported=$((_lfh_reported + 1))
                fi
                _lfh_bad=1
                ;;
            *)
                if [ "$_lfh_reported" -lt 10 ]; then
                    bad manifest "a zip member's local header ($_lname) is unreadable or truncated"
                    _lfh_reported=$((_lfh_reported + 1))
                fi
                _lfh_bad=1
                ;;
        esac
    done < "$tb_work/cd.lfh"
    if [ "$_lfh_bad" -eq 0 ] && [ "$_lfh_rows" -ne "$_cd_count" ]; then
        bad manifest "zip local-header list truncated"
        _lfh_bad=1
    fi
    rm -f "$tb_work/cd.lfh" "$tb_work/lfh.bytes" "$tb_work/lfh_x.bytes"
    [ "$_lfh_bad" -eq 0 ]
}

# Audit the ZIP central directory directly, because bsdtar only honors a Unix mode when the entry's
# host OS byte is 3 (unx), while Info-ZIP unzip also extracts external_attr 0120777 as a symlink for
# host OS 2, 3, 5, 12, 13, 16, 17, 18 and 30. That parser differential let a symlink slip past a
# bsdtar -tv check. host OS 1 (Amiga) is rejected because its translated permission bits cannot be
# verified. Read
# the last 65,577 bytes so a 20-byte ZIP64 end-of-central-directory locator immediately before any
# EOCD with a 65,535-byte comment is visible, then only the central directory so large archives stay
# fast. Reject ZIP64 records, multi-disk entries, encrypted entries, non-printable, backslash or
# colon names, duplicate raw/normalized/case-folding member names, entry kinds that disagree with
# their trailing slash, non-empty directories, stored-size mismatches, disallowed 0x7075 extra
# fields, and local file headers that disagree with their central directory entry.
check_zip_cd_types() {
    _zsize=$(wc -c < "$tb_asset" | tr -d ' ')
    _ztail=$((_zsize < 65577 ? _zsize : 65577))
    _names_n=$(wc -l < "$tb_work/names" | tr -d ' ')
    if ! LC_ALL=C od -An -v -tu1 -j $((_zsize - _ztail)) -N "$_ztail" "$tb_asset" > "$tb_work/eocd.bytes" 2>/dev/null; then
        bad manifest "cannot locate zip central directory"
        return 1
    fi
    _eocd=$(LC_ALL=C awk \
        -v zsize="$_zsize" -v ztail="$_ztail" -v expected_cnt="$_names_n" '
        { for (i = 1; i <= NF; i++) b[++n] = $i }
        END {
            if (n != ztail + 0) {
                print "bad_eocd"
                exit
            }
            for (i = n - 21; i >= 1; i--) {
                if (b[i] == 80 && b[i + 1] == 75 && b[i + 2] == 5 && b[i + 3] == 6 &&
                    b[i + 20] + b[i + 21] * 256 == n - (i + 21)) {
                    if (i > 20 && b[i - 20] == 80 && b[i - 19] == 75 &&
                        b[i - 18] == 6 && b[i - 17] == 7) {
                        print "zip64_loc"
                        exit
                    }
                    disk = b[i + 4] + b[i + 5] * 256
                    cd_disk = b[i + 6] + b[i + 7] * 256
                    cnt_disk = b[i + 8] + b[i + 9] * 256
                    cnt = b[i + 10] + b[i + 11] * 256
                    size = b[i + 12] + b[i + 13] * 256 + b[i + 14] * 65536 + b[i + 15] * 16777216
                    off = b[i + 16] + b[i + 17] * 256 + b[i + 18] * 65536 + b[i + 19] * 16777216
                    if (disk == 65535 || cd_disk == 65535 || cnt_disk == 65535 || cnt == 65535 ||
                        size == 4294967295 || off == 4294967295) {
                        print "zip64"
                        exit
                    }
                    eocd_off = (zsize - ztail) + (i - 1)
                    if (disk != 0 || cd_disk != 0 || cnt_disk != cnt ||
                        off + size != eocd_off || cnt + 0 != expected_cnt + 0) {
                        print "bad_eocd"
                        exit
                    }
                    printf "%.0f %.0f %.0f\n", cnt, size, off
                    exit
                }
            }
            print "bad_eocd"
        }
    ' "$tb_work/eocd.bytes") || {
        bad manifest "cannot locate zip central directory"
        return 1
    }
    rm -f "$tb_work/eocd.bytes"
    case $_eocd in
        bad_eocd | "")
            bad manifest "cannot locate zip central directory"
            return 1
            ;;
        zip64_loc)
            bad manifest "ZIP64 end-of-central-directory locator is not supported in release archives"
            return 1
            ;;
        zip64)
            bad manifest "ZIP64 central directories are not supported in release archives"
            return 1
            ;;
    esac
    read -r _cd_count _cd_size _cd_off <<EOF
$_eocd
EOF
    case $_cd_count in
        '' | *[!0-9]*)
            bad manifest "invalid zip central directory header"
            return 1
            ;;
    esac
    case $_cd_size in
        '' | *[!0-9]*)
            bad manifest "invalid zip central directory header"
            return 1
            ;;
    esac
    case $_cd_off in
        '' | *[!0-9]*)
            bad manifest "invalid zip central directory header"
            return 1
            ;;
    esac
    if [ "$_cd_count" -ne "$_names_n" ]; then
        bad manifest "invalid zip central directory header"
        return 1
    fi
    if [ "$_cd_off" -gt "$_zsize" ] || [ "$_cd_size" -gt "$((_zsize - _cd_off))" ]; then
        bad manifest "zip central directory exceeds archive size"
        return 1
    fi
    : > "$tb_work/cd.names"
    : > "$tb_work/cd.os"
    : > "$tb_work/cd.lfh"
    if [ "$_cd_count" -eq 0 ] && [ "$_cd_size" -eq 0 ] && [ "$_names_n" -eq 0 ]; then
        return 0
    fi
    if ! LC_ALL=C od -An -v -tu1 -j "$_cd_off" -N "$_cd_size" "$tb_asset" > "$tb_work/cd.bytes" 2>/dev/null; then
        bad manifest "cannot scan zip central directory"
        return 1
    fi
    _cd_out=$(LC_ALL=C TB_CD_NAMES="$tb_work/cd.names" TB_CD_OS="$tb_work/cd.os" TB_CD_LFH="$tb_work/cd.lfh" awk \
        -v count="$_cd_count" -v expected_size="$_cd_size" "$norm_path_awk""$zip_extra_awk"'
        function emit(tag, msg) {
            if (badnames < 10) print tag " " msg
            badnames++
        }
        function fmt_unix_mode(eattr_hi, ifmt,   m, t, s, i, w) {
            m = eattr_hi % 512
            t = "rwxrwxrwx"
            s = (ifmt == 4) ? "d" : "-"
            w = 256
            for (i = 1; i <= 9; i++) {
                s = s ((int(m / w) % 2) ? substr(t, i, 1) : "-")
                w = w / 2
            }
            return s
        }
        BEGIN {
            out_names = ENVIRON["TB_CD_NAMES"]
            out_os = ENVIRON["TB_CD_OS"]
            out_lfh = ENVIRON["TB_CD_LFH"]
            out_opened = 0
            lfh_opened = 0
            for (c = 32; c <= 126; c++) if (c != 92 && c != 58) okc[sprintf("%c", c)] = 1
        }
        { for (i = 1; i <= NF; i++) b[++n] = $i }
        END {
            pos = 1
            seen = 0
            badnames = 0
            bad_cd = 0
            while (pos <= n) {
                if (pos + 45 > n ||
                    b[pos] != 80 || b[pos + 1] != 75 || b[pos + 2] != 1 || b[pos + 3] != 2) {
                    bad_cd = 1
                    break
                }
                host_os = b[pos + 5]
                cd_flags = b[pos + 8] + b[pos + 9] * 256
                method = b[pos + 10] + b[pos + 11] * 256
                crc = b[pos + 16] + b[pos + 17] * 256 + b[pos + 18] * 65536 + b[pos + 19] * 16777216
                csize = b[pos + 20] + b[pos + 21] * 256 + b[pos + 22] * 65536 + b[pos + 23] * 16777216
                usize = b[pos + 24] + b[pos + 25] * 256 + b[pos + 26] * 65536 + b[pos + 27] * 16777216
                nlen = b[pos + 28] + b[pos + 29] * 256
                xlen = b[pos + 30] + b[pos + 31] * 256
                clen = b[pos + 32] + b[pos + 33] * 256
                disk_start = b[pos + 34] + b[pos + 35] * 256
                eattr_lo = b[pos + 38]
                eattr_hi = b[pos + 40] + b[pos + 41] * 256
                ifmt = int(eattr_hi / 4096)
                local_off = b[pos + 42] + b[pos + 43] * 256 + b[pos + 44] * 65536 + b[pos + 45] * 16777216
                nextpos = pos + 46 + nlen + xlen + clen
                if (nextpos - 1 > n) {
                    bad_cd = 1
                    break
                }
                name = ""
                nhex = ""
                bad_byte = 0
                for (k = 0; k < nlen; k++) {
                    c = b[pos + 46 + k]
                    if (!(sprintf("%c", c) in okc)) bad_byte = 1
                    nhex = nhex sprintf("%02x", c)
                    name = name ((c >= 32 && c <= 126) ? sprintf("%c", c) : "?")
                }
                shown = (name == "") ? "<empty>" : name
                if (csize == 4294967295 || usize == 4294967295 ||
                    local_off == 4294967295 || disk_start == 65535) {
                    emit("BAD_ZIP64_ENTRY", shown)
                }
                if (int(cd_flags) % 2 != 0) emit("BAD_ENC", shown)
                if (disk_start != 0 && disk_start != 65535) emit("BAD_DISK", shown)
                if (nlen == 0) {
                    emit("BAD_BYTE", "<empty>")
                } else if (bad_byte) {
                    emit("BAD_BYTE", shown)
                }
                xrc = check_zip_extra(b, pos + 46 + nlen, xlen)
                if (xrc == 1) {
                    emit("BAD_EXTRA", shown " (0x7075 Unicode Path extra field)")
                } else if (xrc != 0) {
                    emit("BAD_EXTRA", shown " (malformed extra field)")
                }
                unix = (host_os == 2 || host_os == 3 || host_os == 5 || host_os == 12 || host_os == 13 || host_os == 16 || host_os == 17 || host_os == 18 || host_os == 30)
                reject_entry = 0
                if (host_os == 1) {
                    emit("BAD_HOST_OS", shown)
                    reject_entry = 1
                } else if (ifmt != 0 && ifmt != 4 && ifmt != 8) {
                    emit("BAD_ENTRY", shown)
                    reject_entry = 1
                } else if (ifmt == 0 && unix) {
                    emit("BAD_ENTRY", shown)
                    reject_entry = 1
                }
                if (!reject_entry) {
                    slash_dir = (nlen > 0 && b[pos + 46 + nlen - 1] == 47)
                    dos_dir = (int(eattr_lo / 16) % 2)
                    if (ifmt == 4 && !slash_dir) {
                        emit("BAD_KIND", shown " (directory missing trailing slash)")
                    } else if (ifmt == 8 && slash_dir) {
                        emit("BAD_KIND", shown " (regular file ends with trailing slash)")
                    } else if (!unix && dos_dir != slash_dir) {
                        emit("BAD_KIND", shown " (DOS directory attribute disagrees with trailing slash)")
                    }
                    is_dir = (slash_dir || ifmt == 4 || (!unix && dos_dir))
                    if (is_dir && (usize != 0 || (method == 0 && csize != 0))) {
                        emit("BAD_DIR_DATA", shown)
                    } else if (method == 0 && csize != usize) {
                        emit("BAD_STORE_SIZE", shown)
                    }
                }
                if (!bad_byte && nlen > 0) {
                    nk = norm_path(name)
                    nkl = tolower(nk)
                    if ((name in seen_raw) || (nk in seen_norm) || (nkl in seen_fold)) {
                        emit("BAD_DUP", shown)
                    } else {
                        seen_raw[name] = 1
                        seen_norm[nk] = 1
                        seen_fold[nkl] = 1
                    }
                    out_opened = 1
                    print name > out_names
                    if (unix) printf "unx\t%s\t%s\n", fmt_unix_mode(eattr_hi, ifmt), name > out_os
                    else printf "dos\t-\t%s\n", name > out_os
                    if (local_off != 4294967295 && csize != 4294967295 && usize != 4294967295) {
                        lfh_opened = 1
                        printf "%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%s\t%s\n", local_off, method, crc, csize, usize, nlen, nhex, name > out_lfh
                    }
                }
                seen++
                pos = nextpos
            }
            if (out_opened && (close(out_names) != 0 || close(out_os) != 0)) exit 1
            if (lfh_opened && close(out_lfh) != 0) exit 1
            if (n != expected_size + 0 || bad_cd || seen != count + 0 || pos != n + 1) print "BAD_CD"
            else print "OK"
        }
    ' "$tb_work/cd.bytes") || {
        bad manifest "cannot scan zip central directory"
        return 1
    }
    rm -f "$tb_work/cd.bytes"
    _cd_ok=0
    _cd_bad=0
    _cd_entry_bad=0
    if [ -n "$_cd_out" ]; then
        while IFS= read -r _cline; do
            case $_cline in
                BAD_ENTRY\ *)
                    _bt=${_cline#BAD_ENTRY }
                    [ -n "$_bt" ] || _bt="<unreadable entry>"
                    bad manifest "$_bt is not a regular file or directory"
                    _cd_entry_bad=1
                    ;;
                BAD_HOST_OS\ *)
                    _bt=${_cline#BAD_HOST_OS }
                    bad manifest "a zip member ($_bt) uses unsupported host OS 1 (Amiga); translated permission bits cannot be verified"
                    _cd_entry_bad=1
                    ;;
                BAD_ZIP64_ENTRY\ *)
                    _bt=${_cline#BAD_ZIP64_ENTRY }
                    bad manifest "a zip member ($_bt) uses ZIP64 fields; ZIP64 zip entries are not supported in release archives"
                    _cd_entry_bad=1
                    ;;
                BAD_ENC\ *)
                    _bt=${_cline#BAD_ENC }
                    bad manifest "a zip member ($_bt) is encrypted (general-purpose bit 0); a release archive ships plain members"
                    _cd_entry_bad=1
                    ;;
                BAD_DISK\ *)
                    _bt=${_cline#BAD_DISK }
                    bad manifest "a zip member ($_bt) does not start on disk 0; multi-disk archives are not supported"
                    _cd_entry_bad=1
                    ;;
                BAD_BYTE\ *)
                    _bt=${_cline#BAD_BYTE }
                    [ -n "$_bt" ] || _bt="<empty>"
                    bad manifest "a zip member name ($_bt) contains a disallowed byte"
                    _cd_entry_bad=1
                    ;;
                BAD_KIND\ *)
                    _bt=${_cline#BAD_KIND }
                    bad manifest "zip entry kind mismatch: $_bt"
                    _cd_entry_bad=1
                    ;;
                BAD_DUP\ *)
                    _bt=${_cline#BAD_DUP }
                    bad manifest "the archive stores $_bt more than once; extraction would let the later member replace the checked one"
                    _cd_entry_bad=1
                    ;;
                BAD_EXTRA\ *)
                    _bt=${_cline#BAD_EXTRA }
                    bad manifest "a zip member uses a disallowed or malformed extra field: $_bt"
                    _cd_entry_bad=1
                    ;;
                BAD_DIR_DATA\ *)
                    _bt=${_cline#BAD_DIR_DATA }
                    bad manifest "a zip directory entry ($_bt) carries non-zero data"
                    _cd_entry_bad=1
                    ;;
                BAD_STORE_SIZE\ *)
                    _bt=${_cline#BAD_STORE_SIZE }
                    bad manifest "a stored zip member ($_bt) has mismatched compressed and uncompressed sizes"
                    _cd_entry_bad=1
                    ;;
                BAD_CD)
                    _cd_bad=1
                    ;;
                OK)
                    _cd_ok=1
                    ;;
                *)
                    _cd_bad=1
                    ;;
            esac
        done <<EOF
$_cd_out
EOF
    fi
    if [ "$_cd_bad" -ne 0 ]; then
        bad manifest "malformed zip central directory"
        return 1
    fi
    if [ "$_cd_ok" -ne 1 ]; then
        bad manifest "cannot scan zip central directory"
        return 1
    fi
    if [ "$_cd_entry_bad" -ne 0 ]; then
        return 1
    fi
    if ! LC_ALL=C sort "$tb_work/cd.names" > "$tb_work/cd.names.sorted" 2>/dev/null; then
        bad manifest "cannot sort zip central directory names"
        return 1
    fi
    if ! LC_ALL=C sort "$tb_work/names" > "$tb_work/names.sorted" 2>/dev/null; then
        bad manifest "cannot sort archive names"
        return 1
    fi
    if ! cmp -s "$tb_work/cd.names.sorted" "$tb_work/names.sorted"; then
        bad manifest "zip central directory names disagree with archive listing"
        return 1
    fi
    check_zip_lfh "$_cd_count" "$_cd_off" || return 1
    return 0
}

# The "os:mode" of the entry at $2 in the validated central-directory mode table at $1: `unx` with
# its mode string for a unix host OS, `dos` with `-` for a non-unix host, which stores no unix mode.
zip_member_mode() {
    [ -f "$1" ] || return 0
    LC_ALL=C TB_WANT_PATH="$2" awk -F '\t' '
        BEGIN { path = ENVIRON["TB_WANT_PATH"] }
        $3 == path { print $1 ":" $2; exit }
    ' "$1"
}

# The mode line of $1, in whichever form the archive kind stores it.
entry_mode() {
    case $tb_kind in
        zip) zip_member_mode "$tb_work/cd.os" "$1" ;;
        *) member_mode "$tb_work/long" "$1" ;;
    esac
}

# One "owner<TAB>group<TAB>name" line per entry. GNU tar writes owner/group as one field
# ("0/0", "root/wheel") and the name from field 6; the libarchive tar on macOS writes a hardlink
# placeholder, then owner and group as two fields ("0 owner group"), and the name from field 9.
owners_awk='
    {
        if ($2 ~ /^[^\/ ]+\/[^\/ ]+$/) { split($2, og, "/"); owner = og[1]; group = og[2]; from = 6 }
        else { owner = $3; group = $4; from = 9 }
        name = ""
        for (i = from; i <= NF; i++) name = (name == "" ? $i : name " " $i)
        if (name == "") name = $0
        print owner "\t" group "\t" name
    }
'

isa_awk='
    BEGIN {
        split("verr verw vmcall vmclear vmfunc vmlaunch vmload vmmcall vmptrld vmptrst vmread vmresume vmrun vmsave vmwrite vmxoff vmxon", t, " ")
        for (i in t) nonvex[t[i]] = 1
        # tzcnt (F3 0F BC) is intentionally omitted: it encodes rep bsf, which LLVM emits under
        # -march=x86-64 / BLOOD_CPU=generic for non-zero cttz; pre-BMI1 CPUs run bsf with the same
        # result on non-zero operands (matches apps/bdev/release/check.blood).
        # movbe and popcnt match pkg/binfmt/x86_isa_scan.blood baseline checks.
        split("mulx bzhi shlx shrx sarx rorx pext pdep andn lzcnt blsi blsr blsmsk bextr adcx adox movbe popcnt", t, " ")
        for (i in t) bmiset[t[i]] = 1
    }
    {
        if ($0 ~ /^[0-9a-f]+ <.*>:$/) next
        n = split($0, p, "\t")
        if (n < 2) next
        rest = p[n]
        while (rest ~ /^[0-9a-f][0-9a-f] /) rest = substr(rest, 4)
        sub(/^[ \t]+/, "", rest)
        mn = rest
        sub(/[ \t].*$/, "", mn)
        if (mn == "") next
        flagged = 0
        if (mn ~ /^v/ && !(mn in nonvex)) flagged = 1
        if (mn in bmiset) flagged = 1
        if (!flagged) next
        addr = p[1]
        sub(/:$/, "", addr)
        sub(/^[ \t]+/, "", addr)
        printf "%s\t%s\n", addr, mn
    }
'

glibc_awk='
    function cmp(a, b,   A, B, na, nb, i, x, y) {
        na = split(a, A, "."); nb = split(b, B, ".")
        for (i = 1; i <= 3; i++) {
            x = (i <= na) ? A[i] + 0 : 0
            y = (i <= nb) ? B[i] + 0 : 0
            if (x < y) return -1
            if (x > y) return 1
        }
        return 0
    }
    {
        for (i = 1; i <= NF; i++) {
            v = $i
            if (!match(v, /GLIBC_[0-9][0-9.]*/)) continue
            v = substr(v, RSTART + 6, RLENGTH - 6)
            sub(/\.+$/, "", v)
            if (v == "") continue
            if (!found || cmp(v, max) > 0) max = v
            found++
        }
    }
    END {
        if (!found) { print "none none"; exit }
        print max, (cmp(max, ceiling) > 0 ? "fail" : "pass")
    }
'

# The PE32+ header at fixed offsets: DOS magic, e_lfanew, PE signature, machine, optional magic.
pe_awk='
    { for (i = 1; i <= NF; i++) b[n++] = $i }
    END {
        if (n < 64) { print "short"; exit }
        if (b[0] != 77 || b[1] != 90) { print "nomz"; exit }
        at = b[60] + b[61] * 256 + b[62] * 65536 + b[63] * 16777216
        if (at + 26 > n) { print "short"; exit }
        if (b[at] != 80 || b[at + 1] != 69 || b[at + 2] != 0 || b[at + 3] != 0) { print "nosig"; exit }
        machine = b[at + 4] + b[at + 5] * 256
        magic = b[at + 24] + b[at + 25] * 256
        printf "machine=%d magic=0x%x\n", machine, magic
    }
'

check_manifest() {
    _names=$1
    _n=$(wc -l < "$_names" | tr -d ' ')
    if [ "$_n" -eq 0 ]; then
        bad manifest "the archive has no entries"
        return 1
    fi

    _junk=0
    if ! LC_ALL=C tr -d '\000' < "$_names" > "$tb_work/names.nonul" 2>/dev/null; then
        bad manifest "cannot scan archive names for NUL bytes"
        return 2
    fi
    if ! cmp -s "$tb_work/names.nonul" "$_names"; then
        bad manifest "archive member name contains NUL byte"
        _junk=1
    fi
    if ! LC_ALL=C awk "$norm_path_awk"'
        BEGIN {
            for (c = 32; c <= 126; c++) if (c != 92) okc[sprintf("%c", c)] = 1
        }
        function show(s,   i, c, out) {
            out = ""
            for (i = 1; i <= length(s); i++) {
                c = substr(s, i, 1)
                out = out ((c in okc) ? c : "?")
            }
            return out
        }
        {
            raw = $0
            bad_byte = 0
            if (length(raw) == 0) bad_byte = 1
            else {
                for (i = 1; i <= length(raw); i++) {
                    if (!(substr(raw, i, 1) in okc)) { bad_byte = 1; break }
                }
            }
            shown = (length(raw) == 0) ? "<empty>" : show(raw)
            if (bad_byte) {
                if (badnames < 10) print "BAD_BYTE " shown
                badnames++
            }
            nk = norm_path(raw)
            nkl = tolower(nk)
            if ((raw in seen_raw) || (nk in seen_norm) || (nkl in seen_fold)) {
                if (badnames < 10) print "BAD_DUP " shown
                badnames++
            } else {
                seen_raw[raw] = 1
                seen_norm[nk] = 1
                seen_fold[nkl] = 1
            }
        }
    ' "$_names" > "$tb_work/names.bad" 2>"$tb_work/names.err"; then
        bad manifest "cannot scan archive member names"
        return 2
    fi
    if [ -s "$tb_work/names.bad" ]; then
        while IFS= read -r _nb; do
            case $_nb in
                BAD_BYTE\ *)
                    _nbt=${_nb#BAD_BYTE }
                    [ -n "$_nbt" ] || _nbt="<empty>"
                    bad manifest "archive member name contains a disallowed byte: $_nbt"
                    ;;
                BAD_DUP\ *)
                    _nbt=${_nb#BAD_DUP }
                    bad manifest "the archive stores $_nbt more than once; extraction would let the later member replace the checked one"
                    ;;
                *)
                    bad manifest "archive member name is invalid"
                    ;;
            esac
        done < "$tb_work/names.bad"
        _junk=1
    fi
    for _pat in '(^|/)\._' '(^|/)\.DS_Store$' '(^|/)__MACOSX(/|$)' '^/' '(^|/)\.\.(/|$)' '^(\./)+/' '^(\./)*[A-Za-z]:' '(^|/)-'; do
        _mg_rc=0
        grep -E -e "$_pat" "$_names" > "$tb_work/junk" 2>/dev/null || _mg_rc=$?
        if [ "$_mg_rc" -gt 1 ]; then
            bad manifest "cannot scan archive member names"
            return 2
        fi
        if [ -s "$tb_work/junk" ]; then
            case $_pat in
                '(^|/)\._') _what=AppleDouble ;;
                '(^|/)\.DS_Store$') _what=.DS_Store ;;
                '(^|/)__MACOSX(/|$)') _what=__MACOSX ;;
                '^/') _what=absolute-path ;;
                '^(\./)+/') _what=dot-slash-slash ;;
                '^(\./)*[A-Za-z]:') _what=drive-letter ;;
                '(^|/)-') _what=leading-dash ;;
                *) _what=dot-dot ;;
            esac
            bad manifest "$_what entries: $(head -n 3 "$tb_work/junk" | tr '\n' ' ')"
            _junk=1
        fi
    done
    if [ "$_junk" -eq 1 ]; then
        more "rebuild with: COPYFILE_DISABLE=1 tar --owner=0 --group=0 --numeric-owner -czf <asset> <members>"
        # Do not unpack a name that could escape the temporary directory; the asset already failed.
        return 2
    fi

    tb_bin=$(member_path "$_names" "$tb_member")
    tb_notice=$(awk '
        { p = $0; sub(/\/$/, "", p); n = split(p, a, "/"); b = a[n] }
        b ~ /^NOTICE/ || b ~ /^LICENSE-UNICODE/ || b ~ /^UNICODE-LICENSE/ { print p; exit }
    ' "$_names")
    tb_license=$(member_path "$_names" LICENSE)
    tb_readme=$(member_path "$_names" README.md)
    tb_third_party=$(member_path "$_names" THIRD-PARTY-NOTICES.md)

    if [ -z "$tb_bin" ]; then
        bad manifest "no executable named $tb_member in the archive"
    else
        _clean=$(awk -v p="$tb_bin" "$norm_path_awk"' BEGIN { printf "%s", norm_path(p) }')
        _expected=$tb_member
        if [ "$tb_kind:$tb_name" = zip:blood ]; then _expected=bin/$tb_member; fi
        case $_clean in
            "$_expected")
                _mode=$(entry_mode "$tb_bin")
                case $tb_kind in
                    zip)
                        case $_mode in
                            unx:*x*) ok manifest "$tb_member is executable" ;;
                            unx:*) bad manifest "$tb_member is not executable (${_mode#unx:})" ;;
                            dos:*) ok manifest "$tb_member stores no unix mode, as a zip from Windows does" ;;
                            "") bad manifest "cannot read the mode of $tb_bin from zip listing" ;;
                            *:*x*) ok manifest "$tb_member is executable" ;;
                            *) bad manifest "$tb_member is not executable ($_mode)" ;;
                        esac
                        ;;
                    *)
                        case $_mode in
                            *x*) ok manifest "$tb_member is executable" ;;
                            "") bad manifest "cannot read the mode of $tb_bin from tar -tv" ;;
                            *) bad manifest "$tb_member is not executable ($_mode)" ;;
                        esac
                        ;;
                esac
                ;;
            *) bad manifest "$tb_member sits at $_clean; the installer expects $_expected" ;;
        esac
    fi

    [ -n "$tb_license" ] || bad manifest "no LICENSE"
    [ -n "$tb_readme" ] || bad manifest "no README.md"
    [ -n "$tb_third_party" ] || bad manifest "no THIRD-PARTY-NOTICES.md"
    [ -n "$tb_notice" ] || bad manifest "no Unicode notice (NOTICE*, LICENSE-UNICODE*, or UNICODE-LICENSE*)"
    if [ -n "$tb_bin" ] && [ -n "$tb_license" ] && [ -n "$tb_readme" ] && [ -n "$tb_third_party" ] && [ -n "$tb_notice" ]; then
        ok manifest "$tb_license, $tb_readme, $tb_third_party, $tb_notice"
    fi
    return 0
}

check_owner() {
    awk "$owners_awk" "$1" > "$tb_work/owners" 2>/dev/null
    _total=$(wc -l < "$tb_work/owners" | tr -d ' ')
    : > "$tb_work/owners.bad"
    while IFS="$tab" read -r _owner _group _name; do
        _why=
        case $_owner in 0 | root) ;; *) _why=owner ;; esac
        case $_group in 0 | root | wheel) ;; *) _why="${_why}${_why:++}group" ;; esac
        if [ -n "$_why" ]; then
            printf '%-14s %s\n' "$_owner/$_group" "$_name" >> "$tb_work/owners.bad"
        fi
    done < "$tb_work/owners"

    if [ ! -s "$tb_work/owners.bad" ]; then
        ok owner "$_total/$_total entries are 0/0"
        return 0
    fi
    _nb=$(wc -l < "$tb_work/owners.bad" | tr -d ' ')
    bad owner "$_nb/$_total entries are not 0/0"
    head -n 5 "$tb_work/owners.bad" | while IFS= read -r _line; do more "$_line"; done
    more "rebuild with: tar --owner=0 --group=0 --numeric-owner -czf <asset> <members>"
}

# One "ok|bad<TAB>mode<TAB>name" line per std-store/ entry, with the name read as owners_awk does.
# A std-store/ below the root counts too, so check_store reports where it sits instead of none.
store_awk='
    {
        from = ($2 ~ /^[^\/ ]+\/[^\/ ]+$/) ? 6 : 9
        name = ""
        for (i = from; i <= NF; i++) name = (name == "" ? $i : name " " $i)
        sub(/^\.\//, "", name)
        sub(/\/$/, "", name)
        if (name != "std-store" && name !~ /^std-store\// && name !~ /\/std-store$/ && name !~ /\/std-store\//) next
        m = $1
        good = (m ~ /^drwxr-xr-x/ || m ~ /^-rw-r--r--/ || m ~ /^-rwxr-xr-x/)
        print (good ? "ok" : "bad") "\t" m "\t" name
    }
'

# The compiler's std-store/ seals its files read-only; the release ships it user-writable so an
# unpacked release is removed (or unpacked over) without a `chmod -R u+w` first.
check_store() {
    awk "$store_awk" "$1" > "$tb_work/store" 2>/dev/null
    _total=$(wc -l < "$tb_work/store" | tr -d ' ')
    if [ "$_total" -eq 0 ]; then
        ok store "no std-store/ in the archive; nothing to check"
        return 0
    fi
    grep '^bad' "$tb_work/store" > "$tb_work/store.bad" || :
    if [ -s "$tb_work/store.bad" ]; then
        _nb=$(wc -l < "$tb_work/store.bad" | tr -d ' ')
        bad store "$_nb/$_total std-store entries are not 0755 directories or 0644/0755 files"
        head -n 5 "$tb_work/store.bad" | while IFS="$tab" read -r _ _mode _name; do more "$_mode $_name"; done
        more "rebuild after: chmod -R u+rwX,go+rX,go-w std-store"
        return 0
    fi
    _store=$(member_path "$tb_work/names" std-store)
    case $_store in
        std-store | ./std-store) ;;
        *)
            bad store "std-store sits at ${_store:-nowhere}; the compiler expects it at the archive root"
            return 0
            ;;
    esac
    # Collect every raw archive member whose normalized path lies under std-store so mixed
    # ./ prefixes (e.g. std-store/ alongside ./std-store/x.so) are all extracted on GNU tar.
    if ! LC_ALL=C awk "$norm_path_awk"'
        {
            c = norm_path($0)
            if (c == "std-store" || c ~ /^std-store\//) print $0
        }
    ' "$tb_work/names" > "$tb_work/store.list" 2>"$tb_work/store.err"; then
        bad store "cannot list std-store members: $(head -n 1 "$tb_work/store.err")"
        return 0
    fi
    mkdir -p "$tb_work/store-x"
    if ! tar_extract_list "$tb_work/store-x" "$tb_work/store.list" "$tb_work/store.err" --no-recursion; then
        bad store "cannot unpack $_store: $(head -n 1 "$tb_work/store.err")"
        return 0
    fi
    # Stage any bundled std-store shared libraries before removing the unpacked store so
    # check_store_shared_libs can gate them once tb_target is resolved without re-extracting.
    : > "$tb_work/store-so.list"
    if ! LC_ALL=C find "$tb_work/store-x/std-store" -type f \( -name '*.so' -o -name '*.so.[0-9]*' \) > "$tb_work/store-so.unsorted" 2>"$tb_work/store.err"; then
        bad store "cannot scan unpacked std-store for shared libraries: $(head -n 1 "$tb_work/store.err")"
        return 0
    fi
    if ! LC_ALL=C sort "$tb_work/store-so.unsorted" > "$tb_work/store-so.raw" 2>"$tb_work/store.err"; then
        bad store "cannot sort std-store shared libraries: $(head -n 1 "$tb_work/store.err")"
        return 0
    fi
    while IFS= read -r _so_src; do
        [ -n "$_so_src" ] || continue
        _so_rel=${_so_src#"$tb_work/store-x/"}
        _so_dst=$tb_work/store-so/$_so_rel
        if ! mkdir -p "${_so_dst%/*}" || ! cp "$_so_src" "$_so_dst"; then
            bad store "cannot stage $_so_rel for ELF inspection"
            return 0
        fi
        printf '%s\n' "$_so_rel" >> "$tb_work/store-so.list"
    done < "$tb_work/store-so.raw"
    rm -rf "$tb_work/store-x/std-store" 2>/dev/null
    if [ -e "$tb_work/store-x/std-store" ]; then
        bad store "an unpacked std-store/ survives a plain rm -rf"
        return 0
    fi
    ok store "$_total/$_total std-store entries are user-writable; plain rm -rf removes it"
}

# The qemu binary for prefix $1: Debian and Ubuntu ship the static ones as `qemu-x86_64-static`,
# so looking only for the bare name would silently skip the CPU check on the usual CI host.
qemu_cmd() {
    if command -v "$1" >/dev/null 2>&1; then
        printf '%s\n' "$1"
    elif command -v "$1-static" >/dev/null 2>&1; then
        printf '%s\n' "$1-static"
    else
        return 1
    fi
}

# The ELF reader this host has: GNU `readelf`, Homebrew's `greadelf`, or LLVM's `llvm-readelf`
# (on macOS usually the Homebrew keg). Checking a Linux asset from a Mac needs the fallbacks, and a
# box with none of them still fails closed below.
readelf_cmd() {
    for _c in readelf greadelf llvm-readelf /opt/homebrew/opt/llvm/bin/llvm-readelf; do
        if command -v "$_c" >/dev/null 2>&1; then
            printf '%s\n' "$_c"
            return 0
        fi
    done
    return 1
}

# The offending AVX/VEX/BMI/MOVBE/POPCNT instructions of $tb_bin_path, one "address<TAB>mnemonic" per line.
# Returns non-zero when disassembly or scanning fails.
isa_scan() {
    if ! objdump -d "$tb_bin_path" > "$tb_work/dis" 2>"$tb_work/objdump.err"; then
        rm -f "$tb_work/dis"
        return 1
    fi
    awk "$isa_awk" "$tb_work/dis" > "$1" 2>>"$tb_work/objdump.err"
    _isa_rc=$?
    rm -f "$tb_work/dis"
    return "$_isa_rc"
}

check_baseline_isa() { # subject, hint
    if ! isa_scan "$tb_work/isa.bad"; then
        bad isa "objdump cannot disassemble it: $(head -n 1 "$tb_work/objdump.err")"
        return
    fi
    _vex=$(wc -l < "$tb_work/isa.bad" | tr -d ' ')
    if [ "$_vex" -eq 0 ]; then
        ok isa "zero AVX/VEX/BMI/MOVBE/POPCNT instructions"
    else
        bad isa "$_vex AVX/VEX/BMI/MOVBE/POPCNT instruction(s) in $1"
        head -n 5 "$tb_work/isa.bad" | while IFS="$tab" read -r _addr _mn; do
            more "$_mn at 0x$_addr"
        done
        more "$2"
    fi
}

check_elf() {
    _role=${1:-exe}
    if ! _re=$(readelf_cmd); then
        bad elf "readelf, greadelf and llvm-readelf are all missing, so this asset's ABI cannot be checked"
        return
    fi
    if ! "$_re" -h "$tb_bin_path" > "$tb_work/eh" 2>"$tb_work/eh.err"; then
        bad elf "$_re cannot read it: $(head -n 1 "$tb_work/eh.err")"
        return
    fi
    _machine=$(awk -F: '/^[[:space:]]*Machine:/ { sub(/^[[:space:]]+/, "", $2); print $2; exit }' "$tb_work/eh")

    case $tb_target in
        linux-x86_64 | linux-x86_64-baseline)
            case $_machine in
                *X86-64*) ok arch "ELF X86-64" ;;
                *) bad arch "readelf says Machine: $_machine, not X86-64" ;;
            esac
            ;;
        linux-arm64)
            _f=$(file -b "$tb_bin_path" 2>/dev/null)
            case $_f in
                *"ARM aarch64"*) ok arch "file reports ARM aarch64" ;;
                *) bad arch "file does not report ARM aarch64: $_f" ;;
            esac
            ;;
    esac

    _interp=
    if ! "$_re" -l "$tb_bin_path" > "$tb_work/el" 2>"$tb_work/el.err"; then
        _l_err=$(head -n 1 "$tb_work/el.err")
        bad interp "$_re -l failed on it: ${_l_err:-no diagnostic}"
    else
        _interp=$(awk '
            /Requesting program interpreter/ {
                line = $0
                sub(/^.*interpreter: /, "", line)
                sub(/\]$/, "", line)
                print line
                exit
            }
        ' "$tb_work/el")
        case $tb_target in
            linux-x86_64 | linux-x86_64-baseline) _loader=ld-linux-x86-64.so.2 ;;
            linux-arm64) _loader=ld-linux-aarch64.so.1 ;;
        esac
        case $_interp in
            "") if [ "$_role" = so ]; then ok interp "shared library (no PT_INTERP)"; else ok interp "statically linked"; fi ;;
            */"$_loader") ok interp "$_interp" ;;
            *) bad interp "a $tb_target asset asks for $_interp, not $_loader" ;;
        esac
    fi

    _relr_problem=
    if ! "$_re" -d "$tb_bin_path" > "$tb_work/ed" 2>/dev/null; then
        _relr_problem="$_re -d failed on it"
    elif grep -q '(RELR)' "$tb_work/ed"; then
        _relr_problem="DT_RELR present: a pre-2.36 loader cannot start it"
    fi
    _v_error=
    _glibc_result=
    _glibc_detail=
    if ! "$_re" -V "$tb_bin_path" > "$tb_work/ev" 2>"$tb_work/ev.err"; then
        _v_error=$(head -n 1 "$tb_work/ev.err")
        _v_error=${_v_error:-no diagnostic}
    else
        if grep -q 'GLIBC_ABI_DT_RELR' "$tb_work/ev" "$tb_work/ed" 2>/dev/null; then
            _relr_problem="GLIBC_ABI_DT_RELR version need present: a pre-2.36 loader cannot start it"
        fi
        _glibc=$(awk -v ceiling="$max_glibc" "$glibc_awk" "$tb_work/ev")
        _max=${_glibc%% *}
        _verdict=${_glibc##* }
        case $_verdict in
            pass) _glibc_result=ok; _glibc_detail="max GLIBC $_max <= $max_glibc" ;;
            fail) _glibc_result=bad; _glibc_detail="max GLIBC $_max > $max_glibc; link against an older glibc or ship a static binary" ;;
            none)
                # Unlike bdev release-check, this shell gate has no separate DT_NEEDED allowlist, so
                # fail closed on any DT_NEEDED entry other than non-glibc libgcc_s.so.1 (covering
                # libm.so.6, libmvec.so.1, path-qualified libc.so.6, and any other glibc DSO).
                if grep -F 'Shared library: [' "$tb_work/ed" 2>/dev/null | grep -qvE '^[^[]*Shared library: \[libgcc_s\.so\.1][[:space:]]*$' || [ -n "$_interp" ]; then
                    _glibc_result=bad; _glibc_detail="$_re -V listed no GLIBC symbol versions for a dynamically linked ELF"
                else
                    _glibc_result=ok; _glibc_detail="no GLIBC symbol versions (nothing links the C library)"
                fi
                ;;
            *) _glibc_result=bad; _glibc_detail="unexpected readelf -V parse result '$_glibc'" ;;
        esac
    fi
    if [ -n "$_relr_problem" ]; then
        bad relr "$_relr_problem"
        more "link with -Wl,-z,nopack-relative-relocs (gcc) or -z nopack-relative-relocs (ld/lld)"
    else
        ok relr "no DT_RELR or GLIBC_ABI_DT_RELR"
    fi
    if [ -n "$_v_error" ]; then
        bad glibc "$_re -V failed on it: $_v_error"
    else
        case $_glibc_result in
            ok) ok glibc "$_glibc_detail" ;;
            bad) bad glibc "$_glibc_detail" ;;
        esac
    fi

    case $tb_target in
        linux-x86_64)
            # ld.lld -shared omits the executable-only x86-64-v3 .note.gnu.property note.
            if [ "$_role" = so ]; then
                if ! "$_re" -n "$tb_bin_path" > "$tb_work/en" 2>"$tb_work/en.err"; then
                    _n_err=$(head -n 1 "$tb_work/en.err")
                    bad isa "$_re -n failed on it: ${_n_err:-no diagnostic}"
                fi
            else
                "$_re" -n "$tb_bin_path" > "$tb_work/en" 2>/dev/null || :
                if grep -q 'x86-64-v3' "$tb_work/en"; then
                    ok isa "declares x86-64-v3"
                else
                    bad isa "$_re -n does not declare x86-64-v3"
                    more "link with -Wl,-z,x86-64-v3 (gcc) or -z x86-64-v3 (ld/lld) so the note matches the code"
                    if grep -q 'x86-64-baseline' "$tb_work/en" && isa_scan "$tb_work/isa.bad"; then
                        _vex=$(wc -l < "$tb_work/isa.bad" | tr -d ' ')
                        if [ "$_vex" -gt 0 ]; then
                            more "worse: it declares x86-64-baseline and carries $_vex VEX/BMI instruction(s), so it lies about the CPUs it needs"
                        fi
                    fi
                fi
            fi
            ;;
        linux-x86_64-baseline)
            check_baseline_isa "a -baseline asset" \
                "build with -march=x86-64 (no -mavx, no -mbmi2) or ship the linux-x86_64 (v3) asset"
            if ! "$_re" -n "$tb_bin_path" > "$tb_work/en" 2>"$tb_work/en.err"; then
                _n_err=$(head -n 1 "$tb_work/en.err")
                bad isa "$_re -n failed on it: ${_n_err:-no diagnostic}"
            elif grep -q 'x86-64-v3' "$tb_work/en"; then
                bad isa "declares x86-64-v3: that note promises CPUs a -baseline asset must not need"
            fi
            if [ "$_role" = exe ]; then
                if _qemu=$(qemu_cmd qemu-x86_64); then
                    for _cpu in Nehalem qemu64; do
                        if "$_qemu" -cpu "$_cpu" "$tb_bin_path" --version > "$tb_work/qemu" 2>&1; then
                            ok cpu "boots under $_qemu -cpu $_cpu"
                        else
                            bad cpu "$_qemu -cpu $_cpu exited $?"
                            head -n 2 "$tb_work/qemu" | while IFS= read -r _line; do more "$_line"; done
                        fi
                    done
                else
                    skip cpu "qemu-x86_64 is not installed; the Nehalem/qemu64 boots were not re-run"
                fi
            fi
            ;;
        linux-arm64)
            if [ "$_role" = exe ]; then
                if _qemu=$(qemu_cmd qemu-aarch64); then
                    if "$_qemu" -L "$aarch64_sysroot" "$tb_bin_path" --version > "$tb_work/qemu" 2>&1; then
                        ok cpu "runs under $_qemu -L $aarch64_sysroot"
                    else
                        bad cpu "$_qemu -L $aarch64_sysroot exited $?"
                        head -n 2 "$tb_work/qemu" | while IFS= read -r _line; do more "$_line"; done
                    fi
                else
                    skip cpu "qemu-aarch64 is not installed; the cross run was not re-done"
                fi
            fi
            ;;
    esac
}

check_macho() {
    _f=$(file -b "$tb_bin_path" 2>/dev/null)
    case $_f in
        *Mach-O*) ;;
        *) bad arch "a macos asset that is not Mach-O: $_f" ;;
    esac
    if [ "$(uname -s)" != Darwin ]; then
        skip macho "otool is a macOS tool; this machine cannot inspect Mach-O dependencies"
        return
    fi
    if ! command -v otool >/dev/null 2>&1; then
        skip macho "otool is not installed (Xcode command line tools)"
        return
    fi
    if ! otool -L "$tb_bin_path" > "$tb_work/otool" 2>"$tb_work/otool.err"; then
        bad macho "otool cannot read it: $(head -n 1 "$tb_work/otool.err")"
        return
    fi
    _deps=$(awk 'NR > 1 { line = $0; sub(/^[ \t]+/, "", line); split(line, f, " "); if (f[1] != "/usr/lib/libSystem.B.dylib") print f[1] }' "$tb_work/otool")
    if [ -n "$_deps" ]; then
        bad macho "links libraries outside /usr/lib/libSystem.B.dylib"
        printf '%s\n' "$_deps" | head -n 5 | while IFS= read -r _dep; do more "$_dep"; done
        more "rebuild with no Homebrew -L/-l, no /opt/homebrew rpath, and a plain SDK sysroot"
    else
        ok macho "links only /usr/lib/libSystem.B.dylib"
    fi
}

# The DLL names $1 imports, one per line, through whichever PE reader supports $tb_target.
# Returns 0 on success, 1 when no supporting PE reader is installed, and 2 when the reader fails
# (leaving the tool name in $tb_work/pe.tool and stderr in $tb_work/pe.err).
pe_imports() {
    if command -v llvm-readobj >/dev/null 2>&1; then
        printf '%s\n' llvm-readobj > "$tb_work/pe.tool"
        llvm-readobj --coff-imports "$1" > "$tb_work/pe" 2>"$tb_work/pe.err" || return 2
        awk -F': *' '/Name: .*[Dd][Ll][Ll]/ { print $2 }' "$tb_work/pe" 2>>"$tb_work/pe.err" || return 2
    elif command -v llvm-objdump >/dev/null 2>&1; then
        printf '%s\n' llvm-objdump > "$tb_work/pe.tool"
        llvm-objdump -p "$1" > "$tb_work/pe" 2>"$tb_work/pe.err" || return 2
        awk '/DLL Name:/ { sub(/^.*DLL Name: */, ""); print }' "$tb_work/pe" 2>>"$tb_work/pe.err" || return 2
    elif [ "$tb_target" = windows-arm64 ] && command -v aarch64-linux-gnu-objdump >/dev/null 2>&1; then
        printf '%s\n' aarch64-linux-gnu-objdump > "$tb_work/pe.tool"
        aarch64-linux-gnu-objdump -p "$1" > "$tb_work/pe" 2>"$tb_work/pe.err" || return 2
        awk '/DLL Name:/ { sub(/^.*DLL Name: */, ""); print }' "$tb_work/pe" 2>>"$tb_work/pe.err" || return 2
    elif command -v objdump >/dev/null 2>&1 && { [ "$tb_target" != windows-arm64 ] || objdump -i 2>/dev/null | grep -q 'pei-aarch64'; }; then
        printf '%s\n' objdump > "$tb_work/pe.tool"
        objdump -p "$1" > "$tb_work/pe" 2>"$tb_work/pe.err" || return 2
        awk '/DLL Name:/ { sub(/^.*DLL Name: */, ""); print }' "$tb_work/pe" 2>>"$tb_work/pe.err" || return 2
    else
        return 1
    fi
}

check_pe() {
    case $tb_target in
        windows-arm64)
            _want_machine=43620
            _want_hex=0xAA64
            _want_arch=ARM64
            ;;
        *)
            _want_machine=34404
            _want_hex=0x8664
            _want_arch=x86-64
            ;;
    esac
    _f=$(file -b "$tb_bin_path" 2>/dev/null)
    case $tb_target:$_f in
        windows-x86_64:*PE32+*x86-64* | windows-x86_64:*PE32+*x86_64*)
            ok arch "file reports PE32+ x86-64"
            ;;
        windows-arm64:*PE32+*Aarch64* | windows-arm64:*PE32+*AArch64* | windows-arm64:*PE32+*aarch64* | windows-arm64:*PE32+*ARM64*)
            ok arch "file reports PE32+ ARM64"
            ;;
        *) bad arch "a $tb_target asset that is not PE32+ $_want_arch: $_f" ;;
    esac

    _pe_hdr_ok=0
    _hdr=$(od -An -v -tu1 -N 4096 "$tb_bin_path" 2>/dev/null | awk "$pe_awk")
    case $_hdr in
        "machine=$_want_machine magic=0x20b")
            ok pe "MZ, PE\\0\\0, PE32+, machine $_want_hex"
            _pe_hdr_ok=1
            ;;
        short) bad pe "too small to hold a PE32+ header" ;;
        nomz) bad pe "no MZ DOS signature" ;;
        nosig) bad pe "no PE\\0\\0 signature at e_lfanew" ;;
        machine=*)
            _m=${_hdr#machine=}
            _m=${_m%% *}
            _g=${_hdr##*magic=}
            if [ "$_m" != "$_want_machine" ]; then
                bad pe "COFF machine $_m, not $_want_hex ($_want_arch); a 32-bit or other-arch build cannot ship here"
            fi
            if [ "$_g" != 0x20b ]; then
                bad pe "optional-header magic $_g, not 0x20b (PE32+)"
            fi
            ;;
        *) bad pe "cannot read the PE header ($_hdr)" ;;
    esac

    if [ "$_pe_hdr_ok" = 1 ] && [ "$tb_target" = windows-x86_64 ] && [ "$tb_name" = blood ]; then
        if ! command -v objdump >/dev/null 2>&1 || ! objdump -i 2>/dev/null | grep -q 'pei-x86-64'; then
            skip isa "no pei-x86-64 objdump; the Windows compiler ISA scan was not run"
        else
            check_baseline_isa "a Windows compiler asset ($tb_member)" \
                "build with BLOOD_CPU=x86-64 (no -mavx, no -mbmi2)"
        fi
    fi

    _pe_rc=0
    _dlls=$(pe_imports "$tb_bin_path") || _pe_rc=$?
    if [ "$_pe_rc" -eq 1 ]; then
        if [ "$tb_target" = windows-arm64 ]; then
            skip dll "no llvm-readobj, llvm-objdump, aarch64-linux-gnu-objdump or pei-aarch64 objdump; the PE import table was not read"
        else
            skip dll "no llvm-readobj, llvm-objdump or objdump; the PE import table was not read"
        fi
        return
    elif [ "$_pe_rc" -ne 0 ]; then
        _pe_tool=$(cat "$tb_work/pe.tool" 2>/dev/null || printf 'PE reader')
        bad dll "$_pe_tool cannot read it: $(head -n 1 "$tb_work/pe.err")"
        return
    fi
    _bad=
    _unlisted=
    _count=0
    while IFS= read -r _dll; do
        [ -n "$_dll" ] || continue
        _count=$((_count + 1))
        _low=$(printf '%s' "$_dll" | tr 'A-Z' 'a-z')
        case $_low in
            libgcc* | libstdc* | libwinpthread* | libssp* | msys* | mingwm* | zlib1* | libc++* | cygwin*)
                _bad="$_bad $_dll"
                ;;
            kernel32.dll | ntdll.dll | advapi32.dll | bcrypt.dll | ws2_32.dll | userenv.dll | shell32.dll | kernelbase.dll | sechost.dll | ucrtbase.dll | vcruntime140*.dll | api-ms-win-crt-*.dll | api-ms-win-core-*.dll)
                ;;
            *) _unlisted="$_unlisted $_dll" ;;
        esac
    done <<EOF
$_dlls
EOF
    if [ -n "$_bad" ]; then
        bad dll "imports a non-Windows runtime DLL:$_bad"
        more "link with -nostdlib (no libgcc, no libwinpthread, no MSYS, no zlib, no libc++) so the .exe needs only the Windows SDK or the MSVC runtime"
    else
        ok dll "zero MinGW/MSYS/POSIX DLL imports ($_count system DLL(s))"
        [ -z "$_unlisted" ] || more "not in the documented allowlist:$_unlisted"
    fi
}

# No private reference: a repository under the org that is not public, a developer home directory,
# a tailnet name. Matching is case-insensitive (LC_ALL=C exported above), so mixed-case org URLs
# and /Users/Alice cannot slip through. Home prefixes require a leading non-path-ident boundary
# (start of line or outside [A-Za-z0-9_-], excluding `.` so `./` and `../` fail closed) plus an
# optional attached flag (`-...`, including bare `-`) or `file://` authority — or a directly
# preceding `-` (catching `${HOME:-/home/...}` and `${HOME-/home/...}` while keeping interior
# hyphens like `pkg/foo-1.0_bar/home/mod.blood` allowed) — and canonical prefixed OS home roots
# (`/var/home/`, `/usr/home/`, `/export/home/`, `/System/Volumes/Data/Users/`,
# `/mnt/<drive>/Users/`, `/cygdrive/<drive>/Users/`, `/<drive>/Users/`), followed by `[a-z0-9_]` —
# mirroring `path_hit` in apps/bdev/release_check.blood. Only the public repositories are named;
# every other org repository fails closed, so this file never has to list a private one.
org='anomaly''co'
home_pfx='(-[A-Za-z0-9_-]*|file://[^/[:space:]"'\''<>]*)?'
home_lead="((^|[^A-Za-z0-9_-])${home_pfx}|-)"
users_seg="(/System/Volumes/Data|/mnt/[a-z]|/cygdrive/[a-z]|/[a-z])?/Us""ers/[a-z0-9_]"
home_seg="(/var|/usr|/export)?/ho""me/[a-z0-9_]"
leak_re="$org/[a-z0-9]|${home_lead}(${users_seg}|${home_seg})|[a-z0-9-]+\.ts\.net"
# The public org repositories: the compiler, the Homebrew tap (which brew also spells org/tap),
# opencode and opentui (cited in THIRD-PARTY-NOTICES.md).
# A match must end at a non-name byte, so a longer name that merely starts with one still fails.
public_repo_re="$org/(blood|homebrew-tap|tap|opencode|opentui)(\.git)?([^A-Za-z0-9_.-]|\$)"
# The one allowed home prefix, assembled from pieces like the pattern above: replace Linuxbrew's
# own root with a single space (escaped dot, trailing slash; mirrored by RELEASE_BREW_ROOT in
# apps/bdev/release_check.blood) before the scan so surrounding fragments cannot join into or hide
# behind a path-ident boundary. /home/linuxbrewx (a near miss) and every other /home/<user> path is
# left alone and still fails closed.
brew_root="/ho""me/linuxbrew/\\.linuxbrew/"

# Replaces the public org repositories with an inert two-segment path-ident placeholder, keeping
# the byte that ended each one so `.../blood/home/...` (and prefixed `-I<org>/blood/home/...`)
# keeps the same `/` boundary and trailing ident byte as release_check.blood while
# `.../blood//home/...` and `.../blood /home/...` still hit the boundary.
public_repos_blank() {
    sed -E "s#$public_repo_re#PUBLIC/REPO\\3#g"
}

# Prefix each line of "$2" (or stdin when omitted) with "$1:" without interpolating into sed or awk -v.
prefix_lines() {
    _pl_label=$1
    if [ $# -ge 2 ]; then
        LC_ALL=C TB_PREFIX="$_pl_label" awk 'BEGIN { p = ENVIRON["TB_PREFIX"] } { print p ":" $0 }' < "$2"
    else
        LC_ALL=C TB_PREFIX="$_pl_label" awk 'BEGIN { p = ENVIRON["TB_PREFIX"] } { print p ":" $0 }'
    fi
}

# Scans input file $1 for private references after blanking the allowlisted Linuxbrew root and
# public org repositories, appending "$2:<line>:<match>" hits to $tb_work/leaks. Fails closed via
# `bad leak` and returns 1 if any scanner step fails (grep exit > 1, or sed/awk non-zero).
leak_scan() {
    _ls_in=$1
    _ls_label=$2
    if ! sed "s|$brew_root| |g" > "$tb_work/leak.nobrew" 2>"$tb_work/leak.err" < "$_ls_in"; then
        _ls_err=$(head -n 1 "$tb_work/leak.err")
        bad leak "cannot scan $_ls_label: ${_ls_err:-no diagnostic}"
        return 1
    fi
    if ! public_repos_blank > "$tb_work/leak.blank" 2>"$tb_work/leak.err" < "$tb_work/leak.nobrew"; then
        _ls_err=$(head -n 1 "$tb_work/leak.err")
        bad leak "cannot scan $_ls_label: ${_ls_err:-no diagnostic}"
        return 1
    fi
    _ls_rc=0
    grep -aiEn "$leak_re" "$tb_work/leak.blank" > "$tb_work/leak.hits" 2>"$tb_work/leak.err" || _ls_rc=$?
    if [ "$_ls_rc" -gt 1 ]; then
        _ls_err=$(head -n 1 "$tb_work/leak.err")
        bad leak "grep cannot scan $_ls_label: ${_ls_err:-no diagnostic}"
        return 1
    fi
    if [ -s "$tb_work/leak.hits" ]; then
        if ! prefix_lines "$_ls_label" "$tb_work/leak.hits" >> "$tb_work/leaks" 2>"$tb_work/leak.err"; then
            _ls_err=$(head -n 1 "$tb_work/leak.err")
            bad leak "cannot record leak hits for $_ls_label: ${_ls_err:-no diagnostic}"
            return 1
        fi
    fi
    return 0
}

# Unreleased tooling a public doc may never name: a URL into an org repository that is not public.
# The compiler is public, so its build/load/check/test verbs and its repository URL are allowed.
# Every fragment is assembled from pieces so this file carries no literal match for its own rule.
# `bbench` has not shipped, so no other tool's docs may point at it.
tool_re="$org/[a-z0-9]"
bench_re="bbe""nch([^a-z]|$)"

# The text docs an archive carries: *.md, *.txt, README* and CHANGELOG* at any depth, plus the
# shipped share/ text assets (*.sig, *.json, *.blood and the two skill .version pins). A release
# archive's README is generated from the tool's own manifest, but a doc the build copies in still
# has to pass the sweep, so the rule reads whatever the archive holds. Directory entries are skipped.
doc_members() {
    awk "$norm_path_awk"'
        $0 ~ /\/$/ { next }
        {
            p = $0
            c = norm_path(p)
            n = split(c, a, "/")
            b = a[n]
            if (b ~ /\.(md|txt)$/ || b ~ /^README/ || b ~ /^CHANGELOG/) { print p; next }
            if (c ~ /^share\/.*\.(sig|json|blood)$/ || c == "share/skill/.version" || c == "share/blood/skill/.version") print p
        }
    ' "$1"
}

# No unreleased tooling in a doc: a reader of a published asset learns how to install the released
# command, never how this checkout builds it. Runs on the unpacked tree, so it covers the .zip assets
# and every doc the archive carries.
check_docs_leak() {
    _dir=$1
    _re=$tool_re
    case $tb_name in bbench) ;; *) _re="$_re|$bench_re" ;; esac
    : > "$tb_work/doc.leaks"
    _scanned=0
    if ! find "$_dir" -type f > "$tb_work/doc.files" 2>"$tb_work/doc.find.err"; then
        _find_err=$(head -n 1 "$tb_work/doc.find.err")
        bad leak "find cannot list docs: ${_find_err:-no diagnostic}"
        return
    fi
    while IFS= read -r _p; do
        _rel=${_p#"$_dir"/}
        case ${_rel##*/} in
            *.md | *.txt | README* | CHANGELOG*) ;;
            *)
                case $_rel in
                    share/*.sig | share/*.json | share/*.blood | share/skill/.version | share/blood/skill/.version) ;;
                    *) continue ;;
                esac
                ;;
        esac
        _scanned=$((_scanned + 1))
        if ! public_repos_blank > "$tb_work/doc.blank" 2>"$tb_work/doc.err" < "$_p"; then
            _doc_err=$(head -n 1 "$tb_work/doc.err")
            bad leak "cannot read ${_p#"$_dir"/}: ${_doc_err:-no diagnostic}"
            return
        fi
        _grep_rc=0
        grep -aiEn "$_re" "$tb_work/doc.blank" > "$tb_work/doc.hits" 2>"$tb_work/doc.err" || _grep_rc=$?
        if [ "$_grep_rc" -gt 1 ]; then
            _doc_err=$(head -n 1 "$tb_work/doc.err")
            bad leak "grep cannot scan ${_p#"$_dir"/}: ${_doc_err:-no diagnostic}"
            return
        fi
        if [ -s "$tb_work/doc.hits" ]; then
            if ! prefix_lines "$_rel" "$tb_work/doc.hits" >> "$tb_work/doc.leaks" 2>"$tb_work/doc.err"; then
                _doc_err=$(head -n 1 "$tb_work/doc.err")
                bad leak "cannot record leak hits for ${_p#"$_dir"/}: ${_doc_err:-no diagnostic}"
                return
            fi
        fi
    done < "$tb_work/doc.files"
    if [ -s "$tb_work/doc.leaks" ]; then
        bad leak "$(wc -l < "$tb_work/doc.leaks" | tr -d ' ') unreleased-tooling reference(s) in the archive's docs"
        head -n 5 "$tb_work/doc.leaks" | while IFS= read -r _line; do more "$_line"; done
        more "a public doc shows how to install the released tool, never how this checkout builds it"
    else
        ok leak "docs name no unreleased tooling ($_scanned scanned)"
    fi
}

# Compiler archives (blood-X.Y.Z-...) pin the release version in README.md / SKILL.md
# `ver=X.Y.Z` lines and in the shipped share/.../.version files. Archives with no pins emit nothing,
# so existing fixtures and the pure bdev gate stay byte-identical.
check_version_stamp() {
    [ "$tb_name" = blood ] || return 0
    _expected=$(printf '%s\n' "$tb_stem" | awk '
        {
            s = $0
            if (s !~ /^blood-[0-9]+\.[0-9]+\.[0-9]+(-|$)/) exit 1
            v = s
            sub(/^blood-/, "", v)
            sub(/-.*$/, "", v)
            print v
        }
    ') || return 0
    [ -n "$_expected" ] || return 0

    _vdir=$tb_work/ver
    mkdir -p "$_vdir"
    _dups=$(awk "$norm_path_awk"'
        BEGIN {
            n = split("README.md share/skill/SKILL.md share/blood/skill/SKILL.md share/skill/.version share/blood/skill/.version", p, " ")
            for (i = 1; i <= n; i++) pin[p[i]] = 1
        }
        $0 ~ /\/$/ { next }
        {
            c = norm_path($0)
            if (c in pin) {
                seen[c]++
                if (seen[c] == 2) print c
            }
        }
    ' "$tb_work/names") || {
        bad manifest "cannot read archive member names"
        return 1
    }
    if [ -n "$_dups" ]; then
        while IFS= read -r _d; do
            [ -n "$_d" ] || continue
            bad manifest "duplicate version-pin member $_d"
        done <<EOF
$_dups
EOF
        return 1
    fi
    : > "$tb_work/ver.list"
    _type_bad=0
    for _want in README.md share/skill/SKILL.md share/blood/skill/SKILL.md share/skill/.version share/blood/skill/.version; do
        _found=$(awk -v want="$_want" "$norm_path_awk"'
            $0 ~ /\/$/ { next }
            {
                if (norm_path($0) == want) { print $0; exit }
            }
        ' "$tb_work/names")
        [ -n "$_found" ] || continue
        _mtype=$(member_type "$_found")
        if [ "$_mtype" != "-" ]; then
            bad manifest "$_found is not a regular file"
            _type_bad=1
            continue
        fi
        printf '%s\n' "$_found" >> "$tb_work/ver.list"
    done
    if [ "$_type_bad" -eq 1 ]; then
        return 1
    fi
    if [ -s "$tb_work/ver.list" ]; then
        while IFS= read -r _m; do
            [ -n "$_m" ] || continue
            if [ "$tb_kind" = zip ]; then
                if [ "${tb_lister:-${_lister:-}}" = unzip ]; then
                    if ! unzip -o -qq -d "$_vdir" "$tb_asset" "$_m" </dev/null 2>"$tb_work/ver.err"; then
                        bad manifest "cannot unpack $_m: $(head -n 1 "$tb_work/ver.err")"
                        return 1
                    fi
                else
                    if ! bsdtar -xf "$tb_asset" -C "$_vdir" -- "$_m" </dev/null 2>"$tb_work/ver.err"; then
                        bad manifest "cannot unpack $_m: $(head -n 1 "$tb_work/ver.err")"
                        return 1
                    fi
                fi
            else
                if ! tar -xf "$tb_asset" -C "$_vdir" -- "$_m" </dev/null 2>"$tb_work/ver.err"; then
                    bad manifest "cannot unpack $_m: $(head -n 1 "$tb_work/ver.err")"
                    return 1
                fi
            fi
            check_regular_member "$_vdir/${_m#./}" "$_m" || return 1
        done < "$tb_work/ver.list"
    fi

    _checked=0
    _bad=0
    for _p in README.md share/skill/SKILL.md share/blood/skill/SKILL.md; do
        _f=$_vdir/$_p
        [ -e "$_f" ] || [ -L "$_f" ] || continue
        if [ -L "$_f" ] || [ ! -f "$_f" ]; then
            bad manifest "$_p is not a regular file"
            _bad=$((_bad + 1))
            continue
        fi
        if ! LC_ALL=C tr -d '\000' < "$_f" | cmp -s - "$_f"; then
            bad manifest "$_p contains a NUL byte"
            _bad=$((_bad + 1))
            continue
        fi
        _out=$(awk -v expected="$_expected" -v path="$_p" '
            {
                line = $0
                sub(/^[ \t\r]+/, "", line)
                sub(/[ \t\r]+$/, "", line)
                if (line ~ /^ver=[0-9]+\.[0-9]+\.[0-9]+$/) {
                    checked++
                    got = line
                    sub(/^ver=/, "", got)
                    if (got != expected) {
                        print "bad " path " pins " got ", expected " expected
                    }
                }
            }
            END {
                print "checked " (checked + 0)
            }
        ' "$_f" 2>"$tb_work/ver.err") || {
            bad manifest "cannot read $_p"
            return 1
        }
        while IFS= read -r _line; do
            case $_line in
                "checked "*) _checked=$((_checked + ${_line#checked })) ;;
                "bad "*) _bad=$((_bad + 1)); bad manifest "${_line#bad }" ;;
            esac
        done <<EOF
$_out
EOF
    done
    for _p in share/skill/.version share/blood/skill/.version; do
        _f=$_vdir/$_p
        [ -e "$_f" ] || [ -L "$_f" ] || continue
        if [ -L "$_f" ] || [ ! -f "$_f" ]; then
            bad manifest "$_p is not a regular file"
            _bad=$((_bad + 1))
            continue
        fi
        if ! LC_ALL=C tr -d '\000' < "$_f" | cmp -s - "$_f"; then
            bad manifest "$_p contains a NUL byte"
            _bad=$((_bad + 1))
            continue
        fi
        _got=$(awk '
            { lines[NR] = $0 }
            END {
                s = ""
                for (i = 1; i <= NR; i++) s = s (i > 1 ? "\n" : "") lines[i]
                sub(/^[ \t\r\n]+/, "", s)
                sub(/[ \t\r\n]+$/, "", s)
                printf "%s", s
            }
        ' "$_f" 2>"$tb_work/ver.err") || {
            bad manifest "cannot read $_p"
            return 1
        }
        _checked=$((_checked + 1))
        if [ "$_got" != "$_expected" ]; then
            _bad=$((_bad + 1))
            bad manifest "$_p pins $_got, expected $_expected"
        fi
    done
    if [ "$_checked" -gt 0 ] && [ "$_bad" -eq 0 ]; then
        ok manifest "version pins match $_expected"
    fi
    if [ "$_bad" -gt 0 ]; then
        return 1
    fi
    return 0
}

list_has() {
    [ -n "$2" ] && grep -Fqx -e "$2" "$1" 2>/dev/null
}

list_add() {
    [ -n "$2" ] || return 0
    list_has "$1" "$2" || printf '%s\n' "$2" >> "$1"
}

# Escape fnmatch/unzip wildcard metacharacters (\, *, ?, [, ]) on each input line without using
# `awk -v` (which interprets C backslash escapes).
escape_member_glob() {
    LC_ALL=C awk '{
        out = ""
        n = length($0)
        for (i = 1; i <= n; i++) {
            c = substr($0, i, 1)
            if (c == "\\" || c == "*" || c == "?" || c == "[" || c == "]") out = out "\\"
            out = out c
        }
        print out
    }'
}

# Build the deduplicated, newline-delimited list of members to extract (required files first, then
# extra docs) and verify every entry is listed as a regular file before anything is unpacked.
build_extract_list() {
    if ! doc_members "$tb_work/names" > "$tb_work/docs" 2>"$tb_work/docs.err"; then
        bad manifest "cannot list archive docs: $(head -n 1 "$tb_work/docs.err")"
        return 1
    fi
    : > "$tb_work/extract.list"
    for _m in "$tb_bin" "$tb_license" "$tb_readme" "$tb_third_party" "$tb_notice"; do
        list_add "$tb_work/extract.list" "$_m"
    done
    while IFS= read -r _m; do
        list_add "$tb_work/extract.list" "$_m"
    done < "$tb_work/docs"
    while IFS= read -r _m; do
        [ -n "$_m" ] || continue
        if [ "$(member_type "$_m" </dev/null)" != "-" ]; then
            bad manifest "$_m is not a regular file"
            return 1
        fi
    done < "$tb_work/extract.list"
    return 0
}

check_regular_member() {
    _crm_path=$1
    _crm_label=$2
    if [ -L "$_crm_path" ]; then
        bad manifest "$_crm_label is not a regular file"
        return 1
    fi
    if [ ! -f "$_crm_path" ]; then
        if [ -e "$_crm_path" ]; then
            bad manifest "$_crm_label is not a regular file"
        else
            bad manifest "$_crm_label was not extracted at its expected path"
        fi
        return 1
    fi
    return 0
}

# Fail closed if any listed member is absent or not a non-symlink regular file after extraction.
verify_extracted_members() {
    _vem_dir=$1
    while IFS= read -r _m; do
        [ -n "$_m" ] || continue
        check_regular_member "$_vem_dir/${_m#./}" "$_m" || return 1
    done < "$tb_work/extract.list"
    return 0
}

check_leak() {
    _dir=$1
    : > "$tb_work/leaks"
    _scanned=0
    _missing=0
    : > "$tb_work/leak.seen"
    for _f in "$tb_license" "$tb_readme" "$tb_third_party" "$tb_notice"; do
        [ -n "$_f" ] || continue
        list_has "$tb_work/leak.seen" "$_f" && continue
        _p=$_dir/${_f#./}
        if ! check_regular_member "$_p" "$_f"; then
            _missing=1
            list_add "$tb_work/leak.seen" "$_f"
            continue
        fi
        _scanned=$((_scanned + 1))
        leak_scan "$_p" "$_f" </dev/null || return 1
        list_add "$tb_work/leak.seen" "$_f"
    done
    # Every other text doc the archive carries (THIRD-PARTY-NOTICES.md, UNICODE-LICENSE.txt, ...).
    if [ -f "$tb_work/docs" ]; then
        while IFS= read -r _f; do
            [ -n "$_f" ] || continue
            list_has "$tb_work/leak.seen" "$_f" && continue
            _p=$_dir/${_f#./}
            if ! check_regular_member "$_p" "$_f"; then
                _missing=1
                list_add "$tb_work/leak.seen" "$_f"
                continue
            fi
            _scanned=$((_scanned + 1))
            leak_scan "$_p" "$_f" </dev/null || return 1
            list_add "$tb_work/leak.seen" "$_f"
        done < "$tb_work/docs"
    fi
    scan_bin_strings_leak || return 1
    finish_leak_report "$_scanned" "$_missing"
}

scan_bin_strings_leak() {
    if command -v strings >/dev/null 2>&1; then
        if [ -L "$tb_bin_path" ] || [ ! -f "$tb_bin_path" ]; then
            bad manifest "$tb_bin is not a regular file"
            return 1
        fi
        _scanned=$((_scanned + 1))
        if ! strings -a "$tb_bin_path" > "$tb_work/leak.strings" 2>"$tb_work/leak.err"; then
            _ls_err=$(head -n 1 "$tb_work/leak.err")
            bad leak "strings cannot scan $tb_member: ${_ls_err:-no diagnostic}"
            return 1
        fi
        leak_scan "$tb_work/leak.strings" "$tb_member strings" || return 1
    else
        skip leak-strings "strings is not installed; the binary's own strings were not scanned"
    fi
}

finish_leak_report() {
    if [ -s "$tb_work/leaks" ]; then
        bad leak "$(wc -l < "$tb_work/leaks" | tr -d ' ') private reference(s) inside a public asset"
        head -n 5 "$tb_work/leaks" | while IFS= read -r _line; do more "$_line"; done
        more "a release asset names only blood-lang.org and the public anomalyco repos (blood, homebrew-tap, opencode, opentui); strip build paths and private repo URLs"
        return 1
    elif [ "$2" -eq 0 ]; then
        ok leak "no private reference in $1 scanned source(s)"
    else
        return 1
    fi
}

check_store_shared_libs() {
    [ -s "$tb_work/store-so.list" ] || return 0
    case $tb_target in
        linux-*) ;;
        *) return 0 ;;
    esac
    while IFS= read -r _so_rel; do
        [ -n "$_so_rel" ] || continue
        tb_member=$_so_rel
        tb_bin=$_so_rel
        tb_bin_path=$tb_work/store-so/$_so_rel
        : > "$tb_work/leaks"
        _scanned=0
        if scan_bin_strings_leak </dev/null && [ "$_scanned" -gt 0 ]; then
            finish_leak_report "$_scanned" 0 </dev/null || :
        fi
        check_elf so </dev/null
    done < "$tb_work/store-so.list"
}

check_tar() {
    tb_lister=
    if ! tar -tf "$tb_asset" > "$tb_work/names" 2>"$tb_work/tar.err"; then
        bad manifest "tar cannot read it: $(head -n 1 "$tb_work/tar.err")"
        return
    fi
    if ! tar -tvf "$tb_asset" > "$tb_work/long" 2>"$tb_work/tar.err"; then
        bad manifest "tar -tv cannot read it: $(head -n 1 "$tb_work/tar.err")"
        return
    fi

    check_manifest "$tb_work/names" || return
    check_entry_types || return
    check_owner "$tb_work/long"
    if [ "$tb_name" = blood ]; then
        check_store "$tb_work/long"
    fi
    check_tar_member || return
    if [ "$tb_name" = blood ]; then
        tb_member=blood-dev
        check_manifest "$tb_work/names" || return
        check_tar_member || return
        check_store_shared_libs
    fi
}

# Extracts the exact raw member names in $2 from $tb_asset into $1, writing stderr to $3.
# Optional $4 (e.g. --no-recursion) is forwarded to GNU and BSD tar.
tar_extract_list() {
    _te_dir=$1
    _te_list=$2
    _te_err=$3
    _te_flag=${4:-}
    if [ "$tar_is_gnu" -eq 1 ]; then
        if [ -n "$_te_flag" ]; then
            tar -xf "$tb_asset" -C "$_te_dir" "$_te_flag" --verbatim-files-from --no-wildcards -T "$_te_list" </dev/null 2>"$_te_err"
        else
            tar -xf "$tb_asset" -C "$_te_dir" --verbatim-files-from --no-wildcards -T "$_te_list" </dev/null 2>"$_te_err"
        fi
    elif [ "$tar_is_bsd" -eq 1 ]; then
        escape_member_glob < "$_te_list" > "$_te_list.tar" 2>"$_te_err" || return 1
        if [ -n "$_te_flag" ]; then
            tar -xf "$tb_asset" -C "$_te_dir" "$_te_flag" -T "$_te_list.tar" </dev/null 2>"$_te_err"
        else
            tar -xf "$tb_asset" -C "$_te_dir" -T "$_te_list.tar" </dev/null 2>"$_te_err"
        fi
    else
        tar -xf "$tb_asset" -C "$_te_dir" -T "$_te_list" </dev/null 2>"$_te_err"
    fi
}

check_tar_member() {
    if [ "$tb_name" = blood ] && [ "$tb_member" = blood ]; then
        check_version_stamp || return 1
    fi
    if [ -z "$tb_bin" ]; then
        return
    fi

    _xdir=$tb_work/x-$tb_member
    mkdir -p "$_xdir"
    build_extract_list || return 1
    if ! tar_extract_list "$_xdir" "$tb_work/extract.list" "$tb_work/x.err"; then
        _mlist=$(tr '\n' ' ' < "$tb_work/extract.list")
        bad manifest "cannot unpack ${_mlist% }: $(head -n 1 "$tb_work/x.err")"
        return 1
    fi
    verify_extracted_members "$_xdir" || return 1
    tb_bin_path=$_xdir/${tb_bin#./}
    if [ -L "$tb_bin_path" ] || [ ! -f "$tb_bin_path" ]; then
        bad manifest "$tb_bin was not extracted at its expected path"
        return 1
    fi

    check_leak "$_xdir"
    check_docs_leak "$_xdir"

    if [ -z "$tb_target" ]; then
        tb_target=$(magic_target "$tb_bin_path")
        more "target $tb_target read from file(1), not the file name"
    fi
    case $tb_target in
        '' | unknown)
            bad target "cannot name the target of $tb_base; pass --target macos-arm64, macos-x64, linux-x86_64, linux-x86_64-baseline or linux-arm64"
            return
            ;;
        macos-*) check_macho ;;
        linux-*) check_elf ;;
        windows-*) bad target "a $tb_target asset belongs in a .zip, not a tarball" ;;
        *) bad target "$tb_target is not a target this gate knows" ;;
    esac
    return 0
}

check_zip() {
    _lister=
    for _c in bsdtar unzip; do
        if command -v "$_c" >/dev/null 2>&1; then
            _lister=$_c
            break
        fi
    done
    tb_lister=$_lister
    if [ -z "$_lister" ]; then
        bad zip "neither bsdtar nor unzip is installed, so the .zip cannot be read"
        return
    fi
    if [ "$_lister" = bsdtar ]; then
        if ! bsdtar -tf "$tb_asset" > "$tb_work/names" 2>"$tb_work/zip.err"; then
            bad manifest "bsdtar cannot read it: $(head -n 1 "$tb_work/zip.err")"
            return
        fi
        if ! bsdtar -tvf "$tb_asset" > "$tb_work/long" 2>"$tb_work/zip.err"; then
            bad manifest "bsdtar -tv cannot read it: $(head -n 1 "$tb_work/zip.err")"
            return
        fi
    else
        if ! unzip -Z1 "$tb_asset" > "$tb_work/names" 2>"$tb_work/zip.err"; then
            bad manifest "unzip cannot read it: $(head -n 1 "$tb_work/zip.err")"
            return
        fi
        if ! unzip -Zl "$tb_asset" > "$tb_work/zip.long.raw" 2>"$tb_work/zip.err"; then
            bad manifest "unzip -Zl cannot read it: $(head -n 1 "$tb_work/zip.err")"
            return
        fi
        if ! parse_unzip_long "$tb_work/zip.long.raw" "$tb_work/long"; then
            bad manifest "cannot parse unzip -Zl listing"
            return
        fi
    fi

    ok owner "a zip stores no owner; nothing to enforce (the archive is built rootless)"
    check_zip_cd_types || return
    check_entry_types || return
    if [ "$_lister" = bsdtar ] && command -v unzip >/dev/null 2>&1; then
        if ! unzip -Zl "$tb_asset" > "$tb_work/zip.long.raw" 2>"$tb_work/zip.err"; then
            bad manifest "unzip -Zl cannot read it: $(head -n 1 "$tb_work/zip.err")"
            return
        fi
        if ! parse_unzip_long "$tb_work/zip.long.raw" "$tb_work/long.unzip"; then
            bad manifest "cannot parse unzip -Zl listing"
            return
        fi
        tb_lister=unzip
        check_entry_types "$tb_work/long.unzip" unzip || {
            tb_lister=bsdtar
            return 1
        }
        tb_lister=bsdtar
        if ! unzip -Z1 "$tb_asset" > "$tb_work/unzip.names" 2>"$tb_work/zip.err"; then
            bad manifest "unzip -Z1 cannot read it: $(head -n 1 "$tb_work/zip.err")"
            return 1
        fi
        if ! LC_ALL=C sort "$tb_work/unzip.names" > "$tb_work/unzip.names.sorted" 2>/dev/null; then
            bad manifest "cannot sort unzip member names"
            return 1
        fi
        if ! LC_ALL=C sort "$tb_work/names" > "$tb_work/names.sorted" 2>/dev/null; then
            bad manifest "cannot sort archive names"
            return 1
        fi
        if ! cmp -s "$tb_work/unzip.names.sorted" "$tb_work/names.sorted"; then
            bad manifest "bsdtar and unzip disagree on zip member names"
            return 1
        fi
    fi
    check_zip_member || return
    if [ "$tb_name" = blood ]; then
        tb_member=bdev.exe
        check_zip_member || return
    fi
}

check_zip_member() {
    check_manifest "$tb_work/names"
    _czm_rc=$?
    if [ "$_czm_rc" -ne 0 ]; then
        return "$_czm_rc"
    fi
    if [ "$tb_name" = blood ] && [ "$tb_member" = blood.exe ]; then
        check_version_stamp || return 1
    fi
    if [ -z "$tb_bin" ]; then
        return 0
    fi

    mkdir -p "$tb_work/x"
    build_extract_list || return 1
    _noglob=0
    case $- in *f*) _noglob=1 ;; esac
    set -f
    _extract_rc=0
    while IFS= read -r _m; do
        [ -n "$_m" ] || continue
        case $_m in
            -*)
                bad manifest "cannot unpack leading-dash member: $_m"
                _extract_rc=1
                break
                ;;
        esac
        if ! _esc=$(printf '%s\n' "$_m" | escape_member_glob 2>"$tb_work/x.err"); then
            bad manifest "cannot unpack $_m: $(head -n 1 "$tb_work/x.err")"
            _extract_rc=1
            break
        fi
        if [ "$_lister" = bsdtar ]; then
            if ! bsdtar -xf "$tb_asset" -C "$tb_work/x" -- "$_esc" </dev/null 2>"$tb_work/x.err"; then
                bad manifest "cannot unpack $_m: $(head -n 1 "$tb_work/x.err")"
                _extract_rc=1
                break
            fi
        else
            if ! unzip -o -qq -d "$tb_work/x" "$tb_asset" "$_esc" </dev/null 2>"$tb_work/x.err"; then
                bad manifest "cannot unpack $_m: $(head -n 1 "$tb_work/x.err")"
                _extract_rc=1
                break
            fi
        fi
    done < "$tb_work/extract.list"
    [ "$_noglob" -eq 1 ] || set +f
    [ "$_extract_rc" -eq 0 ] || return 1
    verify_extracted_members "$tb_work/x" || return 1
    tb_bin_path=$tb_work/x/${tb_bin#./}
    if [ -L "$tb_bin_path" ] || [ ! -f "$tb_bin_path" ]; then
        bad manifest "$tb_bin was not extracted at its expected path"
        return 1
    fi

    check_leak "$tb_work/x"
    check_docs_leak "$tb_work/x"

    if [ -z "$tb_target" ]; then
        tb_target=$(magic_target "$tb_bin_path")
        more "target $tb_target read from file(1), not the file name"
    fi
    case $tb_target in
        windows-x86_64 | windows-arm64) check_pe ;;
        '' | unknown) bad target "cannot name the target of $tb_base; pass --target windows-x86_64 or windows-arm64" ;;
        *) bad target "a $tb_target asset belongs in a .tar.gz, not a .zip" ;;
    esac
    return 0
}

check_asset() {
    if [ ! -f "$tb_asset" ]; then
        bad file "no such file: $tb_asset"
        return
    fi

    tb_stem=$(strip_suffix "$tb_base")
    tb_kind=$(kind_of "$tb_base")
    tb_name=${want_name:-$(name_of "$tb_stem")}
    tb_target=$(normalize_target "${want_target:-$(target_of "$tb_stem" "$tb_name")}")
    case $tb_kind in
        zip) tb_member=$tb_name.exe ;;
        *) tb_member=$tb_name ;;
    esac

    printf '\n%s  (%s, %s, %s)\n' "$tb_base" "$tb_member" "${tb_target:-target?}" "$tb_kind"

    case $tb_kind in
        zip) check_zip ;;
        *) check_tar ;;
    esac
}

n=0
while IFS= read -r asset; do
    n=$((n + 1))
    tb_asset=$asset
    tb_base=${asset##*/}
    tb_work=$work/$n
    mkdir -p "$tb_work"
    check_asset
done < "$assets"

printf '\n'
if [ "$fails" -gt 0 ]; then
    printf 'check-release-tarball: FAILED: %d failing check(s), %d skipped; do not upload\n' "$fails" "$skips"
    exit 1
fi
if [ "$strict" -eq 1 ] && [ "$skips" -gt 0 ]; then
    printf 'check-release-tarball: FAILED (--strict): %d check(s) were skipped\n' "$skips"
    exit 1
fi
printf 'check-release-tarball: ok: %d asset(s), %d check(s) skipped\n' "$n" "$skips"
