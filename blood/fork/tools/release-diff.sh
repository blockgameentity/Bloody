#!/bin/sh
# tools/release-diff.sh — pre-tag helper for drafting `UPGRADE.md` (max 4 KB) in a release PR.
#
#   sh tools/release-diff.sh [--from TAG] [--out DIR] [--bdev BIN]
#
# Writes api-diff.txt (gen-std-sig diff of std and pkg against --from or the latest other v* tag),
# commits.txt (one-line subjects only) and breaking.txt (commits with a Breaking: line) into DIR,
# then prints a summary plus the validation command for releases/pending/v<version>.md.
# POSIX sh, git, tar and awk; zero Python.
set -eu
LC_ALL=C
export LC_ALL

die() { printf 'release-diff: %s\n' "$1" >&2; exit 1; }
usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; }

from=
out=
bdev=
from_set=0
out_set=0
bdev_set=0
while [ $# -gt 0 ]; do
    case $1 in
        --from)
            [ $# -ge 2 ] || die "--from needs a value"
            from=$2; from_set=1; shift 2 ;;
        --from=*) from=${1#--from=}; from_set=1; shift ;;
        --out)
            [ $# -ge 2 ] || die "--out needs a value"
            out=$2; out_set=1; shift 2 ;;
        --out=*) out=${1#--out=}; out_set=1; shift ;;
        --bdev)
            [ $# -ge 2 ] || die "--bdev needs a value"
            bdev=$2; bdev_set=1; shift 2 ;;
        --bdev=*) bdev=${1#--bdev=}; bdev_set=1; shift ;;
        -h | --help) usage; exit 0 ;;
        *)
            printf 'release-diff: unknown option %s\n\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done
if [ "$from_set" = 1 ] && [ -z "$from" ]; then
    die "--from requires a non-empty tag"
fi
if [ "$out_set" = 1 ] && [ -z "$out" ]; then
    die "--out requires a non-empty directory"
fi
if [ "$bdev_set" = 1 ] && [ -z "$bdev" ]; then
    die "--bdev requires a non-empty path"
fi

repo=$(CDPATH='' cd -- "$(dirname "$0")/.." && pwd) || die "cannot resolve repository root"
vfile=$repo/compiler/ir/version.blood
[ -f "$vfile" ] || die "missing $vfile"
blood_ver_part() {
    awk -v part="$1" '
        $1 == "pub" && $2 == "const" && $3 == "BLOOD_VERSION_" part ":" {
            v = $6; sub(/u16$/, "", v); print v; found++
        }
        END { exit found == 1 ? 0 : 1 }
    ' "$vfile"
}
major=$(blood_ver_part MAJOR) || die "$vfile must declare exactly one BLOOD_VERSION_MAJOR."
minor=$(blood_ver_part MINOR) || die "$vfile must declare exactly one BLOOD_VERSION_MINOR."
patch=$(blood_ver_part PATCH) || die "$vfile must declare exactly one BLOOD_VERSION_PATCH."
version="$major.$minor.$patch"
printf '%s\n' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' || die "invalid BLOOD_VERSION '$version'"

if [ "$from_set" = 0 ]; then
    tags=$(git -C "$repo" tag -l 'v*' --sort=-v:refname) || die "cannot list git tags"
    from=$(printf '%s\n' "$tags" | awk -v cur="v$version" '$0 != "" && $0 != cur { print; exit }')
    [ -n "$from" ] || die "no v* tag other than v$version found; pass --from TAG"
fi

from_oid=$(git -C "$repo" show-ref --verify --hash "refs/tags/$from") || die "unknown tag: $from"
from_commit=$(git -C "$repo" rev-parse --verify "${from_oid}^{commit}") || die "tag $from does not point to a commit"

if [ -z "$bdev" ]; then
    if [ -n "${BLOOD_DEV:-}" ]; then
        bdev=$BLOOD_DEV
    else
        bdev=blood-dev
    fi
fi
case $bdev in
    */*) ;;
    *) bdev=$(command -v "$bdev" 2>/dev/null) || bdev= ;;
esac
[ -n "$bdev" ] && [ -f "$bdev" ] && [ -x "$bdev" ] || die "no blood-dev binary: pass --bdev BIN, set BLOOD_DEV, or put blood-dev on PATH"

work=
created_out=0
cleanup() {
    [ -z "${work:-}" ] || rm -rf -- "$work"
    if [ "$created_out" = 1 ] && [ -n "${out:-}" ]; then
        rm -rf -- "$out"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

if [ -z "$out" ]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/blood-release-diff.XXXXXX") || die "mktemp failed"
    created_out=1
else
    case $out in -*) out="./$out" ;; esac
    mkdir -p -- "$out" || die "cannot create $out"
fi
out=$(CDPATH='' cd -- "$out" && pwd) || die "cannot resolve $out"
work=$(mktemp -d "${TMPDIR:-/tmp}/release-diff-work.XXXXXX") || die "mktemp failed"
work=$(CDPATH='' cd -- "$work" && pwd) || die "cannot resolve $work"
mkdir -p "$work/prev-dl" "$work/prev" "$work/prev-src" "$work/curr"

excl=
[ ! -f "$repo/.oss-export-exclude" ] || excl=$repo/.oss-export-exclude
run_gen_sig() { # out-file, err-file, args...
    _rgs_out=$1
    _rgs_err=$2
    shift 2
    _rgs_rc=0
    "$bdev" gen-std-sig "$@" > "$_rgs_out" 2> "$_rgs_err" || _rgs_rc=$?
    if [ "$_rgs_rc" -eq 0 ]; then
        return 0
    fi
    if [ "$_rgs_rc" -eq 1 ] &&
        grep -Eq '^gen-std-sig: unmatched (line|in service body):' "$_rgs_err" &&
        ! grep -Eqv '^gen-std-sig: unmatched (line|in service body):' "$_rgs_err" &&
        grep -Eq '^[^#[:space:]]' "$_rgs_out"; then
        _rgs_n=$(grep -Ec '^gen-std-sig: unmatched (line|in service body):' "$_rgs_err")
        printf 'warning: gen-std-sig reported %s unmatched line(s) (continuing with partial index)\n' "$_rgs_n" >&2
        return 0
    fi
    cat "$_rgs_err" >&2
    exit "$_rgs_rc"
}

gen_one_with() { # root, tree, dst, exclude-file (empty for none)
    if [ -n "$4" ]; then
        run_gen_sig "$3" "$work/gen-std-sig.err" --root "$1" --exclude-from "$4" "$2"
    else
        run_gen_sig "$3" "$work/gen-std-sig.err" --root "$1" "$2"
    fi
}

gen_one() { # root, tree, dst
    gen_one_with "$1" "$2" "$3" "$excl"
}

prev_ok=0
if command -v gh >/dev/null 2>&1 && (cd "$repo" && gh release download -p api-sigs.tar.gz -D "$work/prev-dl" -- "$from") >/dev/null 2>&1; then
    arc=$work/prev-dl/api-sigs.tar.gz
    if [ -f "$arc" ] && tar -tf "$arc" > "$work/prev-list" 2>/dev/null && tar -tvf "$arc" > "$work/prev-long" 2>/dev/null; then
        if awk '
            {
                if ($0 != "std.sig" && $0 != "pkg.sig") bad = 1
                if ($0 ~ /\// || $0 ~ /\.\./) bad = 1
                seen[$0] = 1
            }
            END { if (bad || NR != 2 || !seen["std.sig"] || !seen["pkg.sig"]) exit 1 }
        ' "$work/prev-list" && \
            awk '{ if (substr($0, 1, 1) != "-") bad = 1 } END { exit (bad || NR != 2) }' "$work/prev-long"; then
            tar -xf "$arc" -C "$work/prev" && [ -f "$work/prev/std.sig" ] && [ -f "$work/prev/pkg.sig" ] && prev_ok=1
        fi
    fi
fi
if [ "$prev_ok" -ne 1 ]; then
    git -C "$repo" archive "$from_commit" -- std pkg > "$work/prev.tar" || die "cannot archive $from"
    tar -xf "$work/prev.tar" -C "$work/prev-src" || die "cannot unpack $from"
    prev_excl=
    ls_tree_out=$(git -C "$repo" ls-tree "$from_commit" -- .oss-export-exclude) || die "git ls-tree failed"
    if printf '%s\n' "$ls_tree_out" | grep -Eq '^100[0-7]{3} blob '; then
        git -C "$repo" cat-file -p "$from_commit:.oss-export-exclude" > "$work/prev-exclude" || die "cannot read $from:.oss-export-exclude"
        prev_excl=$work/prev-exclude
    fi
    gen_one_with "$work/prev-src" std "$work/prev/std.sig" "$prev_excl"
    gen_one_with "$work/prev-src" pkg "$work/prev/pkg.sig" "$prev_excl"
fi

gen_one "$repo" std "$work/curr/std.sig"
gen_one "$repo" pkg "$work/curr/pkg.sig"

"$bdev" release-diff --old "$work/prev/std.sig" --old "$work/prev/pkg.sig" \
    --new "$work/curr/std.sig" --new "$work/curr/pkg.sig" --out "$out/api-diff.txt" || die "release-diff failed"
git -C "$repo" log --oneline "$from_commit..HEAD" > "$out/commits.txt" || die "cannot list commits"
git -C "$repo" log --format='%x1e%h%n%B' "$from_commit..HEAD" > "$work/log.txt" || die "cannot list commits"
awk -v rs="$(printf '\036')" '
    BEGIN { RS = rs; FS = "\n" }
    $0 == "" { next }
    {
        h = $1
        for (i = 2; i <= NF; i++) if ($i ~ /^Breaking:/) print h " " $i
    }
' "$work/log.txt" > "$out/breaking.txt" || die "cannot scan breaking changes"

first=$(head -n 1 "$out/api-diff.txt")
commits_n=$(wc -l < "$out/commits.txt" | tr -d ' ')
breaking_n=$(wc -l < "$out/breaking.txt" | tr -d ' ')
printf 'release-diff: v%s from %s\n' "$version" "$from"
printf '  %s\n' "$first"
printf '  api diff: %s\n' "$out/api-diff.txt"
printf '  commits:  %s (%s lines)\n' "$out/commits.txt" "$commits_n"
printf '  breaking: %s (%s lines)\n' "$out/breaking.txt" "$breaking_n"
printf '  next: %s release-diff --check releases/pending/v%s.md\n' "$bdev" "$version"
created_out=0
