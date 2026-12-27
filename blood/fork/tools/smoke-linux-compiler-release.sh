#!/bin/sh
# tools/smoke-linux-compiler-release.sh — extract a Linux Blood compiler release archive on the
# current host or container and run the packaged blood from the archive root.
#
#   tools/smoke-linux-compiler-release.sh [--compile-run] <archive> [expected-version]
#
# The archive must unpack flat: blood, blood-dev, std-store/, LICENSE, README.md,
# THIRD-PARTY-NOTICES.md, UNICODE-LICENSE.txt. Both packaged binaries run with a clean environment (no BLOOD_STD_STORE
# override), print their --version line (and blood-dev also runs --help), and the script fails
# closed when the layout, exit status or version is wrong.
# --compile-run also requires Clang 16+ and ld.lld on PATH, tests and builds a scaffolded hello
# project with the packaged compiler, and runs the resulting binary, checking its output.
set -eu
LC_ALL=C
export LC_ALL

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

die() {
    printf 'smoke-linux-compiler-release: %s\n' "$*" >&2
    exit 2
}

compile_run=0
case ${1:-} in
    -h | --help)
        usage
        exit 0
        ;;
    --compile-run)
        compile_run=1
        shift
        ;;
esac
[ $# -eq 1 ] || [ $# -eq 2 ] || {
    usage >&2
    exit 2
}

archive=$1
want=${2:-}
[ -f "$archive" ] || die "no such archive: $archive"
archive=$(CDPATH='' cd "$(dirname "$archive")" && pwd)/$(basename "$archive") || die "cannot resolve archive path"

if [ -z "$want" ]; then
    base=$(basename "$archive")
    case $base in
        blood-*-linux-x86_64.tar.gz)
            want=${base#blood-}
            want=${want%-linux-x86_64.tar.gz}
            [ -n "$want" ] || die "cannot infer version from empty version in '$base'; pass [expected-version]"
            ;;
        blood-*-linux-arm64.tar.gz)
            want=${base#blood-}
            want=${want%-linux-arm64.tar.gz}
            [ -n "$want" ] || die "cannot infer version from empty version in '$base'; pass [expected-version]"
            ;;
        blood-*.tar.gz)
            die "cannot infer version from unrecognized archive target '$base'; pass [expected-version]"
            ;;
    esac
fi

if command -v sha256sum >/dev/null 2>&1; then
    sha=$(sha256sum "$archive" | awk '{ print $1 }')
elif command -v shasum >/dev/null 2>&1; then
    sha=$(shasum -a 256 "$archive" | awk '{ print $1 }')
else
    die "missing sha256sum or shasum"
fi

if [ -n "${TMPDIR:-}" ]; then
    case $TMPDIR in
        /*) resolved_tmp=$(CDPATH='' cd -P -- "$TMPDIR" && pwd -P) ;;
        *)  resolved_tmp=$(CDPATH='' cd -P -- "./$TMPDIR" && pwd -P) ;;
    esac || die "cannot resolve TMPDIR: $TMPDIR"
    [ -n "$resolved_tmp" ] || die "cannot resolve TMPDIR: $TMPDIR"
    TMPDIR=$resolved_tmp; export TMPDIR
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/blood-compiler-smoke.XXXXXX") || die "cannot create a temporary directory"
[ -n "$work" ] && [ -d "$work" ] || die "cannot resolve temporary directory"
cleanup() {
    trap '' HUP INT TERM
    trap - EXIT
    chmod -R u+rwX -- "$work" 2>/dev/null || :
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
case $work in
    /*) resolved_work=$(CDPATH='' cd -P -- "$work" && pwd -P) ;;
    *)  resolved_work=$(CDPATH='' cd -P -- "./$work" && pwd -P) ;;
esac || die "cannot resolve temporary directory"
[ -n "$resolved_work" ] || die "cannot resolve temporary directory"
work=$resolved_work
mkdir -p "$work/home" "$work/tmp"

tar -xzf "$archive" -C "$work" || die "cannot extract $archive"
[ -f "$work/blood" ] || die "archive has no blood at its root"
[ -x "$work/blood" ] || die "packaged blood is not executable"
[ -f "$work/blood-dev" ] || die "archive has no blood-dev at its root"
[ -x "$work/blood-dev" ] || die "packaged blood-dev is not executable"
[ -s "$work/std-store/sysroot.k2" ] || die "archive has no K2 sysroot manifest"
for doc in LICENSE README.md THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt; do
    [ -f "$work/$doc" ] || die "archive has no $doc at its root"
done

libc=$(ldd --version 2>&1 | head -n 1 || true)
set +e
version_out=$(cd "$work" && env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" ./blood --version 2>&1)
rc=$?
set -e
[ "$rc" -eq 0 ] || {
    printf '%s\n' "$version_out" >&2
    die "packaged blood --version exited $rc"
}
first=$(printf '%s\n' "$version_out" | head -n 1)
case $first in
    'blood '*) ;;
    *) die "packaged blood --version printed '$first', not a blood version line" ;;
esac
if [ -n "$want" ]; then
    case $first in
        "blood $want "* | "blood $want") ;;
        *) die "packaged blood --version printed '$first', expected version $want" ;;
    esac
fi

set +e
bdev_out=$(cd "$work" && env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" ./blood-dev --version 2>&1)
bdev_rc=$?
set -e
[ "$bdev_rc" -eq 0 ] || {
    printf '%s\n' "$bdev_out" >&2
    die "packaged blood-dev --version exited $bdev_rc"
}
bdev_first=$(printf '%s\n' "$bdev_out" | head -n 1)
case $bdev_first in
    'bdev '* | 'blood-dev '*) ;;
    *) die "packaged blood-dev --version printed '$bdev_first', expected bdev ... or blood-dev ..." ;;
esac
set +e
bdev_help_out=$(cd "$work" && env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" ./blood-dev --help 2>&1)
bdev_help_rc=$?
set -e
[ "$bdev_help_rc" -eq 0 ] || {
    printf '%s\n' "$bdev_help_out" >&2
    die "packaged blood-dev --help exited $bdev_help_rc"
}

printf 'smoke: archive %s sha256 %s\n' "$(basename "$archive")" "$sha"
printf 'smoke: runtime %s\n' "$libc"
printf 'smoke: packaged blood --version: %s\n' "$first"
printf 'smoke: packaged blood-dev --version: %s\n' "$bdev_first"

sh "$(dirname "$0")/check-packaged-std.sh" "$work/blood" || die "packaged standard-library proof rejected"

if [ "$compile_run" = 1 ]; then
    path=$PATH
    clang_cmd=
    for c in clang clang-16 clang-17 clang-18 clang-19 clang-20 clang-21 clang-22 clang-23; do
        command -v "$c" >/dev/null 2>&1 || continue
        v=$("$c" --version 2>/dev/null | head -n 1 || true)
        major=$(printf '%s\n' "$v" | sed -n 's/.*clang version \([0-9][0-9]*\).*/\1/p' | head -n 1)
        if [ -n "$major" ] && [ "$major" -ge 16 ]; then
            clang_cmd=$c
            clang_version=$v
            break
        fi
    done
    [ -n "$clang_cmd" ] || die "--compile-run needs Clang 16+ on PATH"
    lld_cmd=
    for c in ld.lld ld.lld-16 ld.lld-17 ld.lld-18 ld.lld-19 ld.lld-20 ld.lld-21 ld.lld-22 ld.lld-23; do
        if command -v "$c" >/dev/null 2>&1; then
            lld_cmd=$c
            break
        fi
    done
    [ -n "$lld_cmd" ] || die "--compile-run needs lld (ld.lld) on PATH"
    lld_version=$("$lld_cmd" --version 2>/dev/null | head -n 1 || true)
    [ -n "$lld_version" ] || die "cannot run $lld_cmd --version"

    mkdir -p "$work/project" || die "cannot create native smoke project"
    native_log=$work/native.log
    if ! (cd "$work/project" && env -i PATH="$path" HOME="$work/home" TMPDIR="$work/tmp" "$work/blood" new hello) > "$native_log" 2>&1; then
        cat "$native_log" >&2
        die "packaged blood new hello failed"
    fi
    if ! (cd "$work/project/hello" && env -i PATH="$path" HOME="$work/home" TMPDIR="$work/tmp" "$work/blood" test) >> "$native_log" 2>&1; then
        cat "$native_log" >&2
        die "packaged blood test failed"
    fi
    if ! (cd "$work/project/hello" && env -i PATH="$path" HOME="$work/home" TMPDIR="$work/tmp" "$work/blood" build hello.main -o hello) >> "$native_log" 2>&1; then
        cat "$native_log" >&2
        die "packaged blood build hello.main failed"
    fi
    [ -x "$work/project/hello/hello" ] || die "packaged blood did not write an executable hello"
    hello_out=$(cd "$work/project/hello" && env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" ./hello) ||
        die "the built hello program failed"
    [ "$hello_out" = "hello from hello" ] || die "hello printed '$hello_out', expected 'hello from hello'"
    printf 'smoke: native toolchain %s; %s\n' "$clang_version" "$lld_version"
    printf 'smoke: native run hello -> %s\n' "$hello_out"
fi
