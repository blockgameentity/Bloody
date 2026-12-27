#!/bin/sh
# tools/build-linux-compiler-release.sh — build, package and gate a Linux Blood compiler
# release archive (linux-x86_64 or cross-compiled linux-arm64) from this checkout.
#
#   tools/build-linux-compiler-release.sh [--target linux-x86_64|linux-arm64] <seed-blood-bin> <almalinux8-sysroot> <out-dir>
#
# Runs on a Linux x86_64 host that can execute the pinned seed (or host-built) compiler. The new compiler is
# linked against <almalinux8-sysroot> through a generated BLOOD_CC wrapper plus
# tools/linux-glibc228-compat.c (--wrap for the glibc 2.29+ addchdir_np spawn action so static
# musl keeps calling it directly, dlsym(RTLD_DEFAULT) on a newer runtime and ENOSYS on 2.28,
# -ldl -lpthread; getdents64 uses syscall in std and addclosefrom_np uses dlsym in dev/worker),
# so its ELF requires no GLIBC symbol version newer than 2.27. Steps:
#   - validate the AlmaLinux 8 glibc 2.28 sysroot and probe the wrapper's link path;
#   - stage the compiler bootstrap closure via tools/stage-bootstrap-ws.sh
#     (tools/bootstrap-members.txt) and build blood.drive.main directly with the seed in Release (no --dev):
#     LLVM -O3, x86-64-v3 (linux-x86_64) or generic (linux-arm64), no DT_RELR, BLOOD_OBJ_CACHE=0, BLOOD_JOBS (2), plus optional ThinLTO (and PGO on linux-x86_64);
#   - build the sealed std-store with the new compiler (blood build --std-store);
#   - build Release bdev.main (blood-dev) with the new compiler in a minimal workspace and separate
#     store using the same AlmaLinux 8 sysroot wrapper, and strip it;
#   - package the flat layout blood + blood-dev + std-store/ + share/ (0755 directories, 0644 files) +
#     LICENSE + README.md + THIRD-PARTY-NOTICES.md + UNICODE-LICENSE.txt into blood-<version>-<target>.tar.gz (sorted members, 0/0 owners,
#     pax timestamps, gzip -n);
#   - gate the archive with blood-dev release-check --strict --max-glibc 2.27 (plus --aarch64-sysroot on linux-arm64), the single
#     source for the numeric GLIBC ceiling, DT_RELR/GLIBC_ABI_DT_RELR rejection and fail-closed
#     dynamic-ELF version checks on both blood and blood-dev;
#   - write SHA256SUMS.txt and smoke-run the extracted blood and blood-dev.
#
# Environment:
#   BLOOD_CLANG        clang to use (default: clang); needs ld.bfd for native non-LTO (or ld.lld for ThinLTO or linux-arm64 cross builds).
#   BLOOD_RELEASE_LTO  'off' (default) or 'thin' (links via ld.lld; emits x86-64-v3 note on native linux-x86_64 only).
#   BLOOD_RELEASE_PGO  '0' (default) or '1' (instrument, train on staged check ., rebuild;
#                      needs llvm-profdata and clang's libclang_rt.profile runtime; unsupported on linux-arm64 cross builds).
#   BLOOD_RELEASE_PROFDATA  optional pre-recorded merged .profdata file to reuse when BLOOD_RELEASE_PGO=1,
#                      skipping instrumented training.
#   BLOOD_RELEASE_PROFDATA_OUT  optional output path where the merged .profdata is copied before cleanup
#                      when BLOOD_RELEASE_PGO=1.
#   BLOOD_JOBS         compiler jobs (default: 2; keeps peak RAM under ~8 GiB).
#   BLOOD_KEEP_WORK    1 keeps the work directory and prints its path.
#   BLOOD_PREV_SIGS_DIR  previous API signature directory passed to stage-compiler-share.sh as --prev-dir.
#   BLOOD_REQUIRE_UPGRADE  '0' (default) or '1'; passes --require-upgrade to stage-compiler-share.sh.
#   BLOOD_META_OUT     directory for UPGRADE.md, api-diff.txt and api-sigs.tar.gz (optional; omitted when empty).
#   BLOOD_AARCH64_RUN_SYSROOT  aarch64 glibc 2.29+ sysroot for qemu-aarch64 during linux-arm64
#                      std-store sealing (default: /usr/aarch64-linux-gnu from libc6-arm64-cross;
#                      needs addchdir_np for llvm-ar cwd and must not shadow host /bin/sh or clang).
#   BLOOD_HOST_BLOOD   optional same-version host x86_64 blood binary used to cross-compile
#                      blood-dev natively for linux-arm64 instead of running under qemu-aarch64.
#   BLOOD_HOST_BDEV    optional host x86_64 blood-dev binary passed to stage-compiler-share.sh
#                      for linux-arm64 instead of running the aarch64 blood-dev under qemu-aarch64.
#   SOURCE_DATE_EPOCH  mtime of every file: canonical decimal integer in 0..8589934591
#                      (ustar mtime limit enforced by stage-compiler-share.sh; default: 0).
#
# Zero Python. POSIX sh.
set -eu
LC_ALL=C
TZ=UTC
export LC_ALL TZ
umask 022

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

work=
keep=${BLOOD_KEEP_WORK:-0}
die() {
    printf 'build-linux-compiler-release: %s\n' "$*" >&2
    keep=1
    exit 2
}

cleanup() {
    status=$?
    if [ -n "$work" ] && [ -d "$work" ]; then
        chmod -R u+rwX "$work" 2>/dev/null || :
        if [ "$keep" = 1 ]; then
            printf 'build-linux-compiler-release: work directory kept at %s\n' "$work" >&2
        else
            rm -rf "$work"
        fi
    fi
    exit "$status"
}
trap cleanup EXIT HUP INT TERM

target=linux-x86_64
while [ $# -gt 0 ]; do
    case $1 in
        -h | --help)
            usage
            exit 0
            ;;
        --target)
            [ $# -ge 2 ] || die "--target requires a value (linux-x86_64 or linux-arm64)"
            target=$2
            shift 2
            ;;
        --target=*)
            target=${1#--target=}
            shift
            ;;
        --)
            shift
            break
            ;;
        -*)
            die "unknown option: $1"
            ;;
        *)
            break
            ;;
    esac
done
[ $# -eq 3 ] || {
    usage >&2
    exit 2
}
case $target in
    linux-x86_64)
        cross=0
        target_triple=x86_64-unknown-linux-gnu
        gcc_triple=x86_64-redhat-linux
        blood_cpu=x86-64-v3
        ;;
    linux-arm64)
        cross=1
        target_triple=aarch64-unknown-linux-gnu
        gcc_triple=aarch64-redhat-linux
        blood_cpu=generic
        ;;
    *)
        die "unsupported --target '$target' (expected linux-x86_64 or linux-arm64)"
        ;;
esac

seed=$1
sysroot=$2
out=$3
max_glibc=2.27

release_lto=${BLOOD_RELEASE_LTO:-off}
case $release_lto in
    off | thin) ;;
    *) die "BLOOD_RELEASE_LTO must be 'off' or 'thin': '$release_lto'" ;;
esac
release_pgo=${BLOOD_RELEASE_PGO:-0}
case $release_pgo in
    0 | 1) ;;
    *) die "BLOOD_RELEASE_PGO must be '0' or '1': '$release_pgo'" ;;
esac
if [ "$cross" = 1 ] && [ "$release_pgo" = 1 ]; then
    die "BLOOD_RELEASE_PGO=1 is not supported when cross-compiling $target"
fi
require_upgrade=${BLOOD_REQUIRE_UPGRADE:-0}
case $require_upgrade in
    0 | 1) ;;
    *) die "BLOOD_REQUIRE_UPGRADE must be '0' or '1': '$require_upgrade'" ;;
esac
epoch=${SOURCE_DATE_EPOCH:-0}
case $epoch in
    0) ;;
    '' | 0* | *[!0-9]*) die "SOURCE_DATE_EPOCH must be a canonical non-negative integer (no leading zeros): '$epoch'" ;;
esac
# Cap at 8589934591 (2^33 - 1, ustar's 11-octal-digit mtime limit), matching stage-compiler-share.sh.
if [ "${#epoch}" -gt 10 ] || ! awk -v e="$epoch" 'BEGIN { exit (e + 0 <= 8589934591) ? 0 : 1 }'; then
    die "SOURCE_DATE_EPOCH must be at most 8589934591 (ustar mtime limit): '$epoch'"
fi
nl='
'
cr=$(printf '\r')

strip_trailing_slash() {
    _sts=$1
    case $_sts in
        *"$nl"* | *"$cr"*) die "path contains a newline or carriage return" ;;
    esac
    while :; do
        case $_sts in
            /) break ;;
            */) _sts=${_sts%/} ;;
            *) break ;;
        esac
    done
    printf '%s\n' "$_sts"
}

assert_no_symlink_components() {
    _ansc=$1
    _ansc_abs=0
    case $_ansc in
        /*) _ansc_abs=1; _ansc_rest=${_ansc#/} ;;
        *) _ansc_rest=$_ansc ;;
    esac
    _ansc_prefix=
    while :; do
        case $_ansc_rest in
            */*) ;;
            *) break ;;
        esac
        _ansc_comp=${_ansc_rest%%/*}
        _ansc_rest=${_ansc_rest#*/}
        [ -n "$_ansc_comp" ] || continue
        if [ "$_ansc_abs" = 1 ]; then
            _ansc_prefix="$_ansc_prefix/$_ansc_comp"
        elif [ -z "$_ansc_prefix" ]; then
            _ansc_prefix=$_ansc_comp
        else
            _ansc_prefix="$_ansc_prefix/$_ansc_comp"
        fi
        if [ -L "$_ansc_prefix" ]; then
            die "refusing symlinked path component: $_ansc_prefix (for $_ansc)"
        fi
    done
}

prev_sigs_dir=${BLOOD_PREV_SIGS_DIR:-}
if [ -n "$prev_sigs_dir" ]; then
    prev_sigs_dir=$(strip_trailing_slash "$prev_sigs_dir")
    assert_no_symlink_components "$prev_sigs_dir"
    if [ -L "$prev_sigs_dir" ]; then
        die "BLOOD_PREV_SIGS_DIR must not be a symlink: '$prev_sigs_dir'"
    fi
    if [ ! -d "$prev_sigs_dir" ]; then
        die "BLOOD_PREV_SIGS_DIR must be an existing directory: '$prev_sigs_dir'"
    fi
    case $prev_sigs_dir in
        /*) prev_sigs_dir=$(CDPATH='' cd -P -- "$prev_sigs_dir" && pwd -P) ;;
        *) prev_sigs_dir=$(CDPATH='' cd -P -- "./$prev_sigs_dir" && pwd -P) ;;
    esac || die "cannot resolve BLOOD_PREV_SIGS_DIR: '$BLOOD_PREV_SIGS_DIR'"
fi
meta_out=${BLOOD_META_OUT:-}
if [ -n "$meta_out" ]; then
    meta_out=$(strip_trailing_slash "$meta_out")
    assert_no_symlink_components "$meta_out"
    if [ -L "$meta_out" ]; then
        die "BLOOD_META_OUT must not be a symlink: '$meta_out'"
    fi
    mkdir -p -- "$meta_out" || die "cannot create $meta_out"
    case $meta_out in
        /*) meta_out=$(CDPATH='' cd -P -- "$meta_out" && pwd -P) ;;
        *) meta_out=$(CDPATH='' cd -P -- "./$meta_out" && pwd -P) ;;
    esac || die "cannot resolve BLOOD_META_OUT: '$BLOOD_META_OUT'"
fi
profdata_in=${BLOOD_RELEASE_PROFDATA:-}
if [ -n "$profdata_in" ]; then
    [ "$release_pgo" = 1 ] || die "BLOOD_RELEASE_PROFDATA requires BLOOD_RELEASE_PGO=1"
    case $profdata_in in
        */) die "BLOOD_RELEASE_PROFDATA must be a file path, not a directory: '$profdata_in'" ;;
    esac
    profdata_in=$(strip_trailing_slash "$profdata_in")
    assert_no_symlink_components "$profdata_in"
    [ ! -L "$profdata_in" ] || die "BLOOD_RELEASE_PROFDATA must not be a symlink: '$profdata_in'"
    [ -f "$profdata_in" ] && [ -s "$profdata_in" ] || die "BLOOD_RELEASE_PROFDATA must be a non-empty regular file: '$profdata_in'"
    _pdir=$(dirname -- "$profdata_in")
    _pbase=$(basename -- "$profdata_in")
    case $_pdir in
        /*) _pdir=$(CDPATH='' cd -P -- "$_pdir" && pwd -P) ;;
        *) _pdir=$(CDPATH='' cd -P -- "./$_pdir" && pwd -P) ;;
    esac || die "cannot resolve BLOOD_RELEASE_PROFDATA: '$BLOOD_RELEASE_PROFDATA'"
    if [ "$_pdir" = / ]; then profdata_in=/$_pbase; else profdata_in=$_pdir/$_pbase; fi
fi
profdata_out=${BLOOD_RELEASE_PROFDATA_OUT:-}
if [ -n "$profdata_out" ]; then
    [ "$release_pgo" = 1 ] || die "BLOOD_RELEASE_PROFDATA_OUT requires BLOOD_RELEASE_PGO=1"
    case $profdata_out in
        */) die "BLOOD_RELEASE_PROFDATA_OUT must be a file path, not a directory: '$profdata_out'" ;;
    esac
    case "/$profdata_out/" in
        */../*) die "BLOOD_RELEASE_PROFDATA_OUT must not contain '..': '$BLOOD_RELEASE_PROFDATA_OUT'" ;;
    esac
    profdata_out=$(strip_trailing_slash "$profdata_out")
    assert_no_symlink_components "$profdata_out"
    _odir=$(dirname -- "$profdata_out")
    _obase=$(basename -- "$profdata_out")
    case $_obase in
        . | ..) die "BLOOD_RELEASE_PROFDATA_OUT must be a file path, not a directory: '$BLOOD_RELEASE_PROFDATA_OUT'" ;;
    esac
    mkdir -p -- "$_odir" || die "cannot create output directory for BLOOD_RELEASE_PROFDATA_OUT: '$_odir'"
    case $_odir in
        /*) _odir=$(CDPATH='' cd -P -- "$_odir" && pwd -P) ;;
        *) _odir=$(CDPATH='' cd -P -- "./$_odir" && pwd -P) ;;
    esac || die "cannot resolve BLOOD_RELEASE_PROFDATA_OUT: '$BLOOD_RELEASE_PROFDATA_OUT'"
    if [ "$_odir" = / ]; then profdata_out=/$_obase; else profdata_out=$_odir/$_obase; fi
    [ ! -L "$profdata_out" ] || die "BLOOD_RELEASE_PROFDATA_OUT must not be a symlink: '$profdata_out'"
    [ ! -e "$profdata_out" ] || [ -f "$profdata_out" ] || die "BLOOD_RELEASE_PROFDATA_OUT must be a regular file path: '$profdata_out'"
fi

root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd) || die "cannot locate the repository root"
version_file=$root/compiler/ir/version.blood
for f in compiler/ir/version.blood apps/bdev/package.blood pkg/binfmt/package.blood pkg/tar/package.blood tools/smoke-linux-compiler-release.sh tools/linux-glibc228-compat.c; do
    [ -f "$root/$f" ] || die "missing $f"
done
for f in tools/bootstrap-members.txt tools/stage-bootstrap-ws.sh tools/stage-compiler-share.sh; do
    [ -f "$root/$f" ] || die "missing $f"
done

version_part() { # MAJOR|MINOR|PATCH
    awk -v part="$1" '
        $1 == "pub" && $2 == "const" && $3 == "BLOOD_VERSION_" part ":" {
            v = $6
            sub(/u16$/, "", v)
            print v
            found++
        }
        END { exit found == 1 ? 0 : 1 }
    ' "$version_file"
}
major=$(version_part MAJOR) || die "compiler/ir/version.blood must declare one BLOOD_VERSION_MAJOR"
minor=$(version_part MINOR) || die "compiler/ir/version.blood must declare one BLOOD_VERSION_MINOR"
patch=$(version_part PATCH) || die "compiler/ir/version.blood must declare one BLOOD_VERSION_PATCH"
for part in "$major" "$minor" "$patch"; do
    case $part in
        '' | *[!0-9]*) die "compiler version part is not decimal digits: '$part'" ;;
    esac
done
version="$major.$minor.$patch"

case $seed in
    */*) ;;
    *) seed=$(command -v "$seed" 2>/dev/null) || die "no blood seed compiler named '$seed' on PATH" ;;
esac
[ -x "$seed" ] || die "the seed compiler is not executable: $seed"
case $seed in
    /*) ;;
    *) seed=$(CDPATH='' cd "$(dirname "$seed")" && pwd)/$(basename "$seed") || die "cannot resolve seed path" ;;
esac
seed_version=$("$seed" --version 2>&1 | head -n 1) ||
    die "the seed compiler cannot run on this host"
case $seed_version in
    'blood '*) ;;
    *) die "the seed compiler --version did not start with 'blood ': $seed_version" ;;
esac

[ -d "$sysroot" ] || die "no such AlmaLinux 8 sysroot directory: $sysroot"
sysroot=$(CDPATH='' cd "$sysroot" && pwd) || die "cannot enter sysroot: $sysroot"
[ -f "$sysroot/usr/lib64/libc.so" ] || die "sysroot is missing usr/lib64/libc.so linker script"
[ -f "$sysroot/usr/lib64/libc.so.6" ] || die "sysroot is missing usr/lib64/libc.so.6"
libc_target=$(readlink "$sysroot/usr/lib64/libc.so.6" 2>/dev/null || true)
case $libc_target in
    libc-2.28.so) ;;
    *) die "sysroot libc.so.6 points at '${libc_target:-a regular file}', not libc-2.28.so" ;;
esac
[ -f "$sysroot/usr/lib64/crt1.o" ] || die "sysroot is missing usr/lib64/crt1.o"
gcc_dir=
for d in "$sysroot"/usr/lib/gcc/"$gcc_triple"/*; do
    if [ -d "$d" ] && [ -f "$d/crtbegin.o" ]; then gcc_dir=$d; fi
done
[ -n "$gcc_dir" ] || die "sysroot has no GCC toolchain directory with crtbegin.o (expected usr/lib/gcc/$gcc_triple/8)"

clang_cmd=${BLOOD_CLANG:-clang}
clang=$(command -v "$clang_cmd" 2>/dev/null) || die "clang not found: $clang_cmd (set BLOOD_CLANG)"
case $clang in
    /*) ;;
    *) clang=$(CDPATH='' cd "$(dirname "$clang")" && pwd)/$(basename "$clang") ;;
esac
[ -x "$clang" ] || die "clang is not executable: $clang"
clang_version=$("$clang" --version 2>/dev/null | head -n 1) || die "cannot run $clang --version"
clang_major=$(printf '%s\n' "$clang_version" | sed -n 's/.*clang version \([0-9][0-9]*\).*/\1/p' | head -n 1)
[ -n "$clang_major" ] || die "cannot read the clang major version from: $clang_version"
[ "$clang_major" -ge 16 ] || die "Blood needs Clang 16+, found: $clang_version"

need() {
    command -v "$1" >/dev/null 2>&1 || die "missing $1; $2"
}
need tar "install tar"
need gzip "install gzip"
need readelf "install binutils"
need objdump "install binutils"
if [ "$cross" = 1 ]; then
    strip_cmd=
    for c in "llvm-strip-$clang_major" llvm-strip aarch64-linux-gnu-strip; do
        if command -v "$c" >/dev/null 2>&1; then
            strip_cmd=$(command -v "$c")
            break
        fi
    done
    [ -n "$strip_cmd" ] || die "missing llvm-strip or aarch64-linux-gnu-strip; install llvm or binutils-aarch64-linux-gnu"
    qemu_arm=
    for c in qemu-aarch64 qemu-aarch64-static; do
        if command -v "$c" >/dev/null 2>&1; then
            qemu_arm=$(command -v "$c")
            break
        fi
    done
    [ -n "$qemu_arm" ] || die "missing qemu-aarch64; install qemu-user"
    run_sysroot=${BLOOD_AARCH64_RUN_SYSROOT:-/usr/aarch64-linux-gnu}
    [ -e "$run_sysroot/lib/ld-linux-aarch64.so.1" ] && [ -e "$run_sysroot/lib/libc.so.6" ] ||
        die "missing aarch64 runtime sysroot at $run_sysroot; install libc6-arm64-cross or set BLOOD_AARCH64_RUN_SYSROOT"
    run_sysroot=$(CDPATH='' cd "$run_sysroot" && pwd) || die "cannot enter BLOOD_AARCH64_RUN_SYSROOT: $run_sysroot"
    host_blood=${BLOOD_HOST_BLOOD:-}
    if [ -n "$host_blood" ]; then
        [ -f "$host_blood" ] && [ ! -L "$host_blood" ] && [ -x "$host_blood" ] || die "BLOOD_HOST_BLOOD is not an executable regular file: $host_blood"
        case $host_blood in
            /*) ;;
            *) host_blood=$(CDPATH='' cd "$(dirname "$host_blood")" && pwd)/$(basename "$host_blood") || die "cannot resolve BLOOD_HOST_BLOOD" ;;
        esac
        hb_raw=$("$host_blood" --version 2>&1) || die "BLOOD_HOST_BLOOD --version failed"
        hb_ver=$(printf '%s\n' "$hb_raw" | head -n 1)
        case $hb_ver in
            "blood $version "* | "blood $version") ;;
            *) die "BLOOD_HOST_BLOOD printed '$hb_ver', expected blood $version ..." ;;
        esac
    fi
    host_bdev=${BLOOD_HOST_BDEV:-}
    if [ -n "$host_bdev" ]; then
        [ -f "$host_bdev" ] && [ ! -L "$host_bdev" ] && [ -x "$host_bdev" ] || die "BLOOD_HOST_BDEV is not an executable regular file: $host_bdev"
        case $host_bdev in
            /*) ;;
            *) host_bdev=$(CDPATH='' cd "$(dirname "$host_bdev")" && pwd)/$(basename "$host_bdev") || die "cannot resolve BLOOD_HOST_BDEV" ;;
        esac
        hd_raw=$("$host_bdev" --version 2>&1) || die "BLOOD_HOST_BDEV --version failed"
        hd_ver=$(printf '%s\n' "$hd_raw" | head -n 1)
        case $hd_ver in
            'bdev '* | 'blood-dev '*) ;;
            *) die "BLOOD_HOST_BDEV printed '$hd_ver', expected bdev ... or blood-dev ..." ;;
        esac
    fi
else
    need strip "install binutils"
    strip_cmd=strip
    qemu_arm=
    run_sysroot=
    host_blood=
    host_bdev=
fi
need strings "install binutils"
need file "install file"
use_lld=0
lld=
if [ "$release_lto" = thin ] || [ "$cross" = 1 ]; then
    use_lld=1
    if command -v "ld.lld-$clang_major" >/dev/null 2>&1; then
        lld=$(command -v "ld.lld-$clang_major")
    elif command -v ld.lld >/dev/null 2>&1; then
        lld=$(command -v ld.lld)
    else
        need ld.lld "install lld"
    fi
    case $lld in
        /*) ;;
        *) lld=$(CDPATH='' cd "$(dirname "$lld")" && pwd)/$(basename "$lld") ;;
    esac
    [ -x "$lld" ] || die "ld.lld is not executable: $lld"
    lld_version=$("$lld" --version 2>/dev/null | head -n 1 || true)
else
    need ld.bfd "install GNU binutils"
fi
llvm_profdata=
if [ "$release_pgo" = 1 ]; then
    if command -v "llvm-profdata-$clang_major" >/dev/null 2>&1; then
        llvm_profdata=$(command -v "llvm-profdata-$clang_major")
    elif command -v llvm-profdata >/dev/null 2>&1; then
        llvm_profdata=$(command -v llvm-profdata)
    else
        need llvm-profdata "install llvm"
    fi
    case $llvm_profdata in
        /*) ;;
        *) llvm_profdata=$(CDPATH='' cd "$(dirname "$llvm_profdata")" && pwd)/$(basename "$llvm_profdata") ;;
    esac
    [ -x "$llvm_profdata" ] || die "llvm-profdata is not executable: $llvm_profdata"
    profdata_version=$("$llvm_profdata" --version 2>/dev/null | head -n 1 || true)
fi
need readlink "install coreutils"
need mktemp "install coreutils"
if command -v sha256sum >/dev/null 2>&1; then
    sha256=sha256sum
elif command -v shasum >/dev/null 2>&1; then
    sha256='shasum -a 256'
else
    die "missing sha256sum or shasum; install coreutils"
fi
sha256_file() {
    # shellcheck disable=SC2086
    $sha256 "$1" | awk '{ print $1 }'
}

jobs=${BLOOD_JOBS:-2}
case $jobs in
    '' | *[!0-9]*) die "BLOOD_JOBS must be a positive integer: '$jobs'" ;;
esac
[ "$jobs" -ge 1 ] || die "BLOOD_JOBS must be a positive integer: '$jobs'"

mkdir -p "$out" || die "cannot create output directory: $out"
out=$(CDPATH='' cd "$out" && pwd) || die "cannot enter output directory: $out"
tmpbase=${TMPDIR:-/tmp}
tmpbase=$(strip_trailing_slash "$tmpbase")
[ -d "$tmpbase" ] || die "TMPDIR is not a directory: $tmpbase"
case $tmpbase in
    /*) tmpbase=$(CDPATH='' cd -P -- "$tmpbase" && pwd -P) ;;
    *) tmpbase=$(CDPATH='' cd -P -- "./$tmpbase" && pwd -P) ;;
esac || die "cannot resolve TMPDIR: '$tmpbase'"
# A fixed name: the folder's path is part of every object's cache key, and link-time optimization follows the names.
if [ "$tmpbase" = / ]; then work_target=/blood-compiler-release; else work_target=$tmpbase/blood-compiler-release; fi
mkdir -m 0700 -- "$work_target" || die "cannot create $work_target (another build, or a kept work directory from BLOOD_KEEP_WORK=1 or a prior failure?)"
work=$work_target
mkdir -p "$work/bin" "$work/cc" "$work/logs" "$work/logs/cc-flags" "$work/home" "$work/tmp" || die "cannot populate work directory"

# Stage only the compiler bootstrap closure so unrelated pkg/* or apps/* changes cannot break
# the pinned seed build. blood-dev and release docs are copied from $root below.
sh "$root/tools/stage-bootstrap-ws.sh" "$work/src" "$root" || die "cannot stage bootstrap workspace"

compat_src=$root/tools/linux-glibc228-compat.c
compat_obj=$work/cc/linux-glibc228-compat.o
if ! "$clang" --target="$target_triple" --sysroot="$sysroot" --gcc-toolchain="$sysroot/usr" \
    -O2 -fPIC -fvisibility=hidden -fno-stack-protector -std=gnu11 -Wall -Wextra -c "$compat_src" -o "$compat_obj" \
    > "$work/logs/compat-build.log" 2>&1; then
    cat "$work/logs/compat-build.log" >&2
    die "cannot compile tools/linux-glibc228-compat.c against the sysroot"
fi

isa_obj=
isa_lds=
if [ "$use_lld" = 1 ] && [ "$cross" = 0 ]; then
    # ld.lld ignores -z x86-64-v3 and drops GNU_PROPERTY_X86_ISA_1_NEEDED from input
    # .note.gnu.property sections. Place the note in a custom input section and map it into the
    # output .note.gnu.property via INSERT AFTER so ld.lld emits both PT_GNU_PROPERTY and PT_NOTE.
    isa_src=$work/cc/isa-x86-64-v3.S
    isa_obj=$work/cc/isa-x86-64-v3.o
    isa_lds=$work/cc/isa-x86-64-v3.lds
    cat > "$isa_src" <<'ISA_ASM' || die "cannot write x86-64-v3 property note assembly"
.section .note.blood.isa,"a",@note
.p2align 3
.long 4          /* n_namesz: "GNU\0" */
.long 16         /* n_descsz: one 8-byte-padded GNU property */
.long 5          /* NT_GNU_PROPERTY_TYPE_0 */
.asciz "GNU"
.long 0xc0008002 /* GNU_PROPERTY_X86_ISA_1_NEEDED */
.long 4          /* pr_datasz */
.long 0x4        /* GNU_PROPERTY_X86_ISA_1_V3 */
.long 0          /* 8-byte alignment padding */
.section .note.GNU-stack,"",@progbits
ISA_ASM
    if ! "$clang" --target=x86_64-unknown-linux-gnu -c "$isa_src" -o "$isa_obj" \
        > "$work/logs/isa-note-build.log" 2>&1; then
        cat "$work/logs/isa-note-build.log" >&2
        die "cannot assemble x86-64-v3 GNU property note"
    fi
    cat > "$isa_lds" <<'ISA_LDS' || die "cannot write x86-64-v3 property note linker script"
SECTIONS {
  .note.gnu.property : ALIGN(8) { KEEP(*(.note.blood.isa)) }
} INSERT AFTER .note.ABI-tag;
ISA_LDS
fi

export BLOOD_RELEASE_CLANG=$clang BLOOD_RELEASE_SYSROOT=$sysroot BLOOD_RELEASE_COMPAT=$compat_obj
export BLOOD_RELEASE_USE_LLD="$use_lld" BLOOD_RELEASE_LLD="$lld"
export BLOOD_RELEASE_ISA_OBJ="$isa_obj" BLOOD_RELEASE_ISA_LDS="$isa_lds"
export BLOOD_RELEASE_FLAG_DIR="$work/logs/cc-flags"
if [ "$cross" = 1 ]; then
    export BLOOD_RELEASE_TARGET="$target_triple"
else
    export BLOOD_RELEASE_TARGET=""
fi
# link_cc_is_clang matches the driver basename; name the wrapper 'clang' when LTO, PGO or the
# linux-arm64 cross build needs it, so none of those is silently dropped.
if [ "$release_lto" = thin ] || [ "$release_pgo" = 1 ] || [ "$cross" = 1 ]; then
    wrapper=$work/cc/clang
else
    wrapper=$work/cc/b2cc
fi
cat > "$wrapper" <<'WRAPPER' || die "cannot write compiler wrapper"
#!/bin/sh
# generated by tools/build-linux-compiler-release.sh
set -eu
real=$BLOOD_RELEASE_CLANG
sysroot=$BLOOD_RELEASE_SYSROOT
compat=$BLOOD_RELEASE_COMPAT
probe_v=0
probe_only=1
skip_next=0
for a in "$@"; do
  if [ "$skip_next" = 1 ]; then
    skip_next=0
    continue
  fi
  case $a in
    --version|-dumpmachine|-print-*|-###) exec "$real" "$@" ;;
    -v) probe_v=1 ;;
    --target=*) ;;
    --target|-target) skip_next=1 ;;
    *) probe_only=0 ;;
  esac
done
# Forward standalone `-v` (with optional target) for Clang default-config probes without appending
# link objects; verbose compiles and links still take the sysroot branches below.
if [ "$probe_v" = 1 ] && [ "$probe_only" = 1 ]; then
  exec "$real" "$@"
fi
if [ -n "${BLOOD_RELEASE_FLAG_DIR:-}" ]; then
  for a in "$@"; do
    case $a in
      -flto=thin) [ -e "$BLOOD_RELEASE_FLAG_DIR/lto-thin" ] || : > "$BLOOD_RELEASE_FLAG_DIR/lto-thin" ;;
      -fprofile-generate*) [ -e "$BLOOD_RELEASE_FLAG_DIR/pgo-gen" ] || : > "$BLOOD_RELEASE_FLAG_DIR/pgo-gen" ;;
      -fprofile-use=*) [ -e "$BLOOD_RELEASE_FLAG_DIR/pgo-use" ] || : > "$BLOOD_RELEASE_FLAG_DIR/pgo-use" ;;
    esac
  done
fi
compile=0
shared=0
for a in "$@"; do
  case $a in
    -c|-S|-M|-MM|-E) compile=1 ;;
    -shared) shared=1 ;;
  esac
done
if [ -n "${BLOOD_RELEASE_TARGET:-}" ]; then
  has_target=0
  for a in "$@"; do
    case $a in
      --target|--target=*|-target) has_target=1; break ;;
    esac
  done
  if [ "$has_target" = 0 ]; then
    set -- --target="$BLOOD_RELEASE_TARGET" "$@"
  fi
fi
if [ "$compile" = 1 ]; then
  exec "$real" --sysroot="$sysroot" --gcc-toolchain="$sysroot/usr" "$@"
fi
# Emit a deterministic NT_GNU_BUILD_ID on executables (overriding -Wl,--build-id=none) so
# compiler image identity survives patchelf and strip without breaking B2 == B3 determinism.
if [ "$shared" = 0 ]; then
  set -- "$@" -Wl,--build-id=sha1
fi
if [ "${BLOOD_RELEASE_USE_LLD:-0}" = 1 ]; then
  n=$#; i=0
  while [ $i -lt $n ]; do
    a=$1; shift
    case $a in
      -fuse-ld=*|--ld-path=*) ;;
      *) set -- "$@" "$a" ;;
    esac
    i=$((i+1))
  done
  # Shared libraries have no .note.ABI-tag for the executable ISA linker script.
  if [ "$shared" = 0 ] && [ -n "${BLOOD_RELEASE_ISA_OBJ:-}" ]; then
    exec "$real" --sysroot="$sysroot" --gcc-toolchain="$sysroot/usr" \
      --ld-path="$BLOOD_RELEASE_LLD" \
      -Wl,--wrap=posix_spawn_file_actions_addchdir_np \
      "$@" "$compat" "$BLOOD_RELEASE_ISA_OBJ" -Wl,-T,"$BLOOD_RELEASE_ISA_LDS" \
      -Wl,-z,nopack-relative-relocs -ldl -lpthread
  fi
  exec "$real" --sysroot="$sysroot" --gcc-toolchain="$sysroot/usr" \
    --ld-path="$BLOOD_RELEASE_LLD" \
    -Wl,--wrap=posix_spawn_file_actions_addchdir_np \
    "$@" "$compat" \
    -Wl,-z,nopack-relative-relocs -ldl -lpthread
fi
n=$#; i=0
while [ $i -lt $n ]; do
  a=$1; shift
  case $a in
    -fuse-ld=*|--ld-path=*|-Wl,--icf=safe|-Wl,--no-dependent-libraries|-Wl,--undefined-version) ;;
    *) set -- "$@" "$a" ;;
  esac
  i=$((i+1))
done
exec "$real" --sysroot="$sysroot" --gcc-toolchain="$sysroot/usr" -fuse-ld=bfd \
  -Wl,-z,x86-64-v3 \
  -Wl,--wrap=posix_spawn_file_actions_addchdir_np \
  "$@" -Wl,-z,nopack-relative-relocs "$compat" -ldl -lpthread
WRAPPER
chmod 0755 "$wrapper"

unset BLOOD_QUERY_V2 B2_QUERY_V2 BLOOD_DB BLOOD_LTO BLOOD_NO_LTO BLOOD_RELEASE_CC BLOOD_CPU B2_CPU B2_NO_RELR BLOOD_STD_STORE B2_STD_STORE BLOOD_OBJ_CACHE B2_CC BLOOD_CC BLOOD_DEV_CC BLOOD_JOBS B2_JOBS 2>/dev/null || true
unset BLOOD_PGO_GENERATE BLOOD_PGO_USE BLOOD_DIRECT_LD BLOOD_NO_RELR LLVM_PROFILE_FILE 2>/dev/null || true
unset B2_LTO B2_NO_LTO B2_PGO_GENERATE B2_PGO_USE B2_RELEASE_CC B2_DIRECT_LD 2>/dev/null || true
unset BLOOD_HOST_BLOOD BLOOD_HOST_BDEV BLOOD_AARCH64_RUN_SYSROOT 2>/dev/null || true
unset BLOOD_VERIFY BLOOD_STD_SNAPSHOT BLOOD_LLVM_BIN BLOOD_LIBLLVM BLOOD_LLVM_DLL XDG_CACHE_HOME XDG_STATE_HOME 2>/dev/null || true
export HOME="$work/home" TMPDIR="$work/tmp"
export BLOOD_CALLS=off BLOOD_STD_STORE=0 BLOOD_OBJ_CACHE=0
export BLOOD_CC="$wrapper" BLOOD_JOBS="$jobs"
# Disable direct ld.lld dispatch so a wrapper named 'clang' is never bypassed on non-LTO links (e.g. blood-dev).
export BLOOD_CPU="$blood_cpu" BLOOD_NO_RELR=1 BLOOD_DIRECT_LD=0

run_target() {
    if [ "$cross" = 1 ]; then
        "$qemu_arm" -L "$run_sysroot" "$@"
    else
        "$@"
    fi
}

run_target_clean() {
    if [ "$cross" = 1 ]; then
        env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" "$qemu_arm" -L "$run_sysroot" "$@"
    else
        env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" "$@"
    fi
}

printf 'build-linux-compiler-release: blood %s %s\n' "$version" "$target"
printf '  seed       %s (%s, sha256 %s)\n' "$seed" "$seed_version" "$(sha256_file "$seed")"
printf '  clang      %s (%s)\n' "$clang" "$clang_version"
if [ "$use_lld" = 1 ]; then
    printf '  linker     %s (%s)\n' "$lld" "${lld_version:-lld}"
else
    printf '  linker     ld.bfd\n'
fi
printf '  lto        %s\n' "$release_lto"
printf '  pgo        %s\n' "$release_pgo"
if [ "$release_pgo" = 1 ]; then
    printf '  profdata   %s (%s)\n' "$llvm_profdata" "${profdata_version:-llvm-profdata}"
fi
printf '  sysroot    %s (glibc 2.28, gcc %s)\n' "$sysroot" "${gcc_dir#"$sysroot"/}"
if [ "$cross" = 1 ]; then
    printf '  runtime    %s (%s)\n' "$run_sysroot" "$qemu_arm"
    printf '  strip      %s\n' "$strip_cmd"
fi
printf '  jobs       %s\n' "$jobs"

printf '%s\n' "  probe      wrapper (lto=$release_lto, pgo=$release_pgo) + sysroot link"
printf '%s\n' '#include <stdio.h>' 'int main(void) { return 0; }' > "$work/tmp/probe.c"
: > "$work/logs/preflight.log"
if ! "$wrapper" -v >> "$work/logs/preflight.log" 2>&1 || \
   ! "$wrapper" -v --target="$target_triple" >> "$work/logs/preflight.log" 2>&1; then
    tail -n 20 "$work/logs/preflight.log" >&2
    die "wrapper -v default-config probe failed (log: $work/logs/preflight.log)"
fi
probe_lto_flag=
if [ "$release_lto" = thin ]; then
    probe_lto_flag=-flto=thin
fi
if [ "$release_pgo" = 1 ]; then
    mkdir -p "$work/tmp/probe-profraw"
    # shellcheck disable=SC2086
    if ! "$wrapper" --target=x86_64-unknown-linux-gnu -O2 $probe_lto_flag \
        -fprofile-generate="$work/tmp/probe-profraw" \
        "$work/tmp/probe.c" -o "$work/tmp/probe-gen" >> "$work/logs/preflight.log" 2>&1; then
        tail -n 20 "$work/logs/preflight.log" >&2
        die "sysroot PGO-generate probe link failed; ensure libclang-rt-${clang_major}-dev (or libclang-rt-dev) is installed (log: $work/logs/preflight.log)"
    fi
    LLVM_PROFILE_FILE="$work/tmp/probe-profraw/probe-%p-%m.profraw" "$work/tmp/probe-gen" >/dev/null 2>&1 ||
        die "the sysroot PGO-generate probe binary does not run"
    probe_raw=$(find "$work/tmp/probe-profraw" -maxdepth 1 -type f -name '*.profraw' -size +0c | wc -l | tr -d ' ')
    [ "$probe_raw" -ge 1 ] || die "sysroot PGO probe wrote no .profraw file"
    if ! "$llvm_profdata" merge -o "$work/tmp/probe.profdata" "$work/tmp/probe-profraw"/*.profraw >> "$work/logs/preflight.log" 2>&1; then
        tail -n 20 "$work/logs/preflight.log" >&2
        die "sysroot PGO probe llvm-profdata merge failed (log: $work/logs/preflight.log)"
    fi
    # shellcheck disable=SC2086
    if ! "$wrapper" --target=x86_64-unknown-linux-gnu -O2 $probe_lto_flag \
        -fprofile-use="$work/tmp/probe.profdata" \
        -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled -Wno-backend-plugin \
        "$work/tmp/probe.c" -o "$work/tmp/probe" >> "$work/logs/preflight.log" 2>&1; then
        tail -n 20 "$work/logs/preflight.log" >&2
        die "sysroot PGO-use probe link failed (log: $work/logs/preflight.log)"
    fi
    if [ -n "$profdata_in" ]; then
        # shellcheck disable=SC2086
        if ! "$wrapper" --target=x86_64-unknown-linux-gnu -O2 $probe_lto_flag \
            -fprofile-use="$profdata_in" \
            -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled -Wno-backend-plugin \
            "$work/tmp/probe.c" -o "$work/tmp/probe-in" >> "$work/logs/preflight.log" 2>&1; then
            tail -n 20 "$work/logs/preflight.log" >&2
            die "BLOOD_RELEASE_PROFDATA is not a valid indexed LLVM profile for this clang (log: $work/logs/preflight.log)"
        fi
    fi
else
    # shellcheck disable=SC2086
    if ! "$wrapper" --target="$target_triple" $probe_lto_flag \
        "$work/tmp/probe.c" -o "$work/tmp/probe" >> "$work/logs/preflight.log" 2>&1; then
        tail -n 20 "$work/logs/preflight.log" >&2
        die "sysroot probe link failed (log: $work/logs/preflight.log)"
    fi
fi
run_target "$work/tmp/probe" >/dev/null 2>&1 || die "the sysroot probe binary does not run"
if [ "$cross" = 1 ]; then
    "$qemu_arm" -L "$sysroot" "$work/tmp/probe" >/dev/null 2>&1 ||
        die "the sysroot probe binary does not run against the AlmaLinux 8 sysroot"
    file -b "$work/tmp/probe" | grep -q 'ARM aarch64' ||
        die "sysroot probe binary is not ARM aarch64"
else
    readelf -n "$work/tmp/probe" > "$work/tmp/probe.notes" 2>/dev/null || :
    grep -q 'x86-64-v3' "$work/tmp/probe.notes" || die "sysroot probe binary does not declare x86-64-v3"
fi
readelf -d "$work/tmp/probe" > "$work/tmp/probe.dyn" 2>/dev/null || :
if grep -q '(RELR)' "$work/tmp/probe.dyn"; then
    die "sysroot probe binary carries DT_RELR"
fi
readelf -V "$work/tmp/probe" > "$work/tmp/probe.ver" 2>/dev/null || :
if grep -q 'GLIBC_ABI_DT_RELR' "$work/tmp/probe.ver"; then
    die "sysroot probe binary carries GLIBC_ABI_DT_RELR"
fi
printf '%s\n' 'extern int posix_spawn_file_actions_addchdir_np(void *, const char *);' \
    'int blood_probe_so(void) { return posix_spawn_file_actions_addchdir_np(0, "/") != 0; }' > "$work/tmp/probe_so.c"
if ! "$wrapper" -shared -fPIC -Wl,-soname,libprobe.so -Wl,-Bsymbolic -Wl,-z,defs -Wl,-z,noexecstack \
    "$work/tmp/probe_so.c" -o "$work/tmp/probe.so" >> "$work/logs/preflight.log" 2>&1; then
    tail -n 20 "$work/logs/preflight.log" >&2
    die "sysroot shared-library probe link failed (log: $work/logs/preflight.log)"
fi
[ "$cross" = 0 ] || file -b "$work/tmp/probe.so" | grep -q 'ARM aarch64' || die "sysroot shared-library probe is not ARM aarch64"
readelf -d "$work/tmp/probe.so" > "$work/tmp/probe.dyn" 2>/dev/null || die "readelf -d failed on sysroot shared-library probe"
! grep -q '(RELR)' "$work/tmp/probe.dyn" || die "sysroot shared-library probe carries DT_RELR"
readelf -V "$work/tmp/probe.so" > "$work/tmp/probe.ver" 2>/dev/null || die "readelf -V failed on sysroot shared-library probe"
! grep -q 'GLIBC_ABI_DT_RELR' "$work/tmp/probe.ver" || die "sysroot shared-library probe carries GLIBC_ABI_DT_RELR"
readelf -Ws "$work/tmp/probe.so" > "$work/tmp/probe.syms" 2>/dev/null || die "readelf -Ws failed on sysroot shared-library probe"
! grep -q 'UND.*posix_spawn_file_actions_addchdir_np' "$work/tmp/probe.syms" || die "sysroot shared-library probe left posix_spawn_file_actions_addchdir_np unwrapped"
rm -rf "$work/tmp/probe" "$work/tmp/probe-in" "$work/tmp/probe-gen" "$work/tmp/probe.c" "$work/tmp/probe_so.c" "$work/tmp/probe.so" "$work/tmp/probe.profdata" "$work/tmp/probe-profraw" "$work/tmp/probe.notes" "$work/tmp/probe.dyn" "$work/tmp/probe.ver" "$work/tmp/probe.syms"

run_seed_build() {
    _log=$1
    _bin=$2
    _pgo_mode=$3
    _pgo_arg=$4
    rm -f "$work/logs/cc-flags"/*
    (
        unset BLOOD_LTO BLOOD_NO_LTO BLOOD_PGO_GENERATE BLOOD_PGO_USE LLVM_PROFILE_FILE 2>/dev/null || true
        if [ "$release_lto" = thin ]; then export BLOOD_LTO=thin; fi
        case $_pgo_mode in
            gen) export BLOOD_PGO_GENERATE="$_pgo_arg" ;;
            use) export BLOOD_PGO_USE="$_pgo_arg" ;;
            off) ;;
        esac
        if [ "$cross" = 1 ]; then
            exec "$seed" --db "$work/db" build --target "$target_triple" blood.drive.main -o "$_bin"
        fi
        exec "$seed" --db "$work/db" build blood.drive.main -o "$_bin"
    ) > "$_log" 2>&1
}

cd "$work/src" || die "cannot enter staged source"
pgo_summary=off
if [ "$release_pgo" = 1 ] && [ -n "$profdata_in" ]; then
    cp -- "$profdata_in" "$work/blood.profdata" || die "cannot read BLOOD_RELEASE_PROFDATA: $profdata_in"
    pgo_saved=$(sha256_file "$work/blood.profdata")
elif [ "$release_pgo" = 1 ]; then
    rm -rf "$work/profraw" "$work/train-db" "$work/blood.profdata" "$work/bin/blood-pgo-gen"
    mkdir -p "$work/profraw" || die "cannot create PGO profraw directory"
    printf '%s\n' '  pgo-gen    seed builds instrumented Release blood.drive.main'
    if ! run_seed_build "$work/logs/pgo-gen-build.log" "$work/bin/blood-pgo-gen" gen "$work/profraw"; then
        tail -n 40 "$work/logs/pgo-gen-build.log" >&2
        die "seed PGO-generate blood build failed (log: $work/logs/pgo-gen-build.log)"
    fi
    [ -e "$work/logs/cc-flags/pgo-gen" ] || die "BLOOD_PGO_GENERATE did not reach the compiler wrapper"
    if [ "$release_lto" = thin ]; then
        [ -e "$work/logs/cc-flags/lto-thin" ] || die "BLOOD_LTO=thin did not reach the compiler wrapper during PGO-generate"
    fi

    printf '%s\n' '  pgo-train  blood-pgo-gen check . on staged workspace'
    if ! (
        unset BLOOD_LTO BLOOD_NO_LTO BLOOD_PGO_GENERATE BLOOD_PGO_USE 2>/dev/null || true
        export LLVM_PROFILE_FILE="$work/profraw/blood-%p-%m.profraw"
        exec "$work/bin/blood-pgo-gen" --db "$work/train-db" check .
    ) > "$work/logs/pgo-train.log" 2>&1; then
        tail -n 40 "$work/logs/pgo-train.log" >&2
        die "PGO training workload failed (log: $work/logs/pgo-train.log)"
    fi
    profraw_count=$(find "$work/profraw" -maxdepth 1 -type f -name '*.profraw' -size +0c | wc -l | tr -d ' ')
    [ "$profraw_count" -ge 1 ] || die "PGO training produced no non-empty .profraw files in $work/profraw"

    if ! "$llvm_profdata" merge -o "$work/blood.profdata" "$work/profraw"/*.profraw > "$work/logs/pgo-merge.log" 2>&1; then
        cat "$work/logs/pgo-merge.log" >&2
        die "llvm-profdata merge failed (log: $work/logs/pgo-merge.log)"
    fi
    [ -s "$work/blood.profdata" ] || die "llvm-profdata merge produced an empty profile"
fi
if [ "$release_pgo" = 1 ]; then
    if ! "$llvm_profdata" show "$work/blood.profdata" > "$work/logs/pgo-show.log" 2>&1; then
        cat "$work/logs/pgo-show.log" >&2
        die "llvm-profdata show failed (log: $work/logs/pgo-show.log)"
    fi
    cat "$work/logs/pgo-show.log"
    pgo_funcs=$(awk -F': ' '/^Total functions:/ { gsub(/[^0-9]/, "", $2); print $2; exit }' "$work/logs/pgo-show.log")
    pgo_max=$(awk -F': ' '/^Maximum function count:/ { gsub(/[^0-9]/, "", $2); print $2; exit }' "$work/logs/pgo-show.log")
    case ${pgo_funcs:-} in '' | *[!0-9]*) pgo_funcs=0 ;; esac
    case ${pgo_max:-} in '' | *[!0-9]*) pgo_max=0 ;; esac
    [ "$pgo_funcs" -gt 0 ] || die "merged PGO profile has 0 functions (log: $work/logs/pgo-show.log)"
    [ "$pgo_max" -gt 0 ] || die "merged PGO profile has 0 maximum function count (log: $work/logs/pgo-show.log)"
    if [ -n "$profdata_in" ]; then
        pgo_summary="saved profile $pgo_saved ($pgo_funcs functions, max count $pgo_max)"
    else
        pgo_summary="$profraw_count profraw, $pgo_funcs functions, max count $pgo_max"
    fi
    printf '  pgo-merge  %s\n' "$pgo_summary"
    # Recorded from a multi-threaded run, so no two are alike: it's the only build input that can't be recreated.
    if [ -n "$profdata_out" ]; then
        [ ! -L "$profdata_out" ] || die "BLOOD_RELEASE_PROFDATA_OUT must not be a symlink: '$profdata_out'"
        [ ! -e "$profdata_out" ] || [ -f "$profdata_out" ] || die "BLOOD_RELEASE_PROFDATA_OUT must be a regular file path: '$profdata_out'"
        _ptmp=$(mktemp -- "$(dirname -- "$profdata_out")/.blood-profdata.XXXXXX") || die "cannot create temp file for BLOOD_RELEASE_PROFDATA_OUT"
        if ! cp -- "$work/blood.profdata" "$_ptmp" || ! chmod 0644 -- "$_ptmp" || ! mv -f -- "$_ptmp" "$profdata_out"; then
            rm -f -- "$_ptmp"
            die "cannot save the profile to $profdata_out"
        fi
    fi

    printf '%s\n' '  build      seed builds PGO-optimized Release blood.drive.main'
    if ! run_seed_build "$work/logs/compiler-build.log" "$work/bin/blood" use "$work/blood.profdata"; then
        tail -n 40 "$work/logs/compiler-build.log" >&2
        die "seed PGO-use blood build failed (log: $work/logs/compiler-build.log)"
    fi
    [ -e "$work/logs/cc-flags/pgo-use" ] || die "BLOOD_PGO_USE did not reach the compiler wrapper"
    if [ "$release_lto" = thin ]; then
        [ -e "$work/logs/cc-flags/lto-thin" ] || die "BLOOD_LTO=thin did not reach the compiler wrapper"
    fi
    chmod -R u+rwX "$work/train-db" "$work/profraw" 2>/dev/null || :
    rm -rf "$work/bin/blood-pgo-gen" "$work/train-db" "$work/profraw" "$work/blood.profdata" "$work/home/.cache/blood/toolchain/pgo"
else
    printf '%s\n' '  build      seed builds Release blood.drive.main'
    if ! run_seed_build "$work/logs/compiler-build.log" "$work/bin/blood" off ""; then
        tail -n 40 "$work/logs/compiler-build.log" >&2
        die "seed blood build failed (log: $work/logs/compiler-build.log)"
    fi
    if [ "$release_lto" = thin ]; then
        [ -e "$work/logs/cc-flags/lto-thin" ] || die "BLOOD_LTO=thin did not reach the compiler wrapper"
    fi
fi
unset BLOOD_RELEASE_FLAG_DIR 2>/dev/null || true
unset BLOOD_LTO BLOOD_NO_LTO BLOOD_PGO_GENERATE BLOOD_PGO_USE LLVM_PROFILE_FILE 2>/dev/null || true
built_version=$(run_target "$work/bin/blood" --version 2>&1) || die "built blood --version failed"
built_first=$(printf '%s\n' "$built_version" | head -n 1)
printf '%s\n' "$built_version" > "$work/logs/compiler-version.log"
case $built_first in
    "blood $version "* | "blood $version") ;;
    *) die "built compiler --version printed '$built_first', expected blood $version ..." ;;
esac
printf '  compiler   %s\n' "$built_first"

stage=$work/stage
mkdir -p "$stage" || die "cannot create staging directory"
cp "$work/bin/blood" "$stage/blood" || die "cannot stage blood"
chmod 0755 "$stage/blood"
readelf -sW "$stage/blood" > "$work/tmp/blood.syms" 2>/dev/null || die "readelf -sW failed on staged blood"
readelf -SW "$stage/blood" > "$work/tmp/blood.sects" 2>/dev/null || die "readelf -SW failed on staged blood"
if grep -q '__llvm_profile_' "$work/tmp/blood.syms" || grep -q '__llvm_prf_' "$work/tmp/blood.sects"; then
    die "staged blood contains LLVM profile instrumentation"
fi
rm -f "$work/tmp/blood.syms" "$work/tmp/blood.sects"
if ! "$strip_cmd" --strip-all "$stage/blood" > "$work/logs/strip.log" 2>&1; then
    cat "$work/logs/strip.log" >&2
    die "strip failed on the built compiler"
fi
if ! readelf -n "$stage/blood" > "$work/logs/blood-notes.log" 2>&1; then
    cat "$work/logs/blood-notes.log" >&2
    die "readelf -n failed on stripped compiler"
fi
build_id_count=$(awk '/Build ID:/ { n++ } END { print n + 0 }' "$work/logs/blood-notes.log")
[ "$build_id_count" -eq 1 ] || die "stripped compiler expected 1 NT_GNU_BUILD_ID, found $build_id_count"
build_id=$(awk '/Build ID:/ { print $3; exit }' "$work/logs/blood-notes.log")
[ -n "$build_id" ] || die "stripped compiler is missing NT_GNU_BUILD_ID"
printf '  build-id   %s\n' "$build_id"
blood_bytes=$(wc -c < "$stage/blood" | tr -d ' ')
readelf -SW "$stage/blood" > "$work/tmp/blood.sects" 2>/dev/null || :
blood_text_hex=$(awk '{ for (i = 1; i <= NF; i++) if ($i == ".text") { print $(i + 4); exit } }' "$work/tmp/blood.sects")
if [ -n "$blood_text_hex" ]; then
    blood_text_bytes=$(printf '%d' "0x$blood_text_hex" 2>/dev/null || printf '%s' "0x$blood_text_hex")
    blood_size="$blood_bytes bytes (.text $blood_text_bytes bytes, 0x$blood_text_hex)"
else
    blood_size="$blood_bytes bytes"
fi
printf '  size       blood %s\n' "$blood_size"
rm -f "$work/tmp/blood.sects"
stripped_version=$(run_target_clean "$stage/blood" --version 2>&1) ||
    die "stripped blood --version failed"
stripped_first=$(printf '%s\n' "$stripped_version" | head -n 1)
case $stripped_first in
    "blood $version "* | "blood $version") ;;
    *) die "stripped compiler --version printed '$stripped_first', expected blood $version ..." ;;
esac

# The K2 seal binds the image. Strip first, then seal with the bytes in the archive.
printf '%s\n' '  std-store  new compiler builds the sealed standard-library store'
if ! run_target "$stage/blood" build --std-store "$stage/std-store" > "$work/logs/std-store.log" 2>&1; then
    tail -n 40 "$work/logs/std-store.log" >&2
    die "blood build --std-store failed (log: $work/logs/std-store.log)"
fi
[ -s "$stage/std-store/sysroot.k2" ] || die "std-store build produced no K2 manifest"
if find "$stage/std-store" \( -name '.blood-tmp-*' -o -name '*.pdb' \) -print | grep -q .; then
    die "std-store contains a temporary or debug-symbol file"
fi
store_files=$(find "$stage/std-store" -type f | wc -l | tr -d ' ')
[ "$store_files" -gt 0 ] || die "std-store is empty"
# The seal leaves std-store files read-only; ship them user-writable (0755 directories, 0644
# files) so an unpacked release is removed with plain rm -rf. The K2 seal binds bytes, not modes.
chmod -R u+rwX,go+rX,go-w "$stage/std-store" || die "cannot normalize std-store modes"

bdev_src=$work/bdev-src
mkdir -p "$bdev_src/pkg" "$bdev_src/apps" || die "cannot create blood-dev staging workspace"
cp -R "$root/std" "$bdev_src/std" || die "cannot stage std for blood-dev"
cp -R "$root/pkg/binfmt" "$root/pkg/tar" "$bdev_src/pkg/" || die "cannot stage blood-dev dependencies"
cp -R "$root/apps/bdev" "$bdev_src/apps/bdev" || die "cannot stage apps/bdev"
printf 'Workspace { members: ["std", "pkg/binfmt", "pkg/tar", "apps/bdev"] }\n' > "$bdev_src/workspace.blood"
printf '%s\n' '  blood-dev  new compiler builds Release bdev.main'
if [ "$cross" = 1 ] && [ -n "$host_blood" ]; then
    if ! (cd "$bdev_src" && "$host_blood" --db "$work/bdev-db" build --target "$target_triple" bdev.main -o "$work/bin/blood-dev") > "$work/logs/bdev-build.log" 2>&1; then
        tail -n 40 "$work/logs/bdev-build.log" >&2
        die "blood-dev cross-build failed (log: $work/logs/bdev-build.log)"
    fi
elif ! (cd "$bdev_src" && run_target "$stage/blood" --db "$work/bdev-db" build bdev.main -o "$work/bin/blood-dev") > "$work/logs/bdev-build.log" 2>&1; then
    tail -n 40 "$work/logs/bdev-build.log" >&2
    die "blood-dev build failed (log: $work/logs/bdev-build.log)"
fi
cp "$work/bin/blood-dev" "$stage/blood-dev" || die "cannot stage blood-dev"
chmod 0755 "$stage/blood-dev"
if ! "$strip_cmd" --strip-all "$stage/blood-dev" > "$work/logs/strip-bdev.log" 2>&1; then
    cat "$work/logs/strip-bdev.log" >&2
    die "strip failed on the built blood-dev"
fi
bdev_version=$(run_target_clean "$stage/blood-dev" --version 2>&1) ||
    die "stripped blood-dev --version failed"
bdev_first=$(printf '%s\n' "$bdev_version" | head -n 1)
case $bdev_first in
    'bdev '* | 'blood-dev '*) ;;
    *) die "stripped blood-dev --version printed '$bdev_first', expected bdev ... or blood-dev ..." ;;
esac
printf '  blood-dev  %s\n' "$bdev_first"

[ -f "$root/THIRD-PARTY-NOTICES.md" ] && [ ! -L "$root/THIRD-PARTY-NOTICES.md" ] || die "missing THIRD-PARTY-NOTICES.md"
cp "$root/LICENSE" "$root/UNICODE-LICENSE.txt" "$root/THIRD-PARTY-NOTICES.md" "$stage/" || die "cannot stage release docs"
chmod 0644 "$stage/LICENSE" "$stage/UNICODE-LICENSE.txt" "$stage/THIRD-PARTY-NOTICES.md"

# gate_bdev is always built from this checkout's apps/bdev (never an externally supplied
# BLOOD_HOST_BDEV, whose version is only prefix-checked and could omit newer gate checks).
gate_bdev=$stage/blood-dev
share_bdev=$stage/blood-dev
if [ "$cross" = 1 ]; then
    if [ -n "$host_blood" ]; then
        printf '%s\n' '  blood-dev  host compiler builds native host blood-dev for share staging and release-check'
        if ! (cd "$bdev_src" && env -u BLOOD_CPU -u BLOOD_NO_RELR BLOOD_CC="$clang" "$host_blood" --db "$work/host-bdev-db" build bdev.main -o "$work/bin/host-blood-dev") > "$work/logs/host-bdev-build.log" 2>&1; then
            tail -n 40 "$work/logs/host-bdev-build.log" >&2
            die "host blood-dev build failed (log: $work/logs/host-bdev-build.log)"
        fi
        chmod 0755 "$work/bin/host-blood-dev"
        gate_bdev=$work/bin/host-blood-dev
    else
        gate_bdev=$work/cc/run-bdev
        cat > "$gate_bdev" <<'RUN_BDEV' || die "cannot write blood-dev qemu wrapper"
#!/bin/sh
set -eu
exec "$BLOOD_RELEASE_QEMU" -L "$BLOOD_RELEASE_RUN_SYSROOT" "$BLOOD_RELEASE_STAGE_BDEV" "$@"
RUN_BDEV
        chmod 0755 "$gate_bdev"
    fi
    if [ -n "$host_bdev" ]; then
        share_bdev=$host_bdev
    else
        share_bdev=$gate_bdev
    fi
fi
set -- --stage --root "$root" --version "$version" --bdev "$share_bdev" \
    --share-out "$stage/share" --readme-out "$stage/README.md" --epoch "$epoch"
if [ -n "$prev_sigs_dir" ]; then
    set -- "$@" --prev-dir "$prev_sigs_dir"
fi
if [ "$require_upgrade" = 1 ]; then
    set -- "$@" --require-upgrade
fi
if [ -n "$meta_out" ]; then
    mkdir -p "$meta_out" || die "cannot create $meta_out"
    set -- "$@" --upgrade-out "$meta_out/UPGRADE.md" --diff-out "$meta_out/api-diff.txt" \
        --sigs-tar-out "$meta_out/api-sigs.tar.gz"
fi
printf '%s\n' '  share      tools/stage-compiler-share.sh --stage'
if ! BLOOD_RELEASE_QEMU="$qemu_arm" BLOOD_RELEASE_RUN_SYSROOT="$run_sysroot" \
    BLOOD_RELEASE_STAGE_BDEV="$stage/blood-dev" \
    sh "$root/tools/stage-compiler-share.sh" "$@" > "$work/logs/share.log" 2>&1; then
    tail -n 40 "$work/logs/share.log" >&2
    die "stage-compiler-share failed (log: $work/logs/share.log)"
fi

archive_name="blood-$version-$target.tar.gz"
archive_tmp=$work/$archive_name
find "$stage" -exec touch -h -d "@$epoch" {} + ||
    die "cannot normalize archive timestamps"
tar -C "$stage" --sort=name --owner=0 --group=0 --numeric-owner --format=posix \
    --pax-option='exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime' \
    -cf "$work/archive.tar" blood blood-dev std-store share LICENSE README.md THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt ||
    die "cannot create the release tar"
gzip -n -9 -c "$work/archive.tar" > "$archive_tmp" || die "gzip failed on the release tar"
rm -f "$work/archive.tar"

if [ "$cross" = 1 ]; then
    printf '%s\n' "  gate       blood-dev release-check --strict --max-glibc $max_glibc --aarch64-sysroot $run_sysroot"
    if ! BLOOD_RELEASE_QEMU="$qemu_arm" BLOOD_RELEASE_RUN_SYSROOT="$run_sysroot" \
        BLOOD_RELEASE_STAGE_BDEV="$stage/blood-dev" \
        "$gate_bdev" release-check --strict --name blood --target "$target" \
        --max-glibc "$max_glibc" --aarch64-sysroot "$run_sysroot" "$archive_tmp" > "$work/logs/gate.log" 2>&1; then
        cat "$work/logs/gate.log"
        die "the release gate rejected $archive_name (log: $work/logs/gate.log)"
    fi
else
    printf '%s\n' "  gate       blood-dev release-check --strict --max-glibc $max_glibc"
    if ! "$gate_bdev" release-check --strict --name blood --target "$target" \
        --max-glibc "$max_glibc" "$archive_tmp" > "$work/logs/gate.log" 2>&1; then
        cat "$work/logs/gate.log"
        die "the release gate rejected $archive_name (log: $work/logs/gate.log)"
    fi
fi
cat "$work/logs/gate.log"
if grep -q '^skip ' "$work/logs/gate.log"; then
    die "the release gate skipped a check; --strict must inspect every asset"
fi
grep -q '^blood-dev release-check: ok: 1 asset(s), 0 check(s) skipped$' "$work/logs/gate.log" ||
    die "the release gate did not report one clean asset (log: $work/logs/gate.log)"
glibc_check=$(awk '/\[glibc\] max GLIBC/ { sub(/^.*\[glibc\] /, ""); print; exit }' "$work/logs/gate.log")
[ -n "$glibc_check" ] || die "the release gate did not report the GLIBC ceiling"

rm -f "$out/$archive_name"
mv "$archive_tmp" "$out/$archive_name" || die "cannot publish archive into $out"
archive_sha=$(sha256_file "$out/$archive_name")
printf '%s  %s\n' "$archive_sha" "$archive_name" > "$out/SHA256SUMS.txt.tmp" &&
    mv "$out/SHA256SUMS.txt.tmp" "$out/SHA256SUMS.txt" || die "cannot write $out/SHA256SUMS.txt"

printf '%s\n' '  smoke      extracted archive blood and blood-dev'
if [ "$cross" = 1 ]; then
    smoke_dir=$work/smoke
    mkdir -p "$smoke_dir" || die "cannot create cross smoke directory"
    tar -xzf "$out/$archive_name" -C "$smoke_dir" || die "cannot extract $archive_name for smoke"
    for req in blood blood-dev; do
        [ -f "$smoke_dir/$req" ] && [ -x "$smoke_dir/$req" ] || die "archive missing executable $req"
    done
    [ -s "$smoke_dir/std-store/sysroot.k2" ] || die "archive missing std-store/sysroot.k2"
    for doc in LICENSE README.md THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt; do
        [ -f "$smoke_dir/$doc" ] || die "archive missing $doc"
    done
    (
        _sv=$(env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" \
            "$qemu_arm" -L "$run_sysroot" "$smoke_dir/blood" --version) || exit 1
        _sv1=$(printf '%s\n' "$_sv" | head -n 1)
        case $_sv1 in "blood $version "* | "blood $version") ;; *) printf 'unexpected runtime blood --version: %s\n' "$_sv1"; exit 1 ;; esac
        printf 'smoke (runtime): %s\n' "$_sv1"
        _sa=$(env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" \
            "$qemu_arm" -L "$sysroot" "$smoke_dir/blood" --version) || exit 1
        _sa1=$(printf '%s\n' "$_sa" | head -n 1)
        case $_sa1 in "blood $version "* | "blood $version") ;; *) printf 'unexpected almalinux8 blood --version: %s\n' "$_sa1"; exit 1 ;; esac
        printf 'smoke (almalinux8): %s\n' "$_sa1"
        _sd=$(env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" \
            "$qemu_arm" -L "$run_sysroot" "$smoke_dir/blood-dev" --version) || exit 1
        _sd1=$(printf '%s\n' "$_sd" | head -n 1)
        case $_sd1 in 'bdev '* | 'blood-dev '*) ;; *) printf 'unexpected blood-dev --version: %s\n' "$_sd1"; exit 1 ;; esac
        printf 'smoke (blood-dev): %s\n' "$_sd1"
        env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$work/tmp" \
            "$qemu_arm" -L "$run_sysroot" "$smoke_dir/blood-dev" --help >/dev/null || exit 1
    ) > "$work/logs/package-smoke.log" 2>&1 || {
        cat "$work/logs/package-smoke.log"
        die "packaged archive cross-smoke failed (log: $work/logs/package-smoke.log)"
    }
    cat "$work/logs/package-smoke.log"
elif ! sh "$root/tools/smoke-linux-compiler-release.sh" "$out/$archive_name" "$version" > "$work/logs/package-smoke.log" 2>&1; then
    cat "$work/logs/package-smoke.log"
    die "packaged archive smoke failed (log: $work/logs/package-smoke.log)"
else
    cat "$work/logs/package-smoke.log"
fi

printf '\nbuild-linux-compiler-release: blood %s %s is ready\n' "$version" "$target"
printf '  archive    %s\n' "$out/$archive_name"
printf '  sha256     %s\n' "$archive_sha"
printf '  glibc      %s\n' "$glibc_check"
printf '  checksums  %s\n' "$out/SHA256SUMS.txt"
printf '  std-store  %s files\n' "$store_files"
printf '  size       %s\n' "$blood_size"
printf '  lto        %s\n' "$release_lto"
printf '  pgo        %s\n' "$pgo_summary"
